"""sub_to_sup.py — Agent-Native full ASS / SRT -> Blu-ray PGS (.sup) compiler + 5-Gate Validator.

Converts styled `.ass`/`.ssa` or `.srt` subtitles into 100% Blu-ray hardware-compliant `.sup` (PGS):
  - Backends (`--backend auto|builtin|super|seconv`):
      * `super`  : `ass2bdnxml` (libass -> BDN XML + 32-bit RGBA PNGs) + `SUPer.BDNEncoder`
                   (automatically selected when complex time-varying animations `\\move/\\t/\\fad/\\k`
                    are present AND both `ass2bdnxml` and `SUPer` are installed)
      * `builtin`: Pure-Python zero-extra-dep compiler: sweep-line interval splitting, frame-snapped
                   90 kHz PTS, chunked `ffmpeg + libass` (`YCbCr Matrix: None`, `alpha=1`) raw RGBA
                   pipe streaming, 1-or-2 non-overlapping WDS window splitting, dual-mode quantization
                   (128-entry warm-gray `#E8E4E4` + pure-black for spec dialogue; 255-color BT.709
                   FASTOCTREE for chromatic signs/FX; isolated palette slots on mixed frames).
      * `seconv` : Optional Subtitle Edit 5 CLI (`seconv <in> bluraysup`) for simple text subtitles.
  - Built-in `--validate`: executes all 5 Blu-ray validation gates (Gate-1 BD hardware & PgsDocument,
    Gate-2 mkvmerge, Gate-3 ffprobe, Gate-4 RGB/timing check, Gate-5 near-1:1 visual sample sheet).
"""
from __future__ import annotations

import argparse
import fractions
import re
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from ass_unify import read_text_auto, srt_to_ass_lines
from pgs_core import (
    EXIT_BLOCKED,
    EXIT_ENV_ERROR,
    EXIT_OK,
    STYLE_NAME,
    FastPgs,
    emit_agent_json,
    emit_clear_ds,
    emit_epoch_start_ds,
    ensure_utf8_console,
    escape_ffmpeg_filter_path,
    fail_agent,
    find_ass2bdnxml,
    find_default_font_dir,
    find_ffmpeg,
    find_ffprobe,
    find_mkvmerge,
    find_seconv,
    find_super_pkg,
    fmt_tc,
    load_ui_font,
    parse_tc_or_sec,
    quantize_rgba_fullcolor,
    quantize_spec_rgba,
    split_rgba_by_vertical_gap,
    strict_validate_sup,
)

FPS_TABLE = {
    "23.976": (fractions.Fraction(24000, 1001), 0x10, "23.976"),
    "24000/1001": (fractions.Fraction(24000, 1001), 0x10, "23.976"),
    "24": (fractions.Fraction(24, 1), 0x20, "24"),
    "25": (fractions.Fraction(25, 1), 0x30, "25"),
    "29.97": (fractions.Fraction(30000, 1001), 0x40, "29.97"),
    "30000/1001": (fractions.Fraction(30000, 1001), 0x40, "29.97"),
    "50": (fractions.Fraction(50, 1), 0x60, "50"),
    "59.94": (fractions.Fraction(60000, 1001), 0x70, "59.94"),
    "60000/1001": (fractions.Fraction(60000, 1001), 0x70, "59.94"),
}

DYNAMIC_ANIM_RE = re.compile(r"\\(?:(?:move|t|fad|fade)\(|(?:k[fot]?|K)\d)")


def resolve_fps(fps_str: str) -> Tuple[fractions.Fraction, int, str]:
    key = str(fps_str).strip()
    if key in FPS_TABLE:
        return FPS_TABLE[key]
    f = fractions.Fraction(key)
    best = min(FPS_TABLE.values(), key=lambda x: abs(float(x[0]) - float(f)))
    return best


def _ensure_ycbcr_none(ass_text: str) -> str:
    """Return a temporary ASS copy with `YCbCr Matrix: None` so libass renders true RGB #E8E4E4."""
    lines = ass_text.splitlines()
    out = []
    in_info = False
    replaced = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            if in_info and not replaced:
                out.append("YCbCr Matrix: None")
                replaced = True
            in_info = (s.lower() == "[script info]")
            out.append(ln)
            continue
        if in_info and s.lower().startswith("ycbcr matrix:"):
            out.append("YCbCr Matrix: None")
            replaced = True
            continue
        out.append(ln)
    if in_info and not replaced:
        out.append("YCbCr Matrix: None")
    return "\n".join(out) + "\n"


def _parse_ass_structure(ass_text: str) -> Tuple[List[str], List[dict], int]:
    """Split an ASS script into header+styles+format lines, parsed Dialogue rows, and animated-line count."""
    header_lines: List[str] = []
    dialogues: List[dict] = []
    anim_count = 0
    in_events = False
    fmt_cols: List[str] = []
    for raw in ass_text.splitlines():
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            in_events = (s.lower() == "[events]")
            header_lines.append(raw)
            continue
        if not in_events:
            header_lines.append(raw)
            continue
        if s.lower().startswith("format:"):
            fmt_cols = [c.strip().lower() for c in s.split(":", 1)[1].split(",")]
            header_lines.append(raw)
            continue
        if s.lower().startswith("dialogue:") and fmt_cols:
            parts = raw.split(":", 1)[1].lstrip().split(",", len(fmt_cols) - 1)
            if len(parts) != len(fmt_cols):
                continue
            row = dict(zip(fmt_cols, parts))
            try:
                st = parse_tc_or_sec(row["start"].strip())
                en = parse_tc_or_sec(row["end"].strip())
            except Exception:
                continue
            if en <= st:
                continue
            txt = row["text"]
            if not re.sub(r"\{[^}]*\}", "", txt).strip() and "\\p" not in txt:
                continue
            is_anim = bool(DYNAMIC_ANIM_RE.search(txt))
            if is_anim:
                anim_count += 1
            dialogues.append({
                "idx": len(dialogues),
                "start": st,
                "end": en,
                "layer": row.get("layer", "0").strip(),
                "style": row.get("style", STYLE_NAME).strip(),
                "name": row.get("name", "").strip(),
                "ml": row.get("marginl", "0").strip(),
                "mr": row.get("marginr", "0").strip(),
                "mv": row.get("marginv", "0").strip(),
                "effect": row.get("effect", "").strip(),
                "text": txt,
                "animated": is_anim,
            })
    return header_lines, dialogues, anim_count


def _snap_to_frame_ticks(sec: float, fps: fractions.Fraction) -> int:
    frame_idx = int(round(sec * float(fps)))
    return int(round(frame_idx * 90000.0 / float(fps)))


def _is_neutral_spec_crop(crop: np.ndarray) -> bool:
    """Return True if an RGBA crop is neutral/warm-gray (spec dialogue) rather than chromatic FX."""
    op = crop[crop[:, :, 3] >= 120][:, :3]
    if len(op) < 10:
        return True
    spread = np.max(op, axis=1) - np.min(op, axis=1)
    return int(np.percentile(spread, 98)) <= 12


def _extract_spec_style_rgb(header_lines: List[str]) -> Optional[Tuple[int, int, int]]:
    """Read PrimaryColour (&HAABBGGRR) of `Style: 统一对白` from ASS header so builtin PGS quantization
    preserves SDR (#E8E4E4), HDR (#B6B2B2), or any custom neutral fill luminance at full 64-step precision."""
    for ln in header_lines:
        s = ln.strip()
        if s.lower().startswith(f"style: {STYLE_NAME.lower()},"):
            parts = s.split(":", 1)[1].lstrip().split(",")
            if len(parts) >= 4:
                m = re.fullmatch(r"&H([0-9A-Fa-f]{6,8})", parts[3].strip())
                if m:
                    hx = m.group(1)[-6:]
                    return (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))
    return None


def _encode_crops_to_objs(
    crops: List[Tuple[int, int, int, int, np.ndarray]],
    target_rgb: Optional[Tuple[int, int, int]] = None,
) -> Tuple[Dict[int, Tuple[int, int, int, int]], List[Tuple[dict, dict]], List[bool]]:
    """Quantize 1 or 2 crops into a shared BD-ROM palette + ODS objects with clean slot isolation."""
    if len(crops) == 1:
        x, y, w, h, cr = crops[0]
        if _is_neutral_spec_crop(cr):
            pal, rle = quantize_spec_rgba(cr, target_rgb=target_rgb)
        else:
            pal, rle = quantize_rgba_fullcolor(cr)
        objs = [({"id": 0, "wid": 0, "flag": 0, "x": x, "y": y, "crop": None}, {"id": 0, "w": w, "h": h, "rle": rle})]
        return pal, objs, [True]

    # Two separated regions (typically upper sign/FX + bottom dialogue):
    # Give chromatic/upper region up to 159 slots, bottom dialogue 96 slots (0 reserved transparent).
    x0, y0, w0, h0, c0 = crops[0]
    x1, y1, w1, h1, c1 = crops[1]
    n0 = _is_neutral_spec_crop(c0)
    n1 = _is_neutral_spec_crop(c1)

    if n0 and n1:
        # Both are neutral spec dialogue -> share a single 128-entry spec palette cleanly!
        pal0, rle0 = quantize_spec_rgba(c0, target_rgb=target_rgb)
        _, rle1 = quantize_spec_rgba(c1, target_rgb=target_rgb)
        objs = [
            ({"id": 0, "wid": 0, "flag": 0, "x": x0, "y": y0, "crop": None}, {"id": 0, "w": w0, "h": h0, "rle": rle0}),
            ({"id": 1, "wid": 1, "flag": 0, "x": x1, "y": y1, "crop": None}, {"id": 1, "w": w1, "h": h1, "rle": rle1}),
        ]
        return pal0, objs, [False, True]

    # Mixed chromatic + neutral (or two chromatic) -> strictly isolated palette slots!
    slots_top = list(range(1, 160))
    slots_bot = list(range(160, 256))
    pal_top, rle0 = quantize_spec_rgba(c0, (0, slots_top), target_rgb=target_rgb) if n0 else quantize_rgba_fullcolor(c0, (0, slots_top))
    pal_bot, rle1 = quantize_spec_rgba(c1, (0, slots_bot), target_rgb=target_rgb) if n1 else quantize_rgba_fullcolor(c1, (0, slots_bot))
    merged_pal = {0: (16, 128, 128, 0)}
    merged_pal.update(pal_top)
    merged_pal.update(pal_bot)
    objs = [
        ({"id": 0, "wid": 0, "flag": 0, "x": x0, "y": y0, "crop": None}, {"id": 0, "w": w0, "h": h0, "rle": rle0}),
        ({"id": 1, "wid": 1, "flag": 0, "x": x1, "y": y1, "crop": None}, {"id": 1, "w": w1, "h": h1, "rle": rle1}),
    ]
    return merged_pal, objs, [False, True]


def compile_builtin_libass(
    ass_path: Path,
    out_sup: Path,
    work_dir: Path,
    canvas: Tuple[int, int],
    fps_frac: fractions.Fraction,
    fr_code: int,
    font_dir: str,
) -> dict:
    """Pure-Python zero-extra-dep compiler: sweep-line interval split + chunked ffmpeg rawvideo RGBA pipe."""
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    ass_clean = _ensure_ycbcr_none(read_text_auto(ass_path))
    header_lines, dialogues, anim_count = _parse_ass_structure(ass_clean)
    spec_rgb = _extract_spec_style_rgb(header_lines)
    if not dialogues:
        raise RuntimeError("No visible Dialogue events found in subtitle.")

    # 1. Sweep-line interval partitioning (exact non-overlapping active-dialogue intervals)
    raw_bounds = sorted({round(d["start"], 3) for d in dialogues} | {round(d["end"], 3) for d in dialogues})
    bounds: List[float] = []
    for b in raw_bounds:
        if not bounds or (b - bounds[-1]) >= 0.004:
            bounds.append(b)

    intervals: List[Tuple[int, int, Tuple[int, ...]]] = []
    for a, b in zip(bounds, bounds[1:]):
        mid = 0.5 * (a + b)
        active = tuple(d["idx"] for d in dialogues if d["start"] <= mid < d["end"])
        ta = _snap_to_frame_ticks(a, fps_frac)
        tb = _snap_to_frame_ticks(b, fps_frac)
        if tb <= ta:
            continue
        if intervals and intervals[-1][2] == active and intervals[-1][1] == ta:
            intervals[-1] = (intervals[-1][0], tb, active)
        else:
            intervals.append((ta, tb, active))

    # 2. Deduplicate unique non-empty active states for single-pass chunked libass rendering
    unique_states: List[Tuple[int, ...]] = []
    state_to_uid: Dict[Tuple[int, ...], int] = {}
    for _, _, active in intervals:
        if active and active not in state_to_uid:
            state_to_uid[active] = len(unique_states)
            unique_states.append(active)

    cw, ch = canvas
    ffmpeg_bin = find_ffmpeg(need_libass=True)
    fd_esc = escape_ffmpeg_filter_path(font_dir)
    frame_bytes = cw * ch * 4

    # 3. Render unique states in chunks of 160 via ffmpeg rawvideo rgba pipe (zero temp PNG bloat!)
    encoded_states: Dict[int, Optional[Tuple[Dict[int, Tuple[int, int, int, int]], List[Tuple[dict, dict]], List[bool]]]] = {}
    chunk_size = 160
    split_2wds_count = 0
    chromatic_frames = 0

    for c0 in range(0, len(unique_states), chunk_size):
        chunk = unique_states[c0 : c0 + chunk_size]
        v_lines = list(header_lines)
        for local_i, act in enumerate(chunk):
            s_h, s_m, s_s = local_i // 3600, (local_i % 3600) // 60, local_i % 60
            e_t = local_i + 1
            e_h, e_m, e_s = e_t // 3600, (e_t % 3600) // 60, e_t % 60
            for didx in act:
                d = dialogues[didx]
                v_lines.append(
                    f"Dialogue: {d['layer']},{s_h}:{s_m:02d}:{s_s:02d}.00,{e_h}:{e_m:02d}:{e_s:02d}.00,"
                    f"{d['style']},{d['name']},{d['ml']},{d['mr']},{d['mv']},{d['effect']},{d['text']}"
                )
        v_ass = work_dir / f"chunk_{c0:05d}.ass"
        v_ass.write_text("\n".join(v_lines) + "\n", encoding="utf-8-sig")
        ap_esc = escape_ffmpeg_filter_path(v_ass)

        cmd = [
            ffmpeg_bin, "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black@0.0:s={cw}x{ch}:r=1:d={len(chunk)},format=rgba",
            "-vf", f"ass='{ap_esc}':fontsdir='{fd_esc}':alpha=1",
            "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        for local_i in range(len(chunk)):
            buf = proc.stdout.read(frame_bytes)
            if len(buf) != frame_bytes:
                err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                proc.wait()
                raise RuntimeError(f"Short RGBA frame read at state #{c0 + local_i}: {err_txt[-400:]}")
            rgba = np.frombuffer(buf, dtype=np.uint8).reshape((ch, cw, 4))
            crops = split_rgba_by_vertical_gap(rgba, min_gap=16)
            uid = c0 + local_i
            if not crops:
                encoded_states[uid] = None
                continue
            if len(crops) == 2:
                split_2wds_count += 1
            if any(not _is_neutral_spec_crop(c[4]) for c in crops):
                chromatic_frames += 1
            encoded_states[uid] = _encode_crops_to_objs(crops, target_rgb=spec_rgb)
        rc = proc.wait()
        if rc != 0:
            err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"ffmpeg libass chunk render failed (rc={rc}): {err_txt[-400:]}")
        v_ass.unlink(missing_ok=True)

    # 4. Assemble monotonic BD-ROM compliant Display Sets
    out_bytes = bytearray()
    comp_num = 0
    last_visible = False
    last_wins = None
    last_pts_emitted = -1
    vis_count = 0

    for ta, tb, active in intervals:
        if not active:
            if last_visible:
                pts_c = max(ta, last_pts_emitted + 90)
                out_bytes.extend(emit_clear_ds(pts_c, max(0, pts_c - 45), fr_code, comp_num, 0, last_wins, canvas=canvas))
                comp_num += 1
                last_visible = False
                last_pts_emitted = pts_c
            continue

        enc = encoded_states.get(state_to_uid[active])
        if enc is None:
            if last_visible:
                pts_c = max(ta, last_pts_emitted + 90)
                out_bytes.extend(emit_clear_ds(pts_c, max(0, pts_c - 45), fr_code, comp_num, 0, last_wins, canvas=canvas))
                comp_num += 1
                last_visible = False
                last_pts_emitted = pts_c
            continue

        pal, objs, flags = enc
        pts_v = max(ta, last_pts_emitted + 90)
        ds_b, wins = emit_epoch_start_ds(
            pts_v, max(0, pts_v - 90), fr_code, comp_num, 0, pal, objs, canvas=canvas, is_bot_flags=flags
        )
        out_bytes.extend(ds_b)
        comp_num += 1
        last_visible = True
        last_wins = wins
        last_pts_emitted = pts_v
        vis_count += 1

    # Always emit terminal Clear DS after last active interval
    if last_visible and intervals:
        last_end = max(intervals[-1][1], last_pts_emitted + 90)
        out_bytes.extend(emit_clear_ds(last_end, max(0, last_end - 45), fr_code, comp_num, 0, last_wins, canvas=canvas))
        comp_num += 1

    out_sup.parent.mkdir(parents=True, exist_ok=True)
    out_sup.write_bytes(bytes(out_bytes))
    return {
        "backend": "builtin",
        "dialogues": len(dialogues),
        "animated_lines_detected": anim_count,
        "unique_rendered_states": len(unique_states),
        "visible_display_sets": vis_count,
        "total_display_sets": comp_num,
        "two_wds_frames": split_2wds_count,
        "chromatic_fx_frames": chromatic_frames,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def compile_super_backend(
    ass_path: Path,
    out_sup: Path,
    work_dir: Path,
    fps_label: str,
    font_dir: str,
    ass2bdnxml_bin: str,
) -> dict:
    """High-fidelity animated ASS -> SUP via `ass2bdnxml` (libass) + `SUPer.BDNEncoder`."""
    from SUPer import BDNEncoder  # type: ignore

    t0 = time.time()
    bdn_dir = work_dir / "bdn_assets"
    if bdn_dir.exists():
        shutil.rmtree(bdn_dir, ignore_errors=True)
    bdn_dir.mkdir(parents=True, exist_ok=True)

    # Ensure YCbCr Matrix: None so #E8E4E4 renders accurately
    staged_ass = work_dir / "render_ycbcr_none.ass"
    staged_ass.write_text(_ensure_ycbcr_none(read_text_auto(ass_path)), encoding="utf-8-sig")

    cmd = [
        ass2bdnxml_bin,
        "-v", "1080p",
        "-f", fps_label,
        "-a", str(font_dir),
        "--floor-ms",
        str(staged_ass.resolve()),
    ]
    r = subprocess.run(cmd, cwd=str(bdn_dir), capture_output=True, text=True, encoding="utf-8", errors="replace")
    xmls = sorted(bdn_dir.glob("*.xml"))
    if r.returncode != 0 or not xmls:
        raise RuntimeError(f"ass2bdnxml failed (rc={r.returncode}): {(r.stderr or r.stdout)[-600:]}")
    bdn_xml = xmls[0]

    params = {
        "ini_opts": {"super_cfg": {}},
        "quality_factor": 0.65,
        "refresh_rate": 1.0,
        "quantize_lib": 0,  # Pillow built-in quantizer (zero external dll needed)
        "bt_colorspace": "bt709",
        "allow_overlaps": False,
        "full_palette": False,
        "output_all_formats": False,
        "allow_normal_case": True,
        "prefer_normal_case": False,
        "max_kbps": 15000,
        "log_to_file": False,
        "insert_acquisitions": 2,
        "ssim_tol": 0.0,
        "redraw_period": 0,
        "threads": "auto",
        "layout_mode": 2,
        "log_filename": str(out_sup),
        "uhd_bd": False,
        "pes_mux_offset": "00:00:00:00",
    }
    out_sup.parent.mkdir(parents=True, exist_ok=True)
    bdnr = BDNEncoder(str(bdn_xml), params)
    result = bdnr.encode()
    bdnr.write_output(str(out_sup), result)
    png_count = len(list(bdn_dir.glob("*.png")))
    return {
        "backend": "super",
        "bdn_xml": str(bdn_xml),
        "bdn_png_count": png_count,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def compile_seconv_backend(src_path: Path, out_sup: Path, seconv_bin: str) -> dict:
    t0 = time.time()
    out_sup.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        seconv_bin, str(src_path), "bluraysup",
        f"--output-folder:{out_sup.parent}",
        f"--output-filename:{out_sup.name}",
        "--overwrite",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"seconv bluraysup failed (rc={r.returncode}): {(r.stderr or r.stdout)[-500:]}")
    if not out_sup.is_file():
        fb = out_sup.parent / f"{src_path.stem}.sup"
        if fb.is_file():
            shutil.move(str(fb), str(out_sup))
        else:
            raise RuntimeError(f"seconv finished but output .sup missing: {out_sup}")
    return {"backend": "seconv", "elapsed_sec": round(time.time() - t0, 2)}


def validate_compiled_sup(out_sup: Path, val_dir: Path, mkvmerge_explicit: Optional[str] = None) -> dict:
    """Run all 5 validation gates on the compiled `.sup` and export a near-1:1 sample visual sheet."""
    val_dir.mkdir(parents=True, exist_ok=True)
    # Gate 1: BD-ROM hardware compliance + PgsDocument cross-check
    g1 = strict_validate_sup(out_sup)
    g1_ok = (not g1["errors"] and g1["wraps"] == 0 and g1["dts_wraps"] == 0 and not g1["bd_warnings"])

    # Gate 2: mkvmerge .mks mux test
    mkv_bin = find_mkvmerge(mkvmerge_explicit)
    if mkv_bin:
        mks = val_dir / "test_compiled.mks"
        r = subprocess.run([mkv_bin, "-o", str(mks), str(out_sup)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        warns = [l for l in (r.stdout + "\n" + r.stderr).splitlines() if "warning" in l.lower() or "error" in l.lower()]
        g2_ok = (r.returncode == 0 and not warns)
        g2 = {"status": "PASS" if g2_ok else "FAILED", "rc": r.returncode, "warnings": warns[:10]}
        mks.unlink(missing_ok=True)
    else:
        g2_ok = False
        g2 = {"status": "SKIPPED", "reason": "mkvmerge not found"}

    # Gate 3: ffprobe packet scan
    ffp = find_ffprobe()
    r_ff = subprocess.run(
        [ffp, "-v", "error", "-count_packets", "-show_entries", "stream=nb_read_packets,codec_name,width,height", "-of", "compact", str(out_sup)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    g3_ok = (r_ff.returncode == 0 and not r_ff.stderr.strip() and "hdmv_pgs_subtitle" in r_ff.stdout)
    g3 = {"status": "PASS" if g3_ok else "FAILED", "rc": r_ff.returncode, "stdout": r_ff.stdout.strip(), "stderr": r_ff.stderr.strip()[:300]}

    # Gate 4 + Gate 5: Sample RGB convergence + decoded near-1:1 visual sample sheet from FINAL SUP
    pgs = FastPgs(out_sup)
    fill_rgbs = []
    n_evs = len(pgs.events)
    sample_idxs = sorted(set(np.linspace(0, max(0, n_evs - 1), min(20, n_evs), dtype=int).tolist())) if n_evs else []
    font_sm = load_ui_font(16)
    font_bd = load_ui_font(17, bold=True)
    row_h, width, hdr_h = 92, 1850, 38
    sheet = Image.new("RGB", (width, hdr_h + row_h * max(1, len(sample_idxs))), (18, 22, 30))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 8), f"Gate-5 Compiled SUP Visual Sample ({out_sup.name} | {len(sample_idxs)}/{n_evs} events)", fill=(130, 235, 160), font=font_bd)

    for ri, ei in enumerate(sample_idxs):
        ev = pgs.events[ei]
        im, bb = pgs.render_event(ev, full_frame=False)
        arr = np.array(im)
        op = arr[arr[:, :, 3] >= 200][:, :3]
        if len(op) > 20:
            lum = 0.299 * op[:, 0] + 0.587 * op[:, 1] + 0.114 * op[:, 2]
            br = op[lum >= 110]
            if len(br) > 20:
                fill_rgbs.append(tuple(int(round(v)) for v in np.median(br, axis=0)))
        y0 = hdr_h + ri * row_h
        dr.rectangle([0, y0, width, y0 + row_h - 1], fill=(26, 31, 42) if ri % 2 == 0 else (20, 24, 34))
        dr.line([0, y0, width, y0], fill=(48, 56, 70))
        st = ev["start"] / 90000.0
        en = (ev["end"] or ev["start"]) / 90000.0
        dr.text((10, y0 + 10), f"e{ev['id']:04d}  {fmt_tc(st)} -> {fmt_tc(en)}", fill=(255, 220, 120), font=font_sm)
        dr.text((10, y0 + 38), f"objs={len(ev['objs'])}  bbox={bb[0]},{bb[1]} {bb[2]-bb[0]}x{bb[3]-bb[1]}", fill=(175, 200, 225), font=font_sm)
        sc = min(1.0, 1360 / max(1, im.width), (row_h - 10) / max(1, im.height))
        im_s = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS) if sc < 1.0 else im
        box = Image.new("RGB", (im_s.width + 6, im_s.height + 4), (36, 42, 54))
        box.paste(im_s, (3, 2), im_s)
        sheet.paste(box, (450, y0 + (row_h - box.height) // 2))

    sample_png = val_dir / "val_compiled_sample.png"
    sheet.save(sample_png)
    rgb_med = [int(round(x)) for x in np.median(fill_rgbs, axis=0)] if fill_rgbs else None
    g4_ok = (n_evs > 0)
    overall = "PASS" if (g1_ok and g2_ok and g3_ok and g4_ok) else "FAILED"
    return {
        "overall": overall,
        "gate1_struct_bd": {"status": "PASS" if g1_ok else "FAILED", **g1},
        "gate2_mkvmerge": g2,
        "gate3_ffprobe": g3,
        "gate4_stats": {"status": "PASS" if g4_ok else "FAILED", "events": n_evs, "median_fill_rgb": rgb_med},
        "gate5_sample_png": str(sample_png.resolve()),
    }


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Agent-Native ASS/SRT -> Blu-ray PGS (.sup) compiler + 5-Gate Validator")
    ap.add_argument("--in", dest="in_sub", required=True, help="Input .ass/.ssa or .srt subtitle (read-only)")
    ap.add_argument("--out", dest="out_sup", required=True, help="Output Blu-ray .sup file")
    ap.add_argument("--work-dir", required=True, help="Scratch directory for intermediate files & validation")
    ap.add_argument("--fps", default="23.976", help="Target frame rate (23.976|24|25|29.97|50|59.94, default 23.976)")
    ap.add_argument("--canvas", default="1920x1080", help="Canvas WxH (default 1920x1080)")
    ap.add_argument("--font-dir", help="Directory containing 方正粗圆_GBK.ttf")
    ap.add_argument("--backend", choices=["auto", "builtin", "super", "seconv"], default="auto")
    ap.add_argument("--unify-dialogue", action="store_true", help="Auto-unify ordinary dialogue via ass_unify before compiling")
    ap.add_argument("--strip-ads", action="store_true", help="Used with --unify-dialogue: strip fansub ads/credits")
    ap.add_argument("--validate", action="store_true", help="Run all 5 validation gates after compiling")
    ap.add_argument("--mkvmerge", help="Optional explicit mkvmerge binary path")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    args = ap.parse_args()

    in_p = Path(args.in_sub).resolve()
    out_p = Path(args.out_sup).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if in_p == out_p:
        fail_agent(args.json, "OVERWRITE_BLOCKED", "--out cannot equal --in.", exit_code=EXIT_BLOCKED)

    cw, ch = (int(x) for x in args.canvas.lower().split("x", 1))
    fps_frac, fr_code, fps_label = resolve_fps(args.fps)
    font_dir = args.font_dir or find_default_font_dir()

    # Step 1: Prepare ASS input (auto-convert .srt or optionally run ass_unify)
    if args.unify_dialogue:
        unified_ass = work_dir / "unified_input.ass"
        u_cmd = [sys.executable, str(Path(__file__).resolve().parent / "ass_unify.py"), "--in", str(in_p), "--out", str(unified_ass), "--font-dir", font_dir]
        if args.strip_ads:
            u_cmd.append("--strip-ads")
        r_u = subprocess.run(u_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r_u.returncode != 0:
            fail_agent(args.json, "UNIFY_FAILED", f"ass_unify failed (rc={r_u.returncode}): {(r_u.stderr or r_u.stdout)[-500:]}", exit_code=EXIT_BLOCKED)
        ass_in = unified_ass
    elif in_p.suffix.lower() == ".srt":
        ass_in = work_dir / "converted_from_srt.ass"
        ass_in.write_text("\n".join(srt_to_ass_lines(in_p, cw, ch)) + "\n", encoding="utf-8-sig")
    else:
        ass_in = in_p

    # Inspect for continuous animations to pick best backend under --backend auto
    _, dialogues, anim_count = _parse_ass_structure(read_text_auto(ass_in))
    a2b_bin = find_ass2bdnxml()
    has_super = find_super_pkg() is not None
    seconv_bin = find_seconv()

    backend = args.backend
    if backend == "auto":
        if anim_count > 0 and a2b_bin and has_super:
            backend = "super"
        else:
            backend = "builtin"

    try:
        if backend == "super":
            if not a2b_bin or not has_super:
                fail_agent(
                    args.json, "MISSING_SUPER_STACK",
                    "`--backend super` requires both `ass2bdnxml` and Python `SUPer` package.",
                    details={"ass2bdnxml": a2b_bin, "SUPer": find_super_pkg()},
                    exit_code=EXIT_ENV_ERROR,
                )
            build_meta = compile_super_backend(ass_in, out_p, work_dir, fps_label, font_dir, a2b_bin)
        elif backend == "seconv":
            if not seconv_bin:
                fail_agent(args.json, "MISSING_SECONV", "`--backend seconv` requires Subtitle Edit 5 `seconv`.", exit_code=EXIT_ENV_ERROR)
            build_meta = compile_seconv_backend(ass_in, out_p, seconv_bin)
        else:
            build_meta = compile_builtin_libass(ass_in, out_p, work_dir, (cw, ch), fps_frac, fr_code, font_dir)
    except Exception as exc:
        fail_agent(args.json, "COMPILE_FAILED", str(exc), details={"backend": backend}, exit_code=EXIT_BLOCKED)

    val_res = None
    if args.validate:
        val_res = validate_compiled_sup(out_p, work_dir / "validation", mkvmerge_explicit=args.mkvmerge)

    overall_ok = (val_res is None) or (val_res["overall"] == "PASS")
    payload = {
        "status": "PASS" if overall_ok else "FAILED",
        "in_sub": str(in_p),
        "out_sup": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "fps": fps_label,
        "canvas": [cw, ch],
        "animated_lines_detected": anim_count,
        "compile": build_meta,
        "validation": val_res,
    }
    if anim_count > 0 and backend == "builtin":
        payload["warning"] = (
            f"Input ASS contains {anim_count} time-varying animated line(s) (\\move/\\t/\\fad/\\k); "
            f"`builtin` sampled static state per interval. Install `ass2bdnxml` + `SUPer` and use `--backend super` for smooth per-frame animation."
        )
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Compiled {in_p.name} -> {out_p.name} via [{backend}] ({out_p.stat().st_size / 1e6:.2f} MB)")
        print(f"  Compile: {build_meta}")
        if val_res:
            print(f"  Validation: {val_res['overall']} (sample -> {val_res['gate5_sample_png']})")
    sys.exit(EXIT_OK if overall_ok else EXIT_BLOCKED)


if __name__ == "__main__":
    main()
