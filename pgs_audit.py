"""pgs_audit.py — Universal cross-platform (Windows / macOS / Linux) pre-edit audit toolkit.

Subcommands:
  env            Check detected core & optional CLI tools (ffmpeg/libass, mkvmerge, mkvextract, libpgs, seconv, rapidocr, proofpgs, font)
  probe          Inspect video/audio/subtitle streams & HDR metadata via ffprobe (single file or folder)
  extract-sup    Extract a PGS (.sup) track quickly via libpgs -> mkvextract -> ffmpeg (supports --start/--end)
  extract-ref    Extract a reference subtitle track to .srt (auto-OCRs PGS tracks via seconv -> pgsrip -> rapidocr)
  sheets         Low-token audit exporter: review (0-token RapidOCR + compact TSV), spot (1-2 stratified PNGs), full-vision, or style-only
  proof-sheet    Render ONLY 1-2 original SUP bitmap confirmation sheets for flagged edits & low-OCR rows (eliminates OCR false positives)
  merge-batches  Verify 100% coverage, 0-token terminology check, tiered audio split & spot-check auto-escalation gate
  clip           Extract .mp3 audio clip(s) + decoded SUP PNGs + clickable audio_review_checklist.md (single or --from-json)
  build-plan     Deterministically compile merged_findings.json + optional proof_decisions.json + audio_batches_out/*.json into plan.json
  onset          Measure center-channel acoustic speech onset vs SUP & reference subtitle timing
  season         Multi-episode TV season coordinator (`scan`, `rollup`, `check`) for manifest & cross-episode terminology registry
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pgs_core import (
    DEFAULT_DIALOGUE_BOX,
    EXIT_BLOCKED,
    EXIT_ENV_ERROR,
    FastPgs,
    _ffmpeg_has_libass,
    analyze_pgs_color_range,
    analyze_term_consistency,
    audio_filter_candidates,
    bottom_mean_alpha,
    bottom_pixel_hash,
    bottom_used_y_max,
    build_review_rules,
    calibrate_dialogue_box,
    classify_nonbot_samples,
    compute_sup_ocr_cache_key,
    detect_speech_onset,
    emit_agent_json,
    ensure_utf8_console,
    extract_cross_batch_watch_terms,
    extract_fulltext_canonical_terms,
    fail_agent,
    find_alass,
    find_ass2bdnxml,
    find_default_font_dir,
    find_ffmpeg,
    find_ffprobe,
    find_ffsubsync,
    find_flattened_mixed_events,
    find_libpgs,
    find_mkvextract,
    find_mkvmerge,
    find_pgsrip,
    find_proofpgs,
    find_rapidocr,
    find_seconv,
    find_super_pkg,
    fmt_tc,
    generate_deterministic_autofixes,
    group_bottom_dialogues,
    is_placeholder_ref_text,
    is_top_bar_lyric_or_note,
    item_requires_audio,
    load_glossary,
    load_ui_font,
    normalize_lang_code,
    normalize_term_key,
    obj_bbox,
    ocr_pgs_bottom_dialogues,
    ocr_sup_to_srt,
    parse_ref_sub,
    parse_tc_or_sec,
    partition_event_objs,
    prescan_aligned_rows,
    probe_media_streams,
    read_ref_metadata,
    render_objs_rgba,
    resolve_target_rgb,
    rgb_to_hex,
    same_bottom_dialogue,
    select_spot_check_rows,
    write_compact_tsv_batches,
)

import numpy as np
from PIL import Image, ImageDraw

VIDEO_EXTS = {".mkv", ".mp4", ".m2ts", ".ts", ".mov"}
SUB_EXTS = {".sup", ".ass", ".ssa", ".srt"}

NORM_LANG_TO_SECONV = {
    "en": "eng", "zh": "chi_sim", "ja": "jpn", "ko": "kor",
    "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "ru": "rus",
}


# ------------------ Subcommand: env ------------------
def cmd_env(args: argparse.Namespace) -> None:
    ff_basic = find_ffmpeg(need_libass=False)
    ff_ass = find_ffmpeg(need_libass=True)
    has_libass = _ffmpeg_has_libass(ff_ass)
    info = {
        "status": "PASS" if has_libass else "ENV_ERROR",
        "error_code": None if has_libass else "MISSING_LIBASS",
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "core_tools": {
            "ffmpeg": ff_basic,
            "ffmpeg_libass": ff_ass if has_libass else None,
            "ffprobe": find_ffprobe(),
            "mkvmerge": find_mkvmerge(),
            "mkvextract": find_mkvextract(),
            "font_dir": find_default_font_dir(),
        },
        "optional_accelerators": {
            "libpgs": find_libpgs(),
            "proofpgs": find_proofpgs(),
            "seconv": find_seconv(),
            "pgsrip": find_pgsrip(),
            "rapidocr": find_rapidocr(),
            "alass": find_alass(),
            "ffsubsync": find_ffsubsync(),
            "ass2bdnxml": find_ass2bdnxml(),
            "SUPer": find_super_pkg(),
        },
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        emit_agent_json(info)
        if not has_libass:
            sys.exit(EXIT_ENV_ERROR)
        return
    print(f"=== Subtitle Toolkit Environment ({info['platform']} / Python {info['python']}) ===")
    print("Core Tools:")
    for k, v in info["core_tools"].items():
        print(f"  {k:<15}: {v or 'NOT FOUND'}")
    print("Optional Accelerators (auto-used when installed, safe fallback if absent):")
    for k, v in info["optional_accelerators"].items():
        print(f"  {k:<15}: {v or 'not installed'}")
    if not has_libass:
        print("\n[WARNING] No ffmpeg build with libass (`ass` filter) detected!")
        if sys.platform == "darwin":
            print("  macOS fix: brew install ffmpeg-full")
        elif os.name == "nt":
            print("  Windows fix: winget install Gyan.FFmpeg")
        sys.exit(EXIT_ENV_ERROR)


# ------------------ Helpers ------------------
def _resolve_libpgs_track_id(libpgs_bin: str, video: Path, ffprobe_stream_idx: int, pgs_ordinal_0: int) -> Optional[str]:
    """Map an ffprobe stream index (and 0-based PGS ordinal) to the track ID expected by `libpgs extract -t`."""
    try:
        r = subprocess.run(
            [libpgs_bin, "tracks", str(video)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        if r.returncode != 0:
            return None
        # Collect candidate numeric track IDs reported by `libpgs tracks`
        found_ids: List[str] = []
        for line in r.stdout.splitlines():
            m = re.match(r"^\s*(?:track\s*#?|#)?(\d+)\b", line, re.IGNORECASE)
            if m:
                found_ids.append(m.group(1))
        if not found_ids:
            return None
        # In Matroska, TrackNumber is typically ffprobe_stream_idx + 1
        mkv_tnum = str(ffprobe_stream_idx + 1)
        if mkv_tnum in found_ids:
            return mkv_tnum
        if 0 <= pgs_ordinal_0 < len(found_ids):
            return found_ids[pgs_ordinal_0]
        return None
    except Exception:
        return None


def extract_pgs_track(
    video: Path,
    stream_idx: int,
    out_sup: Path,
    start: Optional[str] = None,
    end: Optional[str] = None,
    backend: str = "auto",
    libpgs_explicit: Optional[str] = None,
    mkvextract_explicit: Optional[str] = None,
) -> str:
    """Extract a PGS subtitle stream to .sup using libpgs -> mkvextract -> ffmpeg. Returns backend name used."""
    out_sup.parent.mkdir(parents=True, exist_ok=True)
    has_range = bool(start or end)

    probed = probe_media_streams(video)["info"]
    pgs_streams = [s for s in probed.get("streams", []) if s.get("codec_name") == "hdmv_pgs_subtitle"]
    pgs_ord = next((i for i, s in enumerate(pgs_streams) if s.get("index") == stream_idx), -1)

    libpgs_bin = find_libpgs(libpgs_explicit)
    mkvext_bin = find_mkvextract(mkvextract_explicit)
    ffmpeg_bin = find_ffmpeg(need_libass=False)

    # 1. Try libpgs (fastest; supports --start/--end natively via container cues)
    if backend in ("auto", "libpgs") and libpgs_bin:
        tid = _resolve_libpgs_track_id(libpgs_bin, video, stream_idx, pgs_ord)
        if tid is not None:
            cmd = [libpgs_bin, "extract", str(video), "-t", tid, "-o", str(out_sup)]
            if start:
                cmd += ["--start", str(start)]
            if end:
                cmd += ["--end", str(end)]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode == 0 and out_sup.is_file() and out_sup.stat().st_size > 0:
                return "libpgs"
            if backend == "libpgs":
                raise RuntimeError(f"libpgs extract failed (rc={r.returncode}): {r.stderr.strip()}")
        elif backend == "libpgs":
            raise RuntimeError(f"Could not map ffprobe stream #{stream_idx} to a libpgs track ID")
    elif backend == "libpgs":
        raise RuntimeError("libpgs not found (install via `pip install proofpgs` or `cargo install libpgs`)")

    # 2. Try mkvextract for full Matroska track extraction
    if backend in ("auto", "mkvextract") and not has_range and video.suffix.lower() in (".mkv", ".mks", ".mka") and mkvext_bin:
        cmd = [mkvext_bin, "tracks", str(video), f"{stream_idx}:{out_sup}"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0 and out_sup.is_file() and out_sup.stat().st_size > 0:
            return "mkvextract"
        if backend == "mkvextract":
            raise RuntimeError(f"mkvextract failed (rc={r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
    elif backend == "mkvextract":
        if has_range:
            raise RuntimeError("mkvextract does not support --start/--end range extraction; use --backend auto|libpgs|ffmpeg")
        raise RuntimeError("mkvextract not found (install MKVToolNix)")

    # 3. Fallback: ffmpeg stream copy (supports full and -copyts time-range extraction)
    cmd = [ffmpeg_bin, "-v", "error", "-y"]
    if has_range:
        cmd += ["-copyts"]
        if start:
            cmd += ["-ss", f"{parse_tc_or_sec(start):.3f}"]
        cmd += ["-i", str(video)]
        if end:
            cmd += ["-to", f"{parse_tc_or_sec(end):.3f}"]
    else:
        cmd += ["-i", str(video)]
    cmd += ["-map", f"0:{stream_idx}", "-c:s", "copy", str(out_sup)]
    subprocess.run(cmd, check=True)
    return "ffmpeg"


# ------------------ Subcommand: probe ------------------
def cmd_probe(args: argparse.Namespace) -> None:
    target = Path(args.target)
    files = sorted(
        [p for p in target.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    ) if target.is_dir() else [target]
    if not files:
        print(f"No video files found at {target}", file=sys.stderr)
        sys.exit(1)

    report = []
    for vf in files:
        pr = probe_media_streams(vf)
        v_streams, a_streams, s_streams, recs = pr["video"], pr["audio"], pr["subtitle"], pr["recommendations"]
        item = {
            "file": vf.name,
            "path": str(vf.resolve()),
            "duration_sec": pr["duration_sec"],
            "is_hdr": pr["is_hdr"],
            "hdr_reason": pr["hdr_reason"],
            "warnings": [l for l in pr["stderr"].splitlines() if l.strip()],
            "recommendations": recs,
            "video": v_streams,
            "audio": a_streams,
            "subtitle": s_streams,
        }
        report.append(item)
        if not args.json:
            print(f"=== {vf.name} ({fmt_tc(item['duration_sec'])}) ===")
            print(
                f"  Recommended: audio_idx={recs['recommended_audio_index']} (lang={recs['source_audio_lang']}), "
                f"ref={recs['recommended_ref_stream']}, forced={len(recs['forced_streams'])}"
            )
            for v in v_streams:
                print(
                    f"  V#{v['index']}: {v['codec']} {v['w']}x{v['h']} {v['pix_fmt']} "
                    f"r_fps={v['r_fps']} avg={v['avg_fps']} xfer={v['color_transfer'] or 'sdr'} HDR={v['side_data']}"
                )
            for a in a_streams:
                ad = " [AD]" if a["visual_impaired"] else ""
                print(f"  A#{a['index']}: {a['codec']}({a['profile']}) {a['ch']}ch {a['layout']} lang={a['lang']} title='{a['title']}'{ad}")
            for s in s_streams:
                flags = (" [FORCED]" if s["forced"] else "") + (" [SDH]" if s["hearing_impaired"] else "")
                print(f"  S#{s['index']}: {s['codec']} lang={s['lang']} title='{s['title']}'{flags}")
            if item["warnings"]:
                print(f"  WARNINGS ({len(item['warnings'])}): {item['warnings'][:3]}")

    ext_subs = sorted(
        [str(p.resolve()) for p in target.iterdir() if p.is_file() and p.suffix.lower() in SUB_EXTS]
    ) if target.is_dir() else []

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"files": report, "external_subtitles": ext_subs}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.json:
            print(f"\nSaved probe JSON -> {args.out_json}")
    if args.json:
        out_files = report
        if not getattr(args, "full_streams", False):
            out_files = []
            for it in report:
                a_all = it["audio"]
                s_all = it["subtitle"]
                if len(a_all) + len(s_all) <= 12:
                    out_files.append(it)
                    continue
                rec = it["recommendations"]
                rec_a_ord = int(rec.get("recommended_audio_index", 0))
                rec_ref_raw = rec.get("recommended_ref_stream")
                rec_ref_idx = rec_ref_raw.get("index") if isinstance(rec_ref_raw, dict) else rec_ref_raw
                forced_idxs = {f.get("index") if isinstance(f, dict) else f for f in rec.get("forced_streams", [])}
                # Keep recommended audio + top 5 non-AD tracks
                a_keep = []
                for ord_i, a in enumerate(a_all):
                    if ord_i == rec_a_ord or (not a.get("visual_impaired") and len(a_keep) < 6):
                        a_keep.append(a)
                # Keep recommended ref, forced tracks, and zh/en tracks (up to 10)
                s_keep = []
                for s in s_all:
                    lg = normalize_lang_code(s.get("lang", ""))
                    if s["index"] == rec_ref_idx or s["index"] in forced_idxs or lg in ("zh", "en"):
                        s_keep.append(s)
                if len(s_keep) > 10:
                    prio = [s for s in s_keep if s["index"] == rec_ref_idx or s["index"] in forced_idxs]
                    rest = [s for s in s_keep if s not in prio]
                    s_keep = prio + rest[: max(0, 10 - len(prio))]
                it_lean = dict(it)
                it_lean["audio"] = a_keep
                it_lean["subtitle"] = s_keep
                it_lean["audio_total_count"] = len(a_all)
                it_lean["subtitle_total_count"] = len(s_all)
                it_lean["streams_compacted"] = True
                out_files.append(it_lean)
        emit_agent_json({"status": "PASS", "files": out_files, "external_subtitles": ext_subs})


# ------------------ Subcommand: extract-sup ------------------
def cmd_extract_sup(args: argparse.Namespace) -> None:
    vf = Path(args.video)
    out_p = Path(args.out)
    used = extract_pgs_track(
        vf, args.stream, out_p,
        start=args.start, end=args.end,
        backend=args.backend,
        libpgs_explicit=args.libpgs,
        mkvextract_explicit=args.mkvextract,
    )
    pgs = FastPgs(out_p)
    payload = {
        "status": "PASS",
        "backend": used,
        "stream": args.stream,
        "out_sup": str(out_p.resolve()),
        "size_bytes": out_p.stat().st_size,
        "events": len(pgs.events),
        "canvas": list(pgs.canvas),
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Extracted PGS stream #{args.stream} via [{used}] -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB, {len(pgs.events)} events)")


# ------------------ Subcommand: extract-ref ------------------
def _run_seconv_ocr(
    seconv_bin: str,
    sup_path: Path,
    out_srt: Path,
    engine: Optional[str],
    lang: Optional[str],
) -> None:
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    eng = engine or ("applevision" if sys.platform == "darwin" else "tesseract")
    cmd = [
        seconv_bin, str(sup_path), "subrip",
        f"--output-folder:{out_srt.parent}",
        f"--output-filename:{out_srt.name}",
        f"--ocr-engine:{eng}",
        "--overwrite",
    ]
    if lang:
        cmd.append(f"--ocr-language:{lang}")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"seconv OCR failed (rc={r.returncode}, engine={eng}): {r.stderr.strip() or r.stdout.strip()}")
    if not out_srt.is_file():
        # Handle SE5 builds that ignore --output-filename and emit <stem>.srt in output folder
        fallback = out_srt.parent / f"{sup_path.stem}.srt"
        if fallback.is_file():
            shutil.move(str(fallback), str(out_srt))
        else:
            raise RuntimeError(f"seconv finished but expected output not found: {out_srt}")


def _run_pgsrip_ocr(
    pgsrip_bin: str,
    sup_path: Path,
    out_srt: Path,
    engine: Optional[str],
    lang: Optional[str],
) -> str:
    """Run pgsrip CLI (`rapidocr` / `tesseract` / `auto`) on a standalone .sup file."""
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    # Isolated temp subdir so pgsrip's sibling `<stem>.<lang>.srt` output never collides
    work_sub = out_srt.parent / f".pgsrip_tmp_{sup_path.stem}"
    if work_sub.exists():
        shutil.rmtree(work_sub, ignore_errors=True)
    work_sub.mkdir(parents=True, exist_ok=True)
    try:
        ietf = normalize_lang_code(lang) or lang or "en"
        # pgsrip parses language from filename suffix like `track.en.sup` when processing standalone .sup
        staged_sup = work_sub / f"ref.{ietf}.sup"
        shutil.copy2(sup_path, staged_sup)
        eng = engine or "rapidocr"
        cmd = [pgsrip_bin, "rip", "--engine", eng, "--force", "-l", ietf, str(staged_sup)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        srts = sorted(work_sub.glob("*.srt"))
        if r.returncode != 0 or not srts:
            raise RuntimeError(f"pgsrip OCR failed (rc={r.returncode}, engine={eng}): {(r.stderr or r.stdout)[-600:]}")
        shutil.move(str(srts[0]), str(out_srt))
        return f"pgsrip:{eng}"
    finally:
        shutil.rmtree(work_sub, ignore_errors=True)


def cmd_extract_ref(args: argparse.Namespace) -> None:
    src = Path(args.video)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    is_standalone_sup = src.suffix.lower() == ".sup"
    track_lang = ""
    codec = "hdmv_pgs_subtitle" if is_standalone_sup else ""

    if not is_standalone_sup:
        if args.stream is None:
            raise SystemExit("--stream is required when input is a video container (omit only for standalone .sup)")
        info = probe_media_streams(src)["info"]
        st = next((s for s in info.get("streams", []) if s.get("index") == args.stream), None)
        if st is None:
            raise SystemExit(f"Stream #{args.stream} not found in {src}")
        codec = st.get("codec_name", "")
        track_lang = st.get("tags", {}).get("language", "").lower()

    extra_stream = getattr(args, "extra_stream", None)
    extra_out = Path(args.extra_out) if getattr(args, "extra_out", None) else None
    extra_st_info = None
    if not is_standalone_sup and extra_stream is not None and extra_out is not None:
        extra_st_info = next((s for s in info.get("streams", []) if s.get("index") == extra_stream), None)

    extra_result = None
    ocr_used = None
    if codec == "hdmv_pgs_subtitle":
        sup_path = src if is_standalone_sup else (Path(args.sup_out) if args.sup_out else out_p.with_suffix(".tmp_ref.sup"))
        cleanup_sup = (not is_standalone_sup) and (not args.sup_out) and (not args.keep_sup)
        used = "standalone_sup"
        if not is_standalone_sup:
            used = extract_pgs_track(src, args.stream, sup_path, backend=args.backend)
            if not args.json:
                print(f"Extracted PGS reference stream #{args.stream} via [{used}] -> {sup_path}")

        seconv_bin = find_seconv(args.seconv)
        pgsrip_bin = find_pgsrip(args.pgsrip)
        rapid_pkg = find_rapidocr()
        ocr_backend = args.ocr_backend
        if ocr_backend == "auto":
            ocr_backend = "seconv" if seconv_bin else ("pgsrip" if pgsrip_bin else ("rapidocr" if rapid_pkg else "none"))

        if (
            ocr_backend == "none"
            or (ocr_backend == "seconv" and not seconv_bin)
            or (ocr_backend == "pgsrip" and not pgsrip_bin)
            or (ocr_backend == "rapidocr" and not rapid_pkg)
        ):
            if cleanup_sup:
                kept = out_p.with_suffix(".sup")
                if sup_path != kept:
                    shutil.move(str(sup_path), str(kept))
                    sup_path = kept
            fail_agent(
                args.json,
                error_code="MISSING_PGS_OCR",
                message="Stream is bitmap PGS (`hdmv_pgs_subtitle`); none of `seconv`, `pgsrip`, or `rapidocr-onnxruntime` is installed for OCR.",
                details={"extracted_sup": str(sup_path.resolve()), "track_lang": track_lang},
                next_actions=[
                    "Lightweight local ONNX OCR: pip install rapidocr-onnxruntime",
                    "Or Subtitle Edit 5 CLI: winget install Nikse.SubtitleEdit (Win) / SE5 .dmg (macOS)",
                ],
                exit_code=EXIT_ENV_ERROR,
            )

        try:
            if ocr_backend == "seconv":
                ocr_lang = args.ocr_lang or ("chi_tra" if track_lang == "cht" else NORM_LANG_TO_SECONV.get(normalize_lang_code(track_lang), "eng"))
                eng = args.ocr_engine or ("applevision" if sys.platform == "darwin" else "tesseract")
                if not args.json:
                    print(f"Running Subtitle Edit CLI OCR ({seconv_bin}, engine={eng}, lang={ocr_lang})...")
                _run_seconv_ocr(seconv_bin, sup_path, out_p, engine=eng, lang=ocr_lang)
                ocr_used = f"seconv:{eng}"
            elif ocr_backend == "pgsrip":
                ocr_lang = args.ocr_lang or track_lang or "en"
                eng = args.ocr_engine or "rapidocr"
                if not args.json:
                    print(f"Running pgsrip OCR ({pgsrip_bin}, engine={eng}, lang={ocr_lang})...")
                ocr_used = _run_pgsrip_ocr(pgsrip_bin, sup_path, out_p, engine=eng, lang=ocr_lang)
            else:
                if not args.json:
                    print(f"Running local RapidOCR ({rapid_pkg}) directly on PGS bitmaps...")
                ocr_sup_to_srt(sup_path, out_p)
                ocr_used = f"rapidocr:{rapid_pkg}"
        finally:
            if cleanup_sup and sup_path.is_file():
                sup_path.unlink()
    else:
        used = "ffmpeg"
        ffmpeg_bin = find_ffmpeg(need_libass=False)
        cmd = [ffmpeg_bin, "-v", "error", "-y", "-i", str(src), "-map", f"0:{args.stream}", str(out_p)]
        # Single-pass dual-track extraction when --extra-stream is also a text subtitle track (avoids re-reading 50GB MKVs!)
        dual_text = (
            extra_st_info is not None
            and extra_out is not None
            and extra_st_info.get("codec_name", "") != "hdmv_pgs_subtitle"
        )
        if dual_text:
            extra_out.parent.mkdir(parents=True, exist_ok=True)
            cmd += ["-map", f"0:{extra_stream}", str(extra_out)]
        r_ff = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r_ff.returncode != 0:
            raise RuntimeError(f"ffmpeg extract-ref failed (rc={r_ff.returncode}): {r_ff.stderr.strip()}")
        if dual_text and extra_out is not None and extra_out.is_file():
            ecues = parse_ref_sub(extra_out)
            elang = extra_st_info.get("tags", {}).get("language", "").lower() or "und"
            ecodec = extra_st_info.get("codec_name", "")
            emeta = {
                "ref_origin": "text",
                "codec": ecodec,
                "lang": elang,
                "backend": "ffmpeg_single_pass",
                "ocr_backend": None,
                "stream": extra_stream,
                "cues": len(ecues),
            }
            emeta_p = extra_out.with_name(extra_out.name + ".meta.json")
            emeta_p.write_text(json.dumps(emeta, ensure_ascii=False, indent=2), encoding="utf-8")
            extra_result = {
                "ref_origin": "text",
                "lang": elang,
                "codec": ecodec,
                "backend": "ffmpeg_single_pass",
                "out_ref": str(extra_out.resolve()),
                "meta_json": str(emeta_p.resolve()),
                "cues": len(ecues),
            }

    cues = parse_ref_sub(out_p)
    ref_origin = "pgs_ocr" if codec == "hdmv_pgs_subtitle" else "text"
    meta_doc = {
        "ref_origin": ref_origin,
        "codec": codec,
        "lang": track_lang or "und",
        "backend": used,
        "ocr_backend": ocr_used,
        "stream": args.stream,
        "cues": len(cues),
    }
    meta_p = out_p.with_name(out_p.name + ".meta.json")
    meta_p.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        j_out = {
            "status": "PASS",
            "ref_origin": ref_origin,
            "lang": track_lang or "und",
            "codec": codec,
            "backend": used,
            "ocr_backend": ocr_used,
            "out_ref": str(out_p.resolve()),
            "meta_json": str(meta_p.resolve()),
            "cues": len(cues),
        }
        if extra_result is not None:
            j_out["extra"] = extra_result
        emit_agent_json(j_out)
    else:
        print(f"Extracted {len(cues)} cues ({ref_origin}) -> {out_p}" + (f" (ocr={ocr_used})" if ocr_used else ""))


# ------------------ Subcommand: sheets ------------------
def _compact_audit_row(row: dict) -> dict:
    """Strip null/false default keys from a batch input row to cut AI subagent input tokens by ~55-65%."""
    out = {}
    for k, v in row.items():
        if v is None:
            continue
        if v is False and k in ("missing_in_sup", "forced_overlap", "covered_by_top_lyric"):
            continue
        out[k] = v
    return out


def cmd_sheets(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pgs = FastPgs(args.sup)
    cw, ch = pgs.canvas

    explicit_box = any(
        getattr(args, f, None) is not None
        for f in ("y_min", "y2_min", "y2_max", "h_max")
    )
    if not args.no_auto_box and not explicit_box:
        cal_box = calibrate_dialogue_box(pgs)
        box_cfg = {k: cal_box[k] for k in DEFAULT_DIALOGUE_BOX.keys() if k in cal_box}
    else:
        y_min_v = args.y_min if args.y_min is not None else 800
        y2_min_v = args.y2_min if args.y2_min is not None else 900
        y2_max_v = args.y2_max if args.y2_max is not None else 1080
        h_max_v = args.h_max if args.h_max is not None else 240
        cal_box = {"calibrated": False, "y_min": y_min_v, "y2_min": y2_min_v, "y2_max": y2_max_v, "h_max": h_max_v, "y_split_1080": y_min_v}
        box_cfg = dict(DEFAULT_DIALOGUE_BOX)
        box_cfg["y_min"] = y_min_v
        box_cfg["y2_min"] = y2_min_v
        box_cfg["y2_max"] = y2_max_v
        box_cfg["h_max"] = h_max_v

    ref_cues = parse_ref_sub(args.ref) if args.ref else []
    sdh_cues = parse_ref_sub(args.sdh) if args.sdh else []
    forced_cues = parse_ref_sub(args.forced_ref) if getattr(args, "forced_ref", None) else []
    sec_ref_cues = parse_ref_sub(args.secondary_ref) if getattr(args, "secondary_ref", None) else []

    ref_origin, ref_lang = read_ref_metadata(args.ref)

    # 1. Pixel-hash deduplicated bottom-dialogue grouping + non-bottom/ad cluster collection + style stats
    merged = []
    nonbot_samples = []
    top_bar_spans: List[Tuple[float, float]] = []
    y1_vals, y2_vals, h_vals = [], [], []
    fill_rgbs = []
    colored_bot_evs = []

    for idx, ev in enumerate(pgs.events):
        st = ev["start"] / 90000.0
        en = (ev["end"] if ev["end"] is not None else ev["start"]) / 90000.0
        bot_objs, nonbot_objs = partition_event_objs(ev, box_cfg, canvas_h=ch)
        for r, od in bot_objs:
            x, y, w, h = obj_bbox(r, od)
            y1_vals.append(y)
            y2_vals.append(y + h)
            h_vals.append(h)

        if nonbot_objs:
            nb_boxes = [obj_bbox(r, od) for r, od in nonbot_objs]
            x_left = min(b[0] for b in nb_boxes)
            y_top = min(b[1] for b in nb_boxes)
            x_right = max(b[0] + b[2] for b in nb_boxes)
            y_bot = max(b[1] + b[3] for b in nb_boxes)
            if is_top_bar_lyric_or_note([x_left, y_top, x_right, y_bot], cw, ch):
                top_bar_spans.append((st, max(en, st + 0.5)))
            if (
                not nonbot_samples
                or (st - nonbot_samples[-1]["start"]) >= 1.5
                or abs(y_top - nonbot_samples[-1]["y_top"]) >= 40
            ):
                nonbot_samples.append({
                    "ev_idx": idx, "ev_id": ev["id"], "start": st, "end": en,
                    "y_top": y_top, "y_bot": y_bot, "n_objs": len(nonbot_objs),
                    "objs": nonbot_objs, "pal": ev["pal"],
                })

        if not bot_objs:
            continue

        ph = bottom_pixel_hash(bot_objs, ev["pal"])
        is_same = False
        if merged and (st - merged[-1]["end"]) <= 0.15:
            prev = merged[-1]
            is_same, prev_ya = same_bottom_dialogue(
                prev["bot_objs"], prev["pal"], prev["pix_hash"],
                bot_objs, ev["pal"], ph, prev_ya=prev.get("_rep_ya"),
            )
            prev["_rep_ya"] = prev_ya
        if is_same:
            prev = merged[-1]
            prev["end"] = max(prev["end"], en)
            prev["end_tick"] = max(prev["end_tick"], ev["end"] or ev["start"])
            prev["last_ev_id"] = ev["id"]
            prev["frame_count"] += 1
            if nonbot_objs:
                prev["has_nonbot"] = True
            if ph != prev["pix_hash"]:
                cur_alpha = bottom_mean_alpha(bot_objs, ev["pal"])
                if cur_alpha > prev.get("_rep_alpha", 255.0) + 4.0:
                    prev["rep_ev_idx"] = idx
                    prev["bot_objs"] = bot_objs
                    prev["pal"] = ev["pal"]
                    prev["pix_hash"] = ph
                    prev["_rep_alpha"] = cur_alpha
                    prev["_rep_ya"] = None
        else:
            merged.append({
                "dlg_id": len(merged) + 1,
                "first_ev_id": ev["id"],
                "last_ev_id": ev["id"],
                "frame_count": 1,
                "start_tick": ev["start"],
                "end_tick": ev["end"] or ev["start"],
                "start": st,
                "end": en,
                "pix_hash": ph,
                "rep_ev_idx": idx,
                "bot_objs": bot_objs,
                "pal": ev["pal"],
                "has_nonbot": bool(nonbot_objs),
                "_rep_alpha": bottom_mean_alpha(bot_objs, ev["pal"]),
                "_rep_ya": None,
            })

    def _overlaps_forced(t0: float, t1: float) -> bool:
        if not forced_cues:
            return False
        for fc in forced_cues:
            if fc["end"] >= t0 - 0.35 and fc["start"] <= t1 + 0.35:
                return True
        return False

    def _covered_by_top_bar(t0: float, t1: float) -> bool:
        for s0, s1 in top_bar_spans:
            if s1 >= t0 - 0.4 and s0 <= t1 + 0.4:
                return True
        return False

    # Sample up to 120 merged dialogues for RGB & chromaticity diagnostics
    sample_step = max(1, len(merged) // 120)
    for d in merged[::sample_step]:
        im, _ = render_objs_rgba(d["bot_objs"], d["pal"])
        arr = np.array(im)
        op = arr[arr[:, :, 3] >= 200][:, :3]
        if len(op) > 20:
            spread = np.max(op, axis=1) - np.min(op, axis=1)
            max_sp = int(np.max(spread))
            if max_sp > 14:
                colored_bot_evs.append({"dlg_id": d["dlg_id"], "ev_id": d["first_ev_id"], "start": round(d["start"], 2), "max_rgb_spread": max_sp})
            lum = 0.299 * op[:, 0] + 0.587 * op[:, 1] + 0.114 * op[:, 2]
            br = op[lum >= 170]
            if len(br) > 20:
                fill_rgbs.append(tuple(int(round(x)) for x in np.median(br, axis=0)))

    # 2. Align with reference cues if provided
    all_rows = []
    missing_ref = []
    placeholder_ref_skipped = 0
    top_lyric_covered_count = 0
    dts_all = []
    if ref_cues:
        used_dlgs = set()
        for c in ref_cues:
            sdh_txt = ""
            if sdh_cues:
                sn = min(sdh_cues, key=lambda x: abs(x["start"] - c["start"]))
                if abs(sn["start"] - c["start"]) <= 1.2:
                    sdh_txt = sn["text"]
            is_placeholder = is_placeholder_ref_text(c["text"])
            cands = [d for d in merged if d["end"] + 0.8 >= c["start"] and d["start"] <= c["end"] + 0.8]
            if cands:
                best = min(cands, key=lambda d: abs(d["start"] - c["start"]))
                used_dlgs.add(best["dlg_id"])
                dt_ms = round((c["start"] - best["start"]) * 1000.0, 1)
                dts_all.append((c["start"], dt_ms))
                cov_top = False
            else:
                best = None
                dt_ms = None
                cov_top = (not is_placeholder) and _covered_by_top_bar(c["start"], c["end"])
                if is_placeholder:
                    placeholder_ref_skipped += 1
                elif cov_top:
                    top_lyric_covered_count += 1
                else:
                    missing_ref.append(c)
            is_forced = _overlaps_forced(c["start"], c["end"])
            all_rows.append((c["start"], 0, {
                "kind": "REF", "ref": c, "sdh_txt": sdh_txt, "sup": best, "dt_ms": dt_ms,
                "is_placeholder": is_placeholder, "covered_by_top_lyric": cov_top, "forced_overlap": is_forced,
            }))
        for d in merged:
            if d["dlg_id"] not in used_dlgs and (d["end"] - d["start"]) >= 0.2:
                all_rows.append((d["start"], 1, {
                    "kind": "SUP_EXTRA", "ref": None, "sdh_txt": "", "sup": d, "dt_ms": None,
                    "is_placeholder": False, "covered_by_top_lyric": False,
                    "forced_overlap": _overlaps_forced(d["start"], d["end"]),
                }))
        all_rows.sort(key=lambda x: (x[0], x[1]))
    else:
        for d in merged:
            all_rows.append((d["start"], 0, {
                "kind": "SUP_ONLY", "ref": None, "sdh_txt": "", "sup": d, "dt_ms": None,
                "is_placeholder": False, "covered_by_top_lyric": False,
                "forced_overlap": _overlaps_forced(d["start"], d["end"]),
            }))

    # Probe video transfer & source_audio_lang upfront so pre-scan and batch rules have exact language context
    video_transfer = None
    source_audio_lang = "und"
    if args.video:
        try:
            vpr = probe_media_streams(Path(args.video))
            if vpr["video"]:
                video_transfer = vpr["video"][0].get("color_transfer", "")
            source_audio_lang = vpr["recommendations"]["source_audio_lang"]
        except Exception:
            pass

    color_range = analyze_pgs_color_range(pgs, box_cfg=box_cfg, video_transfer=video_transfer)
    y_p50_ref = color_range.get("y_p50")
    for d in merged:
        max_pal_y = max((v[0] for v in d["pal"].values() if v[3] >= 128), default=255)
        if d.get("has_nonbot") or max_pal_y < 100:
            ym = bottom_used_y_max(d["bot_objs"], d["pal"])
            d["bot_y_max"] = ym
            d["dark_bot_palette"] = bool(ym is not None and ym < 100 and (y_p50_ref is None or y_p50_ref >= 120))
        else:
            d["dark_bot_palette"] = False

    req_mode = str(getattr(args, "review_mode", "review") or "review").strip().lower()
    eff_mode = req_mode
    review_mode_fallback_note = None
    rapid_pkg = find_rapidocr()
    if eff_mode == "review" and not rapid_pkg:
        eff_mode = "full-vision"
        review_mode_fallback_note = (
            "rapidocr-onnxruntime is not installed; fell back from `review` to `full-vision`. "
            "Install via `pip install rapidocr-onnxruntime` to cut ~90% vision tokens."
        )

    # 2b. Optional 0-token local RapidOCR (with disk cache keyed by sup_sha256 + box_cfg)
    ocr_cache_key = compute_sup_ocr_cache_key(args.sup, box_cfg)
    ocr_cache_path = out_dir.parent / "ocr_cache.json"
    ocr_map: Dict[int, dict] = {}
    spot_use_tsv = (eff_mode == "spot") and bool(rapid_pkg) and (not bool(getattr(args, "spot_vision", False)))
    if eff_mode == "review" and merged:
        ocr_map = ocr_pgs_bottom_dialogues(merged, cache_path=ocr_cache_path, cache_key=ocr_cache_key)

    # 2c. Build complete ground-truth audit_index across 100% of aligned rows (independent of PNG rendering)
    per_page = args.per_page
    audit_index: List[dict] = []
    row_obj_by_idx: Dict[int, dict] = {}
    for r_i, (_, _, row) in enumerate(all_rows, 1):
        c = row["ref"]
        d = row["sup"]
        is_true_missing = (
            row["kind"] == "REF" and d is None
            and not row["is_placeholder"] and not row["covered_by_top_lyric"]
        )
        p_num_virtual = (r_i - 1) // per_page + 1
        entry = {
            "row_idx": r_i,
            "page": f"p{p_num_virtual:02d}.png" if eff_mode == "full-vision" else None,
            "kind": row["kind"],
            "ref_id": c["id"] if c else None,
            "ref_start": round(c["start"], 3) if c else None,
            "ref_tc": fmt_tc(c["start"]) if c else None,
            "ref_text": c["text"] if c else None,
            "sdh_text": row["sdh_txt"] or None,
            "sup_dlg_id": d["dlg_id"] if d else None,
            "sup_event_id": d["first_ev_id"] if d else None,
            "sup_start": round(d["start"], 3) if d else None,
            "sup_end": round(d["end"], 3) if d else None,
            "sup_tc": fmt_tc(d["start"]) if d else None,
            "dt_ms": row["dt_ms"],
            "missing_in_sup": is_true_missing,
            "covered_by_top_lyric": bool(row["covered_by_top_lyric"]),
            "forced_overlap": bool(row["forced_overlap"]),
            "dark_bot_palette": bool(d and d.get("dark_bot_palette")),
        }
        if d is not None and d.get("bot_y_max") is not None:
            entry["bot_y_max"] = d["bot_y_max"]
        if d is not None and d["dlg_id"] in ocr_map:
            om = ocr_map[d["dlg_id"]]
            entry.update({
                "ocr_zh": om["ocr_zh"],
                "ocr_en": om["ocr_en"],
                "ocr_text": om["ocr_text"],
                "ocr_min_conf": om["ocr_min_conf"],
                "low_ocr_conf": bool(om["low_ocr_conf"] or entry["dark_bot_palette"]),
            })
        elif entry["dark_bot_palette"]:
            entry["low_ocr_conf"] = True
        audit_index.append(entry)
        row_obj_by_idx[r_i] = row

    glossary_norm, glossary_disp = load_glossary(args.glossary) if args.glossary else ({}, {})

    # Extract cross-film watch_terms and run 0-token anomaly/gap/terminology pre-scan
    bsize = max(1, int(args.batch_size))
    batch_lines_tsv = max(40, int(getattr(args, "batch_lines", 900)))
    virtual_step = (per_page * bsize) if eff_mode == "full-vision" else batch_lines_tsv
    virt_rows_map: Dict[str, List[dict]] = {}
    virt_sec_map: Dict[str, List[dict]] = {}
    for vi in range(0, max(1, len(audit_index)), virtual_step):
        v_chunk = audit_index[vi : vi + virtual_step]
        vbid = f"B{vi // virtual_step + 1:02d}"
        virt_rows_map[vbid] = v_chunk
        if sec_ref_cues and v_chunk:
            t0_b = min((r["ref_start"] if r.get("ref_start") is not None else r.get("sup_start") or 0.0) for r in v_chunk)
            t1_b = max((r["ref_start"] if r.get("ref_start") is not None else r.get("sup_end") or 0.0) for r in v_chunk)
            virt_sec_map[vbid] = [
                {"row_idx": c["id"], "ref_text": c["text"]}
                for c in sec_ref_cues if t0_b - 1.0 <= c["start"] <= t1_b + 1.0
            ]
    per_batch_watch, global_watch = extract_cross_batch_watch_terms(
        virt_rows_map,
        glossary_display=glossary_disp,
        secondary_batch_rows_map=virt_sec_map or None,
    )
    prescan_summary = prescan_aligned_rows(
        audit_index,
        glossary_norm=glossary_norm,
        watch_terms=global_watch,
        ref_origin=ref_origin,
        source_audio_lang=source_audio_lang,
    )

    # 2d. 0-token deterministic auto-fixes (missing Latin diacritics when ref_origin=='text', stray HTML tags)
    autofix_edits: List[dict] = []
    autofix_path: Optional[Path] = None
    if eff_mode == "review" and not bool(getattr(args, "no_autofix", False)):
        autofix_edits = generate_deterministic_autofixes(audit_index, ref_origin=ref_origin, is_path_a=True)
        if autofix_edits:
            autofix_path = out_dir / "autofix_edits.json"
            autofix_path.write_text(json.dumps(autofix_edits, ensure_ascii=False, indent=2), encoding="utf-8")
    prescan_summary["autofix_edits_count"] = len(autofix_edits)

    # 3. Render PNG sheets ONLY when required by mode:
    #    - review: 0 full-film PNG sheets (compact TSV + later 1-2 PNG `proof-sheet`!)
    #    - spot (default w/ RapidOCR): fast subset RapidOCR on ONLY the ~40 sampled rows (~2.5s) -> 1 tiny TSV (0 PNGs!)
    #    - spot (--spot-vision or no RapidOCR): ONLY 1-2 stratified PNG sheets (`spot_p01.png`)
    #    - full-vision: all `p01.png..pNN.png` sheets
    #    - style-only: 0 review sheets
    font_sm = load_ui_font(17, bold=False)
    font_bd = load_ui_font(18, bold=True)
    row_h, width, hdr_h = 84, 1800, 38
    img_cache = {}
    pages: List[str] = []
    page_meta: List[dict] = []

    def _render_sheet_pages(selected_entries: Sequence[dict], file_prefix: str, title_label: str) -> Tuple[List[str], List[dict]]:
        out_pgs: List[str] = []
        out_meta: List[dict] = []
        tot_p = max(1, (len(selected_entries) + per_page - 1) // per_page)
        for p_idx in range(0, len(selected_entries), per_page):
            chunk_entries = selected_entries[p_idx : p_idx + per_page]
            p_num = p_idx // per_page + 1
            page_file = f"{file_prefix}{p_num:02d}.png"
            sh = Image.new("RGB", (width, hdr_h + row_h * len(chunk_entries)), (18, 22, 30))
            dr = ImageDraw.Draw(sh)
            dr.text(
                (12, 8),
                f"{Path(args.sup).name} — {title_label} {p_num:02d}/{tot_p:02d} ({p_idx + 1}..{p_idx + len(chunk_entries)}/{len(selected_entries)})",
                fill=(255, 220, 120), font=font_bd,
            )
            for ri, ent in enumerate(chunk_entries):
                row = row_obj_by_idx[ent["row_idx"]]
                y0 = hdr_h + ri * row_h
                is_true_missing = bool(ent["missing_in_sup"])
                bg = (26, 31, 42) if ri % 2 == 0 else (20, 24, 34)
                if row["kind"] == "SUP_EXTRA":
                    bg = (24, 34, 46)
                elif is_true_missing:
                    bg = (58, 20, 20)
                elif row["covered_by_top_lyric"]:
                    bg = (24, 32, 40)
                dr.rectangle([0, y0, width, y0 + row_h - 1], fill=bg)
                dr.line([0, y0, width, y0], fill=(48, 56, 70))
                ent["page"] = page_file

                c = row["ref"]
                d = row["sup"]
                forced_badge = " [NON-EN/FORCED]" if row["forced_overlap"] else ""
                spot_badge = f" [{ent['spot_reason']}]" if ent.get("spot_reason") else ""
                if row["kind"] == "REF":
                    if d:
                        sup_s = f"d{d['dlg_id']}(e{d['first_ev_id']}) {fmt_tc(d['start'])} dt={row['dt_ms']}ms{forced_badge}{spot_badge}"
                        col = (255, 205, 115) if row["forced_overlap"] else (130, 240, 150)
                    elif row["is_placeholder"]:
                        sup_s = f"REF PLACEHOLDER (-){spot_badge}"
                        col = (135, 145, 160)
                    elif row["covered_by_top_lyric"]:
                        sup_s = f"TOP-BAR LYRIC/NOTE{spot_badge}"
                        col = (130, 210, 255)
                    else:
                        sup_s = f"MISSING IN SUP!{forced_badge}{spot_badge}"
                        col = (255, 95, 95)
                    dr.text((8, y0 + 4), f"R#{c['id']:04d} {fmt_tc(c['start'])} | {sup_s}", fill=col, font=font_sm)
                    dr.text((8, y0 + 29), f"REF: {c['text'][:84]}", fill=(240, 245, 255), font=font_sm)
                    if row["sdh_txt"] and row["sdh_txt"] != c["text"]:
                        dr.text((8, y0 + 54), f"SDH: {row['sdh_txt'][:84]}", fill=(155, 195, 235), font=font_sm)
                else:
                    tag = "[SUP EXTRA]" if row["kind"] == "SUP_EXTRA" else "[SUP]"
                    dr.text((8, y0 + 4), f"{tag}{forced_badge}{spot_badge} d{d['dlg_id']}(e{d['first_ev_id']}) {fmt_tc(d['start'])} -> {fmt_tc(d['end'])} ({d['frame_count']}f)", fill=(255, 205, 115), font=font_sm)

                if d is not None:
                    key = d["dlg_id"]
                    if key not in img_cache:
                        im_b, _ = render_objs_rgba(d["bot_objs"], d["pal"])
                        sc = min(1.0, 975 / max(1, im_b.width), (row_h - 8) / max(1, im_b.height))
                        if sc < 1.0:
                            im_b = im_b.resize((max(1, int(im_b.width * sc)), max(1, int(im_b.height * sc))), Image.LANCZOS)
                        img_cache[key] = im_b
                    im_s = img_cache[key]
                    box = Image.new("RGB", (im_s.width + 6, im_s.height + 4), (36, 42, 54))
                    box.paste(im_s, (3, 2), im_s)
                    sh.paste(box, (810, y0 + (row_h - box.height) // 2))
            pp = out_dir / page_file
            sh.save(pp)
            out_pgs.append(str(pp.resolve()))
            t_first = chunk_entries[0].get("ref_tc") or chunk_entries[0].get("sup_tc") or "00:00:00.000"
            t_last = chunk_entries[-1].get("ref_tc") or chunk_entries[-1].get("sup_tc") or "00:00:00.000"
            out_meta.append({
                "page_num": p_num,
                "file": page_file,
                "path": str(pp.resolve()),
                "row_start": p_idx + 1,
                "row_end": p_idx + len(chunk_entries),
                "t_start": t_first,
                "t_end": t_last,
            })
        return out_pgs, out_meta

    spot_rows: List[dict] = []
    if eff_mode == "full-vision":
        pages, page_meta = _render_sheet_pages(audit_index, "p", "Audit Page")
    elif eff_mode == "spot":
        spot_rows = select_spot_check_rows(audit_index, target_samples=int(getattr(args, "spot_samples", 40)))
        if spot_use_tsv:
            # Fast subset OCR on ONLY the ~40 sampled rows (~2.5s locally) -> 0 vision tokens!
            dlg_by_id = {d["dlg_id"]: d for d in merged}
            need_dlgs = []
            seen_d: set = set()
            for sr in spot_rows:
                did = sr.get("sup_dlg_id")
                if did is not None and did not in ocr_map and did in dlg_by_id and did not in seen_d:
                    need_dlgs.append(dlg_by_id[did])
                    seen_d.add(did)
            if need_dlgs:
                sub_ocr = ocr_pgs_bottom_dialogues(need_dlgs, cache_path=ocr_cache_path, cache_key=ocr_cache_key)
                ocr_map.update(sub_ocr)
            idx_by_r = {r["row_idx"]: r for r in audit_index}
            for sr in spot_rows:
                did = sr.get("sup_dlg_id")
                if did is not None and did in ocr_map:
                    om = ocr_map[did]
                    upd = {
                        "ocr_zh": om["ocr_zh"], "ocr_en": om["ocr_en"], "ocr_text": om["ocr_text"],
                        "ocr_min_conf": om["ocr_min_conf"],
                        "low_ocr_conf": bool(om["low_ocr_conf"] or sr.get("dark_bot_palette")),
                    }
                    sr.update(upd)
                    if sr["row_idx"] in idx_by_r:
                        idx_by_r[sr["row_idx"]].update(upd)
        else:
            pages, page_meta = _render_sheet_pages(spot_rows, "spot_p", "Spot-Check Page")

    # 4. 0-Token Non-Bottom Ad / Marquee Classifier + Selective Ad-Confirmation PNGs
    max_ev_t = max((ev["start"] / 90000.0 for ev in pgs.events), default=0.0)
    nb_all_png = bool(getattr(args, "all_nonbot_png", False))
    nb_cls = classify_nonbot_samples(
        nonbot_samples,
        canvas=(cw, ch),
        total_dur_sec=max_ev_t,
        use_ocr=bool(rapid_pkg and not nb_all_png),
    )
    suggested_strip_path = out_dir / "suggested_strip_regions.json"
    suggested_strip_path.write_text(json.dumps(nb_cls["suggested_strip_regions"], ensure_ascii=False, indent=2), encoding="utf-8")
    nb_cls_path = out_dir / "nonbot_classification.json"
    nb_cls_path.write_text(json.dumps({k: v for k, v in nb_cls.items() if k != "classified_samples"} | {"samples": nb_cls["classified_samples"]}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render non-bottom confirmation PNGs ONLY for ad_candidate + uncertain samples when OCR succeeded (0 PNGs if all clean!)
    cls_by_idx = {c["sample_idx"]: c for c in nb_cls["classified_samples"]}
    if nb_cls["ocr_used"] and not nb_all_png:
        render_nb = [
            (i, nonbot_samples[i], cls_by_idx[i])
            for i in range(len(nonbot_samples))
            if cls_by_idx[i]["category"] in ("ad_candidate", "uncertain")
        ]
        nb_prefix = "nonbot_ad_confirm_p"
    else:
        render_nb = [(i, nonbot_samples[i], cls_by_idx[i]) for i in range(len(nonbot_samples))]
        nb_prefix = "nonbot_scan_p"

    nb_pages = []
    if render_nb:
        nb_per = 24
        for p_idx in range(0, len(render_nb), nb_per):
            chunk = render_nb[p_idx : p_idx + nb_per]
            p_num = p_idx // nb_per + 1
            sh = Image.new("RGB", (1800, 36 + 76 * len(chunk)), (18, 22, 30))
            dr = ImageDraw.Draw(sh)
            dr.text(
                (12, 8),
                f"Non-Bottom Ad / Uncertain Confirm Page {p_num} ({p_idx + 1}..{p_idx + len(chunk)}/{len(render_nb)}; clean FX auto-skipped={nb_cls['clean_fx_count']})",
                fill=(130, 225, 255), font=font_bd,
            )
            for ri, (_, s, cinfo) in enumerate(chunk):
                y0 = 36 + ri * 76
                is_ad = cinfo["category"] == "ad_candidate"
                bg = (52, 24, 26) if is_ad else ((26, 31, 42) if ri % 2 == 0 else (20, 24, 34))
                dr.rectangle([0, y0, 1800, y0 + 75], fill=bg)
                dr.line([0, y0, 1800, y0], fill=(48, 56, 70))
                tag = "[AD]" if is_ad else ("[CHECK]" if cinfo["category"] == "uncertain" else "[FX]")
                dr.text((10, y0 + 6), f"{tag} e{s['ev_id']}  {fmt_tc(s['start'])} -> {fmt_tc(s['end'])}", fill=(255, 130, 130) if is_ad else (255, 220, 120), font=font_sm)
                ocr_snip = (cinfo.get("ocr_text") or "")[:36]
                dr.text((10, y0 + 34), f"y={s['y_top']}..{s['y_bot']} {ocr_snip}", fill=(175, 200, 225), font=font_sm)
                im_nb, _ = render_objs_rgba(s["objs"], s["pal"])
                sc = min(1.0, 1340 / max(1, im_nb.width), 68 / max(1, im_nb.height))
                if sc < 1.0:
                    im_nb = im_nb.resize((max(1, int(im_nb.width * sc)), max(1, int(im_nb.height * sc))), Image.LANCZOS)
                box = Image.new("RGB", (im_nb.width + 6, im_nb.height + 4), (36, 42, 54))
                box.paste(im_nb, (3, 2), im_nb)
                sh.paste(box, (430, y0 + (76 - box.height) // 2))
            np_path = out_dir / f"{nb_prefix}{p_num:02d}.png"
            sh.save(np_path)
            nb_pages.append(str(np_path))

    # 5. Five-minute bucket timing drift summary
    drift_buckets = []
    if dts_all:
        max_t = max(t for t, _ in dts_all)
        for b0 in range(0, int(max_t) + 300, 300):
            vals = [dt for t, dt in dts_all if b0 <= t < b0 + 300]
            if vals:
                drift_buckets.append({
                    "min_range": f"{b0 // 60:02d}-{(b0 + 300) // 60:02d}m",
                    "n": len(vals),
                    "median_dt_ms": round(float(np.median(vals)), 1),
                    "p10_ms": round(float(np.percentile(vals, 10)), 1),
                    "p90_ms": round(float(np.percentile(vals, 90)), 1),
                })

    # 6. Forced event summary (+ optional ProofPGS cross-check; color_range computed earlier)
    forced_evs = [
        {"ev_id": ev["id"], "start": round(ev["start"] / 90000.0, 3), "tc": fmt_tc(ev["start"] / 90000.0)}
        for ev in pgs.events if ev.get("forced")
    ]

    proofpgs_out = None
    if args.proofpgs:
        pp_bin = find_proofpgs()
        if pp_bin:
            r_pp = subprocess.run(
                [pp_bin, str(args.sup), "--mode", "validate"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            proofpgs_out = {
                "rc": r_pp.returncode,
                "stdout": r_pp.stdout.strip()[:1200],
                "stderr": r_pp.stderr.strip()[:400],
            }
        else:
            proofpgs_out = {"status": "not_installed", "hint": "pip install proofpgs"}

    # 7. Write ground-truth audit_index.json + mode-appropriate batches_in/ + review_batches.json
    index_path = out_dir / "audit_index.json"
    index_path.write_text(json.dumps(audit_index, ensure_ascii=False, indent=2), encoding="utf-8")

    batches_in_dir = out_dir / "batches_in"
    batches_out_dir = out_dir / "batches_out"
    batches_in_dir.mkdir(parents=True, exist_ok=True)
    batches_out_dir.mkdir(parents=True, exist_ok=True)

    extra_review_notes = build_review_rules(ref_origin, source_audio_lang, bool(forced_cues))

    batches: List[dict] = []
    tsv_paths: List[str] = []
    skip_trivial_flag = not bool(getattr(args, "no_skip_trivial", False))
    if eff_mode == "review":
        batches, tsv_paths = write_compact_tsv_batches(
            rows=audit_index,
            batches_in_dir=batches_in_dir,
            batches_out_dir=batches_out_dir,
            review_mode="review",
            lines_per_batch=batch_lines_tsv,
            source_audio_lang=source_audio_lang,
            ref_origin=ref_origin,
            ref_lang=ref_lang,
            glossary_disp=glossary_disp,
            review_rules=extra_review_notes,
            prescan_summary=prescan_summary,
            is_path_a=True,
            page_prefix="tsv",
            skip_trivial=skip_trivial_flag,
        )
        protocol_text = (
            "ULTRA-LOW-TOKEN 100% FULL-FILM REVIEW: Dispatch 1 `flash` subagent per self-contained TSV batch (2-3 batches/film). "
            "Subagent reads ONLY `tsv_path` (all metadata/glossary/rules are in `#` header), writes sparse `edits`/`inserts` using `row_idx`, "
            "then run `merge-batches` -> `proof-sheet` (1-2 PNGs) -> `clip` (disputed only) -> `build-plan`."
        )
    elif eff_mode == "spot":
        if spot_use_tsv:
            batches, tsv_paths = write_compact_tsv_batches(
                rows=spot_rows,
                batches_in_dir=batches_in_dir,
                batches_out_dir=batches_out_dir,
                review_mode="spot",
                lines_per_batch=max(len(spot_rows), 100),
                source_audio_lang=source_audio_lang,
                ref_origin=ref_origin,
                ref_lang=ref_lang,
                glossary_disp=glossary_disp,
                review_rules=extra_review_notes,
                prescan_summary=prescan_summary,
                is_path_a=True,
                page_prefix="spot_tsv",
                skip_trivial=False,
            )
            protocol_text = (
                "ULTRA-FAST TEXT SPOT-CHECK (0 spot PNGs!): Inspect ONLY `B01_spot.tsv` directly in main context (0 subagents). "
                "Write `B01_output.json` (`status:'done'`) and run `merge-batches`. >=3 serious defects (or >=8% rate) triggers `SPOT_ESCALATE_TO_REVIEW` (exit 2)."
            )
        else:
            b_pages = [m["file"] for m in page_meta]
            b_paths = [m["path"] for m in page_meta]
            bid = "B01"
            in_p = batches_in_dir / f"{bid}_input.json"
            out_p_b = batches_out_dir / f"{bid}_output.json"
            in_doc = {
                "batch_id": bid,
                "pages": b_pages,
                "page_paths": b_paths,
                "review_mode": "spot",
                "output_path": str(out_p_b.resolve()),
                "spot_sampled_rows_count": len(spot_rows),
                "total_film_rows": len(audit_index),
                "escalation_threshold": {"max_defects": 3, "max_defect_rate": 0.08},
                "source_audio_lang": source_audio_lang,
                "ref_origin": ref_origin,
                "ref_lang": ref_lang,
                "glossary": glossary_disp,
                "review_rules": extra_review_notes,
            }
            in_p.write_text(json.dumps(in_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            batches.append({
                "batch_id": bid,
                "pages": b_pages,
                "page_paths": b_paths,
                "input_json": str(in_p.resolve()),
                "output_json": str(out_p_b.resolve()),
                "rows_count": len(spot_rows),
                "t_start": page_meta[0]["t_start"] if page_meta else "00:00:00.000",
                "t_end": page_meta[-1]["t_end"] if page_meta else "00:00:00.000",
                "status": "pending",
                "edits": [],
                "inserts": [],
                "terms": [],
                "notes": "",
            })
            protocol_text = (
                "FAST STRATIFIED VISUAL SPOT-CHECK: Inspect ONLY the 1-2 `spot_p*.png` sheets directly in main context (0 subagents). "
                "Write `B01_output.json` (`status: 'done'`) and run `merge-batches`. >=3 serious defects (or >=8% rate) triggers `SPOT_ESCALATE_TO_REVIEW` (exit 2)."
            )
    elif eff_mode == "full-vision":
        rows_by_page: Dict[str, List[dict]] = {}
        for r_it in audit_index:
            rows_by_page.setdefault(r_it["page"], []).append(r_it)
        for bi in range(0, len(page_meta), bsize):
            chunk_m = page_meta[bi : bi + bsize]
            bid = f"B{bi // bsize + 1:02d}"
            b_pages = [m["file"] for m in chunk_m]
            b_paths = [m["path"] for m in chunk_m]
            b_rows = [r for pg in b_pages for r in rows_by_page.get(pg, [])]
            in_p = batches_in_dir / f"{bid}_input.json"
            out_p_b = batches_out_dir / f"{bid}_output.json"
            b_watch = per_batch_watch.get(bid, [])
            compact_rows = [_compact_audit_row(r) for r in b_rows]
            forced_cnt_b = sum(1 for r in b_rows if r.get("forced_overlap"))
            in_doc = {
                "batch_id": bid,
                "pages": b_pages,
                "page_paths": b_paths,
                "review_mode": "full-vision",
                "output_path": str(out_p_b.resolve()),
                "t_start": chunk_m[0]["t_start"],
                "t_end": chunk_m[-1]["t_end"],
                "source_audio_lang": source_audio_lang,
                "ref_origin": ref_origin,
                "ref_lang": ref_lang,
                "forced_overlap_rows_count": forced_cnt_b,
                "glossary": glossary_disp,
                "watch_terms": b_watch,
                "review_rules": extra_review_notes,
                "term_reporting_rule": (
                    "MANDATORY: Report EVERY proper noun, character/place/org/weapon name, and EVERY hit of `watch_terms` "
                    "or `glossary` observed in this batch inside `terms` (with exact current Chinese `zh`), EVEN IF you do not edit that line. "
                    "If the SAME term has >= 2 different translations WITHIN this batch, report EVERY distinct variant occurrence (not just the first)."
                ),
                "rows": compact_rows,
                "output_schema": {
                    "batch_id": bid,
                    "pages": b_pages,
                    "status": "done",
                    "edits": [
                        {"ref_id": 123, "sup_event_id": 456, "start_sec": "00:12:34.500", "zh": "修改后中文", "en": "Original English.", "verify_kind": "mistranslation|typo|term|diacritic|polish|disputed", "note": "原因简述"}
                    ],
                    "inserts": [
                        {"start_sec": "00:12:40.000", "end_sec": "00:12:42.000", "zh": "补录中文", "en": "Missing English.", "note": "漏译补录"}
                    ],
                    "terms": [
                        {"term": "Oscorp", "zh": "奥斯本工业", "ref_id": 123, "sup_event_id": 456, "start_sec": "00:12:34.500"}
                    ],
                    "notes": "",
                },
            }
            in_p.write_text(json.dumps(in_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            batches.append({
                "batch_id": bid,
                "pages": b_pages,
                "page_paths": b_paths,
                "input_json": str(in_p.resolve()),
                "output_json": str(out_p_b.resolve()),
                "row_range": [chunk_m[0]["row_start"], chunk_m[-1]["row_end"]],
                "t_start": chunk_m[0]["t_start"],
                "t_end": chunk_m[-1]["t_end"],
                "watch_terms": b_watch,
                "status": "pending",
                "edits": [],
                "inserts": [],
                "terms": [],
                "notes": "",
            })
        protocol_text = (
            "FULL-VISION LEGACY MODE: Dispatch one fresh-context subagent per batch (3-5 sheets each). Each subagent reads ONLY "
            "`input_json` + its `page_paths`, reports `edits`, `inserts`, AND `terms`, and writes `output_json` with status='done'."
        )
    else:
        protocol_text = (
            "STYLE-ONLY MODE: Skipped translation review sheets/batches. Inspect `font_specimen.png` & `nonbot_scan_p*.png`, "
            "then proceed directly to `pgs_patch.py build` with zero-edit palette/retypeset/strip plan."
        )

    prescan_path = out_dir / "prescan_summary.json"
    prescan_path.write_text(json.dumps(prescan_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # Re-write audit_index.json after spot subset OCR & autofix flags were populated
    index_path.write_text(json.dumps(audit_index, ensure_ascii=False, indent=2), encoding="utf-8")

    batches_path = out_dir / "review_batches.json"
    batches_doc = {
        "sup": str(Path(args.sup).resolve()),
        "ref": str(Path(args.ref).resolve()) if args.ref else None,
        "forced_ref": str(Path(args.forced_ref).resolve()) if getattr(args, "forced_ref", None) else None,
        "secondary_ref": str(Path(args.secondary_ref).resolve()) if getattr(args, "secondary_ref", None) else None,
        "review_mode": eff_mode,
        "spot_format": ("tsv" if spot_use_tsv else "png") if eff_mode == "spot" else None,
        "ocr_performed": bool(ocr_map),
        "ocr_backend": rapid_pkg if ocr_map else None,
        "source_audio_lang": source_audio_lang,
        "ref_origin": ref_origin,
        "audit_index": str(index_path.resolve()),
        "prescan_summary": str(prescan_path.resolve()),
        "autofix_edits": str(autofix_path.resolve()) if autofix_path else None,
        "autofix_edits_count": len(autofix_edits),
        "skipped_trivial_rows_count": prescan_summary.get("skipped_trivial_rows_count", 0),
        "suggested_strip_regions": str(suggested_strip_path.resolve()),
        "calibrated_dialogue_box": cal_box,
        "glossary_path": str(Path(args.glossary).resolve()) if args.glossary else None,
        "glossary": glossary_disp,
        "cross_batch_watch_terms_count": len(global_watch),
        "cross_batch_watch_terms": global_watch,
        "total_pages": len(page_meta) if (eff_mode == "full-vision" or (eff_mode == "spot" and not spot_use_tsv)) else len(batches),
        "spot_sampled_rows_count": len(spot_rows) if eff_mode == "spot" else None,
        "escalation_threshold": {"max_defects": 3, "max_defect_rate": 0.08} if eff_mode == "spot" else None,
        "per_page": per_page,
        "batch_size": bsize if eff_mode == "full-vision" else 1,
        "batch_lines": batch_lines_tsv if eff_mode == "review" else None,
        "batches_in_dir": str(batches_in_dir.resolve()),
        "batches_out_dir": str(batches_out_dir.resolve()),
        "protocol": protocol_text,
        "batches": batches,
    }
    batches_path.write_text(json.dumps(batches_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    flat_mixed = find_flattened_mixed_events(pgs, box_cfg=box_cfg)

    # 8. Export 1:1 native-resolution font specimen sheet (for Agent font/typeset triage: 方正粗圆 vs non-spec font)
    font_specimen_path: Optional[Path] = None
    font_diag: dict = {"specimen_png": None, "samples_count": 0, "median_bbox_h_px": None, "recommended_retypeset_check": False}
    if merged:
        spec_picks = []
        # Prefer medium/wide lines spanning the film (20%..80% of film to avoid title cards)
        pool = [d for d in merged if len(d["bot_objs"]) >= 1]
        if pool:
            idxs_sp = sorted(set(int(i) for i in np.linspace(max(0, len(pool) // 10), max(0, len(pool) - 1 - len(pool) // 10), min(6, len(pool)))))
            for si in idxs_sp:
                d_sp = pool[si]
                im_sp, bb_sp = render_objs_rgba(d_sp["bot_objs"], d_sp["pal"])
                spec_picks.append((d_sp, im_sp, bb_sp))
        if spec_picks:
            sp_w = max(1200, min(1920, max(im.width for _, im, _ in spec_picks) + 60))
            sp_row_h = max(140, min(260, max(im.height for _, im, _ in spec_picks) + 46))
            sp_im = Image.new("RGB", (sp_w, 42 + sp_row_h * len(spec_picks)), (18, 22, 30))
            dr_sp = ImageDraw.Draw(sp_im)
            dr_sp.text(
                (14, 10),
                f"1:1 Native Font Specimen — Check if 方正粗圆_GBK (75/50) or non-spec font requiring retypeset_mode='all_bottom_dialogue'",
                fill=(140, 255, 190), font=font_bd,
            )
            for ri, (d_sp, im_sp, bb_sp) in enumerate(spec_picks):
                y0 = 42 + ri * sp_row_h
                dr_sp.rectangle([0, y0, sp_w, y0 + sp_row_h - 1], fill=(24, 28, 38) if ri % 2 == 0 else (20, 24, 34))
                dr_sp.line([0, y0, sp_w, y0], fill=(52, 60, 74))
                dr_sp.text(
                    (14, y0 + 6),
                    f"d{d_sp['dlg_id']}(e{d_sp['first_ev_id']}) {fmt_tc(d_sp['start'])}  bbox={bb_sp}  size={im_sp.width}x{im_sp.height}px  objs={len(d_sp['bot_objs'])}",
                    fill=(255, 220, 120), font=font_sm,
                )
                # Paste 1:1 (only downscale if wider than canvas)
                im_show = im_sp
                if im_show.width > sp_w - 28 or im_show.height > sp_row_h - 36:
                    sc_sp = min((sp_w - 28) / max(1, im_show.width), (sp_row_h - 36) / max(1, im_show.height))
                    im_show = im_show.resize((max(1, int(im_show.width * sc_sp)), max(1, int(im_show.height * sc_sp))), Image.LANCZOS)
                bg_sp = Image.new("RGB", (im_show.width + 8, im_show.height + 6), (36, 42, 54))
                bg_sp.paste(im_show, (4, 3), im_show)
                sp_im.paste(bg_sp, (14, y0 + 30))
            font_specimen_path = out_dir / "font_specimen.png"
            sp_im.save(font_specimen_path)
            med_h = int(round(float(np.median(h_vals)))) if h_vals else None
            med_y2 = int(round(float(np.median(y2_vals)))) if y2_vals else None
            med_rgb_sp = [int(round(x)) for x in np.median(fill_rgbs, axis=0)] if fill_rgbs else None
            # At 1080p, canonical bilingual 方正粗圆_GBK 75/50 is ~100-130px tall; single-line CJK is ~55-75px
            scale_1080 = ch / 1080.0
            med_h_1080 = round(med_h / scale_1080, 1) if (med_h is not None and scale_1080 > 0) else None
            font_sig = {
                "canvas": [cw, ch],
                "median_bbox_h_px": med_h,
                "median_y2_px": med_y2,
                "median_fill_rgb": med_rgb_sp,
            }
            matches_season_baseline = False
            season_baseline_ep = None
            sm_cand = getattr(args, "season_manifest", None)
            if not sm_cand:
                auto_sm = out_dir.resolve().parent.parent / "season_manifest.json"
                if auto_sm.is_file():
                    sm_cand = str(auto_sm)
            if sm_cand and Path(sm_cand).is_file():
                try:
                    sm_doc = json.loads(Path(sm_cand).read_text(encoding="utf-8-sig"))
                    fb = sm_doc.get("season_font_baseline")
                    if (
                        isinstance(fb, dict)
                        and fb.get("canvas") == [cw, ch]
                        and fb.get("median_bbox_h_px") is not None and med_h is not None
                        and fb.get("median_y2_px") is not None and med_y2 is not None
                        and abs(int(fb["median_bbox_h_px"]) - med_h) <= 4
                        and abs(int(fb["median_y2_px"]) - med_y2) <= 3
                    ):
                        rgb_b = fb.get("median_fill_rgb")
                        rgb_ok = True if (not rgb_b or not med_rgb_sp) else max(abs(a - b) for a, b in zip(rgb_b, med_rgb_sp)) <= 8
                        if rgb_ok:
                            matches_season_baseline = True
                            season_baseline_ep = fb.get("episode")
                except Exception:
                    pass
            font_diag = {
                "specimen_png": str(font_specimen_path.resolve()),
                "samples_count": len(spec_picks),
                "median_bbox_h_px": med_h,
                "median_bbox_h_1080_norm": med_h_1080,
                "font_signature": font_sig,
                "matches_season_baseline": matches_season_baseline,
                "season_baseline_episode": season_baseline_ep,
                "note": (
                    f"Matches confirmed season baseline ({season_baseline_ep}); safe to skip re-reading font_specimen.png."
                    if matches_season_baseline
                    else (
                        "Inspect font_specimen.png at 1:1. If already 方正粗圆_GBK 75/50, use default retypeset_mode='edits_only' "
                        "(lossless PDS remap). If non-方正粗圆 font (e.g. Source Han Sans / SimHei / Traditional BD PGS), "
                        "use retypeset_mode='all_bottom_dialogue' + retypeset_source to rebuild all bottom lines while keeping 100% top FX."
                    )
                ),
            }

    stats = {
        "status": "REVIEW" if (color_range.get("classification") == "HDR_PQ_LIKELY" or flat_mixed) else "PASS",
        "review_mode": eff_mode,
        "review_mode_fallback_note": review_mode_fallback_note,
        "ocr_performed": bool(ocr_map),
        "ocr_low_conf_count": sum(1 for v in ocr_map.values() if v.get("low_ocr_conf")) if ocr_map else 0,
        "sup": str(Path(args.sup).resolve()),
        "canvas": [cw, ch],
        "fr_code": hex(pgs.fr_code),
        "source_audio_lang": source_audio_lang,
        "ref_origin": ref_origin,
        "total_events": len(pgs.events),
        "forced_events_count": len(forced_evs),
        "forced_events_sample": forced_evs[:20],
        "forced_overlap_rows_count": sum(1 for r in audit_index if r.get("forced_overlap")),
        "merged_bottom_dialogues": len(merged),
        "ref_cues": len(ref_cues),
        "missing_in_sup_count": len(missing_ref),
        "placeholder_ref_skipped": placeholder_ref_skipped,
        "top_lyric_covered_count": top_lyric_covered_count,
        "missing_in_sup": missing_ref,
        "nonbot_clusters": len(nonbot_samples),
        "nonbot_ad_summary": {
            "ocr_used": nb_cls["ocr_used"],
            "ad_candidates_count": nb_cls["ad_candidates_count"],
            "uncertain_count": nb_cls["uncertain_count"],
            "clean_fx_count": nb_cls["clean_fx_count"],
            "suggested_strip_regions_count": len(nb_cls["suggested_strip_regions"]),
        },
        "flattened_mixed_count": len(flat_mixed),
        "flattened_mixed_sample": flat_mixed[:10],
        "calibrated_dialogue_box": cal_box,
        "font_diagnostics": font_diag,
        "prescan_counts": {
            k: prescan_summary.get(k, 0) for k in (
                "missing_gaps_count", "forced_overlap_count", "length_anomalies_count",
                "text_glitches_count", "low_ocr_rows_count", "dark_bot_palette_count",
                "glossary_drifts_count", "suspected_term_splits_count",
                "autofix_edits_count", "skipped_trivial_rows_count",
            )
        },
        "bottom_geometry": {
            "y1_p5_p50_p95": [int(np.percentile(y1_vals, p)) for p in (5, 50, 95)] if y1_vals else [],
            "y2_p5_p50_p95": [int(np.percentile(y2_vals, p)) for p in (5, 50, 95)] if y2_vals else [],
            "h_p5_p50_p95": [int(np.percentile(h_vals, p)) for p in (5, 50, 95)] if h_vals else [],
        },
        "median_fill_rgb": [int(round(x)) for x in np.median(fill_rgbs, axis=0)] if fill_rgbs else None,
        "color_range_diagnosis": color_range,
        "proofpgs_validate": proofpgs_out,
        "colored_bottom_samples": colored_bot_evs[:20],
        "drift_buckets_5min": drift_buckets,
        "artifacts": {
            "audit_summary": str((out_dir / "audit_summary.json").resolve()),
            "audit_index": str(index_path.resolve()),
            "prescan_summary": str(prescan_path.resolve()),
            "autofix_edits": str(autofix_path.resolve()) if autofix_path else None,
            "suggested_strip_regions": str(suggested_strip_path.resolve()),
            "nonbot_classification": str(nb_cls_path.resolve()),
            "review_batches": str(batches_path.resolve()),
            "font_specimen": str(font_specimen_path.resolve()) if font_specimen_path else None,
            "batches_in_dir": str(batches_in_dir.resolve()),
            "batches_out_dir": str(batches_out_dir.resolve()),
            "tsv_batches": tsv_paths,
            "audit_pages_count": len(pages),
            "spot_pages": pages if eff_mode == "spot" else [],
            "nonbot_pages": [str(Path(p).resolve()) for p in nb_pages],
        },
        "audit_pages": pages,
        "nonbot_pages": nb_pages,
        "review_batches_path": str(batches_path.resolve()),
        "review_batches_count": len(batches),
        "cross_batch_watch_terms_count": len(global_watch),
        "cross_batch_watch_terms_top": [w["term"] for w in global_watch[:25]],
    }
    stats_path = out_dir / "audit_summary.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        compact = {
            k: v for k, v in stats.items()
            if k not in ("audit_pages", "nonbot_pages", "missing_in_sup", "forced_events_sample", "colored_bottom_samples", "drift_buckets_5min", "cross_batch_watch_terms_top")
        }
        emit_agent_json(compact)
        return
    print(f"Audit complete [mode={eff_mode}] -> {out_dir}")
    print(f"  Canvas={cw}x{ch} fr={hex(pgs.fr_code)} | Events={len(pgs.events)} (forced={len(forced_evs)}) | MergedBottom={len(merged)} | Ref={len(ref_cues)} | Missing={len(missing_ref)}")
    print(
        f"  Median Fill RGB={stats['median_fill_rgb']} | Range={color_range['classification']} "
        f"(Y_p50={color_range.get('y_p50')}, PQ_p95={color_range.get('pq_p95_nits')} nits)"
    )
    if review_mode_fallback_note:
        print(f"  [MODE FALLBACK] {review_mode_fallback_note}")
    if ocr_map:
        print(f"  Local RapidOCR: {len(ocr_map)} dialogues OCR'd (low_conf={stats['ocr_low_conf_count']}) | TSV batches={len(tsv_paths)}")
    print(f"  0-Token Pre-scan: {stats['prescan_counts']}")
    if color_range.get("warning"):
        print(f"  [COLOR WARNING] {color_range['warning']}")
    if flat_mixed:
        print(f"  [FLAT_MIXED WARNING] Detected {len(flat_mixed)} single-ODS flattened mixed events; run `pgs_fx_check.py split-mixed` before build.")
    if eff_mode == "full-vision" and bsize > 5:
        print(f"  [REVIEW WARNING] --batch-size={bsize} > 5 may dilute mid/late-section attention; 3-5 sheets/batch is recommended.")
    print(f"  Review batches: {len(batches)} batch(es) -> {batches_path}")
    print(f"  Ground-truth index -> {index_path} | Pre-scan -> {prescan_path}")
    print(f"  ColoredBottomSamples={len(colored_bot_evs)} | NonBotClusters={len(nonbot_samples)}")
    print(f"  Geometry: {stats['bottom_geometry']}")
    if drift_buckets:
        print("  5-min dt (ref - sup) median ms:", ", ".join(f"{b['min_range']}:{b['median_dt_ms']}ms" for b in drift_buckets))


# ------------------ Subcommand: proof-sheet (Selective Bitmap Confirmation for OCR Review) ------------------
def cmd_proof_sheet(args: argparse.Namespace) -> None:
    """Render ONLY 1-2 original SUP bitmap confirmation sheets for edits, inserts, low-OCR rows,
    and a small stratified sanity check. Eliminates 100% of OCR false positives while cutting ~95% vision tokens.
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pgs = FastPgs(args.sup)
    cw, ch = pgs.canvas

    mf = json.loads(Path(args.merged).read_text(encoding="utf-8-sig")) if args.merged else {}
    cal_box = mf.get("calibrated_dialogue_box")
    if isinstance(cal_box, dict) and cal_box.get("calibrated"):
        box_cfg = {k: cal_box[k] for k in DEFAULT_DIALOGUE_BOX.keys() if k in cal_box}
    else:
        cal_auto = calibrate_dialogue_box(pgs)
        box_cfg = {k: cal_auto[k] for k in DEFAULT_DIALOGUE_BOX.keys() if k in cal_auto}

    merged_dlgs = group_bottom_dialogues(pgs, box_cfg)
    ev_id_to_dlg: Dict[int, dict] = {eid: d for d in merged_dlgs for eid in d["ev_ids"]}

    # Load audit_index.json (if available) to look up OCR text, ref_text & low_ocr_conf rows
    audit_rows: List[dict] = []
    idx_p = None
    if args.audit_dir:
        cand = Path(args.audit_dir) / "audit_index.json"
        if cand.is_file():
            idx_p = cand
    elif mf.get("manifest"):
        cand = Path(mf["manifest"]).parent / "audit_index.json"
        if cand.is_file():
            idx_p = cand
    if idx_p is not None:
        audit_rows = json.loads(idx_p.read_text(encoding="utf-8-sig"))

    row_by_ev = {int(r["sup_event_id"]): r for r in audit_rows if r.get("sup_event_id") is not None}
    row_by_ref = {int(r["ref_id"]): r for r in audit_rows if r.get("ref_id") is not None}
    ref_by_id = {c["id"]: c for c in parse_ref_sub(args.ref)} if args.ref else {}

    def _find_dlg(ev_id=None, ref_id=None, start_sec=None) -> Optional[dict]:
        if ev_id is not None and int(ev_id) in ev_id_to_dlg:
            return ev_id_to_dlg[int(ev_id)]
        if ref_id is not None and int(ref_id) in row_by_ref:
            se = row_by_ref[int(ref_id)].get("sup_event_id")
            if se is not None and int(se) in ev_id_to_dlg:
                return ev_id_to_dlg[int(se)]
        t_q = None
        if start_sec is not None:
            try:
                t_q = parse_tc_or_sec(str(start_sec))
            except Exception:
                t_q = None
        if t_q is None and ref_id is not None and int(ref_id) in ref_by_id:
            t_q = ref_by_id[int(ref_id)]["start"]
        if t_q is not None and merged_dlgs:
            best = min(merged_dlgs, key=lambda d: abs(d["start"] - t_q))
            if abs(best["start"] - t_q) <= 2.5:
                return best
        return None

    proof_items: List[dict] = []
    seen_dlgs: set = set()

    # 1. ALL proposed edits (highest priority: verify OCR didn't hallucinate a typo!)
    for idx_e, ed in enumerate(mf.get("edits", [])):
        dlg = _find_dlg(ed.get("sup_event_id"), ed.get("ref_id"), ed.get("start_sec"))
        ar = row_by_ev.get(dlg["first_ev_id"]) if dlg else (row_by_ref.get(int(ed["ref_id"])) if ed.get("ref_id") is not None else None)
        if dlg:
            seen_dlgs.add(dlg["dlg_id"])
        proof_items.append({
            "category": "EDIT",
            "index": idx_e,
            "badge": f"EDIT#{idx_e} | {ed.get('verify_kind', 'edit')}",
            "color": (255, 220, 110),
            "bg": (34, 34, 24),
            "dlg": dlg,
            "sup_event_id": dlg["first_ev_id"] if dlg else ed.get("sup_event_id"),
            "ref_id": ed.get("ref_id") or (ar.get("ref_id") if ar else None),
            "tc": fmt_tc(dlg["start"]) if dlg else str(ed.get("start_sec") or "?"),
            "ref_text": (ar.get("ref_text") if ar else "") or (ref_by_id[int(ed["ref_id"])]["text"] if ed.get("ref_id") is not None and int(ed["ref_id"]) in ref_by_id else ""),
            "ocr_text": (ar.get("ocr_text") if ar else "") or "",
            "proposed_zh": ed.get("zh", ""),
            "proposed_en": ed.get("en", ""),
            "note": ed.get("note", ""),
        })

    # 2. ALL proposed inserts (show nearest SUP neighbor so Agent confirms line is truly missing)
    for idx_i, ins in enumerate(mf.get("inserts", [])):
        t_q = parse_tc_or_sec(str(ins["start_sec"])) if ins.get("start_sec") is not None else 0.0
        dlg = min(merged_dlgs, key=lambda d: abs(d["start"] - t_q)) if merged_dlgs else None
        proof_items.append({
            "category": "INSERT",
            "index": idx_i,
            "badge": f"INSERT#{idx_i} CHECK (nearest SUP shown)",
            "color": (255, 110, 110),
            "bg": (50, 22, 24),
            "dlg": dlg,
            "sup_event_id": dlg["first_ev_id"] if dlg else None,
            "ref_id": ins.get("ref_id"),
            "tc": fmt_tc(t_q),
            "ref_text": ins.get("en", ""),
            "ocr_text": f"nearest SUP at {fmt_tc(dlg['start'])}" if dlg else "none",
            "proposed_zh": ins.get("zh", ""),
            "proposed_en": ins.get("en", ""),
            "note": ins.get("note", "漏译补录"),
        })

    # 3. Palette-starved dark bottom dialogues (always included first!) + Low-OCR-confidence rows
    dark_cands = [
        r for r in audit_rows
        if r.get("dark_bot_palette") and r.get("sup_dlg_id") not in seen_dlgs and r.get("sup_event_id") in ev_id_to_dlg
    ]
    low_ocr_cands = [
        r for r in audit_rows
        if r.get("low_ocr_conf") and not r.get("dark_bot_palette")
        and r.get("sup_dlg_id") not in seen_dlgs and r.get("sup_event_id") in ev_id_to_dlg
    ]
    low_ocr_cands.sort(key=lambda r: (bool(str(r.get("ocr_zh") or "").strip()), float(r.get("ocr_min_conf", 0.0))))
    for r in dark_cands + low_ocr_cands[: max(0, int(args.max_low_ocr))]:
        dlg = ev_id_to_dlg[int(r["sup_event_id"])]
        if dlg["dlg_id"] in seen_dlgs:
            continue
        seen_dlgs.add(dlg["dlg_id"])
        is_dark = bool(r.get("dark_bot_palette"))
        proof_items.append({
            "category": "LOW_OCR",
            "dark_bot_palette": is_dark,
            "index": None,
            "badge": f"DARK_BOT_PALETTE Y_max={r.get('bot_y_max', '?')}" if is_dark else f"LOW_OCR conf={r.get('ocr_min_conf', 0.0):.2f}",
            "color": (255, 145, 90) if is_dark else (125, 225, 255),
            "bg": (52, 28, 18) if is_dark else (22, 32, 44),
            "dlg": dlg,
            "sup_event_id": dlg["first_ev_id"],
            "ref_id": r.get("ref_id"),
            "tc": fmt_tc(dlg["start"]),
            "ref_text": str(r.get("ref_text") or ""),
            "ocr_text": str(r.get("ocr_text") or ""),
            "proposed_zh": "",
            "proposed_en": "",
            "note": "palette-starved dark bottom text; re-render via add_edit" if is_dark else "verify original bitmap against OCR",
        })

    # 4. Small evenly-spaced sanity check across surviving lines
    n_sanity = max(0, int(args.sanity_samples))
    if n_sanity > 0 and merged_dlgs:
        avail_d = [d for d in merged_dlgs if d["dlg_id"] not in seen_dlgs]
        if avail_d:
            s_idxs = sorted(set(int(i) for i in np.linspace(0, len(avail_d) - 1, min(n_sanity, len(avail_d)))))
            for si in s_idxs:
                dlg = avail_d[si]
                ar = row_by_ev.get(dlg["first_ev_id"])
                proof_items.append({
                    "category": "SANITY",
                    "index": None,
                    "badge": "SANITY SAMPLE",
                    "color": (175, 200, 185),
                    "bg": (24, 28, 36),
                    "dlg": dlg,
                    "sup_event_id": dlg["first_ev_id"],
                    "ref_id": ar.get("ref_id") if ar else None,
                    "tc": fmt_tc(dlg["start"]),
                    "ref_text": str(ar.get("ref_text") or "") if ar else "",
                    "ocr_text": str(ar.get("ocr_text") or "") if ar else "",
                    "proposed_zh": "",
                    "proposed_en": "",
                    "note": "OCR accuracy sanity check",
                })

    # Render crisp compact bitmap confirmation sheets (trimmed empty margins, ~40% fewer pixels)
    font_sm = load_ui_font(15, bold=False)
    font_bd = load_ui_font(17, bold=True)
    per_page = max(5, int(args.per_page))
    row_h, width, hdr_h = 82, 1420, 36
    proof_pages: List[str] = []
    proof_index: List[dict] = []
    tot_p = max(1, (len(proof_items) + per_page - 1) // per_page)

    def _clip_proof_txt(draw_obj: ImageDraw.ImageDraw, text: str, font_obj, max_px: int = 560) -> str:
        s = str(text or "").replace("\n", " ")
        try:
            if draw_obj.textlength(s, font=font_obj) <= max_px:
                return s
            lo, hi = 0, len(s)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if draw_obj.textlength(s[:mid] + "…", font=font_obj) <= max_px:
                    lo = mid
                else:
                    hi = mid - 1
            return (s[:lo] + "…") if lo > 0 else "…"
        except Exception:
            return s[:56] + ("…" if len(s) > 56 else "")

    for p_idx in range(0, len(proof_items), per_page):
        chunk = proof_items[p_idx : p_idx + per_page]
        p_num = p_idx // per_page + 1
        p_file = f"proof_p{p_num:02d}.png"
        sh = Image.new("RGB", (width, hdr_h + row_h * len(chunk)), (18, 22, 30))
        dr = ImageDraw.Draw(sh)
        dr.text(
            (10, 8),
            f"{Path(args.sup).name} — Bitmap Proof {p_num:02d}/{tot_p:02d} (Verify real SUP bitmap vs OCR/Edit; drop OCR false positives)",
            fill=(140, 255, 190), font=font_bd,
        )
        for ri, it in enumerate(chunk):
            y0 = hdr_h + ri * row_h
            dr.rectangle([0, y0, width, y0 + row_h - 1], fill=it["bg"])
            dr.line([0, y0, width, y0], fill=(54, 62, 76))
            hdr = f"[{it['badge']}] e{it['sup_event_id']} r{it['ref_id']} {it['tc']}"
            dr.text((8, y0 + 3), _clip_proof_txt(dr, hdr, font_sm, 560), fill=it["color"], font=font_sm)
            dr.text((8, y0 + 22), _clip_proof_txt(dr, f"REF : {it['ref_text']}", font_sm, 560), fill=(235, 242, 255), font=font_sm)
            dr.text((8, y0 + 41), _clip_proof_txt(dr, f"OCR : {it['ocr_text']}", font_sm, 560), fill=(165, 205, 235), font=font_sm)
            if it["proposed_zh"]:
                dr.text((8, y0 + 60), _clip_proof_txt(dr, f"EDIT: {it['proposed_zh']} ({it['note']})", font_sm, 560), fill=(255, 230, 150), font=font_sm)
            dlg = it["dlg"]
            if dlg is not None:
                im_b, _ = render_objs_rgba(dlg["bot_objs"], dlg["pal"])
                sc = min(1.0, 820 / max(1, im_b.width), (row_h - 8) / max(1, im_b.height))
                if sc < 1.0:
                    im_b = im_b.resize((max(1, int(im_b.width * sc)), max(1, int(im_b.height * sc))), Image.LANCZOS)
                box = Image.new("RGB", (im_b.width + 6, im_b.height + 4), (36, 42, 54))
                box.paste(im_b, (3, 2), im_b)
                sh.paste(box, (584, y0 + (row_h - box.height) // 2))
            proof_index.append({
                "page": p_file,
                "category": it["category"],
                "index": it["index"],
                "sup_event_id": it["sup_event_id"],
                "ref_id": it["ref_id"],
                "tc": it["tc"],
                "ref_text": it["ref_text"],
                "ocr_text": it["ocr_text"],
                "proposed_zh": it["proposed_zh"],
                "proposed_en": it["proposed_en"],
                "note": it["note"],
            })
        pp = out_dir / p_file
        sh.save(pp)
        proof_pages.append(str(pp.resolve()))

    idx_out = out_dir / "proof_index.json"
    idx_out.write_text(json.dumps(proof_index, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write a SPARSE override template (omitted EDIT/INSERT default to keep_edit; omitted LOW_OCR default to no_change).
    # Pre-list ONLY DARK_BOT_PALETTE rows that genuinely need add_edit, cutting Visual subagent I/O JSON by ~80%.
    tmpl_verified: List[dict] = []
    for it in proof_items:
        if it["category"] == "LOW_OCR" and it.get("dark_bot_palette"):
            tmpl_verified.append({
                "kind": "low_ocr",
                "sup_event_id": it["sup_event_id"],
                "ref_id": it["ref_id"],
                "start_sec": it["tc"],
                "action": "add_edit",
                "zh": "",
                "en": it["ref_text"],
                "verify_kind": "format",
                "note": "DARK_BOT_PALETTE: fill readable zh/en to re-render starved black text",
            })
    tmpl_out = out_dir / "proof_decisions_template.json"
    tmpl_out.write_text(json.dumps({
        "note": (
            "SPARSE OVERRIDES ONLY: build-plan & clip default omitted EDIT/INSERT to keep_edit and omitted LOW_OCR to no_change. "
            "Do NOT echo unchanged rows! Only include entries with action='drop_edit'|'drop_insert'|'revise_edit'|'add_edit'. "
            "Inspect proof_p*.png directly (badges already label [EDIT#i] / e<id>); no need to read both proof_index.json and this file."
        ),
        "schema_examples": [
            {"kind": "edit", "index": 0, "sup_event_id": 123, "action": "drop_edit", "note": "OCR false positive"},
            {"kind": "edit", "index": 1, "sup_event_id": 124, "action": "revise_edit", "zh": "修订中文", "en": "Revised EN", "note": "Fix wording"},
            {"kind": "low_ocr", "sup_event_id": 125, "ref_id": 42, "start_sec": "00:05:10.000", "action": "add_edit", "zh": "补修中文", "en": "Ref EN", "verify_kind": "typo", "note": "Defect spotted on bitmap"},
        ],
        "verified": tmpl_verified,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "status": "PASS",
        "total_proof_items": len(proof_items),
        "edits_to_confirm": sum(1 for x in proof_items if x["category"] == "EDIT"),
        "inserts_to_confirm": sum(1 for x in proof_items if x["category"] == "INSERT"),
        "low_ocr_to_confirm": sum(1 for x in proof_items if x["category"] == "LOW_OCR"),
        "dark_bot_palette_to_confirm": sum(1 for x in proof_items if x.get("dark_bot_palette")),
        "sanity_samples": sum(1 for x in proof_items if x["category"] == "SANITY"),
        "proof_pages_count": len(proof_pages),
        "artifacts": {
            "proof_pages": proof_pages,
            "proof_index": str(idx_out.resolve()),
            "proof_decisions_template": str(tmpl_out.resolve()),
        },
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Proof sheets generated ({len(proof_pages)} page(s), {len(proof_items)} items) -> {out_dir}")
        for pp in proof_pages:
            print(f"  {pp}")


# ------------------ Subcommand: merge-batches ------------------
def cmd_merge_batches(args: argparse.Namespace) -> None:
    manifest_p = Path(args.manifest)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8-sig"))
    expected_pages: List[str] = []
    for b in manifest.get("batches", []):
        for pg in b.get("pages", []):
            expected_pages.append(Path(pg).name)

    # Load batch records from --inputs / --batch-dir, else auto-discover batches_out/*.json, else in-place manifest
    batch_records: List[dict] = []
    in_files: List[Path] = [Path(p) for p in (args.inputs or [])]
    if args.batch_dir:
        in_files.extend(sorted(Path(args.batch_dir).glob("*.json")))
    elif not in_files:
        auto_out_dir = Path(manifest.get("batches_out_dir", manifest_p.parent / "batches_out"))
        if auto_out_dir.is_dir():
            in_files.extend(sorted(auto_out_dir.glob("*.json")))

    if in_files:
        for fp in in_files:
            data = json.loads(fp.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and "batches" in data:
                batch_records.extend(data["batches"])
            elif isinstance(data, list):
                batch_records.extend(data)
            elif isinstance(data, dict):
                batch_records.append(data)
    else:
        batch_records = list(manifest.get("batches", []))

    covered: Dict[str, List[str]] = {}
    pending_batches: List[str] = []
    oversized_batches: List[str] = []
    merged_edits: List[dict] = []
    merged_inserts: List[dict] = []

    for b in batch_records:
        bid = str(b.get("batch_id", "UNKNOWN"))
        status = str(b.get("status", "pending")).strip().lower()
        b_pages = [Path(pg).name for pg in b.get("pages", [])]
        if len(b_pages) > args.max_batch_pages:
            oversized_batches.append(f"{bid}({len(b_pages)}p)")
        if status != "done":
            pending_batches.append(f"{bid}({','.join(b_pages)} status={status})")
            continue
        for pg in b_pages:
            covered.setdefault(pg, []).append(bid)
        for ed in b.get("edits", []):
            ed2 = dict(ed)
            ed2.setdefault("source_batch", bid)
            merged_edits.append(ed2)
        for ins in b.get("inserts", []):
            ins2 = dict(ins)
            ins2.setdefault("source_batch", bid)
            merged_inserts.append(ins2)

    missing_pages = [pg for pg in expected_pages if pg not in covered]
    dup_pages = {pg: bids for pg, bids in covered.items() if len(bids) > 1}
    unknown_pages = [pg for pg in covered if pg not in expected_pages]

    if oversized_batches and not args.allow_large_batch:
        fail_agent(
            args.json,
            error_code="OVERSIZED_BATCH",
            message=f"Batch(es) exceeded --max-batch-pages={args.max_batch_pages}",
            details={"oversized_batches": oversized_batches, "max_batch_pages": args.max_batch_pages},
            next_actions=["Split review batches to 3-5 sheets per batch and re-review."],
            exit_code=EXIT_BLOCKED,
        )
    if pending_batches or missing_pages:
        fail_agent(
            args.json,
            error_code="INCOMPLETE_BATCHES",
            message="Incomplete batched review — refusing to merge until 100% of sheets are covered with status='done'.",
            details={
                "expected_pages": len(expected_pages),
                "covered_pages": len(expected_pages) - len(missing_pages),
                "pending_batches": pending_batches,
                "missing_pages": missing_pages,
            },
            next_actions=["Complete all pending/missing batches (3-5 sheets/batch) and re-run merge-batches."],
            exit_code=EXIT_BLOCKED,
        )
    if dup_pages and not args.json:
        print(f"[WARNING] Duplicate page coverage detected: {dup_pages}", file=sys.stderr)
    if unknown_pages and not args.json:
        print(f"[WARNING] Unknown pages not in manifest: {unknown_pages}", file=sys.stderr)

    # Load ground-truth index (Path A audit_index.json OR Path B text_audit_index.json) for:
    #   1) Auto-resolving bare `row_idx` edits from 4-column compact TSVs (sup_event_id/line_num/ref_id/start_sec/en)
    #   2) Enforcing mandatory audio verification on `forced_overlap` rows
    #   3) 0-token full-film glossary & canonical-term audit
    forced_ev_ids: set = set()
    forced_ref_ids: set = set()
    forced_line_nums: set = set()
    idx_cands = [
        manifest.get("audit_index"),
        manifest.get("text_audit_index"),
        str(manifest_p.parent / "audit_index.json"),
        str(manifest_p.parent / "text_audit_index.json"),
    ]
    idx_path = next((Path(p) for p in idx_cands if p and Path(p).is_file()), None)
    full_text_rows = None
    row_by_idx: Dict[int, dict] = {}
    if idx_path is not None:
        try:
            full_text_rows = json.loads(idx_path.read_text(encoding="utf-8-sig"))
            for r_idx in full_text_rows:
                if r_idx.get("row_idx") is not None:
                    row_by_idx[int(r_idx["row_idx"])] = r_idx
                if r_idx.get("forced_overlap"):
                    if r_idx.get("sup_event_id") is not None:
                        forced_ev_ids.add(int(r_idx["sup_event_id"]))
                    if r_idx.get("ref_id") is not None:
                        forced_ref_ids.add(int(r_idx["ref_id"]))
                    if r_idx.get("line_num") is not None:
                        forced_line_nums.add(int(r_idx["line_num"]))
        except Exception:
            full_text_rows = None

    # Enrich edits emitted with bare `row_idx` (from ultra-compact 4-col TSV) using ground-truth index
    row_by_ev: Dict[int, dict] = {
        int(r["sup_event_id"]): r for r in (full_text_rows or []) if r.get("sup_event_id") is not None
    }
    for ed in merged_edits:
        if ed.get("row_idx") is not None and int(ed["row_idx"]) in row_by_idx:
            rr = row_by_idx[int(ed["row_idx"])]
            if ed.get("sup_event_id") is None and rr.get("sup_event_id") is not None:
                ed["sup_event_id"] = rr["sup_event_id"]
            if ed.get("line_num") is None and rr.get("line_num") is not None:
                ed["line_num"] = rr["line_num"]
            if ed.get("ref_id") is None and rr.get("ref_id") is not None:
                ed["ref_id"] = rr["ref_id"]
            if ed.get("start_sec") is None:
                ed["start_sec"] = rr.get("sup_start") if rr.get("sup_start") is not None else (rr.get("start_sec") if rr.get("start_sec") is not None else rr.get("ref_start"))
            if not str(ed.get("en") or "").strip():
                orig_en = rr.get("ocr_en") or rr.get("ref_text") or ""
                if orig_en:
                    ed["en"] = orig_en

    # 0-token Path A SUP OCR whitespace/punctuation false-positive filter:
    # RapidOCR systematically drops Chinese spaces & trailing punctuation; auto-drop pure space/punct
    # edits before proof-sheet so visual proof stays lean (never drops semantic/term/diacritic/forced edits).
    dropped_ocr_punct: List[dict] = []
    if (
        manifest.get("sup")
        and manifest.get("ocr_performed")
        and not getattr(args, "keep_ocr_punct_edits", False)
        and full_text_rows
    ):
        _strip_punct_re = re.compile(r"[\s，。！？、：；…—\-–·,.!?;:'\"“”‘’（）()\[\]【】《》/\\]+")
        _soft_kinds = {"", "punctuation", "typo", "wording", "polish", "grammar"}
        kept_edits = []
        for ed in merged_edits:
            rr = (
                row_by_idx.get(int(ed["row_idx"])) if ed.get("row_idx") is not None
                else (row_by_ev.get(int(ed["sup_event_id"])) if ed.get("sup_event_id") is not None else None)
            )
            vk = str(ed.get("verify_kind") or "").strip().lower()
            is_f_hit = bool(
                (ed.get("sup_event_id") is not None and int(ed["sup_event_id"]) in forced_ev_ids)
                or (ed.get("ref_id") is not None and int(ed["ref_id"]) in forced_ref_ids)
            )
            if rr is not None and vk in _soft_kinds and not is_f_hit and not ed.get("needs_audio"):
                ocr_zh = str(rr.get("ocr_zh") or "").strip()
                prop_zh = str(ed.get("zh") or "").strip()
                ocr_en = str(rr.get("ocr_en") or "").strip()
                prop_en = str(ed.get("en") or "").strip()
                c_oz = _strip_punct_re.sub("", ocr_zh)
                c_pz = _strip_punct_re.sub("", prop_zh)
                c_oe = _strip_punct_re.sub("", ocr_en).lower()
                c_pe = _strip_punct_re.sub("", prop_en).lower()
                en_same = (not prop_en) or (not ocr_en) or (c_pe == c_oe)
                if c_oz and c_pz and c_oz == c_pz and en_same:
                    dropped_ocr_punct.append({
                        "row_idx": ed.get("row_idx"),
                        "sup_event_id": ed.get("sup_event_id"),
                        "ocr_zh": ocr_zh,
                        "proposed_zh": prop_zh,
                        "note": ed.get("note", ""),
                    })
                    continue
            kept_edits.append(ed)
        merged_edits = kept_edits

    # Auto-merge 0-token deterministic autofixes (e.g. missing Latin diacritics, stray HTML tags) unless batch already edited that row
    autofix_merged_count = 0
    af_cand = manifest.get("autofix_edits") or str(manifest_p.parent / "autofix_edits.json")
    if af_cand and Path(af_cand).is_file():
        try:
            af_list = json.loads(Path(af_cand).read_text(encoding="utf-8-sig"))
            existing_ridxs = {int(e["row_idx"]) for e in merged_edits if e.get("row_idx") is not None}
            existing_evs = {int(e["sup_event_id"]) for e in merged_edits if e.get("sup_event_id") is not None}
            existing_lines = {int(e["line_num"]) for e in merged_edits if e.get("line_num") is not None}
            existing_refs = {int(e["ref_id"]) for e in merged_edits if e.get("ref_id") is not None}
            for af in af_list:
                if not isinstance(af, dict):
                    continue
                if (
                    (af.get("row_idx") is not None and int(af["row_idx"]) in existing_ridxs)
                    or (af.get("sup_event_id") is not None and int(af["sup_event_id"]) in existing_evs)
                    or (af.get("line_num") is not None and int(af["line_num"]) in existing_lines)
                    or (af.get("ref_id") is not None and int(af["ref_id"]) in existing_refs)
                ):
                    continue
                merged_edits.append(dict(af))
                autofix_merged_count += 1
        except Exception:
            pass

    # Identify items requiring mandatory audio verification (直验铁律 + forced non-primary-language protection)
    disputed_items = []
    for idx, ed in enumerate(merged_edits):
        is_forced_hit = (
            (ed.get("sup_event_id") is not None and int(ed["sup_event_id"]) in forced_ev_ids)
            or (ed.get("ref_id") is not None and int(ed["ref_id"]) in forced_ref_ids)
            or (ed.get("line_num") is not None and int(ed["line_num"]) in forced_line_nums)
        )
        if is_forced_hit:
            ed["forced_overlap"] = True
            ed["needs_audio"] = True
        if item_requires_audio(ed, is_insert=False):
            disputed_items.append({
                "kind": "edit",
                "index": idx,
                "source_batch": ed.get("source_batch", ""),
                "line_num": ed.get("line_num"),
                "ref_id": ed.get("ref_id"),
                "sup_event_id": ed.get("sup_event_id"),
                "start_sec": ed.get("start_sec"),
                "zh": ed.get("zh", ""),
                "en": ed.get("en", ""),
                "note": ed.get("note", ""),
                "verify_kind": ed.get("verify_kind", "disputed"),
                "forced_overlap": is_forced_hit,
                "audio_status": ed.get("audio_status", "pending_user_audio"),
            })
    for idx, ins in enumerate(merged_inserts):
        disputed_items.append({
            "kind": "insert",
            "index": idx,
            "source_batch": ins.get("source_batch", ""),
            "start_sec": ins.get("start_sec"),
            "end_sec": ins.get("end_sec"),
            "zh": ins.get("zh", ""),
            "en": ins.get("en", ""),
            "note": ins.get("note", "漏译补录"),
            "verify_kind": ins.get("verify_kind", "missing"),
            "audio_status": ins.get("audio_status", "pending_user_audio"),
        })

    # Cross-batch terminology consistency & glossary conflict audit
    review_mode = str(manifest.get("review_mode") or "full-vision").strip().lower()
    expected_watch_by_batch: Dict[str, List[dict]] = {
        str(b.get("batch_id", "")): list(b.get("watch_terms", []))
        for b in manifest.get("batches", [])
    }
    glossary_norm: Dict[str, dict] = {}
    if manifest.get("glossary"):
        gn_m, _ = load_glossary(manifest["glossary"])
        glossary_norm.update(gn_m)
    if args.glossary:
        gn_cli, _ = load_glossary(args.glossary)
        glossary_norm.update(gn_cli)

    resolved_terms_doc = None
    if args.resolved_terms:
        resolved_terms_doc = json.loads(Path(args.resolved_terms).read_text(encoding="utf-8-sig"))

    term_audit = analyze_term_consistency(
        batch_records,
        expected_watch_by_batch=expected_watch_by_batch,
        glossary_norm=glossary_norm,
        merged_edits=merged_edits,
        resolved_terms=resolved_terms_doc,
        text_index_rows=full_text_rows if manifest.get("text_audit_index") else None,
    )

    # In low-token `review` / `spot` modes, Python automatically extracts canonical_terms & checks 100% full-film glossary drift at 0 tokens
    ft_canonical: Dict[str, str] = {}
    ft_glossary_drifts: List[dict] = []
    unresolved_ft_gloss: List[dict] = []
    if review_mode in ("review", "spot") and full_text_rows:
        ft_canonical, ft_glossary_drifts = extract_fulltext_canonical_terms(
            full_text_rows,
            glossary_norm=glossary_norm,
            watch_terms=manifest.get("cross_batch_watch_terms") or [],
            merged_edits=merged_edits,
        )
        waived_nks = {normalize_term_key(k) for k in (resolved_terms_doc or {}).keys()} if isinstance(resolved_terms_doc, dict) else set()
        unresolved_ft_gloss = [g for g in ft_glossary_drifts if g.get("norm_key") not in waived_nks]
        merged_canon = dict(ft_canonical)
        merged_canon.update(term_audit.get("canonical_terms") or {})
        term_audit["canonical_terms"] = merged_canon
        term_audit["canonical_terms_count"] = len(merged_canon)
        term_audit["fulltext_glossary_drifts"] = ft_glossary_drifts
        term_audit["fulltext_glossary_drifts_count"] = len(ft_glossary_drifts)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    terms_p = Path(args.terms_out) if args.terms_out else out_p.with_name("term_conflicts.json")
    terms_p.write_text(json.dumps(term_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # Enforce cross-batch & 0-token full-film glossary consistency gate
    # In `review` mode, unresolved 0-token fulltext glossary drifts ALSO hard-block (100% deterministic protection!)
    ft_gloss_block = (review_mode == "review" and len(unresolved_ft_gloss) > 0)
    has_conflicts = (
        term_audit["term_conflicts_count"] > 0
        or term_audit["glossary_mismatches_count"] > 0
        or ft_gloss_block
    )
    has_missing_reports = (term_audit["missing_term_batches_count"] > 0) and (review_mode not in ("review", "spot"))

    if has_missing_reports and not args.no_strict_terms:
        fail_agent(
            args.json,
            error_code="MISSING_TERM_REPORT",
            message=f"{term_audit['missing_term_batches_count']} batch(es) had empty or <50% `watch_terms` coverage in `terms`.",
            details={
                "missing_term_batches": term_audit["missing_term_batches"],
                "term_conflicts_json": str(terms_p.resolve()),
            },
            next_actions=[
                "Have the listed subagent batch(es) report all observed `unreported_watch_terms` in `terms` (including all distinct variants within the same batch).",
                "Re-run `merge-batches` (or pass `--no-strict-terms` only if explicitly skipping term reporting).",
            ],
            exit_code=EXIT_BLOCKED,
        )

    if has_conflicts and not args.allow_term_conflicts:
        fail_agent(
            args.json,
            error_code="TERM_CONFLICTS_UNRESOLVED",
            message=(
                f"Detected {term_audit['term_conflicts_count']} cross-batch terminology split(s), "
                f"{term_audit['glossary_mismatches_count']} reported glossary mismatch(es), and "
                f"{len(unresolved_ft_gloss)} full-film 0-token glossary drift(s)."
            ),
            details={
                "term_conflicts_count": term_audit["term_conflicts_count"],
                "glossary_mismatches_count": term_audit["glossary_mismatches_count"],
                "fulltext_glossary_drifts_count": len(unresolved_ft_gloss),
                "term_conflicts": term_audit["term_conflicts"],
                "glossary_mismatches": term_audit["glossary_mismatches"],
                "fulltext_glossary_drifts": unresolved_ft_gloss[:20],
                "term_conflicts_json": str(terms_p.resolve()),
            },
            next_actions=[
                "Inspect `term_conflicts.json` and unify split/drifted translations by adding normalizing `edits` to the conflicting batch(es).",
                "For intentional polysemy / character-specific variants, document waivers in `resolved_terms.json` and re-run with `--resolved-terms`.",
            ],
            exit_code=EXIT_BLOCKED,
        )

    disputed_edit_cnt = sum(1 for d in disputed_items if d.get("kind") == "edit")
    disputed_ins_cnt = sum(1 for d in disputed_items if d.get("kind") == "insert")
    det_edit_cnt = len(merged_edits) - disputed_edit_cnt

    # Spot-check quality circuit breaker: auto-escalate to full `review` mode if defect rate exceeds threshold
    escalation_info = None
    if review_mode == "spot":
        serious_kinds = {"mistranslation", "missing", "disputed", "semantic_conflict", "term"}
        serious_defects = sum(
            1 for ed in merged_edits
            if str(ed.get("verify_kind", "")).strip().lower() in serious_kinds or item_requires_audio(ed, is_insert=False)
        ) + len(merged_inserts)
        thr_cfg = manifest.get("escalation_threshold") or {"max_defects": 3, "max_defect_rate": 0.08}
        max_def = int(thr_cfg.get("max_defects", 3))
        max_rate = float(thr_cfg.get("max_defect_rate", 0.08))
        sampled_n = max(1, int(manifest.get("spot_sampled_rows_count") or (len(expected_pages) * 25)))
        def_rate = round(serious_defects / sampled_n, 4)
        triggered = (serious_defects >= max_def) or (serious_defects >= 2 and def_rate >= max_rate)
        escalation_info = {
            "serious_defects": serious_defects,
            "sampled_rows": sampled_n,
            "defect_rate": def_rate,
            "threshold_max_defects": max_def,
            "threshold_max_rate": max_rate,
            "escalate_triggered": triggered,
        }

    merged_doc = {
        "manifest": str(manifest_p.resolve()),
        "review_mode": review_mode,
        "source_audio_lang": manifest.get("source_audio_lang", "und"),
        "calibrated_dialogue_box": manifest.get("calibrated_dialogue_box"),
        "coverage": {
            "expected_pages": len(expected_pages),
            "covered_pages": len(expected_pages) - len(missing_pages),
            "batches_merged": len(batch_records),
            "duplicate_pages": dup_pages,
            "status": "COMPLETE_100PCT",
        },
        "edits": merged_edits,
        "inserts": merged_inserts,
        "autofix_edits_merged_count": autofix_merged_count,
        "dropped_ocr_punct_false_positives_count": len(dropped_ocr_punct),
        "dropped_ocr_punct_false_positives_sample": dropped_ocr_punct[:10],
        "audio_verification_required_count": len(disputed_items),
        "audio_tier_summary": {
            "deterministic_edits_skipped_audio": det_edit_cnt,
            "disputed_edits_requiring_audio": disputed_edit_cnt,
            "inserts_requiring_audio": disputed_ins_cnt,
        },
        "spot_escalation": escalation_info,
        "canonical_terms": term_audit.get("canonical_terms", {}),
        "term_audit_summary": {
            "total_term_sightings": term_audit["total_term_sightings"],
            "unique_terms_tracked": term_audit["unique_terms_tracked"],
            "canonical_terms_count": len(term_audit.get("canonical_terms", {})),
            "term_conflicts_count": term_audit["term_conflicts_count"],
            "glossary_mismatches_count": term_audit["glossary_mismatches_count"],
            "fulltext_glossary_drifts_count": len(ft_glossary_drifts),
            "missing_term_batches_count": term_audit["missing_term_batches_count"],
            "resolved_waivers_count": len(term_audit["resolved_waivers"]),
            "full_text_terms_indexed": len(term_audit["full_text_term_index"]),
        },
    }
    out_p.write_text(json.dumps(merged_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    disputed_p = Path(args.disputed_out) if args.disputed_out else out_p.with_name("disputed_clips.json")
    disputed_p.write_text(json.dumps({"items": disputed_items}, ensure_ascii=False, indent=2), encoding="utf-8")

    if escalation_info and escalation_info["escalate_triggered"] and not getattr(args, "no_escalate", False):
        fail_agent(
            args.json,
            error_code="SPOT_ESCALATE_TO_REVIEW",
            message=(
                f"Spot-check defect rate exceeded threshold ({escalation_info['serious_defects']} serious defect(s) "
                f"in {escalation_info['sampled_rows']} sampled rows = {escalation_info['defect_rate']*100:.1f}%). "
                "Escalating from `spot` to full 100% low-token `review` mode is strongly recommended."
            ),
            details={
                "spot_escalation": escalation_info,
                "merged_findings": str(out_p.resolve()),
                "disputed_clips": str(disputed_p.resolve()),
            },
            next_actions=[
                "Escalate: re-run `pgs_audit.py sheets ... --review-mode review` (Path A) or `ass_unify.py --export-batches ... --review-mode review` (Path B) for 100% pure-text translation review.",
                "Or if the user explicitly accepts spot-only scope, re-run `merge-batches --no-escalate`.",
            ],
            exit_code=EXIT_BLOCKED,
        )

    if args.json:
        emit_agent_json({
            "status": "PASS",
            "review_mode": review_mode,
            "coverage": merged_doc["coverage"],
            "edits_count": len(merged_edits),
            "inserts_count": len(merged_inserts),
            "dropped_ocr_punct_false_positives_count": len(dropped_ocr_punct),
            "audio_verification_required_count": len(disputed_items),
            "audio_tier_summary": merged_doc["audio_tier_summary"],
            "spot_escalation": escalation_info,
            "term_audit_summary": merged_doc["term_audit_summary"],
            "artifacts": {
                "merged_findings": str(out_p.resolve()),
                "disputed_clips": str(disputed_p.resolve()),
                "term_conflicts": str(terms_p.resolve()),
            },
        })
        return

    print(f"Batch merge PASS [mode={review_mode}] (100% coverage: {len(expected_pages)}/{len(expected_pages)} across {len(batch_records)} batches)")
    print(f"  Merged edits={len(merged_edits)} (deterministic_skip_audio={det_edit_cnt}, disputed_audio={disputed_edit_cnt}), inserts={len(merged_inserts)} -> {out_p}")
    print(f"  Terminology audit: canonical={len(term_audit.get('canonical_terms', {}))}, conflicts={term_audit['term_conflicts_count']}, glossary_mismatches={term_audit['glossary_mismatches_count']}, ft_gloss_drifts={len(ft_glossary_drifts)} -> {terms_p}")
    print(f"  Audio-verification items={len(disputed_items)} -> {disputed_p}")
    if review_mode == "review" and manifest.get("ocr_performed"):
        print(f"  Next step (SUP OCR verify): run `python pgs_audit.py proof-sheet <sup_file> --merged \"{out_p}\" --audit-dir \"{manifest_p.parent}\" --out-dir scratch/proof --json`")
    if disputed_items:
        print(f"  Next step (Audio verify): run `python pgs_audit.py clip <video> --sup <sup_file> --from-json \"{disputed_p}\" --out-dir scratch/clips --json`")


# ------------------ Audio Track Auto-Selection Helper ------------------
def _resolve_audio_track(
    video: Path,
    audio_index_arg: str = "auto",
    audio_lang: Optional[str] = None,
) -> Tuple[int, dict]:
    """Resolve 0-based audio track ordinal for `-map 0:a:<idx>` across multi-audio/dubbed containers."""
    a_streams = []
    rec = None
    try:
        pr = probe_media_streams(video)
        a_streams = pr["audio"]
        rec = pr["recommendations"]
    except Exception:
        pass

    if audio_lang:
        want = audio_lang.strip().lower()
        want_norm = normalize_lang_code(want)
        for pass_exact in (True, False):
            for ord_i, a in enumerate(a_streams):
                if a.get("visual_impaired"):
                    continue
                al = str(a.get("lang") or "").lower()
                if (pass_exact and al == want) or (not pass_exact and want_norm and normalize_lang_code(al) == want_norm):
                    tag = f"matched_lang:{want}" if pass_exact else f"matched_lang_alias:{want}->{al}"
                    return ord_i, {"audio_index": ord_i, **a, "selection_reason": tag}

    raw_s = str(audio_index_arg or "auto").strip().lower()
    if raw_s not in ("auto", "-1", ""):
        idx = int(raw_s)
        meta = a_streams[idx] if 0 <= idx < len(a_streams) else {"lang": "und", "title": ""}
        return idx, {"audio_index": idx, **meta, "selection_reason": "explicit_index"}

    if a_streams and rec is not None:
        idx = int(rec["recommended_audio_index"])
        meta = a_streams[idx] if 0 <= idx < len(a_streams) else {"lang": "und", "title": ""}
        return idx, {"audio_index": idx, **meta, "selection_reason": "auto_original_audio"}
    return 0, {"audio_index": 0, "lang": "und", "title": "", "selection_reason": "fallback_default_0"}


# ------------------ Subcommand: clip ------------------
def _extract_single_clip(
    ffmpeg_bin: str,
    video: Path,
    pgs: Optional[FastPgs],
    out_dir: Path,
    t_start: float,
    t_end: Optional[float],
    pad: float,
    lead: float,
    tail: float,
    max_dur: float,
    audio_index: int,
    full_frame: bool,
    tag_prefix: str = "",
    meta: Optional[dict] = None,
    export_pngs: bool = True,
) -> Tuple[dict, List[str]]:
    """Extract a single compact mono speech-band MP3 clip (16kHz / 48k) using tight event-span window
    [t_start - lead, t_end + tail] (or [t_start - pad, t_start + pad] if t_end unknown) with 0-cost
    ffmpeg `volumedetect` silence screening for suspected missing lines (`inserts`).
    """
    if t_end is not None and t_end > t_start:
        t0 = max(0.0, t_start - lead)
        dur = min(max_dur, max(2.5, (t_end + tail) - t0))
    else:
        t0 = max(0.0, t_start - pad)
        dur = pad * 2.0
    tag = f"{tag_prefix}t_{int(round(t_start)):05d}"
    mp3_path = out_dir / f"{tag}.mp3"
    proc = subprocess.run(
        [
            ffmpeg_bin, "-v", "info", "-y",
            "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
            "-i", str(video),
            "-map", f"0:a:{audio_index}",
            "-af", "highpass=f=120,volumedetect",
            "-ac", "1", "-ar", "16000", "-b:a", "48k",
            str(mp3_path),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg clip failed at {fmt_tc(t_start)} (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")

    max_vol_db = None
    m_vol = re.search(r"max_volume:\s*([\-0-9.]+)\s*dB", proc.stderr)
    if m_vol:
        try:
            max_vol_db = float(m_vol.group(1))
        except Exception:
            max_vol_db = None
    stderr_lines = [
        l.strip() for l in proc.stderr.splitlines()
        if l.strip() and ("error" in l.lower() or "warning" in l.lower())
    ]

    png_paths: List[str] = []
    if export_pngs and pgs is not None:
        win_lo = t0 - 0.5
        win_hi = t0 + dur + 0.5
        hits = [ev for ev in pgs.events if win_lo <= ev["start"] / 90000.0 <= win_hi]
        for ev in hits[:6]:
            im, _ = pgs.render_event(ev, full_frame=full_frame)
            bg = Image.new("RGB", (im.width + 12, im.height + 12), (30, 34, 44))
            bg.paste(im, (6, 6), im)
            p_png = out_dir / f"{tag}_e{ev['id']}.png"
            bg.save(p_png)
            png_paths.append(str(p_png.resolve()))
    is_silent = (max_vol_db is not None and max_vol_db < -42.0)
    rec = {
        "tag": tag,
        "time_sec": round(t_start, 3),
        "end_sec": round(t_end, 3) if t_end is not None else None,
        "tc": fmt_tc(t_start),
        "clip_range": f"{fmt_tc(t0)}..{fmt_tc(t0 + dur)}",
        "duration_sec": round(dur, 2),
        "peak_dbfs": max_vol_db,
        "speech_detected": not is_silent,
        "mp3_path": str(mp3_path.resolve()),
        "mp3_uri": mp3_path.resolve().as_uri(),
        "png_paths": png_paths,
        "audio_status": "pending_verification",
        "heard_verbatim": "",
    }
    if is_silent and meta and str(meta.get("kind", "")).lower() == "insert":
        rec["silence_warning"] = "LIKELY_SILENT_REF_HALLUCINATION"
    if meta:
        rec["meta"] = meta
    return rec, stderr_lines


def cmd_clip(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = find_ffmpeg(need_libass=False)
    video_p = Path(args.video)
    audio_idx, audio_track_info = _resolve_audio_track(video_p, getattr(args, "audio_index", "auto"), getattr(args, "audio_lang", None))
    pgs = FastPgs(args.sup) if args.sup else None
    ref_path_use = args.ref
    if not ref_path_use:
        auto_ref = out_dir.resolve().parent / "ref.srt"
        if auto_ref.is_file():
            ref_path_use = str(auto_ref)
    ref_cues_clip = parse_ref_sub(ref_path_use) if ref_path_use else []
    ref_by_id = {c["id"]: c for c in ref_cues_clip}
    ev_by_id = {ev["id"]: ev for ev in pgs.events} if pgs else {}

    # Auto-load glossary (explicit --glossary, else episode review_batches.json, else parent season_glossary.json)
    clip_glossary_disp: Dict[str, str] = {}
    gloss_cands: List[Optional[str]] = [getattr(args, "glossary", None)]
    rb_auto = out_dir.resolve().parent / "audit" / "review_batches.json"
    if rb_auto.is_file():
        try:
            rb_d = json.loads(rb_auto.read_text(encoding="utf-8-sig"))
            if rb_d.get("glossary"):
                gloss_cands.append(rb_d["glossary"])
        except Exception:
            pass
    sg_auto = out_dir.resolve().parent.parent / "season_glossary.json"
    if sg_auto.is_file():
        gloss_cands.append(str(sg_auto))
    for gc in gloss_cands:
        if gc and Path(gc).is_file():
            try:
                _, gd = load_glossary(gc)
                clip_glossary_disp.update(gd)
                break
            except Exception:
                pass
    clip_gloss_rx = [
        (g_term, g_zh, re.compile(rf"(?<![A-Za-z0-9]){re.escape(g_term)}(?![A-Za-z0-9])", re.I))
        for g_term, g_zh in clip_glossary_disp.items()
        if len(g_term) >= 2
    ]

    def _ref_context_for(t_sec: float, rid: Optional[int]) -> Tuple[List[str], List[str]]:
        if not ref_cues_clip:
            return [], []
        idx_c = None
        if rid is not None:
            for i_r, c_r in enumerate(ref_cues_clip):
                if c_r["id"] == int(rid):
                    idx_c = i_r
                    break
        if idx_c is None:
            idx_c = min(range(len(ref_cues_clip)), key=lambda i_r: abs(ref_cues_clip[i_r]["start"] - t_sec))
        prev_l = [ref_cues_clip[j]["text"] for j in range(max(0, idx_c - 2), idx_c)]
        next_l = [ref_cues_clip[j]["text"] for j in range(idx_c + 1, min(len(ref_cues_clip), idx_c + 3))]
        return prev_l, next_l

    # Each job: (order_idx, t_start, t_end, prefix, meta)
    jobs: List[Tuple[int, float, Optional[float], str, dict]] = []
    if args.time:
        jobs.append((0, parse_tc_or_sec(args.time), None, "", {}))
    if args.times:
        for idx, tok in enumerate([x.strip() for x in args.times.split(",") if x.strip()], 1):
            jobs.append((idx, parse_tc_or_sec(tok), None, f"c{idx:02d}_", {}))
    skipped_by_proof = 0
    if args.from_json:
        src_doc = json.loads(Path(args.from_json).read_text(encoding="utf-8-sig"))
        raw_items = []
        if isinstance(src_doc, list):
            raw_items = src_doc
        elif "items" in src_doc:
            raw_items = src_doc["items"]
        else:
            for idx_e, ed in enumerate(src_doc.get("edits", [])):
                if item_requires_audio(ed, is_insert=False):
                    raw_items.append({**ed, "kind": "edit", "index": idx_e})
            for idx_i, ins in enumerate(src_doc.get("inserts", [])):
                raw_items.append({**ins, "kind": "insert", "index": idx_i})

        if getattr(args, "proof_json", None):
            pdoc = json.loads(Path(args.proof_json).read_text(encoding="utf-8-sig"))
            p_by_ki: Dict[Tuple[str, int], dict] = {}
            p_by_ev: Dict[int, dict] = {}
            for pv in pdoc.get("verified", []):
                pk = str(pv.get("kind", "")).lower()
                if pv.get("index") is not None:
                    p_by_ki[(pk, int(pv["index"]))] = pv
                if pk == "edit" and pv.get("sup_event_id") is not None:
                    p_by_ev[int(pv["sup_event_id"])] = pv
            kept_items = []
            for it in raw_items:
                ik = str(it.get("kind", "edit")).lower()
                pv = None
                if it.get("index") is not None:
                    pv = p_by_ki.get((ik, int(it["index"])))
                if pv is None and ik == "edit" and it.get("sup_event_id") is not None:
                    pv = p_by_ev.get(int(it["sup_event_id"]))
                if pv is not None:
                    act = str(pv.get("action", "")).lower()
                    if act in ("drop_edit", "drop_insert"):
                        skipped_by_proof += 1
                        continue
                    if act == "revise_edit":
                        it = dict(it)
                        if str(pv.get("zh") or "").strip():
                            it["zh"] = pv["zh"]
                        if pv.get("en") is not None:
                            it["en"] = pv["en"]
                kept_items.append(it)
            raw_items = kept_items

        for idx, it in enumerate(raw_items, 1):
            t_start = None
            t_end = None
            eid = it.get("sup_event_id")
            rid = it.get("ref_id")
            if eid is not None and int(eid) in ev_by_id:
                ev = ev_by_id[int(eid)]
                t_start = ev["start"] / 90000.0
                if ev.get("end") is not None:
                    t_end = ev["end"] / 90000.0
            if t_start is None and it.get("start_sec") is not None:
                t_start = parse_tc_or_sec(str(it["start_sec"]))
            if t_end is None and it.get("end_sec") is not None:
                t_end = parse_tc_or_sec(str(it["end_sec"]))
            if t_start is None and it.get("time") is not None:
                t_start = parse_tc_or_sec(str(it["time"]))
            if rid is not None and int(rid) in ref_by_id:
                rc = ref_by_id[int(rid)]
                if t_start is None:
                    t_start = rc["start"]
                if t_end is None or rc["end"] > t_end:
                    t_end = rc["end"]
            if t_start is None:
                if not args.json:
                    print(f"[WARNING] Skipping item #{idx} (cannot resolve timestamp; pass --sup/--ref?): {it}", file=sys.stderr)
                continue
            jobs.append((idx, t_start, t_end, f"d{idx:02d}_", it))

    if not jobs:
        if args.from_json and skipped_by_proof > 0:
            res_empty = {
                "status": "PASS",
                "clips_extracted": 0,
                "skipped_by_proof": skipped_by_proof,
                "audio_track": audio_track_info,
                "audio_batches": [],
            }
            if args.json:
                emit_agent_json(res_empty)
            else:
                print(f"All {skipped_by_proof} disputed item(s) dropped by proof-json; 0 audio clips needed.")
            return
        raise SystemExit("Provide --time, --times, or --from-json with at least one valid timestamp.")

    workers = max(1, min(int(getattr(args, "workers", 4)), len(jobs)))
    results_map: Dict[int, dict] = {}
    stderr_counter: Counter = Counter()

    want_pngs = bool(getattr(args, "with_pngs", False)) or (not bool(args.from_json))

    def _run_one(job: Tuple[int, float, Optional[float], str, dict]) -> Tuple[int, dict, List[str]]:
        oidx, ts, te, pref, meta = job
        rec, errs = _extract_single_clip(
            ffmpeg_bin, video_p, pgs, out_dir,
            ts, te, args.pad, getattr(args, "lead", 0.8), getattr(args, "tail", 0.8),
            getattr(args, "max_dur", 12.0), audio_idx, args.full_frame,
            tag_prefix=pref, meta=meta, export_pngs=want_pngs,
        )
        return oidx, rec, errs

    if workers == 1:
        for job in jobs:
            oidx, rec, errs = _run_one(job)
            results_map[oidx] = rec
            for e_ln in errs:
                stderr_counter[e_ln] += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                oidx, rec, errs = fut.result()
                results_map[oidx] = rec
                for e_ln in errs:
                    stderr_counter[e_ln] += 1

    records = [results_map[j[0]] for j in jobs]
    # Attach compact surrounding dialogue context from ref.srt to make audio batches 100% self-contained
    if ref_cues_clip:
        for rec in records:
            m_rec = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            c_prev, c_next = _ref_context_for(float(rec["time_sec"]), m_rec.get("ref_id"))
            if c_prev:
                rec["context_prev"] = c_prev
            if c_next:
                rec["context_next"] = c_next
    if not args.json:
        for rec in records:
            print(f"Saved audio clip ({rec['clip_range']}) -> {rec['mp3_path']} (pngs={len(rec['png_paths'])})")

    # Auto-shard into self-contained fresh-context audio_batches_in/A01..A0K_input.json when --from-json is used
    audio_batches_info = None
    bsize = int(getattr(args, "batch_size", 10))
    if args.from_json and bsize > 0 and records:
        ab_in_dir = out_dir / "audio_batches_in"
        ab_out_dir = out_dir / "audio_batches_out"
        ab_in_dir.mkdir(parents=True, exist_ok=True)
        ab_out_dir.mkdir(parents=True, exist_ok=True)
        ab_list = []
        for bi in range(0, len(records), bsize):
            chunk = records[bi : bi + bsize]
            aid = f"A{bi // bsize + 1:02d}"
            in_p = ab_in_dir / f"{aid}_input.json"
            out_p = ab_out_dir / f"{aid}_output.json"
            chunk_blob = "\n".join(
                " ".join([
                    str((c.get("meta") or {}).get("en") or ""),
                    str((c.get("meta") or {}).get("zh") or ""),
                    str((c.get("meta") or {}).get("note") or ""),
                    " ".join(c.get("context_prev") or []),
                    " ".join(c.get("context_next") or []),
                ])
                for c in chunk
            )
            batch_gloss = {gt: gz for gt, gz, rx in clip_gloss_rx if rx.search(chunk_blob)}
            slim_chunk = [{k: v for k, v in c.items() if not (k == "png_paths" and not v)} for c in chunk]
            in_doc = {
                "batch_id": aid,
                "output_path": str(out_p.resolve()),
                "selected_audio_track": audio_track_info,
                "glossary": batch_gloss,
                "protocol": (
                    "SELF-CONTAINED BATCH (STRICT 2-TURN PROTOCOL): Everything you need is in this JSON + each clip's `mp3_path`. "
                    "Do NOT list directories or read any other files (no ref.srt, ocr_cache, PNGs, proof files, or other episodes). "
                    "Turn 1: call read_file on ALL `mp3_path` files in parallel to listen directly (never guess from ref_text). "
                    "Turn 2: call write_file(`output_path`, matching `output_schema`) AND send_message(parent, 1-line summary) IN THE SAME TURN."
                ),
                "clips": slim_chunk,
                "output_schema": {
                    "batch_id": aid,
                    "status": "done",
                    "verified": [
                        {
                            "tag": "d01_t_00212",
                            "kind": "edit|insert",
                            "index": 0,
                            "sup_event_id": 47,
                            "ref_id": 19,
                            "audio_clip": "<exact mp3_path>",
                            "audio_status": "agent_listened|pending_user_audio",
                            "heard_verbatim": "<exact spoken words heard in mp3>",
                            "action": "keep_edit|revise_edit|drop_edit|drop_insert",
                            "zh": "<final verified Chinese>",
                            "en": "<final verified English>",
                            "note": "<concise verification note>",
                        }
                    ],
                },
            }
            in_p.write_text(json.dumps(in_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            ab_list.append({
                "batch_id": aid,
                "clip_tags": [c["tag"] for c in chunk],
                "count": len(chunk),
                "input_json": str(in_p.resolve()),
                "output_json": str(out_p.resolve()),
            })
        ab_manifest_p = out_dir / "audio_batches.json"
        ab_manifest_p.write_text(json.dumps({
            "video": str(video_p.resolve()),
            "selected_audio_track": audio_track_info,
            "total_clips": len(records),
            "batch_size": bsize,
            "audio_batches_in_dir": str(ab_in_dir.resolve()),
            "audio_batches_out_dir": str(ab_out_dir.resolve()),
            "batches": ab_list,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        audio_batches_info = {
            "audio_batches_manifest": str(ab_manifest_p.resolve()),
            "audio_batches_in_dir": str(ab_in_dir.resolve()),
            "audio_batches_out_dir": str(ab_out_dir.resolve()),
            "batches_count": len(ab_list),
        }

    manifest_p = out_dir / "clips_manifest.json"
    manifest_p.write_text(json.dumps({
        "video": str(video_p.resolve()),
        "selected_audio_track": audio_track_info,
        "ffmpeg_stderr_summary": dict(stderr_counter.most_common(5)),
        "audio_batches": audio_batches_info,
        "clips": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export clickable Markdown checklist (fallback when IDE cannot stream .mp3 to model)
    md_lines = [
        "# 争议台词人工 / 直验听音核对清单",
        "",
        "> 若当前 AI IDE 无法将本地 `.mp3` 作为原生音频流直接送入模型，**严禁仅凭参考英文字幕脑补定稿**。",
        "> 请直接点击下方 `.mp3` 链接听音 5 秒拍板，确认后在 `plan.json` 对应条目写入 `\"audio_status\": \"user_confirmed\"` 再执行构建。",
        "",
        "| # | 时间点 | 音频片段 | 解码图 | 候选中/英文与争议说明 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for idx, rec in enumerate(records, 1):
        mp3_link = f"[{Path(rec['mp3_path']).name}]({rec['mp3_uri']})"
        png_links = " ".join(f"[{Path(p).name}]({Path(p).as_uri()})" for p in rec["png_paths"][:2]) or "-"
        m = rec.get("meta", {})
        desc_parts = []
        if m.get("note"):
            desc_parts.append(f"**{m['note']}**")
        if m.get("zh"):
            desc_parts.append(f"ZH: {m['zh']}")
        if m.get("en"):
            desc_parts.append(f"EN: {m['en']}")
        desc = " / ".join(desc_parts).replace("|", "\\|") or "-"
        md_lines.append(f"| {idx} | `{rec['tc']}` | {mp3_link} | {png_links} | {desc} |")
    checklist_p = out_dir / "audio_review_checklist.md"
    checklist_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    if args.json:
        emit_agent_json({
            "status": "PASS",
            "clips_count": len(records),
            "selected_audio_track": audio_track_info,
            "ffmpeg_stderr_summary": dict(stderr_counter.most_common(5)),
            "audio_batches": audio_batches_info,
            "artifacts": {
                "clips_manifest": str(manifest_p.resolve()),
                "audio_review_checklist": str(checklist_p.resolve()),
            },
            "clips": records if len(records) <= 20 else records[:5],
            "clips_truncated_in_stdout": len(records) > 20,
        })
        return
    if len(records) > 1 or args.from_json:
        print(f"Saved clips manifest -> {manifest_p}")
        print(f"Saved audio review checklist -> {checklist_p}")
        if audio_batches_info:
            print(f"Saved {audio_batches_info['batches_count']} audio verification batches -> {audio_batches_info['audio_batches_manifest']}")


# ------------------ Subcommand: build-plan (Zero-Glue Audio+Findings Plan Compiler) ------------------
def cmd_build_plan(args: argparse.Namespace) -> None:
    """Deterministically compile `merged_findings.json` + optional `proof_decisions.json` + verified `audio_batches_out/*.json` into `plan.json`."""
    merged_p = Path(args.merged)
    mf = json.loads(merged_p.read_text(encoding="utf-8-sig"))

    # Optional visual bitmap proof decisions (drops OCR false positives, revises edits, or injects LOW_OCR `add_edit`)
    proof_by_edit_idx: Dict[int, dict] = {}
    proof_by_ins_idx: Dict[int, dict] = {}
    proof_by_ev: Dict[int, dict] = {}
    proof_added_edits: List[dict] = []
    if getattr(args, "proof_json", None):
        p_doc = json.loads(Path(args.proof_json).read_text(encoding="utf-8-sig"))
        p_rows = p_doc.get("verified", []) if isinstance(p_doc, dict) else (p_doc if isinstance(p_doc, list) else [])
        for r in p_rows:
            if not isinstance(r, dict):
                continue
            kind = str(r.get("kind", "edit")).strip().lower()
            pact = str(r.get("action", "keep_edit")).strip().lower()
            if pact == "no_change":
                continue
            if pact == "add_edit" and str(r.get("zh") or "").strip():
                proof_added_edits.append({
                    "sup_event_id": r.get("sup_event_id"),
                    "ref_id": r.get("ref_id"),
                    "start_sec": r.get("start_sec"),
                    "zh": str(r["zh"]),
                    "en": str(r.get("en") or ""),
                    "verify_kind": str(r.get("verify_kind") or "typo"),
                    "source_batch": "__PROOF_SHEET__",
                    "note": str(r.get("note") or "Added after visual proof-sheet bitmap check"),
                })
                continue
            if r.get("index") is not None:
                if kind == "insert":
                    proof_by_ins_idx[int(r["index"])] = r
                else:
                    proof_by_edit_idx[int(r["index"])] = r
            if r.get("sup_event_id") is not None and kind not in ("insert", "low_ocr"):
                proof_by_ev[int(r["sup_event_id"])] = r

    audio_files: List[Path] = [Path(p) for p in (args.audio_inputs or [])]
    if args.audio_dir:
        ad = Path(args.audio_dir)
        if ad.is_dir():
            audio_files.extend(sorted(ad.glob("*.json")))

    ver_by_edit_idx: Dict[int, dict] = {}
    ver_by_ins_idx: Dict[int, dict] = {}
    ver_by_ev: Dict[int, dict] = {}
    ver_by_line: Dict[int, dict] = {}
    pending_audio: List[dict] = []

    for fp in audio_files:
        doc = json.loads(fp.read_text(encoding="utf-8-sig"))
        rows = doc.get("verified", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
        for r in rows:
            if not isinstance(r, dict):
                continue
            st = str(r.get("audio_status", "")).strip().lower()
            if st in ("pending_user_audio", "pending", "pending_verification", "unverified"):
                pending_audio.append({"file": fp.name, "tag": r.get("tag"), "sup_event_id": r.get("sup_event_id"), "note": r.get("note", "")})
            kind = str(r.get("kind", "edit")).strip().lower()
            if r.get("index") is not None:
                if kind == "insert":
                    ver_by_ins_idx[int(r["index"])] = r
                else:
                    ver_by_edit_idx[int(r["index"])] = r
            if r.get("sup_event_id") is not None and kind != "insert":
                ver_by_ev[int(r["sup_event_id"])] = r
            if r.get("line_num") is not None and kind != "insert":
                ver_by_line[int(r["line_num"])] = r

    if pending_audio and not args.allow_pending:
        fail_agent(
            args.json,
            error_code="PENDING_USER_AUDIO",
            message=f"{len(pending_audio)} audio verification item(s) still pending.",
            details={"pending": pending_audio},
            next_actions=["Complete audio verification or present audio_review_checklist.md to user."],
            exit_code=EXIT_BLOCKED,
        )

    def _apply_decision(item: dict, dec: dict, is_audio: bool = False) -> Tuple[bool, bool]:
        """Apply one proof or audio decision in-place. Returns `(dropped, revised)`."""
        act = str(dec.get("action", "keep_edit")).strip().lower()
        if act in ("drop_edit", "drop_insert"):
            return True, False
        if is_audio:
            for fld in ("audio_clip", "audio_status", "heard_verbatim"):
                if dec.get(fld) is not None:
                    item[fld] = dec[fld]
        if str(dec.get("zh") or "").strip():
            item["zh"] = str(dec["zh"])
        if act == "revise_edit":
            if "en" in dec and dec["en"] is not None:
                item["en"] = str(dec["en"])
        elif str(dec.get("en") or "").strip():
            item["en"] = str(dec["en"])
        if dec.get("note"):
            item["note"] = dec["note"]
        return False, act == "revise_edit"

    final_edits: List[dict] = []
    dropped_edits: List[dict] = []
    revised_edits = 0
    for idx, ed in enumerate(mf.get("edits", [])):
        ed2 = dict(ed)
        pv = proof_by_edit_idx.get(idx)
        if pv is None and ed2.get("sup_event_id") is not None:
            pv = proof_by_ev.get(int(ed2["sup_event_id"]))
        if pv is not None:
            drop, rev = _apply_decision(ed2, pv, is_audio=False)
            if drop:
                dropped_edits.append({
                    "index": idx, "sup_event_id": ed2.get("sup_event_id"), "line_num": ed2.get("line_num"),
                    "reason": "proof_sheet_drop", "note": pv.get("note", "OCR false positive dropped after bitmap check"),
                })
                continue
            revised_edits += int(rev)

        v = ver_by_edit_idx.get(idx)
        if v is None and ed2.get("sup_event_id") is not None:
            v = ver_by_ev.get(int(ed2["sup_event_id"]))
        if v is None and ed2.get("line_num") is not None:
            v = ver_by_line.get(int(ed2["line_num"]))
        if v is not None:
            drop, rev = _apply_decision(ed2, v, is_audio=True)
            if drop:
                dropped_edits.append({
                    "index": idx, "sup_event_id": ed2.get("sup_event_id"), "line_num": ed2.get("line_num"),
                    "heard_verbatim": v.get("heard_verbatim", ""), "note": v.get("note", ""),
                })
                continue
            revised_edits += int(rev)
        final_edits.append(ed2)

    if proof_added_edits:
        existing_ev_final = {int(e["sup_event_id"]) for e in final_edits if e.get("sup_event_id") is not None}
        for pa in proof_added_edits:
            if pa.get("sup_event_id") is None or int(pa["sup_event_id"]) not in existing_ev_final:
                final_edits.append(pa)

    final_inserts: List[dict] = []
    dropped_inserts: List[dict] = []
    for idx, ins in enumerate(mf.get("inserts", [])):
        ins2 = dict(ins)
        pv = proof_by_ins_idx.get(idx)
        if pv is not None:
            drop, _ = _apply_decision(ins2, pv, is_audio=False)
            if drop:
                dropped_inserts.append({"index": idx, "start_sec": ins2.get("start_sec"), "reason": "proof_sheet_drop", "note": pv.get("note", "")})
                continue
        v = ver_by_ins_idx.get(idx)
        if v is not None:
            drop, _ = _apply_decision(ins2, v, is_audio=True)
            if drop:
                dropped_inserts.append({"index": idx, "start_sec": ins2.get("start_sec"), "note": v.get("note", "")})
                continue
        final_inserts.append(ins2)

    strip_regions = json.loads(Path(args.strip_regions).read_text(encoding="utf-8-sig")) if args.strip_regions else []
    strip_ids = [int(x) for x in args.strip_event_ids.split(",") if x.strip()] if args.strip_event_ids else []
    rt_mode = str(getattr(args, "retypeset_mode", "edits_only") or "edits_only").strip().lower()
    target_rgb_raw = getattr(args, "target_rgb", None)
    target_rgb_hex = rgb_to_hex(resolve_target_rgb(target_rgb_raw)) if target_rgb_raw else None
    plan: dict = {
        "recolor_mode": args.recolor_mode,
        "retypeset_mode": rt_mode,
        "strip_regions": strip_regions,
        "strip_event_ids": strip_ids,
        "edits": final_edits,
        "inserts": final_inserts,
    }
    if target_rgb_hex is not None:
        plan["target_rgb"] = target_rgb_hex
    if getattr(args, "retypeset_source", None):
        plan["retypeset_source"] = str(Path(args.retypeset_source).resolve())
    cal_box = mf.get("calibrated_dialogue_box")
    if isinstance(cal_box, dict) and cal_box.get("calibrated") and not args.no_calibrated_box:
        plan["dialogue_box"] = {k: cal_box[k] for k in ("y_min", "y2_min", "y2_max", "h_max") if k in cal_box}
    if args.retime_json:
        plan["retime"] = json.loads(Path(args.retime_json).read_text(encoding="utf-8-sig"))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "status": "PASS",
        "out_plan": str(out_p.resolve()),
        "edits_count": len(final_edits),
        "inserts_count": len(final_inserts),
        "revised_edits": revised_edits,
        "dropped_edits_count": len(dropped_edits),
        "dropped_edits": dropped_edits,
        "dropped_inserts_count": len(dropped_inserts),
        "audio_files_loaded": len(audio_files),
        "recolor_mode": args.recolor_mode,
        "target_rgb": plan.get("target_rgb"),
        "retypeset_mode": rt_mode,
        "retypeset_source": plan.get("retypeset_source"),
        "dialogue_box": plan.get("dialogue_box"),
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Compiled plan -> {out_p} (edits={len(final_edits)}, inserts={len(final_inserts)}, dropped={len(dropped_edits)}, revised={revised_edits})")


# ------------------ Subcommand: onset ------------------
def cmd_onset(args: argparse.Namespace) -> None:
    pgs = FastPgs(args.sup)
    ref_cues = parse_ref_sub(args.ref) if args.ref else []
    times = [parse_tc_or_sec(t) for t in args.times.split(",") if t.strip()]
    audio_idx, audio_track_info = _resolve_audio_track(Path(args.video), getattr(args, "audio_index", "auto"), getattr(args, "audio_lang", None))
    af_cands = audio_filter_candidates(
        int(audio_track_info.get("ch") or 2),
        str(audio_track_info.get("layout") or ""),
        center_only=bool(args.center_only),
    )
    rows_out = []
    if not args.json:
        print(f"{'Target':>10} | {'SUP_start':>10} | {'REF_start':>10} | {'SpeechOnset':>11} | {'SUP-Onset':>10} | {'REF-Onset':>10}")
        print("-" * 78)
    for t in times:
        onset_t, used_af = detect_speech_onset(args.video, t, audio_idx, af_cands, timeout=None)
        if used_af is None:
            continue
        sup_ev = min(pgs.events, key=lambda e: abs(e["start"] / 90000.0 - t))
        sup_t = sup_ev["start"] / 90000.0
        ref_t = min(ref_cues, key=lambda c: abs(c["start"] - t))["start"] if ref_cues else None
        s_diff_ms = round((sup_t - onset_t) * 1000.0, 1) if onset_t is not None else None
        r_diff_ms = round((ref_t - onset_t) * 1000.0, 1) if (onset_t is not None and ref_t is not None) else None
        rows_out.append({
            "target_tc": fmt_tc(t),
            "sup_start_sec": round(sup_t, 3),
            "ref_start_sec": round(ref_t, 3) if ref_t is not None else None,
            "speech_onset_sec": round(onset_t, 3) if onset_t is not None else None,
            "sup_minus_onset_ms": s_diff_ms,
            "ref_minus_onset_ms": r_diff_ms,
        })
        if not args.json:
            s_diff = f"{s_diff_ms:+.0f}ms" if s_diff_ms is not None else "N/A"
            r_diff = f"{r_diff_ms:+.0f}ms" if r_diff_ms is not None else "N/A"
            print(
                f"{fmt_tc(t):>10} | {fmt_tc(sup_t):>10} | {fmt_tc(ref_t) if ref_t else 'N/A':>10} | "
                f"{fmt_tc(onset_t) if onset_t else 'N/A':>11} | {s_diff:>10} | {r_diff:>10}"
            )
    if args.json:
        s_diffs = [r["sup_minus_onset_ms"] for r in rows_out if r["sup_minus_onset_ms"] is not None]
        r_diffs = [r["ref_minus_onset_ms"] for r in rows_out if r["ref_minus_onset_ms"] is not None]
        emit_agent_json({
            "status": "PASS",
            "selected_audio_track": audio_track_info,
            "samples": rows_out,
            "median_sup_minus_onset_ms": round(float(np.median(s_diffs)), 1) if s_diffs else None,
            "median_ref_minus_onset_ms": round(float(np.median(r_diffs)), 1) if r_diffs else None,
        })



# ------------------ Subcommand: season (Multi-Episode TV Season Coordinator) ------------------
EPISODE_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9])S(\d{1,2})\s*E(\d{1,3})(?![0-9])", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(\d{1,2})x(\d{2,3})(?![0-9])", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])E[Pp]?(\d{1,3})(?![0-9])", re.IGNORECASE),
    re.compile(r"第\s*(\d{1,3})\s*[集话話]"),
    re.compile(r"(?<![A-Za-z0-9])(OVA|SP|OAD)\s*(\d{1,2})(?![0-9])", re.IGNORECASE),
]


def _extract_episode_key(name: str) -> Optional[str]:
    """Extract normalized episode ID (e.g. S01E01, E01, OVA01) from filename or folder name."""
    m = EPISODE_PATTERNS[0].search(name)
    if m:
        return f"S{int(m.group(1)):02d}E{int(m.group(2)):02d}"
    m = EPISODE_PATTERNS[1].search(name)
    if m:
        return f"S{int(m.group(1)):02d}E{int(m.group(2)):02d}"
    m = EPISODE_PATTERNS[2].search(name)
    if m:
        return f"E{int(m.group(1)):02d}"
    m = EPISODE_PATTERNS[3].search(name)
    if m:
        return f"E{int(m.group(1)):02d}"
    m = EPISODE_PATTERNS[4].search(name)
    if m:
        return f"{m.group(1).upper()}{int(m.group(2)):02d}"
    return None


def _extract_ep_num(ep_key: Optional[str]) -> Optional[int]:
    """Extract pure episode integer from SxxEyy or Eyy keys (returns None for OVA/SP/OAD)."""
    if not ep_key:
        return None
    m = re.fullmatch(r"(?:S\d{2})?E(\d{2,3})", ep_key)
    return int(m.group(1)) if m else None


def _is_generated_deliverable(p: Path) -> bool:
    return "方正粗圆校对版" in p.name


def _collect_season_files(season_dir: Path, max_depth: int = 2) -> Tuple[List[Path], List[Path]]:
    """Collect video and external subtitle files up to `max_depth` levels under `season_dir` (read-only)."""
    videos: List[Path] = []
    subs: List[Path] = []

    def _walk(d: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(d.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            return
        for p in entries:
            if p.is_file():
                ext = p.suffix.lower()
                if ext in VIDEO_EXTS:
                    videos.append(p)
                elif ext in SUB_EXTS and not _is_generated_deliverable(p):
                    subs.append(p)
            elif p.is_dir() and depth < max_depth and not p.name.startswith("."):
                _walk(p, depth + 1)

    _walk(season_dir, 0)
    return videos, subs


def _probe_video_summary(vf: Path) -> dict:
    try:
        pr = probe_media_streams(vf)
        v0 = pr["video"][0] if pr["video"] else {}
        return {
            "ok": True,
            "duration_sec": pr["duration_sec"],
            "resolution": [v0.get("w"), v0.get("h")] if v0 else None,
            "r_fps": v0.get("r_fps"),
            "avg_fps": v0.get("avg_fps"),
            "color_transfer": v0.get("color_transfer") or "sdr",
            "subtitle_streams_count": len(pr["subtitle"]),
            "recommendations": pr["recommendations"],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:300]}


def _load_episode_canonical_terms(merged_path: Optional[Path], terms_path: Optional[Path]) -> Dict[str, str]:
    """Extract verified canonical {term: zh} mappings from an episode's merged_findings.json / term_conflicts.json."""
    out: Dict[str, str] = {}
    if terms_path is None and merged_path is not None:
        cand = merged_path.with_name("term_conflicts.json")
        if cand.is_file():
            terms_path = cand
    for src_p in (terms_path, merged_path):
        if src_p is not None and src_p.is_file():
            doc = json.loads(src_p.read_text(encoding="utf-8-sig"))
            for k, v in (doc.get("canonical_terms") or {}).items():
                if str(k).strip() and str(v).strip():
                    out[str(k).strip()] = str(v).strip()
    return out


def _evaluate_season_registry(registry: dict, resolved_terms: Optional[dict] = None) -> Tuple[Dict[str, str], List[dict], List[dict]]:
    """Build updated season_glossary ({term: zh}) and detect cross-episode terminology conflicts."""
    waivers: Dict[str, dict] = {}
    if isinstance(resolved_terms, dict):
        for k, v in resolved_terms.items():
            nk = normalize_term_key(k)
            if nk:
                waivers[nk] = v if isinstance(v, dict) else {"canonical_zh": str(v)}

    season_glossary: Dict[str, str] = {}
    conflicts: List[dict] = []
    waived_list: List[dict] = []

    for nk, rec in sorted(registry.get("terms", {}).items()):
        disp = rec.get("term") or nk
        ep_map: Dict[str, str] = rec.get("episodes", {})
        seed_zh = rec.get("seed_zh")
        by_zh: Dict[str, List[str]] = {}
        if seed_zh:
            by_zh.setdefault(seed_zh, []).append("__SEED_GLOSSARY__")
        for ep_id, zh in sorted(ep_map.items()):
            by_zh.setdefault(zh, []).append(ep_id)

        waiver = waivers.get(nk)
        allowed = set(waiver.get("allow_variants", [])) if waiver else set()
        if waiver and waiver.get("canonical_zh"):
            allowed.add(str(waiver["canonical_zh"]))

        if len(by_zh) == 1:
            only_zh = next(iter(by_zh.keys()))
            rec["canonical_zh"] = only_zh
            season_glossary[disp] = only_zh
        elif len(by_zh) >= 2:
            if waiver and set(by_zh.keys()).issubset(allowed):
                canon = str(waiver.get("canonical_zh") or next(iter(by_zh.keys())))
                rec["canonical_zh"] = canon
                season_glossary[disp] = canon
                waived_list.append({
                    "term": disp,
                    "variants": by_zh,
                    "canonical_zh": canon,
                    "reason": waiver.get("reason", "waived via resolved_terms"),
                })
            else:
                # Keep seed_zh or earliest episode translation in glossary as advisory anchor while flagging conflict
                fallback_zh = seed_zh or next(iter(ep_map.values()))
                rec["canonical_zh"] = fallback_zh
                season_glossary[disp] = fallback_zh
                conflicts.append({
                    "term": disp,
                    "norm_key": nk,
                    "seed_glossary_zh": seed_zh,
                    "variants_by_episode": by_zh,
                })
    return season_glossary, conflicts, waived_list


def _merge_terms_into_registry(registry: dict, episode_id: str, ep_terms: Dict[str, str]) -> int:
    """Idempotently fold one episode's verified canonical_terms into `registry['terms']`.
    Clears prior entries registered by this episode first so fixed/renamed keys never leave stale conflicts.
    """
    terms_tbl = registry.setdefault("terms", {})
    stale_keys = []
    for nk, rec in terms_tbl.items():
        eps = rec.get("episodes")
        if isinstance(eps, dict) and episode_id in eps:
            del eps[episode_id]
        if not rec.get("episodes") and not rec.get("seed_zh"):
            stale_keys.append(nk)
    for nk in stale_keys:
        del terms_tbl[nk]

    touched = 0
    for disp, zh in ep_terms.items():
        nk = normalize_term_key(disp)
        if not nk or not zh:
            continue
        rec = terms_tbl.get(nk)
        if rec is None:
            rec = {"term": disp, "seed_zh": None, "canonical_zh": zh, "episodes": {}}
            terms_tbl[nk] = rec
        rec.setdefault("episodes", {})[episode_id] = zh
        touched += 1
    rolled = set(registry.get("rolled_up_episodes", []))
    rolled.add(episode_id)
    registry["rolled_up_episodes"] = sorted(rolled)
    return touched


def cmd_season_scan(args: argparse.Namespace) -> None:
    """Scan a TV season directory (read-only), pair videos with external subs, optionally probe each episode,
    and write season_manifest.json + season_terms_registry.json + season_glossary.json into `--out-dir`.
    """
    season_dir = Path(args.season_dir).resolve()
    if not season_dir.is_dir():
        fail_agent(args.json, "BAD_SEASON_DIR", f"Season directory not found: {season_dir}", exit_code=EXIT_BLOCKED)

    out_dir = Path(args.out_dir).resolve()
    if out_dir == season_dir or season_dir in out_dir.parents:
        fail_agent(
            args.json,
            "READONLY_SOURCE_VIOLATION",
            f"Refusing to write season scratch artifacts inside the read-only source media directory ({season_dir}); pass an external scratch `--out-dir`.",
            exit_code=EXIT_BLOCKED,
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    videos, subs = _collect_season_files(season_dir, max_depth=args.max_depth)
    ep_map: Dict[str, dict] = {}
    unmatched_videos: List[str] = []
    unmatched_subs: List[str] = []

    for idx_v, vf in enumerate(videos, 1):
        ep_key = _extract_episode_key(vf.name) or _extract_episode_key(vf.parent.name)
        if not ep_key:
            unmatched_videos.append(str(vf.resolve()))
            ep_key = f"ITEM{idx_v:02d}"
        entry = ep_map.setdefault(ep_key, {
            "episode_id": ep_key,
            "video": str(vf.resolve()),
            "video_dir": str(vf.parent.resolve()),
            "external_subtitles": [],
            "ep_scratch_dir": str((out_dir / ep_key).resolve()),
            "independent_sync_required": True,
            "status": "pending",
            "probe": None,
        })
        if entry["video"] != str(vf.resolve()):
            entry.setdefault("extra_videos", []).append(str(vf.resolve()))

    # Build pure episode-number fallback index (unique in single-season dirs: e.g. S01E01 video <-> EP01/第01集 sub)
    epnum_to_keys: Dict[int, List[str]] = {}
    for k in ep_map.keys():
        enum = _extract_ep_num(k)
        if enum is not None:
            epnum_to_keys.setdefault(enum, []).append(k)
    unique_epnum_to_key = {num: ks[0] for num, ks in epnum_to_keys.items() if len(ks) == 1}

    # Map parent folder -> episode_id when a folder uniquely belongs to 1 episode
    dir_to_ep: Dict[str, List[str]] = {}
    for ep_id, ent in ep_map.items():
        dir_to_ep.setdefault(ent["video_dir"], []).append(ep_id)
    unique_dir_ep = {d: eps[0] for d, eps in dir_to_ep.items() if len(eps) == 1 and Path(d) != season_dir}

    for sf in subs:
        ep_key = _extract_episode_key(sf.name) or _extract_episode_key(sf.parent.name)
        ep_num = _extract_ep_num(ep_key)
        if ep_key and ep_key in ep_map:
            ep_map[ep_key]["external_subtitles"].append(str(sf.resolve()))
        elif ep_num is not None and ep_num in unique_epnum_to_key:
            ep_map[unique_epnum_to_key[ep_num]]["external_subtitles"].append(str(sf.resolve()))
        elif str(sf.parent.resolve()) in unique_dir_ep:
            ep_map[unique_dir_ep[str(sf.parent.resolve())]]["external_subtitles"].append(str(sf.resolve()))
        else:
            unmatched_subs.append(str(sf.resolve()))

    episodes = [ep_map[k] for k in sorted(ep_map.keys())]
    if not args.no_probe:
        for ep in episodes:
            ep["probe"] = _probe_video_summary(Path(ep["video"]))

    # Initialize or preserve season_terms_registry.json + seed optional --glossary
    reg_path = out_dir / "season_terms_registry.json"
    if reg_path.is_file():
        registry = json.loads(reg_path.read_text(encoding="utf-8-sig"))
    else:
        registry = {"season_dir": str(season_dir), "rolled_up_episodes": [], "terms": {}}

    if args.glossary:
        gn, _ = load_glossary(args.glossary)
        terms_tbl = registry.setdefault("terms", {})
        for nk, item in gn.items():
            rec = terms_tbl.get(nk)
            if rec is None:
                terms_tbl[nk] = {"term": item["term"], "seed_zh": item["zh"], "canonical_zh": item["zh"], "episodes": {}}
            else:
                rec["seed_zh"] = item["zh"]

    season_glossary, conflicts, _ = _evaluate_season_registry(registry)
    reg_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    gloss_path = out_dir / "season_glossary.json"
    gloss_path.write_text(json.dumps(season_glossary, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = out_dir / "season_manifest.json"
    manifest_doc = {
        "season_dir": str(season_dir),
        "scratch_dir": str(out_dir),
        "independent_sync_required": True,
        "protocol": (
            "Process episodes sequentially or in small waves. ALWAYS calibrate timeline sync independently per episode "
            "(NEVER borrow offset across episodes). Pass `season_glossary.json` as `--glossary` to each episode's `sheets` / "
            "`ass_unify --export-batches`, then run `pgs_audit.py season rollup` after each episode passes `merge-batches` "
            "to grow `season_glossary.json` and block cross-episode term drift."
        ),
        "episodes_count": len(episodes),
        "unmatched_videos": unmatched_videos,
        "unmatched_subtitles": unmatched_subs,
        "season_terms_registry": str(reg_path.resolve()),
        "season_glossary": str(gloss_path.resolve()),
        "episodes": episodes,
    }
    manifest_path.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "status": "PASS",
        "season_dir": str(season_dir),
        "episodes_count": len(episodes),
        "episode_ids": [e["episode_id"] for e in episodes],
        "probed": not args.no_probe,
        "seeded_terms_count": len(season_glossary),
        "unmatched_videos_count": len(unmatched_videos),
        "unmatched_subtitles_count": len(unmatched_subs),
        "artifacts": {
            "season_manifest": str(manifest_path.resolve()),
            "season_terms_registry": str(reg_path.resolve()),
            "season_glossary": str(gloss_path.resolve()),
        },
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Season scan PASS -> {manifest_path} ({len(episodes)} episodes, {len(season_glossary)} glossary terms)")
        for ep in episodes:
            pr = ep.get("probe") or {}
            rec = pr.get("recommendations") or {}
            print(
                f"  {ep['episode_id']}: {Path(ep['video']).name} | ext_subs={len(ep['external_subtitles'])} "
                f"| fps={pr.get('r_fps', '?')} lang={rec.get('source_audio_lang', '?')} audio_idx={rec.get('recommended_audio_index', '?')}"
            )


def _save_season_outputs(
    manifest_p: Path,
    manifest: dict,
    registry: dict,
    resolved_terms_path: Optional[str],
    episode_rolled_up: Optional[str] = None,
) -> Tuple[Path, Path, Path, Dict[str, str], List[dict], List[dict]]:
    reg_path = Path(manifest.get("season_terms_registry") or (manifest_p.parent / "season_terms_registry.json"))
    gloss_path = Path(manifest.get("season_glossary") or (manifest_p.parent / "season_glossary.json"))
    conflicts_path = manifest_p.parent / "season_term_conflicts.json"
    resolved_doc = json.loads(Path(resolved_terms_path).read_text(encoding="utf-8-sig")) if resolved_terms_path else None
    season_glossary, conflicts, waived = _evaluate_season_registry(registry, resolved_terms=resolved_doc)

    reg_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    gloss_path.write_text(json.dumps(season_glossary, ensure_ascii=False, indent=2), encoding="utf-8")
    conflict_doc: dict = {
        "rolled_up_episodes": registry.get("rolled_up_episodes", []),
        "conflicts_count": len(conflicts),
        "conflicts": conflicts,
        "waived": waived,
    }
    if episode_rolled_up is not None:
        conflict_doc = {"episode_rolled_up": episode_rolled_up, **conflict_doc}
    conflicts_path.write_text(json.dumps(conflict_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return reg_path, gloss_path, conflicts_path, season_glossary, conflicts, waived


def cmd_season_rollup(args: argparse.Namespace) -> None:
    """Roll up one completed episode's verified canonical terms into season_terms_registry.json & season_glossary.json."""
    manifest_p = Path(args.manifest).resolve()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8-sig"))
    reg_path = Path(manifest.get("season_terms_registry") or (manifest_p.parent / "season_terms_registry.json"))
    registry = json.loads(reg_path.read_text(encoding="utf-8-sig")) if reg_path.is_file() else {"rolled_up_episodes": [], "terms": {}}

    merged_p = Path(args.merged) if args.merged else None
    terms_p = Path(args.terms) if args.terms else None
    ep_terms = _load_episode_canonical_terms(merged_p, terms_p)
    touched = _merge_terms_into_registry(registry, args.episode, ep_terms)

    for ep in manifest.get("episodes", []):
        if ep.get("episode_id") == args.episode:
            ep["status"] = "rolled_up"
            ep["merged_findings"] = str(merged_p.resolve()) if merged_p else ep.get("merged_findings")
            ep["terms_rolled_up_count"] = touched
            break

    # Record season_font_baseline on first rolled-up episode (allows E02+ to skip redundant font_specimen.png reads)
    if not manifest.get("season_font_baseline") and merged_p is not None:
        asum_p = merged_p.resolve().parent / "audit" / "audit_summary.json"
        if asum_p.is_file():
            try:
                asum_d = json.loads(asum_p.read_text(encoding="utf-8-sig"))
                fsig = (asum_d.get("font_diagnostics") or {}).get("font_signature")
                if isinstance(fsig, dict) and fsig.get("median_bbox_h_px") is not None:
                    manifest["season_font_baseline"] = {"episode": args.episode, **fsig}
            except Exception:
                pass

    reg_path, gloss_path, conflicts_path, season_glossary, conflicts, waived = _save_season_outputs(
        manifest_p, manifest, registry, args.resolved_terms, episode_rolled_up=args.episode,
    )

    if conflicts and not args.allow_conflicts:
        fail_agent(
            args.json,
            error_code="SEASON_TERM_CONFLICTS",
            message=f"Episode {args.episode} introduced {len(conflicts)} cross-episode terminology conflict(s).",
            details={
                "episode": args.episode,
                "conflicts_count": len(conflicts),
                "conflicts": conflicts,
                "season_term_conflicts_json": str(conflicts_path.resolve()),
                "season_glossary_json": str(gloss_path.resolve()),
            },
            next_actions=[
                "Unify conflicting translations in the episode's batch/plan edits and re-run `merge-batches` + `season rollup`.",
                "Or document deliberate cross-episode variants in `season_resolved_terms.json` and pass `--resolved-terms`.",
            ],
            exit_code=EXIT_BLOCKED,
        )

    payload = {
        "status": "PASS",
        "episode": args.episode,
        "episode_terms_merged": touched,
        "rolled_up_episodes": registry.get("rolled_up_episodes", []),
        "season_glossary_count": len(season_glossary),
        "conflicts_count": len(conflicts),
        "waived_count": len(waived),
        "artifacts": {
            "season_manifest": str(manifest_p),
            "season_terms_registry": str(reg_path.resolve()),
            "season_glossary": str(gloss_path.resolve()),
            "season_term_conflicts": str(conflicts_path.resolve()),
        },
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Season rollup PASS [{args.episode}]: +{touched} terms -> {len(season_glossary)} total in {gloss_path} (conflicts={len(conflicts)})")


def cmd_season_check(args: argparse.Namespace) -> None:
    """Verify full-season episode coverage and 0 unresolved cross-episode terminology conflicts."""
    manifest_p = Path(args.manifest).resolve()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8-sig"))
    reg_path = Path(manifest.get("season_terms_registry") or (manifest_p.parent / "season_terms_registry.json"))
    registry = json.loads(reg_path.read_text(encoding="utf-8-sig")) if reg_path.is_file() else {"rolled_up_episodes": [], "terms": {}}

    auto_rolled = []
    if not args.no_auto_rollup:
        for ep in manifest.get("episodes", []):
            ep_id = ep.get("episode_id")
            ep_scratch = Path(ep.get("ep_scratch_dir", ""))
            mf_cand = Path(ep["merged_findings"]) if ep.get("merged_findings") else (ep_scratch / "merged_findings.json")
            tc_cand = ep_scratch / "term_conflicts.json"
            if mf_cand.is_file() or tc_cand.is_file():
                ep_terms = _load_episode_canonical_terms(mf_cand if mf_cand.is_file() else None, tc_cand if tc_cand.is_file() else None)
                if ep_terms:
                    touched = _merge_terms_into_registry(registry, ep_id, ep_terms)
                    ep["status"] = "rolled_up"
                    ep["terms_rolled_up_count"] = touched
                    auto_rolled.append(ep_id)

    reg_path, gloss_path, conflicts_path, season_glossary, conflicts, waived = _save_season_outputs(
        manifest_p, manifest, registry, args.resolved_terms,
    )

    rolled_set = set(registry.get("rolled_up_episodes", []))
    all_eps = [ep.get("episode_id") for ep in manifest.get("episodes", [])]
    pending_eps = [e for e in all_eps if e not in rolled_set]

    if conflicts and not args.allow_conflicts:
        fail_agent(
            args.json,
            error_code="SEASON_TERM_CONFLICTS",
            message=f"Season check found {len(conflicts)} unresolved cross-episode terminology conflict(s).",
            details={
                "conflicts_count": len(conflicts),
                "conflicts": conflicts,
                "pending_episodes": pending_eps,
                "season_term_conflicts_json": str(conflicts_path.resolve()),
            },
            next_actions=[
                "Inspect `season_term_conflicts.json` and align the conflicting episode(s), or waive via `--resolved-terms`.",
            ],
            exit_code=EXIT_BLOCKED,
        )

    status = "PASS" if not pending_eps else "REVIEW"
    payload = {
        "status": status,
        "episodes_total": len(all_eps),
        "episodes_rolled_up": len(all_eps) - len(pending_eps),
        "pending_episodes": pending_eps,
        "auto_rolled_episodes": auto_rolled,
        "season_glossary_count": len(season_glossary),
        "conflicts_count": len(conflicts),
        "waived_count": len(waived),
        "artifacts": {
            "season_manifest": str(manifest_p),
            "season_terms_registry": str(reg_path.resolve()),
            "season_glossary": str(gloss_path.resolve()),
            "season_term_conflicts": str(conflicts_path.resolve()),
        },
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(
            f"Season check [{status}]: {payload['episodes_rolled_up']}/{payload['episodes_total']} episodes rolled up, "
            f"{len(season_glossary)} unified terms, {len(conflicts)} conflicts"
        )
        if pending_eps:
            print(f"  Pending episodes: {pending_eps}")

def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Agent-native pre-edit subtitle audit CLI (SUP/PGS + video/audio, Win/macOS/Linux)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("env", help="Check detected core & optional CLI tools (ffmpeg/libass, mkvtoolnix, libpgs, seconv, proofpgs)")
    p0.add_argument("--out-json", help="Optional JSON output path")
    p0.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p0.set_defaults(func=cmd_env)

    p1 = sub.add_parser("probe", help="Inspect video/audio/subtitle streams")
    p1.add_argument("target", help="Video file or directory")
    p1.add_argument("--out-json", help="Optional JSON output path (always saves 100% of streams)")
    p1.add_argument("--full-streams", action="store_true", help="Do not compact stdout JSON on >12-stream Remux containers")
    p1.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p1.set_defaults(func=cmd_probe)

    p_es = sub.add_parser("extract-sup", help="Extract a PGS (.sup) track quickly via libpgs -> mkvextract -> ffmpeg")
    p_es.add_argument("video", help="Source video file (.mkv/.m2ts/.mp4)")
    p_es.add_argument("--stream", type=int, required=True, help="ffprobe stream index")
    p_es.add_argument("--out", required=True, help="Output .sup path")
    p_es.add_argument("--start", help="Optional start timestamp (HH:MM:SS or seconds) for range extraction")
    p_es.add_argument("--end", help="Optional end timestamp (HH:MM:SS or seconds) for range extraction")
    p_es.add_argument("--backend", choices=["auto", "libpgs", "mkvextract", "ffmpeg"], default="auto", help="Extraction backend (default auto)")
    p_es.add_argument("--libpgs", help="Optional explicit libpgs binary path")
    p_es.add_argument("--mkvextract", help="Optional explicit mkvextract binary path")
    p_es.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p_es.set_defaults(func=cmd_extract_sup)

    p2 = sub.add_parser("extract-ref", help="Extract reference subtitle stream to .srt (auto-OCRs PGS via seconv if installed)")
    p2.add_argument("video", help="Source video file OR standalone .sup file")
    p2.add_argument("--stream", type=int, help="ffprobe stream index (required for video containers; omit for standalone .sup)")
    p2.add_argument("--out", required=True, help="Output .srt/.ass path")
    p2.add_argument("--extra-stream", type=int, help="Optional 2nd text subtitle stream (e.g. Forced) extracted in the SAME single container pass")
    p2.add_argument("--extra-out", help="Output .srt/.ass path for --extra-stream")
    p2.add_argument("--sup-out", help="Optional path to save intermediate extracted .sup for PGS tracks")
    p2.add_argument("--keep-sup", action="store_true", help="Keep temporary .sup file after OCR")
    p2.add_argument("--backend", choices=["auto", "libpgs", "mkvextract", "ffmpeg"], default="auto", help="PGS extraction backend")
    p2.add_argument("--ocr-backend", choices=["auto", "seconv", "pgsrip", "rapidocr"], default="auto", help="PGS OCR backend (default auto: seconv -> pgsrip -> rapidocr)")
    p2.add_argument("--seconv", help="Optional explicit Subtitle Edit 5 seconv binary path")
    p2.add_argument("--pgsrip", help="Optional explicit pgsrip binary path")
    p2.add_argument("--ocr-engine", help="Override OCR engine (seconv: applevision/tesseract; pgsrip: rapidocr/tesseract)")
    p2.add_argument("--ocr-lang", help="Override OCR language (e.g. eng, chi_sim, jpn)")
    p2.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p2.set_defaults(func=cmd_extract_ref)

    p3 = sub.add_parser("sheets", help="Export ultra-low-token audit batches (review=0-token RapidOCR+TSV, spot=40-row fast TSV or 1-2 PNGs, full-vision, style-only)")
    p3.add_argument("sup", help="Source .sup file")
    p3.add_argument("--out-dir", required=True, help="Output directory for audit_index.json, prescan_summary.json & review_batches.json")
    p3.add_argument("--review-mode", choices=["review", "spot", "full-vision", "style-only"], default="review", help="Audit mode: review (default: 0-token RapidOCR + compact TSV), spot (fast 40-row TSV or --spot-vision PNGs), full-vision, style-only")
    p3.add_argument("--batch-lines", type=int, default=900, help="Lines per compact TSV batch in `review` mode (default 900 -> 1 batch/episode, 1-2 batches/film)")
    p3.add_argument("--season-manifest", help="Optional season_manifest.json to compare font_signature against season baseline")
    p3.add_argument("--spot-samples", type=int, default=40, help="Target stratified sample lines in `spot` mode (default 40)")
    p3.add_argument("--spot-vision", action="store_true", help="Force 1-2 PNG sheets (`spot_p*.png`) instead of fast 40-row TSV in `spot` mode")
    p3.add_argument("--all-nonbot-png", action="store_true", help="Render ALL non-bottom clusters as PNGs instead of 0-token ad-filtered confirmation PNGs")
    p3.add_argument("--no-skip-trivial", action="store_true", help="Keep uncontested 1-2 word trivial interjections (Yes/No/Okay) in review TSV")
    p3.add_argument("--no-autofix", action="store_true", help="Disable 0-token deterministic auto-fixes (missing diacritics, stray HTML tags)")
    p3.add_argument("--ref", help="Optional reference .srt/.ass path")
    p3.add_argument("--sdh", help="Optional SDH .srt path for speaker context")
    p3.add_argument("--forced-ref", help="Optional Forced .srt/.ass path to tag non-primary-language dialogue rows")
    p3.add_argument("--secondary-ref", help="Optional secondary English .srt/.ass path (seeds proper nouns for non-Latin works)")
    p3.add_argument("--video", help="Optional source video path to compare video HDR transfer vs PGS palette range & detect audio lang")
    p3.add_argument("--proofpgs", action="store_true", help="Also invoke ProofPGS `--mode validate` if installed")
    p3.add_argument("--no-auto-box", action="store_true", help="Disable histogram auto-calibration of bottom dialogue box")
    p3.add_argument("--y-min", type=int, default=None, help="Explicit bottom dialogue y_min (1080p baseline; disables auto-box)")
    p3.add_argument("--y2-min", type=int, default=None, help="Explicit bottom dialogue y2_min (disables auto-box)")
    p3.add_argument("--y2-max", type=int, default=None, help="Explicit bottom dialogue y2_max (disables auto-box)")
    p3.add_argument("--h-max", type=int, default=None, help="Explicit bottom dialogue max height (disables auto-box)")
    p3.add_argument("--per-page", type=int, default=25, help="Rows per audit/spot PNG page (default 25)")
    p3.add_argument("--batch-size", type=int, default=4, help="Sheets per review batch in `full-vision` mode (recommended 3-5, default 4)")
    p3.add_argument("--glossary", help="Optional JSON glossary ({'SourceTerm': '大陆官译'}) injected into all batches & 0-token scanner")
    p3.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p3.set_defaults(func=cmd_sheets)

    p_ps = sub.add_parser("proof-sheet", help="Render ONLY 1-2 original SUP bitmap confirmation sheets for flagged edits, inserts & low-OCR rows")
    p_ps.add_argument("sup", help="Source .sup file")
    p_ps.add_argument("--merged", required=True, help="Path to merged_findings.json")
    p_ps.add_argument("--audit-dir", help="Audit directory containing audit_index.json (auto-inferred from merged_findings manifest if omitted)")
    p_ps.add_argument("--ref", help="Optional reference .srt/.ass path")
    p_ps.add_argument("--out-dir", required=True, help="Output directory for proof_p*.png & proof_decisions_template.json")
    p_ps.add_argument("--max-low-ocr", type=int, default=30, help="Max low-OCR-confidence rows to include (default 30)")
    p_ps.add_argument("--sanity-samples", type=int, default=6, help="Extra evenly-spaced sanity rows to verify OCR quality (default 6)")
    p_ps.add_argument("--per-page", type=int, default=26, help="Rows per compact proof PNG page (default 26)")
    p_ps.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p_ps.set_defaults(func=cmd_proof_sheet)

    p_mb = sub.add_parser("merge-batches", help="Verify 100%% coverage, 0-token terminology consistency, tiered audio split & spot-check escalation gate")
    p_mb.add_argument("--manifest", required=True, help="Path to review_batches.json generated by `sheets` or `ass_unify --export-batches`")
    p_mb.add_argument("--inputs", nargs="*", help="Optional separate batch JSON files")
    p_mb.add_argument("--batch-dir", help="Optional directory containing per-batch JSON files (auto-checks batches_out/ if omitted)")
    p_mb.add_argument("--out", required=True, help="Output merged findings JSON path")
    p_mb.add_argument("--disputed-out", help="Output JSON path for items requiring direct audio verification (default: disputed_clips.json)")
    p_mb.add_argument("--terms-out", help="Output JSON path for cross-batch terminology conflict report (default: term_conflicts.json)")
    p_mb.add_argument("--glossary", help="Optional JSON glossary overriding/supplementing manifest glossary")
    p_mb.add_argument("--resolved-terms", help="Optional JSON waivers for deliberate polysemy / character-specific variants")
    p_mb.add_argument("--no-strict-terms", action="store_true", help="Do not block on batches with watch_terms that returned empty `terms: []`")
    p_mb.add_argument("--allow-term-conflicts", action="store_true", help="Report conflicts without exiting code 2")
    p_mb.add_argument("--no-escalate", action="store_true", help="Do not block with SPOT_ESCALATE_TO_REVIEW if `spot` mode exceeds defect threshold")
    p_mb.add_argument("--max-batch-pages", type=int, default=5, help="Max sheets allowed per review batch (default 5)")
    p_mb.add_argument("--allow-large-batch", action="store_true", help="Allow batches larger than --max-batch-pages")
    p_mb.add_argument("--keep-ocr-punct-edits", action="store_true", help="Disable 0-token Path A SUP OCR whitespace/punctuation false-positive filter")
    p_mb.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p_mb.set_defaults(func=cmd_merge_batches)

    p4 = sub.add_parser("clip", help="Extract .mp3 audio clip(s) + decoded SUP PNGs + audio_batches_in/ + audio_review_checklist.md")
    p4.add_argument("video", help="Source video file")
    p4.add_argument("--sup", help="Optional source .sup file (used for decoded PNGs & dynamic event end-time lookup)")
    p4.add_argument("--ref", help="Optional reference .srt/.ass file (auto-discovers ../ref.srt; adds surrounding context to A0X_input.json)")
    p4.add_argument("--glossary", help="Optional glossary JSON (auto-discovers audit/season glossary; injects matching terms into A0X_input.json)")
    p4.add_argument("--time", help="Single timestamp (seconds or HH:MM:SS.mmm)")
    p4.add_argument("--times", help="Comma-separated timestamps for batch extraction")
    p4.add_argument("--from-json", help="Batch-extract clips from disputed_clips.json, merged_findings.json, or plan.json")
    p4.add_argument("--proof-json", help="Optional proof_decisions.json to skip OCR false positives (drop_edit/drop_insert) before extracting clips")
    p4.add_argument("--out-dir", required=True, help="Output directory")
    p4.add_argument("--pad", type=float, default=2.0, help="Fallback half-window seconds when event end is unknown (default 2.0)")
    p4.add_argument("--lead", type=float, default=0.8, help="Lead-in seconds before event start (default 0.8)")
    p4.add_argument("--tail", type=float, default=0.8, help="Tail-out seconds after event end (default 0.8)")
    p4.add_argument("--max-dur", type=float, default=12.0, help="Max dynamic clip duration seconds (default 12.0)")
    p4.add_argument("--with-pngs", action="store_true", help="Also export per-clip decoded SUP PNGs in --from-json mode (default off to avoid redundant vision tokens after proof-sheet)")
    p4.add_argument("--audio-index", default="auto", help="0-based audio stream index or 'auto' (default 'auto' picks original track)")
    p4.add_argument("--audio-lang", help="Optional preferred audio language code (e.g. jpn, kor, eng, chi)")
    p4.add_argument("--workers", type=int, default=4, help="Parallel ffmpeg workers for batch clip extraction (default 4)")
    p4.add_argument("--batch-size", type=int, default=10, help="Clips per subagent audio batch when --from-json is set (0 disables sharding, default 10)")
    p4.add_argument("--full-frame", action="store_true", help="Render full frame instead of cropped bbox")
    p4.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p4.set_defaults(func=cmd_clip)

    p_bp = sub.add_parser("build-plan", help="Deterministically compile merged_findings.json + optional proof_decisions.json + audio_batches_out/*.json into plan.json")
    p_bp.add_argument("--merged", required=True, help="Path to merged_findings.json")
    p_bp.add_argument("--proof-json", help="Optional visual proof decisions JSON (drops OCR false positives / revises edits before audio merge)")
    p_bp.add_argument("--audio-dir", help="Directory containing verified audio batch JSON outputs (e.g. clips/audio_batches_out)")
    p_bp.add_argument("--audio-inputs", nargs="*", help="Optional explicit verified audio JSON files")
    p_bp.add_argument("--out", required=True, help="Output plan.json path")
    p_bp.add_argument("--recolor-mode", choices=["spec_black", "neutral_only", "none"], default="spec_black", help="Default palette unification mode (default spec_black)")
    p_bp.add_argument("--target-rgb", help="Target fill color ('sdr'=#E8E4E4, 'hdr'=#B6B2B2, or '#RRGGBB')")
    p_bp.add_argument("--strip-regions", help="Optional JSON file containing strip_regions array")
    p_bp.add_argument("--strip-event-ids", default="", help="Optional comma-separated event IDs to strip")
    p_bp.add_argument("--retime-json", help="Optional JSON file containing retime config ({scale, offset_ms} or {segments})")
    p_bp.add_argument("--no-calibrated-box", action="store_true", help="Do not embed calibrated_dialogue_box from merged_findings.json")
    p_bp.add_argument("--allow-pending", action="store_true", help="Allow pending_user_audio items into plan.json without blocking")
    p_bp.add_argument("--retypeset-mode", choices=["edits_only", "all_bottom_dialogue"], default="edits_only", help="Retypeset mode: edits_only (default lossless PDS) or all_bottom_dialogue (rebuild all bottom lines in 方正粗圆_GBK)")
    p_bp.add_argument("--retypeset-source", help="Optional verified .srt/.ass path supplying text for unmodified bottom lines in all_bottom_dialogue mode")
    p_bp.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p_bp.set_defaults(func=cmd_build_plan)

    p5 = sub.add_parser("onset", help="Measure acoustic speech onset vs SUP & reference timestamps")
    p5.add_argument("video", help="Source video file")
    p5.add_argument("sup", help="Source .sup file")
    p5.add_argument("--times", required=True, help="Comma-separated timestamps (sec or HH:MM:SS)")
    p5.add_argument("--ref", help="Optional reference .srt/.ass file")
    p5.add_argument("--audio-index", default="auto", help="0-based audio stream index or 'auto' (default 'auto')")
    p5.add_argument("--audio-lang", help="Optional preferred audio language code")
    p5.add_argument("--center-only", action="store_true", help="Isolate FC center channel (for 5.1/7.1 tracks)")
    p5.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    p5.set_defaults(func=cmd_onset)

    p_season = sub.add_parser("season", help="Multi-episode TV season coordinator (scan / rollup / check)")
    season_sub = p_season.add_subparsers(dest="season_cmd", required=True)

    ps_scan = season_sub.add_parser("scan", help="Scan season dir (read-only), pair videos & subs, probe episodes, init registry")
    ps_scan.add_argument("season_dir", help="Read-only source TV season folder (flat SxxExx files or nested episode folders)")
    ps_scan.add_argument("--out-dir", required=True, help="External scratch directory for season_manifest.json & registry")
    ps_scan.add_argument("--no-probe", action="store_true", help="Skip ffprobe per episode (fast filesystem pairing only)")
    ps_scan.add_argument("--max-depth", type=int, default=2, help="Directory recursion depth (default 2)")
    ps_scan.add_argument("--glossary", help="Optional seed JSON glossary ({'SourceTerm': '大陆官译'})")
    ps_scan.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    ps_scan.set_defaults(func=cmd_season_scan)

    ps_roll = season_sub.add_parser("rollup", help="Roll up a completed episode's verified canonical terms into season_glossary.json")
    ps_roll.add_argument("--manifest", required=True, help="Path to season_manifest.json")
    ps_roll.add_argument("--episode", required=True, help="Episode ID (e.g. S01E01)")
    ps_roll.add_argument("--merged", required=True, help="Path to episode's merged_findings.json")
    ps_roll.add_argument("--terms", help="Optional explicit episode term_conflicts.json")
    ps_roll.add_argument("--resolved-terms", help="Optional cross-episode waiver JSON")
    ps_roll.add_argument("--allow-conflicts", action="store_true", help="Report conflicts without exiting code 2")
    ps_roll.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    ps_roll.set_defaults(func=cmd_season_rollup)

    ps_chk = season_sub.add_parser("check", help="Auto-rollup completed episodes and verify 0 cross-episode terminology conflicts")
    ps_chk.add_argument("--manifest", required=True, help="Path to season_manifest.json")
    ps_chk.add_argument("--resolved-terms", help="Optional cross-episode waiver JSON")
    ps_chk.add_argument("--no-auto-rollup", action="store_true", help="Check only already rolled-up registry without scanning episode dirs")
    ps_chk.add_argument("--allow-conflicts", action="store_true", help="Report conflicts without exiting code 2")
    ps_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    ps_chk.set_defaults(func=cmd_season_check)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
