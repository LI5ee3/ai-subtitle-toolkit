"""ass_unify.py — Universal SRT & ASS/SSA ordinary-dialogue unifier, text-batch exporter & libass verifier.

Follows the 方正粗圆_GBK subtitle specification:
- Accepts BOTH `.ass`/`.ssa` AND `.srt` inputs (auto-converts `.srt` into 1920x1080 spec `.ass` with
  automatic bilingual Chinese + secondary-language `{\\fs50}` splitting and `YCbCr Matrix: None`).
- For `.ass`/`.ssa`: preserves PlayResX/Y, LayoutRes, WrapStyle, ScaledBorderAndShadow, YCbCr Matrix,
  and ALL non-dialogue styles/events; inserts isolated `Style: 统一对白,...` scaled proportionally.
- Identifies ordinary dialogue by actual usage (auto-protects \\pos, \\move, \\org, \\clip, \\p1, karaoke \\k,
  non-empty Effect, signs/lyrics/notes).
- Auto-detects split bilingual ASS events (e.g., separate Chinese + English Dialogue lines at matching
  timestamps) and safely merges them into `中文\\N{\\fs<en>}English` when `--detect-split-bilingual` is set.
- Audits inline semantic tags (`{\\i1}` voiceover/thought, overlapping dual-speaker `{\\an8}`) and supports
  `--preserve-overlap-an8` / `--preserve-italics`.
- Exports pure-text AI Agent batched proofreading slices (`--export-batches`, 120 lines/batch against
  optional `--ref`, `--secondary-ref`, `--forced-ref`, with automatic `<ref>.meta.json` `ref_origin`
  OCR-typo warnings, compatible with `pgs_audit.py merge-batches` & `clip --from-json`!).
- Applies `--plan <plan.json>` (edits + inserts) with full `--strict-audio` anti-hallucination gate.
- Saves UTF-8 with BOM to a new file (never overwrites input) and optionally verifies via ffmpeg+libass.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pgs_core import (
    EXIT_BLOCKED,
    emit_agent_json,
    ensure_utf8_console,
    escape_ffmpeg_filter_path,
    extract_cross_batch_watch_terms,
    fail_agent,
    find_default_font_dir,
    find_ffmpeg,
    fmt_tc,
    generate_deterministic_autofixes,
    load_glossary,
    normalize_lang_code,
    parse_ref_sub,
    parse_tc_or_sec,
    prescan_aligned_rows,
    sanitize_ass_text,
    select_spot_check_rows,
    win_long_path,
    write_compact_tsv_batches,
)

STYLE_NAME = "统一对白"

PROTECTED_TAG_RE = re.compile(
    r"\\(?:(?:pos|move|org|i?clip)\(|p[1-9]\d*(?![A-Za-z])|(?:k[fot]?|K)\d|(?:fr[xyz]?|fa[xy])[0-9.+\-])"
)

STRIP_INLINE_TAG_RE = re.compile(
    r"\\(?:fn[^\\}]*|fs[0-9.+-]+|r[^\\}]*|[1-4]?c&?H?[0-9A-Fa-f]*&?|alpha&?H?[0-9A-Fa-f]*&?|[1-4]a&?H?[0-9A-Fa-f]*&?|"
    r"bord[0-9.+-]+|xbord[0-9.+-]+|ybord[0-9.+-]+|shad[0-9.+-]+|xshad[0-9.+-]+|yshad[0-9.+-]+|"
    r"b[0-9]+|i[01]|u[01]|s[01]|fscx[0-9.+-]+|fscy[0-9.+-]+|fsp[0-9.+-]+|blur[0-9.+-]+|be[0-9.+-]+|an[1-9]|a[0-9]+)"
)

STRIP_INLINE_TAG_KEEP_ITALIC_RE = re.compile(
    r"\\(?:fn[^\\}]*|fs[0-9.+-]+|r[^\\}]*|[1-4]?c&?H?[0-9A-Fa-f]*&?|alpha&?H?[0-9A-Fa-f]*&?|[1-4]a&?H?[0-9A-Fa-f]*&?|"
    r"bord[0-9.+-]+|xbord[0-9.+-]+|ybord[0-9.+-]+|shad[0-9.+-]+|xshad[0-9.+-]+|yshad[0-9.+-]+|"
    r"b[0-9]+|u[01]|s[01]|fscx[0-9.+-]+|fscy[0-9.+-]+|fsp[0-9.+-]+|blur[0-9.+-]+|be[0-9.+-]+|an[1-9]|a[0-9]+)"
)

DEFAULT_NON_DIALOGUE_STYLE_RE = re.compile(
    r"(?:sign|屏幕|贴字|路牌|注释|note|lyric|歌词|片名|title|credit|制作|字幕组|特效|fx|op|ed|kara|卡拉|前情|recap|staff)",
    re.IGNORECASE,
)

DEFAULT_AD_TEXT_PATTERNS = [
    r"(?:本字幕由|仅供学习交流|严禁用于商业|翻译[:：]|校对[:：]|时间轴[:：]|特效[:：]|后期[:：]|压制[:：]|招新|微信公众号|关注公众号)",
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NON_CJK_SCRIPT_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\uAC00-\uD7AF]")
ASS_TAG_BLOCK_RE = re.compile(r"\{([^}]*)\}")
ITALIC_TAG_RE = re.compile(r"\{[^}]*\\i1\b[^}]*\}")
AN8_TAG_RE = re.compile(r"\{[^}]*\\an8\b[^}]*\}")


def fmt_num(v: float) -> str:
    r = round(v, 2)
    return str(int(r)) if r == int(r) else f"{r:.2f}"


def sec_to_ass_tc(sec: float) -> str:
    cs = max(0, int(round(sec * 100.0)))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    rem = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{rem:02d}"


def read_text_auto(path: Path) -> str:
    raw = Path(win_long_path(path)).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "gb18030", "big5", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def strip_ass_tags(text: str) -> str:
    return ASS_TAG_BLOCK_RE.sub("", text)


def _classify_mono_lang(text: str) -> str:
    """Classify an ASS Dialogue text for split-bilingual pairing: 'zh', 'sec', 'mixed', or 'other'."""
    plain = strip_ass_tags(text).replace("\\N", " ").replace("\\n", " ").strip()
    if not plain:
        return "other"
    cjk_cnt = len(CJK_RE.findall(plain))
    sec_cnt = len(NON_CJK_SCRIPT_RE.findall(plain))
    # Pure/predominantly Chinese line (allows occasional Latin acronyms like DNA / FBI / TV)
    if cjk_cnt >= 1 and sec_cnt <= max(3, int(cjk_cnt * 0.35)):
        return "zh"
    # Pure secondary language (English, Kana, Hangul, Cyrillic, European accents) with zero CJK
    if cjk_cnt == 0 and sec_cnt >= 1:
        return "sec"
    if cjk_cnt >= 1 and sec_cnt >= 1:
        return "mixed"
    return "other"


def _strip_part_tags(seg: str, preserve_italics: bool = False) -> str:
    strip_rx = STRIP_INLINE_TAG_KEEP_ITALIC_RE if preserve_italics else STRIP_INLINE_TAG_RE

    def _clean_block(m: re.Match) -> str:
        inner = strip_rx.sub("", m.group(1))
        return f"{{{inner}}}" if inner.strip() else ""

    return ASS_TAG_BLOCK_RE.sub(_clean_block, seg)


def clean_dialogue_text(
    text: str,
    fs_en_s: str,
    ensure_q0: bool = False,
    preserve_an8: bool = False,
    preserve_italics: bool = False,
) -> str:
    """Clean style-overriding inline tags on ordinary dialogue while preserving bilingual \\N{\\fs<en>}."""
    text = sanitize_ass_text(text)
    if "\\N" in text:
        parts = text.split("\\N")
        cleaned = [_strip_part_tags(p, preserve_italics=preserve_italics) for p in parts]
        zh_lines = []
        sec_lines = []
        in_sec = False
        for idx, seg in enumerate(cleaned):
            if idx > 0 and not in_sec:
                plain = strip_ass_tags(seg).strip()
                cjk_cnt = len(CJK_RE.findall(plain))
                non_cjk_cnt = len(re.findall(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\uAC00-\uD7AF]", plain))
                if non_cjk_cnt > cjk_cnt or (idx == len(cleaned) - 1 and cjk_cnt == 0 and plain):
                    in_sec = True
            if in_sec:
                sec_lines.append(seg)
            else:
                zh_lines.append(seg)
        if sec_lines:
            sec_lines[0] = f"{{\\fs{fs_en_s}}}{sec_lines[0]}"
            result = "\\N".join(zh_lines + sec_lines)
        else:
            result = "\\N".join(cleaned)
    else:
        result = _strip_part_tags(text, preserve_italics=preserve_italics)

    prefix_tags = ""
    if preserve_an8 and "\\an8" not in result:
        prefix_tags += "\\an8"
    if ensure_q0 and "\\q0" not in result:
        prefix_tags += "\\q0"
    if prefix_tags:
        result = f"{{{prefix_tags}}}" + result
    return result


def detect_split_bilingual_pairs(
    ordinary_events: List[dict],
    tol_sec: float = 0.12,
) -> List[Tuple[int, int]]:
    """Find (zh_ord_idx, sec_ord_idx) pairs among ordinary ASS dialogue events that represent
    split Chinese + Secondary-language lines sharing matching timestamps (within `tol_sec`).
    Each event is matched at most once, preferring closest timing and distinct style names.
    """
    n = len(ordinary_events)
    if n < 2:
        return []

    langs = [_classify_mono_lang(ev["text"]) for ev in ordinary_events]
    # Build candidate edges (score, zh_idx, sec_idx)
    candidates: List[Tuple[Tuple[int, float, int], int, int]] = []
    # Sort indices by start_sec so we only scan nearby timestamps
    order = sorted(range(n), key=lambda i: (ordinary_events[i]["start_sec"], i))
    for pos, i in enumerate(order):
        li = langs[i]
        if li not in ("zh", "sec"):
            continue
        ei = ordinary_events[i]
        si, ti = ei["start_sec"], ei["end_sec"]
        dur_i = max(0.05, ti - si)
        for pos2 in range(pos + 1, n):
            j = order[pos2]
            ej = ordinary_events[j]
            sj, tj = ej["start_sec"], ej["end_sec"]
            if sj - si > tol_sec:
                break
            lj = langs[j]
            if not ((li == "zh" and lj == "sec") or (li == "sec" and lj == "zh")):
                continue
            ds = abs(si - sj)
            de = abs(ti - tj)
            if ds > tol_sec or de > tol_sec:
                continue
            ov = min(ti, tj) - max(si, sj)
            dur_j = max(0.05, tj - sj)
            if ov <= 0.5 * min(dur_i, dur_j):
                continue
            same_style_penalty = 1 if ei["style"].strip().lower() == ej["style"].strip().lower() else 0
            zh_i, sec_i = (i, j) if li == "zh" else (j, i)
            candidates.append(((same_style_penalty, ds + de, abs(i - j)), zh_i, sec_i))

    candidates.sort(key=lambda x: x[0])
    used = set()
    pairs: List[Tuple[int, int]] = []
    for _, zh_i, sec_i in candidates:
        if zh_i in used or sec_i in used:
            continue
        used.add(zh_i)
        used.add(sec_i)
        pairs.append((zh_i, sec_i))
    return pairs


def srt_to_ass_lines(srt_path: Path, play_x: int = 1920, play_y: int = 1080) -> List[str]:
    """Convert an .srt subtitle into canonical 方正粗圆_GBK spec .ass lines (YCbCr Matrix: None)."""
    txt = read_text_auto(srt_path)
    sy = play_y / 1080.0
    sx = play_x / 1920.0
    fs_zh_s = fmt_num(75.0 * sy)
    fs_en_s = fmt_num(50.0 * sy)
    bord_s = fmt_num(2.0 * sy)
    mx = int(round(10.0 * sx))
    my = int(round(10.0 * sy))

    out = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_x}",
        f"PlayResY: {play_y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: None",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: {STYLE_NAME},方正粗圆_GBK,{fs_zh_s},&H00E4E4E8,&H000000FF,&H00000000,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,{bord_s},{bord_s},2,{mx},{mx},{my},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for block in re.split(r"\r?\n\r?\n+", txt.strip()):
        ls = [l.strip() for l in block.splitlines() if l.strip()]
        if len(ls) < 2:
            continue
        tc_idx = 1 if "-->" in ls[1] else (0 if "-->" in ls[0] else -1)
        if tc_idx < 0:
            continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", ls[tc_idx])
        if not m:
            continue
        s_sec = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4].ljust(3, "0")[:3]) / 1000.0
        e_sec = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8].ljust(3, "0")[:3]) / 1000.0
        if e_sec <= s_sec:
            e_sec = s_sec + 0.1
        body_lines = []
        for ln in ls[tc_idx + 1 :]:
            cleaned_ln = re.sub(r"</?(?:i|b|u|font[^>]*)>", "", ln, flags=re.IGNORECASE).strip()
            if cleaned_ln:
                body_lines.append(cleaned_ln)
        if not body_lines:
            continue
        body = clean_dialogue_text("\\N".join(body_lines), fs_en_s)
        out.append(f"Dialogue: 0,{sec_to_ass_tc(s_sec)},{sec_to_ass_tc(e_sec)},{STYLE_NAME},,0,0,0,,{body}")
    return out


def verify_ass_with_libass(ass_path: Path, font_dir: str, out_png: Optional[Path] = None) -> dict:
    """Smoke-test ASS rendering with ffmpeg+libass to confirm FZY4K--GBK1-0 loads with zero fallback."""
    ap = escape_ffmpeg_filter_path(ass_path)
    fd = escape_ffmpeg_filter_path(font_dir)
    sample_t = 5.0
    for line in read_text_auto(ass_path).splitlines():
        if line.startswith("Dialogue:") and f",{STYLE_NAME}," in line:
            parts = line.split(",", 9)
            if len(parts) >= 3:
                m = re.match(r"(\d+):(\d+):(\d+)\.(\d+)", parts[1].strip())
                if m:
                    sample_t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 100.0 + 0.1
                    break
    target = str(out_png) if out_png else "pipe:1"
    fmt_args = ["-frames:v", "1", target] if out_png else ["-frames:v", "1", "-f", "null", "-"]
    ffmpeg_bin = find_ffmpeg(need_libass=True)
    cmd = [
        ffmpeg_bin, "-v", "info", "-y",
        "-f", "lavfi", "-i", f"color=c=0x1e222c:s=1920x1080:r=1:d={sample_t + 2.0:.2f}",
        "-ss", f"{sample_t:.2f}",
        "-vf", f"ass='{ap}':fontsdir='{fd}'",
        *fmt_args,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = r.stderr
    font_hit = ("FZY4K--GBK1-0" in log) or ("方正粗圆_GBK" in log and "not found" not in log.lower())
    fallback_warns = [
        l.strip() for l in log.splitlines()
        if "glyph" in l.lower() or ("font" in l.lower() and ("not found" in l.lower() or "fallback" in l.lower()))
    ]
    return {
        "rc": r.returncode,
        "font_loaded": font_hit,
        "fallback_warnings": fallback_warns[:10],
        "sample_time_sec": round(sample_t, 2),
        "sample_png": str(out_png) if out_png else None,
    }


def _resolve_ref_metadata(ref_path: Optional[Path], explicit_origin: Optional[str] = None) -> Tuple[str, str]:
    """Read `<ref>.meta.json` produced by `pgs_audit.py extract-ref` to determine `ref_origin` and `ref_lang`."""
    ref_origin = "unknown"
    ref_lang = "und"
    if ref_path is not None:
        mp = ref_path.with_name(ref_path.name + ".meta.json")
        if mp.is_file():
            try:
                md = json.loads(mp.read_text(encoding="utf-8-sig"))
                ref_origin = str(md.get("ref_origin") or "text")
                ref_lang = str(md.get("lang") or "und")
            except Exception:
                ref_origin = "text"
        else:
            ref_origin = "text"
    if explicit_origin:
        ref_origin = explicit_origin.strip().lower()
    return ref_origin, ref_lang


def export_text_batches(
    dialogue_rows: List[dict],
    out_dir: Path,
    src_path: Path,
    ref_path: Optional[Path] = None,
    lines_per_batch: Optional[int] = None,
    glossary_path: Optional[Path] = None,
    ref_origin: Optional[str] = None,
    source_audio_lang: str = "und",
    secondary_ref_path: Optional[Path] = None,
    forced_ref_path: Optional[Path] = None,
    review_mode: str = "review",
    spot_samples: int = 40,
    skip_trivial: bool = True,
    enable_autofix: bool = True,
) -> dict:
    """Export pure-text AI Agent proofreading slices (`review_batches.json` + `batches_in/`).
    Modes:
      - `review` (default): 0-token full-film anomaly/term pre-scan + 0-token autofixes + self-contained ultra-compact TSV batches (500 lines/batch -> 2-3 batches/film, sparse defect-only output).
      - `spot`: 0-token full-film pre-scan + 1 tiny stratified spot-check TSV (~40 lines + anomalies) with auto-escalation threshold.
      - `full`: legacy 120-line full-JSON batches with mandatory full-film `terms` echo.
    Schema is 100% compatible with `pgs_audit.py merge-batches` and `pgs_audit.py clip --from-json`!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    batches_in_dir = out_dir / "batches_in"
    batches_out_dir = out_dir / "batches_out"
    batches_in_dir.mkdir(parents=True, exist_ok=True)
    batches_out_dir.mkdir(parents=True, exist_ok=True)

    mode = str(review_mode or "review").strip().lower()
    if mode not in ("review", "spot", "full"):
        mode = "review"
    eff_lines_per_batch = int(lines_per_batch) if lines_per_batch is not None else (500 if mode == "review" else 120)

    resolved_origin, ref_lang = _resolve_ref_metadata(ref_path, explicit_origin=ref_origin)
    ref_cues = parse_ref_sub(ref_path) if ref_path else []
    sec_ref_cues = parse_ref_sub(secondary_ref_path) if secondary_ref_path else []
    forced_cues = parse_ref_sub(forced_ref_path) if forced_ref_path else []

    def _overlaps_forced(t0: Optional[float], t1: Optional[float]) -> bool:
        if not forced_cues or t0 is None:
            return False
        hi = t1 if t1 is not None else t0 + 0.5
        for fc in forced_cues:
            if fc["end"] >= t0 - 0.35 and fc["start"] <= hi + 0.35:
                return True
        return False

    aligned_rows: List[dict] = []
    missing_ref: List[dict] = []

    if ref_cues:
        used_lines = set()
        for c in ref_cues:
            cands = [d for d in dialogue_rows if d["end_sec"] + 0.8 >= c["start"] and d["start_sec"] <= c["end"] + 0.8]
            best = min(cands, key=lambda d: abs(d["start_sec"] - c["start"])) if cands else None
            dt_ms = round((c["start"] - best["start_sec"]) * 1000.0, 1) if best else None
            if best:
                used_lines.add(best["line_num"])
            else:
                missing_ref.append(c)
            aligned_rows.append({
                "kind": "REF",
                "ref_id": c["id"],
                "ref_start": round(c["start"], 3),
                "ref_tc": fmt_tc(c["start"]),
                "ref_text": c["text"],
                "line_num": best["line_num"] if best else None,
                "start_sec": best["start_sec"] if best else None,
                "end_sec": best["end_sec"] if best else None,
                "start_tc": best["start_tc"] if best else None,
                "text": best["plain_text"] if best else None,
                "dt_ms": dt_ms,
                "missing_in_sub": best is None,
                "forced_overlap": _overlaps_forced(c["start"], c["end"]),
            })
        for d in dialogue_rows:
            if d["line_num"] not in used_lines:
                aligned_rows.append({
                    "kind": "SUB_EXTRA",
                    "ref_id": None, "ref_start": None, "ref_tc": None, "ref_text": None,
                    "line_num": d["line_num"],
                    "start_sec": d["start_sec"], "end_sec": d["end_sec"], "start_tc": d["start_tc"],
                    "text": d["plain_text"], "dt_ms": None, "missing_in_sub": False,
                    "forced_overlap": _overlaps_forced(d["start_sec"], d["end_sec"]),
                })
        aligned_rows.sort(key=lambda r: (r["ref_start"] if r["ref_start"] is not None else (r["start_sec"] or 0.0)))
    else:
        for d in dialogue_rows:
            aligned_rows.append({
                "kind": "SUB_ONLY",
                "ref_id": None, "ref_start": None, "ref_tc": None, "ref_text": None,
                "line_num": d["line_num"],
                "start_sec": d["start_sec"], "end_sec": d["end_sec"], "start_tc": d["start_tc"],
                "text": d["plain_text"], "dt_ms": None, "missing_in_sub": False,
                "forced_overlap": _overlaps_forced(d["start_sec"], d["end_sec"]),
            })

    for idx, r in enumerate(aligned_rows, 1):
        r["row_idx"] = idx

    glossary_norm, glossary_disp = load_glossary(glossary_path) if glossary_path else ({}, {})
    step = max(20, eff_lines_per_batch)
    batch_chunks = []
    batch_rows_map: Dict[str, List[dict]] = {}
    sec_batch_rows_map: Dict[str, List[dict]] = {}
    for bi in range(0, max(1, len(aligned_rows)), step):
        chunk = aligned_rows[bi : bi + step]
        bnum = bi // step + 1
        bid = f"B{bnum:02d}"
        batch_chunks.append((bi, bnum, bid, chunk))
        batch_rows_map[bid] = chunk
        if sec_ref_cues and chunk:
            t0_b = min((r["ref_start"] if r.get("ref_start") is not None else r.get("start_sec") or 0.0) for r in chunk)
            t1_b = max((r["ref_start"] if r.get("ref_start") is not None else r.get("end_sec") or 0.0) for r in chunk)
            sec_batch_rows_map[bid] = [
                {"row_idx": c["id"], "ref_text": c["text"]}
                for c in sec_ref_cues if t0_b - 1.0 <= c["start"] <= t1_b + 1.0
            ]

    per_batch_watch, global_watch = extract_cross_batch_watch_terms(
        batch_rows_map,
        glossary_display=glossary_disp,
        secondary_batch_rows_map=sec_batch_rows_map or None,
    )

    prescan_summary = prescan_aligned_rows(
        aligned_rows,
        glossary_norm=glossary_norm,
        watch_terms=global_watch,
        ref_origin=resolved_origin,
        source_audio_lang=source_audio_lang,
    )
    autofix_edits: List[dict] = []
    autofix_path: Optional[Path] = None
    if mode == "review" and enable_autofix:
        autofix_edits = generate_deterministic_autofixes(aligned_rows, ref_origin=resolved_origin, is_path_a=False)
        if autofix_edits:
            autofix_path = out_dir / "autofix_edits.json"
            autofix_path.write_text(json.dumps(autofix_edits, ensure_ascii=False, indent=2), encoding="utf-8")
    prescan_summary["autofix_edits_count"] = len(autofix_edits)

    index_path = out_dir / "text_audit_index.json"
    index_path.write_text(json.dumps(aligned_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    review_rules: List[str] = []
    if resolved_origin == "pgs_ocr":
        review_rules.append(
            "WARNING: `ref_text` was produced by PGS OCR (`ref_origin='pgs_ocr'`) and may contain OCR typos "
            "(e.g. I/l, rn/m, 0/O). Never overwrite clean target-subtitle text based solely on ref OCR typos; "
            "verify via direct audio if unsure."
        )
    if normalize_lang_code(source_audio_lang) == "zh":
        review_rules.append(
            f"ORIGINAL AUDIO IS CHINESE (`{source_audio_lang}`): Spoken Chinese is the ground truth, not English localization. "
            "Only fix typos/punctuation/timing; never back-translate English over faithful spoken Chinese."
        )
    if forced_cues:
        review_rules.append(
            "Rows marked `forced_overlap: true` / `FORCED` occur during non-primary-language speech. "
            "Never back-translate localized `ref_text` over faithful native speech; mark conflicts `disputed` for audio verification."
        )

    tsv_paths: List[str] = []
    spot_rows: List[dict] = []
    batches: List[dict] = []

    if mode == "review":
        batches, tsv_paths = write_compact_tsv_batches(
            rows=aligned_rows,
            batches_in_dir=batches_in_dir,
            batches_out_dir=batches_out_dir,
            review_mode="review",
            lines_per_batch=step,
            source_audio_lang=source_audio_lang,
            ref_origin=resolved_origin,
            ref_lang=ref_lang,
            glossary_disp=glossary_disp,
            review_rules=review_rules,
            prescan_summary=prescan_summary,
            is_path_a=False,
            page_prefix="chunk",
            skip_trivial=skip_trivial,
        )
        protocol_text = (
            "ULTRA-LOW-TOKEN 100% PURE-TEXT REVIEW: Dispatch 1 lightweight `flash` subagent per self-contained TSV batch "
            "(typically 2-3 batches/film; 1 batch for TV episodes). Read ONLY `tsv_path` (metadata/glossary/rules in `#` header), "
            "output ONLY actual defects using `row_idx`, then run `pgs_audit.py merge-batches` -> `clip` (disputed only)."
        )
    elif mode == "spot":
        spot_rows = select_spot_check_rows(aligned_rows, target_samples=max(10, int(spot_samples)))
        batches, tsv_paths = write_compact_tsv_batches(
            rows=spot_rows,
            batches_in_dir=batches_in_dir,
            batches_out_dir=batches_out_dir,
            review_mode="spot",
            lines_per_batch=max(len(spot_rows), 100),
            source_audio_lang=source_audio_lang,
            ref_origin=resolved_origin,
            ref_lang=ref_lang,
            glossary_disp=glossary_disp,
            review_rules=review_rules,
            prescan_summary=prescan_summary,
            is_path_a=False,
            page_prefix="chunk",
            skip_trivial=False,
        )
        protocol_text = (
            "FAST STRATIFIED SPOT-CHECK: Inspect ONLY the single compact `B01_spot.tsv` directly in main context (0 subagents). "
            "Write `B01_output.json` (`status: 'done'`) and run `pgs_audit.py merge-batches`. If >=3 serious defects (or >=8% defect rate) "
            "appear, `merge-batches` automatically triggers `SPOT_ESCALATE_TO_REVIEW` (exit 2) to upgrade to full `review` mode."
        )
    else:
        def _compact_text_row(r: dict) -> dict:
            out = {}
            for k, v in r.items():
                if v is None:
                    continue
                if v is False and k in ("missing_in_sub", "forced_overlap"):
                    continue
                out[k] = v
            return out

        for bi, bnum, bid, chunk in batch_chunks:
            page_token = f"chunk_{bnum:02d}"
            in_p = batches_in_dir / f"{bid}_input.json"
            out_p_b = batches_out_dir / f"{bid}_output.json"
            t0 = (chunk[0]["ref_tc"] or chunk[0]["start_tc"] or "00:00:00.000") if chunk else "00:00:00.000"
            t1 = (chunk[-1]["ref_tc"] or chunk[-1]["start_tc"] or "00:00:00.000") if chunk else "00:00:00.000"
            b_watch = per_batch_watch.get(bid, [])
            forced_cnt_b = sum(1 for r in chunk if r.get("forced_overlap"))
            in_doc = {
                "batch_id": bid,
                "pages": [page_token],
                "review_mode": "full",
                "output_path": str(out_p_b.resolve()),
                "t_start": t0,
                "t_end": t1,
                "source_audio_lang": source_audio_lang,
                "ref_origin": resolved_origin,
                "ref_lang": ref_lang,
                "forced_overlap_rows_count": forced_cnt_b,
                "glossary": glossary_disp,
                "watch_terms": b_watch,
                "review_rules": review_rules,
                "term_reporting_rule": (
                    "MANDATORY: Report EVERY proper noun, character/place/org/weapon name, and EVERY hit of `watch_terms` "
                    "or `glossary` observed in this batch inside `terms` (with exact current Chinese `zh`), EVEN IF you do not edit that line. "
                    "If the SAME term has >= 2 different translations WITHIN this batch, report EVERY distinct variant occurrence (not just the first)."
                ),
                "rows": [_compact_text_row(r) for r in chunk],
                "output_schema": {
                    "batch_id": bid,
                    "pages": [page_token],
                    "status": "done",
                    "edits": [
                        {
                            "line_num": 42,
                            "ref_id": 42,
                            "start_sec": "00:04:12.500",
                            "zh": "修订后中文",
                            "en": "Original English.",
                            "verify_kind": "mistranslation|typo|term|diacritic|polish|disputed",
                            "note": "原因",
                        }
                    ],
                    "inserts": [
                        {
                            "start_sec": "00:05:10.000",
                            "end_sec": "00:05:12.000",
                            "zh": "漏句中文",
                            "en": "Missing English.",
                            "note": "漏译补录",
                        }
                    ],
                    "terms": [
                        {
                            "term": "Oscorp",
                            "zh": "奥斯本工业",
                            "line_num": 42,
                            "ref_id": 42,
                            "start_sec": "00:04:12.500",
                        }
                    ],
                    "notes": "",
                },
            }
            in_p.write_text(json.dumps(in_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            batches.append({
                "batch_id": bid,
                "pages": [page_token],
                "input_json": str(in_p.resolve()),
                "output_json": str(out_p_b.resolve()),
                "row_range": [bi + 1, bi + len(chunk)],
                "t_start": t0,
                "t_end": t1,
                "watch_terms": b_watch,
                "status": "pending",
                "edits": [],
                "inserts": [],
                "terms": [],
                "notes": "",
            })
        protocol_text = (
            "LEGACY FULL-JSON MODE: Dispatch one fresh-context subagent per text batch. Each subagent reads `input_json`, "
            "reports `edits`, `inserts`, AND `terms`, and writes `output_json` with status='done'. Then run `pgs_audit.py merge-batches`."
        )

    prescan_path = out_dir / "prescan_summary.json"
    prescan_path.write_text(json.dumps(prescan_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    batches_path = out_dir / "review_batches.json"
    batches_doc = {
        "source_text_sub": str(src_path.resolve()),
        "review_mode": mode,
        "ref": str(ref_path.resolve()) if ref_path else None,
        "secondary_ref": str(secondary_ref_path.resolve()) if secondary_ref_path else None,
        "forced_ref": str(forced_ref_path.resolve()) if forced_ref_path else None,
        "source_audio_lang": source_audio_lang,
        "ref_origin": resolved_origin,
        "ref_lang": ref_lang,
        "text_audit_index": str(index_path.resolve()),
        "prescan_summary": str(prescan_path.resolve()),
        "autofix_edits": str(autofix_path.resolve()) if autofix_path else None,
        "autofix_edits_count": len(autofix_edits),
        "skipped_trivial_rows_count": prescan_summary.get("skipped_trivial_rows_count", 0),
        "glossary_path": str(glossary_path.resolve()) if glossary_path else None,
        "glossary": glossary_disp,
        "cross_batch_watch_terms_count": len(global_watch),
        "cross_batch_watch_terms": global_watch,
        "total_pages": len(batches),
        "spot_sampled_rows_count": len(spot_rows) if mode == "spot" else None,
        "escalation_threshold": {"max_defects": 3, "max_defect_rate": 0.08} if mode == "spot" else None,
        "lines_per_batch": step,
        "recommended_max_batch_size": 5,
        "batches_in_dir": str(batches_in_dir.resolve()),
        "batches_out_dir": str(batches_out_dir.resolve()),
        "protocol": protocol_text,
        "batches": batches,
    }
    batches_path.write_text(json.dumps(batches_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "review_mode": mode,
        "total_rows": len(aligned_rows),
        "spot_sampled_rows_count": len(spot_rows) if mode == "spot" else None,
        "missing_in_sub_count": len(missing_ref),
        "forced_overlap_rows_count": sum(1 for r in aligned_rows if r.get("forced_overlap")),
        "ref_origin": resolved_origin,
        "ref_lang": ref_lang,
        "source_audio_lang": source_audio_lang,
        "ocr_typo_warning_injected": resolved_origin == "pgs_ocr",
        "prescan_counts": {
            k: prescan_summary.get(k, 0) for k in (
                "missing_gaps_count", "forced_overlap_count", "length_anomalies_count",
                "text_glitches_count", "glossary_drifts_count", "suspected_term_splits_count",
                "autofix_edits_count", "skipped_trivial_rows_count",
            )
        },
        "autofix_edits": str(autofix_path.resolve()) if autofix_path else None,
        "batches_count": len(batches),
        "tsv_batches": tsv_paths,
        "cross_batch_watch_terms_count": len(global_watch),
        "cross_batch_watch_terms_top": [w["term"] for w in global_watch[:25]],
        "text_audit_index": str(index_path.resolve()),
        "prescan_summary": str(prescan_path.resolve()),
        "review_batches": str(batches_path.resolve()),
        "batches_in_dir": str(batches_in_dir.resolve()),
        "batches_out_dir": str(batches_out_dir.resolve()),
    }


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Universal SRT & ASS/SSA ordinary-dialogue unifier + Agent text-batch exporter")
    ap.add_argument("--in", dest="in_sub", required=True, help="Source .ass/.ssa or .srt file (read-only)")
    ap.add_argument("--out", dest="out_ass", help="Destination .ass file (UTF-8 BOM; required unless only --export-batches)")
    ap.add_argument("--detect-split-bilingual", action="store_true", help="Auto-merge separated Chinese + secondary-language ASS events into 中文\\N{\\fs50}English")
    ap.add_argument("--bilingual-tol-ms", type=float, default=120.0, help="Timestamp tolerance in ms when pairing split bilingual ASS events (default 120)")
    ap.add_argument("--preserve-overlap-an8", action="store_true", help="Preserve {\\an8} top-avoidance tag on ordinary dialogue lines that overlap another dialogue in time")
    ap.add_argument("--preserve-italics", action="store_true", help="Preserve inline {\\i1}/{\\i0} semantic italics on ordinary dialogue")
    ap.add_argument("--dialogue-styles", help="Comma-separated style names eligible as ordinary dialogue")
    ap.add_argument("--exclude-styles", help="Comma-separated style names to always keep untouched")
    ap.add_argument("--strip-ads", action="store_true", help="Strip fansub credit/ad Dialogue lines")
    ap.add_argument("--strip-regex", action="append", default=[], help="Extra regex pattern(s) for fansub ads/credits")
    ap.add_argument("--edits", help="Optional JSON list of {line_num or start, new_text} replacements")
    ap.add_argument("--plan", help="Optional unified plan.json ({edits, inserts}) with audio_status verification")
    ap.add_argument("--strict-audio", action="store_true", help="Hard-enforce audio verification on --plan")
    ap.add_argument("--export-batches", help="Export pure-text AI Agent review batches into this directory")
    ap.add_argument("--review-mode", choices=["review", "spot", "full"], default="review", help="Batch export mode: review (default: compact TSV 350 lines/batch + 0-token pre-scan), spot (1 tiny stratified spot TSV), full (legacy 120-line JSON)")
    ap.add_argument("--spot-samples", type=int, default=40, help="Target stratified sample lines in `spot` mode (default 40)")
    ap.add_argument("--ref", help="Optional official reference .srt/.ass for --export-batches alignment")
    ap.add_argument("--ref-origin", choices=["text", "pgs_ocr", "unknown"], help="Override reference origin (auto-read from <ref>.meta.json if omitted)")
    ap.add_argument("--secondary-ref", help="Optional secondary English .srt/.ass path (seeds proper nouns for non-Latin works)")
    ap.add_argument("--forced-ref", help="Optional Forced .srt/.ass path to tag non-primary-language dialogue rows")
    ap.add_argument("--source-audio-lang", default="und", help="Original spoken audio language code (e.g. eng, jpn, kor, chi)")
    ap.add_argument("--glossary", help="Optional JSON glossary ({'SourceTerm': '大陆官译'}) injected into all text batches")
    ap.add_argument("--batch-lines", type=int, default=None, help="Lines per text batch (default: 500 in `review` mode, 120 in `full` mode)")
    ap.add_argument("--no-skip-trivial", action="store_true", help="Keep uncontested 1-2 word trivial interjections (Yes/No/Okay) in review TSV")
    ap.add_argument("--no-autofix", action="store_true", help="Disable 0-token deterministic auto-fixes (missing diacritics, stray HTML tags)")
    ap.add_argument("--font-dir", help="Directory containing 方正粗圆_GBK.ttf (for --verify)")
    ap.add_argument("--verify", action="store_true", help="Run ffmpeg+libass font load verification")
    ap.add_argument("--sample-png", help="Optional PNG path for --verify rendered frame")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    args = ap.parse_args()

    in_p = Path(args.in_sub)
    if not args.out_ass and not args.export_batches:
        raise SystemExit("Provide --out <dest.ass> and/or --export-batches <dir>.")
    if args.out_ass and in_p.resolve() == Path(args.out_ass).resolve():
        raise SystemExit("Refusing to overwrite input subtitle; --out must differ from --in.")

    is_srt = in_p.suffix.lower() == ".srt"
    raw_lines = srt_to_ass_lines(in_p) if is_srt else read_text_auto(in_p).splitlines()

    # 1. Resolve PlayResX / PlayResY / WrapStyle FIRST so proportional font sizes are known everywhere
    play_x, play_y = 1920, 1080
    orig_wrap = 0
    for l in raw_lines:
        ls = l.strip()
        if ls.lower().startswith("playresx:"):
            play_x = int(float(ls.split(":", 1)[1].strip()))
        elif ls.lower().startswith("playresy:"):
            play_y = int(float(ls.split(":", 1)[1].strip()))
        elif ls.lower().startswith("wrapstyle:"):
            orig_wrap = int(ls.split(":", 1)[1].strip())

    sy = play_y / 1080.0
    sx = play_x / 1920.0
    fs_zh_s = fmt_num(75.0 * sy)
    fs_en_s = fmt_num(50.0 * sy)
    bord_s = fmt_num(2.0 * sy)
    mx = int(round(10.0 * sx))
    my = int(round(10.0 * sy))
    new_style_line = (
        f"Style: {STYLE_NAME},方正粗圆_GBK,{fs_zh_s},&H00E4E4E8,&H000000FF,&H00000000,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,{bord_s},{bord_s},2,{mx},{mx},{my},1"
    )

    allow_styles = {s.strip() for s in args.dialogue_styles.split(",") if s.strip()} if args.dialogue_styles else None
    deny_styles = {s.strip() for s in args.exclude_styles.split(",") if s.strip()} if args.exclude_styles else set()
    ad_regexes = [re.compile(p, re.IGNORECASE) for p in ((DEFAULT_AD_TEXT_PATTERNS if args.strip_ads else []) + args.strip_regex)]

    edits_by_line: Dict[int, dict] = {}
    edits_by_start: Dict[str, str] = {}
    plan_inserts: List[dict] = []
    audio_summary = None

    def _item_to_ass_text(ed: dict) -> str:
        if ed.get("new_text") is not None:
            return sanitize_ass_text(ed["new_text"])
        if ed.get("ass_text") is not None:
            return sanitize_ass_text(ed["ass_text"])
        zh = sanitize_ass_text(ed.get("zh", "")).strip()
        en = sanitize_ass_text(ed.get("en", "")).strip()
        return f"{zh}\\N{{\\fs{fs_en_s}}}{en}" if en else zh

    def _extract_expected_start_sec(ed: dict) -> Optional[float]:
        for key in ("start_sec", "start"):
            val = ed.get(key)
            if val is not None and str(val).strip() != "":
                try:
                    return parse_tc_or_sec(str(val).strip())
                except Exception:
                    continue
        return None

    if args.edits:
        for ed in json.loads(Path(args.edits).read_text(encoding="utf-8-sig")):
            if "line_num" in ed and ed["line_num"] is not None:
                edits_by_line[int(ed["line_num"])] = {
                    "text": _item_to_ass_text(ed),
                    "expected_start_sec": _extract_expected_start_sec(ed),
                }
            elif "start" in ed:
                edits_by_start[str(ed["start"]).strip()] = _item_to_ass_text(ed)

    if args.plan:
        from pgs_patch import enforce_audio_verification
        plan_p = Path(args.plan)
        plan_doc = json.loads(plan_p.read_text(encoding="utf-8-sig"))
        audio_summary = enforce_audio_verification(plan_doc, plan_path=plan_p, strict_audio=args.strict_audio, json_mode=args.json)
        for ed in plan_doc.get("edits", []):
            txt_new = _item_to_ass_text(ed)
            if ed.get("line_num") is not None:
                edits_by_line[int(ed["line_num"])] = {
                    "text": txt_new,
                    "expected_start_sec": _extract_expected_start_sec(ed),
                }
            elif ed.get("start") is not None:
                edits_by_start[str(ed["start"]).strip()] = txt_new
            elif ed.get("start_sec") is not None:
                edits_by_start[sec_to_ass_tc(parse_tc_or_sec(str(ed["start_sec"])))] = txt_new
        plan_inserts = list(plan_doc.get("inserts", []))

    # 2. First pass: classify all lines & identify ordinary dialogue events for bilingual pairing / overlap analysis
    parsed_records: List[dict] = []
    ordinary_events: List[dict] = []
    section = ""
    stats = {
        "unified": 0,
        "protected": 0,
        "stripped_ads": 0,
        "merged_bilingual_pairs": 0,
        "split_bilingual_candidates": 0,
        "edited": 0,
        "inserted": 0,
    }

    for line_idx, raw in enumerate(raw_lines):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s
            parsed_records.append({"kind": "section", "section": s, "raw": raw})
            continue
        if section.lower() in ("[v4+ styles]", "[v4 styles]"):
            parsed_records.append({"kind": "style", "raw": raw, "stripped": s})
            continue
        if section.lower() == "[events]" and s.startswith("Dialogue:"):
            parts = raw.split(":", 1)[1].lstrip().split(",", 9)
            if len(parts) < 10:
                parsed_records.append({"kind": "raw", "raw": raw})
                continue
            layer, start, end, style, name, ml, mr, mv, effect, text = parts
            plain = strip_ass_tags(text).replace("\\N", " / ").strip()

            if ad_regexes and any(rx.search(plain) for rx in ad_regexes):
                stats["stripped_ads"] += 1
                continue

            is_protected = (not is_srt) and (
                style.strip() in deny_styles
                or bool(effect.strip())
                or bool(PROTECTED_TAG_RE.search(text))
                or (allow_styles is not None and style.strip() not in allow_styles)
                or (allow_styles is None and bool(DEFAULT_NON_DIALOGUE_STYLE_RE.search(style)))
            )
            if is_protected:
                stats["protected"] += 1
                parsed_records.append({"kind": "protected_dialogue", "raw": raw})
                continue

            try:
                st_s = parse_tc_or_sec(start.strip())
                en_s = parse_tc_or_sec(end.strip())
            except Exception:
                st_s, en_s = 0.0, 0.0

            ord_idx = len(ordinary_events)
            ev_rec = {
                "kind": "ordinary_dialogue",
                "ord_idx": ord_idx,
                "layer": layer,
                "start": start,
                "end": end,
                "start_sec": st_s,
                "end_sec": en_s,
                "style": style,
                "name": name,
                "effect": effect,
                "text": text,
                "raw": raw,
                "had_italic": bool(ITALIC_TAG_RE.search(text)),
                "had_an8": bool(AN8_TAG_RE.search(text)),
                "skip": False,
                "merged_from_split": False,
            }
            ordinary_events.append(ev_rec)
            parsed_records.append(ev_rec)
            continue

        parsed_records.append({"kind": "raw", "raw": raw})

    # 3. Detect (and optionally merge) split-bilingual ASS events (Chinese + Secondary on separate lines)
    split_pairs: List[Tuple[int, int]] = []
    if not is_srt and len(ordinary_events) >= 2:
        split_pairs = detect_split_bilingual_pairs(ordinary_events, tol_sec=max(0.0, args.bilingual_tol_ms) / 1000.0)
        stats["split_bilingual_candidates"] = len(split_pairs)
        if args.detect_split_bilingual and split_pairs:
            for zh_i, sec_i in split_pairs:
                zh_ev = ordinary_events[zh_i]
                sec_ev = ordinary_events[sec_i]
                zh_part = _strip_part_tags(zh_ev["text"], preserve_italics=args.preserve_italics).strip()
                sec_part = _strip_part_tags(sec_ev["text"], preserve_italics=args.preserve_italics).strip()
                # Preserve the earlier line's slot so chronological order stays intact
                keep_ev, drop_ev = (zh_ev, sec_ev) if zh_i < sec_i else (sec_ev, zh_ev)
                keep_ev["text"] = f"{zh_part}\\N{{\\fs{fs_en_s}}}{sec_part}"
                keep_ev["start"] = zh_ev["start"]
                keep_ev["end"] = zh_ev["end"]
                keep_ev["start_sec"] = zh_ev["start_sec"]
                keep_ev["end_sec"] = zh_ev["end_sec"]
                keep_ev["had_italic"] = bool(zh_ev["had_italic"] or sec_ev["had_italic"])
                keep_ev["had_an8"] = bool(zh_ev["had_an8"] or sec_ev["had_an8"])
                keep_ev["merged_from_split"] = True
                drop_ev["skip"] = True
                stats["merged_bilingual_pairs"] += 1

    # 4. Audit inline semantic tags ({\i1} and overlapping dual-speaker {\an8}) on active ordinary events
    active_ord = [ev for ev in ordinary_events if not ev["skip"]]
    overlap_flags: Dict[int, bool] = {}
    for idx_a, eva in enumerate(active_ord):
        if not eva["had_an8"]:
            continue
        has_ov = False
        sa, ea = eva["start_sec"], eva["end_sec"]
        for idx_b, evb in enumerate(active_ord):
            if idx_a == idx_b:
                continue
            ov = min(ea, evb["end_sec"]) - max(sa, evb["start_sec"])
            if ov >= 0.10:
                has_ov = True
                break
        if has_ov:
            overlap_flags[eva["ord_idx"]] = True

    italic_samples: List[dict] = []
    overlap_an8_samples: List[dict] = []
    italic_count = 0
    overlap_an8_count = 0

    # 5. Second pass: emit unified lines & collect dialogue_rows with deterministic line_num
    out_lines: List[str] = []
    dialogue_rows: List[dict] = []
    cur_section = ""
    style_inserted = False
    dlg_counter = 0
    applied_line_nums: set = set()
    line_num_mismatches: List[dict] = []

    for rec in parsed_records:
        kind = rec["kind"]
        if kind == "section":
            if cur_section.lower() in ("[v4+ styles]", "[v4 styles]") and not style_inserted:
                out_lines.append(new_style_line)
                style_inserted = True
            cur_section = rec["section"]
            out_lines.append(rec["raw"])
            continue

        if kind == "style":
            if rec["stripped"].lower().startswith(f"style: {STYLE_NAME.lower()},"):
                out_lines.append(new_style_line)
                style_inserted = True
                continue
            out_lines.append(rec["raw"])
            continue

        if kind == "protected_dialogue":
            dlg_counter += 1
            out_lines.append(rec["raw"])
            continue

        if kind == "ordinary_dialogue":
            if rec["skip"]:
                continue
            dlg_counter += 1
            text = rec["text"]
            start = rec["start"]
            end = rec["end"]
            plain = strip_ass_tags(text).replace("\\N", " / ").strip()

            has_italic = bool(rec["had_italic"])
            is_ov_an8 = bool(overlap_flags.get(rec["ord_idx"], False))
            if has_italic:
                italic_count += 1
                if len(italic_samples) < 10:
                    italic_samples.append({"line_num": dlg_counter, "start_tc": start.strip(), "text": plain[:100]})
            if is_ov_an8:
                overlap_an8_count += 1
                if len(overlap_an8_samples) < 10:
                    overlap_an8_samples.append({"line_num": dlg_counter, "start_tc": start.strip(), "text": plain[:100]})

            dialogue_rows.append({
                "line_num": dlg_counter,
                "start_sec": round(rec["start_sec"], 3),
                "end_sec": round(rec["end_sec"], 3),
                "start_tc": start.strip(),
                "end_tc": end.strip(),
                "plain_text": plain,
            })

            if dlg_counter in edits_by_line:
                ed_entry = edits_by_line[dlg_counter]
                exp_st = ed_entry.get("expected_start_sec")
                if exp_st is not None and abs(rec["start_sec"] - exp_st) > 1.0:
                    line_num_mismatches.append({
                        "line_num": dlg_counter,
                        "expected_start_sec": round(exp_st, 3),
                        "actual_start_sec": round(rec["start_sec"], 3),
                        "delta_sec": round(rec["start_sec"] - exp_st, 3),
                        "actual_text": plain[:80],
                    })
                else:
                    text = ed_entry["text"]
                    applied_line_nums.add(dlg_counter)
                    stats["edited"] += 1
            elif start.strip() in edits_by_start:
                text = edits_by_start[start.strip()]
                stats["edited"] += 1

            cleaned = clean_dialogue_text(
                text,
                fs_en_s,
                ensure_q0=(orig_wrap != 0),
                preserve_an8=(args.preserve_overlap_an8 and is_ov_an8),
                preserve_italics=args.preserve_italics,
            )
            out_lines.append(f"Dialogue: {rec['layer']},{start},{end},{STYLE_NAME},{rec['name']},0,0,0,{rec['effect']},{cleaned}")
            stats["unified"] += 1
            continue

        out_lines.append(rec["raw"])

    # Hard-block if any line_num edit drifted in timestamp (> +-1.0s) or targeted a missing/protected line_num
    unmatched_line_nums = sorted(ln for ln in edits_by_line.keys() if ln not in applied_line_nums and not any(m["line_num"] == ln for m in line_num_mismatches))
    if line_num_mismatches or unmatched_line_nums:
        fail_agent(
            args.json,
            error_code="LINE_NUM_TIMESTAMP_MISMATCH",
            message=(
                f"Refusing to apply misaligned line_num edits ({len(line_num_mismatches)} timestamp mismatch(es) > 1.0s, "
                f"{len(unmatched_line_nums)} unmatched line_num(s)). Did `--detect-split-bilingual` or `--strip-ads` flags differ between `--export-batches` and `--plan`?"
            ),
            details={
                "mismatches": line_num_mismatches[:15],
                "unmatched_line_nums": unmatched_line_nums[:15],
            },
            next_actions=[
                "Pass the exact same `--detect-split-bilingual`, `--strip-ads`, `--dialogue-styles`, and `--exclude-styles` flags used during `--export-batches`."
            ],
            exit_code=EXIT_BLOCKED,
        )

    # Append plan inserts (sorted chronologically)
    for ins in sorted(plan_inserts, key=lambda x: parse_tc_or_sec(str(x["start_sec"]))):
        st_s = parse_tc_or_sec(str(ins["start_sec"]))
        en_s = parse_tc_or_sec(str(ins["end_sec"]))
        cleaned = clean_dialogue_text(_item_to_ass_text(ins), fs_en_s, ensure_q0=(orig_wrap != 0))
        out_lines.append(f"Dialogue: 0,{sec_to_ass_tc(st_s)},{sec_to_ass_tc(en_s)},{STYLE_NAME},,0,0,0,,{cleaned}")
        stats["inserted"] += 1

    warnings: List[dict] = []
    if (not is_srt) and (not args.detect_split_bilingual) and stats["split_bilingual_candidates"] >= 3:
        warnings.append({
            "code": "SPLIT_BILINGUAL_DETECTED",
            "count": stats["split_bilingual_candidates"],
            "message": (
                f"Detected {stats['split_bilingual_candidates']} split Chinese+secondary ASS event pairs with matching timestamps; "
                "re-run with `--detect-split-bilingual` to safely merge them into single `中文\\N{\\fs50}Foreign` events."
            ),
        })
    semantic_tag_summary = {
        "italic_lines_count": italic_count,
        "italic_preserved": bool(args.preserve_italics),
        "italic_samples": italic_samples,
        "overlap_an8_lines_count": overlap_an8_count,
        "overlap_an8_preserved": bool(args.preserve_overlap_an8),
        "overlap_an8_samples": overlap_an8_samples,
    }

    batches_meta = None
    if args.export_batches:
        batches_meta = export_text_batches(
            dialogue_rows,
            Path(args.export_batches),
            in_p,
            ref_path=Path(args.ref) if args.ref else None,
            lines_per_batch=args.batch_lines,
            glossary_path=Path(args.glossary) if args.glossary else None,
            ref_origin=args.ref_origin,
            source_audio_lang=args.source_audio_lang,
            secondary_ref_path=Path(args.secondary_ref) if args.secondary_ref else None,
            forced_ref_path=Path(args.forced_ref) if args.forced_ref else None,
            review_mode=args.review_mode,
            spot_samples=args.spot_samples,
            skip_trivial=not args.no_skip_trivial,
            enable_autofix=not args.no_autofix,
        )

    vres = None
    ok = True
    out_p = Path(args.out_ass) if args.out_ass else None
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Path(win_long_path(out_p)).write_text("\n".join(out_lines) + "\n", encoding="utf-8-sig")
        if args.verify:
            fdir = args.font_dir or find_default_font_dir()
            png_p = Path(args.sample_png) if args.sample_png else out_p.with_suffix(".verify.png")
            vres = verify_ass_with_libass(out_p, fdir, out_png=png_p)
            ok = (vres["rc"] == 0 and bool(vres["font_loaded"]))

    if args.json:
        emit_agent_json({
            "status": "PASS" if ok else "FAILED",
            "input_format": "srt" if is_srt else "ass",
            "out_ass": str(out_p.resolve()) if out_p else None,
            "play_res": [play_x, play_y],
            "font_sizes": [fs_zh_s, fs_en_s],
            "stats": stats,
            "warnings": warnings,
            "semantic_tag_summary": semantic_tag_summary,
            "audio_verification_summary": audio_summary,
            "text_batches": batches_meta,
            "libass_verify": vres,
        })
    else:
        if out_p:
            print(f"Unified {'SRT->ASS' if is_srt else 'ASS'} -> {out_p} (PlayRes={play_x}x{play_y}, fs={fs_zh_s}/{fs_en_s})")
        print(f"  Stats: {stats}")
        for w in warnings:
            print(f"  [WARNING] {w['message']}")
        if batches_meta:
            print(f"  Text review batches: {batches_meta['batches_count']} batches (ref_origin={batches_meta['ref_origin']}) -> {batches_meta['review_batches']}")
        if vres is not None:
            print(f"  libass verify: {vres}")
    if not ok:
        sys.exit(EXIT_BLOCKED)


if __name__ == "__main__":
    main()
