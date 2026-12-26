"""pgs_patch.py — Universal JSON-driven lossless PGS/SUP patcher + 5-Gate Validator CLI.

Implements the complete 方正粗圆_GBK lossless hybrid SUP pipeline:
  1. Native Display Set parsing & pixel-hash dialogue grouping (never bbox-only)
  2. Configurable ad/marquee/credit stripping + pixel-hash redundant-frame collapse
  3. Lossless PDS palette unification (#E8E4E4 + pure black outline) on unmodified pure bottom dialogues
  4. Strict mixed-frame palette slot isolation (100% bit-identical non-bottom signs/lyrics/notes)
  5. Batch libass RGBA local re-rendering (YCbCr Matrix: None, alpha=1) for edits & inserts
  6. Optional lossless PTS/DTS retiming (scale + offset_ms)
  7. Built-in 5-Gate technical & visual verification from the FINAL output SUP.

Subcommands:
  build     Patch a .sup according to plan.json (optionally run --validate immediately)
  validate  Run all 5 validation gates on an existing patched .sup
"""
from __future__ import annotations

import argparse
import fractions
import json
import re
import struct
import subprocess
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pgs_core import (
    DEFAULT_DIALOGUE_BOX,
    EXIT_BLOCKED,
    FastPgs,
    analyze_pgs_color_range,
    batch_render_spec_lines,
    bottom_pixel_hash,
    build_pcs,
    build_pds,
    check_win_path_length,
    emit_agent_json,
    emit_clear_ds,
    emit_epoch_start_ds,
    ensure_utf8_console,
    fail_agent,
    find_default_font_dir,
    find_ffprobe,
    find_flattened_mixed_events,
    find_mkvmerge,
    fmt_tc,
    isolate_mixed_palette_and_patch_bottom,
    item_requires_audio,
    load_ui_font,
    make_seg,
    matches_dialogue_box,
    matches_strip_region,
    nonbot_pixel_hash,
    obj_bbox,
    parse_pcs,
    parse_pds,
    parse_raw_display_sets,
    parse_ref_sub,
    parse_tc_or_sec,
    parse_wds,
    partition_event_objs,
    quantize_spec_rgba,
    remap_pal_to_spec,
    render_objs_rgba,
    stage_short_path_for_tool,
    strict_validate_sup,
    win_long_path,
)

import numpy as np
from PIL import Image, ImageDraw


def parse_scale(val) -> fractions.Fraction:
    if val is None:
        return fractions.Fraction(1, 1)
    if isinstance(val, (int, float)):
        return fractions.Fraction(str(val))
    return fractions.Fraction(str(val).strip())


def apply_retime_bytes(raw_bytes: bytes, scale: fractions.Fraction, offset_ms: float, segments: Optional[Sequence[dict]] = None) -> bytes:
    """Losslessly rewrite PTS/DTS headers of a valid PGS byte stream (affine OR verified piecewise segments)."""
    if segments:
        from sync_core.timeline import PiecewiseTimeline
        pw = PiecewiseTimeline(segments)
        out = bytearray()
        p = 0
        n = len(raw_bytes)
        while p + 13 <= n:
            if raw_bytes[p : p + 2] != b"PG":
                raise ValueError(f"Bad PG magic at {p} during piecewise retime")
            pts, dts, st, sl = struct.unpack_from(">IIBH", raw_bytes, p + 2)
            pl = raw_bytes[p + 13 : p + 13 + sl]
            p += 13 + sl
            new_pts = pw.quantize(fractions.Fraction(pts, 90000), 90000, maximum=0xFFFFFFFF)
            new_dts = 0 if dts == 0 else pw.quantize(fractions.Fraction(dts, 90000), 90000, maximum=0xFFFFFFFF)
            out += make_seg(new_pts, new_dts, st, pl)
        return bytes(out)
    if scale == 1 and abs(offset_ms) < 1e-9:
        return raw_bytes
    offset_ticks = offset_ms * 90.0
    out = bytearray()
    p = 0
    n = len(raw_bytes)
    while p + 13 <= n:
        if raw_bytes[p : p + 2] != b"PG":
            raise ValueError(f"Bad PG magic at {p} during retime")
        pts, dts, st, sl = struct.unpack_from(">IIBH", raw_bytes, p + 2)
        pl = raw_bytes[p + 13 : p + 13 + sl]
        p += 13 + sl
        new_pts = int(round(pts * float(scale) + offset_ticks))
        new_dts = 0 if dts == 0 else int(round(dts * float(scale) + offset_ticks))
        if new_pts < 0 or new_dts < 0:
            raise ValueError(f"Retime produced negative timestamp: pts={new_pts}, dts={new_dts}")
        if new_pts > 0xFFFFFFFF or new_dts > 0xFFFFFFFF:
            raise ValueError(f"Retime overflowed uint32: pts={new_pts}, dts={new_dts}")
        out += make_seg(new_pts, new_dts, st, pl)
    return bytes(out)


def load_plan(plan_path: Optional[str | Path]) -> dict:
    if not plan_path:
        return {}
    return json.loads(Path(plan_path).read_text(encoding="utf-8-sig"))


def _normalize_retypeset_mode(plan: dict) -> str:
    raw = str(plan.get("retypeset_mode", "edits_only") or "edits_only").strip().lower()
    if raw in ("", "edits_only", "keep_original"):
        return "edits_only"
    if raw == "all_bottom_dialogue":
        return "all_bottom_dialogue"
    raise ValueError(f"Unsupported retypeset_mode: {raw!r} (expected 'edits_only' or 'all_bottom_dialogue')")


def _split_bilingual_lines(raw_text: str) -> Tuple[str, str]:
    """Split a cue string (newline or \\N separated) into (zh, en) for standard 方正粗圆_GBK rendering."""
    cleaned = re.sub(r"\{[^}]*\}", "", str(raw_text or ""))
    cleaned = re.sub(r"</?(?:i|b|u|font[^>]*)>", "", cleaned, flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"\\N|\r?\n", cleaned) if p.strip()]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    non_cjk_re = re.compile(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\uAC00-\uD7AF]")
    zh_lines: List[str] = []
    sec_lines: List[str] = []
    in_sec = False
    for idx, seg in enumerate(parts):
        if idx > 0 and not in_sec:
            cjk_cnt = len(cjk_re.findall(seg))
            non_cjk_cnt = len(non_cjk_re.findall(seg))
            if non_cjk_cnt > cjk_cnt or (idx == len(parts) - 1 and cjk_cnt == 0 and seg):
                in_sec = True
        if in_sec:
            sec_lines.append(seg)
        else:
            zh_lines.append(seg)
    return "\\N".join(zh_lines), "\\N".join(sec_lines)


def _load_retypeset_cues(plan: dict, plan_path: Optional[Path]) -> List[dict]:
    """Load verified bottom-dialogue text cues for `retypeset_mode == 'all_bottom_dialogue'`.
    Supports `plan['retypeset_source']` (.srt/.ass path) and/or inline `plan['retypeset_lines']`.
    """
    cues: List[dict] = []
    src_val = plan.get("retypeset_source")
    if src_val:
        sp = Path(src_val)
        if not sp.is_file() and plan_path is not None:
            cand = plan_path.parent / src_val
            if cand.is_file():
                sp = cand
        if not sp.is_file():
            raise FileNotFoundError(f"retypeset_source not found: {src_val}")
        raw_txt = Path(win_long_path(sp)).read_text(encoding="utf-8-sig", errors="replace")
        if sp.suffix.lower() in (".ass", ".ssa"):
            for line in raw_txt.splitlines():
                if not line.lstrip().startswith("Dialogue:"):
                    continue
                parts = line.split(":", 1)[1].lstrip().split(",", 9)
                if len(parts) < 10:
                    continue
                st_s = parse_tc_or_sec(parts[1].strip())
                en_s = parse_tc_or_sec(parts[2].strip())
                zh, en = _split_bilingual_lines(parts[9])
                if zh or en:
                    cues.append({"start": st_s, "end": en_s, "zh": zh, "en": en, "ass_text": None})
        else:
            # Parse SRT preserving multiline Chinese/English line breaks
            for block in re.split(r"\r?\n\r?\n+", raw_txt.strip()):
                ls = [l.strip() for l in block.splitlines() if l.strip()]
                if len(ls) < 2:
                    continue
                tc_idx = 1 if "-->" in ls[1] else (0 if "-->" in ls[0] else -1)
                if tc_idx < 0:
                    continue
                m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", ls[tc_idx])
                if not m:
                    continue
                st_s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4].ljust(3, "0")[:3]) / 1000.0
                en_s = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8].ljust(3, "0")[:3]) / 1000.0
                zh, en = _split_bilingual_lines("\n".join(ls[tc_idx + 1 :]))
                if zh or en:
                    cues.append({"start": st_s, "end": en_s, "zh": zh, "en": en, "ass_text": None})

    for item in plan.get("retypeset_lines", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("start_sec") is None:
            continue
        st_s = parse_tc_or_sec(str(item["start_sec"]))
        en_s = parse_tc_or_sec(str(item["end_sec"])) if item.get("end_sec") is not None else st_s + 1.0
        cues.append({
            "start": st_s,
            "end": en_s,
            "zh": str(item.get("zh", "")),
            "en": str(item.get("en", "")),
            "ass_text": item.get("ass_text"),
        })
    cues.sort(key=lambda x: x["start"])
    return cues


def _match_retypeset_groups(
    bot_groups: Sequence[dict],
    used_edit_gids: set,
    rt_cues: Sequence[dict],
    win_sec: float = 1.5,
) -> Tuple[Dict[int, dict], List[dict]]:
    """Match every non-edited bottom dialogue group to a retypeset text cue."""
    matched: Dict[int, dict] = {}
    uncovered: List[dict] = []
    used_cue_idxs: set = set()
    for g in bot_groups:
        gid = g["gid"]
        if gid in used_edit_gids:
            continue
        st, en = g["start_sec"], g["end_sec"]
        cands = [
            (ci, c) for ci, c in enumerate(rt_cues)
            if ci not in used_cue_idxs and c["end"] + 0.5 >= st and c["start"] <= en + 0.5
        ]
        if not cands:
            cands = [
                (ci, c) for ci, c in enumerate(rt_cues)
                if ci not in used_cue_idxs and abs(c["start"] - st) <= win_sec
            ]
        if not cands:
            uncovered.append({"gid": gid, "start_sec": round(st, 3), "tc": fmt_tc(st)})
            continue
        best_ci, best_c = min(cands, key=lambda pair: abs(pair[1]["start"] - st))
        if abs(best_c["start"] - st) > win_sec and (min(best_c["end"], en) - max(best_c["start"], st)) <= 0.0:
            uncovered.append({"gid": gid, "start_sec": round(st, 3), "tc": fmt_tc(st)})
            continue
        used_cue_idxs.add(best_ci)
        matched[gid] = best_c
    return matched, uncovered


def in_any_range(t: float, ranges: Sequence[Sequence[float]]) -> bool:
    for r0, r1 in ranges:
        if r0 <= t <= r1:
            return True
    return False


PENDING_AUDIO_STATES = {"pending_user_audio", "audio_unavailable", "unverified", "pending"}


def _needs_audio_evidence(item: dict, is_insert: bool = False) -> bool:
    return item_requires_audio(item, is_insert=is_insert)


def _resolve_clip_path(clip_val: Optional[str], plan_path: Optional[Path]) -> Optional[Path]:
    if not clip_val:
        return None
    p = Path(clip_val)
    if p.is_file():
        return p
    if plan_path is not None:
        rel = plan_path.parent / clip_val
        if rel.is_file():
            return rel
    return None


def enforce_audio_verification(
    plan: dict,
    plan_path: Optional[Path] = None,
    strict_audio: bool = False,
    json_mode: bool = False,
) -> dict:
    """Enforce direct audio verification anti-hallucination gate before building:
    1. ALWAYS abort if any edit/insert is marked pending_user_audio / audio_unavailable.
    2. Under --strict-audio, abort if any mistranslation/missing/disputed item lacks either
       `audio_status == 'user_confirmed'` OR (`audio_status == 'agent_listened'` + existing
       audio_clip file + non-empty `heard_verbatim` quote).
    """
    pending_blocks = []
    missing_evidence = []
    counts = {"agent_listened": 0, "user_confirmed": 0, "unmarked_disputed": 0, "text_only": 0}

    tagged: List[Tuple[str, int, dict, bool]] = (
        [("edit", i, ed, False) for i, ed in enumerate(plan.get("edits", []))]
        + [("insert", i, ins, True) for i, ins in enumerate(plan.get("inserts", []))]
    )
    for kind, idx, it, is_ins in tagged:
        status = str(it.get("audio_status", "")).strip().lower()
        loc = it.get("start_sec") or (f"ref#{it['ref_id']}" if it.get("ref_id") is not None else f"e{it.get('sup_event_id', '?')}")
        clip_raw = it.get("audio_clip") or ""
        clip_ok = _resolve_clip_path(clip_raw, plan_path)

        if status in PENDING_AUDIO_STATES:
            pending_blocks.append({
                "kind": kind, "index": idx, "loc": str(loc),
                "zh": it.get("zh", ""), "note": it.get("note", ""),
                "audio_clip": str(clip_ok.resolve()) if clip_ok else clip_raw,
                "audio_status": status,
            })
            continue

        if status == "user_confirmed":
            counts["user_confirmed"] += 1
            continue

        if status == "agent_listened":
            heard = str(it.get("heard_verbatim", "")).strip()
            if clip_ok is not None and clip_ok.stat().st_size > 0 and len(heard) >= 2:
                counts["agent_listened"] += 1
                continue
            missing_evidence.append({
                "kind": kind, "index": idx, "loc": str(loc),
                "zh": it.get("zh", ""), "note": it.get("note", ""),
                "reason": "audio_status='agent_listened' requires an existing audio_clip .mp3 AND non-empty heard_verbatim",
                "audio_clip": clip_raw,
            })
            continue

        if _needs_audio_evidence(it, is_insert=is_ins):
            counts["unmarked_disputed"] += 1
            missing_evidence.append({
                "kind": kind, "index": idx, "loc": str(loc),
                "zh": it.get("zh", ""), "note": it.get("note", ""),
                "reason": "mistranslation/missing/disputed item has no audio_status ('agent_listened' or 'user_confirmed')",
                "audio_clip": clip_raw,
            })
        else:
            counts["text_only"] += 1

    if pending_blocks:
        fail_agent(
            json_mode,
            error_code="PENDING_USER_AUDIO",
            message=f"{len(pending_blocks)} disputed item(s) await manual 5s audio confirmation (`pending_user_audio`). Never guess from reference SRT alone.",
            details={"pending_items": pending_blocks},
            next_actions=[
                "Present audio_review_checklist.md and each clip path to the user for 5s confirmation.",
                "After user confirms, set audio_status='user_confirmed' and re-run build --strict-audio.",
            ],
            exit_code=EXIT_BLOCKED,
        )

    if strict_audio and missing_evidence:
        fail_agent(
            json_mode,
            error_code="MISSING_AUDIO_EVIDENCE",
            message=f"{len(missing_evidence)} disputed/mistranslation/missing item(s) lack verified audio evidence under --strict-audio.",
            details={"missing_evidence": missing_evidence},
            next_actions=[
                "If IDE supports native .mp3 audio streaming: extract clips via `pgs_audit.py clip --from-json`, listen, and fill audio_clip + audio_status='agent_listened' + heard_verbatim.",
                "If IDE does NOT support .mp3 audio streaming: mark audio_status='pending_user_audio' and hand audio_review_checklist.md to the user.",
            ],
            exit_code=EXIT_BLOCKED,
        )

    if counts["unmarked_disputed"] > 0 and not json_mode:
        print(
            f"  [AUDIO AUDIT WARNING] {counts['unmarked_disputed']} disputed/mistranslation/missing item(s) lack `audio_status` "
            f"(pass --strict-audio to hard-enforce direct audio verification)."
        )
    return counts


# ------------------ Subcommand: check-plan (fast 1-2s dry-run preflight) ------------------
def run_check_plan(
    in_sup: Path,
    plan: dict,
    ref_path: Optional[Path],
    plan_path: Optional[Path],
    strict_audio: bool,
    json_mode: bool,
    out_sup: Optional[Path] = None,
    allow_partial_retypeset: bool = False,
) -> dict:
    """Fast dry-run pre-flight validator (zero libass rendering): catches bad edit targets,
    bot_group collisions, insert overlaps, unsplit flattened mixed frames, HDR/PQ recolor conflicts,
    retypeset coverage gaps, and missing audio verification evidence before build.
    """
    t0 = time.time()
    box_cfg = dict(DEFAULT_DIALOGUE_BOX)
    box_cfg.update(plan.get("dialogue_box", {}))
    recolor_mode = plan.get("recolor_mode", "spec_black")
    retypeset_mode = _normalize_retypeset_mode(plan)
    edits = plan.get("edits", [])
    inserts = plan.get("inserts", [])

    pgs = FastPgs(in_sup)
    cw, ch = pgs.canvas
    ev_id_to_pts = {ev["id"]: ev["start"] / 90000.0 for ev in pgs.events}
    ref_by_id = {c["id"]: c for c in parse_ref_sub(ref_path)} if ref_path else {}

    # 1. Color range & flattened mixed check
    color_range = analyze_pgs_color_range(pgs, box_cfg=box_cfg)
    flat_mixed = find_flattened_mixed_events(pgs, box_cfg=box_cfg)
    warnings: List[dict] = []
    errors: List[dict] = []

    if color_range.get("classification") == "HDR_PQ_LIKELY" and recolor_mode != "none":
        errors.append({
            "error_code": "HDR_PQ_RECOLOR_RISK",
            "message": f"SUP appears HDR/PQ-mastered (Y_p95={color_range.get('y_p95')}, ~{color_range.get('pq_p95_nits')} nits) while recolor_mode='{recolor_mode}'.",
        })
    if flat_mixed:
        warnings.append({
            "code": "FLAT_MIXED_UNSPLIT",
            "count": len(flat_mixed),
            "sample": flat_mixed[:5],
            "action": "Run `pgs_fx_check.py split-mixed` before build to separate top FX from bottom dialogue.",
        })
    if out_sup is not None:
        wp_warn = check_win_path_length(out_sup)
        if wp_warn:
            warnings.append(wp_warn)

    # 2. Build bottom dialogue pixel-hash groups (mirrors build logic: filter strip_regions/strip_event_ids first!)
    strip_regions = plan.get("strip_regions", [])
    strip_event_ids = {int(x) for x in plan.get("strip_event_ids", [])}
    bot_groups = []
    for ev in pgs.events:
        if ev["id"] in strip_event_ids:
            continue
        st = ev["start"] / 90000.0
        en = (ev["end"] if ev["end"] is not None else ev["start"]) / 90000.0
        keep_objs = [(r, od) for r, od in ev["objs"] if not matches_strip_region(st, *obj_bbox(r, od), strip_regions)]
        bot_objs, _ = partition_event_objs({"start": ev["start"], "objs": keep_objs}, box_cfg, canvas_h=ch)
        if not bot_objs:
            continue
        ph = bottom_pixel_hash(bot_objs, ev["pal"])
        if bot_groups and bot_groups[-1]["pix_hash"] == ph and (st - bot_groups[-1]["end_sec"]) <= 0.15:
            bot_groups[-1]["end_sec"] = max(bot_groups[-1]["end_sec"], en)
        else:
            bot_groups.append({"gid": len(bot_groups), "start_sec": st, "end_sec": en, "pix_hash": ph})

    # 3. Validate all edits resolve cleanly with zero collisions
    used_gids: Dict[int, int] = {}
    resolved_edits = []
    for idx, ed in enumerate(edits):
        win_sec = float(ed.get("match_window_sec", 2.0))
        if ed.get("sup_event_id") is not None:
            eid = int(ed["sup_event_id"])
            if eid not in ev_id_to_pts:
                errors.append({"error_code": "BAD_SUP_EVENT_ID", "edit_idx": idx, "sup_event_id": eid})
                continue
            t_target = ev_id_to_pts[eid]
            t_end = t_target + 0.5
        elif ed.get("ref_id") is not None:
            rid = int(ed["ref_id"])
            if rid not in ref_by_id:
                errors.append({"error_code": "BAD_REF_ID", "edit_idx": idx, "ref_id": rid, "hint": "Pass --ref or check ref_id"})
                continue
            t_target = ref_by_id[rid]["start"]
            t_end = ref_by_id[rid]["end"]
        elif ed.get("start_sec") is not None:
            t_target = parse_tc_or_sec(str(ed["start_sec"]))
            t_end = t_target + 0.5
        else:
            errors.append({"error_code": "MISSING_TARGET", "edit_idx": idx})
            continue

        cands = [g for g in bot_groups if g["end_sec"] + 0.8 >= t_target and g["start_sec"] <= t_end + 0.8]
        if not cands:
            cands = [g for g in bot_groups if abs(g["start_sec"] - t_target) <= win_sec]
        if not cands:
            errors.append({"error_code": "UNMATCHED_EDIT", "edit_idx": idx, "target_tc": fmt_tc(t_target), "zh": ed.get("zh", "")})
            continue
        best = min(cands, key=lambda g: abs(g["start_sec"] - t_target))
        dt_ms = round((t_target - best["start_sec"]) * 1000.0, 1)
        if abs(dt_ms) > win_sec * 1000.0:
            errors.append({"error_code": "EDIT_MATCH_TOO_FAR", "edit_idx": idx, "dt_ms": dt_ms, "window_ms": win_sec * 1000})
            continue
        if best["gid"] in used_gids:
            errors.append({"error_code": "EDIT_GROUP_COLLISION", "edit_idx": idx, "collides_with": used_gids[best["gid"]], "gid": best["gid"]})
            continue
        used_gids[best["gid"]] = idx
        resolved_edits.append({"edit_idx": idx, "gid": best["gid"], "sup_start": round(best["start_sec"], 3), "dt_ms": dt_ms})
        zh_s = str(ed.get("zh") or "")
        en_s = str(ed.get("en") or "")
        if ("\n" in zh_s or "\\N" in zh_s) and ("\n" in en_s or "\\N" in en_s):
            warnings.append({
                "code": "FOUR_LINE_STACK_RISK",
                "kind": "edit",
                "index": idx,
                "sup_event_id": ed.get("sup_event_id"),
                "zh": zh_s[:60],
                "en": en_s[:60],
                "action": "Short dual-speaker lines should stay on 1 ZH + 1 EN line (e.g. '- A  - B') to avoid 4-line (~248px) vertical stacks exceeding bottom dialogue box.",
            })

    # 4. Validate inserts (valid span + overlap warning against existing dialogue)
    ins_spans = []
    for idx, ins in enumerate(inserts):
        try:
            st = parse_tc_or_sec(str(ins["start_sec"]))
            en = parse_tc_or_sec(str(ins["end_sec"]))
        except Exception as exc:
            errors.append({"error_code": "BAD_INSERT_TIME", "insert_idx": idx, "message": str(exc)})
            continue
        if en <= st:
            errors.append({"error_code": "INVALID_INSERT_SPAN", "insert_idx": idx, "start": st, "end": en})
            continue
        overlaps = [g for g in bot_groups if g["start_sec"] < en and g["end_sec"] > st]
        if overlaps:
            warnings.append({
                "code": "INSERT_OVERLAPS_DIALOGUE",
                "insert_idx": idx,
                "insert_tc": f"{fmt_tc(st)}..{fmt_tc(en)}",
                "existing_start_tc": fmt_tc(overlaps[0]["start_sec"]),
            })
        zh_i = str(ins.get("zh") or "")
        en_i = str(ins.get("en") or "")
        if ("\n" in zh_i or "\\N" in zh_i) and ("\n" in en_i or "\\N" in en_i):
            warnings.append({
                "code": "FOUR_LINE_STACK_RISK",
                "kind": "insert",
                "index": idx,
                "zh": zh_i[:60],
                "en": en_i[:60],
                "action": "Short dual-speaker inserts should stay on 1 ZH + 1 EN line (e.g. '- A  - B') to avoid 4-line vertical stacks.",
            })
        ins_spans.append((st, en, idx))
    ins_spans.sort()
    for a, b in zip(ins_spans, ins_spans[1:]):
        if a[1] > b[0]:
            errors.append({"error_code": "INSERT_SELF_OVERLAP", "a": a[2], "b": b[2]})

    # 4b. Validate full-bottom retypeset coverage if retypeset_mode == 'all_bottom_dialogue'
    rt_matched_count = 0
    rt_uncovered: List[dict] = []
    if retypeset_mode == "all_bottom_dialogue":
        try:
            rt_cues = _load_retypeset_cues(plan, plan_path)
            rt_matched, rt_uncovered = _match_retypeset_groups(bot_groups, set(used_gids.keys()), rt_cues)
            rt_matched_count = len(rt_matched)
            if rt_uncovered and not allow_partial_retypeset:
                errors.append({
                    "error_code": "UNCOVERED_RETYPESET_GROUPS",
                    "count": len(rt_uncovered),
                    "total_bottom_groups": len(bot_groups),
                    "sample": rt_uncovered[:15],
                    "hint": "Provide complete `retypeset_source` (.srt/.ass) or `retypeset_lines` covering all bottom dialogues (or pass --allow-partial-retypeset).",
                })
        except Exception as exc:
            errors.append({"error_code": "BAD_RETYPESET_SOURCE", "message": str(exc)})

    # 5. Enforce audio anti-hallucination gate
    audio_counts = enforce_audio_verification(plan, plan_path=plan_path, strict_audio=strict_audio, json_mode=json_mode)

    ok = len(errors) == 0
    payload = {
        "status": "PASS" if ok else "BLOCKED",
        "error_code": None if ok else "PLAN_VALIDATION_FAILED",
        "elapsed_sec": round(time.time() - t0, 2),
        "in_sup": str(in_sup.resolve()),
        "retypeset_mode": retypeset_mode,
        "retypeset_matched_groups": rt_matched_count,
        "retypeset_uncovered_groups": len(rt_uncovered),
        "total_bottom_groups": len(bot_groups),
        "edits_checked": len(edits),
        "edits_resolved": len(resolved_edits),
        "inserts_checked": len(inserts),
        "color_range": color_range["classification"],
        "flattened_mixed_count": len(flat_mixed),
        "audio_verification_summary": audio_counts,
        "errors": errors,
        "warnings": warnings,
    }
    if json_mode:
        emit_agent_json(payload)
    else:
        print(f"=== PLAN PREFLIGHT [{payload['status']}] ({payload['elapsed_sec']}s) ===")
        print(f"  Edits resolved: {len(resolved_edits)}/{len(edits)} | Inserts: {len(inserts)} | Color: {color_range['classification']} | FlatMixed: {len(flat_mixed)}")
        print(f"  Audio audit: {audio_counts}")
        for w in warnings:
            print(f"  [WARNING] {w}")
        for e in errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
    if not ok:
        sys.exit(EXIT_BLOCKED)
    return payload


# ------------------ Subcommand: build ------------------
def run_build(
    in_sup: Path,
    out_sup: Path,
    plan: dict,
    ref_path: Optional[Path],
    work_dir: Path,
    font_dir: Optional[str],
    plan_path: Optional[Path] = None,
    strict_audio: bool = False,
    json_mode: bool = False,
    allow_partial_retypeset: bool = False,
) -> dict:
    if in_sup.resolve() == out_sup.resolve():
        raise ValueError("Refusing to overwrite input SUP; --out must be a different path.")
    audio_audit = enforce_audio_verification(plan, plan_path=plan_path, strict_audio=strict_audio, json_mode=json_mode)
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_sup.parent.mkdir(parents=True, exist_ok=True)

    box_cfg = dict(DEFAULT_DIALOGUE_BOX)
    box_cfg.update(plan.get("dialogue_box", {}))
    recolor_mode = plan.get("recolor_mode", "spec_black")
    retypeset_mode = _normalize_retypeset_mode(plan)
    strip_regions = plan.get("strip_regions", [])
    strip_event_ids = set(plan.get("strip_event_ids", []))
    dedup_ranges = plan.get("dedup_time_ranges", [])
    edits = plan.get("edits", [])
    inserts = plan.get("inserts", [])
    retime_cfg = plan.get("retime")

    ref_by_id = {}
    if ref_path:
        ref_by_id = {c["id"]: c for c in parse_ref_sub(ref_path)}

    # Pre-scan canvas & map FastPgs event_id -> set_id if strip_event_ids or sup_event_id is used
    pgs_meta = FastPgs(in_sup)
    canvas = pgs_meta.canvas
    ev_id_to_pts = {ev["id"]: ev["start"] / 90000.0 for ev in pgs_meta.events}
    strip_set_ids = {ev["set_id"] for ev in pgs_meta.events if ev["id"] in strip_event_ids}

    # 1. Parse raw display sets and track epoch state (before rendering so we resolve edits + retypeset groups cleanly)
    ds_list = parse_raw_display_sets(in_sup)
    epoch_pals: Dict[int, Dict[int, Tuple[int, int, int, int]]] = {}
    epoch_ods: Dict[int, dict] = {}
    epoch_ods_accum: Dict[int, list] = {}
    ds_parsed = []
    fr_code = pgs_meta.fr_code
    prev_pts = 0
    pts_epoch = 0

    for di, ds in enumerate(ds_list):
        pcs_seg = [s for s in ds if s["type"] == 0x16][0]
        wds_segs = [s for s in ds if s["type"] == 0x17]
        pds_segs = [s for s in ds if s["type"] == 0x14]
        ods_segs = [s for s in ds if s["type"] == 0x15]
        pcs = parse_pcs(pcs_seg["payload"])
        fr_code = pcs["fr"]

        if pcs_seg["pts"] + 0x80000000 < prev_pts:
            pts_epoch += 1 << 32
        prev_pts = pcs_seg["pts"]
        pts_abs = pcs_seg["pts"] + pts_epoch
        pts_sec = pts_abs / 90000.0

        if pcs["state"] in (0x80, 0xC0):
            epoch_pals = {}
            epoch_ods = {}
            epoch_ods_accum = {}

        for ps in pds_segs:
            pid, _, ents = parse_pds(ps["payload"])
            pal_cur = dict(epoch_pals.get(pid, {}))
            pal_cur.update(ents)
            epoch_pals[pid] = pal_cur
        for osg in ods_segs:
            pl = osg["payload"]
            oid, _, seq = struct.unpack_from(">HBB", pl, 0)
            if seq & 0x80:
                ow, oh = struct.unpack_from(">HH", pl, 7)
                epoch_ods_accum[oid] = [ow, oh, [pl[11:]]]
            elif oid in epoch_ods_accum:
                epoch_ods_accum[oid][2].append(pl[4:])
            if (seq & 0x40) and oid in epoch_ods_accum:
                ow, oh, chunks = epoch_ods_accum.pop(oid)
                epoch_ods[oid] = {"id": oid, "w": ow, "h": oh, "rle": b"".join(chunks)}

        pal = dict(epoch_pals.get(pcs["pal_id"], {}))
        stripped_objs, keep_objs = [], []
        strip_whole_ds = di in strip_set_ids

        for c in pcs["comps"]:
            od = epoch_ods.get(c["id"])
            if not od:
                continue
            x, y, w, h = obj_bbox(c, od)
            if strip_whole_ds or matches_strip_region(pts_sec, x, y, w, h, strip_regions):
                stripped_objs.append((dict(c), dict(od)))
            else:
                keep_objs.append((dict(c), dict(od)))
        bot_objs, nonbot_objs = partition_event_objs({"start": pts_abs, "objs": keep_objs}, box_cfg, canvas_h=canvas[1])

        ds_parsed.append({
            "di": di, "ds": ds, "pcs_seg": pcs_seg, "wds_segs": wds_segs, "pds_segs": pds_segs,
            "pcs": pcs, "pts": pcs_seg["pts"], "pts_abs": pts_abs, "dts": pcs_seg["dts"],
            "pts_sec": pts_sec, "pal": pal, "stripped_objs": stripped_objs,
            "bot_objs": bot_objs, "nonbot_objs": nonbot_objs,
        })

    # 3. Group contiguous display sets with identical bottom dialogue strictly by pixel hash!
    bot_groups = []
    for info in ds_parsed:
        if not info["bot_objs"]:
            continue
        ph = bottom_pixel_hash(info["bot_objs"], info["pal"])
        if bot_groups and bot_groups[-1]["pix_hash"] == ph and (info["pts_sec"] - bot_groups[-1]["last_sec"]) <= 0.15:
            bot_groups[-1]["dis"].append(info["di"])
            bot_groups[-1]["last_sec"] = info["pts_sec"]
        else:
            bot_groups.append({
                "gid": len(bot_groups),
                "start_sec": info["pts_sec"],
                "last_sec": info["pts_sec"],
                "dis": [info["di"]],
                "pix_hash": ph,
            })
    for g in bot_groups:
        last_di = g["dis"][-1]
        g["end_sec"] = ds_parsed[last_di + 1]["pts_sec"] if last_di + 1 < len(ds_parsed) else g["last_sec"] + 1.0

    # 4. Resolve each edit to its exact bot_group (zero collisions allowed!)
    di_to_edit: Dict[int, Tuple[int, dict]] = {}
    edit_audit_log = []
    used_gids: Dict[int, int] = {}

    for idx, ed in enumerate(edits):
        win_sec = float(ed.get("match_window_sec", 2.0))
        if ed.get("sup_event_id") is not None:
            t_target = ev_id_to_pts[int(ed["sup_event_id"])]
            t_end = t_target + 0.5
        elif ed.get("ref_id") is not None:
            rid = int(ed["ref_id"])
            if rid not in ref_by_id:
                raise KeyError(f"Edit #{idx}: ref_id={rid} not found (did you pass --ref?)")
            t_target = ref_by_id[rid]["start"]
            t_end = ref_by_id[rid]["end"]
        elif ed.get("start_sec") is not None:
            t_target = parse_tc_or_sec(ed["start_sec"])
            t_end = t_target + 0.5
        else:
            raise ValueError(f"Edit #{idx} must specify one of sup_event_id, ref_id, or start_sec")

        cands = [g for g in bot_groups if g["end_sec"] + 0.8 >= t_target and g["start_sec"] <= t_end + 0.8]
        if not cands:
            cands = [g for g in bot_groups if abs(g["start_sec"] - t_target) <= win_sec]
        if not cands:
            raise RuntimeError(f"Edit #{idx} (target={fmt_tc(t_target)}) matched NO bottom dialogue!")
        best = min(cands, key=lambda g: abs(g["start_sec"] - t_target))
        dt_ms = round((t_target - best["start_sec"]) * 1000.0, 1)
        if abs(dt_ms) > win_sec * 1000.0:
            raise RuntimeError(f"Edit #{idx} matched too far: dt={dt_ms}ms > {win_sec * 1000:.0f}ms")
        if best["gid"] in used_gids:
            raise RuntimeError(f"Edit #{idx} collided on bot_group gid={best['gid']} with edit #{used_gids[best['gid']]}")
        used_gids[best["gid"]] = idx
        for di in best["dis"]:
            di_to_edit[di] = (idx, ed)
        edit_audit_log.append({
            "edit_idx": idx, "gid": best["gid"], "n_frames": len(best["dis"]),
            "sup_start": round(best["start_sec"], 3), "sup_end": round(best["end_sec"], 3),
            "dt_ms": dt_ms, "zh": ed.get("zh", ""), "en": ed.get("en", ""), "note": ed.get("note", ""),
            "audio_status": ed.get("audio_status", ""),
            "audio_clip": ed.get("audio_clip", ""),
            "heard_verbatim": ed.get("heard_verbatim", ""),
        })

    # 4b. Resolve full-bottom retypeset groups when retypeset_mode == 'all_bottom_dialogue'
    di_to_retypeset: Dict[int, int] = {}
    rt_matched_map: Dict[int, dict] = {}
    if retypeset_mode == "all_bottom_dialogue":
        rt_cues = _load_retypeset_cues(plan, plan_path)
        rt_matched_map, rt_uncovered = _match_retypeset_groups(bot_groups, set(used_gids.keys()), rt_cues)
        if rt_uncovered and not allow_partial_retypeset:
            fail_agent(
                json_mode,
                error_code="UNCOVERED_RETYPESET_GROUPS",
                message=f"retypeset_mode='all_bottom_dialogue' has {len(rt_uncovered)} uncovered bottom dialogue group(s).",
                details={"uncovered_count": len(rt_uncovered), "sample": rt_uncovered[:15]},
                next_actions=["Supply complete `retypeset_source` (.srt/.ass) or `retypeset_lines`, or pass --allow-partial-retypeset."],
                exit_code=EXIT_BLOCKED,
            )
        gid_to_group = {g["gid"]: g for g in bot_groups}
        for gid in rt_matched_map:
            for di in gid_to_group[gid]["dis"]:
                di_to_retypeset[di] = gid

    # 4c. Batch-render ALL edits + retypeset bottom lines + inserts in one libass pass (YCbCr Matrix: None, alpha=1)
    render_jobs = []
    for idx, ed in enumerate(edits):
        render_jobs.append({
            "tag": f"edit_{idx}",
            "zh": ed.get("zh", ""),
            "en": ed.get("en", ""),
            "ass_text": ed.get("ass_text"),
        })
    for gid, rt_c in sorted(rt_matched_map.items()):
        render_jobs.append({
            "tag": f"rt_{gid}",
            "zh": rt_c.get("zh", ""),
            "en": rt_c.get("en", ""),
            "ass_text": rt_c.get("ass_text"),
        })
    for idx, ins in enumerate(inserts):
        render_jobs.append({
            "tag": f"ins_{idx}",
            "zh": ins.get("zh", ""),
            "en": ins.get("en", ""),
            "ass_text": ins.get("ass_text"),
        })
    rendered = batch_render_spec_lines(render_jobs, work_dir / "libass_tmp", font_dir=font_dir, canvas=canvas)

    # 5. Emit chronologically with clean Epoch transitions + interleaved inserts
    inserts_indexed = sorted(
        [(idx, parse_tc_or_sec(ins["start_sec"]), parse_tc_or_sec(ins["end_sec"]), ins) for idx, ins in enumerate(inserts)],
        key=lambda x: x[1],
    )
    ins_ptr = 0
    out_bytes = bytearray()
    comp_num = 0
    last_visible = False
    last_wins = None
    last_emitted_sig = None
    force_epoch_start = False

    stats = {
        "verbatim_nonbot": 0,
        "lossless_pure_bot_pds": 0,
        "mixed_bot_patched": 0,
        "text_edited_frames": 0,
        "retypeset_frames": 0,
        "stripped_only_removed": 0,
        "deduped_frames": 0,
        "clear_kept": 0,
        "clear_skipped": 0,
        "inserted_lines": 0,
    }

    def flush_inserts_up_to(limit_pts: Optional[int]) -> None:
        nonlocal ins_ptr, comp_num, last_visible, last_wins, last_emitted_sig, force_epoch_start
        while ins_ptr < len(inserts_indexed):
            idx, st_s, en_s, _ = inserts_indexed[ins_ptr]
            st_tick = int(round(st_s * 90000.0))
            en_tick = int(round(en_s * 90000.0))
            if limit_pts is not None and st_tick >= limit_pts:
                break
            if limit_pts is not None and en_tick >= limit_pts:
                en_tick = max(st_tick + 3750, limit_pts - 3750)
            if last_visible:
                out_bytes.extend(emit_clear_ds(max(0, st_tick - 1875), 0, fr_code, comp_num, 0, last_wins, canvas=canvas))
                comp_num += 1
                last_visible = False
            x1, y1, w, h, crop = rendered[f"ins_{idx}"]
            pal_i, rle_i = quantize_spec_rgba(crop)
            objs_i = [({"id": 0, "wid": 0, "flag": 0, "x": x1, "y": y1, "crop": None}, {"id": 0, "w": w, "h": h, "rle": rle_i})]
            ds_b, wins = emit_epoch_start_ds(st_tick, max(0, st_tick - 90), fr_code, comp_num, 0, pal_i, objs_i, canvas=canvas)
            out_bytes.extend(ds_b)
            comp_num += 1
            out_bytes.extend(emit_clear_ds(en_tick, max(0, en_tick - 45), fr_code, comp_num, 0, wins, canvas=canvas))
            comp_num += 1
            last_visible = False
            last_wins = wins
            last_emitted_sig = None
            force_epoch_start = True
            stats["inserted_lines"] += 1
            ins_ptr += 1

    for info in ds_parsed:
        di = info["di"]
        pts = info["pts"]
        dts = info["dts"]
        pcs = info["pcs"]
        flush_inserts_up_to(info["pts_abs"])

        has_strip = len(info["stripped_objs"]) > 0
        has_bot = len(info["bot_objs"]) > 0
        has_nonbot = len(info["nonbot_objs"]) > 0
        ed_pair = di_to_edit.get(di)
        rt_gid = di_to_retypeset.get(di)

        # CASE 0: Clear frame OR stripped-only frame
        if not has_bot and not has_nonbot:
            if has_strip:
                stats["stripped_only_removed"] += 1
            if not last_visible:
                stats["clear_skipped"] += 1
                continue
            out_bytes.extend(emit_clear_ds(pts, dts, pcs["fr"], comp_num, pcs["pal_id"], last_wins, canvas=canvas))
            comp_num += 1
            last_visible = False
            last_emitted_sig = None
            force_epoch_start = True
            stats["clear_kept"] += 1
            continue

        # Collapse redundant frames inside dedup ranges or where ads were stripped
        if has_strip or (dedup_ranges and in_any_range(info["pts_sec"], dedup_ranges)):
            sig_parts = []
            if ed_pair is not None:
                sig_parts.append(("ED", ed_pair[0]))
            elif rt_gid is not None:
                sig_parts.append(("RT", rt_gid))
            elif has_bot:
                sig_parts.append(("BOT", bottom_pixel_hash(info["bot_objs"], info["pal"])))
            if has_nonbot:
                sig_parts.append(("NB", nonbot_pixel_hash(info["nonbot_objs"], info["pal"])))
            cur_sig = tuple(sig_parts)
            if cur_sig == last_emitted_sig:
                stats["deduped_frames"] += 1
                continue
        else:
            cur_sig = None

        # CASE 1: Pure non-bottom (signs/lyrics/notes/official credits) -> 100% verbatim!
        if not has_bot and has_nonbot:
            if not has_strip and not force_epoch_start:
                for seg in info["ds"]:
                    if seg["type"] == 0x16:
                        p2 = dict(pcs)
                        p2["comp_num"] = comp_num & 0xFFFF
                        out_bytes.extend(make_seg(seg["pts"], seg["dts"], 0x16, build_pcs(p2)))
                    else:
                        out_bytes.extend(seg["raw"])
                comp_num += 1
                last_visible = True
                last_wins = parse_wds(info["wds_segs"][0]["payload"]) if info["wds_segs"] else last_wins
                last_emitted_sig = cur_sig
            else:
                ds_b, wins = emit_epoch_start_ds(pts, dts, pcs["fr"], comp_num, pcs["pal_id"], info["pal"], info["nonbot_objs"], canvas=canvas)
                out_bytes.extend(ds_b)
                comp_num += 1
                last_visible = True
                last_wins = wins
                last_emitted_sig = cur_sig
                force_epoch_start = True
            stats["verbatim_nonbot"] += 1
            continue

        # CASE 2: Text-edited OR full-bottom retypeset dialogue (pure or mixed with non-bottom FX)
        if ed_pair is not None or rt_gid is not None:
            ed_rgba = rendered[f"edit_{ed_pair[0]}"] if ed_pair is not None else rendered[f"rt_{rt_gid}"]
            if not has_nonbot:
                x1, y1, w, h, crop = ed_rgba
                pal_new, rle_new = quantize_spec_rgba(crop)
                objs_new = [({"id": 0, "wid": 0, "flag": 0, "x": x1, "y": y1, "crop": None}, {"id": 0, "w": w, "h": h, "rle": rle_new})]
                flags = [True]
            else:
                pal_new, objs_new, flags = isolate_mixed_palette_and_patch_bottom(
                    info["nonbot_objs"], info["bot_objs"], info["pal"], recolor_mode=recolor_mode, edited_rgba=ed_rgba
                )
            ds_b, wins = emit_epoch_start_ds(pts, dts, pcs["fr"], comp_num, 0, pal_new, objs_new, canvas=canvas, is_bot_flags=flags)
            out_bytes.extend(ds_b)
            comp_num += 1
            last_visible = True
            last_wins = wins
            last_emitted_sig = cur_sig
            force_epoch_start = True
            if ed_pair is not None:
                stats["text_edited_frames"] += 1
            else:
                stats["retypeset_frames"] += 1
            continue

        # CASE 3: Unmodified pure bottom dialogue -> lossless PDS remap!
        if has_bot and not has_nonbot:
            rem_pal = remap_pal_to_spec(info["pal"], mode=recolor_mode)
            if not has_strip and not force_epoch_start and len(info["pds_segs"]) > 0:
                for seg in info["ds"]:
                    if seg["type"] == 0x16:
                        p2 = dict(pcs)
                        p2["comp_num"] = comp_num & 0xFFFF
                        out_bytes.extend(make_seg(seg["pts"], seg["dts"], 0x16, build_pcs(p2)))
                    elif seg["type"] == 0x14 and recolor_mode != "none":
                        pid, ver, ents = parse_pds(seg["payload"])
                        ents_new = {k: rem_pal[k] for k in ents.keys()}
                        out_bytes.extend(make_seg(seg["pts"], seg["dts"], 0x14, build_pds(pid, ver, ents_new)))
                    else:
                        out_bytes.extend(seg["raw"])
                comp_num += 1
                last_visible = True
                last_wins = parse_wds(info["wds_segs"][0]["payload"]) if info["wds_segs"] else last_wins
                last_emitted_sig = cur_sig
            else:
                ds_b, wins = emit_epoch_start_ds(pts, dts, pcs["fr"], comp_num, 0, rem_pal, info["bot_objs"], canvas=canvas)
                out_bytes.extend(ds_b)
                comp_num += 1
                last_visible = True
                last_wins = wins
                last_emitted_sig = cur_sig
                force_epoch_start = True
            stats["lossless_pure_bot_pds"] += 1
            continue

        # CASE 4: Mixed unmodified bottom dialogue + non-bottom sign/lyric -> isolated palette!
        if recolor_mode == "none" and not has_strip and not force_epoch_start:
            for seg in info["ds"]:
                if seg["type"] == 0x16:
                    p2 = dict(pcs)
                    p2["comp_num"] = comp_num & 0xFFFF
                    out_bytes.extend(make_seg(seg["pts"], seg["dts"], 0x16, build_pcs(p2)))
                else:
                    out_bytes.extend(seg["raw"])
            comp_num += 1
            last_visible = True
            last_wins = parse_wds(info["wds_segs"][0]["payload"]) if info["wds_segs"] else last_wins
            last_emitted_sig = cur_sig
        else:
            pal_new, objs_new, flags = isolate_mixed_palette_and_patch_bottom(
                info["nonbot_objs"], info["bot_objs"], info["pal"], recolor_mode=recolor_mode, edited_rgba=None
            )
            ds_b, wins = emit_epoch_start_ds(pts, dts, pcs["fr"], comp_num, 0, pal_new, objs_new, canvas=canvas, is_bot_flags=flags)
            out_bytes.extend(ds_b)
            comp_num += 1
            last_visible = True
            last_wins = wins
            last_emitted_sig = cur_sig
            force_epoch_start = True
        stats["mixed_bot_patched"] += 1

    flush_inserts_up_to(None)

    final_bytes = bytes(out_bytes)
    if retime_cfg:
        segs = retime_cfg.get("segments")
        sc = parse_scale(retime_cfg.get("scale", 1))
        off_ms = float(retime_cfg.get("offset_ms", 0.0))
        final_bytes = apply_retime_bytes(final_bytes, sc, off_ms, segments=segs)

    out_path_warn = check_win_path_length(out_sup)
    Path(win_long_path(out_sup)).write_bytes(final_bytes)
    report = {
        "in_sup": str(in_sup),
        "out_sup": str(out_sup),
        "canvas": list(canvas),
        "in_size": Path(win_long_path(in_sup)).stat().st_size,
        "out_size": Path(win_long_path(out_sup)).stat().st_size,
        "win_path_warning": out_path_warn,
        "in_sets": len(ds_list),
        "out_sets": comp_num,
        "retypeset_mode": retypeset_mode,
        "retypeset_groups_applied": len(rt_matched_map),
        "edits_applied": len(edit_audit_log),
        "inserts_applied": stats["inserted_lines"],
        "audio_verification_summary": audio_audit,
        "stats": stats,
        "elapsed_sec": round(time.time() - t0, 2),
        "edit_log": edit_audit_log,
    }
    (work_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not json_mode:
        print(f"Built {out_sup.name} in {report['elapsed_sec']}s")
        print(f"  Size: {report['in_size']/1e6:.2f} MB -> {report['out_size']/1e6:.2f} MB | Sets: {report['in_sets']} -> {report['out_sets']}")
        print(f"  Edits={report['edits_applied']} Inserts={report['inserts_applied']} | {stats}")
    return report


# ------------------ Subcommand: validate (5-Gate Validator) ------------------
def run_validate(
    orig_sup: Path,
    out_sup: Path,
    val_dir: Path,
    plan: dict,
    ref_path: Optional[Path],
    mkvmerge_path: Optional[str],
    build_report: Optional[dict] = None,
    json_mode: bool = False,
) -> dict:
    t0 = time.time()
    val_dir.mkdir(parents=True, exist_ok=True)
    box_cfg = dict(DEFAULT_DIALOGUE_BOX)
    box_cfg.update(plan.get("dialogue_box", {}))
    strip_regions = plan.get("strip_regions", [])
    recolor_mode = plan.get("recolor_mode", "spec_black")
    retime_cfg = plan.get("retime")

    # Gate 1: Native structural parse & full RLE decode
    g1 = strict_validate_sup(out_sup)
    gate1_pass = (not g1["errors"] and g1["wraps"] == 0 and g1["dts_wraps"] == 0)

    # Stage a short path inside val_dir on Windows when out_sup approaches MAX_PATH (260 chars)
    tool_sup, was_staged = stage_short_path_for_tool(out_sup, val_dir, stage_name="_val_staged.sup")
    try:
        # Gate 2: mkvmerge .mks mux compatibility test
        mkv_bin = find_mkvmerge(mkvmerge_path)
        if mkv_bin:
            mks_p = val_dir / "test_compat.mks"
            r_mkv = subprocess.run([mkv_bin, "-o", str(mks_p), str(tool_sup)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            mkv_warns = [l for l in (r_mkv.stdout + "\n" + r_mkv.stderr).splitlines() if "warning" in l.lower() or "error" in l.lower()]
            gate2_pass = (r_mkv.returncode == 0 and not mkv_warns)
            g2 = {"status": "PASS" if gate2_pass else "FAILED", "rc": r_mkv.returncode, "warnings": mkv_warns[:10], "staged_short_path": was_staged}
            if mks_p.exists():
                mks_p.unlink()
        else:
            gate2_pass = False
            g2 = {"status": "SKIPPED", "reason": "mkvmerge not found (pass --mkvmerge)"}

        # Gate 3: ffprobe full packet decode scan
        ffprobe_bin = find_ffprobe()
        r_ff = subprocess.run(
            [
                ffprobe_bin, "-v", "error", "-count_packets",
                "-show_entries", "stream=nb_read_packets,codec_name,width,height",
                "-of", "compact", str(tool_sup),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        gate3_pass = (r_ff.returncode == 0 and not r_ff.stderr.strip() and "hdmv_pgs_subtitle" in r_ff.stdout)
        g3 = {"status": "PASS" if gate3_pass else "FAILED", "rc": r_ff.returncode, "stdout": r_ff.stdout.strip(), "stderr": r_ff.stderr.strip()[:300]}
    finally:
        if was_staged and tool_sup.exists():
            tool_sup.unlink()

    # Gate 4: Numerical regression (zero-drift / retime residuals, RGB convergence, 0 colored outlines, 0 stripped ads)
    pgs_out = FastPgs(out_sup)
    pgs_orig = FastPgs(orig_sup)
    ch = pgs_out.canvas[1]

    stripped_left = 0
    colored_bot = []
    fill_rgbs = []
    mixed_evs = []
    nonbot_only_evs = []

    for ev in pgs_out.events:
        st = ev["start"] / 90000.0
        for r, od in ev["objs"]:
            x, y, w, h = obj_bbox(r, od)
            if matches_strip_region(st, x, y, w, h, strip_regions):
                stripped_left += 1
        bot_objs, nonbot_objs = partition_event_objs(ev, box_cfg, canvas_h=ch)
        if bot_objs and nonbot_objs:
            mixed_evs.append(ev)
        elif nonbot_objs and not bot_objs:
            nonbot_only_evs.append(ev)
        if bot_objs:
            im, _ = render_objs_rgba(bot_objs, ev["pal"])
            arr = np.array(im)
            op = arr[arr[:, :, 3] >= 200][:, :3]
            if len(op) > 20:
                if recolor_mode == "spec_black":
                    spread = np.max(op, axis=1) - np.min(op, axis=1)
                    max_sp = int(np.max(spread))
                    if max_sp > 14:
                        colored_bot.append({"ev_id": ev["id"], "start": round(st, 2), "max_spread": max_sp})
                lum = 0.299 * op[:, 0] + 0.587 * op[:, 1] + 0.114 * op[:, 2]
                br = op[lum >= 170]
                if len(br) > 20:
                    fill_rgbs.append(tuple(int(round(v)) for v in np.median(br, axis=0)))

    # Drift check on 25 distributed retained bottom dialogues (union-bbox aware, excludes stripped regions/events)
    strip_event_ids = {int(x) for x in plan.get("strip_event_ids", [])}
    pw_tl = None
    if retime_cfg and retime_cfg.get("segments"):
        from sync_core.timeline import PiecewiseTimeline
        pw_tl = PiecewiseTimeline(retime_cfg["segments"])
    sc = float(parse_scale(retime_cfg.get("scale", 1))) if retime_cfg else 1.0
    off_s = float(retime_cfg.get("offset_ms", 0.0)) / 1000.0 if retime_cfg else 0.0

    def _map_retime_sec(t_orig: float) -> float:
        if pw_tl is not None:
            return float(pw_tl.exact(fractions.Fraction(t_orig).limit_denominator(90000)))
        return t_orig * sc + off_s

    orig_starts = []
    for ev in pgs_orig.events:
        if ev["id"] in strip_event_ids:
            continue
        st = ev["start"] / 90000.0
        keep_objs = [(r, od) for r, od in ev["objs"] if not matches_strip_region(st, *obj_bbox(r, od), strip_regions)]
        bot_o, _ = partition_event_objs({"start": ev["start"], "objs": keep_objs}, box_cfg, canvas_h=ch)
        if bot_o:
            if not orig_starts or st - orig_starts[-1] > 1.5:
                orig_starts.append(st)
    out_starts = [
        ev["start"] / 90000.0
        for ev in pgs_out.events
        if bool(partition_event_objs(ev, box_cfg, canvas_h=ch)[0])
    ]
    max_drift_ms = 0.0
    if orig_starts and out_starts:
        idxs = np.linspace(0, len(orig_starts) - 1, min(25, len(orig_starts)), dtype=int)
        dts = []
        for i in idxs:
            expected_t = _map_retime_sec(orig_starts[i])
            best_t = min(out_starts, key=lambda x: abs(x - expected_t))
            dts.append(round((best_t - expected_t) * 1000.0, 3))
        max_drift_ms = max(abs(x) for x in dts)

    rgb_min = [int(min(c[k] for c in fill_rgbs)) for k in range(3)] if fill_rgbs else None
    rgb_max = [int(max(c[k] for c in fill_rgbs)) for k in range(3)] if fill_rgbs else None
    rgb_med = [int(round(x)) for x in np.median(fill_rgbs, axis=0)] if fill_rgbs else None
    drift_ok = max_drift_ms <= (1.0 if retime_cfg else 0.05)
    rgb_ok = True if recolor_mode == "none" or rgb_med is None else (all(abs(rgb_med[k] - (233, 228, 229)[k]) <= 2 for k in range(3)))
    gate4_pass = (stripped_left == 0 and len(colored_bot) == 0 and drift_ok and rgb_ok)
    g4 = {
        "status": "PASS" if gate4_pass else "FAILED",
        "max_drift_ms": max_drift_ms,
        "stripped_regions_left": stripped_left,
        "colored_bottom_count": len(colored_bot),
        "colored_bottom_sample": colored_bot[:5],
        "fill_rgb_median": rgb_med,
        "fill_rgb_min": rgb_min,
        "fill_rgb_max": rgb_max,
        "mixed_frames_count": len(mixed_evs),
    }

    # Gate 5: Export near-square visual verification sheets decoded strictly from FINAL output SUP!
    font_sm = load_ui_font(17, bold=False)
    font_bd = load_ui_font(18, bold=True)
    visual_sheets = []

    ref_by_id = {c["id"]: c for c in parse_ref_sub(ref_path)} if ref_path else {}
    orig_ev_pts = {ev["id"]: ev["start"] / 90000.0 for ev in pgs_orig.events}
    targets = []
    if build_report and build_report.get("edit_log"):
        for item in build_report["edit_log"]:
            targets.append(("EDIT", _map_retime_sec(item["sup_start"]), item["zh"], item["en"], item["note"]))
    else:
        for ed in plan.get("edits", []):
            if ed.get("sup_event_id") is not None and int(ed["sup_event_id"]) in orig_ev_pts:
                t_ref = _map_retime_sec(orig_ev_pts[int(ed["sup_event_id"])])
            elif ed.get("ref_id") is not None and int(ed["ref_id"]) in ref_by_id:
                t_ref = _map_retime_sec(ref_by_id[int(ed["ref_id"])]["start"])
            elif ed.get("start_sec") is not None:
                t_ref = _map_retime_sec(parse_tc_or_sec(ed["start_sec"]))
            else:
                continue
            targets.append(("EDIT", t_ref, ed.get("zh", ""), ed.get("en", ""), ed.get("note", "")))
    for ins in plan.get("inserts", []):
        targets.append(("INS", _map_retime_sec(parse_tc_or_sec(ins["start_sec"])), ins.get("zh", ""), ins.get("en", ""), ins.get("note", "")))
    if _normalize_retypeset_mode(plan) == "all_bottom_dialogue" and len(targets) < 12:
        bot_evs_out = [ev for ev in pgs_out.events if bool(partition_event_objs(ev, box_cfg, canvas_h=ch)[0])]
        if bot_evs_out:
            existing_ts = [t_old for _, t_old, *_ in targets]
            for si in np.linspace(0, len(bot_evs_out) - 1, min(12, len(bot_evs_out)), dtype=int):
                ev_s = bot_evs_out[int(si)]
                ev_t = ev_s["start"] / 90000.0
                if any(abs(ev_t - t_old) < 0.5 for t_old in existing_ts):
                    continue
                targets.append(("RT", ev_t, "(retypeset sample)", "", "all_bottom_dialogue font check"))
                existing_ts.append(ev_t)
    targets.sort(key=lambda x: x[1])

    def _fit_text(draw_obj: ImageDraw.ImageDraw, text: str, font_obj, max_px: int = 812) -> str:
        """Strictly clip text to fit within left-column pixel width so it never overlaps the right bitmap."""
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
            return s[:62] + ("…" if len(s) > 62 else "")

    missing_targets = []
    if targets:
        per = 25
        row_h, width = 84, 1850
        for pi in range(0, len(targets), per):
            chunk = targets[pi : pi + per]
            pnum = pi // per + 1
            sh = Image.new("RGB", (width, 38 + row_h * len(chunk)), (18, 22, 30))
            dr = ImageDraw.Draw(sh)
            dr.text((12, 8), f"FINAL OUTPUT SUP Decoded Edits & Inserts — Page {pnum} ({pi + 1}..{pi + len(chunk)}/{len(targets)})", fill=(140, 255, 160), font=font_bd)
            for ri, (kind, t_ref, zh, en, note) in enumerate(chunk):
                y0 = 38 + ri * row_h
                bg = (22, 38, 34) if kind == "INS" else ((26, 31, 42) if ri % 2 == 0 else (20, 24, 34))
                dr.rectangle([0, y0, width, y0 + row_h - 1], fill=bg)
                dr.line([0, y0, width, y0], fill=(50, 58, 72))
                cands = [
                    ev for ev in pgs_out.events
                    if abs(ev["start"] / 90000.0 - t_ref) <= 2.2
                    and bool(partition_event_objs(ev, box_cfg, canvas_h=ch)[0])
                ]
                if not cands:
                    missing_targets.append({"kind": kind, "t_ref": round(t_ref, 3), "zh": zh})
                    dr.text((10, y0 + 24), _fit_text(dr, f"[{kind}] MISSING AT {fmt_tc(t_ref)} | {zh}", font_bd, 812), fill=(255, 90, 90), font=font_bd)
                    continue
                ev_b = min(cands, key=lambda e: abs(e["start"] / 90000.0 - t_ref))
                bot_o, _ = partition_event_objs(ev_b, box_cfg, canvas_h=ch)
                im, bb = render_objs_rgba(bot_o, ev_b["pal"])
                dr.text((10, y0 + 4), _fit_text(dr, f"[{kind}] out e{ev_b['id']} {fmt_tc(ev_b['start'] / 90000.0)} | {note}", font_sm, 812), fill=(255, 220, 120) if kind == "EDIT" else (120, 255, 170), font=font_sm)
                dr.text((10, y0 + 29), _fit_text(dr, f"EXP ZH: {zh}", font_sm, 812), fill=(235, 242, 255), font=font_sm)
                dr.text((10, y0 + 54), _fit_text(dr, f"EXP EN: {en}  bbox={bb}", font_sm, 812), fill=(155, 185, 215), font=font_sm)
                sc_im = min(1.0, 990 / max(1, im.width), (row_h - 8) / max(1, im.height))
                if sc_im < 1.0:
                    im = im.resize((max(1, int(im.width * sc_im)), max(1, int(im.height * sc_im))), Image.LANCZOS)
                box = Image.new("RGB", (im.width + 6, im.height + 4), (36, 42, 54))
                box.paste(im, (3, 2), im)
                sh.paste(box, (835, y0 + (row_h - box.height) // 2))
            p_out = val_dir / f"val_edits_p{pnum}.png"
            sh.save(p_out)
            visual_sheets.append(str(p_out.resolve()))

    # First frame + mixed frames + protected non-bottom samples grid
    grid_frames = []
    if pgs_out.events:
        grid_frames.append((f"FIRST e1 ({fmt_tc(pgs_out.events[0]['start']/90000.0)})", pgs_out.events[0]))
    for idx_m in np.linspace(0, len(mixed_evs) - 1, min(3, len(mixed_evs)), dtype=int) if mixed_evs else []:
        ev_m = mixed_evs[int(idx_m)]
        grid_frames.append((f"MIXED e{ev_m['id']} ({fmt_tc(ev_m['start']/90000.0)})", ev_m))
    for idx_n in np.linspace(0, len(nonbot_only_evs) - 1, min(2, len(nonbot_only_evs)), dtype=int) if nonbot_only_evs else []:
        ev_n = nonbot_only_evs[int(idx_n)]
        grid_frames.append((f"PROTECTED e{ev_n['id']} ({fmt_tc(ev_n['start']/90000.0)})", ev_n))

    if grid_frames:
        cols = 2
        rows_n = (len(grid_frames) + cols - 1) // cols
        tw, th = 960, 540
        g_im = Image.new("RGB", (cols * tw, 40 + rows_n * (th + 28)), (18, 22, 30))
        dr2 = ImageDraw.Draw(g_im)
        dr2.text((14, 10), f"FINAL OUTPUT SUP — First Frame, Mixed Frames & Protected FX ({len(grid_frames)} frames)", fill=(140, 255, 160), font=font_bd)
        for i, (tag, ev_g) in enumerate(grid_frames):
            ri, ci = divmod(i, cols)
            x0, y0 = ci * tw, 40 + ri * (th + 28)
            dr2.rectangle([x0, y0, x0 + tw - 1, y0 + th + 27], fill=(28, 33, 44), outline=(70, 80, 95))
            dr2.text((x0 + 8, y0 + 4), tag, fill=(255, 225, 140), font=font_sm)
            im_f, _ = pgs_out.render_event(ev_g, full_frame=True)
            im_f = im_f.resize((tw - 4, th - 4), Image.LANCZOS)
            bg = Image.new("RGB", (tw - 4, th - 4), (34, 40, 52))
            bg.paste(im_f, (0, 0), im_f)
            g_im.paste(bg, (x0 + 2, y0 + 26))
        p_grid = val_dir / "val_first_mixed_protected.png"
        g_im.save(p_grid)
        visual_sheets.append(str(p_grid))

    gate5_decoded_ok = (len(missing_targets) == 0)
    overall = "PASS" if (gate1_pass and gate2_pass and gate3_pass and gate4_pass and gate5_decoded_ok) else ("REVIEW" if (gate1_pass and gate3_pass and gate4_pass and gate5_decoded_ok and g2["status"] == "SKIPPED") else "FAILED")
    val_report = {
        "overall_technical_status": overall,
        "elapsed_sec": round(time.time() - t0, 2),
        "gate1_structure": g1,
        "gate2_mkvmerge": g2,
        "gate3_ffprobe": g3,
        "gate4_regression": g4,
        "gate5_visual": {"missing_targets": missing_targets, "sheets": visual_sheets},
    }
    (val_dir / "validation_report.json").write_text(json.dumps(val_report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not json_mode:
        print(f"\n=== 5-GATE VALIDATION [{overall}] ({val_report['elapsed_sec']}s) ===")
        print(
            f"  Gate 1 (Structure):  errors={len(g1['errors'])} wraps={g1['wraps']} dts_wraps={g1['dts_wraps']} "
            f"sets={g1['display_sets']} forced={g1['forced_sets']} max_win={g1['max_windows_used']} "
            f"buf={g1['max_epoch_obj_buf_kb']}KB peak={g1['peak_1s_kbps']}kbps bd_warn={len(g1['bd_warnings'])}"
        )
        if g1["bd_warnings"]:
            print(f"    BD Hardware Notes: {g1['bd_warnings']}")
        print(f"  Gate 2 (mkvmerge):   {g2['status']} {g2.get('warnings', g2.get('reason', ''))}")
        print(f"  Gate 3 (ffprobe):    {g3['status']} {g3['stdout']}")
        print(f"  Gate 4 (Regression): {g4['status']} drift={g4['max_drift_ms']}ms rgb_med={g4['fill_rgb_median']} rgb_range={g4['fill_rgb_min']}..{g4['fill_rgb_max']} colored={g4['colored_bottom_count']} stripped_left={g4['stripped_regions_left']}")
        print(f"  Gate 5 (Visual):     missing={len(missing_targets)} sheets={visual_sheets}")
    return val_report


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Agent-native JSON-driven lossless PGS/SUP patcher, preflight & 5-gate validator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check-plan", help="Fast 1-2s dry-run preflight validator for plan.json (zero rendering)")
    pc.add_argument("--in", dest="in_sup", required=True, help="Source .sup path (read-only)")
    pc.add_argument("--out", dest="out_sup", help="Optional target output .sup path (checks Windows MAX_PATH)")
    pc.add_argument("--plan", required=True, help="JSON patch plan path")
    pc.add_argument("--ref", help="Optional reference .srt/.ass path (required if plan uses ref_id)")
    pc.add_argument("--strict-audio", action="store_true", help="Enforce verified audio evidence on all disputed/mistranslation/missing items")
    pc.add_argument("--allow-partial-retypeset", action="store_true", help="Do not block if some bottom groups lack text in all_bottom_dialogue mode")
    pc.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")

    pb = sub.add_parser("build", help="Patch a SUP file according to plan.json")
    pb.add_argument("--in", dest="in_sup", required=True, help="Source .sup path (read-only)")
    pb.add_argument("--out", dest="out_sup", required=True, help="Destination .sup path (must differ from --in)")
    pb.add_argument("--plan", required=True, help="JSON patch plan path")
    pb.add_argument("--ref", help="Optional reference .srt/.ass path (required if plan uses ref_id)")
    pb.add_argument("--work-dir", required=True, help="Scratch directory for temp renders & reports")
    pb.add_argument("--font-dir", help="Directory containing 方正粗圆_GBK.ttf (auto-detected if omitted)")
    pb.add_argument("--validate", action="store_true", help="Immediately run 5-gate validation after build")
    pb.add_argument("--strict-audio", action="store_true", help="Hard-require verified audio_clip + heard_verbatim (or user_confirmed) on all disputed/mistranslation/missing items")
    pb.add_argument("--allow-partial-retypeset", action="store_true", help="Allow uncovered bottom groups to fall back to PDS remap in all_bottom_dialogue mode")
    pb.add_argument("--mkvmerge", help="Optional explicit mkvmerge binary path")
    pb.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")

    pv = sub.add_parser("validate", help="Run 5-gate validation on a patched SUP file")
    pv.add_argument("--in", dest="in_sup", required=True, help="Original source .sup path")
    pv.add_argument("--out", dest="out_sup", required=True, help="Patched .sup path to validate")
    pv.add_argument("--out-dir", required=True, help="Directory to save validation report & visual sheets")
    pv.add_argument("--plan", help="Optional plan.json used to build the patched SUP")
    pv.add_argument("--ref", help="Optional reference .srt/.ass path")
    pv.add_argument("--mkvmerge", help="Optional explicit mkvmerge binary path")
    pv.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")

    args = ap.parse_args()
    if args.cmd == "check-plan":
        plan_p = Path(args.plan)
        plan = load_plan(plan_p)
        run_check_plan(
            Path(args.in_sup), plan, Path(args.ref) if args.ref else None, plan_p,
            args.strict_audio, args.json, out_sup=Path(args.out_sup) if args.out_sup else None,
            allow_partial_retypeset=args.allow_partial_retypeset,
        )
    elif args.cmd == "build":
        plan_p = Path(args.plan)
        plan = load_plan(plan_p)
        wd = Path(args.work_dir)
        rep = run_build(
            Path(args.in_sup), Path(args.out_sup), plan,
            Path(args.ref) if args.ref else None, wd, args.font_dir,
            plan_path=plan_p, strict_audio=args.strict_audio, json_mode=args.json,
            allow_partial_retypeset=args.allow_partial_retypeset,
        )
        vrep = None
        if args.validate:
            vrep = run_validate(
                Path(args.in_sup), Path(args.out_sup), wd / "validate", plan,
                Path(args.ref) if args.ref else None, args.mkvmerge, build_report=rep, json_mode=args.json,
            )
        if args.json:
            emit_agent_json({
                "status": vrep["overall_technical_status"] if vrep else "PASS",
                "build": {k: v for k, v in rep.items() if k != "edit_log"},
                "validation": vrep,
            })
        if vrep and vrep["overall_technical_status"] == "FAILED":
            sys.exit(EXIT_BLOCKED)
    else:
        plan = load_plan(args.plan)
        vrep = run_validate(
            Path(args.in_sup), Path(args.out_sup), Path(args.out_dir), plan,
            Path(args.ref) if args.ref else None, args.mkvmerge, json_mode=args.json,
        )
        if args.json:
            emit_agent_json({"status": vrep["overall_technical_status"], "validation": vrep})
        if vrep["overall_technical_status"] == "FAILED":
            sys.exit(EXIT_BLOCKED)


if __name__ == "__main__":
    main()
