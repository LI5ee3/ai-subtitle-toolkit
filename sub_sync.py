"""sub_sync.py — Agent-Native cross-format subtitle timeline diagnostics & lossless sync CLI.

Integrates:
  - `sync_core` (exact Fraction math, Theil-Sen/MAD, Bootstrap 95% CI, BIC split scan,
    byte-exact SUP/ASS/SRT retiming with full ASS \\move/\\t/\\fad/\\k quantum compensation,
    plus bilingual English-subline auto-matching and verified PiecewiseTimeline multi-cut support)
  - Optional external accelerators (auto-detected): `alass` (multi-cut DP), `ffsubsync` (VAD + GSS)
  - Pure-Python center-channel bandpass VAD FFT cross-correlation fallback (zero extra deps)

Subcommands (all support --json; exit 0=PASS, 2=REVIEW/BLOCKED, 3=ENV_ERROR):
  diagnose    Read-only drift/FPS/cut diagnosis; proposes piecewise segments on ΔBIC >= 10
  sync        Execute lossless linear, manual, or verified piecewise retiming (.sup/.ass/.srt)
  audio-sync  Align against video audio (no reference subtitle needed) via alass/ffsubsync/VAD
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pgs_core import (
    DEFAULT_DIALOGUE_BOX,
    EXIT_BLOCKED,
    EXIT_ENV_ERROR,
    EXIT_OK,
    FastPgs,
    bottom_pixel_hash,
    calibrate_dialogue_box,
    compute_sup_ocr_cache_key,
    emit_agent_json,
    ensure_utf8_console,
    fail_agent,
    find_ffmpeg,
    find_ffprobe,
    find_rapidocr,
    fmt_tc,
    ocr_pgs_bottom_dialogues,
    partition_event_objs,
    recommend_media_tracks,
)

import numpy as np
from sync_core.anchors import Anchor, coverage as anchor_coverage, exact_text_matches, load_csv, normalize as norm_anchor_text, visible as visible_anchor_text
from sync_core.fitting import fit, metrics, propose_piecewise_segments
from sync_core.formats import read as read_sub_doc
from sync_core.media import discover_reference, inspect_video
from sync_core.pipeline import run as run_sync_pipeline
from sync_core.textio import sha_file
from sync_core.timeline import PiecewiseTimeline, SyncError, Timeline, rational
from sync_core.validation import ass_render, compatibility_container, decode_pgs


STANDARD_FPS_SCALES = [
    ("1", Fraction(1, 1)),
    ("1001/1000", Fraction(1001, 1000)),
    ("1000/1001", Fraction(1000, 1001)),
    ("25/24", Fraction(25, 24)),
    ("24/25", Fraction(24, 25)),
    ("1001/960", Fraction(1001, 960)),
    ("960/1001", Fraction(960, 1001)),
]


def find_alass(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and Path(explicit).is_file():
        return explicit
    for name in ("alass", "alass-cli"):
        found = shutil.which(name)
        if found:
            return found
    exe_names = ("alass.exe", "alass-cli.exe") if os.name == "nt" else ("alass", "alass-cli")
    dirs = [Path(sys.executable).parent, Path.home() / ".cargo/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    if os.name == "nt":
        up = os.environ.get("USERPROFILE", "")
        if up:
            dirs.append(Path(up) / "scoop/shims")
    for d in dirs:
        for nm in exe_names:
            p = d / nm
            if p.is_file():
                return str(p)
    return None


def find_ffsubsync(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("ffsubsync")
    if found:
        return found
    exe = "ffsubsync.exe" if os.name == "nt" else "ffsubsync"
    sib = Path(sys.executable).parent / exe
    if sib.is_file():
        return str(sib)
    return None


def _make_pipeline_ns(
    mode: str,
    subtitle: str,
    out_dir: str,
    video: Optional[str] = None,
    reference: Optional[str] = None,
    anchors: Optional[str] = None,
    track_id: Optional[int] = None,
    encoding: Optional[str] = None,
    reference_encoding: Optional[str] = None,
    source_fps: Optional[str] = None,
    target_fps: Optional[str] = None,
    standard_scale: Optional[List[str]] = None,
    scale: Optional[str] = None,
    offset_ms: Optional[str] = None,
    segment_review: Optional[str] = None,
    compat_container: bool = False,
    skip_video_hash: bool = True,
    skip_render: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        mode=mode,
        subtitle=subtitle,
        video=video,
        reference=reference,
        out_dir=out_dir,
        encoding=encoding,
        reference_encoding=reference_encoding,
        anchors=anchors,
        track_id=track_id,
        source_fps=source_fps,
        target_fps=target_fps,
        standard_scale=standard_scale or [],
        scale=scale,
        offset_ms=offset_ms,
        segment_review=segment_review,
        compat_container=compat_container,
        skip_video_hash=skip_video_hash,
        skip_render=skip_render,
    )


def _classify_diagnosis(res: dict) -> Tuple[str, List[str]]:
    status = res.get("status", "BLOCKED")
    reason = str(res.get("reason", ""))
    fit_info = res.get("fit") or {}
    if status == "PASS" and fit_info:
        sel = fit_info.get("selected", {})
        scale_f = float(Fraction(sel.get("scale", "1")))
        off_ms = float(sel.get("offset_ms", 0.0))
        if abs(off_ms) <= 40.0 and abs(scale_f - 1.0) <= 5e-5:
            return "ALIGNED", ["Subtitle is already aligned within <=40ms; no retiming required."]
        if abs(scale_f - 1.0) <= 5e-5:
            return "GLOBAL_SHIFT", [f"Run `sub_sync.py sync` to apply lossless global shift ({off_ms:+.1f} ms)."]
        return "LINEAR_FPS", [f"Run `sub_sync.py sync` to apply lossless affine retiming (scale={sel.get('scale')}, offset={off_ms:+.1f} ms)."]
    if fit_info.get("needs_review"):
        seg_all = fit_info.get("segment_all") or {}
        seg_in = fit_info.get("segment_inliers") or {}
        if seg_all.get("strong") or seg_in.get("strong"):
            return "PIECEWISE_CUTS", [
                "Strong mid-file split/cut jump detected (ΔBIC >= 10). Inspect `proposed_segments.json` against scenes/audio.",
                "After verifying boundaries & setting `verified: true`, apply via `sub_sync.py sync --segments proposed_segments.json`.",
            ]
        return "POOR_FIT_OR_MISMATCH", [
            "Linear RMSE > 250ms or <65% inliers — possible wrong cut/episode or mismatched track. Verify content before syncing."
        ]
    if "No reliable reference" in reason or "Reference track selection ambiguous" in reason:
        return "NO_REFERENCE", [
            "No unambiguous reference subtitle found. Supply `--reference <ref.srt>` OR run `sub_sync.py audio-sync --video <video> --subtitle <sub>`."
        ]
    if "No content-verified matches" in reason:
        return "NEEDS_VISUAL_ANCHORS", [
            "Inspect `candidates_*.png` + `context_*.png`, mark confirmed rows `verified=true` with `evidence` in `candidate_anchors.csv`, then re-run with `--anchors`."
        ]
    return status, [reason or "Inspect validation.json in out_dir."]


_CENTERLESS_LAYOUTS = {"mono", "stereo", "2.1", "quad", "4.0"}


def _probe_audio_streams(video: Path) -> List[dict]:
    try:
        r = subprocess.run(
            [find_ffprobe(), "-v", "error", "-show_streams", "-of", "json", str(video)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
        info = json.loads(r.stdout)
        a_streams = []
        for s in info.get("streams", []):
            if s.get("codec_type") == "audio":
                tags = s.get("tags", {})
                disp = s.get("disposition", {})
                a_streams.append({
                    "index": s["index"], "codec": s.get("codec_name", ""),
                    "ch": int(s.get("channels") or 2),
                    "layout": str(s.get("channel_layout") or "").lower(),
                    "lang": tags.get("language", ""),
                    "title": tags.get("title", ""), "default": bool(disp.get("default")),
                    "visual_impaired": bool(disp.get("visual_impaired")),
                })
        return a_streams
    except Exception:
        return []


def _auto_audio_ordinal(video: Path) -> Tuple[int, str, int, str]:
    """Return (0-based audio ordinal, lang, channels, channel_layout) preferring the original non-commentary audio stream."""
    a_streams = _probe_audio_streams(video)
    if a_streams:
        rec = recommend_media_tracks([], a_streams, [])
        idx = int(rec["recommended_audio_index"])
        a = a_streams[idx] if 0 <= idx < len(a_streams) else a_streams[0]
        return idx, str(rec.get("source_audio_lang") or "und"), int(a.get("ch") or 2), str(a.get("layout") or "")
    return 0, "und", 2, ""


def _audio_filter_candidates(ch: int, layout: str) -> List[str]:
    """Only attempt FC center-channel extraction when ch >= 3 and layout actually includes a center channel."""
    if ch >= 3 and (layout not in _CENTERLESS_LAYOUTS):
        return ["pan=mono|c0=FC,highpass=f=300,lowpass=f=3400", "highpass=f=300,lowpass=f=3400"]
    return ["highpass=f=300,lowpass=f=3400"]


def _quick_onset_crosscheck(video: Path, anchors: List[Anchor], max_samples: int = 8) -> Optional[dict]:
    """Cross-check small global shifts against center-channel speech onset to distinguish true drift
    from reference-subtitle pre-roll (e.g., Disney+/Netflix SRT leading speech by ~120-200ms).
    """
    if not anchors or not video.is_file():
        return None
    ffmpeg_bin = find_ffmpeg(need_libass=False)
    audio_idx, audio_lang, audio_ch, audio_layout = _auto_audio_ordinal(video)
    af_cands = _audio_filter_candidates(audio_ch, audio_layout)
    idxs = np.linspace(0, len(anchors) - 1, min(max_samples, len(anchors)), dtype=int)
    sr = 16000
    s_diffs: List[float] = []
    r_diffs: List[float] = []
    samples = []
    used_af_last = af_cands[-1]
    for i in idxs:
        a = anchors[int(i)]
        st = float(a.source)
        rt = float(a.target)
        t0 = max(0.0, st - 2.0)
        try:
            wav = None
            for af in af_cands:
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-v", "error", "-ss", f"{t0:.3f}", "-t", "4.5",
                        "-i", str(video), "-map", f"0:a:{audio_idx}",
                        "-af", af,
                        "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
                    ],
                    capture_output=True, timeout=15,
                )
                if proc.returncode == 0 and len(proc.stdout) >= 1280:
                    w_try = np.frombuffer(proc.stdout, dtype=np.float32)
                    if len(w_try) >= 320 and float(np.max(np.abs(w_try))) > 1e-4:
                        wav = w_try
                        used_af_last = af
                        break
            if wav is None:
                continue
            hop = 160
            n_fr = len(wav) // hop
            rms = np.sqrt(np.mean(wav[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
            i0 = max(0, int((st - 0.6 - t0) * 100))
            i1 = min(n_fr, int((st + 1.2 - t0) * 100))
            seg = rms[i0:i1]
            if len(seg) < 5:
                continue
            noise = float(np.percentile(rms, 15))
            peak = float(np.max(seg))
            thr = max(noise * 3.0, noise + 0.12 * (peak - noise))
            above = np.flatnonzero(seg >= thr)
            if not len(above):
                continue
            onset_t = t0 + (i0 + int(above[0])) * 0.01
            sd = round((st - onset_t) * 1000.0, 1)
            rd = round((rt - onset_t) * 1000.0, 1)
            s_diffs.append(sd)
            r_diffs.append(rd)
            samples.append({"tc": fmt_tc(st), "sup_minus_onset_ms": sd, "ref_minus_onset_ms": rd})
        except Exception:
            continue
    if len(s_diffs) < 4:
        return None
    med_s = round(float(np.median(s_diffs)), 1)
    med_r = round(float(np.median(r_diffs)), 1)
    ref_preroll = (abs(med_s) <= 60.0 and abs(med_r) >= 90.0 and abs(med_s) < abs(med_r) * 0.5)
    return {
        "audio_index": audio_idx,
        "audio_lang": audio_lang,
        "audio_channels": audio_ch,
        "used_af": used_af_last,
        "samples_checked": len(s_diffs),
        "median_sup_minus_onset_ms": med_s,
        "median_ref_minus_onset_ms": med_r,
        "ref_preroll_detected": ref_preroll,
        "samples": samples,
    }


def _ocr_auto_anchors_for_sup(
    sup_path: Path,
    ref_path: Optional[Path],
    out_dir: Path,
    ref_encoding: Optional[str] = None,
    max_samples: int = 120,
    min_conf: float = 0.55,
) -> Tuple[Optional[Path], dict]:
    """0-token RapidOCR auto-anchor matcher for PGS (.sup) vs text reference (.srt/.ass/.ssa).
    Samples up to `max_samples` distributed bottom dialogues (~4-8s locally, cached into
    shared ocr_cache.json), matches unique normalized text monotonically against the reference
    subtitle, and writes `ocr_auto_anchors.csv` compatible with `sync_core.anchors.load_csv()`.
    Note: Exact unique normalized text match + strict monotonic LIS already rejects OCR noise,
    so `min_conf` checks `ocr_avg_conf` rather than `ocr_min_conf` (short CJK lines often score
    0.65-0.80 even when the English subline is 100% character-exact).
    """
    info: dict = {"attempted": False, "used": False}
    if sup_path.suffix.lower() != ".sup" or ref_path is None or not ref_path.is_file():
        return None, info
    if ref_path.suffix.lower() == ".sup":
        info["reason"] = "reference_is_sup"
        return None, info
    if not find_rapidocr():
        info["reason"] = "rapidocr_not_installed"
        return None, info

    info["attempted"] = True
    try:
        src_doc = read_sub_doc(sup_path)
        ref_doc = read_sub_doc(ref_path, ref_encoding)
        if not src_doc.events or not ref_doc.events:
            info["reason"] = "empty_events"
            return None, info

        src_by_set = {ev.meta.get("set_id"): ev for ev in src_doc.events if ev.meta.get("set_id") is not None}
        src_by_ticks = {int(round(float(ev.start) * 90000.0)): ev for ev in src_doc.events}

        pgs = FastPgs(sup_path)
        ch = pgs.canvas[1]
        cal = calibrate_dialogue_box(pgs)
        box_cfg = {k: cal[k] for k in DEFAULT_DIALOGUE_BOX.keys() if k in cal}

        merged: List[dict] = []
        for ev in pgs.events:
            st = ev["start"] / 90000.0
            en = (ev["end"] if ev["end"] is not None else ev["start"]) / 90000.0
            bot_objs, _ = partition_event_objs(ev, box_cfg, canvas_h=ch)
            if not bot_objs:
                continue
            ph = bottom_pixel_hash(bot_objs, ev["pal"])
            if merged and merged[-1]["pix_hash"] == ph and (st - merged[-1]["end"]) <= 0.15:
                merged[-1]["end"] = max(merged[-1]["end"], en)
            else:
                merged.append({
                    "dlg_id": len(merged) + 1,
                    "first_ev_id": ev["id"],
                    "set_id": ev.get("set_id"),
                    "start_tick": ev["start"],
                    "start": st,
                    "end": en,
                    "pix_hash": ph,
                    "bot_objs": bot_objs,
                    "pal": ev["pal"],
                })

        if len(merged) < 6:
            info["reason"] = f"too_few_bottom_dialogues({len(merged)})"
            return None, info

        dur_est = max(e.end or e.start for e in ref_doc.events)
        req_min = max(6, min(40, int(float(dur_est) / 120 + 0.999)))
        target_samples = max(max_samples, req_min * 3)
        if len(merged) <= target_samples:
            sampled = merged
        else:
            edge_k = min(6, len(merged))
            idx_set = set(range(edge_k)) | set(range(len(merged) - edge_k, len(merged)))
            idx_set |= set(int(i) for i in np.linspace(0, len(merged) - 1, target_samples))
            sampled = [merged[i] for i in sorted(idx_set)]

        cache_key = compute_sup_ocr_cache_key(sup_path, box_cfg)
        cache_p = out_dir.parent / "ocr_cache.json"
        ocr_map = ocr_pgs_bottom_dialogues(sampled, cache_path=cache_p, cache_key=cache_key)

        # Build unique normalized lookup over reference text events
        min_key_len = 8 if len(ref_doc.events) >= 30 else 6
        ref_norm_map: Dict[str, List[Tuple[int, object]]] = defaultdict(list)
        for r_idx, rev in enumerate(ref_doc.events):
            if rev.kind.lower() in ("comment", "image"):
                continue
            k_full = norm_anchor_text(visible_anchor_text(rev))
            if len(k_full) >= min_key_len:
                ref_norm_map[k_full].append((r_idx, rev))

        # Match sampled SUP OCR text (preferring secondary EN line, then ZH, then combined)
        s_key_counts: Dict[str, int] = defaultdict(int)
        cand_raw: List[Tuple[int, dict, object, str, str, float]] = []
        for s_i, d in enumerate(sampled):
            om = ocr_map.get(d["dlg_id"])
            if not om:
                continue
            avg_c = float(om.get("ocr_avg_conf", om.get("ocr_min_conf", 0.0)))
            if avg_c < min_conf:
                continue
            src_ev = src_by_set.get(d["set_id"]) or src_by_ticks.get(d["start_tick"])
            if src_ev is None:
                continue
            matched_pair = None
            for txt_cand in (om.get("ocr_en", ""), om.get("ocr_zh", ""), om.get("ocr_text", "")):
                nk = norm_anchor_text(txt_cand)
                if len(nk) < min_key_len:
                    continue
                hits = ref_norm_map.get(nk)
                if hits and len(hits) == 1:
                    matched_pair = (nk, txt_cand, hits[0])
                    break
            if matched_pair is not None:
                nk, txt_raw, (r_idx, rev) = matched_pair
                s_key_counts[nk] += 1
                cand_raw.append((s_i, d, src_ev, nk, txt_raw, avg_c, r_idx, rev))  # type: ignore[arg-type]

        # Keep only keys unique in sampled SUP too, then take monotone LIS on reference index
        uniq_cands = [c for c in cand_raw if s_key_counts[c[3]] == 1]
        tails: List[int] = []
        tail_idx: List[int] = []
        prev: List[int] = []
        for i, c in enumerate(uniq_cands):
            r_idx = c[6]  # type: ignore[index]
            k = bisect.bisect_left(tails, r_idx)
            prev.append(tail_idx[k - 1] if k else -1)
            if k == len(tails):
                tails.append(r_idx)
                tail_idx.append(i)
            else:
                tails[k] = r_idx
                tail_idx[k] = i
        chain = []
        cur = tail_idx[-1] if tail_idx else -1
        while cur != -1:
            chain.append(uniq_cands[cur])
            cur = prev[cur]
        chain.reverse()

        anchors_obj: List[Anchor] = []
        for idx_a, c in enumerate(chain, 1):
            _, _, src_ev, _, txt_raw, conf, _, rev = c  # type: ignore[misc]
            anchors_obj.append(Anchor(
                str(idx_a), src_ev.start, rev.start, src_ev.id, rev.id,
                f"RapidOCR exact normalized match (conf={conf:.2f}): {txt_raw[:140]}",
            ))

        dur_est = max(e.end or e.start for e in ref_doc.events)
        last_ref = max(e.start for e in ref_doc.events)
        cov = anchor_coverage(anchors_obj, dur_est, last_ref)
        info.update({
            "sampled_dialogues": len(sampled),
            "exact_matches": len(anchors_obj),
            "coverage_sufficient": bool(cov.get("sufficient")),
            "coverage_reason": cov.get("reason", ""),
        })
        if not cov.get("sufficient"):
            return None, info

        src_sha = sha_file(sup_path)
        ref_sha = sha_file(ref_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_p = out_dir / "ocr_auto_anchors.csv"
        cols = [
            "id", "type", "source_event_id", "reference_event_id",
            "source_seconds", "target_seconds", "confidence", "verified",
            "evidence", "source_sha256", "reference_sha256",
        ]
        with csv_p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for a in anchors_obj:
                w.writerow({
                    "id": a.id,
                    "type": "dialogue",
                    "source_event_id": a.source_id,
                    "reference_event_id": a.reference_id,
                    "source_seconds": str(a.source),
                    "target_seconds": str(a.target),
                    "confidence": "high",
                    "verified": "true",
                    "evidence": a.evidence,
                    "source_sha256": src_sha,
                    "reference_sha256": ref_sha,
                })
        info["used"] = True
        info["anchors_csv"] = str(csv_p.resolve())
        return csv_p, info
    except Exception as exc:
        info["error"] = str(exc)[:300]
        return None, info


# ------------------ Subcommand: diagnose ------------------
def cmd_diagnose(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_anchors = args.anchors
    ocr_anchor_info: dict = {"attempted": False, "used": False}
    if not eff_anchors and not getattr(args, "no_ocr_anchors", False) and args.reference:
        auto_csv, ocr_anchor_info = _ocr_auto_anchors_for_sup(
            Path(args.subtitle).resolve(),
            Path(args.reference).resolve(),
            out_dir,
            ref_encoding=args.reference_encoding,
        )
        if auto_csv is not None:
            eff_anchors = str(auto_csv)

    ns = _make_pipeline_ns(
        mode="analyze",
        subtitle=args.subtitle,
        out_dir=str(out_dir),
        video=args.video,
        reference=args.reference,
        anchors=eff_anchors,
        track_id=args.track_id,
        encoding=args.encoding,
        reference_encoding=args.reference_encoding,
        source_fps=args.source_fps,
        target_fps=args.target_fps,
        skip_video_hash=True,
    )
    res = run_sync_pipeline(ns)
    cls, next_actions = _classify_diagnosis(res)

    fit_info = res.get("fit") or {}
    onset_check = None
    sel_info = fit_info.get("selected") or {}
    if (
        args.video
        and not getattr(args, "no_onset_check", False)
        and sel_info
        and abs(float(Fraction(sel_info.get("scale", "1"))) - 1.0) <= 5e-5
        and 40.0 < abs(float(sel_info.get("offset_ms", 0.0))) <= 350.0
        and cls in ("GLOBAL_SHIFT", "REVIEW")
    ):
        try:
            anc_csv = out_dir / "matched_anchors.csv"
            if anc_csv.is_file():
                ancs = load_csv(anc_csv)
                onset_check = _quick_onset_crosscheck(Path(args.video), ancs)
                if onset_check and onset_check.get("ref_preroll_detected"):
                    cls = "ALIGNED"
                    next_actions = [
                        f"Acoustic speech-onset cross-check confirms SUP is aligned (median SUP-onset={onset_check['median_sup_minus_onset_ms']:+.1f}ms vs REF-onset={onset_check['median_ref_minus_onset_ms']:+.1f}ms); reference track pre-rolls/lags speech. Keep original timestamps (no retiming needed)."
                    ]
        except Exception:
            pass

    proposed_path = None
    proposed_segments = []
    if cls == "PIECEWISE_CUTS":
        # Load matched anchors and compute candidate piecewise segments
        try:
            src_doc = read_sub_doc(Path(args.subtitle).resolve(), args.encoding)
            ref_p = res.get("reference")
            ref_doc = read_sub_doc(Path(ref_p), args.reference_encoding) if ref_p else None
            anc_csv = out_dir / "matched_anchors.csv"
            ancs = load_csv(anc_csv, src_doc, ref_doc) if anc_csv.is_file() else []
            if len(ancs) >= 8:
                proposed_segments = propose_piecewise_segments(ancs)
                if len(proposed_segments) >= 2:
                    proposed_path = out_dir / "proposed_segments.json"
                    doc_out = {
                        "source": str(Path(args.subtitle).resolve()),
                        "source_sha256": sha_file(args.subtitle),
                        "reference": ref_p,
                        "reference_sha256": sha_file(ref_p) if ref_p and Path(ref_p).is_file() else None,
                        "instructions": "Inspect each boundary against movie scenes/audio. Set `verified`: true on each segment (or top-level `all_verified`: true) after verification, then run `sub_sync.py sync --segments proposed_segments.json`.",
                        "all_verified": False,
                        "segments": proposed_segments,
                    }
                    proposed_path.write_text(json.dumps(doc_out, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            next_actions.append(f"Piecewise proposal note: {exc}")

    payload = {
        "status": "PASS" if cls in ("ALIGNED", "GLOBAL_SHIFT", "LINEAR_FPS") else "REVIEW",
        "classification": cls,
        "reason": "ALIGNED_REF_PREROLL" if (onset_check and onset_check.get("ref_preroll_detected")) else res.get("reason", ""),
        "source": str(Path(args.subtitle).resolve()),
        "reference": res.get("reference"),
        "format": res.get("format"),
        "timeline": res.get("timeline"),
        "selected_model": fit_info.get("selected_model"),
        "selected_metrics": fit_info.get("selected_metrics"),
        "ocr_auto_anchors": ocr_anchor_info,
        "acoustic_onset_check": onset_check,
        "coverage": res.get("coverage"),
        "segment_all": fit_info.get("segment_all"),
        "proposed_segments": proposed_segments,
        "artifacts": {
            "out_dir": str(out_dir),
            "validation_json": str((out_dir / "validation.json").resolve()),
            "proposed_segments_json": str(proposed_path.resolve()) if proposed_path else None,
            "candidate_anchors_csv": str((out_dir / "candidate_anchors.csv").resolve()) if (out_dir / "candidate_anchors.csv").is_file() else None,
        },
        "next_actions": next_actions,
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Sync diagnosis [{cls}] (status={payload['status']}): {payload['reason']}")
        if payload["timeline"]:
            print(f"  Timeline: {payload['timeline']}")
        if proposed_path:
            print(f"  Proposed {len(proposed_segments)} piecewise segments -> {proposed_path}")
        for act in next_actions:
            print(f"  -> {act}")
    sys.exit(EXIT_OK if payload["status"] == "PASS" else EXIT_BLOCKED)


# ------------------ Piecewise lossless executor ------------------
def _apply_timeline_lossless(
    src_path: Path,
    out_path: Path,
    timeline: Timeline | PiecewiseTimeline,
    work_dir: Path,
    encoding: Optional[str] = None,
    compat_container: bool = False,
    skip_render: bool = False,
) -> dict:
    if src_path.resolve() == out_path.resolve():
        raise SyncError("Refusing to overwrite input subtitle; --out must differ from --subtitle.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    src_sha = sha_file(src_path)
    src_doc = read_sub_doc(src_path, encoding)
    data, plan = src_doc.plan(timeline)
    out_path.write_bytes(data)
    actual = read_sub_doc(out_path, encoding)
    val = src_doc.verify(actual, timeline, plan)
    val["source_sha256"] = src_sha
    val["candidate_sha256"] = sha_file(out_path)
    if actual.format == "sup":
        val["full_pgs_decode"] = decode_pgs(actual, work_dir / "tool_validation")
        if compat_container:
            val["optional_internal_matroska"] = compatibility_container(actual, work_dir / "internal_compatibility")
    elif actual.format in ("ass", "ssa") and not skip_render:
        val["libass_representative_frames"] = ass_render(src_doc, actual, timeline, work_dir / "render_validation")
    if sha_file(src_path) != src_sha:
        raise SyncError("Original source file changed during retiming!")
    return {
        "out_subtitle": str(out_path.resolve()),
        "format": actual.format,
        "timeline": timeline.json(),
        "validation": val,
    }


# ------------------ Subcommand: sync ------------------
def cmd_sync(args: argparse.Namespace) -> None:
    src_p = Path(args.subtitle).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Path A: Verified piecewise segment retiming
    if args.segments:
        seg_doc = json.loads(Path(args.segments).read_text(encoding="utf-8-sig"))
        segs = seg_doc["segments"] if isinstance(seg_doc, dict) else seg_doc
        if isinstance(seg_doc, dict):
            if seg_doc.get("source_sha256") and seg_doc["source_sha256"].lower() != sha_file(src_p).lower():
                fail_agent(
                    args.json, "SEGMENTS_HASH_MISMATCH",
                    "segments.json source_sha256 does not match current subtitle bytes.",
                    exit_code=EXIT_BLOCKED,
                )
            all_ver = bool(seg_doc.get("all_verified", False))
        else:
            all_ver = False
        unverified = [s for s in segs if not (all_ver or s.get("verified") is True)]
        if unverified and not args.force_unverified_segments:
            fail_agent(
                args.json, "UNVERIFIED_SEGMENTS",
                f"{len(unverified)} piecewise segment(s) are not marked verified=true.",
                details={"unverified_segments": unverified},
                next_actions=["Verify cut boundaries against movie/audio and set `verified: true` (or `all_verified: true`) in segments.json."],
                exit_code=EXIT_BLOCKED,
            )
        try:
            pw = PiecewiseTimeline(segs)
            out_p = Path(args.out).resolve() if args.out else (out_dir / f"{src_p.stem}.Synced{src_p.suffix}")
            res = _apply_timeline_lossless(
                src_p, out_p, pw, out_dir / "piecewise_val",
                encoding=args.encoding,
                compat_container=args.compat_container,
                skip_render=args.skip_render,
            )
            payload = {"status": "PASS", "mode": "piecewise", **res}
            if args.json:
                emit_agent_json(payload)
            else:
                print(f"Piecewise lossless sync PASS ({len(pw.segments)} segments) -> {out_p}")
            sys.exit(EXIT_OK)
        except SyncError as exc:
            fail_agent(args.json, "PIECEWISE_SYNC_FAILED", str(exc), exit_code=EXIT_BLOCKED)

    # Path B: Standard linear/FPS auto or manual retime via sync_core.pipeline
    mode = "retime" if (args.scale is not None or args.offset_ms is not None) else "auto"
    eff_anchors = args.anchors
    if mode == "auto" and not eff_anchors and not getattr(args, "no_ocr_anchors", False) and args.reference:
        auto_csv, _ = _ocr_auto_anchors_for_sup(
            src_p, Path(args.reference).resolve(), out_dir, ref_encoding=args.reference_encoding
        )
        if auto_csv is not None:
            eff_anchors = str(auto_csv)
    ns = _make_pipeline_ns(
        mode=mode,
        subtitle=str(src_p),
        out_dir=str(out_dir),
        video=args.video,
        reference=args.reference,
        anchors=eff_anchors,
        track_id=args.track_id,
        encoding=args.encoding,
        reference_encoding=args.reference_encoding,
        source_fps=args.source_fps,
        target_fps=args.target_fps,
        scale=args.scale if args.scale is not None else ("1" if mode == "retime" else None),
        offset_ms=args.offset_ms if args.offset_ms is not None else ("0" if mode == "retime" else None),
        segment_review=args.segment_review,
        compat_container=args.compat_container,
        skip_video_hash=args.skip_video_hash,
        skip_render=args.skip_render,
    )
    res = run_sync_pipeline(ns)
    cand = res.get("candidate")
    final_out = cand
    if res.get("status") == "PASS" and cand and args.out:
        out_p = Path(args.out).resolve()
        if out_p == src_p:
            fail_agent(args.json, "OVERWRITE_BLOCKED", "--out cannot equal --subtitle.", exit_code=EXIT_BLOCKED)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand, out_p)
        final_out = str(out_p)

    payload = {
        "status": res.get("status", "BLOCKED"),
        "mode": mode,
        "reason": res.get("reason", ""),
        "out_subtitle": final_out,
        "timeline": res.get("timeline"),
        "statistics": res.get("statistics"),
        "artifacts": {
            "out_dir": str(out_dir),
            "validation_json": str((out_dir / "validation.json").resolve()),
        },
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Sync [{mode}] status={payload['status']}: {payload['reason']}")
        if final_out:
            print(f"  Output -> {final_out}")
    sys.exit(EXIT_OK if payload["status"] == "PASS" else EXIT_BLOCKED)


# ------------------ Audio-sync helpers (alass / ffsubsync / pure-Python VAD) ------------------
def _sec_to_srt_tc(sec: float) -> str:
    ms_tot = max(0, int(round(sec * 1000.0)))
    h = ms_tot // 3600000
    m = (ms_tot % 3600000) // 60000
    s = (ms_tot % 60000) // 1000
    ms = ms_tot % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_surrogate_srt(doc, srt_path: Path) -> List[Tuple[str, Fraction, Fraction]]:
    rows = []
    lines = []
    for idx, ev in enumerate(doc.events, 1):
        st = ev.start
        en = ev.end if (ev.end is not None and ev.end > st) else (st + Fraction(2, 1))
        rows.append((ev.id, st, en))
        lines.append(f"{idx}\n{_sec_to_srt_tc(float(st))} --> {_sec_to_srt_tc(float(en))}\nE{ev.id}\n")
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return rows


def _fit_or_cluster_shifts(
    orig_times: List[Tuple[str, Fraction]],
    synced_times: List[Fraction],
) -> Tuple[Timeline | PiecewiseTimeline, dict]:
    """Convert per-cue synced timestamps (from ffsubsync/alass) into an exact lossless
    Timeline or PiecewiseTimeline so original SUP/ASS/SRT bytes & animations stay intact.
    """
    n = min(len(orig_times), len(synced_times))
    if n < 3:
        raise SyncError("Fewer than 3 matched cues returned by audio sync engine.")
    anchors = [
        Anchor(str(i + 1), orig_times[i][1], synced_times[i], orig_times[i][0], str(i + 1), "Audio/DP aligned cue")
        for i in range(n)
        if synced_times[i] >= 0
    ]
    # Check if shifts cluster cleanly into a single affine line
    xs = np.array([float(a.source) for a in anchors])
    ys = np.array([float(a.target) for a in anchors])
    deltas = ys - xs
    span_delta = float(np.percentile(deltas, 95) - np.percentile(deltas, 5))
    # Fit OLS line first
    xm, ym = xs.mean(), ys.mean()
    den = float(np.sum((xs - xm) ** 2))
    slope = float(np.sum((xs - xm) * (ys - ym)) / den) if den > 1e-6 else 1.0
    intercept = float(ym - slope * xm)
    res_ms = (xs * slope + intercept - ys) * 1000.0
    rmse_ms = float(np.sqrt(np.mean(res_ms ** 2)))
    max_res_ms = float(np.max(np.abs(res_ms)))

    if rmse_ms <= 25.0 and max_res_ms <= 80.0:
        # Snap near-1.0 slope to exact 1
        if abs(slope - 1.0) <= 5e-5 and span_delta * 1000.0 <= 40.0:
            off_s = Fraction(int(round(float(np.median(deltas)) * 1000)), 1000)
            tl = Timeline(Fraction(1, 1), off_s)
        else:
            # Check standard FPS ratios
            best_std = None
            for _, frac in STANDARD_FPS_SCALES:
                if abs(float(frac) - slope) <= 1.5e-4:
                    best_std = frac
                    break
            sc = best_std if best_std is not None else Fraction(slope).limit_denominator(100000)
            off_s = Fraction(int(round(float(np.median(ys - xs * float(sc))) * 1000)), 1000)
            tl = Timeline(sc, off_s)
        return tl, {"mode": "affine", "rmse_ms": round(rmse_ms, 2), "max_res_ms": round(max_res_ms, 2)}

    # Otherwise extract constant-offset piecewise clusters (common for alass multi-cut output)
    segs = []
    cur_start_idx = 0
    for i in range(1, len(anchors)):
        if abs(deltas[i] - deltas[i - 1]) > 0.15:  # >150ms jump
            chunk_d = float(np.median(deltas[cur_start_idx:i]))
            s0 = Fraction(0) if not segs else (anchors[cur_start_idx - 1].source + anchors[cur_start_idx].source) / 2
            s1 = (anchors[i - 1].source + anchors[i].source) / 2
            segs.append({
                "start_sec": str(s0), "end_sec": str(s1),
                "scale": "1", "offset_sec": str(Fraction(int(round(chunk_d * 1000)), 1000)),
                "note": f"audio/DP cluster ({i - cur_start_idx} cues)",
            })
            cur_start_idx = i
    chunk_d = float(np.median(deltas[cur_start_idx:]))
    s0 = Fraction(0) if not segs else (anchors[cur_start_idx - 1].source + anchors[cur_start_idx].source) / 2
    segs.append({
        "start_sec": str(s0), "end_sec": None,
        "scale": "1", "offset_sec": str(Fraction(int(round(chunk_d * 1000)), 1000)),
        "note": f"audio/DP cluster ({len(anchors) - cur_start_idx} cues)",
    })
    pw = PiecewiseTimeline(segs)
    return pw, {"mode": "piecewise", "segment_count": len(segs), "linear_rmse_ms": round(rmse_ms, 2)}


def _pure_python_vad_sync(video: Path, doc, audio_index: int = 0, max_shift_sec: float = 60.0) -> Tuple[Timeline, dict]:
    """Zero-extra-dependency fallback: extract 100Hz speech-band energy envelope via ffmpeg
    and run FFT cross-correlation across standard FPS ratios against subtitle activity mask.
    """
    ffmpeg_bin = find_ffmpeg(need_libass=False)
    a_streams = _probe_audio_streams(video)
    a_meta = a_streams[audio_index] if 0 <= audio_index < len(a_streams) else {}
    ch = int(a_meta.get("ch") or 2)
    layout = str(a_meta.get("layout") or "")
    af_cands = _audio_filter_candidates(ch, layout)

    # Try center channel only when ch >= 3 (with amplitude check); fall back to mono mix
    sr = 4000
    hop = 40  # 10ms frames -> 100 Hz
    wav = None
    used_af = af_cands[-1]
    for af in af_cands:
        r = subprocess.run(
            [
                ffmpeg_bin, "-v", "error", "-i", str(video),
                "-map", f"0:a:{audio_index}", "-af", af,
                "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
        )
        if r.returncode == 0 and len(r.stdout) >= sr * 4:
            w_try = np.frombuffer(r.stdout, dtype=np.float32)
            if len(w_try) >= sr and float(np.max(np.abs(w_try))) > 1e-4:
                wav = w_try
                used_af = af
                break
    if wav is None:
        raise SyncError("Failed to extract non-silent audio stream for VAD cross-correlation.")
    n_fr = len(wav) // hop
    rms = np.sqrt(np.mean(wav[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
    thr = max(float(np.percentile(rms, 65)), float(np.percentile(rms, 20)) * 2.5)
    audio_act = (rms >= thr).astype(np.float32)
    audio_act -= float(audio_act.mean())

    max_t = max(float(e.end or e.start) for e in doc.events)
    max_lag = int(round(max_shift_sec * 100))

    best = None
    for label, sc_frac in STANDARD_FPS_SCALES:
        sc = float(sc_frac)
        n_sub = max(n_fr, int(round(max_t * sc * 100)) + 200)
        sub_act = np.zeros(n_sub, dtype=np.float32)
        for ev in doc.events:
            i0 = max(0, int(round(float(ev.start) * sc * 100)))
            en_s = float(ev.end) if (ev.end is not None and ev.end > ev.start) else (float(ev.start) + 2.0)
            i1 = min(n_sub, int(round(en_s * sc * 100)))
            if i1 > i0:
                sub_act[i0:i1] = 1.0
        sub_act -= float(sub_act.mean())

        n_fft = 1 << int(np.ceil(np.log2(max(2, len(audio_act) + len(sub_act)))))
        eff_max_lag = min(max_lag, max(1, min(len(audio_act), len(sub_act)) - 1), (n_fft // 2) - 1)
        cc = np.fft.irfft(np.fft.rfft(audio_act, n_fft) * np.conj(np.fft.rfft(sub_act, n_fft)), n_fft)
        # Positive lag k => audio_act[t + k] aligns with sub_act[t] => target = source * sc + k/100
        pos_part = cc[: eff_max_lag + 1]
        neg_part = cc[n_fft - eff_max_lag :]
        search = np.concatenate([neg_part, pos_part])
        lags = np.arange(-eff_max_lag, eff_max_lag + 1)
        idx = int(np.argmax(search))
        peak = float(search[idx])
        mu = float(np.mean(search))
        sd = float(np.std(search)) + 1e-9
        z = (peak - mu) / sd
        lag_sec = lags[idx] / 100.0
        if best is None or z > best["z_score"]:
            best = {"scale_label": label, "scale_frac": sc_frac, "offset_sec": lag_sec, "z_score": round(z, 2)}

    assert best is not None
    tl = Timeline(best["scale_frac"], Fraction(int(round(best["offset_sec"] * 1000)), 1000))
    return tl, {
        "backend": "vad_fft",
        "audio_channels": ch,
        "used_af": used_af,
        "z_score": best["z_score"],
        "scale": best["scale_label"],
        "offset_ms": round(best["offset_sec"] * 1000.0, 1),
    }


# ------------------ Subcommand: audio-sync ------------------
def cmd_audio_sync(args: argparse.Namespace) -> None:
    src_p = Path(args.subtitle).resolve()
    vid_p = Path(args.video).resolve() if args.video else None
    ref_p = Path(args.reference).resolve() if args.reference else None
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out).resolve() if args.out else (work_dir / f"{src_p.stem}.AudioSynced{src_p.suffix}")

    if not vid_p and not ref_p:
        fail_agent(args.json, "MISSING_TARGET", "Provide --video (or --reference for alass).", exit_code=EXIT_BLOCKED)

    alass_bin = find_alass(args.alass)
    ffs_bin = find_ffsubsync(args.ffsubsync)

    backend = args.backend
    if backend == "auto":
        if ref_p and alass_bin:
            backend = "alass"
        elif alass_bin and args.prefer_splits:
            backend = "alass"
        elif ffs_bin and vid_p:
            backend = "ffsubsync"
        elif alass_bin and vid_p:
            backend = "alass"
        else:
            backend = "vad"

    src_doc = read_sub_doc(src_p, args.encoding)
    orig_times = [(e.id, e.start) for e in src_doc.events]
    timeline: Timeline | PiecewiseTimeline
    meta: dict = {"backend": backend}

    try:
        if backend == "alass":
            if not alass_bin:
                fail_agent(args.json, "MISSING_ALASS", "`alass` not found on PATH.", exit_code=EXIT_ENV_ERROR)
            target = str(ref_p if ref_p else vid_p)
            surr_in = work_dir / "surrogate_in.srt"
            surr_out = work_dir / "surrogate_out.srt"
            _write_surrogate_srt(src_doc, surr_in)
            cmd = [alass_bin, target, str(surr_in), str(surr_out), "--split-penalty", str(args.split_penalty)]
            if args.no_splits:
                cmd.append("--no-splits")
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0 or not surr_out.is_file():
                raise SyncError(f"alass failed (rc={r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
            synced_doc = read_sub_doc(surr_out)
            timeline, fit_meta = _fit_or_cluster_shifts(orig_times, [e.start for e in synced_doc.events])
            meta.update(fit_meta)

        elif backend == "ffsubsync":
            if not ffs_bin:
                fail_agent(args.json, "MISSING_FFSUBSYNC", "`ffsubsync` not found (install via `pip install ffsubsync`).", exit_code=EXIT_ENV_ERROR)
            if not vid_p:
                fail_agent(args.json, "MISSING_VIDEO", "`ffsubsync` requires --video.", exit_code=EXIT_BLOCKED)
            surr_in = work_dir / "surrogate_in.srt"
            surr_out = work_dir / "surrogate_out.srt"
            _write_surrogate_srt(src_doc, surr_in)
            eff_max_off = float(args.max_offset_sec)
            try:
                v_dur = float(inspect_video(vid_p, work_dir / "vprobe").get("format", {}).get("duration", 0) or 0)
                if v_dur > 10.0:
                    eff_max_off = min(eff_max_off, max(5.0, v_dur * 0.4))
            except Exception:
                pass
            cmd = [ffs_bin, str(vid_p), "-i", str(surr_in), "-o", str(surr_out), "--vad", args.vad_engine]
            if args.gss:
                cmd.append("--gss")
            if eff_max_off > 0:
                cmd += ["--max-offset-seconds", f"{eff_max_off:.2f}"]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            combined_log = (r.stderr or "") + "\n" + (r.stdout or "")
            meta["ffsubsync_log_tail"] = [ln.strip() for ln in combined_log.splitlines() if ln.strip()][-6:]
            if r.returncode != 0 or not surr_out.is_file():
                raise SyncError(f"ffsubsync failed (rc={r.returncode}): {combined_log[-600:]}")
            if surr_out.stat().st_size == 0:
                raise SyncError("ffsubsync produced an empty output (alignment diverged or dropped all cues under negative shift).")
            synced_doc = read_sub_doc(surr_out)
            if len(synced_doc.events) < max(3, int(len(orig_times) * 0.7)):
                raise SyncError(f"ffsubsync dropped too many cues ({len(synced_doc.events)}/{len(orig_times)}); refusing blind sync.")
            # Match surviving cues back by their surrogate E<id> tag so dropped leading cues don't misalign indices!
            orig_by_id = {eid: st for eid, st in orig_times}
            matched_orig: List[Tuple[str, Fraction]] = []
            matched_sync: List[Fraction] = []
            for sev in synced_doc.events:
                tag = sev.text.strip()
                eid = tag[1:] if tag.startswith("E") else ""
                if eid in orig_by_id:
                    matched_orig.append((eid, orig_by_id[eid]))
                    matched_sync.append(sev.start)
            timeline, fit_meta = _fit_or_cluster_shifts(matched_orig, matched_sync)
            meta.update(fit_meta)

        else:  # pure-Python VAD FFT fallback
            if not vid_p:
                fail_agent(args.json, "MISSING_VIDEO", "VAD fallback requires --video.", exit_code=EXIT_BLOCKED)
            timeline, vad_meta = _pure_python_vad_sync(vid_p, src_doc, audio_index=args.audio_index, max_shift_sec=args.max_offset_sec)
            meta.update(vad_meta)
            if vad_meta["z_score"] < args.min_vad_zscore and not args.dry_run:
                fail_agent(
                    args.json, "LOW_CONFIDENCE_VAD",
                    f"Pure-Python VAD correlation Z-score={vad_meta['z_score']} < {args.min_vad_zscore}; refusing blind sync.",
                    details=vad_meta,
                    next_actions=["Install `ffsubsync` or `alass`, or supply an official `--reference` track."],
                    exit_code=EXIT_BLOCKED,
                )

        if args.dry_run:
            payload = {"status": "PASS", "dry_run": True, "timeline": timeline.json(), "meta": meta}
        else:
            applied = _apply_timeline_lossless(
                src_p, out_p, timeline, work_dir / "lossless_val",
                encoding=args.encoding,
                compat_container=args.compat_container,
                skip_render=args.skip_render,
            )
            payload = {"status": "PASS", "dry_run": False, "meta": meta, **applied}

        if args.json:
            emit_agent_json(payload)
        else:
            print(f"Audio-sync [{backend}] PASS -> {payload.get('out_subtitle', '(dry-run)')}")
            print(f"  Timeline: {payload['timeline']} | Meta: {meta}")
        sys.exit(EXIT_OK)
    except SyncError as exc:
        fail_agent(args.json, "AUDIO_SYNC_FAILED", str(exc), details=meta, exit_code=EXIT_BLOCKED)


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Agent-Native subtitle timeline sync CLI (SUP/ASS/SRT + piecewise + audio VAD)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("diagnose", help="Read-only timeline drift/FPS/split-cut diagnosis")
    p1.add_argument("--subtitle", required=True)
    p1.add_argument("--video")
    p1.add_argument("--reference")
    p1.add_argument("--anchors")
    p1.add_argument("--track-id", type=int)
    p1.add_argument("--encoding")
    p1.add_argument("--reference-encoding")
    p1.add_argument("--source-fps")
    p1.add_argument("--target-fps")
    p1.add_argument("--no-onset-check", action="store_true", help="Skip automatic acoustic onset check on small (<350ms) shifts")
    p1.add_argument("--no-ocr-anchors", action="store_true", help="Disable 0-token RapidOCR auto-anchor matching on PGS .sup vs text reference")
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--json", action="store_true")
    p1.set_defaults(func=cmd_diagnose)

    p2 = sub.add_parser("sync", help="Lossless linear, manual, or verified piecewise retiming (.sup/.ass/.srt)")
    p2.add_argument("--subtitle", required=True)
    p2.add_argument("--out", help="Optional explicit destination path")
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--video")
    p2.add_argument("--reference")
    p2.add_argument("--anchors")
    p2.add_argument("--no-ocr-anchors", action="store_true", help="Disable 0-token RapidOCR auto-anchor matching on PGS .sup vs text reference")
    p2.add_argument("--track-id", type=int)
    p2.add_argument("--encoding")
    p2.add_argument("--reference-encoding")
    p2.add_argument("--source-fps")
    p2.add_argument("--target-fps")
    p2.add_argument("--scale")
    p2.add_argument("--offset-ms")
    p2.add_argument("--segments", help="Path to verified piecewise segments.json")
    p2.add_argument("--force-unverified-segments", action="store_true")
    p2.add_argument("--segment-review")
    p2.add_argument("--compat-container", action="store_true")
    p2.add_argument("--skip-video-hash", action="store_true", default=True)
    p2.add_argument("--skip-render", action="store_true")
    p2.add_argument("--json", action="store_true")
    p2.set_defaults(func=cmd_sync)

    p3 = sub.add_parser("audio-sync", help="Align subtitle to video audio (no reference needed) via alass/ffsubsync/VAD")
    p3.add_argument("--subtitle", required=True)
    p3.add_argument("--video")
    p3.add_argument("--reference", help="Optional reference subtitle for alass DP multi-cut mode")
    p3.add_argument("--out", help="Destination synced subtitle path")
    p3.add_argument("--work-dir", required=True)
    p3.add_argument("--encoding")
    p3.add_argument("--backend", choices=["auto", "alass", "ffsubsync", "vad"], default="auto")
    p3.add_argument("--alass", help="Explicit alass binary path")
    p3.add_argument("--ffsubsync", help="Explicit ffsubsync binary path")
    p3.add_argument("--vad-engine", default="webrtc", help="ffsubsync VAD backend (webrtc|auditok|silero, default webrtc)")
    p3.add_argument("--gss", action="store_true", help="Enable ffsubsync golden-section FPS drift search")
    p3.add_argument("--split-penalty", type=int, default=7, help="alass split penalty (default 7)")
    p3.add_argument("--no-splits", action="store_true", help="Disable splits in alass")
    p3.add_argument("--prefer-splits", action="store_true", help="Prefer alass over ffsubsync in auto mode")
    p3.add_argument("--audio-index", type=int, default=0)
    p3.add_argument("--max-offset-sec", type=float, default=60.0)
    p3.add_argument("--min-vad-zscore", type=float, default=4.0)
    p3.add_argument("--compat-container", action="store_true")
    p3.add_argument("--skip-render", action="store_true")
    p3.add_argument("--dry-run", action="store_true")
    p3.add_argument("--json", action="store_true")
    p3.set_defaults(func=cmd_audio_sync)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
