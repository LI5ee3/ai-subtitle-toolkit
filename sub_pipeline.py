"""sub_pipeline.py — Pure-Python macro-orchestrator collapsing ~18 sequential Agent turns into 4-5 turns.

Runs zero-decision mechanical stages in a single deterministic CLI call while preserving 100% of
every underlying gate (read-only sources, RapidOCR auto-anchors, 0-token pre-scan, flagged-only FX check,
tiered audio --strict-audio, 5-gate validation, and FX 0-pixel diff):

  prepare   Stage 0 (env -> probe -> extract-sup/ref/forced -> sub_sync diagnose/+sync)
            + S1/T1 (sheets / ass_unify --export-batches)
            + S2 (pgs_fx_check --render-mode flagged + auto split-mixed if flattened mixed frames found)
            Writes `<scratch>/pipeline_state.json` and emits ONE compact JSON summary + exact `next_actions`.

  finalize  Zero-glue end-to-end delivery from `<scratch>/pipeline_state.json`:
            - Path A (SUP): build-plan -> check-plan --strict-audio -> build --validate -> fx diff -> SHA-256
            - Path B (ASS/SRT): build-plan -> ass_unify --plan --strict-audio --verify [-> sub_to_sup --validate] -> SHA-256
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pgs_core import (
    EXIT_BLOCKED,
    EXIT_ENV_ERROR,
    emit_agent_json,
    ensure_utf8_console,
    fail_agent,
    resolve_target_rgb,
    rgb_to_hex,
    sha256_file,
    win_long_path,
)

TOOLKIT_DIR = Path(__file__).resolve().parent


def _run_tool(script: str, args: List[str]) -> Tuple[int, dict, str]:
    """Invoke a sibling toolkit script with `python -B` (zero __pycache__) and parse JSON stdout."""
    cmd = [sys.executable, "-B", str(TOOLKIT_DIR / script)] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    raw_out = p.stdout.strip()
    data: dict = {}
    if raw_out:
        try:
            data = json.loads(raw_out)
        except json.JSONDecodeError:
            # Handle rare multi-line prefix before final JSON object
            idx = raw_out.find("{")
            if idx >= 0:
                try:
                    data = json.loads(raw_out[idx:])
                except Exception:
                    data = {"raw_stdout": raw_out[:1200]}
            else:
                data = {"raw_stdout": raw_out[:1200]}
    return p.returncode, data, p.stderr.strip()


def _fps_str_from_probe(v_streams: List[dict]) -> str:
    if not v_streams:
        return "23.976"
    v0 = v_streams[0]
    for key in ("avg_fps", "r_fps"):
        val = str(v0.get(key) or "").strip()
        if val and val != "0/0":
            return val
    return "23.976"


# ------------------ Subcommand: prepare ------------------
def cmd_prepare(args: argparse.Namespace) -> None:
    t0 = time.time()
    scratch = Path(args.scratch).resolve()
    video_p = Path(args.video).resolve() if args.video else None
    sub_p = Path(args.sub).resolve() if args.sub else None

    if not sub_p and not (video_p and args.sup_stream is not None):
        fail_agent(
            args.json, "MISSING_INPUT",
            "Provide `--sub <subtitle>` (and/or `--video <video> --sup-stream <idx>`).",
            exit_code=EXIT_BLOCKED,
        )

    # Read-only source guard: never write scratch inside source video/sub directory
    for src_check in (video_p, sub_p):
        if src_check is not None:
            src_dir = src_check.parent.resolve()
            if scratch == src_dir or src_dir in scratch.parents:
                fail_agent(
                    args.json, "READONLY_SOURCE_VIOLATION",
                    f"Refusing to place `--scratch` ({scratch}) inside read-only source directory ({src_dir}).",
                    exit_code=EXIT_BLOCKED,
                )
    scratch.mkdir(parents=True, exist_ok=True)

    # 1. Environment check
    rc_env, env_res, env_err = _run_tool("pgs_audit.py", ["env", "--json"])
    if rc_env != 0:
        fail_agent(
            args.json,
            env_res.get("error_code") or "ENV_ERROR",
            env_res.get("message") or f"Environment check failed: {env_err[:400]}",
            details=env_res,
            next_actions=env_res.get("next_actions") or ["Install ffmpeg with libass support."],
            exit_code=EXIT_ENV_ERROR,
        )

    # 2. Video probe + automatic reference / forced / embedded-sup extraction
    probe_summary: Optional[dict] = None
    source_audio_lang = args.source_audio_lang or "und"
    video_fps = args.fps or "23.976"
    ref_p = Path(args.ref).resolve() if args.ref else None
    forced_p = Path(args.forced_ref).resolve() if args.forced_ref else None
    sec_ref_p = Path(args.secondary_ref).resolve() if args.secondary_ref else None
    extracted_notes: List[str] = []

    if video_p is not None:
        probe_out_json = scratch / "probe.json"
        rc_pr, pr_res, pr_err = _run_tool("pgs_audit.py", ["probe", str(video_p), "--out-json", str(probe_out_json), "--json"])
        if rc_pr != 0 or not pr_res.get("files"):
            fail_agent(args.json, "PROBE_FAILED", f"Failed to probe video: {pr_err[:400]}", details=pr_res, exit_code=EXIT_BLOCKED)
        f0 = pr_res["files"][0]
        recs = f0.get("recommendations") or {}
        if source_audio_lang == "und" and recs.get("source_audio_lang"):
            source_audio_lang = str(recs["source_audio_lang"])
        if not args.fps:
            video_fps = _fps_str_from_probe(f0.get("video") or [])
        probe_summary = {
            "duration_sec": f0.get("duration_sec"),
            "fps": video_fps,
            "is_hdr": bool(f0.get("is_hdr", False)),
            "hdr_reason": f0.get("hdr_reason"),
            "source_audio_lang": source_audio_lang,
            "recommended_audio_index": recs.get("recommended_audio_index"),
            "recommended_ref_stream": recs.get("recommended_ref_stream"),
            "forced_streams_count": len(recs.get("forced_streams") or []),
            "probe_json": str(probe_out_json),
        }

        if sub_p is None and args.sup_stream is not None:
            sub_p = scratch / "orig.sup"
            rc_es, es_res, es_err = _run_tool("pgs_audit.py", [
                "extract-sup", str(video_p), "--stream", str(args.sup_stream), "--out", str(sub_p), "--json",
            ])
            if rc_es != 0:
                fail_agent(args.json, "EXTRACT_SUP_FAILED", f"extract-sup failed: {es_err[:400]}", details=es_res, exit_code=EXIT_BLOCKED)
            extracted_notes.append(f"sup:stream#{args.sup_stream}({es_res.get('backend')})")

        want_ref = (ref_p is None and not args.no_auto_ref and recs.get("recommended_ref_stream") is not None)
        want_forced = (forced_p is None and not args.no_auto_ref and bool(recs.get("forced_streams")))
        if want_ref:
            r_raw = recs["recommended_ref_stream"]
            ref_idx = int(r_raw["index"] if isinstance(r_raw, dict) else r_raw)
            cand_ref = scratch / "ref.srt"
            er_cmd = ["extract-ref", str(video_p), "--stream", str(ref_idx), "--out", str(cand_ref), "--json"]
            cand_forced = scratch / "forced.srt"
            f_idx = None
            if want_forced:
                f_pick = recs["forced_streams"][0]
                f_idx = f_pick["index"] if isinstance(f_pick, dict) else int(f_pick)
                er_cmd += ["--extra-stream", str(f_idx), "--extra-out", str(cand_forced)]
            rc_er, er_res, _ = _run_tool("pgs_audit.py", er_cmd)
            if rc_er == 0 and cand_ref.is_file():
                ref_p = cand_ref
                extracted_notes.append(f"ref:stream#{ref_idx}({er_res.get('ref_origin')})")
            extra_f = er_res.get("extra") if isinstance(er_res, dict) else None
            if want_forced and extra_f and cand_forced.is_file() and int(extra_f.get("cues", 0)) > 0:
                forced_p = cand_forced
                extracted_notes.append(f"forced:stream#{f_idx}({extra_f.get('cues')}cues,single_pass)")
                want_forced = False

        if want_forced:
            fs_list = recs["forced_streams"]
            f_pick = fs_list[0]
            f_idx = f_pick["index"] if isinstance(f_pick, dict) else int(f_pick)
            cand_forced = scratch / "forced.srt"
            rc_ef, ef_res, _ = _run_tool("pgs_audit.py", [
                "extract-ref", str(video_p), "--stream", str(f_idx), "--out", str(cand_forced), "--json",
            ])
            if rc_ef == 0 and cand_forced.is_file() and int(ef_res.get("cues", 0)) > 0:
                forced_p = cand_forced
                extracted_notes.append(f"forced:stream#{f_idx}({ef_res.get('cues')}cues)")

    assert sub_p is not None
    ext = sub_p.suffix.lower()
    if ext not in (".sup", ".ass", ".ssa", ".srt"):
        fail_agent(args.json, "UNSUPPORTED_FORMAT", f"Unsupported subtitle extension: {ext}", exit_code=EXIT_BLOCKED)
    path_type = "path_a_sup" if ext == ".sup" else "path_b_text"

    # 3. Timeline sync diagnosis + automatic lossless sync when unambiguous (GLOBAL_SHIFT / LINEAR_FPS)
    active_sub = sub_p
    sync_summary: dict = {"skipped": bool(args.skip_sync), "classification": "SKIPPED" if args.skip_sync else None}
    state_path = scratch / "pipeline_state.json"

    def _save_state(extra: Optional[dict] = None) -> dict:
        st = {
            "version": 1,
            "path_type": path_type,
            "review_mode": args.review_mode,
            "video": str(video_p) if video_p else None,
            "in_sub": str(sub_p),
            "active_sub": str(active_sub),
            "build_in_sup": str(active_sub) if path_type == "path_a_sup" else None,
            "ref": str(ref_p) if ref_p else None,
            "forced_ref": str(forced_p) if forced_p else None,
            "secondary_ref": str(sec_ref_p) if sec_ref_p else None,
            "glossary": str(Path(args.glossary).resolve()) if args.glossary else None,
            "source_audio_lang": source_audio_lang,
            "fps": video_fps,
            "scratch": str(scratch),
            "sync": sync_summary,
            "probe": probe_summary,
        }
        if extra:
            st.update(extra)
        state_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        return st

    if not args.skip_sync:
        if ref_p is not None:
            diag_dir = scratch / "sync_diag"
            diag_args = ["diagnose", "--subtitle", str(sub_p), "--reference", str(ref_p), "--out-dir", str(diag_dir), "--json"]
            if video_p is not None:
                diag_args += ["--video", str(video_p)]
            rc_dg, dg_res, dg_err = _run_tool("sub_sync.py", diag_args)
            cls = str(dg_res.get("classification") or "UNKNOWN")
            sync_summary = {
                "classification": cls,
                "reason": dg_res.get("reason", ""),
                "timeline": dg_res.get("timeline"),
                "ocr_auto_anchors": dg_res.get("ocr_auto_anchors"),
                "acoustic_onset_check": dg_res.get("acoustic_onset_check"),
                "diag_dir": str(diag_dir),
            }
            if cls == "ALIGNED":
                sync_summary["action_taken"] = "kept_original"
            elif cls in ("GLOBAL_SHIFT", "LINEAR_FPS"):
                synced_out = scratch / f"synced{ext}"
                sync_dir = scratch / "sync_run"
                # Clean stale scratch sync artifacts so re-running `prepare` in the same scratch dir is idempotent
                if sync_dir.exists():
                    shutil.rmtree(sync_dir)
                if synced_out.exists():
                    synced_out.unlink()
                s_args = [
                    "sync", "--subtitle", str(sub_p), "--reference", str(ref_p),
                    "--out", str(synced_out), "--out-dir", str(sync_dir), "--json",
                ]
                if video_p is not None:
                    s_args += ["--video", str(video_p)]
                ocr_anc = (dg_res.get("ocr_auto_anchors") or {}).get("anchors_csv")
                if ocr_anc and Path(ocr_anc).is_file():
                    s_args += ["--anchors", ocr_anc]
                rc_sy, sy_res, sy_err = _run_tool("sub_sync.py", s_args)
                if rc_sy != 0 or not synced_out.is_file():
                    _save_state({"status": "SYNC_FAILED"})
                    err_detail = sy_res.get("reason") or sy_res.get("message") or sy_err[:400]
                    fail_agent(
                        args.json, "AUTO_SYNC_FAILED",
                        f"Automatic lossless sync failed ({cls}): {err_detail}",
                        details={"diagnose": sync_summary, "sync": sy_res, "pipeline_state": str(state_path)},
                        exit_code=EXIT_BLOCKED,
                    )
                active_sub = synced_out
                sync_summary["action_taken"] = "auto_synced_lossless"
                sync_summary["synced_sub"] = str(synced_out)
            else:
                _save_state({"status": "SYNC_REVIEW_REQUIRED"})
                fail_agent(
                    args.json, "SYNC_REVIEW_REQUIRED",
                    f"Timeline sync requires manual review (`{cls}`): {dg_res.get('reason', '')}",
                    details={
                        "classification": cls,
                        "sync": sync_summary,
                        "artifacts": dg_res.get("artifacts"),
                        "pipeline_state": str(state_path),
                    },
                    next_actions=(dg_res.get("next_actions") or []) + [
                        f"After resolving sync, re-run `sub_pipeline.py prepare --sub <synced_sub> --skip-sync ...`."
                    ],
                    exit_code=EXIT_BLOCKED,
                )
        elif video_p is not None and not args.allow_no_ref:
            _save_state({"status": "NO_REFERENCE_SYNC_NEEDED"})
            fail_agent(
                args.json, "NO_REFERENCE_SYNC_NEEDED",
                "Video has no extractable reference subtitle track for automatic sync diagnosis.",
                details={"probe": probe_summary, "pipeline_state": str(state_path)},
                next_actions=[
                    f"Run `python sub_sync.py audio-sync --subtitle \"{sub_p}\" --video \"{video_p}\" --out \"{scratch / ('synced' + ext)}\" --work-dir \"{scratch / 'audio_sync'}\" --gss --json` first.",
                    "Or re-run `sub_pipeline.py prepare --allow-no-ref` if subtitle timing is already verified.",
                ],
                exit_code=EXIT_BLOCKED,
            )

    # 4. Path-specific audit & batch export (+ FX check & auto split-mixed on Path A)
    next_actions: List[str] = []
    warnings: List[str] = []
    extra_state: Dict[str, Any] = {}

    if path_type == "path_a_sup":
        audit_dir = scratch / "audit"
        sh_args = [
            "sheets", str(active_sub),
            "--review-mode", args.review_mode,
            "--batch-lines", str(args.batch_lines),
            "--spot-samples", str(args.spot_samples),
            "--out-dir", str(audit_dir),
            "--json",
        ]
        if ref_p is not None:
            sh_args += ["--ref", str(ref_p)]
        if forced_p is not None:
            sh_args += ["--forced-ref", str(forced_p)]
        if sec_ref_p is not None:
            sh_args += ["--secondary-ref", str(sec_ref_p)]
        if video_p is not None:
            sh_args += ["--video", str(video_p)]
        if args.glossary:
            sh_args += ["--glossary", str(Path(args.glossary).resolve())]
        if args.spot_vision:
            sh_args.append("--spot-vision")
        if args.no_skip_trivial:
            sh_args.append("--no-skip-trivial")
        if args.no_autofix:
            sh_args.append("--no-autofix")

        rc_sh, sh_res, sh_err = _run_tool("pgs_audit.py", sh_args)
        if rc_sh != 0:
            fail_agent(args.json, "SHEETS_FAILED", f"pgs_audit sheets failed: {sh_err[:400]}", details=sh_res, exit_code=EXIT_BLOCKED)

        build_in_sup = active_sub
        presplit_info = None
        if int(sh_res.get("flattened_mixed_count") or 0) > 0:
            presplit_out = scratch / "orig_presplit.sup"
            rc_sp, sp_res, sp_err = _run_tool("pgs_fx_check.py", [
                "split-mixed", "--in", str(active_sub), "--out", str(presplit_out), "--json",
            ])
            if rc_sp == 0 and presplit_out.is_file():
                build_in_sup = presplit_out
                presplit_info = {"out_sup": str(presplit_out), "split_ds": sp_res.get("split_ds", 0)}
            else:
                warnings.append(f"split-mixed failed ({sp_err[:200]}); inspect flattened_mixed_sample.")

        fx_summary = None
        if video_p is not None and not args.skip_fx_check and int(sh_res.get("nonbot_clusters") or 0) > 0:
            fx_dir = scratch / "fx_check"
            rc_fx, fx_res, _ = _run_tool("pgs_fx_check.py", [
                "check", str(video_p), str(build_in_sup),
                "--render-mode", "flagged", "--ok-samples", "2",
                "--per-page", "4", "--workers", "4",
                "--out-dir", str(fx_dir), "--json",
            ])
            if rc_fx == 0:
                fx_summary = {
                    "status": fx_res.get("status"),
                    "total_fx_clusters": fx_res.get("total_fx_clusters"),
                    "flagged_clusters_count": fx_res.get("flagged_clusters_count"),
                    "deduped_flagged_clusters": fx_res.get("deduped_flagged_clusters"),
                    "soft_jitter_clusters_count": fx_res.get("soft_jitter_clusters_count"),
                    "align_pages": fx_res.get("align_pages"),
                    "edge_pages": fx_res.get("edge_pages"),
                    "report_path": fx_res.get("report_path"),
                }

        color_cls = (sh_res.get("color_range_diagnosis") or {}).get("classification")
        if color_cls == "HDR_PQ_LIKELY":
            warnings.append("HDR_PQ_LIKELY palette detected! STOP and confirm PQ nit warning before choosing recolor_mode.")

        font_match_season = bool((sh_res.get("font_diagnostics") or {}).get("matches_season_baseline"))
        art = sh_res.get("artifacts") or {}
        extra_state = {
            "status": "READY_FOR_REVIEW",
            "build_in_sup": str(build_in_sup),
            "audit_dir": str(audit_dir),
            "review_batches": art.get("review_batches"),
            "suggested_strip_regions": art.get("suggested_strip_regions"),
            "font_specimen": art.get("font_specimen"),
            "font_specimen_matches_season_baseline": font_match_season,
            "presplit": presplit_info,
            "fx_check": fx_summary,
            "color_range": color_cls,
        }
        font_step_hint = (
            "font_specimen matches confirmed season baseline (skip re-reading)"
            if font_match_season
            else "inspect `font_specimen.png`"
        )
        if args.review_mode == "review":
            next_actions = [
                f"Dispatch 1 `flash` subagent per TSV batch ({len(art.get('tsv_batches') or [])} batch(es)): {art.get('tsv_batches')}",
                f"Run `python pgs_audit.py merge-batches --manifest \"{art.get('review_batches')}\" --out \"{scratch / 'merged_findings.json'}\" --disputed-out \"{scratch / 'disputed_clips.json'}\" --json`",
                f"Run `python pgs_audit.py proof-sheet \"{active_sub}\" --merged \"{scratch / 'merged_findings.json'}\" --audit-dir \"{audit_dir}\" --out-dir \"{scratch / 'proof'}\" --json` and inspect proof PNGs ({font_step_hint})",
                f"If `disputed_clips.json` is non-empty, verify clips via `pgs_audit.py clip --from-json \"{scratch / 'disputed_clips.json'}\" --proof-json \"{scratch / 'proof' / 'proof_decisions.json'}\"`; then run `python sub_pipeline.py finalize --state \"{state_path}\" --out <FINAL.sup> --json`",
            ]
        elif args.review_mode == "spot":
            spot_targets = art.get("tsv_batches") or art.get("spot_pages")
            next_actions = [
                f"Inspect spot sample directly in main context (0 subagents): {spot_targets}",
                f"Write `B01_output.json` (`status:'done'`), run `merge-batches`, then `sub_pipeline.py finalize --state \"{state_path}\" --out <FINAL.sup> --json`",
            ]
        else:
            next_actions = [
                f"Inspect any `nonbot_pages` ({font_step_hint}), then run `python sub_pipeline.py finalize --state \"{state_path}\" --out <FINAL.sup> --json`"
            ]

        audit_compact = {
            "review_mode": sh_res.get("review_mode"),
            "ocr_performed": sh_res.get("ocr_performed"),
            "merged_bottom_dialogues": sh_res.get("merged_bottom_dialogues"),
            "color_range": color_cls,
            "prescan_counts": sh_res.get("prescan_counts"),
            "nonbot_ad_summary": sh_res.get("nonbot_ad_summary"),
            "tsv_batches": art.get("tsv_batches"),
            "spot_pages": art.get("spot_pages"),
            "nonbot_pages": art.get("nonbot_pages"),
            "font_specimen": art.get("font_specimen"),
            "font_specimen_matches_season_baseline": font_match_season,
            "suggested_strip_regions": art.get("suggested_strip_regions"),
            "review_batches": art.get("review_batches"),
        }
    else:
        audit_dir = scratch / "text_audit"
        strip_ads_flag = bool(args.strip_ads)
        detect_split_flag = bool(args.detect_split_bilingual)

        def _run_ass_export(ds_flag: bool) -> Tuple[int, dict, str]:
            a_args = [
                "--in", str(active_sub),
                "--export-batches", str(audit_dir),
                "--review-mode", "review" if args.review_mode == "style-only" else ("full" if args.review_mode == "full-vision" else args.review_mode),
                "--source-audio-lang", source_audio_lang,
                "--batch-lines", str(args.batch_lines),
                "--spot-samples", str(args.spot_samples),
                "--json",
            ]
            if strip_ads_flag:
                a_args.append("--strip-ads")
            if ds_flag:
                a_args.append("--detect-split-bilingual")
            if ref_p is not None:
                a_args += ["--ref", str(ref_p)]
            if forced_p is not None:
                a_args += ["--forced-ref", str(forced_p)]
            if sec_ref_p is not None:
                a_args += ["--secondary-ref", str(sec_ref_p)]
            if args.glossary:
                a_args += ["--glossary", str(Path(args.glossary).resolve())]
            if args.no_skip_trivial:
                a_args.append("--no-skip-trivial")
            if args.no_autofix:
                a_args.append("--no-autofix")
            return _run_tool("ass_unify.py", a_args)

        rc_au, au_res, au_err = _run_ass_export(detect_split_flag)
        if rc_au != 0:
            fail_agent(args.json, "ASS_EXPORT_FAILED", f"ass_unify --export-batches failed: {au_err[:400]}", details=au_res, exit_code=EXIT_BLOCKED)

        # Auto-enable --detect-split-bilingual if split Chinese+English events are detected (zero extra turn!)
        if (
            not detect_split_flag
            and not args.no_auto_bilingual
            and any(w.get("code") == "SPLIT_BILINGUAL_DETECTED" for w in (au_res.get("warnings") or []))
        ):
            detect_split_flag = True
            rc_au, au_res, au_err = _run_ass_export(True)
            if rc_au != 0:
                fail_agent(args.json, "ASS_EXPORT_FAILED", f"ass_unify bilingual re-export failed: {au_err[:400]}", details=au_res, exit_code=EXIT_BLOCKED)

        tb = au_res.get("text_batches") or {}
        extra_state = {
            "status": "READY_FOR_REVIEW",
            "audit_dir": str(audit_dir),
            "review_batches": tb.get("review_batches"),
            "ass_flags": {
                "strip_ads": strip_ads_flag,
                "detect_split_bilingual": detect_split_flag,
                "preserve_overlap_an8": bool(args.preserve_overlap_an8),
                "preserve_italics": bool(args.preserve_italics),
            },
            "semantic_tag_summary": au_res.get("semantic_tag_summary"),
        }
        fx_summary = None
        presplit_info = None
        if args.review_mode == "style-only":
            next_actions = [f"Run `python sub_pipeline.py finalize --state \"{state_path}\" --out <FINAL.ass|.sup> --json`"]
        elif args.review_mode == "spot":
            next_actions = [
                f"Inspect single spot TSV in main context (0 subagents): {tb.get('tsv_batches')}",
                f"Write `B01_output.json`, run `merge-batches`, then `python sub_pipeline.py finalize --state \"{state_path}\" --out <FINAL.ass|.sup> --json`",
            ]
        else:
            next_actions = [
                f"Dispatch 1 `flash` subagent per self-contained TSV batch ({tb.get('batches_count')} batch(es)): {tb.get('tsv_batches')}",
                f"Run `python pgs_audit.py merge-batches --manifest \"{tb.get('review_batches')}\" --out \"{scratch / 'merged_findings.json'}\" --disputed-out \"{scratch / 'disputed_clips.json'}\" --json`",
                f"If `disputed_clips.json` is non-empty, verify clips via `pgs_audit.py clip --from-json`; then run `python sub_pipeline.py finalize --state \"{state_path}\" --out <FINAL.ass|.sup> --json`",
            ]
        audit_compact = {
            "review_mode": tb.get("review_mode"),
            "total_rows": tb.get("total_rows"),
            "batches_count": tb.get("batches_count"),
            "prescan_counts": tb.get("prescan_counts"),
            "tsv_batches": tb.get("tsv_batches"),
            "review_batches": tb.get("review_batches"),
            "ass_flags": extra_state["ass_flags"],
            "semantic_tag_summary": au_res.get("semantic_tag_summary"),
        }

    _save_state(extra_state)
    payload = {
        "status": "REVIEW" if warnings else "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "path_type": path_type,
        "pipeline_state": str(state_path),
        "video_hdr": (
            {"is_hdr": bool(probe_summary.get("is_hdr")), "hdr_reason": probe_summary.get("hdr_reason")}
            if probe_summary else None
        ),
        "extracted": extracted_notes,
        "sync": sync_summary,
        "audit": audit_compact,
        "presplit": presplit_info,
        "fx_check": fx_summary,
        "warnings": warnings,
        "next_actions": next_actions,
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Pipeline prepare [{payload['status']}] ({payload['elapsed_sec']}s) -> {state_path}")
        for act in next_actions:
            print(f"  -> {act}")


# ------------------ Subcommand: finalize ------------------
def cmd_finalize(args: argparse.Namespace) -> None:
    t0 = time.time()
    state_p = Path(args.state).resolve()
    if not state_p.is_file():
        fail_agent(args.json, "MISSING_STATE", f"pipeline_state.json not found: {state_p}", exit_code=EXIT_BLOCKED)
    st = json.loads(state_p.read_text(encoding="utf-8-sig"))
    scratch = Path(st["scratch"]).resolve()
    out_p = Path(args.out).resolve()
    path_type = st["path_type"]
    active_sub = Path(st["active_sub"]).resolve()
    ref_p = Path(st["ref"]).resolve() if st.get("ref") and Path(st["ref"]).is_file() else None
    strict_audio = not bool(args.no_strict_audio)

    # Guard against overwriting read-only source subtitle
    if out_p == Path(st["in_sub"]).resolve() or out_p == active_sub:
        fail_agent(args.json, "OVERWRITE_BLOCKED", "Refusing to overwrite input subtitle; --out must be a new path.", exit_code=EXIT_BLOCKED)

    # Resolve merged_findings / proof_decisions / audio_dir / strip_regions / plan automatically
    plan_p = Path(args.plan).resolve() if args.plan else None
    merged_p = Path(args.merged).resolve() if args.merged else (scratch / "merged_findings.json" if (scratch / "merged_findings.json").is_file() else None)
    proof_p = Path(args.proof_json).resolve() if args.proof_json else (scratch / "proof" / "proof_decisions.json" if (scratch / "proof" / "proof_decisions.json").is_file() else None)
    audio_dir = Path(args.audio_dir).resolve() if args.audio_dir else (scratch / "clips" / "audio_batches_out" if (scratch / "clips" / "audio_batches_out").is_dir() else None)

    strip_regions_p: Optional[Path] = None
    if args.strip_regions:
        sr_val = args.strip_regions.strip().lower()
        if sr_val in ("none", "off", "false", "0"):
            strip_regions_p = None
        elif sr_val == "auto":
            cand_sr = Path(st["suggested_strip_regions"]) if st.get("suggested_strip_regions") else (scratch / "audit" / "suggested_strip_regions.json")
            if cand_sr.is_file():
                strip_regions_p = cand_sr
        else:
            strip_regions_p = Path(args.strip_regions).resolve()

    is_hdr_video = bool((st.get("probe") or {}).get("is_hdr", False))
    brightness_arg = str(args.brightness or "auto").strip()
    target_rgb_hex = rgb_to_hex(resolve_target_rgb(brightness_arg, is_hdr=is_hdr_video))

    build_plan_res = None
    if plan_p is None:
        if merged_p is None:
            # Synthesize zero-edit merged_findings.json cleanly (e.g. `style-only` mode)
            merged_p = scratch / "merged_findings_auto.json"
            cal_box = None
            asum = Path(st.get("audit_dir", "")) / "audit_summary.json"
            if asum.is_file():
                try:
                    cal_box = json.loads(asum.read_text(encoding="utf-8-sig")).get("calibrated_dialogue_box")
                except Exception:
                    cal_box = None
            merged_p.write_text(json.dumps({
                "review_mode": st.get("review_mode", "style-only"),
                "calibrated_dialogue_box": cal_box,
                "edits": [],
                "inserts": [],
            }, ensure_ascii=False, indent=2), encoding="utf-8")

        plan_p = scratch / "plan.json"
        bp_args = [
            "build-plan", "--merged", str(merged_p), "--out", str(plan_p),
            "--recolor-mode", args.recolor_mode,
            "--retypeset-mode", args.retypeset_mode,
            "--target-rgb", target_rgb_hex,
            "--json",
        ]
        if proof_p is not None:
            bp_args += ["--proof-json", str(proof_p)]
        if audio_dir is not None and any(audio_dir.glob("*.json")):
            bp_args += ["--audio-dir", str(audio_dir)]
        if strip_regions_p is not None:
            bp_args += ["--strip-regions", str(strip_regions_p)]
        if args.strip_event_ids:
            bp_args += ["--strip-event-ids", args.strip_event_ids]
        if args.retypeset_source:
            bp_args += ["--retypeset-source", str(Path(args.retypeset_source).resolve())]
        if args.retime_json:
            bp_args += ["--retime-json", str(Path(args.retime_json).resolve())]

        rc_bp, bp_res, bp_err = _run_tool("pgs_audit.py", bp_args)
        if rc_bp != 0:
            fail_agent(args.json, bp_res.get("error_code") or "BUILD_PLAN_FAILED", bp_res.get("message") or bp_err[:400], details=bp_res, exit_code=rc_bp)
        build_plan_res = bp_res
    else:
        plan_obj = json.loads(plan_p.read_text(encoding="utf-8-sig"))
        if brightness_arg.lower() != "auto":
            if plan_obj.get("target_rgb") != target_rgb_hex:
                plan_obj["target_rgb"] = target_rgb_hex
                plan_p = scratch / "plan_effective.json"
                plan_p.write_text(json.dumps(plan_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        elif plan_obj.get("target_rgb"):
            target_rgb_hex = rgb_to_hex(resolve_target_rgb(plan_obj["target_rgb"], is_hdr=is_hdr_video))
        elif is_hdr_video:
            plan_obj["target_rgb"] = target_rgb_hex
            plan_p = scratch / "plan_effective.json"
            plan_p.write_text(json.dumps(plan_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    if path_type == "path_a_sup":
        build_in_sup = Path(st.get("build_in_sup") or active_sub).resolve()

        # 1. Zero-render preflight check-plan
        cp_args = ["check-plan", "--in", str(build_in_sup), "--out", str(out_p), "--plan", str(plan_p), "--json"]
        if ref_p is not None:
            cp_args += ["--ref", str(ref_p)]
        if strict_audio:
            cp_args.append("--strict-audio")
        rc_cp, cp_res, cp_err = _run_tool("pgs_patch.py", cp_args)
        if rc_cp != 0:
            fail_agent(args.json, cp_res.get("error_code") or "CHECK_PLAN_FAILED", cp_res.get("message") or cp_err[:400], details=cp_res, exit_code=EXIT_BLOCKED)

        # 2. Lossless build + 5-gate validation
        bld_work = scratch / "build_run"
        b_args = [
            "build", "--in", str(build_in_sup), "--out", str(out_p),
            "--plan", str(plan_p), "--work-dir", str(bld_work),
            "--validate", "--json",
        ]
        if ref_p is not None:
            b_args += ["--ref", str(ref_p)]
        if strict_audio:
            b_args.append("--strict-audio")
        rc_b, b_res, b_err = _run_tool("pgs_patch.py", b_args)
        if rc_b != 0:
            fail_agent(args.json, b_res.get("error_code") or "BUILD_FAILED", b_res.get("message") or b_err[:400], details=b_res, exit_code=EXIT_BLOCKED)

        # 2b. If pre-split sup was used, also validate against raw active_sub
        raw_val_res = None
        if build_in_sup != active_sub:
            v_args = [
                "validate", "--in", str(active_sub), "--out", str(out_p),
                "--plan", str(plan_p), "--out-dir", str(scratch / "validate_vs_raw"), "--json",
            ]
            if ref_p is not None:
                v_args += ["--ref", str(ref_p)]
            rc_rv, raw_val_res, rv_err = _run_tool("pgs_patch.py", v_args)
            if rc_rv != 0:
                fail_agent(args.json, "RAW_VALIDATE_FAILED", f"Validation against raw SUP failed: {rv_err[:400]}", details=raw_val_res, exit_code=EXIT_BLOCKED)

        # 3. FX zero-regression diff
        rc_df, df_res, df_err = _run_tool("pgs_fx_check.py", [
            "diff", "--orig", str(active_sub), "--patched", str(out_p), "--plan", str(plan_p), "--json",
        ])
        if rc_df != 0:
            fail_agent(args.json, df_res.get("error_code") or "FX_DIFF_FAILED", df_res.get("message") or df_err[:400], details=df_res, exit_code=EXIT_BLOCKED)

        val_sec = b_res.get("validation") or {}
        g5_sheets = (val_sec.get("gate5_visual") or {}).get("sheets") or []
        payload = {
            "status": b_res.get("status", "PASS"),
            "elapsed_sec": round(time.time() - t0, 2),
            "path_type": path_type,
            "is_hdr": is_hdr_video,
            "target_rgb": target_rgb_hex,
            "deliverable": str(out_p),
            "size_bytes": Path(win_long_path(out_p)).stat().st_size,
            "sha256": sha256_file(out_p),
            "plan": str(plan_p),
            "build_plan": build_plan_res,
            "check_plan_status": cp_res.get("status"),
            "check_plan_warnings": cp_res.get("warnings") or [],
            "gates": {
                "gate1_errors": len((val_sec.get("gate1_structure") or {}).get("errors") or []),
                "gate2_mkvmerge": (val_sec.get("gate2_mkvmerge") or {}).get("status"),
                "gate3_ffprobe": (val_sec.get("gate3_ffprobe") or {}).get("status"),
                "gate4_regression": (val_sec.get("gate4_regression") or {}).get("status"),
                "gate4_max_drift_ms": (val_sec.get("gate4_regression") or {}).get("max_drift_ms"),
                "gate4_rgb_median": (val_sec.get("gate4_regression") or {}).get("fill_rgb_median"),
                "gate5_missing_targets": len((val_sec.get("gate5_visual") or {}).get("missing_targets") or []),
            },
            "fx_diff": {
                "status": df_res.get("status"),
                "pure_fx_checked": df_res.get("pure_fx_checked"),
                "pure_fx_pixel_diffs": df_res.get("pure_fx_pixel_diffs"),
                "mixed_fx_checked": df_res.get("mixed_fx_checked"),
                "mixed_fx_upper_pixel_diffs": df_res.get("mixed_fx_upper_pixel_diffs"),
            },
            "gate5_visual_sheets": g5_sheets,
            "player_acceptance": "PENDING",
            "next_actions": [
                f"Visually inspect ALL Gate-5 final-output sheets ({len(g5_sheets)} file(s)): {g5_sheets}",
                "Report technical PASS + SHA-256 + on-device player confirmation pending.",
            ],
        }
    else:
        want_sup = bool(args.to_sup) or out_p.suffix.lower() == ".sup"
        ass_out = (scratch / f"{out_p.stem}.ass") if want_sup else out_p
        ass_flags = st.get("ass_flags") or {}
        au_args = ["--in", str(active_sub), "--out", str(ass_out), "--plan", str(plan_p), "--target-rgb", target_rgb_hex, "--verify", "--json"]
        if ass_flags.get("strip_ads"):
            au_args.append("--strip-ads")
        if ass_flags.get("detect_split_bilingual"):
            au_args.append("--detect-split-bilingual")
        if ass_flags.get("preserve_overlap_an8"):
            au_args.append("--preserve-overlap-an8")
        if ass_flags.get("preserve_italics"):
            au_args.append("--preserve-italics")
        if strict_audio:
            au_args.append("--strict-audio")

        rc_au, au_res, au_err = _run_tool("ass_unify.py", au_args)
        if rc_au != 0:
            fail_agent(args.json, au_res.get("error_code") or "ASS_UNIFY_FAILED", au_res.get("message") or au_err[:400], details=au_res, exit_code=EXIT_BLOCKED)

        sup_res = None
        visual_sheets: List[str] = []
        if (au_res.get("libass_verify") or {}).get("sample_png"):
            visual_sheets.append(au_res["libass_verify"]["sample_png"])

        if want_sup:
            sup_work = scratch / "sup_compile"
            fps_use = args.fps or st.get("fps") or "23.976"
            rc_s2s, sup_res, s2s_err = _run_tool("sub_to_sup.py", [
                "--in", str(ass_out), "--out", str(out_p),
                "--work-dir", str(sup_work), "--fps", str(fps_use),
                "--backend", "auto", "--validate", "--json",
            ])
            if rc_s2s != 0:
                fail_agent(args.json, sup_res.get("error_code") or "SUB_TO_SUP_FAILED", sup_res.get("message") or s2s_err[:400], details=sup_res, exit_code=EXIT_BLOCKED)
            v_png = (sup_res.get("validation") or {}).get("gate5_sample_png") or ((sup_res.get("validation") or {}).get("gate5_visual") or {}).get("sample_png")
            if v_png:
                visual_sheets.append(v_png)

        payload = {
            "status": "PASS",
            "elapsed_sec": round(time.time() - t0, 2),
            "path_type": path_type,
            "is_hdr": is_hdr_video,
            "target_rgb": target_rgb_hex,
            "deliverable": str(out_p),
            "ass_intermediate": str(ass_out) if want_sup else None,
            "size_bytes": Path(win_long_path(out_p)).stat().st_size,
            "sha256": sha256_file(out_p),
            "plan": str(plan_p),
            "ass_stats": au_res.get("stats"),
            "libass_verify": au_res.get("libass_verify"),
            "sup_compile": (
                {
                    "status": sup_res.get("status"),
                    "backend": (sup_res.get("compile") or {}).get("backend"),
                    "validation_status": (sup_res.get("validation") or {}).get("overall") or (sup_res.get("validation") or {}).get("overall_technical_status"),
                }
                if sup_res else None
            ),
            "gate5_visual_sheets": visual_sheets,
            "player_acceptance": "PENDING",
            "next_actions": [
                f"Visually inspect final rendered sample(s): {visual_sheets}",
                "Report technical PASS + SHA-256 + on-device player confirmation pending.",
            ],
        }

    if args.json:
        emit_agent_json(payload)
    else:
        print(f"Pipeline finalize [{payload['status']}] ({payload['elapsed_sec']}s) -> {out_p} (SHA-256: {payload['sha256'][:16]}...)")


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Agent-native macro-orchestrator (prepare & finalize) collapsing ~18 turns to 4-5 turns")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare", help="Run Stage 0 + sync + audit/sheets + flagged FX check in ONE deterministic call")
    p1.add_argument("--video", help="Source video file (.mkv/.mp4/.m2ts)")
    p1.add_argument("--sub", help="Source external subtitle (.sup/.ass/.ssa/.srt)")
    p1.add_argument("--sup-stream", type=int, default=None, help="Extract embedded PGS stream index if --sub is omitted")
    p1.add_argument("--scratch", required=True, help="External scratch directory (must be outside read-only source folder)")
    p1.add_argument("--review-mode", choices=["review", "spot", "style-only", "full-vision"], default="review")
    p1.add_argument("--ref", help="Explicit official reference subtitle (.srt/.ass); auto-extracted if omitted")
    p1.add_argument("--forced-ref", help="Explicit Forced subtitle; auto-extracted if present")
    p1.add_argument("--secondary-ref", help="Optional secondary English reference (non-Latin works)")
    p1.add_argument("--no-auto-ref", action="store_true", help="Do not auto-extract reference/forced tracks from video")
    p1.add_argument("--glossary", help="Optional JSON glossary ({'SourceTerm': '大陆官译'})")
    p1.add_argument("--source-audio-lang", default="und", help="Override detected original audio language")
    p1.add_argument("--fps", help="Override detected video FPS (for ASS->SUP compilation)")
    p1.add_argument("--batch-lines", type=int, default=900, help="Lines per compact TSV batch (default 900 -> 1/episode, 1-2/film)")
    p1.add_argument("--spot-samples", type=int, default=40, help="Stratified spot samples in `spot` mode (default 40)")
    p1.add_argument("--spot-vision", action="store_true", help="Force PNG sheets in SUP `spot` mode instead of fast TSV")
    p1.add_argument("--strip-ads", action="store_true", help="Path B: strip fansub ad/credit lines")
    p1.add_argument("--detect-split-bilingual", action="store_true", help="Path B: merge split Chinese+English ASS events")
    p1.add_argument("--no-auto-bilingual", action="store_true", help="Path B: disable automatic split-bilingual re-export")
    p1.add_argument("--preserve-overlap-an8", action="store_true", help="Path B: preserve overlapping dual-speaker {\\an8}")
    p1.add_argument("--preserve-italics", action="store_true", help="Path B: preserve {\\i1} italics")
    p1.add_argument("--no-skip-trivial", action="store_true", help="Keep trivial Yes/No/Okay rows in review TSV")
    p1.add_argument("--no-autofix", action="store_true", help="Disable 0-token deterministic diacritic/HTML autofixes")
    p1.add_argument("--skip-sync", action="store_true", help="Skip Stage 0 timeline sync diagnosis")
    p1.add_argument("--allow-no-ref", action="store_true", help="Continue without blocking when video has no reference track")
    p1.add_argument("--skip-fx-check", action="store_true", help="Path A: skip pgs_fx_check.py check during prepare")
    p1.add_argument("--json", action="store_true", help="Emit compact machine-readable JSON to stdout")
    p1.set_defaults(func=cmd_prepare)

    p2 = sub.add_parser("finalize", help="Run build-plan -> check-plan -> build/unify -> 5-Gate validate -> FX diff -> SHA-256 in ONE call")
    p2.add_argument("--state", required=True, help="Path to `<scratch>/pipeline_state.json` from `prepare`")
    p2.add_argument("--out", required=True, help="Final deliverable path (.sup or .ass)")
    p2.add_argument("--plan", help="Optional pre-built plan.json (skips build-plan)")
    p2.add_argument("--merged", help="Path to merged_findings.json (auto-detected in scratch if omitted)")
    p2.add_argument("--proof-json", help="Path to proof_decisions.json (auto-detected in scratch/proof if omitted)")
    p2.add_argument("--audio-dir", help="Path to audio_batches_out/ (auto-detected in scratch/clips if omitted)")
    p2.add_argument("--strip-regions", help="Path to strip_regions JSON, 'auto' to use confirmed suggested_strip_regions.json, or 'none' for no stripping")
    p2.add_argument("--strip-event-ids", default="", help="Comma-separated event IDs to strip")
    p2.add_argument("--recolor-mode", choices=["spec_black", "neutral_only", "none"], default="spec_black")
    p2.add_argument("--brightness", default="auto", help="Subtitle fill brightness: 'auto' (HDR/DV -> #B6B2B2 Y=170, SDR -> #E8E4E4 Y=213), 'sdr', 'hdr', or '#RRGGBB'")
    p2.add_argument("--retypeset-mode", choices=["edits_only", "all_bottom_dialogue"], default="edits_only")
    p2.add_argument("--retypeset-source", help="Verified .srt/.ass source when retypeset-mode=all_bottom_dialogue")
    p2.add_argument("--retime-json", help="Optional retime JSON")
    p2.add_argument("--to-sup", action="store_true", help="Path B: compile unified ASS to Blu-ray .sup (auto-enabled if --out ends with .sup)")
    p2.add_argument("--fps", help="Override video FPS for sub_to_sup compilation")
    p2.add_argument("--no-strict-audio", action="store_true", help="Disable --strict-audio enforcement (NOT recommended)")
    p2.add_argument("--json", action="store_true", help="Emit compact machine-readable JSON to stdout")
    p2.set_defaults(func=cmd_finalize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
