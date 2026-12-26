"""pgs_fx_check.py — Universal non-dialogue FX/sign temporal & spatial offset auditor,
single-ODS mixed-frame splitter, and post-patch FX zero-regression verifier.

Zero movie/path hardcoding. Designed for any movie or TV episode with MKV/MP4 video + PGS/SUP.

Subcommands:
  check        Auto-discover all non-bottom FX/sign/HUD clusters in a .sup, detect true-PTS
               video scene cuts via `ffmpeg -copyts + showinfo` (immune to broken MKV keyframe
               indexes), export side-by-side raw vs overlaid spatial alignment sheets + START/MID/END
               progression strips, and flag single-ODS flattened mixed frames & edge-clipped FX.
  split-mixed  Losslessly split single-ODS flattened (top FX + bottom dialogue) frames across a
               verified zero-alpha horizontal gap into clean 2-ODS frames before `pgs_patch.py build`.
  diff         Verify 0 timing/bbox/pixel regression on all retained pure FX frames and upper FX
               regions of mixed frames between original .sup and patched .sup.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pgs_core import (
    DEFAULT_DIALOGUE_BOX,
    EXIT_BLOCKED,
    FastPgs,
    build_retime_timeline,
    calibrate_dialogue_box,
    decode_rle_grid,
    emit_agent_json,
    emit_clear_ds,
    emit_epoch_start_ds,
    encode_rle_grid,
    ensure_utf8_console,
    find_ffmpeg,
    find_transparent_gap,
    fmt_tc,
    is_top_bar_lyric_or_note,
    load_ui_font,
    matches_strip_region,
    obj_bbox,
    parse_pcs,
    parse_pds,
    parse_raw_display_sets,
    partition_event_objs,
    render_objs_rgba,
    strict_validate_sup,
)

import numpy as np
from PIL import Image, ImageDraw


def make_box_cfg(args: argparse.Namespace, pgs: Optional[FastPgs] = None) -> dict:
    explicit = any(getattr(args, k, None) is not None for k in ("y_min", "y2_min", "y2_max", "h_max"))
    if pgs is not None and not explicit and not getattr(args, "no_auto_box", False):
        cal = calibrate_dialogue_box(pgs)
        if cal.get("calibrated"):
            return cal
    cfg = dict(DEFAULT_DIALOGUE_BOX)
    cfg["y_min"] = args.y_min if getattr(args, "y_min", None) is not None else 930
    cfg["y2_min"] = args.y2_min if getattr(args, "y2_min", None) is not None else 1030
    cfg["y2_max"] = args.y2_max if getattr(args, "y2_max", None) is not None else 1080
    cfg["h_max"] = args.h_max if getattr(args, "h_max", None) is not None else 150
    cfg["y_split_1080"] = cfg["y_min"]
    return cfg


def classify_event_objs(ev: dict, box_cfg: dict, canvas_h: int) -> Tuple[list, list, list]:
    """Return (bot_objs, nonbot_objs, flattened_mixed_objs) for a FastPgs event (union-bbox aware)."""
    y_min_px = int(round(box_cfg["y_min"] * canvas_h / 1080.0))
    y2_min_px = int(round(box_cfg["y2_min"] * canvas_h / 1080.0))
    bot_objs, nonbot_objs = partition_event_objs(ev, box_cfg, canvas_h=canvas_h)
    flat_mixed = []
    for r, od in nonbot_objs:
        _, y, _, h = obj_bbox(r, od)
        if y < y_min_px and (y + h) >= y2_min_px:
            flat_mixed.append((r, od))
    return bot_objs, nonbot_objs, flat_mixed


def decode_true_pts_window(
    video: str | Path,
    t0: float,
    t1: float,
    scale_w: int,
    scale_h: int,
    pre_seek: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode video frames in [t0, t1] using `-copyts + showinfo` to obtain exact true stream PTS.
    Immune to Matroska 'keyframes not correctly marked!' seek drift.
    Returns (pts_array_sec, frames_uint8_rgb [N, H, W, 3]).
    """
    t_seek = max(0.0, t0 - pre_seek)
    t_to = t1 + 0.25
    ffmpeg_bin = find_ffmpeg(need_libass=False)
    cmd = [
        ffmpeg_bin, "-v", "info", "-copyts",
        "-ss", f"{t_seek:.3f}", "-i", str(video),
        "-to", f"{t_to:.3f}", "-an", "-sn",
        "-vf", f"scale={scale_w}:{scale_h},showinfo",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    stderr = proc.stderr.decode("utf-8", errors="replace")
    pts_list = [float(m.group(1)) for m in re.finditer(r"pts_time:([0-9.]+)", stderr)]
    fb = scale_w * scale_h * 3
    nf = min(len(pts_list), len(proc.stdout) // fb)
    if nf == 0:
        return np.array([], dtype=np.float64), np.zeros((0, scale_h, scale_w, 3), dtype=np.uint8)
    arr = np.frombuffer(proc.stdout[: nf * fb], dtype=np.uint8).reshape(nf, scale_h, scale_w, 3)
    pts = np.array(pts_list[:nf], dtype=np.float64)
    return pts, arr


def detect_cuts_near(
    video: str | Path,
    t_target: float,
    half_win: float = 1.2,
    cut_thresh: float = 10.0,
) -> List[dict]:
    """Detect scene cuts within [t_target - half_win, t_target + half_win] using true stream PTS."""
    pts, arr = decode_true_pts_window(video, t_target - half_win, t_target + half_win, 160, 90)
    if len(pts) < 3:
        return []
    diffs = np.mean(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)), axis=(1, 2, 3))
    cuts = []
    for i, d in enumerate(diffs.tolist()):
        pt = float(pts[i + 1])
        if abs(pt - t_target) <= half_win and d >= cut_thresh:
            cuts.append({
                "cut_pts": round(pt, 3),
                "diff": round(d, 1),
                "cut_minus_sup_ms": round((pt - t_target) * 1000.0, 1),
            })
    return cuts


def grab_exact_frame(
    video: str | Path,
    t_exact: float,
    out_w: int,
    out_h: int,
) -> Tuple[Optional[Image.Image], Optional[float]]:
    """Decode the single video frame whose true stream PTS is closest to t_exact."""
    pts, arr = decode_true_pts_window(video, max(0.0, t_exact - 0.15), t_exact + 0.15, out_w, out_h, pre_seek=2.5)
    if len(pts) == 0:
        return None, None
    idx = int(np.argmin(np.abs(pts - t_exact)))
    return Image.fromarray(arr[idx], mode="RGB"), float(pts[idx])


# ------------------ Subcommand: check ------------------
def cmd_check(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pgs = FastPgs(args.sup)
    cw, ch = pgs.canvas
    box_cfg = make_box_cfg(args, pgs=pgs)

    # 1. Discover all non-bottom FX clusters + flattened single-ODS mixed frames
    clusters: List[dict] = []
    flattened_mixed_events: List[dict] = []

    for ev in pgs.events:
        st = ev["start"] / 90000.0
        en = (ev["end"] if ev["end"] is not None else ev["start"]) / 90000.0
        _, nonbot_objs, flat_mixed = classify_event_objs(ev, box_cfg, ch)
        if not nonbot_objs:
            continue

        if flat_mixed:
            r0, od0 = flat_mixed[0]
            x0, y0, w0, h0 = obj_bbox(r0, od0)
            y_min_px = int(round(box_cfg["y_min"] * ch / 1080.0))
            gap = find_transparent_gap(od0, ev["pal"], y0, max(y0 + 10, y_min_px - 150), min(y0 + h0 - 10, y_min_px + 30))
            flattened_mixed_events.append({
                "ev_id": ev["id"], "start": round(st, 3), "tc": fmt_tc(st),
                "bbox": [x0, y0, w0, h0], "transparent_gap_y": list(gap) if gap else None,
            })

        nb_boxes = [obj_bbox(r, od) for r, od in nonbot_objs]
        x1 = min(b[0] for b in nb_boxes)
        y1 = min(b[1] for b in nb_boxes)
        x2 = max(b[0] + b[2] for b in nb_boxes)
        y2 = max(b[1] + b[3] for b in nb_boxes)

        if not clusters or (st - clusters[-1]["end"]) > args.gap:
            clusters.append({
                "cluster_id": len(clusters) + 1,
                "start_ev_id": ev["id"], "end_ev_id": ev["id"],
                "start": st, "end": en,
                "events": [ev],
                "min_x": x1, "min_y": y1, "max_x2": x2, "max_y2": y2,
                "has_flat_mixed": bool(flat_mixed),
            })
        else:
            c = clusters[-1]
            c["end_ev_id"] = ev["id"]
            c["end"] = max(c["end"], en)
            c["events"].append(ev)
            c["min_x"] = min(c["min_x"], x1)
            c["min_y"] = min(c["min_y"], y1)
            c["max_x2"] = max(c["max_x2"], x2)
            c["max_y2"] = max(c["max_y2"], y2)
            c["has_flat_mixed"] = c["has_flat_mixed"] or bool(flat_mixed)

    if not args.json:
        print(f"Discovered {len(clusters)} non-bottom FX clusters ({sum(len(c['events']) for c in clusters)} events), "
              f"{len(flattened_mixed_events)} flattened single-ODS mixed events.")

    if args.max_clusters and len(clusters) > args.max_clusters:
        if not args.json:
            print(f"  Sampling first {args.max_clusters} clusters (pass --max-clusters 0 for all)")
        clusters_use = clusters[: args.max_clusters]
    else:
        clusters_use = clusters

    # 2. Phase 1: Fast 0-token temporal/geometry audit across 100% of clusters (no high-res frame grabs yet)
    render_mode = str(getattr(args, "render_mode", "flagged") or "flagged").strip().lower()
    ok_samples_cap = max(0, int(getattr(args, "ok_samples", 2)))
    max_per_pattern = max(0, int(getattr(args, "max_per_pattern", 4)))
    shift_thresh_ms = float(getattr(args, "shift_thresh_ms", 150.0))
    render_w, render_h = args.frame_w, int(round(args.frame_w * ch / cw))
    sx, sy = render_w / cw, render_h / ch

    def _audit_cluster_meta(c: dict) -> dict:
        cid = c["cluster_id"]
        evs = c["events"]
        st, en = c["start"], c["end"]
        bbox_u = [c["min_x"], c["min_y"], c["max_x2"], c["max_y2"]]
        is_top_bar = is_top_bar_lyric_or_note(bbox_u, cw, ch)
        category = "top_bar_lyric_or_note" if is_top_bar else "sign_or_fx"

        if is_top_bar and not getattr(args, "check_lyric_cuts", False):
            near_s = None
            near_e = None
        else:
            cuts_s = detect_cuts_near(args.video, st, half_win=args.cut_win, cut_thresh=args.cut_thresh)
            cuts_e = detect_cuts_near(args.video, en, half_win=args.cut_win, cut_thresh=args.cut_thresh)
            near_s = min(cuts_s, key=lambda x: abs(x["cut_minus_sup_ms"])) if cuts_s else None
            near_e = min(cuts_e, key=lambda x: abs(x["cut_minus_sup_ms"])) if cuts_e else None

        flags = []
        soft_flags = []
        if c["has_flat_mixed"]:
            flags.append("FLAT_MIXED")
        if not is_top_bar and (c["min_x"] <= 15 or c["max_x2"] >= cw - 15):
            flags.append("NEAR_X_EDGE")
        if len(evs) == 1 and (c["max_x2"] - c["min_x"]) < 260 and (c["max_y2"] - c["min_y"]) > 160:
            flags.append("ISOLATED_TALL_GLYPH")
        if not is_top_bar:
            if near_s and 50.0 < abs(near_s["cut_minus_sup_ms"]) <= 450.0:
                tag_s = f"START_SHIFT({near_s['cut_minus_sup_ms']:+.0f}ms)"
                (flags if abs(near_s["cut_minus_sup_ms"]) > shift_thresh_ms else soft_flags).append(tag_s)
            if near_e and 50.0 < abs(near_e["cut_minus_sup_ms"]) <= 450.0:
                tag_e = f"END_SHIFT({near_e['cut_minus_sup_ms']:+.0f}ms)"
                (flags if abs(near_e["cut_minus_sup_ms"]) > shift_thresh_ms else soft_flags).append(tag_e)

        s_txt = "lyric-bar" if (is_top_bar and near_s is None) else (f"{near_s['cut_minus_sup_ms']:+.0f}ms (d={near_s['diff']})" if near_s else "mid-shot")
        e_txt = "lyric-bar" if (is_top_bar and near_e is None) else (f"{near_e['cut_minus_sup_ms']:+.0f}ms (d={near_e['diff']})" if near_e else "mid-shot")

        return {
            "cid": cid,
            "cluster": c,
            "is_top_bar": is_top_bar,
            "s_txt": s_txt,
            "e_txt": e_txt,
            "flags": flags,
            "soft_flags": soft_flags,
            "report": {
                "cluster_id": cid,
                "category": category,
                "start_ev_id": c["start_ev_id"], "end_ev_id": c["end_ev_id"],
                "n_events": len(evs),
                "start_sec": round(st, 3), "end_sec": round(en, 3),
                "start_tc": fmt_tc(st), "end_tc": fmt_tc(en),
                "bbox_union": bbox_u,
                "nearest_start_cut": near_s, "nearest_end_cut": near_e,
                "flags": flags,
                "soft_flags": soft_flags,
            },
        }

    workers = max(1, min(int(getattr(args, "workers", 4)), max(1, len(clusters_use))))
    audited_by_cid: Dict[int, dict] = {}
    if workers == 1 or len(clusters_use) <= 1:
        for c in clusters_use:
            r_c = _audit_cluster_meta(c)
            audited_by_cid[r_c["cid"]] = r_c
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_audit_cluster_meta, c) for c in clusters_use]
            for fut in as_completed(futs):
                r_c = fut.result()
                audited_by_cid[r_c["cid"]] = r_c

    # Select which clusters actually render high-res align/edge PNGs:
    # - `all`: every cluster
    # - `flagged` (default): representative flagged clusters (capped per repeated anomaly signature
    #   by `--max-per-pattern`) + up to `ok_samples_cap` distributed OK sanity clusters
    def _flag_pattern_key(fl_list: Sequence[str]) -> Tuple[str, ...]:
        parts = []
        for f in fl_list:
            if f.startswith("START_SHIFT("):
                parts.append("START_SHIFT+" if "(+" in f else "START_SHIFT-")
            elif f.startswith("END_SHIFT("):
                parts.append("END_SHIFT+" if "(+" in f else "END_SHIFT-")
            else:
                parts.append(f)
        return tuple(sorted(set(parts)))

    def _cap_flagged_metas(metas: List[dict], cap: int) -> set:
        if cap <= 0:
            return {m["cid"] for m in metas}
        by_pat: Dict[Tuple[str, ...], List[dict]] = {}
        for m in metas:
            by_pat.setdefault(_flag_pattern_key(m["flags"]), []).append(m)
        picked: set = set()
        for grp in by_pat.values():
            if len(grp) <= cap:
                picked.update(m["cid"] for m in grp)
            else:
                for si in sorted(set(int(i) for i in np.linspace(0, len(grp) - 1, cap))):
                    picked.add(grp[si]["cid"])
        return picked

    ordered_meta = [audited_by_cid[c["cluster_id"]] for c in clusters_use]
    deduped_flagged_count = 0
    if render_mode == "all":
        render_align_cids = {m["cid"] for m in ordered_meta}
        render_edge_cids = {
            m["cid"] for m in ordered_meta
            if len(m["cluster"]["events"]) >= 3 and not args.no_edges and not m["is_top_bar"]
        }
    else:
        all_flagged_metas = [m for m in ordered_meta if m["flags"]]
        flagged_cids = _cap_flagged_metas(all_flagged_metas, max_per_pattern)
        deduped_flagged_count = max(0, len(all_flagged_metas) - len(flagged_cids))
        ok_metas = [m for m in ordered_meta if not m["flags"]]
        ok_align_cids: set = set()
        if ok_metas and ok_samples_cap > 0:
            for si in sorted(set(int(i) for i in np.linspace(0, len(ok_metas) - 1, min(ok_samples_cap, len(ok_metas))))):
                ok_align_cids.add(ok_metas[si]["cid"])
        render_align_cids = flagged_cids | ok_align_cids

        anim_flagged_metas = [
            m for m in ordered_meta
            if m["flags"] and len(m["cluster"]["events"]) >= 3 and not args.no_edges and not m["is_top_bar"]
        ]
        anim_flagged = _cap_flagged_metas(anim_flagged_metas, max_per_pattern)
        anim_ok = [
            m for m in ordered_meta
            if not m["flags"] and len(m["cluster"]["events"]) >= 3 and not args.no_edges and not m["is_top_bar"]
        ]
        anim_ok_cids: set = set()
        if anim_ok and not args.no_edges:
            for si in sorted(set(int(i) for i in np.linspace(0, len(anim_ok) - 1, min(2, len(anim_ok))))):
                anim_ok_cids.add(anim_ok[si]["cid"])
        render_edge_cids = anim_flagged | anim_ok_cids

    # 2b. Phase 2: Render high-res composite frames ONLY for selected clusters
    def _render_cluster_visuals(m: dict) -> Tuple[int, Optional[tuple], Optional[tuple]]:
        cid = m["cid"]
        evs = m["cluster"]["events"]
        flags = m["flags"]
        ev_mid = evs[len(evs) // 2]
        mid_row = None
        if cid in render_align_cids:
            t_mid = ev_mid["start"] / 90000.0 + 0.020
            vid_mid, pt_mid = grab_exact_frame(args.video, t_mid, render_w, render_h)
            if vid_mid is not None:
                sub_mid, _ = pgs.render_event(ev_mid, full_frame=True)
                sub_mid = sub_mid.resize((render_w, render_h), Image.LANCZOS)
                comp_mid = Image.alpha_composite(vid_mid.convert("RGBA"), sub_mid).convert("RGB")
                dr_c = ImageDraw.Draw(comp_mid)
                _, mid_nb = partition_event_objs(ev_mid, box_cfg, canvas_h=ch)
                for r, od in mid_nb:
                    x, y, w, h = obj_bbox(r, od)
                    dr_c.rectangle(
                        [int(x * sx) - 2, int(y * sy) - 2, int((x + w) * sx) + 2, int((y + h) * sy) + 2],
                        outline=(0, 255, 255), width=2,
                    )
                mid_row = (cid, ev_mid["id"], pt_mid, m["s_txt"], m["e_txt"], flags, vid_mid, comp_mid)

        edge_row = None
        if cid in render_edge_cids:
            trio = []
            for lbl_e, ev_k in [("START", evs[0]), ("MID", ev_mid), ("END", evs[-1])]:
                t_k = ev_k["start"] / 90000.0 + 0.020
                v_k, pt_k = grab_exact_frame(args.video, t_k, 640, int(round(640 * ch / cw)))
                if v_k is None:
                    continue
                sub_k, _ = pgs.render_event(ev_k, full_frame=True)
                sub_k = sub_k.resize(v_k.size, Image.LANCZOS)
                c_k = Image.alpha_composite(v_k.convert("RGBA"), sub_k).convert("RGB")
                dr_k = ImageDraw.Draw(c_k)
                esx, esy = v_k.width / cw, v_k.height / ch
                _, k_nb = partition_event_objs(ev_k, box_cfg, canvas_h=ch)
                for r, od in k_nb:
                    x, y, w, h = obj_bbox(r, od)
                    dr_k.rectangle(
                        [int(x * esx) - 2, int(y * esy) - 2, int((x + w) * esx) + 2, int((y + h) * esy) + 2],
                        outline=(0, 255, 255), width=2,
                    )
                trio.append((f"#{cid:02d} {lbl_e} e{ev_k['id']} pts={fmt_tc(pt_k)}", c_k))
            if len(trio) == 3:
                edge_row = (cid, flags, trio)
        return cid, mid_row, edge_row

    render_targets = [m for m in ordered_meta if m["cid"] in render_align_cids or m["cid"] in render_edge_cids]
    visuals_by_cid: Dict[int, Tuple[Optional[tuple], Optional[tuple]]] = {}
    if workers == 1 or len(render_targets) <= 1:
        for m in render_targets:
            cid_v, mr, er = _render_cluster_visuals(m)
            visuals_by_cid[cid_v] = (mr, er)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_render_cluster_visuals, m) for m in render_targets]
            for fut in as_completed(futs):
                cid_v, mr, er = fut.result()
                visuals_by_cid[cid_v] = (mr, er)

    report_clusters = []
    mid_rows = []
    edge_rows = []
    if not args.json:
        print(f"\n{'#':>3} | {'Events':<11} | {'SUP Start -> End':<27} | {'Start Cut (ms)':<18} | {'End Cut (ms)':<18} | {'Flags'}")
        print("-" * 105)
    for m in ordered_meta:
        rep_c = m["report"]
        report_clusters.append(rep_c)
        mr, er = visuals_by_cid.get(m["cid"], (None, None))
        if mr is not None:
            mid_rows.append(mr)
        if er is not None:
            edge_rows.append(er)
        if not args.json:
            print(
                f"{rep_c['cluster_id']:3d} | e{rep_c['start_ev_id']}..e{rep_c['end_ev_id']:<5} | "
                f"{rep_c['start_tc']}->{rep_c['end_tc']} | {m['s_txt']:<18} | {m['e_txt']:<18} | "
                f"{', '.join(rep_c['flags']) or 'OK'}"
            )

    # 3. Save vision-encoder-friendly near-square side-by-side spatial alignment sheets (default 4 clusters/page)
    font_bd = load_ui_font(17, bold=True)
    align_pages = []
    per_p = max(1, int(args.per_page))
    for pi in range(0, len(mid_rows), per_p):
        chunk = mid_rows[pi : pi + per_p]
        pnum = pi // per_p + 1
        sh = Image.new("RGB", (render_w * 2, 40 + len(chunk) * (render_h + 28)), (16, 18, 24))
        dr = ImageDraw.Draw(sh)
        dr.text((12, 10), f"Non-Dialogue FX Alignment Audit (True PTS) — Page {pnum} | Left: Raw Video | Right: Video + SUP FX", fill=(140, 255, 160), font=font_bd)
        for ri, (cid, eid, pt, s_txt, e_txt, fl, v_im, c_im) in enumerate(chunk):
            y0 = 40 + ri * (render_h + 28)
            hdr_bg = (64, 26, 26) if any("SHIFT" in f or "EDGE" in f or "ISOLATED" in f for f in fl) else (28, 32, 44)
            dr.rectangle([0, y0, render_w * 2, y0 + 27], fill=hdr_bg)
            dr.text((10, y0 + 5), f"FX#{cid:02d} e{eid} @ true_pts={fmt_tc(pt)} | start_cut={s_txt} | end_cut={e_txt} | {', '.join(fl) or 'OK'}", fill=(255, 225, 130), font=font_bd)
            sh.paste(v_im, (0, y0 + 28))
            sh.paste(c_im, (render_w, y0 + 28))
        p_out = out_dir / f"fx_align_p{pnum:02d}.png"
        sh.save(p_out)
        align_pages.append(str(p_out.resolve()))

    # 4. Save paginated START / MID / END progression strips (3 rows/page)
    edge_pages = []
    if edge_rows:
        eth = int(round(640 * ch / cw))
        for pi in range(0, len(edge_rows), 3):
            chunk = edge_rows[pi : pi + 3]
            pnum = pi // 3 + 1
            sh = Image.new("RGB", (640 * 3, 40 + len(chunk) * (eth + 26)), (16, 18, 24))
            dr = ImageDraw.Draw(sh)
            dr.text((12, 10), f"Animated FX START / MID / END True-PTS Tracking Audit — Page {pnum}", fill=(130, 225, 255), font=font_bd)
            for ri, (cid, fl, trio) in enumerate(chunk):
                y0 = 40 + ri * (eth + 26)
                for ci, (lbl_t, im_t) in enumerate(trio):
                    x0 = ci * 640
                    dr.rectangle([x0, y0, x0 + 639, y0 + 25], fill=(28, 32, 44))
                    dr.text((x0 + 6, y0 + 4), lbl_t, fill=(255, 225, 130), font=font_bd)
                    sh.paste(im_t, (x0, y0 + 26))
            p_out = out_dir / f"fx_edges_p{pnum:02d}.png"
            sh.save(p_out)
            edge_pages.append(str(p_out.resolve()))

    flagged_clusters = [c for c in report_clusters if c["flags"]]
    soft_flagged_count = sum(1 for c in report_clusters if not c["flags"] and c.get("soft_flags"))
    rep = {
        "status": "REVIEW" if (flagged_clusters or flattened_mixed_events) else "PASS",
        "video": str(Path(args.video).resolve()),
        "sup": str(Path(args.sup).resolve()),
        "canvas": [cw, ch],
        "render_mode": render_mode,
        "total_fx_clusters": len(clusters),
        "audited_fx_clusters": len(report_clusters),
        "rendered_align_clusters": len(mid_rows),
        "rendered_edge_clusters": len(edge_rows),
        "flagged_clusters_count": len(flagged_clusters),
        "deduped_flagged_clusters": deduped_flagged_count,
        "soft_jitter_clusters_count": soft_flagged_count,
        "flagged_clusters": flagged_clusters,
        "flattened_mixed_count": len(flattened_mixed_events),
        "flattened_mixed_events": flattened_mixed_events,
        "clusters": report_clusters,
        "align_pages": align_pages,
        "edge_pages": edge_pages,
        "report_path": str((out_dir / "fx_check_report.json").resolve()),
    }
    rep_p = out_dir / "fx_check_report.json"
    rep_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        if getattr(args, "verbose_json", False):
            emit_agent_json(rep)
        else:
            lean = {k: v for k, v in rep.items() if k not in ("clusters", "flattened_mixed_events")}
            lean["flattened_mixed_sample"] = flattened_mixed_events[:5]
            emit_agent_json(lean)
        return
    print(f"\nFX check complete -> {rep_p}")
    print(f"  Align sheets: {align_pages}")
    if edge_pages:
        print(f"  Edge strips:  {edge_pages}")


# ------------------ Subcommand: split-mixed ------------------
def crop_nonzero_grid(grid: np.ndarray, a_lut: np.ndarray, base_x: int, base_y: int):
    alpha = a_lut[grid]
    ys, xs = np.where(alpha > 0)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return base_x + x0, base_y + y0, x1 - x0, y1 - y0, grid[y0:y1, x0:x1]


def cmd_split_mixed(args: argparse.Namespace) -> None:
    in_sup = Path(args.in_sup)
    out_sup = Path(args.out_sup)
    if in_sup.resolve() == out_sup.resolve():
        raise ValueError("--out must differ from --in")
    out_sup.parent.mkdir(parents=True, exist_ok=True)

    p1 = FastPgs(in_sup)
    box_cfg = make_box_cfg(args, pgs=p1)
    y_min_eff = int(box_cfg["y_min"])
    y2_min_eff = int(box_cfg["y2_min"])

    ds_list = parse_raw_display_sets(in_sup)
    epoch_pals: Dict[int, Dict[int, Tuple[int, int, int, int]]] = {}
    epoch_ods: Dict[int, dict] = {}
    epoch_ods_accum: Dict[int, list] = {}
    out = bytearray()
    split_count = 0
    skipped_no_gap = 0
    epoch_reemitted_count = 0
    force_epoch_start = False
    last_wins = None

    for di, ds in enumerate(ds_list):
        pcs_seg = [s for s in ds if s["type"] == 0x16][0]
        pds_segs = [s for s in ds if s["type"] == 0x14]
        ods_segs = [s for s in ds if s["type"] == 0x15]
        pcs = parse_pcs(pcs_seg["payload"])
        ch = pcs["h"]
        y_min_px = int(round(y_min_eff * ch / 1080.0))
        y2_min_px = int(round(y2_min_eff * ch / 1080.0))

        if pcs["state"] in (0x80, 0xC0):
            epoch_pals, epoch_ods, epoch_ods_accum = {}, {}, {}
            force_epoch_start = False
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
        did_split = False
        if len(pcs["comps"]) == 1:
            c = pcs["comps"][0]
            od = epoch_ods.get(c["id"])
            if od is not None and c.get("crop") is None:
                x, y, w, h = obj_bbox(c, od)
                if y < y_min_px and (y + h) >= y2_min_px:
                    gap = find_transparent_gap(
                        od, pal, y,
                        search_y_min=max(y + 8, y_min_px - 160),
                        search_y_max=min(y + h - 8, y_min_px + 30),
                        min_gap=args.min_gap,
                    )
                    if gap is not None:
                        split_y = (gap[0] + gap[1]) // 2
                        rel_split = split_y - y
                        grid = decode_rle_grid(od["rle"], od["w"], od["h"])
                        a_lut = np.array([pal.get(i, (16, 128, 128, 0))[3] for i in range(256)], dtype=np.uint8)
                        top_c = crop_nonzero_grid(grid[:rel_split, :], a_lut, x, y)
                        bot_c = crop_nonzero_grid(grid[rel_split:, :], a_lut, x, y + rel_split)
                        if top_c is not None and bot_c is not None:
                            tx, ty, tw, th, tsub = top_c
                            bx, by, bw, bh, bsub = bot_c
                            objs = [
                                ({"id": 0, "wid": 0, "flag": 0, "x": tx, "y": ty, "crop": None},
                                 {"id": 0, "w": tw, "h": th, "rle": encode_rle_grid(tsub)}),
                                ({"id": 1, "wid": 1, "flag": 0, "x": bx, "y": by, "crop": None},
                                 {"id": 1, "w": bw, "h": bh, "rle": encode_rle_grid(bsub)}),
                            ]
                            ds_b, last_wins = emit_epoch_start_ds(
                                pcs_seg["pts"], pcs_seg["dts"], pcs["fr"], pcs["comp_num"],
                                pcs["pal_id"], pal, objs, canvas=(pcs["w"], pcs["h"]), is_bot_flags=[False, True],
                            )
                            out.extend(ds_b)
                            split_count += 1
                            did_split = True
                            force_epoch_start = True
                    else:
                        skipped_no_gap += 1

        if not did_split:
            if force_epoch_start:
                if not pcs["comps"]:
                    out.extend(emit_clear_ds(
                        pcs_seg["pts"], pcs_seg["dts"], pcs["fr"], pcs["comp_num"],
                        pcs["pal_id"], last_wins, canvas=(pcs["w"], pcs["h"]),
                    ))
                    epoch_reemitted_count += 1
                else:
                    cur_objs = [(dict(c), dict(epoch_ods[c["id"]])) for c in pcs["comps"] if c["id"] in epoch_ods]
                    if cur_objs:
                        bot_o, _ = partition_event_objs({"start": pcs_seg["pts"], "objs": cur_objs}, box_cfg, canvas_h=ch)
                        bot_ids = {id(c) for c, _ in bot_o}
                        flags = [id(c) in bot_ids for c, _ in cur_objs]
                        ds_b, last_wins = emit_epoch_start_ds(
                            pcs_seg["pts"], pcs_seg["dts"], pcs["fr"], pcs["comp_num"],
                            pcs["pal_id"], pal, cur_objs, canvas=(pcs["w"], pcs["h"]), is_bot_flags=flags,
                        )
                        out.extend(ds_b)
                        epoch_reemitted_count += 1
                    else:
                        out.extend(emit_clear_ds(
                            pcs_seg["pts"], pcs_seg["dts"], pcs["fr"], pcs["comp_num"],
                            pcs["pal_id"], last_wins, canvas=(pcs["w"], pcs["h"]),
                        ))
                        epoch_reemitted_count += 1
            else:
                for seg in ds:
                    out.extend(seg["raw"])

    out_sup.write_bytes(bytes(out))
    g1 = strict_validate_sup(out_sup)
    p2 = FastPgs(out_sup)
    ok = not (g1["errors"] or g1["wraps"] or g1["dts_wraps"])
    payload = {
        "status": "PASS" if ok else "FAILED",
        "out_sup": str(out_sup.resolve()),
        "box_cfg": {k: box_cfg[k] for k in ("y_min", "y2_min", "y2_max", "h_max", "calibrated") if k in box_cfg},
        "split_ds": split_count,
        "epoch_reemitted_ds": epoch_reemitted_count,
        "skipped_no_gap": skipped_no_gap,
        "events_before": len(p1.events),
        "events_after": len(p2.events),
        "gate1_structure": g1,
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"split-mixed complete -> {out_sup}")
        print(f"  Split DS={split_count}, EpochReemitted={epoch_reemitted_count}, Skipped(no gap)={skipped_no_gap} | Events: {len(p1.events)} -> {len(p2.events)}")
        print(f"  Gate-1 structure: {g1}")
    if not ok:
        sys.exit(EXIT_BLOCKED)


# ------------------ Subcommand: diff ------------------
def cmd_diff(args: argparse.Namespace) -> None:
    p_orig = FastPgs(args.orig)
    p_out = FastPgs(args.patched)
    cw, ch = p_orig.canvas
    box_cfg = make_box_cfg(args, pgs=p_orig)
    ignore_ids = set(int(x) for x in args.ignore_event_ids.split(",") if x.strip()) if args.ignore_event_ids else set()
    strip_regions: List[dict] = []
    retime_cfg = None

    if getattr(args, "plan", None):
        plan_doc = json.loads(Path(args.plan).read_text(encoding="utf-8-sig"))
        for sid in plan_doc.get("strip_event_ids", []) or []:
            ignore_ids.add(int(sid))
        strip_regions = list(plan_doc.get("strip_regions", []) or [])
        retime_cfg = plan_doc.get("retime")
        explicit_box = any(getattr(args, k, None) is not None for k in ("y_min", "y2_min", "y2_max", "h_max"))
        if not explicit_box and isinstance(plan_doc.get("dialogue_box"), dict):
            box_cfg.update(plan_doc["dialogue_box"])
            box_cfg["y_split_1080"] = int(box_cfg.get("y_min", 930))

    retime_tl = build_retime_timeline(retime_cfg)

    def _map_pts_ticks(pts_ticks: Optional[int]) -> Optional[int]:
        if pts_ticks is None or retime_tl is None:
            return pts_ticks
        return int(retime_tl.quantize(fractions.Fraction(pts_ticks, 90000), 90000, maximum=0xFFFFFFFF))

    y_split_1080 = int(box_cfg.get("y_split_1080", box_cfg.get("y_min", 930)))
    y_split = int(round(y_split_1080 * ch / 1080.0))
    out_by_pts = {ev["start"]: ev for ev in p_out.events}

    pure_ok = pure_diff = mix_ok = mix_diff = missing = timing_diff = ignored_by_strip_regions = 0
    mismatches = []
    for ev in p_orig.events:
        if ev["id"] in ignore_ids:
            continue
        st = ev["start"] / 90000.0
        _, orig_nb, _ = classify_event_objs(ev, box_cfg, ch)
        if not orig_nb:
            continue

        if strip_regions:
            kept_objs = [(r, od) for r, od in ev["objs"] if not matches_strip_region(st, *obj_bbox(r, od), strip_regions)]
            if len(kept_objs) < len(ev["objs"]):
                ev_eff = dict(ev, objs=kept_objs)
            else:
                ev_eff = ev
        else:
            ev_eff = ev

        _, nonbot_objs, flat_mixed = classify_event_objs(ev_eff, box_cfg, ch)
        if not nonbot_objs:
            ignored_by_strip_regions += 1
            continue

        exp_start = _map_pts_ticks(ev["start"])
        ev2 = out_by_pts.get(exp_start)
        if ev2 is None and retime_cfg:
            # Allow +-1 tick rounding tolerance under affine/piecewise retiming
            for delta in (-1, 1, -2, 2):
                if (exp_start + delta) in out_by_pts:
                    ev2 = out_by_pts[exp_start + delta]
                    break
        if ev2 is None:
            missing += 1
            mismatches.append({"type": "MISSING", "orig_ev_id": ev["id"], "tc": fmt_tc(st)})
            if not args.json:
                print(f"  MISSING FX event: orig e{ev['id']} ({fmt_tc(st)})")
            continue

        exp_end = _map_pts_ticks(ev["end"])
        end_tol = 2 if retime_cfg else 0
        if (exp_end is None) != (ev2["end"] is None) or (exp_end is not None and abs(exp_end - ev2["end"]) > end_tol):
            timing_diff += 1
            mismatches.append({"type": "END_TIMING_DIFF", "orig_ev_id": ev["id"], "orig_end": exp_end, "out_end": ev2["end"]})
            if not args.json:
                print(f"  END TIMING DIFF: orig e{ev['id']} {exp_end} vs {ev2['end']}")

        a1 = np.array(render_objs_rgba(ev_eff["objs"], ev_eff["pal"], canvas=(cw, ch))[0])
        a2 = np.array(p_out.render_event(ev2, full_frame=True)[0])
        has_bot_either = bool(flat_mixed) or len(ev_eff["objs"]) > len(nonbot_objs)
        if not has_bot_either:
            pure_ok += 1
            if not np.array_equal(a1, a2):
                pure_diff += 1
                mismatches.append({"type": "PURE_FX_PIXEL_DIFF", "orig_ev_id": ev["id"], "tc": fmt_tc(st)})
                if not args.json:
                    print(f"  PURE FX PIXEL DIFF: orig e{ev['id']} ({fmt_tc(st)})")
        else:
            mix_ok += 1
            if not np.array_equal(a1[:y_split, :, :], a2[:y_split, :, :]):
                mix_diff += 1
                mismatches.append({"type": "MIXED_FX_TOP_PIXEL_DIFF", "orig_ev_id": ev["id"], "tc": fmt_tc(st)})
                if not args.json:
                    print(f"  MIXED FX TOP PIXEL DIFF: orig e{ev['id']} ({fmt_tc(st)})")

    ok = (missing == 0 and timing_diff == 0 and pure_diff == 0 and mix_diff == 0)
    status = "PASS" if ok else "FAILED"
    payload = {
        "status": status,
        "error_code": None if ok else "FX_REGRESSION",
        "pure_fx_checked": pure_ok,
        "pure_fx_pixel_diffs": pure_diff,
        "mixed_fx_checked": mix_ok,
        "mixed_fx_upper_pixel_diffs": mix_diff,
        "y_split": y_split,
        "missing": missing,
        "end_timing_diffs": timing_diff,
        "ignored_event_ids": sorted(ignore_ids),
        "ignored_by_strip_regions": ignored_by_strip_regions,
        "mismatches": mismatches[:20],
    }
    if args.json:
        emit_agent_json(payload)
    else:
        print(f"\n=== FX ZERO-OFFSET & PIXEL-IDENTITY DIFF [{status}] ===")
        print(f"  Pure FX checked:  {pure_ok} (pixel_diffs={pure_diff})")
        print(f"  Mixed FX checked: {mix_ok} (upper_y<{y_split}_pixel_diffs={mix_diff})")
        print(f"  Missing={missing}, EndTimingDiffs={timing_diff}, IgnoredIDs={sorted(ignore_ids)}, IgnoredByStripRegions={ignored_by_strip_regions}")
    if not ok:
        sys.exit(EXIT_BLOCKED)


def add_box_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-auto-box", action="store_true", help="Disable histogram auto-calibration of bottom dialogue box")
    p.add_argument("--y-min", type=int, default=None, help="Explicit bottom dialogue y_min at 1080p baseline (overrides auto-box)")
    p.add_argument("--y2-min", type=int, default=None, help="Explicit bottom dialogue y2_min at 1080p baseline (overrides auto-box)")
    p.add_argument("--y2-max", type=int, default=None, help="Explicit bottom dialogue y2_max at 1080p baseline (overrides auto-box)")
    p.add_argument("--h-max", type=int, default=None, help="Explicit bottom dialogue max height at 1080p baseline (overrides auto-box)")


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Agent-native PGS/SUP non-dialogue FX temporal & spatial offset auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("check", help="Audit all non-bottom FX clusters vs true-PTS video frames & scene cuts")
    p1.add_argument("video", help="Source video file (.mkv/.mp4)")
    p1.add_argument("sup", help="PGS/SUP subtitle file to audit")
    p1.add_argument("--out-dir", required=True, help="Output directory for alignment PNGs & fx_check_report.json")
    p1.add_argument("--gap", type=float, default=2.0, help="Seconds gap to split FX clusters (default 2.0)")
    p1.add_argument("--cut-win", type=float, default=1.2, help="Half-window seconds to scan scene cuts (default 1.2)")
    p1.add_argument("--cut-thresh", type=float, default=10.0, help="Mean RGB frame-diff threshold for scene cut (default 10.0)")
    p1.add_argument("--frame-w", type=int, default=960, help="Rendered width per half-panel in alignment sheet (default 960)")
    p1.add_argument("--per-page", type=int, default=4, help="Clusters per alignment sheet (default 4 for crisp ~1:1 vision ratio)")
    p1.add_argument("--max-clusters", type=int, default=0, help="Limit clusters audited (0 = all, default 0)")
    p1.add_argument("--workers", type=int, default=4, help="Parallel ffmpeg workers across FX clusters (default 4)")
    p1.add_argument("--render-mode", choices=["flagged", "all"], default="flagged", help="PNG render scope: flagged (default: representative flagged clusters + --ok-samples OK sanity clusters) or all (legacy full PNGs)")
    p1.add_argument("--ok-samples", type=int, default=2, help="Distributed OK sanity clusters to render in `flagged` mode (default 2)")
    p1.add_argument("--max-per-pattern", type=int, default=4, help="Max representative clusters rendered per repeated anomaly pattern in `flagged` mode (default 4; 0 = unlimited)")
    p1.add_argument("--shift-thresh-ms", type=float, default=150.0, help="Min scene-cut shift ms to trigger hard START_SHIFT/END_SHIFT PNG render (default 150ms; 50-150ms logged as soft_flags)")
    p1.add_argument("--check-lyric-cuts", action="store_true", help="Also scan camera scene cuts for centered top-bar lyrics/notes")
    p1.add_argument("--no-edges", action="store_true", help="Skip START/MID/END progression strips for animated clusters")
    p1.add_argument("--verbose-json", action="store_true", help="Include full `clusters` array in stdout JSON (always saved in fx_check_report.json)")
    p1.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    add_box_args(p1)
    p1.set_defaults(func=cmd_check)

    p2 = sub.add_parser("split-mixed", help="Pre-split single-ODS flattened (FX+dialogue) frames into 2-ODS frames")
    p2.add_argument("--in", dest="in_sup", required=True, help="Source .sup file (read-only)")
    p2.add_argument("--out", dest="out_sup", required=True, help="Output pre-split .sup file")
    p2.add_argument("--min-gap", type=int, default=12, help="Min transparent row gap px between FX and dialogue (default 12)")
    p2.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    add_box_args(p2)
    p2.set_defaults(func=cmd_split_mixed)

    p3 = sub.add_parser("diff", help="Verify 0 timing/pixel regression on retained FX between original and patched SUP")
    p3.add_argument("--orig", required=True, help="Original source .sup")
    p3.add_argument("--patched", required=True, help="Final patched .sup")
    p3.add_argument("--plan", help="Optional plan.json to auto-read strip_regions, strip_event_ids, dialogue_box, and retime")
    p3.add_argument("--ignore-event-ids", default="", help="Comma-separated orig event IDs intentionally stripped (e.g. '2098')")
    p3.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
    add_box_args(p3)
    p3.set_defaults(func=cmd_diff)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
