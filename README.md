# AI Agent Subtitle Toolkit Protocol (SUP/PGS · ASS/SSA · SRT · Timeline Sync · TV Seasons)

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)

> **Target Consumer**: Autonomous AI Agents only (Windows / macOS / Linux).
> **Normative Spec**: Must read `方正粗圆_GBK_样式参数与统一字幕规则.md` (same directory) for full style, translation, and 5-gate rules.
> **Hard Invariants**:
> 1. Source video & original subtitle files are **strictly read-only**. Put ALL intermediates in external `scratch/`; write ONLY final deliverable alongside movie/episode.
> 2. ALWAYS pass `--json` on CLI calls for deterministic JSON (`status`, `error_code`, `artifacts`, `next_actions`). All `ffmpeg`/`ffprobe`/`mkvmerge` stderr is isolated so stdout stays 100% pure JSON.
> 3. Exit codes across ALL scripts: `0 = PASS/OK`, `2 = HARD_BLOCK/REVIEW (fix or confirm before proceeding)`, `3 = ENV_ERROR (missing tool or Python package)`.
> 4. **Zero ad-hoc glue code**: Use `clip --from-json --batch-size 10` → `build-plan` → `check-plan` → `build` (never hand-write throwaway merge scripts).

---

## Tool Index

| Module | Responsibility |
| --- | --- |
| `pgs_core.py` | Binary PGS codec (incl. `forced` flag), BT.709 `#E8E4E4` PDS remap, 128-color spec + 255-color fullcolor quantizers, mixed-frame palette isolation, 2-WDS split, **histogram `calibrate_dialogue_box` & union-bbox bottom partitioning**, **local 0-token RapidOCR (`ocr_pgs_bottom_dialogues`), 0-token full-film anomaly/gap/term pre-scanner (`prescan_aligned_rows`), compact deduped-EN TSV batch exporter, stratified spot sampler**, unified tiered `item_requires_audio`, `recommend_media_tracks` (ISO 639 alias-normalized), HDR/PQ detector, chunked `ffmpeg+libass` (`YCbCr Matrix: None`) rawvideo RGBA pipe renderer, Gate-1 BD hardware compliance |
| `sync_core/` | Bundled `subtitle-sync` engine: exact `Fraction` math, Theil-Sen/MAD + Bootstrap 95% CI, BIC split scan (`ΔBIC ≥ 10`), bilingual English-subline auto-match, byte-exact SUP/ASS/SRT retiming (full ASS `\move/\t/\fad/\k` quantum compensation + `PiecewiseTimeline`) |
| `sub_sync.py` | `diagnose` (drift/FPS/cut classification + `proposed_segments.json`, **auto acoustic-onset cross-check yielding `ALIGNED_REF_PREROLL` when `\|offset\| < 350ms` is reference pre-roll**, dialogue-box/placeholder filtering on visual anchors), `sync` (lossless affine/manual/verified piecewise), `audio-sync` (no-ref / multi-cut fallback via `alass` → `ffsubsync` → pure-Python VAD FFT) |
| `pgs_audit.py` | `env`, `probe`, `extract-sup`, `extract-ref` (`seconv → pgsrip → rapidocr` + `<ref>.meta.json`), **`sheets`** (`--review-mode review\|spot\|full-vision\|style-only`: default `review` runs 0-token RapidOCR + 0-token anomaly/term pre-scan + 3–4 compact TSV batches of 350 lines; `spot` renders 1–2 stratified PNGs; always exports `font_specimen.png` & `nonbot_scan`), **`proof-sheet`** (renders ONLY 1–2 original SUP bitmap PNGs for flagged edits & low-OCR rows to eliminate OCR false positives), **`merge-batches`** (100% coverage + 0-token full-text canonical terms + tiered audio split + `SPOT_ESCALATE_TO_REVIEW` circuit breaker), `clip`, **`build-plan`** (accepts `--proof-json` + `--audio-dir`), `onset`, `season {scan, rollup, check}` |
| `pgs_fx_check.py` | `check` (**parallel `--workers`** true-PTS `-copyts + showinfo` FX cut/spatial audit, auto `calibrated_dialogue_box`, **top-bar lyric/note cut-alarm skip**), `split-mixed` (lossless adaptive-box 1-ODS → 2-ODS + Epoch-Start continuation), `diff` (0-pixel/0-timing FX regression check; `--plan` auto-reads `strip_regions`/`strip_event_ids`/`dialogue_box`/`retime`) |
| `pgs_patch.py` | `check-plan` (1–2s zero-render preflight incl. Windows `MAX_PATH` & `retypeset_mode` coverage check), `build --strict-audio --validate` (**supports `"retypeset_mode": "edits_only" \| "all_bottom_dialogue"` + `retypeset_source`** to rebuild non-方正粗圆 bottom dialogue while keeping 100% top FX, plus affine & piecewise `retime.segments`), `validate` (5 gates; short-path staging for Win32 tools; Gate-5 pixel-clipped labels + retypeset sampling) |
| `ass_unify.py` | Accepts `.ass`/`.ssa` AND `.srt`, `--detect-split-bilingual`, audits semantic tags (`{\i1}`, overlapping `{\an8}`), **`--export-batches --review-mode review\|spot\|full`** (default `review`: 0-token full-film anomaly/term pre-scan + 3–4 compact deduped-EN TSV batches of 350 lines; `spot`: 1 tiny stratified TSV), applies `--plan --strict-audio` (with `LINE_NUM_TIMESTAMP_MISMATCH` guard), unifies `统一对白`, protects FX, strips ads, verifies via `libass` |
| `sub_to_sup.py` | Compiles `.ass`/`.ssa`/`.srt` → Blu-ray compliant `.sup` (`--backend auto\|builtin\|super\|seconv`; auto-picks `ass2bdnxml + SUPer` on animated ASS if installed, else zero-dep chunked `ffmpeg+libass` rawvideo RGBA pipe + dual-mode quantizer + 2-WDS split) + built-in 5-Gate `--validate` |

### Optional Accelerators (Auto-Detected by `pgs_audit.py env --json`, Safe Fallback When Absent)
- **`rapidocr-onnxruntime`** (`pip install rapidocr-onnxruntime` — enables 0-token local SUP OCR → cuts ~85–90% vision tokens!) · `libpgs` / `proofpgs` (`pip install proofpgs`) · `seconv` (Subtitle Edit 5 CLI) · `pgsrip` · `alass` · `ffsubsync` · `ass2bdnxml` + `SUPer`

### Review Mode Selection (Low-Token First — Choose Before S1/T1)

| Mode | When to Use | Token Cost | Guarantees |
| --- | --- | --- | --- |
| **`review` (Default)** | All third-party / fansub / unverified subtitles (SUP, ASS, SRT) | **−80% to −90%** vs legacy vision | **100% full-film translation review** via 3–4 compact deduped-EN TSV batches (350 lines/batch, dispatch on `Model: "flash"`), 0-token gap/length/glitch/term pre-scan, SUP bitmap `proof-sheet` (1–2 PNGs only), and tiered audio (disputed semantic conflicts/omissions only) |
| **`spot`** | Already-calibrated / trusted high-quality subtitles | **−92% to −95%** | 0-token full-film missing-line radar + 1–2 stratified PNGs (SUP) or 1 tiny TSV (ASS/SRT) in main context (0 subagents). Auto-blocks with `SPOT_ESCALATE_TO_REVIEW` (`exit 2`) if `≥ 3` serious defects or `≥ 8%` defect rate appear |
| **`style-only`** | Fully trusted translation & timing; style/recolor/ad-strip/FX protection only | **−95%+** | Skips translation review; runs full Stage 0 sync, style/recolor/retypeset, ad-strip, FX protection & 5-Gate validation |
| **`full-vision` / `full`** | Fallback when RapidOCR unavailable or heavily stylized overlapping bitmap text | Baseline | Legacy 100% PNG sheets (4 sheets/batch) + mandatory per-batch `terms` echo |

---

## Stage 0 — Environment, Probe & Timeline Sync (All Formats: SUP / ASS / SRT)

```bash
python pgs_audit.py env --json
python pgs_audit.py probe "<VIDEO_OR_DIR>" --json
```
- Exit `3` (`MISSING_LIBASS` / `MISSING_PYTHON_PACKAGE`): stop and report the exact `next_actions` install command.
- Read `recommendations` from `probe` JSON: `recommended_audio_index`, `source_audio_lang`, `recommended_ref_stream`, and `forced_streams` (avoids listening to dubbed/commentary tracks on anime, HK, K-drama, or European releases).
- Extract official reference subtitle (plus optional `--forced-ref` when video contains non-primary-language dialogue, or `--secondary-ref` English track for non-Latin CJK/Korean/Japanese works):
  ```bash
  python pgs_audit.py extract-ref "<VIDEO>" --stream <REF_IDX> --out "<SCRATCH>/ref.srt" --json
  ```
  *(Bitmap PGS reference auto-OCRs via `seconv` → `pgsrip[rapidocr]` and writes `<SCRATCH>/ref.srt.meta.json` with `ref_origin: "pgs_ocr"`, automatically injecting OCR-typo warnings into all review batches.)*
- **Diagnose timeline drift / FPS mismatch / multi-cut jumps** (required for external subtitles or whenever drift is suspected):
  ```bash
  python sub_sync.py diagnose --subtitle "<IN_SUB>" --video "<VIDEO>" --reference "<SCRATCH>/ref.srt" --out-dir "<SCRATCH>/sync_diag" --json
  ```
  - `ALIGNED` or `ALIGNED_REF_PREROLL` *(acoustic onset confirmed the subtitle tracks actual speech while the official reference SRT leads/pre-rolls)*: proceed directly to Path A (SUP) or Path B (ASS/SRT) without shifting!
  - `GLOBAL_SHIFT` / `LINEAR_FPS`: run `python sub_sync.py sync --subtitle "<IN_SUB>" --video "<VIDEO>" --reference "<SCRATCH>/ref.srt" --out "<SCRATCH>/synced.<ext>" --out-dir "<SCRATCH>/sync_run" --json`, then use `synced.<ext>` as input to Path A/B.
  - `NEEDS_VISUAL_ANCHORS` (e.g. PGS vs PGS): inspect `candidates_*.png` + `context_*.png`, mark verified rows in `candidate_anchors.csv`, rerun `diagnose`/`sync` with `--anchors`.
  - `PIECEWISE_CUTS` (`ΔBIC ≥ 10`, e.g. theatrical vs extended cut): inspect `proposed_segments.json` against movie scenes/audio; once verified (`"all_verified": true`), apply via `python sub_sync.py sync --subtitle "<IN_SUB>" --segments "<SCRATCH>/sync_diag/proposed_segments.json" --out "<SCRATCH>/synced.<ext>" --out-dir "<SCRATCH>/sync_pw" --json`.
  - `NO_REFERENCE` (video has no reference track): run audio-only sync:
    ```bash
    python sub_sync.py audio-sync --subtitle "<IN_SUB>" --video "<VIDEO>" --out "<SCRATCH>/synced.<ext>" --work-dir "<SCRATCH>/audio_sync" --gss --json
    ```
    *(Auto-selects `ffsubsync` / `alass` / pure-Python center-channel VAD FFT, then applies **byte-losslessly** via `sync_core` so ASS animations and SUP bitmaps remain untouched.)*

---

## Path A — PGS / SUP Lossless Hybrid Pipeline (`S1 -> S8`)

If `orig.sup` is embedded in MKV: `python pgs_audit.py extract-sup "<VIDEO>" --stream <S_IDX> --out "<SCRATCH>/orig.sup" --json`.

1. **S1. Audit, 0-Token Pre-Scan, Font Specimen & Low-Token Slices (`review` / `spot` / `style-only` / `full-vision`)**:
   ```bash
   python pgs_audit.py sheets "<IN_SUP>" --review-mode review --ref "<SCRATCH>/ref.srt" --video "<VIDEO>" --forced-ref "<SCRATCH>/forced.srt" --secondary-ref "<SCRATCH>/en_ref.srt" --glossary "<SCRATCH>/glossary.json" --batch-lines 350 --out-dir "<SCRATCH>/audit" --json
   ```
   *(Default `--review-mode review` runs local 0-token RapidOCR + 0-token anomaly/gap/term pre-scan and emits **only 3–4 compact TSV batches** with zero full-film PNG bloat. For already-calibrated trusted subtitles, pass `--review-mode spot --spot-samples 40` to emit ONLY 1–2 stratified PNGs; omit optional `--forced-ref`/`--secondary-ref`/`--glossary` when unused.)*
   - Auto-calibrates `calibrated_dialogue_box` (adapts to 16:9, 2.39:1 letterbox, single-line Chinese, and dual-ODS bilingual splits) and exports `font_specimen.png` + `nonbot_scan_p*.png` + `prescan_summary.json`.
   - **Font Triage**: inspect `<SCRATCH>/audit/font_specimen.png` at 1:1 (`方正粗圆_GBK` 75/50 → `edits_only`; non-spec font → `all_bottom_dialogue` + `--retypeset-source`).
   - If `color_range_diagnosis.classification == "HDR_PQ_LIKELY"`: STOP and report PQ nit warning before picking `recolor_mode`.
   - If `flattened_mixed_count > 0`: run `split-mixed` in S2.
2. **S2. FX Spatiotemporal Audit & Pre-Split**:
   ```bash
   python pgs_fx_check.py check "<VIDEO>" "<IN_SUP>" --per-page 4 --workers 4 --out-dir "<SCRATCH>/fx_check" --json
   ```
   *(Auto-calibrates dialogue box and skips cut alarms on top-bar lyric/note bands.)* Inspect `align_pages` + `edge_pages` for temporal cut shift, spatial misalignment, or clipped glyphs. If `flattened_mixed_count > 0`, run `python pgs_fx_check.py split-mixed --in "<IN_SUP>" --out "<SCRATCH>/orig_presplit.sup" --json` and use `orig_presplit.sup` for S6/S7.
3. **S3. Low-Token Translation Review (`review` = 3–4 Compact TSVs on `flash` | `spot` = 1–2 PNGs in Main Context)**:
   - **In `review` mode (default for third-party SUPs)**: Spawn only **3–4 lightweight subagents (`Model: "flash"`)** on `review_batches.json`; each reads ONLY its tiny `B0X_input.json` + compact `B0X_review.tsv` (deduped EN), outputs **sparse defects only** (`edits`/`inserts`; `terms` NOT required since Python tracks full-text terminology at 0 tokens!), and classifies each edit cleanly by audio tier (`typo|term|diacritic|punctuation|polish` = zero audio; `mistranslation|missing|disputed` = audio verify). Also inspect `nonbot_scan_p*.png` to lock `strip_regions`.
   - **In `spot` mode (trusted calibrated SUPs)**: Main Agent directly inspects the 1–2 `spot_p*.png` sheets + `nonbot_scan_p*.png` (0 subagents) and writes `batches_out/B01_output.json`.
   - **In `full-vision` fallback mode**: Legacy 3–5 `p*.png` sheets/batch with mandatory `terms` reporting.
4. **S4. 100% Coverage, 0-Token Terminology Audit, Escalation Gate & Selective Bitmap Proof Sheet**:
   ```bash
   python pgs_audit.py merge-batches --manifest "<SCRATCH>/audit/review_batches.json" --out "<SCRATCH>/merged_findings.json" --disputed-out "<SCRATCH>/disputed_clips.json" --terms-out "<SCRATCH>/term_conflicts.json" --json
   ```
   - Exit `2` (`INCOMPLETE_BATCHES`): complete missing/pending batches.
   - Exit `2` (`SPOT_ESCALATE_TO_REVIEW`): `spot` sample hit `≥ 3` serious defects (or `≥ 8%` defect rate) → escalate to `--review-mode review`!
   - Exit `2` (`TERM_CONFLICTS_UNRESOLVED`): unify split terms or supply `--resolved-terms`.
   - **Mandatory in SUP `review` (OCR) mode — Bitmap Proof Sheet (ONLY 1–2 PNGs, 0 OCR false positives!)**:
     ```bash
     python pgs_audit.py proof-sheet "<IN_SUP>" --merged "<SCRATCH>/merged_findings.json" --audit-dir "<SCRATCH>/audit" --ref "<SCRATCH>/ref.srt" --out-dir "<SCRATCH>/proof" --json
     ```
     Main Agent inspects ONLY `proof/proof_p*.png` (1–2 images total: all proposed edits + insert neighbors + low-OCR rows + 6 sanity samples) and writes `proof/proof_decisions.json` (marking any OCR false positive `"action": "drop_edit"`).
5. **S5. Tiered Audio Verification (Disputed Semantic Conflicts/Omissions Only) & Zero-Glue Plan Compilation**:
   - Deterministic fixes (`typo`/`term`/`diacritic`/`punctuation`/`polish`) require **0 audio clips**! Only genuine semantic conflicts, suspected missing lines (`inserts`), and `forced_overlap` lines land in `disputed_clips.json` (typically 0–8 clips/film).
   - If `disputed_clips.json` is non-empty, run `clip` and verify `.mp3` clips directly (or pause for user 5s confirmation if IDE cannot stream `.mp3`):
     ```bash
     python pgs_audit.py clip "<VIDEO>" --sup "<IN_SUP>" --ref "<SCRATCH>/ref.srt" --from-json "<SCRATCH>/disputed_clips.json" --batch-size 10 --workers 4 --out-dir "<SCRATCH>/clips" --json
     ```
   - **Compile `plan.json` deterministically (zero glue scripts)**:
     ```bash
     python pgs_audit.py build-plan --merged "<SCRATCH>/merged_findings.json" --proof-json "<SCRATCH>/proof/proof_decisions.json" --audio-dir "<SCRATCH>/clips/audio_batches_out" --out "<SCRATCH>/plan.json" --recolor-mode spec_black --retypeset-mode edits_only --json
     ```
     *(Omit `--proof-json` / `--audio-dir` when not applicable; pass `--strip-regions`, `--strip-event-ids`, `--retime-json`, or `--retypeset-mode all_bottom_dialogue --retypeset-source <srt>` as needed.)*
6. **S6. Zero-Render Plan Preflight**:
   ```bash
   python pgs_patch.py check-plan --in "<BUILD_IN_SUP>" --out "<MOVIE_DIR>/<DELIVERABLE>.方正粗圆校对版.sup" --plan "<SCRATCH>/plan.json" --ref "<SCRATCH>/ref.srt" --strict-audio --json
   ```
   *(Validates edit matches, insert overlaps, `retypeset_mode` coverage, audio evidence, HDR/PQ safety, and Windows `MAX_PATH` length in 1–2s.)*
7. **S7. Lossless Build + 5-Gate Validation**:
   ```bash
   python pgs_patch.py build --in "<BUILD_IN_SUP>" --out "<MOVIE_DIR>/<DELIVERABLE>.方正粗圆校对版.sup" --plan "<SCRATCH>/plan.json" --ref "<SCRATCH>/ref.srt" --work-dir "<SCRATCH>/build_run" --strict-audio --validate --json
   ```
   *(If `orig_presplit.sup` was used, also run `pgs_patch.py validate` against raw `<IN_SUP>`.)*
8. **S8. FX Zero-Regression Diff & Gate-5 Sign-Off**:
   ```bash
   python pgs_fx_check.py diff --orig "<IN_SUP>" --patched "<DELIVERABLE>.sup" --plan "<SCRATCH>/plan.json" --json
   ```
   *(Auto-reads `strip_regions`, `strip_event_ids`, `dialogue_box`, and affine/piecewise `retime` from `plan.json`; `--ignore-event-ids` remains available for ad-hoc runs.)*
   Visually inspect ALL `val_edits_p*.png` + `val_first_mixed_protected.png`; report technical `PASS` + on-device player confirmation pending.

---

## Path B — ASS / SSA / SRT Proofreading, Style Unification & Blu-ray SUP Compilation (`T1 -> T5`)

1. **T1. Export Compact TSV Proofreading Batches & 0-Token Pre-Scan (`review` / `spot`)**:
   ```bash
   python ass_unify.py --in "<SYNCED_ASS_OR_SRT>" --strip-ads --detect-split-bilingual --export-batches "<SCRATCH>/text_audit" --review-mode review --ref "<SCRATCH>/ref.srt" --source-audio-lang "<LANG>" --glossary "<SCRATCH>/glossary.json" --batch-lines 350 --json
   ```
   - Default `--review-mode review` runs 0-token full-film gap/length/glitch/glossary/term-split pre-scan (`prescan_summary.json`) and exports only **3–4 compact deduped-EN TSVs** (`B0X_review.tsv`, 350 lines/batch). For trusted calibrated subtitles, pass `--review-mode spot --spot-samples 40` (1 tiny `B01_spot.tsv`).
   - Pass `--detect-split-bilingual` whenever Chinese & foreign lines are stored in separate ASS events (even without the flag, `ass_unify.py` emits `SPLIT_BILINGUAL_DETECTED` warning if `>= 3` candidate pairs exist).
   - Inspect `semantic_tag_summary` in JSON output; pass `--preserve-overlap-an8` if simultaneous dual-speaker `{\an8}` avoidance lines should stay at top.
   - Automatically reads `<ref>.meta.json` (`ref_origin: "pgs_ocr"`) and injects OCR-typo warnings into every batch; supports `--secondary-ref` and `--forced-ref`.
2. **T2. Lightweight Batched Text Review (`Model: "flash"`) + Coverage & Terminology Gate**:
   - In `review` mode: dispatch only **3–4 lightweight subagents (`Model: "flash"`)** on `batches_in/B0X_input.json` + `B0X_review.tsv` (sparse defect-only output; classify `typo|term|diacritic|punctuation|polish` vs `mistranslation|missing|disputed`).
   - In `spot` mode: inspect `B01_spot.tsv` directly in main context (0 subagents).
   - Run `pgs_audit.py merge-batches` (same as S4: 100% coverage + 0-token full-text canonical terms + tiered audio split + `SPOT_ESCALATE_TO_REVIEW` circuit breaker).
3. **T3. Tiered Audio Verification (Disputed Semantic Conflicts Only) & Zero-Glue `build-plan`**:
   Only if `disputed_clips.json` is non-empty, run `pgs_audit.py clip "<VIDEO>" --ref "<SCRATCH>/ref.srt" --from-json "<SCRATCH>/disputed_clips.json" --batch-size 10 --workers 4 --out-dir "<SCRATCH>/clips" --json`, verify clips, and compile `<SCRATCH>/plan.json` via `pgs_audit.py build-plan`.
4. **T4. Unify Style, Apply Verified Edits & Verify via `libass`**:
   ```bash
   python ass_unify.py --in "<SYNCED_ASS_OR_SRT>" --out "<SCRATCH>/<DELIVERABLE>.方正粗圆校对版.ass" --strip-ads --detect-split-bilingual --plan "<SCRATCH>/plan.json" --strict-audio --verify --json
   ```
   *(Pass the exact same `--strip-ads` / `--detect-split-bilingual` flags used in T1; `ass_unify.py` cross-checks every `line_num` against `start_sec` ±1.0s and hard-blocks with `LINE_NUM_TIMESTAMP_MISMATCH` if flags drift. If delivering native `.ass`, copy directly to `<MOVIE_DIR>/`.)*
5. **T5. (When Delivering `.sup`) Compile ASS/SRT → Blu-ray SUP + 5-Gate Validation**:
   ```bash
   python sub_to_sup.py --in "<SCRATCH>/<DELIVERABLE>.方正粗圆校对版.ass" --out "<MOVIE_DIR>/<DELIVERABLE>.方正粗圆校对版.sup" --work-dir "<SCRATCH>/sup_compile" --fps <VIDEO_FPS> --backend auto --validate --json
   ```
   - Visually inspect `<SCRATCH>/sup_compile/validation/val_compiled_sample.png` (Gate-5).
   - Verify SHA-256 on destination disk; report technical `PASS` + on-device player check pending.

---

## Path C — Multi-Episode TV Season Workflow (`season scan` → Episode Loop → `season rollup` → `season check`)

1. **Scan Season Directory (Read-Only Media Folder → External Scratch Manifest & Registry)**:
   ```bash
   python pgs_audit.py season scan "<SEASON_DIR>" --out-dir "<SCRATCH>/season" --glossary "<SEED_GLOSSARY.json>" --json
   ```
   *(Handles both flat `SxxExx` files and nested episode folders; probes FPS, original audio index, ref & forced tracks per episode; initializes `season_manifest.json`, `season_terms_registry.json`, and `season_glossary.json`.)*
2. **Process Episodes (`E01 -> En`) with Independent Sync & Growing Season Glossary**:
   - **NEVER borrow timeline sync offset across episodes** — run `sub_sync.py diagnose` independently for each episode.
   - Pass `<SCRATCH>/season/season_glossary.json` as `--glossary` into each episode's `pgs_audit.py sheets` (Path A) or `ass_unify.py --export-batches` (Path B).
   - Immediately after each episode passes `merge-batches`, roll up its verified `canonical_terms` before starting the next episode:
     ```bash
     python pgs_audit.py season rollup --manifest "<SCRATCH>/season/season_manifest.json" --episode S01E01 --merged "<SCRATCH>/season/S01E01/merged_findings.json" --json
     ```
     - Exit `0`: `season_glossary.json` grows automatically for `S01E02..En`.
     - Exit `2` (`SEASON_TERM_CONFLICTS`): inspect `season_term_conflicts.json`, align conflicting episode edits (or supply `--resolved-terms <season_waivers.json>`), and re-run.
3. **Final Full-Season Consistency Gate**:
   ```bash
   python pgs_audit.py season check --manifest "<SCRATCH>/season/season_manifest.json" --json
   ```
   Confirms 100% of episodes rolled up and 0 unresolved cross-episode terminology drift across the entire season.

---

## License

This project is licensed under the **MIT + No Capture License (`MITNC-1.1`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE) for full terms and conditions.
