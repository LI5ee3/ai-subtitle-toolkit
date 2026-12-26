---
name: ai-subtitle-toolkit
description: >-
  AI Agent workflow for synchronizing, proofreading, recoloring, retypesetting,
  ad-stripping, FX-checking, and verifying external SUP/PGS, ASS/SSA, and SRT
  subtitles (movies and multi-episode TV seasons) into a unified 方正粗圆_GBK
  standard with 100% lossless non-dialogue FX preservation, 5-gate validation,
  and ultra-low-token (~90-98% savings) execution. Use when the user asks to
  audit, proofread, polish, unify style, sync timeline, strip fansub ads,
  recolor/retypeset PGS/SUP or ASS/SRT subtitles, or process a TV season
  subtitle batch. Source videos and original subtitles remain strictly read-only.
metadata:
  version: "2.8"
  license: "MITNC-1.1"
  compatibility: >-
    Cross-platform Python 3.10+ (numpy, Pillow), ffmpeg/ffprobe (with libass),
    and mkvmerge/mkvextract. Optional rapidocr-onnxruntime enables 0-token SUP
    OCR, RapidOCR sync auto-anchors, 0-token ad classification, and 0-PNG spot
    checks.
---

# AI Agent Subtitle Toolkit (`SUP/PGS · ASS/SSA · SRT · Sync · TV Seasons`)

> **Consumer**: Autonomous AI Agents (Windows / macOS / Linux).
> **Skill Path Rule**: Resolve all scripts (`<skill_dir>/sub_pipeline.py`, `<skill_dir>/pgs_audit.py`, etc.) and reference docs (`<skill_dir>/方正粗圆_GBK_样式参数与统一字幕规则.md`) relative to the directory containing this `SKILL.md`. Always invoke Python with `python -B` so `<skill_dir>` stays free of `__pycache__`.
> **Cold-Start Rule**: **Do NOT pre-load `方正粗圆_GBK_样式参数与统一字幕规则.md` on routine runs** — all style parameters (`方正粗圆_GBK` 75/50, SDR `#E8E4E4` `Y=213` / HDR & DV auto `#B6B2B2` `Y=170`, black outline/shadow=2, `YCbCr Matrix: None`), audio tiers, and 5-gate checks are enforced deterministically in code. Open it only for non-16:9 canvas math or edge-case policy disputes.
> **Hard Invariants**:
> 1. Source videos & subtitles are **read-only**. All scratch goes in external `--scratch`; write ONLY the final deliverable alongside the media file.
> 2. ALWAYS pass `--json`. Exit codes: `0 = PASS`, `2 = BLOCKED/REVIEW` (follow `next_actions`), `3 = ENV_ERROR`.
> 3. **Zero ad-hoc glue code**: use `sub_pipeline.py prepare` → review → `merge-batches` → `proof-sheet`/`clip` → `sub_pipeline.py finalize`.
> 4. **Lean Subagent & Vision Discipline**:
>    - Define **1 lean worker once per session** via `define_subagent` (`Name: "sub-worker"`, `EnableMCPTools: false`, `EnableSubagentTools: false`, `EnableWriteTools: true`; 4-line SystemPrompt: *"Strict 2-turn worker: Turn 1 batch-read ONLY the files given in the prompt; Turn 2 call `write_file` + `send_message` in the SAME turn and stop. Never browse directories or read unlisted files."*). **NEVER use `TypeName: "self"`** for TSV/ProofFX/Audio subagents (avoids inheriting ~25K tokens of irrelevant skills/MCP schemas per turn).
>    - Always use `Model: "flash"` for TSV review, unified Visual Proof+FX, and routine Audio verification (escalate to `inherit` ONLY when `flash` flags heavy accent/ambiguous audio).
>    - **No micro-sharding**: combine `proof_p*` + `fx_align_p*` + `nonbot_ad_confirm` + `font_specimen` into **1 `sub-worker` Visual agent per episode**; write **sparse** `proof_decisions.json` (only `drop_edit`/`revise_edit`/`add_edit` — omitted rows default to `keep_edit`/`no_change`). For ≤ 3 audio clips on a movie, verify directly (or batch ≤ 10 clips across a 4-episode wave into **1 `sub-worker` Audio agent**).
>    - **Tiered `MediaResolution`**: use `"medium"` for layout/alignment/color checks (`fx_align_p*`, `fx_edges_p*`, `nonbot_ad_confirm_p*`, `val_first_mixed_protected.png`); reserve `"high"` strictly for small-glyph text checks (`proof_p*`, `font_specimen.png`, `val_edits_p*`). Skip `font_specimen.png` whenever `font_specimen_matches_season_baseline: true`.

---

## Review Modes (Ultra-Low-Token First)

| Mode | Use When | Est. Token Cost | What Runs Automatically (0 LLM Tokens) |
| --- | --- | --- | --- |
| **`review` (Default)** | Third-party / fansub / unverified subtitles (SUP, ASS, SRT) | **−92% to −97%** vs legacy vision | Cached RapidOCR + RapidOCR sync auto-anchors + 0-token gap/length/glitch/glossary/ngram-split pre-scan + 0-token diacritic/HTML autofixes + 0-token OCR space/punct false-positive filter + trivial-line filter + 0-token ad OCR (`suggested_strip_regions.json`) + pattern-deduped flagged FX check (`1–2 PNGs`) + **1–2 self-contained 900-line TSVs** (`Model: "flash"`) + compact `proof-sheet` (SUP) + tiered mono audio |
| **`spot`** | Trusted / already-calibrated subtitles | **−95% to −98%** | Full Stage 0 sync, style/recolor, ad-strip, FX protection, 0-token gap radar + **1 tiny 40-row TSV** (0 spot PNGs when RapidOCR installed; `--spot-vision` for 1–2 PNGs) in main context. Auto-blocks `SPOT_ESCALATE_TO_REVIEW` (`exit 2`) if `≥ 3` serious defects or `≥ 8%` defect rate |
| **`style-only`** | Fully trusted translation & timing | **−98%+** | Skips translation review; runs full sync, recolor/retypeset, ad-strip, FX protection & 5-Gate validation |
| **`full-vision` / `full`** | No RapidOCR or heavily stylized overlapping bitmaps | Baseline | Legacy 100% PNG sheets / 120-line JSON batches with mandatory `terms` reporting |

---

## Fast Path — Single Movie / Episode (4–5 Turns Total)

*(All commands below assume `<S>` is `<skill_dir>`, the folder containing this `SKILL.md`.)*

### Turn 1 — Macro Prepare (Stage 0 + Sync + Audit + Flagged FX Check in 1 Call)
```bash
python -B "<S>/sub_pipeline.py" prepare --video "<VIDEO>" --sub "<IN_SUB>" --scratch "<SCRATCH>" --review-mode review --strip-ads --json
```
*(Omit `--strip-ads` for Path A `.sup`; pass `--sup-stream <IDX>` instead of `--sub` for embedded PGS; pass `--glossary <G.json>` or `--review-mode spot|style-only` as needed. Automatically extracts ref & forced tracks, auto-syncs `GLOBAL_SHIFT`/`LINEAR_FPS` via RapidOCR anchors on SUP, auto-splits `flattened_mixed` frames, auto-detects split-bilingual ASS, classifies non-bottom ads into `suggested_strip_regions.json`, and runs flagged-only FX check.)*

- If `exit 2` (`SYNC_REVIEW_REQUIRED` / `NO_REFERENCE_SYNC_NEEDED`): resolve via `sub_sync.py` (`audio-sync --gss` or verified `proposed_segments.json`), then rerun `prepare --sub <synced> --skip-sync`.
- If `color_range == "HDR_PQ_LIKELY"`: STOP and report PQ nit warning before picking `--recolor-mode`.

### Turn 2 — Lightweight Translation Review (1–2 Self-Contained 900-Line TSVs)
- **`review` mode**: spawn **1 `sub-worker` (`Model: "flash"`) per TSV** (`audit.tsv_batches`; typically 1/episode, 1–2/film). Each worker reads **ONLY its `.tsv` file** in Turn 1 (all metadata, batch-filtered `GLOSSARY`, `SPLITS`, `SUP_OCR` noise rules, and output path live in `#` header comments!), then writes sparse defects (`edits` using bare `row_idx`, `inserts`, `terms: []`) AND calls `send_message` in Turn 2. Ignores obvious Path A RapidOCR artifacts (missing Chinese spaces/trailing punctuation, `一` for `-`, `·` for `……`, minor 1–2 char EN slips, blank `LOW_OCR` ZH verified by `proof-sheet`), keeps short dual-speaker lines on 1 ZH + 1 EN line (`- A  - B`, avoiding `\n` in both `zh` and `en`), and classifies audio tier:
  - **Tier 1 (0 audio)**: `typo | term | hk_tw_term | diacritic | punctuation | polish | wording | grammar`
  - **Tier 2 (audio required)**: `mistranslation | missing | disputed | semantic_conflict` + all `inserts` + all `FORCED` rows
- **`spot` mode**: inspect the single `B01_spot.tsv` directly in main context (0 subagents) and write `batches_out/B01_output.json`.

### Turn 3 — Coverage/Term Gate, SUP Bitmap Proof & Tiered Audio
```bash
python -B "<S>/pgs_audit.py" merge-batches --manifest "<REVIEW_BATCHES>" --out "<SCRATCH>/merged_findings.json" --disputed-out "<SCRATCH>/disputed_clips.json" --json
```
*(Auto-resolves `row_idx`, auto-merges 0-token `autofix_edits.json`, enforces 100% coverage & 0-token full-film glossary check, and enforces `SPOT_ESCALATE_TO_REVIEW`.)*

- **Path A SUP (`review` mode) — Mandatory Bitmap Proof FIRST** (eliminates OCR false positives before clipping audio):
  ```bash
  python -B "<S>/pgs_audit.py" proof-sheet "<ACTIVE_SUB>" --merged "<SCRATCH>/merged_findings.json" --audit-dir "<SCRATCH>/audit" --out-dir "<SCRATCH>/proof" --json
  ```
  In ONE batched visual turn (or **1 unified `sub-worker` (`Model: "flash"`)** per episode), inspect `proof_p*.png` (`high`) + `font_specimen.png` (`high`, skip if `font_specimen_matches_season_baseline: true`) + any `nonbot_ad_confirm_p*.png` / `fx_align_p*.png` (`medium`), and write **sparse** `<SCRATCH>/proof/proof_decisions.json` (ONLY `drop_edit` / `revise_edit` / `add_edit` — omitted rows default to `keep_edit`/`no_change`).
- **Tiered Audio (ONLY if `disputed_clips.json` has surviving items after `--proof-json`, typically 0–8 mono 16kHz clips)**:
  ```bash
  python -B "<S>/pgs_audit.py" clip "<VIDEO>" --sup "<ACTIVE_SUB>" --ref "<SCRATCH>/ref.srt" --from-json "<SCRATCH>/disputed_clips.json" --proof-json "<SCRATCH>/proof/proof_decisions.json" --out-dir "<SCRATCH>/clips" --json
  ```
  *(Omit `--proof-json` on Path B text subtitles. `A01_input.json` is 100% self-contained with surrounding `ref.srt` context, matched glossary, and exact output schema.)* Listen directly to `.mp3` clips (≤ 3 clips: main agent or unified worker; 4–10 clips: 1 `sub-worker` `flash`, never browsing other files; never guess from `ref.srt`; if host cannot stream audio, hand `audio_review_checklist.md` to user) and save verified results with `"audio_status": "agent_listened"` + `"heard_verbatim"` to `<SCRATCH>/clips/audio_batches_out/`.

### Turn 4 — Macro Finalize (Plan + Preflight + Build/Unify + 5-Gate + FX Diff + SHA-256 in 1 Call)
```bash
python -B "<S>/sub_pipeline.py" finalize --state "<SCRATCH>/pipeline_state.json" --out "<MEDIA_DIR>/<DELIVERABLE>.方正粗圆校对版.<sup|ass>" --strip-regions auto --json
```
*(Auto-picks `merged_findings.json`, `proof_decisions.json`, `audio_batches_out/`, `suggested_strip_regions.json`, and dynamic-range brightness via `--brightness auto|sdr|hdr|#RRGGBB` — HDR/DV videos auto-use `#B6B2B2` `Y=170` matching 4K UHD Blu-ray PGS `#B4B4B4`, SDR videos keep `#E8E4E4` `Y=213`; passes `--strict-audio` by default; pass `--retypeset-mode all_bottom_dialogue --retypeset-source <srt>` if `font_specimen.png` is non-方正粗圆, or `--to-sup` for Path B `.sup` delivery.)*
- Visually inspect `gate5_visual_sheets` from the FINAL deliverable; report technical `PASS` + SHA-256 + on-device player check pending.

---

## Multi-Episode TV Season Loop (Path C — 4-Episode Waves)

```bash
python -B "<S>/pgs_audit.py" season scan "<SEASON_DIR>" --out-dir "<SCRATCH>/season" --glossary "<SEED.json>" --json
# Run in 4-episode waves (NEVER borrow sync across episodes; pass --glossary "<SCRATCH>/season/season_glossary.json"):
# Wave shell 1: batch `sub_pipeline.py prepare` for E01..E04 -> 1 parallel turn of 4 `sub-worker` (flash) TSV agents
# Wave shell 2: batch `merge-batches` + `season rollup` + `proof-sheet` -> 1 parallel turn of 4 `sub-worker` (flash) Visual agents
# Wave audio:   batch `clip` -> 1 combined `sub-worker` (flash) Audio agent for all ≤10 disputed clips across the wave
# Wave shell 3: batch `sub_pipeline.py finalize` for E01..E04 -> repeat wave for E05..E08 (8 episodes in ~8-10 main turns)
python -B "<S>/pgs_audit.py" season rollup --manifest "<SCRATCH>/season/season_manifest.json" --episode S01E01 --merged "<SCRATCH>/season/S01E01/merged_findings.json" --json
python -B "<S>/pgs_audit.py" season check --manifest "<SCRATCH>/season/season_manifest.json" --json
```

---

## Module Reference (Direct Single-Step Overrides)

| Module | Key Subcommands / Flags |
| --- | --- |
| `sub_pipeline.py` | `prepare`, `finalize` (end-to-end macro orchestrator) |
| `pgs_audit.py` | `env`, `probe` (`--full-streams`), `extract-sup`, `extract-ref` (single-pass `--extra-stream`, `seconv→pgsrip→rapidocr`), `sheets` (`--review-mode`, `--spot-vision`, `--all-nonbot-png`, `--no-skip-trivial`, `--no-autofix`), `proof-sheet`, `merge-batches`, `clip` (`--proof-json`, mono 16kHz/48k, `volumedetect` silence check, `--with-pngs`), `build-plan`, `onset`, `season {scan,rollup,check}` |
| `sub_sync.py` | `diagnose` (RapidOCR auto-anchors on SUP + acoustic onset `ALIGNED_REF_PREROLL`), `sync` (affine / verified `--segments` `PiecewiseTimeline`), `audio-sync` (`alass→ffsubsync→VAD FFT`) |
| `pgs_fx_check.py` | `check` (`--render-mode flagged\|all`, `--ok-samples 2`, `--max-per-pattern 4`, `--shift-thresh-ms 150`, `--workers 4`), `split-mixed`, `diff` (`--plan`) |
| `pgs_patch.py` | `check-plan --strict-audio`, `build --strict-audio --validate`, `validate` (5-Gate) |
| `ass_unify.py` | `.ass/.ssa/.srt` unifier, `--strip-ads`, `--detect-split-bilingual`, `--preserve-overlap-an8`, `--export-batches`, `--plan --strict-audio --verify` |
| `sub_to_sup.py` | `.ass/.srt` → Blu-ray `.sup` (`--backend auto\|builtin\|super\|seconv`, `--validate`) |
| `pgs_core.py` / `sync_core/` | Binary PGS codec, cached RapidOCR, 0-token prescan/autofix/ad-classifier, exact `Fraction` sync engine |

### Optional Accelerators (`python -B "<S>/pgs_audit.py" env --json`)
- **`rapidocr-onnxruntime`** (`pip install rapidocr-onnxruntime` — enables 0-token SUP OCR, RapidOCR sync auto-anchors, 0-token ad classification & 0-PNG spot-check) · `libpgs` / `proofpgs` · `seconv` · `pgsrip` · `alass` · `ffsubsync` · `ass2bdnxml` + `SUPer`

### Reference Specification (On-Demand Only)
- [方正粗圆_GBK_样式参数与统一字幕规则.md](./方正粗圆_GBK_样式参数与统一字幕规则.md) — Full v2.8 visual style parameters, non-16:9 canvas math, Mainland China localization standards, and detailed 5-gate policy.
