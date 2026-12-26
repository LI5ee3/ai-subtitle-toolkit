<div align="center">

<p>
  <a href="README.md">简体中文</a> &nbsp;·&nbsp;
  <strong>English</strong> &nbsp;·&nbsp;
  <a href="SKILL.md">Agent Skill (<code>SKILL.md</code>)</a> &nbsp;·&nbsp;
  <a href="方正粗圆_GBK_样式参数与统一字幕规则.md">Style &amp; Verification Spec v2.8 (ZH)</a>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-E11D48?style=flat-square" alt="License: MITNC-1.1"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-38BDF8?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Formats-SUP%2FPGS%20%C2%B7%20ASS%2FSSA%20%C2%B7%20SRT-34D399?style=flat-square" alt="Formats">
  <img src="https://img.shields.io/badge/Token%20Cost--90%25~98%25-FBBF24?style=flat-square" alt="Token Savings">
  <a href="SKILL.md"><img src="https://img.shields.io/badge/Agent%20Skill-SKILL.md-A78BFA?style=flat-square" alt="Agent Skill"></a>
</p>

<br>

<img src="assets/hero-en.svg" alt="AI Subtitle Toolkit Hero Banner" width="100%">

</div>

<br>

> **Note for AI Agents vs. Humans**: This README is the visual project overview and installation guide for humans. For autonomous AI Agents (Antigravity, Claude Code, Codex, Cursor, etc.), load **[`SKILL.md`](SKILL.md)** directly — it is engineered for minimal cold-start context and progressive disclosure so Agents never need to parse this page.

---

## Key Highlights

| Pillar | What It Does |
| :--- | :--- |
| **Binary-Lossless PGS Patching** | For Blu-ray / 4K UHD Remux `SUP/PGS` bitmap subtitles, only edited bottom dialogues or palettes are re-rendered — **on-screen signs, HUDs, lyrics, karaoke, and official credits stay 100% byte-identical**. Automatically detects and splits flattened single-ODS mixed frames. |
| **Ultra-Low-Token Architecture** | Cached local RapidOCR, RapidOCR sync auto-anchors, 0-token gap/glitch/CJK term-split pre-scanning, 0-token diacritic/HTML autofixes, 0-token ad classification, and flagged-only FX checks slash token spend by **90%–98%** vs. legacy vision pipelines and compress a full film into **4–5 turns**. |
| **Exact Rational Timeline Sync** | Exact `Fraction` regression + Theil-Sen/MAD + 5,000× Bootstrap CIs distinguish pure shifts, standard FPS ratios, and piecewise reel cuts; center-channel acoustic onset cross-checks prevent false shifts on `ALIGNED_REF_PREROLL` tracks; audio-only fallback (`alass → ffsubsync → VAD FFT`) handles reference-free media. |
| **Universal Across Genres & TV Seasons** | Automatically detects original audio language and `Forced` tracks across multilingual Remuxes (English, Mandarin/Cantonese, Japanese, Korean, European cinema) and enforces audio checks on foreign-speech switches. `Path C` manages full TV seasons with **independent per-episode sync + cross-episode glossary enforcement**. |
| **Evidence-First Proof & Safety Guards** | Mandatory 1–2 PNG bitmap `proof-sheet` eliminates OCR false positives on `SUP`; Tier-2 disputed lines & inserts require mono 16kHz audio review paired with `volumedetect` silence-hallucination detection; auto-detects HDR10/HDR10+/HLG/Dolby Vision (including DV Profile 5) and tiers subtitle fill to `#B6B2B2` (`Y=170`, matching 4K UHD Blu-ray PGS `#B4B4B4` while keeping SDR at `#E8E4E4`), alongside `HDR/PQ` palette protection. |
| **Read-Only Media & 5-Gate Sign-Off** | Source videos and original subtitles are **strictly read-only**; all scratch files live in an isolated external `--scratch` directory. Deliverables must clear all **5 deterministic verification gates** + before/after FX pixel diff and report a final `SHA-256` digest. |

---

## Architecture & 4-Turn Macro Pipeline

<div align="center">
  <img src="assets/architecture-en.svg" alt="AI Subtitle Toolkit Architecture and 4-Turn Macro Pipeline" width="100%">
</div>

<br>

Powered by **22 deterministic Python modules**, the macro orchestrator `sub_pipeline.py` collapses what used to take ~18 manual agent turns into a **4–5 turn, zero-glue-code workflow**:

- **Path A · `SUP / PGS` Bitmaps**: Binary-lossless hybrid patching for Blu-ray / Remux PGS (`pgs_core` + `pgs_patch` + `pgs_fx_check`), supporting targeted line edits, full bottom-dialogue retypesetting (`all_bottom_dialogue`), palette recoloring, and region stripping.
- **Path B · `ASS / SSA / SRT` Text**: Unifies dialogue styles, auto-merges split bilingual events, strips fansub marquees/credits while protecting karaoke, vector drawings, and positioned signs (`ass_unify`), and optionally compiles straight to Blu-ray `.sup` via `sub_to_sup`.
- **Path C · Multi-Episode TV Seasons**: Orchestrated via `pgs_audit.py season {scan, rollup, check}` — **never borrows timeline offsets across episodes**, while tracking and gating character/location terminology across the entire season.

---

## Review Modes & Token Efficiency

<div align="center">
  <img src="assets/token-modes-en.svg" alt="4 Review Modes and Token Efficiency Comparison" width="100%">
</div>

<br>

| Mode | Best For | Est. Token Savings | Automation & Quality Gates |
| :--- | :--- | :---: | :--- |
| **`review` (Default)** | Third-party / fansub / unverified subtitles (`SUP`, `ASS`, `SRT`) | **−92% to −97%** | 100% full-film coverage across 1–2 self-contained 900-line TSVs (`Flash` subagents) + 0-token OCR space/punct false-positive filter + compact SUP bitmap proof + Tier-2 audio gate |
| **`spot`** | Trusted / already-calibrated subtitles | **−95% to −98%** | Full sync, recolor/retypeset, ad-strip & FX protection + 1 stratified 40-row TSV (0 spot PNGs); auto-escalates (`SPOT_ESCALATE_TO_REVIEW`) if `≥ 3` serious defects or `≥ 8%` defect rate |
| **`style-only`** | Fully trusted translation & timing | **−98%+** | Skips translation review; runs full sync, styling, ad-stripping, FX protection & 5-Gate validation |
| **`full-vision`** | No RapidOCR or heavily stylized overlapping bitmaps | Baseline (`100%`) | Legacy 100% PNG sheets / 120-line JSON batches for extreme visual edge cases |

<details>
<summary><strong>Expand: Inside the 6-Layer 0-Token Local Automation Stack</strong></summary>

1. **Incremental Disk-Cached RapidOCR (`ocr_cache.json`)**: Keyed by `sup_sha256 + box_cfg`, running one local ONNX pass reused across both sync anchoring and translation review — eliminating 100% of routine dialogue vision tokens.
2. **RapidOCR Sync Auto-Anchors**: Samples up to 72 distributed PGS bottom dialogues and aligns unique normalized cues monotonically (LIS) against text `ref.srt`, eliminating manual visual-anchor PNG sweeps.
3. **0-Token Gap / Glitch / CJK N-Gram Split Pre-Scan**: Flags missing time windows, length anomalies, encoding glitches, and cross-batch / single-episode terminology splits before any LLM sees the text.
4. **0-Token Deterministic Autofixes (`autofix_edits.json`)**: Automatically restores missing Latin diacritics (`ñ`, `é`) against native text references and removes stray HTML tags (`<i>/<b>/<font>`) at zero token cost.
5. **0-Token Ad/Marquee OCR & Trivial-Line Filter**: Scans non-bottom regions with RapidOCR + opening/ending marquee motion heuristics to synthesize `suggested_strip_regions.json`, while safely filtering uncontested interjections (`Yeah/Okay`).
6. **Flagged-Only FX Check & Mono 16kHz Audio**: `pgs_fx_check` renders high-res overlay PNGs only for flagged clusters plus a small distributed OK sample (−75% to −90% FX PNGs); `clip` encodes speech-band mono MP3s and runs `ffmpeg volumedetect` to catch silent reference hallucinations.

</details>

---

## Unified Style Spec & 5-Gate Verification

<div align="center">
  <img src="assets/style-gates-en.svg" alt="Unified Style Spec and 5-Gate Hard Verification" width="100%">
</div>

<br>

For complete visual typography standards, Mainland Chinese localization rules, non-16:9 canvas formulas, and edge-case policies, see **[`方正粗圆_GBK_样式参数与统一字幕规则.md`](方正粗圆_GBK_样式参数与统一字幕规则.md)** (v2.8).

<details>
<summary><strong>Expand: 16:9 Logical Canvas Scaling Reference (ASS)</strong></summary>

> Keep existing ASS `PlayRes` unchanged by default; if the video is 4K while the ASS script uses a `1920×1080` logical canvas, stay on the `75 / 50` baseline instead of scaling up to 4K values.

| Logical Canvas (16:9) | Primary ZH Size | Secondary Sub Size | Outline / Shadow | Margin L / R / V |
| :--- | :---: | :---: | :---: | :---: |
| `1280×720` | `50` | `≈ 33.33` | `≈ 1.33` | `≈ 6.67` |
| **`1920×1080` (Baseline)** | **`75`** | **`50`** | **`2`** | **`10`** |
| `3840×2160` | `150` | `100` | `4` | `20` |

</details>

---

## Quick Start (Use as an AI Agent Skill)

### 1. Install as an Agent Skill

Compatible with Antigravity, Claude Code, Codex, Cursor, and any host supporting the `SKILL.md` standard:

```bash
# Option A: Install via the Agent Skills CLI
npx skills add LI5ee3/ai-subtitle-toolkit

# Option B: Clone directly into your global or project skills directory
git clone https://github.com/LI5ee3/ai-subtitle-toolkit.git ~/.agents/skills/ai-subtitle-toolkit
```

### 2. Install Local Dependencies

```bash
# Required core Python dependencies
pip install -r requirements.txt

# Strongly recommended: 0-token local ONNX OCR accelerator (unlocks review / 0-PNG spot / auto-anchors)
pip install rapidocr-onnxruntime
```

Ensure the following system tools & font are available on `PATH` / installed locally:
- **`ffmpeg` / `ffprobe`** (compiled with `libass`)
- **`mkvmerge` / `mkvextract`** (MKVToolNix)
- **`方正粗圆_GBK.ttf`** (installed as a system font for `libass` rendering)
- *Optional accelerators*: `Subtitle Edit (seconv)`, `pgsrip`, `libpgs` / `proofpgs`, `alass`, `ffsubsync`, `ass2bdnxml` + `SUPer`

Verify your local toolchain in one command:

```bash
python -B pgs_audit.py env --json
```

### 3. Prompt Your AI Agent Directly

Once `SKILL.md` is mounted, simply give your Agent the target folder and desired mode in plain language:

- **Full-Film Proofreading (Default `review` mode)**:
  > "Use `ai-subtitle-toolkit` to sync, proofread, unify style, and verify the external subtitle in `/media/Movies/Example.2160p.Remux`."
- **Fast Stratified Spot-Check (`spot` mode)**:
  > "This subtitle is already calibrated — run `spot` mode to verify timing, unify style, strip ads, and spot-check translation quality."
- **Style & Ad-Strip Only (`style-only` mode)**:
  > "Keep the translation and timing as-is; run `style-only` to unify to the `方正粗圆_GBK` spec, strip fansub marquees, and export a Blu-ray `.sup`."
- **Full TV Season Batch (`Path C`)**:
  > "Process `/media/TV/Show.S01` as a season: calibrate each episode independently and enforce consistent character/location names across all episodes."

---

## Repository Structure & Module Map

```text
ai-subtitle-toolkit/
├── SKILL.md                              # Lean AI Agent execution runbook (progressive-disclosure entry)
├── README.md                             # Simplified Chinese visual project showcase
├── README.en.md                          # English visual project showcase (this file)
├── 方正粗圆_GBK_样式参数与统一字幕规则.md    # Full v2.8 visual style, localization & 5-Gate policy spec
├── sub_pipeline.py                       # End-to-end macro orchestrator (prepare / finalize)
├── pgs_audit.py                          # Probe, extraction, review export, merge gates, audio & season CLI
├── pgs_core.py                           # Binary PGS codec, cached RapidOCR, 0-token prescan & ad classifier
├── pgs_patch.py                          # Lossless PGS hybrid patcher & 5-Gate verification engine
├── pgs_fx_check.py                       # Non-bottom FX overlay check, mixed-frame splitter & pixel diff
├── sub_sync.py                           # RapidOCR auto-anchor sync, acoustic onset check & audio fallback
├── sync_core/                            # Exact Fraction fitting, piecewise regression & format parsers
├── ass_unify.py                          # ASS/SSA/SRT unifier, split-bilingual merge, ad strip & verifier
├── sub_to_sup.py                         # ASS/SRT → Blu-ray SUP compiler (multi-backend + 5-Gate)
├── assets/                               # Localized vector visual diagrams (SVG)
├── requirements.txt                      # Python package dependencies
└── LICENSE                               # MITNC-1.1 license text
```

<details>
<summary><strong>Expand: Module Quick Reference (see SKILL.md for complete Agent CLI conventions)</strong></summary>

| Module | Primary Subcommands & Responsibilities |
| :--- | :--- |
| `sub_pipeline.py` | `prepare` / `finalize`: chains Stage 0 probe, sync, review export, FX check, patching/unification & 5-Gate validation |
| `pgs_audit.py` | `env`, `probe`, `extract-sup`, `extract-ref`, `sheets`, `proof-sheet`, `merge-batches`, `clip`, `build-plan`, `onset`, `season {scan,rollup,check}` |
| `sub_sync.py` | `diagnose`, `sync`, `audio-sync` (exact `Fraction` regression / `PiecewiseTimeline` / `alass → ffsubsync → VAD FFT`) |
| `pgs_fx_check.py` | `check` (`--render-mode flagged\|all`), `split-mixed`, `diff` (reads `strip_regions` automatically via `--plan`) |
| `pgs_patch.py` | `check-plan --strict-audio`, `build --strict-audio --validate`, `validate` (5-Gate suite) |
| `ass_unify.py` | `.ass/.ssa/.srt` unifier, `--strip-ads`, `--detect-split-bilingual`, `--export-batches`, `--plan --verify` |
| `sub_to_sup.py` | `.ass/.srt` → Blu-ray `.sup` compiler (`--backend auto\|builtin\|super\|seconv`, `--validate`) |
| `pgs_core.py` / `sync_core/` | Binary PGS codec, RapidOCR disk cache, 0-token prescan/autofix & exact rational timeline engine |

</details>

---

## License

Licensed under the **MIT + No Capture License (`MITNC-1.1`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
