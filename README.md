<div align="center">

<p>
  <strong>简体中文</strong> &nbsp;·&nbsp;
  <a href="README.en.md">English</a> &nbsp;·&nbsp;
  <a href="SKILL.md">Agent Skill (<code>SKILL.md</code>)</a> &nbsp;·&nbsp;
  <a href="方正粗圆_GBK_样式参数与统一字幕规则.md">样式与核验规范 v2.8</a>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-E11D48?style=flat-square" alt="License: MITNC-1.1"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-38BDF8?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Formats-SUP%2FPGS%20%C2%B7%20ASS%2FSSA%20%C2%B7%20SRT-34D399?style=flat-square" alt="Formats">
  <img src="https://img.shields.io/badge/Token%20Cost--90%25~98%25-FBBF24?style=flat-square" alt="Token Savings">
  <a href="SKILL.md"><img src="https://img.shields.io/badge/Agent%20Skill-SKILL.md-A78BFA?style=flat-square" alt="Agent Skill"></a>
</p>

<br>

<img src="assets/hero-zh.svg" alt="AI Subtitle Toolkit Hero Banner" width="100%">

</div>

<br>

> **面向读者说明**：本页为项目的可视化介绍与安装指南；如果你希望直接让 **AI Agent**（Antigravity / Claude Code / Codex / Cursor 等）执行字幕整理任务，请直接挂载本仓库根目录的 **[`SKILL.md`](SKILL.md)**（已按渐进披露与低冷启动 Token 优化，Agent 执行时无需阅读本介绍页）。

---

## 核心亮点

| 维度 | 核心能力 |
| :--- | :--- |
| **二进制无损 PGS 修补** | 针对蓝光 / Remux 的 `SUP/PGS` 图形字幕，只精准重渲染被修改的底部对白或调色板，**画面贴字、HUD、路牌、歌词、演职员表 100% 字节级原样保留**；自动识别并拆分单 ODS 压平混合帧。 |
| **极低 Token 架构** | 本地缓存 RapidOCR、RapidOCR 自动同步锚点、0-Token 漏句/乱码/CJK 译名分裂预筛、变音符/HTML 自动修复、0-Token 广告识别与仅异常集群 FX 核查，相比传统全图方案直降 **90%–98% Token**，全片交互压至 **4–5 轮**。 |
| **有理数精确时间轴同步** | 基于精确 `Fraction` 有理数回归 + Theil-Sen/MAD + 5,000 次 Bootstrap 置信区间，自动区分平移、标准帧率比例与分段剪辑跳变；配合中置声道声学起音（`onset`）交叉核验，杜绝误平移参考字幕提前（`ALIGNED_REF_PREROLL`）；无参考轨时自动回退音频同步（`alass → ffsubsync → VAD FFT`）。 |
| **全题材与多语种通用** | 自动识别多音轨片源的原声主轨与 `Forced` 轨（支持英语、国粤语、日语、韩语、欧陆语种等），自动保护非主语种外语切换台词并强制听音核验；支持 `Path C` 整季剧集**逐集独立同步 + 跨集统一译名注册表**。 |
| **严苛证据与防呆护栏** | `SUP` 修改后强制生成 1–2 张原始位图拼图（`proof-sheet`）消灭 OCR 误报；Tier-2 争议句与漏句强制提取单声道 16kHz 音轨并运行 `volumedetect` 静音幻觉雷达；自动识别视频 HDR/杜比视界（含 DV Profile 5）并分档降亮至 `#B6B2B2`（`Y=170`，对齐 4K UHD 蓝光原盘亮度，SDR 保持 `#E8E4E4`），同时防范原生 `HDR/PQ` 调色板误提亮。 |
| **源片只读与五道终验闸门** | 源视频与原始字幕**绝对只读**，全部中间产物隔离至外部 `--scratch` 目录；交付前必须通过全部 **5 道硬性校验闸门** + FX 像素差分并输出最终 `SHA-256` 指纹。 |

---

## 全流程架构与 4 轮宏流水线

<div align="center">
  <img src="assets/architecture-zh.svg" alt="AI Subtitle Toolkit Architecture and 4-Turn Macro Pipeline" width="100%">
</div>

<br>

工具集由 **22 个确定性 Python 模块**构成，通过宏编排器 `sub_pipeline.py` 将过去需要 ~18 轮交互的繁琐流程收束为 **4–5 轮零胶水代码工作流**：

- **Path A · `SUP / PGS` 图形字幕**：适用于蓝光原盘 / 4K UHD Remux 外挂或内封 PGS，走二进制无损混合修补（`pgs_core` + `pgs_patch` + `pgs_fx_check`），支持单句替换、全片重排（`all_bottom_dialogue`）、调色与区域清除。
- **Path B · `ASS / SSA / SRT` 文本字幕**：自动合并分轨双语、剥离字幕组跑马灯与广告署名、统一对白样式并完整保留卡拉 OK / 定位贴字 / 特效标签（`ass_unify`），可选通过 `sub_to_sup` 直接编译为规范蓝光 `.sup`。
- **Path C · 多集剧集整季编排**：通过 `pgs_audit.py season {scan, rollup, check}` 自动匹配剧集与外挂字幕，**严禁跨集借用时间轴偏移**，同时在整季维度实时汇聚并门禁人名/地名/专有名词译名一致性。

---

## 四档审阅模式与 Token 成本对比

<div align="center">
  <img src="assets/token-modes-zh.svg" alt="4 Review Modes and Token Efficiency Comparison" width="100%">
</div>

<br>

| 模式 | 适用场景 | 相对 Token 消耗 | 自动化与门禁保障 |
| :--- | :--- | :---: | :--- |
| **`review`（默认）** | 第三方字幕组 / 未经核验字幕（SUP / ASS / SRT） | **−92% ~ −97%** | 全片 100% 逐句校对（1–2 份 900 行自包含 TSV 并行 `Flash` 审阅 + 0-Token OCR 吞空/标点误报过滤）+ SUP 紧凑位图复核 + Tier-2 听音门禁 |
| **`spot`** | 已经过校准、可信度较高的成品字幕 | **−95% ~ −98%** | 完整同步/样式/去广告/FX 保护 + 1 份 40 行分层抽查 TSV（0 抽查图）；检出 `≥ 3` 处严重缺陷或缺陷率 `≥ 8%` 时自动熔断升级为 `review` |
| **`style-only`** | 完全信任翻译与时间轴，仅需统一样式与去广告 | **−98%+** | 跳过翻译审阅，完整执行同步校准、调色/重排、广告清除、FX 保护与五道硬性闸门核验 |
| **`full-vision`** | 无 RapidOCR 或强艺术字/重叠位图极端片源 | 基线（100%） | 回退全量 PNG 审阅拼图 / 120 行 JSON 批次，兼容极限视觉识别场景 |

<details>
<summary><strong>展开查看：6 层 0-Token 本地确定性底座如何消除无效消耗</strong></summary>

1. **增量磁盘缓存 RapidOCR (`ocr_cache.json`)**：按 `sup_sha256 + box_cfg` 建键，一次本地 ONNX 识别同时服务于同步锚点与全片审阅，无需让多模态大模型逐帧看图读字。
2. **RapidOCR 自动同步锚点**：在 SUP 上均匀采样最多 72 句底对白，通过单调最长递增子序列（LIS）自动匹配官方参考 `ref.srt`，无需人工截取数十张锚点确认图。
3. **0-Token 漏句 / 乱码 / CJK 译名分裂预筛**：在进入模型前直接标出遗漏时间窗、异常字数比、字符异常，以及基于 CJK 2–6 字高频聚类的跨批次/单集译名分裂词。
4. **0-Token 确定性自动修复 (`autofix_edits.json`)**：当原生文本参考轨与字幕仅差西文变音符（如 `ñ`、`é`）或残留 `<i>/<b>/<font>` 杂散 HTML 标签时，零成本自动生成补丁并在合并阶段生效。
5. **0-Token 非底区广告识别与简单句降噪**：对非底部区域自动运行 RapidOCR + 片头/片尾跑马灯位移特征识别，输出 `suggested_strip_regions.json`；安全跳过无争议 `Yeah/Okay` 等极短应答词。
6. **仅异常集群 FX 核查 + 单声道 16kHz 听音**：`pgs_fx_check` 默认仅对异常集群与少量抽样点渲染高精度叠合图（看图量直降 75%–90%）；`clip` 导出语音带单声道 MP3 并用 `volumedetect` 识别无声段参考轨幻觉。

</details>

---

## 统一字幕规范与五道硬性核验闸门

<div align="center">
  <img src="assets/style-gates-zh.svg" alt="Unified Style Spec and 5-Gate Verification" width="100%">
</div>

<br>

完整样式参数、大陆院线/简中官译校准原则、非 16:9 画布换算公式与边界策略详见 **[`方正粗圆_GBK_样式参数与统一字幕规则.md`](方正粗圆_GBK_样式参数与统一字幕规则.md)**（v2.8）。

<details>
<summary><strong>展开查看：16:9 逻辑画布等比例换算速查表（ASS）</strong></summary>

> 修改已有 ASS 时默认保持原 `PlayRes` 不变；若视频为 4K 而 ASS 逻辑画布仍为 `1920×1080`，仍按基准 `75 / 50` 填写，切勿盲目放大。

| 逻辑画布（16:9） | 中文字号 | 副语种字号 | 描边 / 阴影 | 左 / 右 / 下边距 |
| :--- | :---: | :---: | :---: | :---: |
| `1280×720` | `50` | `≈ 33.33` | `≈ 1.33` | `≈ 6.67` |
| **`1920×1080`（基准）** | **`75`** | **`50`** | **`2`** | **`10`** |
| `3840×2160` | `150` | `100` | `4` | `20` |

</details>

---

## 快速开始（作为 AI Agent Skill 使用）

### 1. 安装为 Agent Skill

支持 Antigravity、Claude Code、Codex、Cursor 等兼容 `SKILL.md` 规范的 AI Agent：

```bash
# 方式 A：通过 skills CLI 一键安装
npx skills add LI5ee3/ai-subtitle-toolkit

# 方式 B：直接克隆到你的全局或项目 Skills 目录
git clone https://github.com/LI5ee3/ai-subtitle-toolkit.git ~/.agents/skills/ai-subtitle-toolkit
```

### 2. 安装本地依赖

```bash
# 核心依赖（必需）
pip install -r requirements.txt

# 强烈推荐：本地 0-Token OCR 加速器（开启低 Token review / 0-PNG spot / 自动同步锚点）
pip install rapidocr-onnxruntime
```

同时确保本机已安装并在 `PATH` 中可用：
- **`ffmpeg` / `ffprobe`**（需内置 `libass` 滤镜）
- **`mkvmerge` / `mkvextract`**（MKVToolNix）
- **`方正粗圆_GBK.ttf`**（安装到系统字体目录，供 `libass` 渲染）
- *可选加速器*：`Subtitle Edit (seconv)`、`pgsrip`、`libpgs` / `proofpgs`、`alass`、`ffsubsync`、`ass2bdnxml` + `SUPer`

运行一条命令检查本机环境与可用加速器：

```bash
python -B pgs_audit.py env --json
```

### 3. 直接向你的 AI Agent 下达自然语言指令

挂载 `SKILL.md` 后，无需手写任何命令行参数，直接告诉 Agent 媒体目录和需求即可：

- **全片精校（默认 `review` 档）**：
  > 「用 `ai-subtitle-toolkit` 整理 `D:\Movies\Example.2160p.Remux` 里的外挂字幕，按方正粗圆规范统一并精校翻译和时间轴。」
- **可信字幕快速抽查（`spot` 档）**：
  > 「这份字幕已经校准过，用 `spot` 模式做时间轴核查、统一样式、去广告并抽查翻译质量。」
- **纯样式统一与去广告（`style-only` 档）**：
  > 「翻译和时间轴都不用改，按 `style-only` 模式统一成方正粗圆样式、清除字幕组跑马灯并转成蓝光 `.sup`。」
- **整季美剧/日漫批处理（`Path C`）**：
  > 「按整季模式处理 `D:\TV\Show.S01`，逐集独立同步时间轴并统一全季人名和专有名词译名。」

---

## 项目结构与模块速览

```text
ai-subtitle-toolkit/
├── SKILL.md                              # AI Agent 专用极简执行手册（渐进披露入口）
├── README.md                             # 简体中文可视化项目介绍（当前文档）
├── README.en.md                          # English visual project introduction
├── 方正粗圆_GBK_样式参数与统一字幕规则.md    # 完整 v2.8 视觉样式、本地化与 5-Gate 细则
├── sub_pipeline.py                       # 端到端宏编排器（prepare / finalize）
├── pgs_audit.py                          # 探针、提取、审阅导出、合并门禁、听音与剧集编排
├── pgs_core.py                           # 二进制 PGS 编解码、缓存 OCR、0-Token 预筛与广告分类
├── pgs_patch.py                          # 无损 PGS 混合修补器与 5-Gate 硬性校验引擎
├── pgs_fx_check.py                       # 非底区特效时空叠合核查、混合帧拆分与像素差分
├── sub_sync.py                           # RapidOCR 自动锚点同步、声学起音核验与音频兜底同步
├── sync_core/                            # 精确 Fraction 拟合、分段回归、格式解析与预览内核
├── ass_unify.py                          # ASS/SSA/SRT 统一、分轨双语合并、广告清除与核验
├── sub_to_sup.py                         # ASS/SRT → 蓝光 SUP 编译器（多后端 + 5-Gate）
├── assets/                               # 中英双语矢量视觉图表（SVG）
├── requirements.txt                      # Python 依赖清单
└── LICENSE                               # MITNC-1.1 开源协议
```

<details>
<summary><strong>展开查看：CLI 模块职责速查表（完整 Agent 调用约定请见 SKILL.md）</strong></summary>

| 模块 | 核心子命令与职责 |
| :--- | :--- |
| `sub_pipeline.py` | `prepare` / `finalize`：串联 Stage 0 探针、同步、审阅导出、FX 核查、修补/统一与 5-Gate 终验 |
| `pgs_audit.py` | `env`, `probe`, `extract-sup`, `extract-ref`, `sheets`, `proof-sheet`, `merge-batches`, `clip`, `build-plan`, `onset`, `season {scan,rollup,check}` |
| `sub_sync.py` | `diagnose`, `sync`, `audio-sync`（`Fraction` 精确回归 / `PiecewiseTimeline` / `alass → ffsubsync → VAD FFT`） |
| `pgs_fx_check.py` | `check`（`--render-mode flagged\|all`）, `split-mixed`, `diff`（支持 `--plan` 自动读取清除区域） |
| `pgs_patch.py` | `check-plan --strict-audio`, `build --strict-audio --validate`, `validate`（5-Gate 校验） |
| `ass_unify.py` | `.ass/.ssa/.srt` 样式统一、`--strip-ads`、`--detect-split-bilingual`、`--export-batches`、`--plan --verify` |
| `sub_to_sup.py` | `.ass/.srt` 编译至蓝光 `.sup`（`--backend auto\|builtin\|super\|seconv`，`--validate`） |
| `pgs_core.py` / `sync_core/` | 二进制 PGS 编解码底层、RapidOCR 缓存、0-Token 预筛/自动修复与有理数同步算法库 |

</details>

---

## 开源协议

本项目采用 **MIT + No Capture License (`MITNC-1.1`)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.1`），详见 [LICENSE](LICENSE)。
