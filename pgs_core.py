"""pgs_core.py — Universal PGS/SUP binary engine, BT.709 color unification,
mixed-frame palette isolation, pixel-hash deduplication, and libass RGBA renderer.

Designed around the 方正粗圆_GBK subtitle specification:
- Canvas baseline: 1920x1080 (auto-scaled proportionally for other 16:9 canvases)
- Font: 方正粗圆_GBK (PostScript FZY4K--GBK1-0), Chinese 75 / Secondary 50 ({\fs50})
- Fill: SDR `#E8E4E4` -> RGB (232,228,228) -> BT.709 (Y=213, Cr=130, Cb=128);
        HDR/DV auto `#B6B2B2` -> RGB (182,178,178) -> BT.709 (Y=171, Cr=129, Cb=128, matching 4K UHD BD PGS)
- Outline & Shadow: #000000 -> BT.709 (Y=16, Cr=128, Cb=128), Outline=2, Shadow=2, MarginV=10
- libass rendering header ALWAYS sets `YCbCr Matrix: None` with `ass=...:alpha=1`.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import unicodedata
sys.dont_write_bytecode = True
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TARGET_RGB = (232, 228, 228)      # #E8E4E4 (SDR default, BT.709 Y=213)
HDR_TARGET_RGB = (182, 178, 178)  # #B6B2B2 (HDR/DV auto, BT.709 Y=171, matching UHD Blu-ray PGS)
STYLE_NAME = "统一对白"
EXIT_OK = 0
EXIT_BLOCKED = 2
EXIT_ENV_ERROR = 3
_FFMPEG_LIBASS_CACHE: Dict[str, bool] = {}
_CENTERLESS_LAYOUTS = {"mono", "stereo", "2.1", "quad", "4.0"}


def fmt_num(v: float) -> str:
    r = round(v, 2)
    return str(int(r)) if r == int(r) else f"{r:.2f}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(win_long_path(path)).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def emit_agent_json(payload: Dict[str, Any]) -> None:
    """Emit a single machine-readable JSON document to stdout for AI Agent consumption."""
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def fail_agent(
    json_mode: bool,
    error_code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
    next_actions: Optional[List[str]] = None,
    exit_code: int = EXIT_BLOCKED,
) -> None:
    """Exit deterministically with structured JSON (when --json) or concise stderr report."""
    if json_mode:
        emit_agent_json({
            "status": "ENV_ERROR" if exit_code == EXIT_ENV_ERROR else "BLOCKED",
            "error_code": error_code,
            "message": message,
            "details": details or {},
            "next_actions": next_actions or [],
        })
    else:
        print(f"[{error_code}] {message}", file=sys.stderr)
        if details:
            print(json.dumps(details, ensure_ascii=False, indent=2), file=sys.stderr)
        if next_actions:
            print("Next actions:", file=sys.stderr)
            for act in next_actions:
                print(f"  - {act}", file=sys.stderr)
    sys.exit(exit_code)


_MISSING_PY_PKGS: List[str] = []
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
    _MISSING_PY_PKGS.append("numpy")
try:
    from PIL import Image, ImageFont
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    _MISSING_PY_PKGS.append("pillow")

if _MISSING_PY_PKGS:
    _want_json = "--json" in sys.argv
    fail_agent(
        _want_json,
        error_code="MISSING_PYTHON_PACKAGE",
        message=f"Required Python package(s) not installed in {sys.executable}: {', '.join(_MISSING_PY_PKGS)}",
        details={"missing_packages": _MISSING_PY_PKGS, "python": sys.executable},
        next_actions=[f"{sys.executable} -m pip install {' '.join(_MISSING_PY_PKGS)}"],
        exit_code=EXIT_ENV_ERROR,
    )


def win_long_path(path: str | Path) -> str:
    """Return a Win32 extended-length path (`\\\\?\\...`) when running on Windows with path >= 248 chars."""
    p_str = str(Path(path).resolve())
    if os.name == "nt" and len(p_str) >= 248 and not p_str.startswith("\\\\?\\"):
        if p_str.startswith("\\\\"):
            return "\\\\?\\UNC\\" + p_str[2:]
        return "\\\\?\\" + p_str
    return p_str


def check_win_path_length(path: str | Path, warn_len: int = 248) -> Optional[dict]:
    """Check if a path approaches or exceeds Windows MAX_PATH (260 chars)."""
    if os.name != "nt":
        return None
    p = Path(path).resolve()
    plen = len(str(p))
    if plen < warn_len:
        return None
    over = plen >= 260
    max_stem = max(16, 240 - len(str(p.parent)) - len(p.suffix) - 1)
    suggested_name = p.stem[:max_stem].rstrip(" .-_") + p.suffix
    return {
        "code": "WIN_PATH_OVER_MAX_PATH" if over else "WIN_PATH_NEAR_MAX_PATH",
        "path": str(p),
        "length": plen,
        "limit": 260,
        "suggested_short_path": str(p.parent / suggested_name),
        "message": (
            f"Windows path length is {plen} chars (limit 260); external Win32 tools like mkvmerge/ffprobe "
            f"may fail unless staged to a shorter temp path or given a shorter filename."
        ),
    }


def stage_short_path_for_tool(src: Path, scratch_dir: Path, stage_name: str = "staged_input.sup") -> Tuple[Path, bool]:
    """Copy `src` to a short scratch path on Windows when `len(src) >= 248` so Win32 CLIs avoid MAX_PATH errors."""
    if os.name == "nt" and len(str(src.resolve())) >= 248:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        dst = scratch_dir / stage_name
        shutil.copyfile(win_long_path(src), str(dst))
        return dst, True
    return src, False


def find_transparent_gap(
    od: dict,
    pal: Dict[int, Tuple[int, int, int, int]],
    base_y: int,
    search_y_min: int,
    search_y_max: int,
    min_gap: int = 12,
) -> Optional[Tuple[int, int]]:
    """Find largest 100%-transparent horizontal row band overlapping [search_y_min, search_y_max]."""
    grid = decode_rle_grid(od["rle"], od["w"], od["h"])
    a_lut = np.array([pal.get(i, (16, 128, 128, 0))[3] for i in range(256)], dtype=np.uint8)
    row_nonempty = np.any(a_lut[grid] > 0, axis=1)
    best = None
    in_gap = False
    g0 = 0
    for dy, nonempty in enumerate(row_nonempty.tolist()):
        sy = base_y + dy
        if not nonempty:
            if not in_gap:
                in_gap = True
                g0 = sy
        elif in_gap:
            a, b = g0, sy - 1
            if (b - a + 1) >= min_gap and b >= search_y_min and a <= search_y_max:
                if best is None or (b - a) > (best[1] - best[0]):
                    best = (a, b)
            in_gap = False
    return best


def find_flattened_mixed_events(pgs: "FastPgs", box_cfg: Optional[dict] = None, min_gap: int = 12) -> List[dict]:
    """Detect single-ODS events that truly flatten upper FX + bottom dialogue into one bitmap.
    Auto-calibrates bottom dialogue y1/y2 baseline from pure bottom dialogues in the SUP and verifies
    a 100%-transparent horizontal gap (>= min_gap px) separating the upper FX and bottom dialogue.
    """
    cfg = dict(DEFAULT_DIALOGUE_BOX)
    if box_cfg:
        cfg.update(box_cfg)
    ch = pgs.canvas[1]
    scale = ch / 1080.0

    bot_y1s: List[int] = []
    bot_y2s: List[int] = []
    for ev in pgs.events:
        bot_o, _ = partition_event_objs(ev, cfg, canvas_h=ch)
        if not bot_o:
            continue
        boxes = [obj_bbox(r, od) for r, od in bot_o]
        bot_y1s.append(min(b[1] for b in boxes))
        bot_y2s.append(max(b[1] + b[3] for b in boxes))
    if len(bot_y1s) >= 20:
        dlg_y1 = int(np.percentile(bot_y1s, 5)) - int(round(15 * scale))
        dlg_y2_min = int(np.percentile(bot_y2s, 5)) - int(round(20 * scale))
    else:
        dlg_y1 = int(round(max(cfg.get("y_min", 860), 920) * scale))
        dlg_y2_min = int(round(max(cfg.get("y2_min", 920), 1020) * scale))

    hits = []
    for ev in pgs.events:
        if len(ev["objs"]) != 1:
            continue
        bot_o, _ = partition_event_objs(ev, cfg, canvas_h=ch)
        if bot_o:
            continue
        r, od = ev["objs"][0]
        x, y, w, h = obj_bbox(r, od)
        y2 = y + h
        st = ev["start"] / 90000.0
        if not (y < dlg_y1 and y2 >= dlg_y2_min):
            continue
        best_gap = find_transparent_gap(
            od, ev["pal"], y,
            max(y + 8, dlg_y1 - int(round(160 * scale))),
            min(y2 - 8, dlg_y1 + int(round(30 * scale))),
            min_gap=min_gap,
        )
        if best_gap is not None:
            hits.append({
                "ev_id": ev["id"],
                "start_sec": round(st, 3),
                "tc": fmt_tc(st),
                "bbox": [x, y, w, h],
                "transparent_gap_y": [best_gap[0], best_gap[1]],
            })
    return hits


def ensure_utf8_console() -> None:
    """Prevent UnicodeEncodeError on Windows CP936/GBK consoles when printing CJK/accents/symbols."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escape a filesystem path for single-quoted ffmpeg filter arguments (Windows + macOS/Linux).
    Use inside single quotes: `ass='<escaped>':fontsdir='<escaped>'`.
    Handles Windows drive colons (`D:/...`), spaces, brackets `[4K]`, and apostrophes (`'`).
    """
    s = str(path).replace("\\", "/")
    # Escape characters parsed by libavfilter option parser inside single-quoted graph tokens
    s = s.replace(":", "\\:")
    s = s.replace("'", "'\\\\\\''")
    return s


def rgb_to_ycbcr709(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """Convert 8-bit RGB to BT.709 limited-range (Y, Cr, Cb) used in PGS PDS."""
    Y = int(round(16 + (219.0 / 255.0) * (0.2126 * r + 0.7152 * g + 0.0722 * b)))
    Cb = int(round(128 + (224.0 / 255.0) * (-0.114572 * r - 0.385428 * g + 0.5 * b)))
    Cr = int(round(128 + (224.0 / 255.0) * (0.5 * r - 0.454153 * g - 0.045847 * b)))
    return (max(16, min(235, Y)), max(16, min(240, Cr)), max(16, min(240, Cb)))


def ycbcr709_to_rgb(y: int, cr: int, cb: int) -> Tuple[int, int, int]:
    """Convert BT.709 limited-range (Y, Cr, Cb) to 8-bit RGB."""
    yy = (y - 16) * 298.082 / 256.0
    c_r = cr - 128
    c_b = cb - 128
    r = int(max(0, min(255, round(yy + 459.766 * c_r / 256.0))))
    g = int(max(0, min(255, round(yy - 54.597 * c_b / 256.0 - 136.425 * c_r / 256.0))))
    b = int(max(0, min(255, round(yy + 540.775 * c_b / 256.0))))
    return (r, g, b)


def ycbcr709_to_rgb(y: int, cr: int, cb: int) -> Tuple[int, int, int]:
    """Convert limited-range BT.709 (Y, Cr, Cb) back to sRGB 8-bit tuple."""
    r = 1.16438356 * (y - 16) + 1.79274107 * (cr - 128)
    g = 1.16438356 * (y - 16) - 0.21324861 * (cb - 128) - 0.53290933 * (cr - 128)
    b = 1.16438356 * (y - 16) + 2.11240179 * (cb - 128)
    return (
        max(0, min(255, int(round(r)))),
        max(0, min(255, int(round(g)))),
        max(0, min(255, int(round(b)))),
    )


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def rgb_to_ass_bgr(rgb: Tuple[int, int, int]) -> str:
    return f"&H00{rgb[2]:02X}{rgb[1]:02X}{rgb[0]:02X}"


def resolve_target_rgb(spec: Any = None, is_hdr: bool = False) -> Tuple[int, int, int]:
    """Resolve target dialogue fill color from preset ('auto'|'sdr'|'hdr'|'uhd'|'dv'), '#RRGGBB', or [R,G,B]."""
    if spec is None:
        return HDR_TARGET_RGB if is_hdr else TARGET_RGB
    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        return tuple(max(0, min(255, int(v))) for v in spec)  # type: ignore[return-value]
    s = str(spec).strip().lower()
    if not s or s == "auto":
        return HDR_TARGET_RGB if is_hdr else TARGET_RGB
    if s == "sdr":
        return TARGET_RGB
    if s in ("hdr", "uhd", "dv", "dolby_vision"):
        return HDR_TARGET_RGB
    m = re.fullmatch(r"#?([0-9a-f]{6})", s)
    if m:
        hx = m.group(1)
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
    raise ValueError(f"Unsupported target_rgb specification: {spec!r} (expected auto|sdr|hdr|#RRGGBB)")


def detect_video_hdr(v_streams: Sequence[dict]) -> Tuple[bool, str]:
    """Detect HDR10 / HDR10+ / HLG / Dolby Vision (including DV Profile 5 without transfer tag)."""
    for v in v_streams:
        xfer = str(v.get("color_transfer") or "").strip().lower()
        if xfer in ("smpte2084", "arib-std-b67"):
            return True, xfer
        raw_sd = list(v.get("side_data") or []) + [
            d.get("side_data_type") if isinstance(d, dict) else d for d in (v.get("side_data_list") or [])
        ]
        for sd in raw_sd:
            sdl = str(sd or "").lower()
            if any(k in sdl for k in ("dovi", "dolby vision", "hdr dynamic", "mastering display", "content light level")):
                return True, str(sd)
    return False, "sdr"


TARGET_Y, TARGET_CR, TARGET_CB = rgb_to_ycbcr709(*TARGET_RGB)  # (213, 130, 128)
HDR_TARGET_Y, HDR_TARGET_CR, HDR_TARGET_CB = rgb_to_ycbcr709(*HDR_TARGET_RGB)  # (170, 130, 128)


# ------------------ Environment helpers ------------------
def find_default_font_dir() -> str:
    """Locate the directory containing 方正粗圆_GBK.ttf if available."""
    candidates = [
        Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
        Path("C:/Windows/Fonts"),
        Path.home() / "Library/Fonts",
        Path("/Library/Fonts"),
        Path.home() / ".local/share/fonts",
        Path("/usr/share/fonts"),
    ]
    for d in candidates:
        if d.is_dir():
            for pat in ("*方正粗圆*", "*FZY4K*", "*FZCuYuan*"):
                if list(d.glob(pat)):
                    return str(d)
    for d in candidates:
        if d.is_dir():
            return str(d)
    return "."


def _ffmpeg_has_libass(ffmpeg_bin: str) -> bool:
    if ffmpeg_bin in _FFMPEG_LIBASS_CACHE:
        return _FFMPEG_LIBASS_CACHE[ffmpeg_bin]
    try:
        r = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        ok = bool(re.search(r"\bass\b", r.stdout))
    except Exception:
        ok = False
    _FFMPEG_LIBASS_CACHE[ffmpeg_bin] = ok
    return ok


def find_ffmpeg(need_libass: bool = False, explicit: Optional[str] = None) -> str:
    """Locate ffmpeg across Windows, macOS (preferring ffmpeg-full when libass is required), and Linux."""
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(which_ff)
    if sys.platform == "darwin":
        candidates.extend([
            "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
            "/usr/local/opt/ffmpeg-full/bin/ffmpeg",
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
        ])
    elif os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates.extend([
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
            str(Path(local_app) / "Microsoft/WinGet/Links/ffmpeg.exe") if local_app else "",
        ])
    else:
        candidates.extend(["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"])

    seen = set()
    uniq = []
    for c in candidates:
        if not c or c in seen:
            continue
        seen.add(c)
        if Path(c).is_file():
            uniq.append(c)

    if need_libass:
        for c in uniq:
            if _ffmpeg_has_libass(c):
                return c
    if uniq:
        return uniq[0]
    return "ffmpeg"


def find_ffprobe(explicit: Optional[str] = None) -> str:
    """Locate ffprobe across Windows, macOS, and Linux."""
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("ffprobe")
    if found:
        return found
    for p in (
        "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe",
        "/usr/local/opt/ffmpeg-full/bin/ffprobe",
        "/opt/homebrew/bin/ffprobe",
        "/usr/local/bin/ffprobe",
        r"C:\ffmpeg\bin\ffprobe.exe",
        r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
        "/usr/bin/ffprobe",
    ):
        if Path(p).is_file():
            return p
    return "ffprobe"


def _find_cli(names: Sequence[str], explicit: Optional[str] = None, extra_paths: Sequence[str | Path] = ()) -> Optional[str]:
    if explicit and Path(explicit).is_file():
        return explicit
    for nm in names:
        found = shutil.which(nm)
        if found:
            return found
    for p in extra_paths:
        if p and Path(p).is_file():
            return str(p)
    return None


def _exe(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def find_mkvmerge(explicit: Optional[str] = None) -> Optional[str]:
    return _find_cli(("mkvmerge",), explicit, (
        r"C:\Program Files\MKVToolNix\mkvmerge.exe",
        r"C:\Program Files (x86)\MKVToolNix\mkvmerge.exe",
        "/opt/homebrew/bin/mkvmerge",
        "/usr/local/bin/mkvmerge",
        "/usr/bin/mkvmerge",
    ))


def find_mkvextract(explicit: Optional[str] = None) -> Optional[str]:
    mm = find_mkvmerge()
    extra: List[str | Path] = [Path(mm).with_name(_exe("mkvextract"))] if mm else []
    extra.extend((
        r"C:\Program Files\MKVToolNix\mkvextract.exe",
        r"C:\Program Files (x86)\MKVToolNix\mkvextract.exe",
        "/opt/homebrew/bin/mkvextract",
        "/usr/local/bin/mkvextract",
        "/usr/bin/mkvextract",
    ))
    return _find_cli(("mkvextract",), explicit, extra)


def find_libpgs(explicit: Optional[str] = None) -> Optional[str]:
    exe_name = _exe("libpgs")
    extra: List[str | Path] = [Path.home() / ".cargo/bin" / exe_name, Path(sys.executable).parent / exe_name]
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            extra.append(Path(local_app) / "Programs/libpgs" / exe_name)
    else:
        extra.extend((Path("/opt/homebrew/bin/libpgs"), Path("/usr/local/bin/libpgs")))
    try:
        spec = importlib.util.find_spec("proofpgs")
        if spec and spec.origin:
            extra.extend(p for p in Path(spec.origin).parent.rglob(exe_name) if p.is_file())
    except Exception:
        pass
    return _find_cli(("libpgs",), explicit, extra)


def find_seconv(explicit: Optional[str] = None) -> Optional[str]:
    extra: List[str | Path] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        extra.extend((
            Path(pf) / "Subtitle Edit/seconv.exe",
            Path(pf86) / "Subtitle Edit/seconv.exe",
            Path(pf) / "SubtitleEdit/seconv.exe",
        ))
        if local_app:
            extra.extend((
                Path(local_app) / "Programs/Subtitle Edit/seconv.exe",
                Path(local_app) / "Subtitle Edit/seconv.exe",
                Path(local_app) / "Microsoft/WinGet/Links/seconv.exe",
            ))
    elif sys.platform == "darwin":
        extra.extend((
            Path("/Applications/Subtitle Edit.app/Contents/MacOS/seconv"),
            Path.home() / "Applications/Subtitle Edit.app/Contents/MacOS/seconv",
            Path("/opt/homebrew/bin/seconv"),
            Path("/usr/local/bin/seconv"),
        ))
    else:
        extra.extend((Path("/usr/local/bin/seconv"), Path("/usr/bin/seconv")))
    return _find_cli(("seconv",), explicit, extra)


def find_proofpgs(explicit: Optional[str] = None) -> Optional[str]:
    return _find_cli(("proofpgs",), explicit, (Path(sys.executable).parent / _exe("proofpgs"),))


def find_pgsrip(explicit: Optional[str] = None) -> Optional[str]:
    return _find_cli(("pgsrip",), explicit, (Path(sys.executable).parent / _exe("pgsrip"),))


def find_alass(explicit: Optional[str] = None) -> Optional[str]:
    dirs = [Path(sys.executable).parent, Path.home() / ".cargo/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    if os.name == "nt" and os.environ.get("USERPROFILE"):
        dirs.append(Path(os.environ["USERPROFILE"]) / "scoop/shims")
    extra = [d / _exe(nm) for d in dirs for nm in ("alass", "alass-cli")]
    return _find_cli(("alass", "alass-cli"), explicit, extra)


def find_ffsubsync(explicit: Optional[str] = None) -> Optional[str]:
    return _find_cli(("ffsubsync",), explicit, (Path(sys.executable).parent / _exe("ffsubsync"),))


def find_ass2bdnxml(explicit: Optional[str] = None) -> Optional[str]:
    exe_name = _exe("ass2bdnxml")
    return _find_cli(("ass2bdnxml",), explicit, (
        Path(sys.executable).parent / exe_name,
        Path("/opt/homebrew/bin") / exe_name,
        Path("/usr/local/bin") / exe_name,
    ))


def find_super_pkg() -> Optional[str]:
    """Locate installed `SUPer` Python package (BDNEncoder)."""
    try:
        spec = importlib.util.find_spec("SUPer")
        if spec and spec.origin:
            return str(Path(spec.origin).parent)
    except Exception:
        pass
    return None


def find_rapidocr() -> Optional[str]:
    """Locate installed local RapidOCR Python package (`rapidocr_onnxruntime` or `rapidocr`)."""
    for mod in ("rapidocr_onnxruntime", "rapidocr"):
        try:
            spec = importlib.util.find_spec(mod)
            if spec is not None:
                return mod
        except Exception:
            continue
    return None


def load_ui_font(size: int = 15, bold: bool = False):
    """Load a CJK-capable system UI font for audit/validation contact sheets."""
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def fmt_tc(sec: Optional[float]) -> str:
    if sec is None:
        return "None"
    neg = sec < 0
    sec = abs(sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{'-' if neg else ''}{h:02d}:{m:02d}:{s:06.3f}"


def sec_to_srt_tc(sec: float) -> str:
    ms = max(0, int(round(sec * 1000.0)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def read_ref_metadata(ref_path: Optional[str | Path], explicit_origin: Optional[str] = None) -> Tuple[str, str]:
    """Read `<ref>.meta.json` produced by `extract-ref` to return `(ref_origin, ref_lang)`."""
    ref_origin, ref_lang = "unknown", "und"
    if ref_path is not None:
        rp = Path(ref_path)
        mp = rp.with_name(rp.name + ".meta.json")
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


def build_review_rules(ref_origin: str, source_audio_lang: str, has_forced: bool) -> List[str]:
    rules: List[str] = []
    if ref_origin == "pgs_ocr":
        rules.append(
            "WARNING: `ref_text` was produced by PGS OCR (`ref_origin='pgs_ocr'`) and may contain OCR typos "
            "(e.g. I/l, rn/m, 0/O). Never overwrite clean target-subtitle text based solely on ref OCR typos; "
            "verify via direct audio if unsure."
        )
    if normalize_lang_code(source_audio_lang) == "zh":
        rules.append(
            f"ORIGINAL AUDIO IS CHINESE (`{source_audio_lang}`): Spoken Chinese is the ground truth, not English localization. "
            "Only fix typos/punctuation/timing; never back-translate English over faithful spoken Chinese."
        )
    if has_forced:
        rules.append(
            "Rows marked `forced_overlap: true` / `FORCED` occur during non-primary-language speech. "
            "Never back-translate localized `ref_text` over faithful native speech; mark conflicts `disputed` for direct audio check."
        )
    return rules


def parse_tc_or_sec(val: str) -> float:
    val = str(val).strip()
    if ":" not in val:
        return float(val)
    parts = val.replace(",", ".").split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    raise ValueError(f"Unsupported timestamp: {val}")


# ------------------ Reference SRT / ASS parser ------------------
def parse_ref_sub(path: str | Path) -> List[dict]:
    """Parse an .srt or .ass/.ssa subtitle file into sorted cues [{id, start, end, tc, text}]."""
    p = Path(path)
    txt = p.read_text(encoding="utf-8-sig", errors="replace")
    ext = p.suffix.lower()
    cues: List[dict] = []
    if ext in (".ass", ".ssa"):
        in_events = False
        fmt_cols: List[str] = []
        cid = 0
        for raw_line in txt.splitlines():
            line = raw_line.strip()
            if line.lower() == "[events]":
                in_events = True
                continue
            if line.startswith("[") and in_events:
                break
            if not in_events:
                continue
            if line.lower().startswith("format:"):
                fmt_cols = [c.strip().lower() for c in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("dialogue:") and fmt_cols:
                parts = line.split(":", 1)[1].lstrip().split(",", len(fmt_cols) - 1)
                if len(parts) != len(fmt_cols):
                    continue
                row = dict(zip(fmt_cols, parts))
                s = parse_tc_or_sec(row["start"])
                e = parse_tc_or_sec(row["end"])
                clean = re.sub(r"\{[^}]*\}", "", row["text"]).replace("\\N", " / ").replace("\\n", " / ").strip()
                if not clean:
                    continue
                cid += 1
                cues.append({"id": cid, "start": s, "end": e, "tc": row["start"].strip(), "text": clean})
        cues.sort(key=lambda c: (c["start"], c["id"]))
        return cues

    # Default: SRT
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
        s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4].ljust(3, "0")[:3]) / 1000.0
        e = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8].ljust(3, "0")[:3]) / 1000.0
        try:
            cid = int(ls[0]) if tc_idx == 1 else len(cues) + 1
        except ValueError:
            cid = len(cues) + 1
        body = " / ".join(re.sub(r"<[^>]+>", "", l) for l in ls[tc_idx + 1 :])
        cues.append({"id": cid, "start": s, "end": e, "tc": ls[tc_idx].split("-->")[0].strip(), "text": body})
    return cues


# ------------------ Low-level PGS binary codec ------------------
def make_seg(pts: int, dts: int, stype: int, payload: bytes) -> bytes:
    return b"PG" + struct.pack(">IIBH", pts & 0xFFFFFFFF, dts & 0xFFFFFFFF, stype, len(payload)) + payload


def parse_raw_display_sets(path: str | Path) -> List[List[dict]]:
    data = Path(win_long_path(path)).read_bytes()
    p = 0
    n = len(data)
    sets: List[List[dict]] = []
    cur: List[dict] = []
    while p + 13 <= n:
        if data[p : p + 2] != b"PG":
            raise ValueError(f"Bad PG magic at byte offset {p}")
        pts, dts, st, sl = struct.unpack_from(">IIBH", data, p + 2)
        if p + 13 + sl > n:
            raise ValueError(f"Truncated PGS segment at byte offset {p} (need {sl}, have {n - p - 13})")
        pl = data[p + 13 : p + 13 + sl]
        cur.append({"pts": pts, "dts": dts, "type": st, "payload": pl, "raw": data[p : p + 13 + sl]})
        p += 13 + sl
        if st == 0x80:
            sets.append(cur)
            cur = []
    if p != n or cur:
        raise ValueError(f"Trailing/incomplete PGS data (pos={p}/{n}, open_segs={len(cur)})")
    return sets


def parse_pcs(pl: bytes) -> dict:
    w, h, fr, comp_num, state, pal_upd, pal_id, n_comp = struct.unpack_from(">HHBHBBBB", pl, 0)
    comps = []
    off = 11
    for _ in range(n_comp):
        oid, wid, flag, x, y = struct.unpack_from(">HBBHH", pl, off)
        off += 8
        crop = None
        if flag & 0x80:
            crop = struct.unpack_from(">HHHH", pl, off)
            off += 8
        comps.append({"id": oid, "wid": wid, "flag": flag, "x": x, "y": y, "crop": crop})
    return {
        "w": w, "h": h, "fr": fr, "comp_num": comp_num,
        "state": state, "pal_upd": pal_upd, "pal_id": pal_id, "comps": comps,
    }


def build_pcs(pcs: dict) -> bytes:
    out = bytearray(struct.pack(
        ">HHBHBBBB",
        pcs["w"], pcs["h"], pcs["fr"], pcs["comp_num"] & 0xFFFF,
        pcs["state"], pcs["pal_upd"], pcs["pal_id"], len(pcs["comps"]),
    ))
    for c in pcs["comps"]:
        out += struct.pack(">HBBHH", c["id"], c["wid"], c["flag"], c["x"], c["y"])
        if (c["flag"] & 0x80) and c["crop"] is not None:
            out += struct.pack(">HHHH", *c["crop"])
    return bytes(out)


def parse_wds(pl: bytes) -> List[dict]:
    n = pl[0]
    wins = []
    off = 1
    for _ in range(n):
        wid, x, y, w, h = struct.unpack_from(">BHHHH", pl, off)
        off += 9
        wins.append({"wid": wid, "x": x, "y": y, "w": w, "h": h})
    return wins


def build_wds(wins: Sequence[dict]) -> bytes:
    out = bytearray([len(wins)])
    for wn in wins:
        out += struct.pack(">BHHHH", wn["wid"], wn["x"], wn["y"], wn["w"], wn["h"])
    return bytes(out)


def parse_pds(pl: bytes) -> Tuple[int, int, Dict[int, Tuple[int, int, int, int]]]:
    pid, ver = pl[0], pl[1]
    entries: Dict[int, Tuple[int, int, int, int]] = {}
    for off in range(2, len(pl), 5):
        eid, Y, Cr, Cb, A = pl[off : off + 5]
        entries[eid] = (Y, Cr, Cb, A)
    return pid, ver, entries


def build_pds(pid: int, ver: int, entries: Dict[int, Tuple[int, int, int, int]]) -> bytes:
    out = bytearray([pid, ver])
    for eid in sorted(entries.keys()):
        Y, Cr, Cb, A = entries[eid]
        out += bytes([eid, Y, Cr, Cb, A])
    return bytes(out)


def decode_rle_grid(rle: bytes, w: int, h: int) -> np.ndarray:
    """Decode PGS RLE bitmap into a (h, w) uint8 palette-index grid."""
    grid = np.zeros((h, w), dtype=np.uint8)
    y = 0
    x = 0
    i = 0
    n = len(rle)
    while i < n and y < h:
        b = rle[i]
        i += 1
        if b != 0:
            if x < w:
                grid[y, x] = b
            x += 1
        else:
            if i >= n:
                break
            b2 = rle[i]
            i += 1
            if b2 == 0:
                y += 1
                x = 0
            else:
                flag = b2 >> 6
                if flag == 0:
                    x += b2 & 0x3F
                elif flag == 1:
                    if i >= n:
                        break
                    x += ((b2 & 0x3F) << 8) | rle[i]
                    i += 1
                elif flag == 2:
                    if i >= n:
                        break
                    cnt = b2 & 0x3F
                    col = rle[i]
                    i += 1
                    if cnt > 0 and x < w:
                        grid[y, x : min(w, x + cnt)] = col
                    x += cnt
                else:
                    if i + 1 >= n:
                        break
                    cnt = ((b2 & 0x3F) << 8) | rle[i]
                    col = rle[i + 1]
                    i += 2
                    if cnt > 0 and x < w:
                        grid[y, x : min(w, x + cnt)] = col
                    x += cnt
    return grid


def encode_rle_grid(grid: np.ndarray) -> bytes:
    """Encode a (h, w) uint8 palette-index grid into PGS RLE bytes."""
    h, w = grid.shape
    out = bytearray()
    for y in range(h):
        row = grid[y]
        if w == 0:
            out.append(0)
            out.append(0)
            continue
        changes = np.flatnonzero(row[1:] != row[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [w]))
        vals = row[starts]
        lens = ends - starts
        for val, cnt in zip(vals.tolist(), lens.tolist()):
            while cnt > 0:
                c_run = min(cnt, 16383)
                cnt -= c_run
                if val == 0:
                    if c_run < 64:
                        out.append(0)
                        out.append(c_run)
                    else:
                        out.append(0)
                        out.append(0x40 | (c_run >> 8))
                        out.append(c_run & 0xFF)
                else:
                    if c_run <= 2:
                        for _ in range(c_run):
                            out.append(val)
                    elif c_run < 64:
                        out.append(0)
                        out.append(0x80 | c_run)
                        out.append(val)
                    else:
                        out.append(0)
                        out.append(0xC0 | (c_run >> 8))
                        out.append(c_run & 0xFF)
                        out.append(val)
        out.append(0)
        out.append(0)
    return bytes(out)


def build_ods_segments(pts: int, dts: int, oid: int, ver: int, w: int, h: int, rle: bytes) -> List[bytes]:
    """Pack an ODS bitmap into one or more PGS ODS segments (handling >65KB fragmentation)."""
    body = struct.pack(">HH", w, h) + rle
    total_len = len(body)
    max_first = 65500 - 7
    max_cont = 65500 - 4
    if total_len <= max_first:
        pl = (
            struct.pack(">HBB", oid, ver, 0xC0)
            + bytes([(total_len >> 16) & 0xFF, (total_len >> 8) & 0xFF, total_len & 0xFF])
            + body
        )
        return [make_seg(pts, dts, 0x15, pl)]
    segs = []
    pos = 0
    first = True
    while pos < total_len:
        if first:
            chunk = body[pos : pos + max_first]
            pos += len(chunk)
            seq = 0x80 | (0x40 if pos >= total_len else 0x00)
            pl = (
                struct.pack(">HBB", oid, ver, seq)
                + bytes([(total_len >> 16) & 0xFF, (total_len >> 8) & 0xFF, total_len & 0xFF])
                + chunk
            )
            first = False
        else:
            chunk = body[pos : pos + max_cont]
            pos += len(chunk)
            seq = 0x40 if pos >= total_len else 0x00
            pl = struct.pack(">HBB", oid, ver, seq) + chunk
        segs.append(make_seg(pts, dts, 0x15, pl))
    return segs


# ------------------ Fast stateful PGS reader ------------------
class FastPgs:
    """Fast PGS header/state parser + on-demand frame renderer."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.raw = Path(win_long_path(path)).read_bytes()
        self.sets: List[dict] = []
        self.events: List[dict] = []
        self.canvas = (1920, 1080)
        self.fr_code = 0x20
        self._parse()

    def _parse(self) -> None:
        raw = self.raw
        n = len(raw)
        off = 0
        pals: Dict[int, Dict[int, Tuple[int, int, int, int]]] = {}
        ods_store: Dict[int, dict] = {}
        ods_accum: Dict[int, list] = {}
        windows: Dict[int, Tuple[int, int, int, int]] = {}
        cur_pcs = None
        set_id = 0
        last_sig = None
        last_ev = None
        prev_pts = 0
        epoch = 0

        while off + 13 <= n:
            if raw[off : off + 2] != b"PG":
                raise ValueError(f"Bad PG magic at {off}")
            pts_raw, dts_raw, kind, length = struct.unpack_from(">IIBH", raw, off + 2)
            p_start = off + 13
            p_end = p_start + length
            if p_end > n:
                raise ValueError(f"Truncated segment at {off}")
            off = p_end

            if kind == 0x16:  # PCS
                if pts_raw + 0x80000000 < prev_pts:
                    epoch += 1 << 32
                prev_pts = pts_raw
                pts = pts_raw + epoch
                w, h, fr, comp_num, comp_state, pal_upd, pal_id, n_obj = struct.unpack_from(">HHBHBBBB", raw, p_start)
                self.canvas = (w, h)
                self.fr_code = fr
                if comp_state in (0x80, 0xC0):
                    pals = {}
                    ods_store = {}
                    ods_accum = {}
                    windows = {}
                pos = p_start + 11
                refs = []
                for _ in range(n_obj):
                    oid, wid, crop_flag, ox, oy = struct.unpack_from(">HBBHH", raw, pos)
                    pos += 8
                    crop = None
                    if crop_flag & 0x80:
                        crop = struct.unpack_from(">HHHH", raw, pos)
                        pos += 8
                    refs.append({
                        "oid": oid, "wid": wid, "flag": crop_flag,
                        "forced": bool(crop_flag & 0x40),
                        "x": ox, "y": oy, "crop": crop,
                    })
                cur_pcs = {
                    "set_id": set_id, "pts": pts, "pts_raw": pts_raw, "dts_raw": dts_raw,
                    "w": w, "h": h, "fr": fr, "state": comp_state, "pal_id": pal_id, "refs": refs,
                }
            elif kind == 0x17:  # WDS
                cnt = raw[p_start]
                pos = p_start + 1
                for _ in range(cnt):
                    wid, wx, wy, ww, wh = struct.unpack_from(">BHHHH", raw, pos)
                    pos += 9
                    windows[wid] = (wx, wy, ww, wh)
            elif kind == 0x14:  # PDS
                pid = raw[p_start]
                pal = dict(pals.get(pid, {}))
                pos = p_start + 2
                while pos + 5 <= p_end:
                    eid, y, cr, cb, a = raw[pos : pos + 5]
                    pal[eid] = (y, cr, cb, a)
                    pos += 5
                pals[pid] = pal
            elif kind == 0x15:  # ODS
                oid, ver, seq = struct.unpack_from(">HBB", raw, p_start)
                if seq & 0x80:
                    ow, oh = struct.unpack_from(">HH", raw, p_start + 7)
                    ods_accum[oid] = [ow, oh, [raw[p_start + 11 : p_end]]]
                elif oid in ods_accum:
                    ods_accum[oid][2].append(raw[p_start + 4 : p_end])
                if (seq & 0x40) and oid in ods_accum:
                    ow, oh, chunks = ods_accum.pop(oid)
                    rle = b"".join(chunks)
                    ods_store[oid] = {
                        "w": ow, "h": oh, "rle": rle,
                        "hash": hashlib.blake2b(rle, digest_size=12).digest(),
                    }
            elif kind == 0x80:  # END
                if cur_pcs is not None:
                    pal = pals.get(cur_pcs["pal_id"], {})
                    objs = []
                    for r in cur_pcs["refs"]:
                        od = ods_store.get(r["oid"])
                        if od:
                            objs.append((r, od))
                    visible = len(objs) > 0
                    if visible:
                        sig_h = hashlib.blake2b(digest_size=16)
                        for r, od in objs:
                            sig_h.update(struct.pack(">HHHH", r["x"], r["y"], od["w"], od["h"]))
                            if r["crop"]:
                                sig_h.update(struct.pack(">HHHH", *r["crop"]))
                            sig_h.update(od["hash"])
                        for eid, vals in sorted(pal.items()):
                            sig_h.update(bytes([eid, *vals]))
                        sig = sig_h.digest()
                        if sig != last_sig:
                            if last_ev is not None and last_ev["end"] is None:
                                last_ev["end"] = cur_pcs["pts"]
                            ev = {
                                "id": len(self.events) + 1,
                                "start": cur_pcs["pts"],
                                "end": None,
                                "set_id": set_id,
                                "w": cur_pcs["w"],
                                "h": cur_pcs["h"],
                                "forced": any(r.get("forced", False) for r, _ in objs),
                                "objs": [(r, {"w": od["w"], "h": od["h"], "rle": od["rle"]}) for r, od in objs],
                                "pal": dict(pal),
                                "windows": dict(windows),
                            }
                            self.events.append(ev)
                            last_ev = ev
                            last_sig = sig
                    else:
                        if last_ev is not None and last_ev["end"] is None:
                            last_ev["end"] = cur_pcs["pts"]
                        last_ev = None
                        last_sig = None
                    self.sets.append({"set_id": set_id, "pts": cur_pcs["pts"], "visible": visible, "n_obj": len(objs)})
                    set_id += 1
                    cur_pcs = None

    def render_event(self, ev: dict, full_frame: bool = False) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        return render_objs_rgba(ev["objs"], ev["pal"], canvas=(ev["w"], ev["h"]) if full_frame else None)


def render_objs_rgba(
    objs: Sequence[Tuple[dict, dict]],
    pal: Dict[int, Tuple[int, int, int, int]],
    canvas: Optional[Tuple[int, int]] = None,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Render a list of (ref_or_comp, ods) objects with BT.709 palette to RGBA Image."""
    if not objs:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), (0, 0, 0, 0)
    lut = np.zeros((256, 4), dtype=np.uint8)
    for eid, (y, cr, cb, a) in pal.items():
        r, g, b = ycbcr709_to_rgb(y, cr, cb)
        lut[eid] = (r, g, b, a)
    boxes = []
    decoded = []
    for r, od in objs:
        ox, oy = r["x"], r["y"]
        ow, oh = od["w"], od["h"]
        grid = decode_rle_grid(od["rle"], ow, oh)
        crop = r.get("crop")
        if crop:
            cx, cy, cw, ch = crop
            boxes.append((ox, oy, ox + cw, oy + ch))
            decoded.append((ox, oy, grid, (cx, cy, cw, ch)))
        else:
            boxes.append((ox, oy, ox + ow, oy + oh))
            decoded.append((ox, oy, grid, None))
    if canvas is not None:
        min_x, min_y, max_x, max_y = 0, 0, canvas[0], canvas[1]
    else:
        min_x = min(b[0] for b in boxes)
        min_y = min(b[1] for b in boxes)
        max_x = max(b[2] for b in boxes)
        max_y = max(b[3] for b in boxes)
    img = Image.new("RGBA", (max(1, max_x - min_x), max(1, max_y - min_y)), (0, 0, 0, 0))
    for ox, oy, grid, crop in decoded:
        rgba = lut[grid]
        im = Image.fromarray(rgba, mode="RGBA")
        if crop:
            cx, cy, cw, ch = crop
            im = im.crop((cx, cy, cx + cw, cy + ch))
        img.alpha_composite(im, (ox - min_x, oy - min_y))
    return img, (min_x, min_y, max_x, max_y)


# ------------------ Object classification & pixel hashing ------------------
DEFAULT_DIALOGUE_BOX = {
    "y_min": 860,
    "y2_min": 920,
    "y2_max": 1080,
    "h_max": 220,
    "w_max": 1920,
    "t_min": None,
    "t_max": None,
    "exclude_ranges": [],
}


def obj_bbox(comp_or_ref: dict, od: dict) -> Tuple[int, int, int, int]:
    x = comp_or_ref["x"]
    y = comp_or_ref["y"]
    crop = comp_or_ref.get("crop")
    if crop and (comp_or_ref.get("flag", 0x80) & 0x80):
        return x, y, crop[2], crop[3]
    return x, y, od["w"], od["h"]


def matches_dialogue_box(pts_sec: float, x: int, y: int, w: int, h: int, box_cfg: dict, canvas_h: int = 1080) -> bool:
    scale = canvas_h / 1080.0
    t_min = box_cfg.get("t_min")
    t_max = box_cfg.get("t_max")
    if t_min is not None and pts_sec < t_min:
        return False
    if t_max is not None and pts_sec > t_max:
        return False
    for r0, r1 in box_cfg.get("exclude_ranges", []):
        if r0 <= pts_sec <= r1:
            return False
    y2 = y + h
    y_min = int(round(box_cfg.get("y_min", 860) * scale))
    y2_min = int(round(box_cfg.get("y2_min", 920) * scale))
    y2_max = int(round(box_cfg.get("y2_max", 1080) * scale))
    h_max = int(round(box_cfg.get("h_max", 220) * scale))
    w_max = int(round(box_cfg.get("w_max", 1920) * scale))
    return (y >= y_min) and (y2_min <= y2 <= y2_max) and (h <= h_max) and (w <= w_max)


def partition_event_objs(
    ev: dict,
    box_cfg: dict,
    canvas_h: int = 1080,
) -> Tuple[List[Tuple[dict, dict]], List[Tuple[dict, dict]]]:
    """Partition an event's objects into (bot_objs, nonbot_objs).
    Handles BOTH standard single-ODS bottom dialogues AND split 2-ODS bottom dialogues
    (e.g., Chinese line at y=950..1016 + English line at y=1020..1073 in the same Display Set)
    by evaluating the union bbox of co-occurring lower-band objects (`y >= y_min`).
    """
    st = ev["start"] / 90000.0
    scale = canvas_h / 1080.0
    y_min_px = int(round(box_cfg.get("y_min", 860) * scale))
    y2_max_px = int(round(box_cfg.get("y2_max", 1080) * scale))

    bot_objs: List[Tuple[dict, dict]] = []
    lower_cands: List[Tuple[dict, dict, Tuple[int, int, int, int]]] = []
    nonbot_objs: List[Tuple[dict, dict]] = []

    for r, od in ev["objs"]:
        bb = obj_bbox(r, od)
        x, y, w, h = bb
        if matches_dialogue_box(st, x, y, w, h, box_cfg, canvas_h=canvas_h):
            bot_objs.append((r, od))
        elif y >= y_min_px and (y + h) <= y2_max_px:
            lower_cands.append((r, od, bb))
        else:
            nonbot_objs.append((r, od))

    if lower_cands:
        all_lower = [(r, od, obj_bbox(r, od)) for r, od in bot_objs] + lower_cands
        ux1 = min(b[0] for _, _, b in all_lower)
        uy1 = min(b[1] for _, _, b in all_lower)
        ux2 = max(b[0] + b[2] for _, _, b in all_lower)
        uy2 = max(b[1] + b[3] for _, _, b in all_lower)
        if matches_dialogue_box(st, ux1, uy1, ux2 - ux1, uy2 - uy1, box_cfg, canvas_h=canvas_h):
            for r, od, _ in lower_cands:
                bot_objs.append((r, od))
        else:
            for r, od, _ in lower_cands:
                nonbot_objs.append((r, od))
    return bot_objs, nonbot_objs


def calibrate_dialogue_box(pgs: "FastPgs", base_cfg: Optional[dict] = None) -> dict:
    """Auto-calibrate bottom dialogue geometry (normalized to 1080p baseline) from the SUP's actual
    spatial histogram. Adapts cleanly across 16:9 bottom bars, 2.39:1 letterbox inside-picture subs,
    single-line monolingual subs, and 720p/1080p/2160p canvases.
    """
    cfg = dict(DEFAULT_DIALOGUE_BOX)
    if base_cfg:
        cfg.update(base_cfg)
    cw, ch = pgs.canvas
    scale = ch / 1080.0
    if scale <= 0:
        return {**cfg, "calibrated": False, "samples": 0, "y_split_1080": int(cfg.get("y_min", 860))}

    # Collect centered lower-half event union bboxes (normalized to 1080p coords)
    cands: List[Tuple[float, float, float]] = []
    for ev in pgs.events:
        lo_boxes = []
        for r, od in ev["objs"]:
            x, y, w, h = obj_bbox(r, od)
            cx_err = abs((x + w * 0.5) - cw * 0.5) / max(1.0, float(cw))
            if y >= ch * 0.55 and h <= ch * 0.25 and cx_err <= 0.14:
                lo_boxes.append((x, y, x + w, y + h))
        if not lo_boxes:
            continue
        uy1 = min(b[1] for b in lo_boxes) / scale
        uy2 = max(b[3] for b in lo_boxes) / scale
        uh = uy2 - uy1
        if 22.0 <= uh <= 230.0:
            cands.append((uy1, uy2, uh))

    if len(cands) < 15:
        return {**cfg, "calibrated": False, "samples": len(cands), "y_split_1080": int(cfg.get("y_min", 860))}

    # Find dominant y2 band via 20px histogram bins
    y2_arr = np.array([c[1] for c in cands], dtype=np.float64)
    bins = np.arange(600.0, 1100.0, 20.0)
    hist, edges = np.histogram(y2_arr, bins=bins)
    if hist.max() < 10:
        return {**cfg, "calibrated": False, "samples": len(cands), "y_split_1080": int(cfg.get("y_min", 860))}
    peak_i = int(np.argmax(hist))
    peak_center = 0.5 * (edges[peak_i] + edges[peak_i + 1])

    # Keep candidates whose y2 lies within +-55px of dominant baseline (covers 1-line & 2-line dialogues)
    in_band = [c for c in cands if abs(c[1] - peak_center) <= 55.0]
    if len(in_band) < 12:
        return {**cfg, "calibrated": False, "samples": len(in_band), "y_split_1080": int(cfg.get("y_min", 860))}

    y1_p5 = float(np.percentile([c[0] for c in in_band], 5))
    y2_p5 = float(np.percentile([c[1] for c in in_band], 5))
    y2_p95 = float(np.percentile([c[1] for c in in_band], 95))
    h_p95 = float(np.percentile([c[2] for c in in_band], 95))

    cal_y_min = max(620, int(round(y1_p5 - 30.0)))
    cal_y2_min = max(cal_y_min + 25, int(round(y2_p5 - 35.0)))
    cal_y2_max = min(1080, int(round(y2_p95 + 20.0)))
    cal_h_max = max(140, min(260, int(round(h_p95 + 55.0))))
    y_split_1080 = max(600, int(round(y1_p5 - 18.0)))

    out = dict(cfg)
    out.update({
        "y_min": cal_y_min,
        "y2_min": cal_y2_min,
        "y2_max": cal_y2_max,
        "h_max": cal_h_max,
        "calibrated": True,
        "samples": len(in_band),
        "dominant_y2_1080": round(peak_center, 1),
        "y_split_1080": y_split_1080,
    })
    return out


def is_top_bar_lyric_or_note(bbox_union: Sequence[int], cw: int, ch: int) -> bool:
    """Return True if an FX cluster bbox [x1, y1, x2, y2] sits in the standard centered top lyric/note bar."""
    if len(bbox_union) != 4 or cw <= 0 or ch <= 0:
        return False
    x1, y1, x2, y2 = bbox_union
    scale = ch / 1080.0
    cx_err = abs((x1 + x2) * 0.5 - cw * 0.5) / float(cw)
    return (y1 <= int(round(75 * scale))) and (y2 <= int(round(135 * scale))) and (cx_err <= 0.10)


_PLACEHOLDER_REF_RE = re.compile(r"^[\s\-–—_.,!?;:♪♫…\"'()\[\]]+$")


def is_placeholder_ref_text(text: Optional[str]) -> bool:
    """Return True if a reference subtitle cue contains no real words (e.g. '-' placeholder)."""
    s = str(text or "").strip()
    return (not s) or bool(_PLACEHOLDER_REF_RE.fullmatch(s))


_NON_ORIG_AUDIO_RE = re.compile(
    r"(?:commentary|director|audio\s*description|descriptive|\bad\b|narration|isolated\s*score|music\s*only)",
    re.IGNORECASE,
)
_FORCED_TITLE_RE = re.compile(r"\bforced\b|强制|外语部分", re.IGNORECASE)
_TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text"}


_ISO_LANG_ALIASES = {
    "chi": "zh", "zho": "zh", "zh": "zh", "cmn": "zh", "yue": "zh",
    "chs": "zh", "cht": "zh", "sc": "zh", "tc": "zh",
    "eng": "en", "en": "en",
    "jpn": "ja", "ja": "ja", "jp": "ja",
    "kor": "ko", "ko": "ko", "kr": "ko",
    "fre": "fr", "fra": "fr", "fr": "fr",
    "ger": "de", "deu": "de", "de": "de",
    "spa": "es", "es": "es",
    "ita": "it", "it": "it",
    "rus": "ru", "ru": "ru",
    "por": "pt", "pt": "pt",
    "dut": "nl", "nld": "nl", "nl": "nl",
    "cze": "cs", "ces": "cs", "cs": "cs",
    "gre": "el", "ell": "el", "el": "el",
    "pol": "pl", "pl": "pl",
    "swe": "sv", "sv": "sv",
    "tha": "th", "th": "th",
    "vie": "vi", "vi": "vi",
    "hin": "hi", "hi": "hi",
    "ara": "ar", "ar": "ar",
    "tur": "tr", "tr": "tr",
}


def normalize_lang_code(lang: Optional[str]) -> str:
    """Normalize ISO 639-1 / 639-2B / 639-2T / BCP-47 language codes (e.g. chi/zho/yue/cmn -> zh, fre/fra -> fr, ger/deu -> de)."""
    raw = str(lang or "").strip().lower().replace("_", "-")
    if not raw or raw == "und":
        return ""
    if raw in _ISO_LANG_ALIASES:
        return _ISO_LANG_ALIASES[raw]
    base = raw.split("-", 1)[0]
    return _ISO_LANG_ALIASES.get(base, base)


def sanitize_ass_text(val: Any) -> str:
    """Convert literal CR/LF newlines into ASS hard breaks (`\\N`) so Dialogue lines never split."""
    if val is None:
        return ""
    return re.sub(r"\r\n|\r|\n", r"\\N", str(val))


def recommend_media_tracks(v_streams: Sequence[dict], a_streams: Sequence[dict], s_streams: Sequence[dict]) -> dict:
    """Heuristically recommend primary original audio track, primary reference subtitle,
    secondary English reference (for non-English works), and all Forced tracks across any genre/language.
    """
    rec_audio_ord = 0
    rec_audio_stream = None
    source_lang = ""
    if a_streams:
        best_score = -10**9
        for ord_i, a in enumerate(a_streams):
            title = str(a.get("title") or "")
            lang = str(a.get("lang") or "").lower()
            score = 0
            if a.get("visual_impaired") or _NON_ORIG_AUDIO_RE.search(title):
                score -= 1000
            if a.get("default"):
                score += 100
            if ord_i == 0:
                score += 40
            ch = int(a.get("ch") or 0)
            score += min(ch, 8) * 3
            codec = str(a.get("codec") or "").lower()
            if codec in ("truehd", "dts", "flac", "pcm_s24le", "pcm_s16le"):
                score += 20
            elif codec in ("eac3", "ac3", "aac"):
                score += 10
            if score > best_score:
                best_score = score
                rec_audio_ord = ord_i
                rec_audio_stream = a.get("index")
                source_lang = lang

    forced_streams = [
        {
            "index": s.get("index"),
            "codec": s.get("codec"),
            "lang": s.get("lang", ""),
            "title": s.get("title", ""),
        }
        for s in s_streams
        if s.get("forced") or _FORCED_TITLE_RE.search(str(s.get("title") or ""))
    ]
    forced_ids = {f["index"] for f in forced_streams}

    def _sub_score(s: dict, target_lang: Optional[str]) -> int:
        if s.get("index") in forced_ids:
            return -10000
        lang = str(s.get("lang") or "").lower()
        title = str(s.get("title") or "")
        codec = str(s.get("codec") or "").lower()
        sc = 0
        t_norm = normalize_lang_code(target_lang)
        s_norm = normalize_lang_code(lang)
        if target_lang and lang == target_lang.lower():
            sc += 500
        elif t_norm and s_norm and s_norm == t_norm:
            sc += 450
        if codec in _TEXT_SUB_CODECS:
            sc += 200
        elif codec == "hdmv_pgs_subtitle":
            sc += 80
        if s.get("hearing_impaired") or re.search(r"\bsdh\b|\bcc\b|hearing", title, re.IGNORECASE):
            sc -= 50
        if re.search(r"commentary|sign|song|lyrics", title, re.IGNORECASE):
            sc -= 500
        return sc

    non_forced = [s for s in s_streams if s.get("index") not in forced_ids]
    rec_ref = None
    if non_forced:
        pref_lang = source_lang if source_lang and source_lang not in ("und", "") else "eng"
        ranked = sorted(non_forced, key=lambda s: _sub_score(s, pref_lang), reverse=True)
        if _sub_score(ranked[0], pref_lang) > -200:
            rec_ref = {
                "index": ranked[0].get("index"),
                "codec": ranked[0].get("codec"),
                "lang": ranked[0].get("lang", ""),
                "title": ranked[0].get("title", ""),
                "is_sdh": bool(ranked[0].get("hearing_impaired")),
            }

    sec_en_ref = None
    if non_forced and rec_ref and normalize_lang_code(rec_ref.get("lang")) != "en":
        en_cands = [s for s in non_forced if normalize_lang_code(s.get("lang")) == "en"]
        if en_cands:
            best_en = max(en_cands, key=lambda s: _sub_score(s, "eng"))
            sec_en_ref = {
                "index": best_en.get("index"),
                "codec": best_en.get("codec"),
                "lang": best_en.get("lang", ""),
                "title": best_en.get("title", ""),
            }

    return {
        "recommended_audio_index": rec_audio_ord,
        "recommended_audio_stream": rec_audio_stream,
        "source_audio_lang": source_lang or "und",
        "recommended_ref_stream": rec_ref,
        "secondary_en_ref_stream": sec_en_ref,
        "forced_streams": forced_streams,
    }


def probe_media_streams(video: str | Path, timeout: Optional[int] = None) -> dict:
    """Run ffprobe once and return structured video/audio/subtitle stream lists + recommendations."""
    ffprobe_bin = find_ffprobe()
    r = subprocess.run(
        [ffprobe_bin, "-v", "warning", "-print_format", "json", "-show_format", "-show_streams", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=timeout,
    )
    info = json.loads(r.stdout)
    v_streams, a_streams, s_streams = [], [], []
    for s in info.get("streams", []):
        ct = s.get("codec_type")
        tags = s.get("tags", {})
        disp = s.get("disposition", {})
        if ct == "video":
            if disp.get("attached_pic"):
                continue
            v_streams.append({
                "index": s["index"], "codec": s.get("codec_name"),
                "w": s.get("width"), "h": s.get("height"),
                "pix_fmt": s.get("pix_fmt"), "r_fps": s.get("r_frame_rate"),
                "avg_fps": s.get("avg_frame_rate"),
                "color_transfer": s.get("color_transfer", ""),
                "color_primaries": s.get("color_primaries", ""),
                "side_data": [d.get("side_data_type") for d in s.get("side_data_list", [])],
            })
        elif ct == "audio":
            a_streams.append({
                "index": s["index"], "codec": s.get("codec_name", ""),
                "profile": s.get("profile"), "ch": int(s.get("channels") or 2),
                "layout": str(s.get("channel_layout") or "").lower(),
                "bitrate": s.get("bit_rate"),
                "lang": tags.get("language", ""), "title": tags.get("title", ""),
                "default": bool(disp.get("default")), "visual_impaired": bool(disp.get("visual_impaired")),
            })
        elif ct == "subtitle":
            s_streams.append({
                "index": s["index"], "codec": s.get("codec_name", ""),
                "lang": tags.get("language", ""), "title": tags.get("title", ""),
                "default": bool(disp.get("default")), "forced": bool(disp.get("forced")),
                "hearing_impaired": bool(disp.get("hearing_impaired")),
            })
    is_hdr, hdr_reason = detect_video_hdr(v_streams)
    return {
        "info": info,
        "stderr": r.stderr,
        "duration_sec": round(float(info.get("format", {}).get("duration", 0)), 3),
        "is_hdr": is_hdr,
        "hdr_reason": hdr_reason,
        "video": v_streams,
        "audio": a_streams,
        "subtitle": s_streams,
        "recommendations": recommend_media_tracks(v_streams, a_streams, s_streams),
    }


def audio_filter_candidates(ch: int, layout: str, center_only: bool = True) -> List[str]:
    """Only attempt FC center-channel isolation when ch >= 3 and layout actually includes FC."""
    if center_only and ch >= 3 and (layout.lower() not in _CENTERLESS_LAYOUTS):
        return ["pan=mono|c0=FC,highpass=f=300,lowpass=f=3400", "highpass=f=300,lowpass=f=3400"]
    return ["highpass=f=300,lowpass=f=3400"]


def detect_speech_onset(
    video: str | Path,
    t_target: float,
    audio_idx: int,
    af_cands: Sequence[str],
    sr: int = 16000,
    timeout: Optional[int] = 15,
) -> Tuple[Optional[float], Optional[str]]:
    """Measure speech onset timestamp near `t_target` via 10ms speech-band RMS with non-silent fallback."""
    t0 = max(0.0, t_target - 2.0)
    ffmpeg_bin = find_ffmpeg(need_libass=False)
    wav = None
    used_af = None
    for af in af_cands:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-v", "error", "-ss", f"{t0:.3f}", "-t", "4.500",
                "-i", str(video), "-map", f"0:a:{audio_idx}", "-af", af,
                "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
            ],
            capture_output=True, timeout=timeout,
        )
        if proc.returncode == 0 and len(proc.stdout) >= 1280:
            w_try = np.frombuffer(proc.stdout, dtype=np.float32)
            if len(w_try) >= 320 and float(np.max(np.abs(w_try))) > 1e-4:
                wav = w_try
                used_af = af
                break
    if wav is None:
        return None, None
    hop = sr // 100
    n_fr = len(wav) // hop
    rms = np.sqrt(np.mean(wav[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
    i0 = max(0, int((t_target - 0.6 - t0) * 100))
    i1 = min(n_fr, int((t_target + 1.2 - t0) * 100))
    seg = rms[i0:i1]
    if len(seg) < 5:
        return None, used_af
    noise = float(np.percentile(rms, 15))
    peak = float(np.max(seg))
    thr = max(noise * 3.0, noise + 0.12 * (peak - noise))
    above = np.flatnonzero(seg >= thr)
    if not len(above):
        return None, used_af
    return t0 + (i0 + int(above[0])) * 0.01, used_af


def build_retime_timeline(retime_cfg: Optional[dict]):
    """Build a `Timeline` or `PiecewiseTimeline` from plan `retime` config (returns None if identity/absent)."""
    if not retime_cfg:
        return None
    from fractions import Fraction
    from sync_core.timeline import PiecewiseTimeline, Timeline
    if retime_cfg.get("segments"):
        return PiecewiseTimeline(retime_cfg["segments"])
    sc_raw = retime_cfg.get("scale", 1)
    sc = Fraction(str(sc_raw).strip()) if sc_raw is not None else Fraction(1, 1)
    off_ms = float(retime_cfg.get("offset_ms", 0.0))
    if sc == 1 and abs(off_ms) < 1e-9:
        return None
    return Timeline(sc, Fraction(str(off_ms)) / 1000)


def group_bottom_dialogues(
    pgs: "FastPgs",
    box_cfg: dict,
    strip_regions: Sequence[dict] = (),
    strip_event_ids: Sequence[int] = (),
    fallback_all_objs: bool = False,
) -> List[dict]:
    """Deduplicate consecutive PGS events sharing the same bottom dialogue within 150ms
    (exact pixel hash, plus same-bbox palette-jitter / alpha-fade visual equivalence)."""
    ch = pgs.canvas[1]
    strip_id_set = {int(x) for x in strip_event_ids}
    merged: List[dict] = []
    for ev in pgs.events:
        if ev["id"] in strip_id_set:
            continue
        st = ev["start"] / 90000.0
        en = (ev["end"] if ev["end"] is not None else ev["start"]) / 90000.0
        if strip_regions:
            keep = [(r, od) for r, od in ev["objs"] if not matches_strip_region(st, *obj_bbox(r, od), strip_regions)]
            bot_objs, _ = partition_event_objs({"start": ev["start"], "objs": keep}, box_cfg, canvas_h=ch)
        else:
            bot_objs, _ = partition_event_objs(ev, box_cfg, canvas_h=ch)
        use_objs = bot_objs if (bot_objs or not fallback_all_objs) else ev["objs"]
        if not use_objs:
            continue
        ph = bottom_pixel_hash(use_objs, ev["pal"])
        is_same = False
        if merged and (st - merged[-1]["end"]) <= 0.15:
            prev = merged[-1]
            is_same, prev_ya = same_bottom_dialogue(
                prev["bot_objs"], prev["pal"], prev["pix_hash"],
                use_objs, ev["pal"], ph, prev_ya=prev.get("_rep_ya"),
            )
            prev["_rep_ya"] = prev_ya
        if is_same:
            prev = merged[-1]
            prev["end"] = max(prev["end"], en)
            prev["ev_ids"].append(ev["id"])
            if ph != prev["pix_hash"]:
                cur_alpha = bottom_mean_alpha(use_objs, ev["pal"])
                if cur_alpha > prev.get("_rep_alpha", 255.0) + 4.0:
                    prev["bot_objs"] = use_objs
                    prev["pal"] = ev["pal"]
                    prev["pix_hash"] = ph
                    prev["_rep_alpha"] = cur_alpha
                    prev["_rep_ya"] = None
        else:
            merged.append({
                "dlg_id": len(merged) + 1,
                "first_ev_id": ev["id"],
                "ev_ids": [ev["id"]],
                "set_id": ev.get("set_id"),
                "start_tick": ev["start"],
                "start": st,
                "end": en,
                "pix_hash": ph,
                "bot_objs": use_objs,
                "pal": ev["pal"],
                "_rep_alpha": bottom_mean_alpha(use_objs, ev["pal"]),
                "_rep_ya": None,
            })
    for g in merged:
        g.pop("_rep_alpha", None)
        g.pop("_rep_ya", None)
    return merged


_STRIP_REGION_KEYS = ("t_min", "t_max", "x_min", "x_max", "y_min", "y_max", "y2_min", "y2_max")


def matches_strip_region(pts_sec: float, x: int, y: int, w: int, h: int, regions: Sequence[dict]) -> bool:
    x2, y2 = x + w, y + h
    for reg in regions:
        if not any(reg.get(k) is not None for k in _STRIP_REGION_KEYS):
            continue
        if reg.get("t_min") is not None and pts_sec < reg["t_min"]:
            continue
        if reg.get("t_max") is not None and pts_sec > reg["t_max"]:
            continue
        if reg.get("x_min") is not None and x < reg["x_min"]:
            continue
        if reg.get("x_max") is not None and x2 > reg["x_max"]:
            continue
        if reg.get("y_min") is not None and y < reg["y_min"]:
            continue
        if reg.get("y_max") is not None and y > reg["y_max"]:
            continue
        if reg.get("y2_min") is not None and y2 < reg["y2_min"]:
            continue
        if reg.get("y2_max") is not None and y2 > reg["y2_max"]:
            continue
        return True
    return False


_BOT_PIX_HASH_CACHE: Dict[Tuple, bytes] = {}


def bottom_pixel_hash(bot_objs: Sequence[Tuple[dict, dict]], pal: Dict[int, Tuple[int, int, int, int]]) -> bytes:
    """Hash decoded luminance/alpha pixels + coordinates of bottom dialogue objects.
    Prevents false merges when two consecutive lines have identical bounding boxes.
    Memoized by raw ODS RLE digest + palette for fast dedup on high-FPS animated SUPs.
    """
    raw_objs = tuple(
        (c["x"], c["y"], od["w"], od["h"], hashlib.blake2b(od["rle"], digest_size=8).digest())
        for c, od in bot_objs
    )
    pal_key = tuple(sorted((k, v[0] >> 2, v[3] >> 3) for k, v in pal.items()))
    ck = (raw_objs, pal_key)
    hit = _BOT_PIX_HASH_CACHE.get(ck)
    if hit is not None:
        return hit
    h = hashlib.blake2b(digest_size=16)
    y_lut = np.array([pal.get(i, (16, 128, 128, 0))[0] >> 2 for i in range(256)], dtype=np.uint8)
    a_lut = np.array([pal.get(i, (16, 128, 128, 0))[3] >> 3 for i in range(256)], dtype=np.uint8)
    for c, od in bot_objs:
        g = decode_rle_grid(od["rle"], od["w"], od["h"])
        h.update(struct.pack(">HHHH", c["x"], c["y"], od["w"], od["h"]))
        h.update(y_lut[g].tobytes())
        h.update(a_lut[g].tobytes())
    dig = h.digest()
    if len(_BOT_PIX_HASH_CACHE) >= 8192:
        _BOT_PIX_HASH_CACHE.clear()
    _BOT_PIX_HASH_CACHE[ck] = dig
    return dig


def _decode_bottom_ya(
    bot_objs: Sequence[Tuple[dict, dict]],
    pal: Dict[int, Tuple[int, int, int, int]],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    y_lut = np.array([pal.get(i, (16, 128, 128, 0))[0] for i in range(256)], dtype=np.float32)
    a_lut = np.array([pal.get(i, (16, 128, 128, 0))[3] for i in range(256)], dtype=np.float32)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for _, od in bot_objs:
        g = decode_rle_grid(od["rle"], od["w"], od["h"])
        out.append((y_lut[g], a_lut[g]))
    return out


def bottom_mean_alpha(
    bot_objs: Sequence[Tuple[dict, dict]],
    pal: Dict[int, Tuple[int, int, int, int]],
) -> float:
    """Fast proxy for opacity of a bottom dialogue (max palette alpha among entries > 0)."""
    return float(max((v[3] for v in pal.values()), default=0))


def bottom_used_y_max(
    bot_objs: Sequence[Tuple[dict, dict]],
    pal: Dict[int, Tuple[int, int, int, int]],
) -> Optional[int]:
    """Return max BT.709 Y luminance among opaque/semi-opaque (alpha>=128) pixels actually
    referenced by `bot_objs` (detects palette-starved unreadable black text in mixed frames)."""
    ys: List[int] = []
    for _, od in bot_objs:
        g = decode_rle_grid(od["rle"], od["w"], od["h"])
        for eid in np.unique(g).tolist():
            ent = pal.get(eid)
            if ent and ent[3] >= 128:
                ys.append(int(ent[0]))
    return max(ys) if ys else None


def is_stylized_chromatic_fill(
    objs: Sequence[Tuple[dict, dict]],
    pal: Dict[int, Tuple[int, int, int, int]],
    chroma_thr: int = 16,
    min_ratio: float = 0.55,
) -> bool:
    """Return True if an object's bright opaque interior fill (Y>=70, A>=200) is predominantly
    saturated chromatic (>55% of bright pixels have max(|Cr-128|,|Cb-128|) > 16).
    Protects stylized colored-fill lyrics/signs sitting inside the bottom dialogue box
    (e.g. rainbow/flame/gold/ice end-credit lyrics) from being crushed into grayscale/black,
    while still allowing ordinary neutral-fill dialogue with colored outlines to be unified."""
    neut_px = 0
    chrom_px = 0
    for _, od in objs:
        g = decode_rle_grid(od["rle"], od["w"], od["h"])
        vals, cnts = np.unique(g, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            ent = pal.get(v)
            if not ent or ent[3] < 200 or ent[0] < 70:
                continue
            if max(abs(int(ent[1]) - 128), abs(int(ent[2]) - 128)) <= chroma_thr:
                neut_px += int(c)
            else:
                chrom_px += int(c)
    tot = neut_px + chrom_px
    return tot > 50 and (chrom_px / float(tot)) >= min_ratio


def same_bottom_dialogue(
    prev_objs: Sequence[Tuple[dict, dict]],
    prev_pal: Dict[int, Tuple[int, int, int, int]],
    prev_hash: bytes,
    cur_objs: Sequence[Tuple[dict, dict]],
    cur_pal: Dict[int, Tuple[int, int, int, int]],
    cur_hash: bytes,
    prev_ya: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[bool, Optional[List[Tuple[np.ndarray, np.ndarray]]]]:
    """Return True if two adjacent bottom dialogues represent the same static line
    (exact pixel hash OR identical object bboxes with palette-jitter / alpha-fade visual equivalence).
    Rejects even single-character text edits sharing an identical bounding box."""
    if prev_hash == cur_hash:
        return True, prev_ya
    if len(prev_objs) != len(cur_objs):
        return False, prev_ya
    for (c0, od0), (c1, od1) in zip(prev_objs, cur_objs):
        if c0["x"] != c1["x"] or c0["y"] != c1["y"] or od0["w"] != od1["w"] or od0["h"] != od1["h"]:
            return False, prev_ya
    if prev_ya is None:
        prev_ya = _decode_bottom_ya(prev_objs, prev_pal)
    cur_ya = _decode_bottom_ya(cur_objs, cur_pal)
    max_a0 = max((float(a.max()) for _, a in prev_ya if a.size), default=0.0)
    max_a1 = max((float(a.max()) for _, a in cur_ya if a.size), default=0.0)
    if max_a0 < 8.0 and max_a1 < 8.0:
        return True, prev_ya
    if min(max_a0, max_a1) < 24.0:
        # Dim fade-in/out edge frame: verify dim silhouette sits inside the brighter frame's glyph mask
        dim_total = 0
        dim_hit = 0
        for (y0, a0), (y1, a1) in zip(prev_ya, cur_ya):
            if max_a0 <= max_a1:
                ad, ab, md, mb = a0, a1, max_a0, max_a1
            else:
                ad, ab, md, mb = a1, a0, max_a1, max_a0
            dm = ad >= max(4.0, md * 0.35)
            n_dm = int(dm.sum())
            if n_dm == 0:
                continue
            dim_total += n_dm
            dim_hit += int((ab[dm] >= max(8.0, mb * 0.15)).sum())
        return (dim_total > 0 and (dim_hit / dim_total) >= 0.90), prev_ya

    fg_total = 0
    fg_na_big = 0
    na_sum = 0.0
    bv_total = 0
    bv_y_big = 0
    y_sum = 0.0
    for (y0, a0), (y1, a1) in zip(prev_ya, cur_ya):
        na0 = a0 / max_a0
        na1 = a1 / max_a1
        fg = (na0 > 0.35) | (na1 > 0.35)
        n_fg = int(fg.sum())
        if n_fg > 0:
            fg_total += n_fg
            dna = np.abs(na0[fg] - na1[fg])
            na_sum += float(dna.sum())
            fg_na_big += int((dna > 0.25).sum())
        bv = (na0 > 0.50) & (na1 > 0.50)
        n_bv = int(bv.sum())
        if n_bv > 0:
            bv_total += n_bv
            dy = np.abs(y0[bv] - y1[bv])
            y_sum += float(dy.sum())
            bv_y_big += int((dy > 40.0).sum())
    if fg_total == 0:
        return False, prev_ya
    mean_dna = na_sum / fg_total
    big_dna = fg_na_big / fg_total
    mean_dy = y_sum / max(1, bv_total)
    big_dy = bv_y_big / max(1, bv_total)
    is_same = (mean_dna <= 0.03) and (big_dna <= 0.01) and (mean_dy <= 12.0) and (big_dy <= 0.01)
    return is_same, prev_ya


def nonbot_pixel_hash(nonbot_objs: Sequence[Tuple[dict, dict]], pal: Dict[int, Tuple[int, int, int, int]]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for c, od in nonbot_objs:
        h.update(struct.pack(">HHHH", c["x"], c["y"], od["w"], od["h"]))
        h.update(od["rle"])
    for eid in sorted(pal.keys()):
        h.update(bytes([eid, *pal[eid]]))
    return h.digest()


# ------------------ Lossless color remapping & palette isolation ------------------
def remap_entry_to_spec_black(
    y: int,
    cr: int,
    cb: int,
    a: int,
    y_max: int = 222,
    target_ycbcr: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, int, int, int]:
    """Map neutral OR colored-outline dialogue palette entry to target warm-gray fill + pure black outline."""
    if a == 0:
        return (16, 128, 128, 0)
    ty, tcr, tcb = target_ycbcr if target_ycbcr is not None else (TARGET_Y, TARGET_CR, TARGET_CB)
    sat = ((cr - 128) ** 2 + (cb - 128) ** 2) ** 0.5
    if sat <= 10.0:
        t = max(0.0, min(1.0, (y - 16.0) / max(1.0, y_max - 16.0)))
        ny = int(round(16 + t * (ty - 16)))
        ncr = int(round(128 + t * (tcr - 128)))
        ncb = int(round(128 + t * (tcb - 128)))
        return (ny, ncr, ncb, a)
    # Chromatic outline/glow -> pure black outline while preserving fill transition
    t_white = max(0.0, min(1.0, (y - 150.0) / max(1.0, y_max - 150.0))) * max(0.0, 1.0 - sat / 65.0)
    ny = int(round(16 + t_white * (ty - 16)))
    ncr = int(round(128 + t_white * (tcr - 128)))
    ncb = int(round(128 + t_white * (tcb - 128)))
    na = a
    if a < 180 and t_white < 0.05:
        na = int(round(a * (0.45 + 0.55 * (a / 180.0))))
    return (ny, ncr, ncb, na)


def remap_pal_to_spec(
    pal: Dict[int, Tuple[int, int, int, int]],
    mode: str = "spec_black",
    used_ids: Optional[Sequence[int]] = None,
    target_rgb: Optional[Tuple[int, int, int]] = None,
) -> Dict[int, Tuple[int, int, int, int]]:
    """Remap dialogue palette entries to target fill (#E8E4E4 SDR / #B6B2B2 HDR) + pure black.
    mode='spec_black'  : unifies white, TV.601 darkened neutral, AND colored protagonist outlines.
    mode='neutral_only': lifts/calibrates neutral ramp only (leaves chromatic entries unchanged).
    mode='none'        : returns palette copy unchanged.
    When `used_ids` is given, `y_max` is estimated solely from those referenced palette indices so
    stale unused FX entries lingering in an epoch palette cannot double-darken bottom dialogues.
    """
    if mode == "none":
        return dict(pal)
    rgb = resolve_target_rgb(target_rgb) if target_rgb is not None else TARGET_RGB
    ty, tcr, tcb = rgb_to_ycbcr709(*rgb)
    used_set = set(used_ids) if used_ids is not None else None
    neutral_ys = [
        y for eid, (y, cr, cb, a) in pal.items()
        if (used_set is None or eid in used_set)
        and a >= 200 and abs(cr - 128) <= 8 and abs(cb - 128) <= 8
    ]
    if not neutral_ys and used_set is not None:
        neutral_ys = [y for _, (y, cr, cb, a) in pal.items() if a >= 200 and abs(cr - 128) <= 8 and abs(cb - 128) <= 8]
    y_max = max(neutral_ys) if neutral_ys else 222
    y_floor = min(170, max(120, ty - 5))
    if y_max < y_floor:
        y_max = 199 if mode == "neutral_only" else 222
    out: Dict[int, Tuple[int, int, int, int]] = {}
    for eid, (y, cr, cb, a) in pal.items():
        if a == 0:
            out[eid] = (16, 128, 128, 0)
            continue
        if mode == "neutral_only":
            if abs(cr - 128) <= 6 and abs(cb - 128) <= 6:
                t = max(0.0, min(1.0, (y - 16.0) / max(1.0, y_max - 16.0)))
                out[eid] = (
                    int(round(16 + t * (ty - 16))),
                    int(round(128 + t * (tcr - 128))),
                    int(round(128 + t * (tcb - 128))),
                    a,
                )
            else:
                out[eid] = (y, cr, cb, a)
        else:
            out[eid] = remap_entry_to_spec_black(y, cr, cb, a, y_max, target_ycbcr=(ty, tcr, tcb))
    return out


def spec_ass_style_params(cw: int = 1920, ch: int = 1080) -> Tuple[str, str, str, int, int]:
    """Return proportionally scaled `(fs_zh_s, fs_en_s, bord_s, mx, my)` for the 方正粗圆_GBK spec."""
    sy, sx = ch / 1080.0, cw / 1920.0
    return fmt_num(75.0 * sy), fmt_num(50.0 * sy), fmt_num(2.0 * sy), int(round(10.0 * sx)), int(round(10.0 * sy))


def spec_ass_style_line(cw: int = 1920, ch: int = 1080, target_rgb: Optional[Tuple[int, int, int]] = None) -> str:
    fs_zh_s, _, bord_s, mx, my = spec_ass_style_params(cw, ch)
    rgb = resolve_target_rgb(target_rgb) if target_rgb is not None else TARGET_RGB
    pri_bgr = rgb_to_ass_bgr(rgb)
    return (
        f"Style: {STYLE_NAME},方正粗圆_GBK,{fs_zh_s},{pri_bgr},&H000000FF,&H00000000,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,{bord_s},{bord_s},2,{mx},{mx},{my},1"
    )


def build_spec_ass_header(cw: int = 1920, ch: int = 1080, target_rgb: Optional[Tuple[int, int, int]] = None) -> List[str]:
    """Canonical `[Script Info]` + `[V4+ Styles]` + `[Events]` header with `YCbCr Matrix: None`."""
    return [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {cw}",
        f"PlayResY: {ch}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: None",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        spec_ass_style_line(cw, ch, target_rgb=target_rgb),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]


# ------------------ libass batch renderer & 128-entry PGS quantizer ------------------
def batch_render_spec_lines(
    items: Sequence[dict],
    work_dir: str | Path,
    font_dir: Optional[str] = None,
    canvas: Tuple[int, int] = (1920, 1080),
    chunk_size: int = 160,
    target_rgb: Optional[Tuple[int, int, int]] = None,
) -> Dict[str, Tuple[int, int, int, int, np.ndarray]]:
    """Render replacement/retypeset/inserted dialogue lines via chunked ffmpeg+libass rawvideo RGBA pipe
    (YCbCr Matrix: None & alpha=1, zero temp PNG disk I/O).
    Each item: {tag, zh?, en?, ass_text?}
    """
    if not items:
        return {}
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    fdir = font_dir or find_default_font_dir()
    cw, ch = canvas
    _, fs_en_s, _, _, _ = spec_ass_style_params(cw, ch)
    header_lines = build_spec_ass_header(cw, ch, target_rgb=target_rgb)

    fd = escape_ffmpeg_filter_path(fdir)
    ffmpeg_bin = find_ffmpeg(need_libass=True)
    frame_bytes = cw * ch * 4
    c_step = max(1, int(chunk_size))
    rendered: Dict[str, Tuple[int, int, int, int, np.ndarray]] = {}

    for c0 in range(0, len(items), c_step):
        chunk = items[c0 : c0 + c_step]
        lines = list(header_lines)
        for local_i, it in enumerate(chunk):
            s_h, s_m, s_s = local_i // 3600, (local_i % 3600) // 60, local_i % 60
            e_t = local_i + 1
            e_h, e_m, e_s = e_t // 3600, (e_t % 3600) // 60, e_t % 60
            if it.get("ass_text"):
                body = sanitize_ass_text(it["ass_text"])
            elif it.get("en"):
                zh_s = sanitize_ass_text(it.get("zh", ""))
                en_s = sanitize_ass_text(it.get("en", ""))
                body = f"{zh_s}\\N{{\\fs{fs_en_s}}}{en_s}"
            else:
                body = sanitize_ass_text(it.get("zh", ""))
            lines.append(f"Dialogue: 0,{s_h}:{s_m:02d}:{s_s:02d}.00,{e_h}:{e_m:02d}:{e_s:02d}.00,统一对白,,0,0,0,,{body}")

        ass_p = wd / f"edits_chunk_{c0:05d}.ass"
        ass_p.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        ap = escape_ffmpeg_filter_path(ass_p)
        cmd = [
            ffmpeg_bin, "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black@0.0:s={cw}x{ch}:r=1:d={len(chunk)},format=rgba",
            "-vf", f"ass='{ap}':fontsdir='{fd}':alpha=1",
            "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        try:
            for local_i, it in enumerate(chunk):
                buf = proc.stdout.read(frame_bytes)
                if len(buf) != frame_bytes:
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    proc.wait()
                    raise RuntimeError(f"Short RGBA frame read for tag={it['tag']} (got {len(buf)}/{frame_bytes}): {err_txt[-400:]}")
                rgba = np.frombuffer(buf, dtype=np.uint8).reshape((ch, cw, 4))
                alpha = rgba[:, :, 3]
                ys = np.flatnonzero(np.any(alpha > 0, axis=1))
                if len(ys) == 0:
                    raise RuntimeError(f"Empty libass render for tag={it['tag']}")
                y1, y2 = int(ys[0]), int(ys[-1]) + 1
                xs = np.flatnonzero(np.any(alpha[y1:y2, :] > 0, axis=0))
                x1, x2 = int(xs[0]), int(xs[-1]) + 1
                rendered[it["tag"]] = (x1, y1, x2 - x1, y2 - y1, rgba[y1:y2, x1:x2].copy())
            err_tail = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg libass chunk render failed (rc={rc}): {err_tail[-400:]}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            ass_p.unlink(missing_ok=True)
    return rendered


def quantize_spec_rgba(
    crop: np.ndarray,
    slot_pool: Optional[Tuple[int, List[int]]] = None,
    readonly_pal: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
    target_rgb: Optional[Tuple[int, int, int]] = None,
) -> Tuple[Dict[int, Tuple[int, int, int, int]], bytes]:
    """Quantize spec-rendered RGBA crop into crisp 128-entry warm-gray/black PGS palette + RLE.
    When `slot_pool` has very few free slots (< 8) on dense mixed frames, allocates key black/white
    anchors first and supplements with read-only matching entries from `readonly_pal` instead of failing.
    """
    h, w, _ = crop.shape
    rgb = resolve_target_rgb(target_rgb) if target_rgb is not None else TARGET_RGB
    ty_t, tcr_t, tcb_t = rgb_to_ycbcr709(*rgb)
    alpha = crop[:, :, 3].astype(np.float32)
    lum = 0.2126 * crop[:, :, 0] + 0.7152 * crop[:, :, 1] + 0.0722 * crop[:, :, 2]
    target_lum = max(1.0, 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])

    if slot_pool is None:
        trans_id = 0
        n_a, n_l = 63, 64
        a_ids = list(range(1, 64))
        l_ids = list(range(64, 128))
    else:
        trans_id, avail = slot_pool
        k_tot = min(len(avail), 96)
        if k_tot < 8:
            # Starved mixed frame: allocate free slots to fill / black outline anchors first,
            # then map pixels against (allocated new entries + read-only non-bottom palette entries).
            pal_new: Dict[int, Tuple[int, int, int, int]] = {}
            if readonly_pal is None or trans_id not in readonly_pal:
                pal_new[trans_id] = (16, 128, 128, 0)
            anchors = [
                (ty_t, tcr_t, tcb_t, 255),
                (16, 128, 128, 255),
                (int(round(16 + 0.55 * (ty_t - 16))), int(round(128 + 0.55 * (tcr_t - 128))), 128, 255),
                (16, 128, 128, 140),
                (int(round(16 + 0.80 * (ty_t - 16))), tcr_t, tcb_t, 255),
                (int(round(16 + 0.30 * (ty_t - 16))), 128, 128, 255),
                (16, 128, 128, 70),
            ]
            for eid, val in zip(avail, anchors):
                pal_new[eid] = val
            combined: Dict[int, Tuple[int, int, int, int]] = dict(readonly_pal or {})
            combined.update(pal_new)
            opaque_pool = [(k, v) for k, v in combined.items() if v[3] > 0]
            if not opaque_pool:
                raise RuntimeError(f"No usable palette slots ({k_tot}) for mixed-frame isolation")
            p_ids = np.array([k for k, _ in opaque_pool], dtype=np.uint8)
            p_y = np.array([v[0] for _, v in opaque_pool], dtype=np.float32)
            p_cr = np.array([v[1] for _, v in opaque_pool], dtype=np.float32)
            p_cb = np.array([v[2] for _, v in opaque_pool], dtype=np.float32)
            p_a = np.array([v[3] for _, v in opaque_pool], dtype=np.float32)

            grid = np.full((h, w), trans_id, dtype=np.uint8)
            mask_vis = alpha >= 2.0
            if bool(np.any(mask_vis)):
                t_lit = np.clip((lum[mask_vis] / target_lum) * (alpha[mask_vis] / 255.0), 0.0, 1.0)
                is_lit = lum[mask_vis] > 10.0
                ty = np.where(is_lit, 16.0 + t_lit * (ty_t - 16.0), 16.0)
                tcr = np.where(is_lit, 128.0 + t_lit * (tcr_t - 128.0), 128.0)
                tcb = np.where(is_lit, 128.0 + t_lit * (tcb_t - 128.0), 128.0)
                ta = np.where(is_lit, 255.0, alpha[mask_vis])
                # Vectorized nearest match in chunks to bound peak memory
                vis_out = np.empty(ty.shape[0], dtype=np.uint8)
                for c0 in range(0, ty.shape[0], 4096):
                    c1 = c0 + 4096
                    dy = ty[c0:c1, None] - p_y[None, :]
                    dcr = tcr[c0:c1, None] - p_cr[None, :]
                    dcb = tcb[c0:c1, None] - p_cb[None, :]
                    da = ta[c0:c1, None] - p_a[None, :]
                    dist = dy * dy + da * da + 4.0 * (dcr * dcr + dcb * dcb)
                    vis_out[c0:c1] = p_ids[np.argmin(dist, axis=1)]
                grid[mask_vis] = vis_out
            return pal_new, encode_rle_grid(grid)
        n_a = max(4, k_tot // 2)
        n_l = k_tot - n_a
        a_ids = avail[:n_a]
        l_ids = avail[n_a : n_a + n_l]

    pal: Dict[int, Tuple[int, int, int, int]] = {trans_id: (16, 128, 128, 0)}
    for i, eid in enumerate(a_ids):
        pal[eid] = (16, 128, 128, int(round((i + 1) * 255.0 / n_a)))
    for i, eid in enumerate(l_ids):
        t = i / max(1, n_l - 1)
        pal[eid] = (
            int(round(16 + t * (ty_t - 16))),
            int(round(128 + t * (tcr_t - 128))),
            int(round(128 + t * (tcb_t - 128))),
            255,
        )

    grid = np.full((h, w), trans_id, dtype=np.uint8)
    mask_trans = alpha < 2.0
    mask_lit = (~mask_trans) & (lum > 10.0)
    mask_blk = (~mask_trans) & (~mask_lit)

    a_arr = np.array(a_ids, dtype=np.uint8)
    l_arr = np.array(l_ids, dtype=np.uint8)
    ia = np.clip(np.round(alpha[mask_blk] * (n_a - 1) / 255.0), 0, n_a - 1).astype(np.int32)
    grid[mask_blk] = a_arr[ia]
    t_lit = np.clip((lum[mask_lit] / target_lum) * (alpha[mask_lit] / 255.0), 0.0, 1.0)
    il = np.clip(np.round(t_lit * (n_l - 1)), 0, n_l - 1).astype(np.int32)
    grid[mask_lit] = l_arr[il]
    return pal, encode_rle_grid(grid)


def quantize_rgba_fullcolor(
    crop: np.ndarray,
    slot_pool: Optional[Tuple[int, List[int]]] = None,
) -> Tuple[Dict[int, Tuple[int, int, int, int]], bytes]:
    """Quantize arbitrary colored RGBA crop (e.g., styled ASS signs/FX) into BT.709 PGS palette + RLE.
    Preserves transparent slot 0 (or trans_id) and handles alpha antialiasing cleanly via FASTOCTREE.
    """
    h, w, _ = crop.shape
    if slot_pool is None:
        trans_id = 0
        avail = list(range(1, 256))
    else:
        trans_id, avail = slot_pool
    max_cols = max(2, min(len(avail), 255))

    alpha = crop[:, :, 3]
    mask_trans = alpha < 2
    if bool(np.all(mask_trans)):
        pal = {trans_id: (16, 128, 128, 0)}
        return pal, encode_rle_grid(np.full((h, w), trans_id, dtype=np.uint8))

    # Quantize full 4-channel RGBA using Pillow FASTOCTREE (natively supports RGBA palettes)
    im_rgba = Image.fromarray(crop, mode="RGBA")
    q_im = im_rgba.quantize(colors=max_cols, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    raw_idx = np.array(q_im, dtype=np.uint8)
    raw_pal = q_im.getpalette(rawmode="RGBA") or []
    # Map used non-transparent indices into `avail` slots
    pal: Dict[int, Tuple[int, int, int, int]] = {trans_id: (16, 128, 128, 0)}
    lut = np.full(256, trans_id, dtype=np.uint8)
    used_q = sorted(int(v) for v in np.unique(raw_idx[~mask_trans]).tolist())
    slot_i = 0
    for qid in used_q:
        base = qid * 4
        if base + 4 > len(raw_pal):
            continue
        r, g, b, a = raw_pal[base : base + 4]
        if a < 2:
            lut[qid] = trans_id
            continue
        if slot_i >= len(avail):
            break
        eid = avail[slot_i]
        slot_i += 1
        y, cr, cb = rgb_to_ycbcr709(int(r), int(g), int(b))
        pal[eid] = (y, cr, cb, int(a))
        lut[qid] = eid

    grid = lut[raw_idx]
    grid[mask_trans] = trans_id
    return pal, encode_rle_grid(grid)


def split_rgba_by_vertical_gap(
    rgba_full: np.ndarray,
    min_gap: int = 16,
) -> List[Tuple[int, int, int, int, np.ndarray]]:
    """Crop full-canvas RGBA into 1 or 2 non-overlapping bounding-box crops (e.g., upper sign + bottom dialogue)
    when separated by a clean 100%-transparent horizontal band >= min_gap px.
    Returns [(x, y, w, h, crop_rgba), ...].
    """
    a = rgba_full[:, :, 3]
    ys = np.flatnonzero(np.any(a >= 2, axis=1))
    if len(ys) == 0:
        return []
    y_top, y_bot = int(ys[0]), int(ys[-1])
    row_nonempty = np.any(a[y_top : y_bot + 1, :] >= 2, axis=1)

    # Find largest vertical transparent gap inside [y_top, y_bot]
    best_gap = None
    in_gap = False
    g0 = 0
    for dy, ne in enumerate(row_nonempty.tolist()):
        if not ne:
            if not in_gap:
                in_gap = True
                g0 = dy
        elif in_gap:
            g_len = dy - g0
            if g_len >= min_gap and (best_gap is None or g_len > best_gap[2]):
                best_gap = (y_top + g0, y_top + dy - 1, g_len)
            in_gap = False

    bands = [(y_top, y_bot)] if best_gap is None else [(y_top, best_gap[0] - 1), (best_gap[1] + 1, y_bot)]
    out: List[Tuple[int, int, int, int, np.ndarray]] = []
    for b0, b1 in bands:
        sub_a = a[b0 : b1 + 1, :]
        rys = np.flatnonzero(np.any(sub_a >= 2, axis=1))
        rxs = np.flatnonzero(np.any(sub_a >= 2, axis=0))
        if len(rys) == 0 or len(rxs) == 0:
            continue
        yy0, yy1 = b0 + int(rys[0]), b0 + int(rys[-1]) + 1
        xx0, xx1 = int(rxs[0]), int(rxs[-1]) + 1
        out.append((xx0, yy0, xx1 - xx0, yy1 - yy0, rgba_full[yy0:yy1, xx0:xx1].copy()))
    return out


def make_wds_for_objs(objs: Sequence[Tuple[dict, dict]], is_bot_flags: Optional[Sequence[bool]] = None) -> List[dict]:
    """Build valid 1- or 2-window non-overlapping WDS for a display set."""
    boxes = []
    for c, od in objs:
        x, y, cw, ch = obj_bbox(c, od)
        boxes.append((x, y, x + cw, y + ch))
    if len(objs) == 1:
        x1, y1, x2, y2 = boxes[0]
        objs[0][0]["wid"] = 0
        return [{"wid": 0, "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}]

    if is_bot_flags is not None:
        g0 = [i for i, b in enumerate(is_bot_flags) if not b]
        g1 = [i for i, b in enumerate(is_bot_flags) if b]
        if g0 and g1:
            b0 = (min(boxes[i][0] for i in g0), min(boxes[i][1] for i in g0), max(boxes[i][2] for i in g0), max(boxes[i][3] for i in g0))
            b1 = (min(boxes[i][0] for i in g1), min(boxes[i][1] for i in g1), max(boxes[i][2] for i in g1), max(boxes[i][3] for i in g1))
            overlap = not (b0[2] <= b1[0] or b1[2] <= b0[0] or b0[3] <= b1[1] or b1[3] <= b0[1])
            if not overlap:
                for i in g0:
                    objs[i][0]["wid"] = 0
                for i in g1:
                    objs[i][0]["wid"] = 1
                return [
                    {"wid": 0, "x": b0[0], "y": b0[1], "w": b0[2] - b0[0], "h": b0[3] - b0[1]},
                    {"wid": 1, "x": b1[0], "y": b1[1], "w": b1[2] - b1[0], "h": b1[3] - b1[1]},
                ]
    bx1 = min(b[0] for b in boxes)
    by1 = min(b[1] for b in boxes)
    bx2 = max(b[2] for b in boxes)
    by2 = max(b[3] for b in boxes)
    for c, _ in objs:
        c["wid"] = 0
    return [{"wid": 0, "x": bx1, "y": by1, "w": bx2 - bx1, "h": by2 - by1}]


def emit_epoch_start_ds(
    pts: int,
    dts: int,
    fr: int,
    comp_num: int,
    pal_id: int,
    pal_entries: Dict[int, Tuple[int, int, int, int]],
    objs: Sequence[Tuple[dict, dict]],
    canvas: Tuple[int, int] = (1920, 1080),
    is_bot_flags: Optional[Sequence[bool]] = None,
) -> Tuple[bytes, List[dict]]:
    dts_use = max(0, pts - 90) if (dts > pts or dts == 0) else dts
    wds_pts = max(dts_use, pts - 45)
    clean_objs = []
    for new_oid, (c, od) in enumerate(objs):
        c2 = dict(c)
        c2["id"] = new_oid
        od2 = dict(od)
        od2["id"] = new_oid
        clean_objs.append((c2, od2))
    wins = make_wds_for_objs(clean_objs, is_bot_flags=is_bot_flags)
    pcs = {
        "w": canvas[0], "h": canvas[1], "fr": fr, "comp_num": comp_num & 0xFFFF,
        "state": 0x80, "pal_upd": 0, "pal_id": pal_id, "comps": [c for c, _ in clean_objs],
    }
    out = bytearray()
    out += make_seg(pts, dts_use, 0x16, build_pcs(pcs))
    out += make_seg(wds_pts, dts_use, 0x17, build_wds(wins))
    out += make_seg(dts_use, 0, 0x14, build_pds(pal_id, 0, pal_entries))
    for _, od in clean_objs:
        out += b"".join(build_ods_segments(wds_pts, dts_use, od["id"], 0, od["w"], od["h"], od["rle"]))
    out += make_seg(wds_pts, 0, 0x80, b"")
    return bytes(out), wins


def emit_clear_ds(
    pts: int,
    dts: int,
    fr: int,
    comp_num: int,
    pal_id: int,
    last_wins: Optional[Sequence[dict]],
    canvas: Tuple[int, int] = (1920, 1080),
) -> bytes:
    dts_use = max(0, pts - 45) if (dts > pts or dts == 0) else dts
    wds_pts = max(dts_use, pts - 20)
    pcs = {
        "w": canvas[0], "h": canvas[1], "fr": fr, "comp_num": comp_num & 0xFFFF,
        "state": 0x00, "pal_upd": 0, "pal_id": pal_id, "comps": [],
    }
    wins = list(last_wins) if last_wins else [{"wid": 0, "x": 0, "y": 0, "w": 1, "h": 1}]
    out = bytearray()
    out += make_seg(pts, dts_use, 0x16, build_pcs(pcs))
    out += make_seg(wds_pts, dts_use, 0x17, build_wds(wins))
    out += make_seg(wds_pts, 0, 0x80, b"")
    return bytes(out)


def isolate_mixed_palette_and_patch_bottom(
    nonbot_objs: Sequence[Tuple[dict, dict]],
    bot_objs: Sequence[Tuple[dict, dict]],
    orig_pal: Dict[int, Tuple[int, int, int, int]],
    recolor_mode: str = "spec_black",
    edited_rgba: Optional[Tuple[int, int, int, int, np.ndarray]] = None,
    target_rgb: Optional[Tuple[int, int, int]] = None,
) -> Tuple[Dict[int, Tuple[int, int, int, int]], List[Tuple[dict, dict]], List[bool]]:
    """Keep 100% of non-bottom object pixels & colors bit-identical while patching bottom dialogue
    via isolated palette entries (supports both lossless PDS remap and libass RGBA replacement).
    """
    nonbot_used = set()
    for _, od in nonbot_objs:
        g = decode_rle_grid(od["rle"], od["w"], od["h"])
        nonbot_used.update(np.unique(g).tolist())

    new_pal = {eid: orig_pal.get(eid, (16, 128, 128, 0)) for eid in nonbot_used}
    zero_alpha_used = [eid for eid in nonbot_used if new_pal[eid][3] == 0]
    free_init = [eid for eid in range(256) if eid not in nonbot_used]
    if zero_alpha_used:
        trans_id = zero_alpha_used[0]
    elif free_init:
        trans_id = free_init[-1]
        new_pal[trans_id] = (16, 128, 128, 0)
    else:
        trans_id = 0
    free_slots = [eid for eid in range(256) if eid not in new_pal]

    if edited_rgba is not None:
        x1, y1, w, h, crop = edited_rgba
        dlg_pal, dlg_rle = quantize_spec_rgba(crop, slot_pool=(trans_id, free_slots), readonly_pal=new_pal, target_rgb=target_rgb)
        new_pal.update(dlg_pal)
        new_bot = [({"id": 0, "wid": 1, "flag": 0, "x": x1, "y": y1, "crop": None}, {"id": 0, "w": w, "h": h, "rle": dlg_rle})]
        objs = list(nonbot_objs) + new_bot
        flags = [False] * len(nonbot_objs) + [True] * len(new_bot)
        return new_pal, objs, flags

    bot_grids = []
    bot_counts: Dict[int, int] = {}
    for c, od in bot_objs:
        g = decode_rle_grid(od["rle"], od["w"], od["h"])
        bot_grids.append((c, od, g))
        vals, cnts = np.unique(g, return_counts=True)
        for v, cnt in zip(vals.tolist(), cnts.tolist()):
            bot_counts[int(v)] = bot_counts.get(int(v), 0) + int(cnt)
    bot_used = set(bot_counts.keys())
    bot_only_pal = {eid: orig_pal[eid] for eid in bot_used if eid in orig_pal}
    remapped_full = remap_pal_to_spec(bot_only_pal, mode=recolor_mode, target_rgb=target_rgb)

    # Prioritize dominant bottom dialogue entries (text fill & opaque outline) by pixel count descending
    # so dense mixed frames never exhaust free slots on rare low-alpha edge indices.
    def _bot_priority(eid: int) -> Tuple[int, int, int]:
        tv = remapped_full.get(eid, (16, 128, 128, 0))
        return (-bot_counts.get(eid, 0), -tv[3], -tv[0])

    remap_idx: Dict[int, int] = {}
    val_to_eid: Dict[Tuple[int, int, int, int], int] = {}
    for eid in sorted(bot_used, key=_bot_priority):
        target_val = remapped_full.get(eid, (16, 128, 128, 0))
        if target_val[3] == 0:
            remap_idx[eid] = trans_id
            continue
        if target_val in val_to_eid:
            remap_idx[eid] = val_to_eid[target_val]
            continue
        # Reuse a perceptually identical read-only entry already in `new_pal` before consuming free slots
        near_ro = None
        for k_ex, v_ex in new_pal.items():
            if v_ex[3] > 0 and (
                abs(v_ex[0] - target_val[0]) <= 2
                and abs(v_ex[1] - target_val[1]) <= 2
                and abs(v_ex[2] - target_val[2]) <= 2
                and abs(v_ex[3] - target_val[3]) <= 3
            ):
                near_ro = k_ex
                break
        if near_ro is not None:
            remap_idx[eid] = near_ro
            val_to_eid[target_val] = near_ro
        elif eid not in new_pal:
            new_pal[eid] = target_val
            val_to_eid[target_val] = eid
            remap_idx[eid] = eid
            if eid in free_slots:
                free_slots.remove(eid)
        elif free_slots:
            nid = free_slots.pop(0)
            new_pal[nid] = target_val
            val_to_eid[target_val] = nid
            remap_idx[eid] = nid
        else:
            # Search ALL visible entries in `new_pal` (including read-only non-bottom whites/blacks),
            # never restricting solely to `val_to_eid`.
            pool = [(v, k) for k, v in new_pal.items() if v[3] > 0]
            if not pool:
                pool = [(v, k) for k, v in new_pal.items()]
            _, best_id = min(
                pool,
                key=lambda kv: (kv[0][0] - target_val[0]) ** 2
                + (kv[0][3] - target_val[3]) ** 2
                + 4 * ((kv[0][1] - target_val[1]) ** 2 + (kv[0][2] - target_val[2]) ** 2),
            )
            remap_idx[eid] = best_id

    lut = np.arange(256, dtype=np.uint8)
    for k, v in remap_idx.items():
        lut[k] = v

    new_bot = []
    for c, od, g in bot_grids:
        new_bot.append((dict(c), {"id": od["id"], "w": od["w"], "h": od["h"], "rle": encode_rle_grid(lut[g])}))
    objs = list(nonbot_objs) + new_bot
    flags = [False] * len(nonbot_objs) + [True] * len(new_bot)
    return new_pal, objs, flags


# ------------------ PQ / SDR palette range analyzer (ProofPGS-inspired) ------------------
def pq_signal_to_nits(e_prime: float) -> float:
    """SMPTE ST 2084 (PQ) EOTF: convert normalized non-linear signal [0..1] to luminance in nits."""
    e = max(0.0, min(1.0, float(e_prime)))
    if e <= 0.0:
        return 0.0
    m1 = 2610.0 / 16384.0
    m2 = (2523.0 / 4096.0) * 128.0
    c1 = 3424.0 / 4096.0
    c2 = (2413.0 / 4096.0) * 32.0
    c3 = (2392.0 / 4096.0) * 32.0
    n = e ** (1.0 / m2)
    num = max(n - c1, 0.0)
    den = max(c2 - c3 * n, 1e-12)
    return 10000.0 * ((num / den) ** (1.0 / m1))


def analyze_pgs_color_range(
    pgs: FastPgs,
    box_cfg: Optional[dict] = None,
    video_transfer: Optional[str] = None,
) -> dict:
    """Analyze PGS palette luminance & SMPTE ST 2084 PQ plausibility to distinguish
    SDR (BT.709 bright / normal / TV.601 darkened) vs HDR/PQ-mastered palettes.
    Prevents accidentally lifting native HDR/PQ subtitles with SDR #E8E4E4 calibration.
    """
    cfg = dict(DEFAULT_DIALOGUE_BOX)
    if box_cfg:
        cfg.update(box_cfg)
    ch = pgs.canvas[1]

    # Sample up to 200 visible events (preferring bottom dialogue via union-bbox partition if present, else all events)
    bot_evs = []
    for ev in pgs.events:
        bot_o, _ = partition_event_objs(ev, cfg, canvas_h=ch)
        if bot_o:
            bot_evs.append((ev, bot_o))
    pool = bot_evs if bot_evs else [(ev, ev["objs"]) for ev in pgs.events]
    step = max(1, len(pool) // 200)

    ev_max_ys: List[int] = []
    ev_max_e2020: List[float] = []
    for ev, sample_objs in pool[::step]:
        # Only inspect palette indices actually used by sampled pixels (avoid unused template entries!)
        used = set()
        for _, od in sample_objs:
            g = decode_rle_grid(od["rle"], od["w"], od["h"])
            used.update(np.unique(g).tolist())
        ys = []
        es = []
        for eid in used:
            ent = ev["pal"].get(eid)
            if not ent or ent[3] < 200:
                continue
            y, cr, cb, _ = ent
            ys.append(y)
            # BT.2020 limited-range YCbCr -> normalized RGB peak
            yn = max(0.0, min(1.0, (y - 16.0) / 219.0))
            cb_n = (cb - 128.0) / 224.0
            cr_n = (cr - 128.0) / 224.0
            r2020 = max(0.0, min(1.0, yn + 1.4746 * cr_n))
            g2020 = max(0.0, min(1.0, yn - 0.164553 * cb_n - 0.571353 * cr_n))
            b2020 = max(0.0, min(1.0, yn + 1.8814 * cb_n))
            es.append(max(r2020, g2020, b2020))
        if ys:
            ev_max_ys.append(max(ys))
            ev_max_e2020.append(max(es))

    if not ev_max_ys:
        return {"classification": "UNKNOWN", "samples": 0, "warning": None}

    y_p50 = int(round(float(np.percentile(ev_max_ys, 50))))
    y_p95 = int(round(float(np.percentile(ev_max_ys, 95))))
    y_max = int(max(ev_max_ys))
    e_p95 = float(np.percentile(ev_max_e2020, 95))
    pq_p95_nits = round(pq_signal_to_nits(e_p95), 1)
    pq_max_nits = round(pq_signal_to_nits(max(ev_max_e2020)), 1)

    warning = None
    if pq_p95_nits <= 600.0 and y_p95 >= 80:
        cls = "HDR_PQ_LIKELY"
        warning = (
            f"Palette peak Y_p95={y_p95} (~{pq_p95_nits} nits under PQ) matches HDR/PQ-mastered subtitles "
            f"(BT.2020+PQ). Do NOT blindly apply SDR #E8E4E4 lift before verifying on HDR display!"
        )
    elif pq_p95_nits <= 1000.0 and y_p95 >= 80:
        cls = "AMBIGUOUS_DARK_SDR_OR_HDR"
        warning = (
            f"Palette peak Y_p95={y_p95} (~{pq_p95_nits} nits under PQ) is in the borderline zone "
            f"(dimmed SDR vs bright HDR/PQ). Inspect visually or cross-check with ProofPGS."
        )
    elif y_p50 >= 228:
        cls = "SDR_BRIGHT_WHITE"
    elif y_p50 >= 208:
        cls = "SDR_SPEC_OR_WARM"
    else:
        cls = "SDR_DARKENED_TV601"

    is_hdr_video = bool(video_transfer and any(k in video_transfer.lower() for k in ("smpte2084", "pq", "arib-std-b67", "hlg")))
    if is_hdr_video and cls == "SDR_BRIGHT_WHITE":
        warning = (
            f"Video is HDR ({video_transfer}) while PGS is peak-white SDR (Y_p50={y_p50}); "
            f"calibrating to HDR #B6B2B2 (Y={HDR_TARGET_Y}) is recommended to reduce glare."
        )

    return {
        "classification": cls,
        "samples": len(ev_max_ys),
        "y_p50": y_p50,
        "y_p95": y_p95,
        "y_max": y_max,
        "pq_p95_nits": pq_p95_nits,
        "pq_max_nits": pq_max_nits,
        "video_transfer": video_transfer,
        "warning": warning,
    }


# ------------------ Strict Gate-1 structural & BD hardware compliance validator ------------------
def strict_validate_sup(path: str | Path) -> dict:
    """Independent structural parse, full RLE decode, AND Blu-ray PG hardware compliance check
    (WDS window count <= 2 & non-overlapping, canvas/window bounds, DTS<=PTS, PTS monotonicity,
    Epoch Object Buffer <= 4 MiB, peak 1s bitrate vs 16 Mbps BD limit, min DS gap).
    """
    errors: List[str] = []
    bd_warnings: List[str] = []
    wraps = 0
    dts_wraps = 0
    dts_gt_pts = 0
    pts_regressions = 0
    vis_sets = 0
    total_sets = 0
    forced_sets = 0
    max_windows_used = 0
    max_epoch_obj_buf = 0
    out_of_wds_objs = 0
    min_ds_gap_ms: Optional[float] = None
    peak_1s_kbps = 0.0

    try:
        ds_list = parse_raw_display_sets(path)
        total_sets = len(ds_list)
        prev_pts_raw = 0
        pts_epoch = 0
        prev_pts_abs: Optional[int] = None
        ods_acc: Dict[int, list] = {}
        epoch_ods_dims: Dict[int, Tuple[int, int]] = {}
        epoch_pal_ids: set[int] = set()
        cur_wins: Dict[int, dict] = {}
        ds_size_timeline: List[Tuple[int, int]] = []  # (pts_abs, byte_len)

        for di, ds in enumerate(ds_list):
            ds_bytes = sum(len(s["raw"]) for s in ds)
            pcs_segs = [s for s in ds if s["type"] == 0x16]
            if len(pcs_segs) != 1:
                errors.append(f"DS#{di}: expected 1 PCS, found {len(pcs_segs)}")
                continue
            pcs_seg = pcs_segs[0]
            if pcs_seg["pts"] + 0x80000000 < prev_pts_raw:
                wraps += 1
                pts_epoch += 1 << 32
            prev_pts_raw = pcs_seg["pts"]
            pts_abs = pcs_seg["pts"] + pts_epoch
            ds_size_timeline.append((pts_abs, ds_bytes))

            if prev_pts_abs is not None:
                if pts_abs < prev_pts_abs:
                    pts_regressions += 1
                    errors.append(f"DS#{di}: non-monotonic PCS PTS ({pts_abs} < {prev_pts_abs})")
                else:
                    gap_ms = (pts_abs - prev_pts_abs) / 90.0
                    if gap_ms > 0.0 and (min_ds_gap_ms is None or gap_ms < min_ds_gap_ms):
                        min_ds_gap_ms = gap_ms
            prev_pts_abs = pts_abs

            for s in ds:
                if s["dts"] > 0xF0000000:
                    dts_wraps += 1
                if s["dts"] != 0 and s["dts"] > s["pts"] and (s["dts"] - s["pts"]) < 0x80000000:
                    dts_gt_pts += 1

            pcs = parse_pcs(pcs_seg["payload"])
            cw, ch = pcs["w"], pcs["h"]
            if pcs["comps"]:
                vis_sets += 1
                if any(c["flag"] & 0x40 for c in pcs["comps"]):
                    forced_sets += 1

            if pcs["state"] in (0x80, 0xC0):
                ods_acc = {}
                epoch_ods_dims = {}
                epoch_pal_ids = set()
                cur_wins = {}

            # Parse WDS & check BD-ROM window rules (<= 2 windows, valid bounds, non-overlapping)
            for ws in ds:
                if ws["type"] != 0x17:
                    continue
                wins = parse_wds(ws["payload"])
                max_windows_used = max(max_windows_used, len(wins))
                if len(wins) > 2:
                    errors.append(f"DS#{di}: WDS defines {len(wins)} windows (BD-ROM max is 2)")
                seen_wids = set()
                for wn in wins:
                    wid, wx, wy, ww, wh = wn["wid"], wn["x"], wn["y"], wn["w"], wn["h"]
                    if wid in seen_wids:
                        errors.append(f"DS#{di}: duplicate WDS window id {wid}")
                    seen_wids.add(wid)
                    if ww == 0 or wh == 0 or wx + ww > cw or wy + wh > ch:
                        errors.append(f"DS#{di}: WDS#{wid} ({wx},{wy},{ww}x{wh}) exceeds canvas {cw}x{ch}")
                    cur_wins[wid] = wn
                if len(wins) == 2:
                    a, b = wins[0], wins[1]
                    overlap = not (
                        a["x"] + a["w"] <= b["x"]
                        or b["x"] + b["w"] <= a["x"]
                        or a["y"] + a["h"] <= b["y"]
                        or b["y"] + b["h"] <= a["y"]
                    )
                    if overlap:
                        errors.append(
                            f"DS#{di}: overlapping WDS windows "
                            f"({a['x']},{a['y']},{a['w']}x{a['h']}) vs ({b['x']},{b['y']},{b['w']}x{b['h']})"
                        )

            for ps in ds:
                if ps["type"] == 0x14:
                    pid, _, _ = parse_pds(ps["payload"])
                    epoch_pal_ids.add(pid)

            for osg in ds:
                if osg["type"] != 0x15:
                    continue
                pl = osg["payload"]
                oid, _, seq = struct.unpack_from(">HBB", pl, 0)
                if seq & 0x80:
                    ow, oh = struct.unpack_from(">HH", pl, 7)
                    ods_acc[oid] = [ow, oh, [pl[11:]]]
                elif oid in ods_acc:
                    ods_acc[oid][2].append(pl[4:])
                else:
                    errors.append(f"DS#{di}: continuation ODS {oid} without start")
                if (seq & 0x40) and oid in ods_acc:
                    ow, oh, chunks = ods_acc.pop(oid)
                    decode_rle_grid(b"".join(chunks), ow, oh)
                    epoch_ods_dims[oid] = (ow, oh)

            # Track Epoch Object Buffer usage (decoded uncompressed 8-bit pixels; BD-ROM limit = 4 MiB)
            buf_bytes = sum(w * h for w, h in epoch_ods_dims.values())
            if buf_bytes > max_epoch_obj_buf:
                max_epoch_obj_buf = buf_bytes

            # Validate PCS composition objects against canvas, ODS dims, and WDS containment
            if pcs["comps"]:
                if epoch_pal_ids and pcs["pal_id"] not in epoch_pal_ids:
                    errors.append(f"DS#{di}: PCS references undefined palette id {pcs['pal_id']}")
                for c in pcs["comps"]:
                    oid = c["id"]
                    if oid not in epoch_ods_dims:
                        errors.append(f"DS#{di}: PCS references missing ODS id {oid}")
                        continue
                    ow, oh = epoch_ods_dims[oid]
                    if (c["flag"] & 0x80) and c["crop"] is not None:
                        cx, cy, rcw, rch = c["crop"]
                        if rcw == 0 or rch == 0 or cx + rcw > ow or cy + rch > oh:
                            errors.append(f"DS#{di}: ODS#{oid} invalid crop {c['crop']} for {ow}x{oh}")
                        vis_w, vis_h = rcw, rch
                    else:
                        vis_w, vis_h = ow, oh
                    ox, oy = c["x"], c["y"]
                    if ox + vis_w > cw or oy + vis_h > ch:
                        errors.append(f"DS#{di}: ODS#{oid} rect ({ox},{oy},{vis_w}x{vis_h}) exceeds canvas {cw}x{ch}")
                    wn = cur_wins.get(c["wid"])
                    if wn is None:
                        errors.append(f"DS#{di}: ODS#{oid} references undefined WDS id {c['wid']}")
                    elif (
                        ox < wn["x"]
                        or oy < wn["y"]
                        or ox + vis_w > wn["x"] + wn["w"]
                        or oy + vis_h > wn["y"] + wn["h"]
                    ):
                        out_of_wds_objs += 1

        # Sliding 1-second window peak PGS bitrate (BD-ROM HDMV PG mux rate ceiling is 16 Mbps)
        if ds_size_timeline:
            left = 0
            win_bytes = 0
            for right in range(len(ds_size_timeline)):
                t_r, b_r = ds_size_timeline[right]
                win_bytes += b_r
                while left <= right and (t_r - ds_size_timeline[left][0]) > 90000:
                    win_bytes -= ds_size_timeline[left][1]
                    left += 1
                kbps = (win_bytes * 8.0) / 1000.0
                if kbps > peak_1s_kbps:
                    peak_1s_kbps = kbps

        if dts_gt_pts > 0:
            bd_warnings.append(f"dts_gt_pts={dts_gt_pts} segments have DTS > PTS")
        if out_of_wds_objs > 0:
            bd_warnings.append(f"out_of_wds_objs={out_of_wds_objs} objects extend outside assigned WDS window")
        if max_epoch_obj_buf > 4 * 1024 * 1024:
            bd_warnings.append(
                f"epoch_obj_buf={max_epoch_obj_buf / (1024 * 1024):.2f} MiB exceeds 4.00 MiB BD-ROM PG Object Buffer"
            )
        if peak_1s_kbps > 16000.0:
            bd_warnings.append(f"peak_1s_kbps={peak_1s_kbps:.1f} kbps exceeds 16000 kbps BD-ROM PG bitrate ceiling")

    except Exception as exc:
        errors.append(str(exc))

    # Cross-check with bundled `sync_core.formats.pgs.PgsDocument`
    pgs_doc_checked = False
    try:
        from sync_core.formats.pgs import PgsDocument

        doc = PgsDocument(Path(path))
        pgs_doc_checked = True
        errors.extend(doc.metadata.get("errors", []))
        wraps = max(wraps, int(doc.metadata.get("wraps", 0)))
        if doc.metadata.get("unknown_ends", 0):
            errors.append(f"PgsDocument unknown_ends={doc.metadata['unknown_ends']}")
    except Exception as exc:
        errors.append(f"PgsDocument cross-check error: {exc}")

    return {
        "display_sets": total_sets,
        "visible_sets": vis_sets,
        "forced_sets": forced_sets,
        "errors": errors,
        "wraps": wraps,
        "dts_wraps": dts_wraps,
        "pts_regressions": pts_regressions,
        "dts_gt_pts": dts_gt_pts,
        "out_of_wds_objs": out_of_wds_objs,
        "max_windows_used": max_windows_used,
        "max_epoch_obj_buf_kb": round(max_epoch_obj_buf / 1024.0, 1),
        "peak_1s_kbps": round(peak_1s_kbps, 1),
        "min_ds_gap_ms": round(min_ds_gap_ms, 2) if min_ds_gap_ms is not None else None,
        "bd_warnings": bd_warnings,
        "pgs_doc_checked": pgs_doc_checked,
    }


# ------------------ Cross-batch terminology consistency engine ------------------
_TERM_STOPWORDS = {
    "a", "an", "the", "i", "i'm", "i've", "i'll", "i'd", "you", "you're", "you've", "you'll", "you'd",
    "he", "he's", "he'll", "he'd", "she", "she's", "she'll", "she'd", "it", "it's", "we", "we're",
    "we've", "we'll", "they", "they're", "they've", "they'll", "this", "that", "these", "those",
    "what", "what's", "where", "where's", "when", "why", "how", "who", "who's", "which", "whose",
    "yes", "no", "yeah", "yep", "nope", "okay", "ok", "well", "oh", "uh", "um", "hey", "hi", "hello",
    "bye", "goodbye", "please", "sorry", "thanks", "thank", "excuse", "pardon", "god", "jesus", "christ",
    "lord", "man", "men", "woman", "women", "boy", "girl", "kid", "kids", "guy", "guys", "sir", "ma'am",
    "madam", "mr", "mrs", "ms", "miss", "dr", "doc", "prof", "professor", "captain", "officer", "agent",
    "detective", "sergeant", "lieutenant", "general", "president", "king", "queen", "prince", "princess",
    "mom", "mommy", "mother", "dad", "daddy", "father", "son", "daughter", "brother", "sister", "uncle",
    "aunt", "grandma", "grandpa", "honey", "baby", "sweetie", "darling", "buddy", "pal", "boss",
    "look", "listen", "wait", "stop", "come", "go", "get", "got", "let", "let's", "make", "take", "give",
    "tell", "say", "know", "think", "see", "want", "need", "have", "has", "had", "do", "does", "did",
    "don't", "doesn't", "didn't", "can", "can't", "cannot", "could", "couldn't", "will", "won't", "would",
    "wouldn't", "should", "shouldn't", "must", "may", "might", "is", "isn't", "are", "aren't", "was",
    "wasn't", "were", "weren't", "be", "been", "being", "not", "never", "always", "just", "only", "really",
    "very", "too", "so", "now", "then", "here", "there", "all", "some", "any", "every", "everyone",
    "everybody", "everything", "someone", "somebody", "something", "anyone", "anybody", "anything",
    "nobody", "nothing", "none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "first", "second", "third", "last", "next", "new", "old", "good", "bad", "great", "big",
    "little", "right", "wrong", "sure", "fine", "true", "false", "maybe", "perhaps", "actually",
    "anyway", "because", "if", "but", "and", "or", "for", "from", "with", "about", "into", "over",
    "after", "before", "until", "while", "since", "though", "although", "however", "still", "yet",
    "even", "also", "back", "down", "up", "out", "off", "away", "again", "more", "most", "much", "many",
    "few", "other", "another", "same", "different", "own", "my", "your", "his", "her", "its", "our",
    "their", "me", "him", "us", "them", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december", "today", "tomorrow", "yesterday", "tonight",
    "morning", "afternoon", "evening", "night", "time", "day", "week", "month", "year", "home", "work",
    "school", "life", "world", "way", "people", "person", "place", "thing", "things", "part", "point",
    "music", "sighs", "laughs", "chuckles", "groans", "grunts", "gasps", "screams", "panting",
}

_MULTI_PROPER_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9'\u2019\-]{1,}(?:\s+(?:of|the|de|von|van|al)?\s*[A-Z][a-zA-Z0-9'\u2019\-]{1,}){1,2})\b"
)
_ACRONYM_OR_HYPHEN_RE = re.compile(
    r"\b([A-Z]{2,6}(?:\.[A-Z]+)*\.?|[A-Z](?:\.[A-Z]){2,}\.?|[A-Z][a-z]+-[A-Z][a-zA-Z]+)\b"
)
_MID_CAP_RE = re.compile(
    r"(?<=[a-z0-9,;:\s])\b([A-Z][a-z]{2,}(?:['\u2019]s)?)\b"
)
_SENT_BREAK_BEFORE_RE = re.compile(r"(?:^|[.!?…\"\'\(\[\-—/]\s*)$")
_ASCII_LATIN_TERM_RE = re.compile(r"^[A-Za-z0-9'\u2019\-\.\s]+$")


def _compile_term_regex(term: str) -> re.Pattern:
    """Use ASCII lookarounds for pure ASCII/Latin terms (handles trailing-dot acronyms like S.H.I.E.L.D.);
    use literal match for CJK/Kana/Hangul."""
    t = str(term or "").strip()
    if _ASCII_LATIN_TERM_RE.fullmatch(t):
        return re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?:['\u2019]s)?(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(re.escape(t), re.IGNORECASE)


def _term_matches_in_text(term: str, rx: re.Pattern, text: str) -> List[re.Match]:
    """Find matches of `term` in `text`, enforcing case sensitivity when `term` is a capitalized
    proper noun/acronym so all-lowercase common nouns (`billy club`, `raise a banner`, `pushed from the nest`)
    never false-match capitalized names (`Billy`, `Banner`, `NEST`)."""
    if not text:
        return []
    matches = list(rx.finditer(text))
    if not matches:
        return []
    if any(c.isupper() for c in term):
        return [m for m in matches if any(c.isupper() for c in m.group(0))]
    return matches


def _term_word_tokens(nk: str) -> Tuple[str, ...]:
    return tuple(t for t in re.split(r"[\s\-]+", nk) if t)


def _is_contiguous_subseq(sub: Tuple[str, ...], full: Tuple[str, ...]) -> bool:
    if not sub or len(sub) >= len(full):
        return False
    m = len(sub)
    return any(full[i : i + m] == sub for i in range(len(full) - m + 1))


def _build_super_term_map(terms: Sequence[Tuple[str, str]]) -> Dict[str, List[Tuple[str, re.Pattern]]]:
    """Map each term's norm_key to compiled regexes of strictly longer compound terms containing it
    as a contiguous word subsequence (e.g. `maximoff` -> `Wanda Maximoff`, `avengers` -> `Avengers Tower`)."""
    uniq: Dict[str, Tuple[str, Tuple[str, ...], re.Pattern]] = {}
    for nk, disp in terms:
        if not nk or not disp or nk in uniq:
            continue
        uniq[nk] = (disp, _term_word_tokens(nk), _compile_term_regex(disp))
    out: Dict[str, List[Tuple[str, re.Pattern]]] = {}
    items = list(uniq.items())
    for nk, (_, toks, _) in items:
        if not toks:
            continue
        supers = [
            (other_disp, other_rx, len(other_toks), len(other_disp))
            for other_nk, (other_disp, other_toks, other_rx) in items
            if other_nk != nk and _is_contiguous_subseq(toks, other_toks)
        ]
        if supers:
            supers.sort(key=lambda x: (-x[2], -x[3]))
            out[nk] = [(d, rx) for d, rx, _, _ in supers]
    return out


def _mask_super_terms(text: str, super_rxs: Sequence[Tuple[str, re.Pattern]]) -> str:
    """Mask occurrences of longer compound terms in `text` before testing a shorter component term."""
    if not text or not super_rxs:
        return text
    cur = text
    for s_term, s_rx in super_rxs:
        hits = _term_matches_in_text(s_term, s_rx, cur)
        if not hits:
            continue
        buf = list(cur)
        for m in hits:
            for k in range(m.start(), m.end()):
                buf[k] = " "
        cur = "".join(buf)
    return cur


def _row_time_span(row: dict) -> Tuple[Optional[float], Optional[float]]:
    st = row.get("ref_start")
    if st is None:
        st = row.get("sup_start")
    if st is None:
        st = row.get("start_sec")
    en = row.get("sup_end")
    if en is None:
        en = row.get("end_sec")
    if st is not None:
        st_f = float(st)
        en_f = float(en) if en is not None else (st_f + 3.0)
        return st_f, max(st_f, en_f)
    return None, None


def _rows_temporally_adjacent(
    span_a: Tuple[Optional[float], Optional[float]],
    span_b: Tuple[Optional[float], Optional[float]],
) -> bool:
    s1, e1 = span_a
    s2, e2 = span_b
    if s1 is None or s2 is None:
        return True
    if s1 > s2:
        s1, e1, s2, e2 = s2, e2, s1, e1
    assert e1 is not None
    return (s2 - s1) <= 6.5 or ((s2 - e1) <= 3.0 and (s2 - s1) <= 10.0)


def _covered_by_adjacent_row(
    idx: int,
    g_zh: str,
    eff_zhs: Sequence[str],
    match_cnts: Sequence[int],
    spans: Sequence[Tuple[Optional[float], Optional[float]]],
) -> bool:
    """Return True if a ±1 temporally adjacent row carries the expected Chinese term due to
    EN/ZH clause reordering (requires neighbor to contain more `g_zh` hits than its own EN mentions)."""
    n = len(eff_zhs)
    for j in (idx - 1, idx + 1):
        if 0 <= j < n and _rows_temporally_adjacent(spans[idx], spans[j]):
            if eff_zhs[j] and eff_zhs[j].count(g_zh) > match_cnts[j]:
                return True
    return False
_KATAKANA_PROPER_RE = re.compile(r"([\u30A1-\u30FA\u30FC・]{3,})")
_KATAKANA_STOPWORDS = {
    "テレビ", "カメラ", "スマホ", "トイレ", "ホテル", "コーヒー", "メール", "ニュース", "タクシー", "ベッド",
    "ゲーム", "パーティー", "プレゼント", "メッセージ", "チャンス", "タイミング", "バランス", "パソコン",
    "マンション", "アパート", "レストラン", "エレベーター", "スーパー", "コンビニ", "ストレス", "イメージ",
    "エネルギー", "システム", "データ", "リスト", "レベル", "ポイント", "スピード", "パワー", "チーム",
    "メンバー", "リーダー", "センター", "チェック", "テスト", "スタート", "ストップ", "クラス", "グループ",
    "サービス", "スポーツ", "チケット", "パソコン", "ページ", "ボタン", "マニュアル", "ルール", "ロボット",
}


def _longest_common_cjk_sub(strings: Sequence[str], min_len: int = 2) -> Optional[str]:
    """Find the longest common CJK/middle-dot substring (len >= min_len) shared by all strings."""
    cleaned = [re.sub(r"[^\u4e00-\u9fff·•・A-Za-z0-9]+", " ", s).strip() for s in strings if s]
    if len(cleaned) < 2:
        return None
    base = min(cleaned, key=len)
    others = [s for s in cleaned if s is not base] or cleaned[1:]
    n = len(base)
    best = ""
    for length in range(min(n, 16), min_len - 1, -1):
        for i in range(n - length + 1):
            sub = base[i : i + length]
            if " " in sub or len(sub) < min_len:
                continue
            if all(sub in o for o in others):
                if len(sub) > len(best):
                    best = sub
        if best:
            break
    return best or None


def normalize_term_key(term: str) -> str:
    """Normalize a source term (casefold, collapse spaces, strip punctuation & trailing 's)."""
    s = str(term or "").strip()
    s = s.strip(" \t\r\n'\"“”‘’()[]{}.,!?;:—-")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"['\u2019]s$", "", s, flags=re.IGNORECASE)
    return s.casefold()


def load_glossary(source: Optional[Any]) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """Load an optional canonical glossary from a JSON file path, dict, or list.
    Returns (norm_map, display_map):
      - norm_map[norm_key] = {"term": display_term, "zh": target_zh, "note": note}
      - display_map[display_term] = target_zh
    """
    if not source:
        return {}, {}
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"Glossary file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    else:
        data = source

    norm_map: Dict[str, dict] = {}
    display_map: Dict[str, str] = {}

    def _add(term_s: str, zh_s: str, aliases: Sequence[str] = (), note: str = "") -> None:
        t_clean = str(term_s).strip()
        z_clean = str(zh_s).strip()
        if not t_clean or not z_clean:
            return
        display_map[t_clean] = z_clean
        rec = {"term": t_clean, "zh": z_clean, "note": str(note or "")}
        nk = normalize_term_key(t_clean)
        if nk:
            norm_map[nk] = rec
        for al in aliases or ():
            ak = normalize_term_key(str(al))
            if ak:
                norm_map[ak] = rec

    if isinstance(data, dict):
        items = data.get("terms") if ("terms" in data and isinstance(data["terms"], (list, dict))) else data
        if isinstance(items, dict):
            for k, v in items.items():
                if isinstance(v, str):
                    _add(k, v)
                elif isinstance(v, dict):
                    _add(v.get("term", k), v.get("zh", ""), v.get("aliases", ()), v.get("note", ""))
        elif isinstance(items, list):
            for it in items:
                if isinstance(it, dict):
                    _add(it.get("term", ""), it.get("zh", ""), it.get("aliases", ()), it.get("note", ""))
    elif isinstance(data, list):
        for it in data:
            if isinstance(it, dict):
                _add(it.get("term", ""), it.get("zh", ""), it.get("aliases", ()), it.get("note", ""))
    return norm_map, display_map


_SPEAKER_TAG_RE = re.compile(r"^\s*(?:-\s*)?[A-Z][A-Z0-9\s\-\.'’]{0,30}:\s*")
_LEADING_PHRASE_STOPWORDS = {
    "in", "on", "at", "to", "from", "of", "for", "with", "by", "into", "onto", "over", "under",
    "about", "after", "before", "between", "through", "during", "without", "against", "around",
    "the", "a", "an", "and", "or", "but", "if", "when", "while", "as", "than", "that", "this",
    "these", "those", "my", "our", "your", "his", "her", "its", "their", "hey", "oh", "ah", "uh",
    "um", "well", "yeah", "yes", "no", "wait", "stop", "come", "go", "wake", "call", "meet",
    "tell", "ask", "get", "let", "look", "see", "like", "just", "now", "here", "there", "whoa",
}


def _strip_speaker_tags(text: str) -> str:
    """Strip SDH / script uppercase speaker labels (e.g. 'YING NAN: ', 'YOUNG SHANG-CHI: ') per sub-line."""
    parts = re.split(r"\s*/\s*|\r?\n", text)
    cleaned = [_SPEAKER_TAG_RE.sub("", p).strip() for p in parts]
    return " / ".join(p for p in cleaned if p)


def _term_covered_by_reported(watch_nk: str, reported_nks: set) -> bool:
    """Return True if `watch_nk` is directly reported OR contained as a token inside a reported compound term
    (e.g. 'iron man' covers 'iron', 'dweller-in-darkness' covers 'dweller', 'ten rings' covers 'rings'),
    or if a reported entity (>=4 chars) is the core head inside a prefixed watch phrase ('duncan' covers 'wake duncan').
    """
    if watch_nk in reported_nks:
        return True
    w_toks = [t for t in re.split(r"[\s\-]+", watch_nk) if t]
    for rnk in reported_nks:
        r_toks = [t for t in re.split(r"[\s\-]+", rnk) if t]
        if len(w_toks) == 1 and w_toks[0] in r_toks:
            return True
        if len(w_toks) >= 2 and all(wt in r_toks for wt in w_toks):
            return True
        if len(r_toks) == 1 and len(r_toks[0]) >= 4 and r_toks[0] in w_toks and len(w_toks) <= 3:
            return True
    return False


def extract_cross_batch_watch_terms(
    batch_rows_map: Dict[str, List[dict]],
    glossary_display: Optional[Dict[str, str]] = None,
    max_per_batch: int = 35,
    secondary_batch_rows_map: Optional[Dict[str, List[dict]]] = None,
) -> Tuple[Dict[str, List[dict]], List[dict]]:
    """Scan all batches' reference/source texts (and optional secondary English ref for non-Latin works)
    to extract proper nouns & terminology appearing across >= 2 batches (or >= 2 hits in single-batch
    episodes/short clips, plus all glossary terms), stripping SDH speaker labels and deduplicating
    fragmented ALL-CAPS components.
    Returns (per_batch_watch, global_watch_summary).
    """
    glossary_norm, g_disp = load_glossary(glossary_display) if glossary_display else ({}, {})
    single_batch_mode = (len(batch_rows_map) <= 1)
    cand_batches: Dict[str, Dict[str, int]] = {}
    cand_rows: Dict[str, Dict[str, List[int]]] = {}
    cand_display: Dict[str, Dict[str, int]] = {}
    lowercase_vocab: set = set()
    sent_start_cands: List[Tuple[str, str, int]] = []

    def _record(raw_term: str, bid: str, row_idx: int) -> None:
        nk = normalize_term_key(raw_term)
        if not nk or len(nk) < 2 or nk in _TERM_STOPWORDS or nk in _LEADING_PHRASE_STOPWORDS:
            return
        words = nk.split()
        if all(w in _TERM_STOPWORDS or w in _LEADING_PHRASE_STOPWORDS for w in words):
            return
        if len(words) == 1 and len(nk) < 3 and not raw_term.isupper():
            return
        disp = re.sub(r"['\u2019]s$", "", raw_term.strip(" \t\r\n'\"“”‘’()[]{}.,!?;:—-"))
        cand_display.setdefault(nk, {})
        cand_display[nk][disp] = cand_display[nk].get(disp, 0) + 1
        cand_batches.setdefault(nk, {})
        cand_batches[nk][bid] = cand_batches[nk].get(bid, 0) + 1
        cand_rows.setdefault(nk, {}).setdefault(bid, [])
        if row_idx not in cand_rows[nk][bid] and len(cand_rows[nk][bid]) < 10:
            cand_rows[nk][bid].append(row_idx)

    gloss_patterns = [(_compile_term_regex(g_term), g_term) for g_term in g_disp.keys()]
    _sent_start_re = re.compile(r"(?:^|[.!?]\s+|-\s*)([A-Z][a-z]{2,}(?:-[A-Z][a-z]+)?)\b")

    def _scan_rows(rows_map: Dict[str, List[dict]]) -> None:
        for bid, rows in rows_map.items():
            for r in rows:
                txt = str(r.get("ref_text") or r.get("text") or "").strip()
                if not txt or is_placeholder_ref_text(txt):
                    continue
                ridx = int(r.get("row_idx") or 0)
                # Strip HTML/ASS override tags and SDH uppercase speaker prefixes (e.g. 'YING NAN: ')
                clean = _strip_speaker_tags(re.sub(r"\{[^}]*\}|<[^>]+>", " ", txt))
                if not clean:
                    continue

                for lw in re.findall(r"\b[a-z]{3,}\b", clean):
                    lowercase_vocab.add(lw)

                # 1. Explicit glossary hits (always run, even on ALL-CAPS or CJK lines; respects proper-noun case guard)
                for rx, g_term in gloss_patterns:
                    if _term_matches_in_text(g_term, rx, clean):
                        _record(g_term, bid, ridx)

                latin_letters = [c for c in clean if "A" <= c <= "Z" or "a" <= c <= "z"]
                is_all_caps_line = (
                    len(latin_letters) >= 6
                    and (sum(1 for c in latin_letters if "A" <= c <= "Z") / len(latin_letters)) >= 0.85
                )

                if not is_all_caps_line:
                    # 2. Multi-word Title Case phrases (trim leading stop/preposition words repeatedly)
                    for m in _MULTI_PROPER_RE.finditer(clean):
                        parts = m.group(1).strip().split()
                        while parts and (parts[0].casefold() in _TERM_STOPWORDS or parts[0].casefold() in _LEADING_PHRASE_STOPWORDS):
                            parts.pop(0)
                        phrase = " ".join(parts)
                        if len(phrase) >= 3:
                            _record(phrase, bid, ridx)

                    # 3. Acronyms / hyphenated proper nouns (Spider-Man, NYPD, S.H.I.E.L.D.)
                    for m in _ACRONYM_OR_HYPHEN_RE.finditer(clean):
                        tok = m.group(1).strip()
                        if tok.casefold() not in _TERM_STOPWORDS and tok not in ("OK", "TV", "ID", "AM", "PM"):
                            _record(tok, bid, ridx)

                    # 4. Mid-sentence capitalized single proper nouns (skip sentence starts!)
                    for m in _MID_CAP_RE.finditer(clean):
                        prefix = clean[: m.start(1)]
                        if _SENT_BREAK_BEFORE_RE.search(prefix):
                            continue
                        _record(m.group(1), bid, ridx)

                    # 4b. Collect sentence-initial proper noun candidates (filtered below: must appear >=2 times and NEVER lowercase)
                    for m in _sent_start_re.finditer(clean):
                        w = m.group(1)
                        wl = w.casefold()
                        if wl not in _TERM_STOPWORDS and wl not in _LEADING_PHRASE_STOPWORDS and len(w) >= 4:
                            sent_start_cands.append((w, bid, ridx))

                # 5. Japanese Katakana proper nouns (>= 3 chars, excluding common loanwords)
                for m in _KATAKANA_PROPER_RE.finditer(clean):
                    kt = m.group(1).strip("・")
                    if len(kt) >= 3 and kt not in _KATAKANA_STOPWORDS:
                        _record(kt, bid, ridx)

    _scan_rows(batch_rows_map)
    if secondary_batch_rows_map:
        _scan_rows(secondary_batch_rows_map)

    # Promote sentence-initial capitalized nouns that repeat >=2 times and NEVER appear lowercase in the script
    if sent_start_cands:
        ss_counts: Dict[str, int] = {}
        for w, _, _ in sent_start_cands:
            nk = normalize_term_key(w)
            if nk and nk not in lowercase_vocab:
                ss_counts[nk] = ss_counts.get(nk, 0) + 1
        for w, bid, ridx in sent_start_cands:
            nk = normalize_term_key(w)
            if ss_counts.get(nk, 0) >= 2:
                _record(w, bid, ridx)

    # Keep terms appearing in >= 2 distinct batches (or >= 2 total hits in single-batch episodes) OR in glossary
    raw_global: List[dict] = []
    for nk, b_counts in cand_batches.items():
        in_gloss = nk in glossary_norm
        total_hits = sum(b_counts.values())
        if not in_gloss:
            if single_batch_mode:
                if total_hits < 2:
                    continue
            elif len(b_counts) < 2:
                continue
        disp = glossary_norm[nk]["term"] if in_gloss else max(cand_display[nk].items(), key=lambda kv: kv[1])[0]
        batches_sorted = sorted(b_counts.keys())
        raw_global.append({
            "term": disp,
            "norm_key": nk,
            "batches": batches_sorted,
            "batch_count": len(batches_sorted),
            "total_hits": total_hits,
            "glossary_zh": glossary_norm[nk]["zh"] if in_gloss else None,
        })

    # Drop single-word ALL-CAPS fragments already inside a multi-word/hyphenated watched term (e.g. SHANG/CHI/YING/NAN)
    compound_components: set = set()
    for it in raw_global:
        parts = [p for p in re.split(r"[\s\-]+", it["norm_key"]) if p]
        if len(parts) >= 2:
            compound_components.update(parts)

    global_watch: List[dict] = []
    for it in raw_global:
        nk = it["norm_key"]
        if (
            it["glossary_zh"] is None
            and " " not in nk
            and "-" not in nk
            and it["term"].isupper()
            and nk in compound_components
        ):
            continue
        global_watch.append(it)

    global_watch.sort(key=lambda x: (x["glossary_zh"] is None, -x["batch_count"], -x["total_hits"], x["term"]))

    per_batch_watch: Dict[str, List[dict]] = {bid: [] for bid in batch_rows_map.keys()}
    for item in global_watch:
        nk = item["norm_key"]
        for bid in item["batches"]:
            if bid not in per_batch_watch or len(per_batch_watch[bid]) >= max_per_batch:
                continue
            per_batch_watch[bid].append({
                "term": item["term"],
                "batches": item["batches"],
                "batch_hits": cand_batches[nk][bid],
                "total_hits": item["total_hits"],
                "glossary_zh": item["glossary_zh"],
                "sample_row_idxs": cand_rows.get(nk, {}).get(bid, [])[:5],
            })
    return per_batch_watch, global_watch


def analyze_term_consistency(
    batch_records: Sequence[dict],
    expected_watch_by_batch: Dict[str, List[dict]],
    glossary_norm: Dict[str, dict],
    merged_edits: Sequence[dict],
    resolved_terms: Optional[dict] = None,
    text_index_rows: Optional[Sequence[dict]] = None,
    min_watch_coverage: float = 0.5,
) -> dict:
    """Detect cross-batch terminology splits (`TERM_CONFLICT`), glossary deviations (`GLOSSARY_MISMATCH`),
    and missing/partial term reports (`MISSING_TERM_REPORT`) across subagent batch outputs.
    Uses longest-match-first edit reconciliation (avoids substring traps like 奥斯本->奥斯本工业)
    and supports third-party canonical unification C via explicit edit fields, resolved_terms, or common CJK stem.
    """
    waivers: Dict[str, dict] = {}
    if isinstance(resolved_terms, dict):
        for k, v in resolved_terms.items():
            nk = normalize_term_key(k)
            if nk:
                waivers[nk] = v if isinstance(v, dict) else {"canonical_zh": str(v)}

    edits_by_ref: Dict[int, dict] = {}
    edits_by_ev: Dict[int, dict] = {}
    edits_by_line: Dict[int, dict] = {}
    for ed in merged_edits:
        if ed.get("ref_id") is not None:
            edits_by_ref[int(ed["ref_id"])] = ed
        if ed.get("sup_event_id") is not None:
            edits_by_ev[int(ed["sup_event_id"])] = ed
        if ed.get("line_num") is not None:
            edits_by_line[int(ed["line_num"])] = ed

    sightings_by_nk: Dict[str, List[dict]] = {}
    missing_term_batches: List[dict] = []
    batch_watch_coverage: Dict[str, dict] = {}
    total_reported = 0

    for b in batch_records:
        bid = str(b.get("batch_id", "UNKNOWN"))
        raw_terms = b.get("terms")
        watched = expected_watch_by_batch.get(bid, [])
        valid_terms = [t for t in raw_terms if isinstance(t, dict)] if isinstance(raw_terms, list) else []
        reported_nks = {
            normalize_term_key(str(t.get("term") or t.get("source") or ""))
            for t in valid_terms
            if str(t.get("zh") or t.get("observed_zh") or "").strip()
        }
        reported_nks.discard("")

        if watched:
            unreported = [
                w["term"] for w in watched
                if not _term_covered_by_reported(normalize_term_key(w["term"]), reported_nks)
            ]
            matched_cnt = len(watched) - len(unreported)
            cov_ratio = matched_cnt / max(1, len(watched))
            cov_rec = {
                "batch_id": bid,
                "expected_watch_count": len(watched),
                "reported_watch_count": matched_cnt,
                "coverage_pct": round(cov_ratio * 100.0, 1),
                "unreported_watch_terms": unreported,
            }
            batch_watch_coverage[bid] = cov_rec
            is_empty = (len(valid_terms) == 0)
            is_lazy_partial = (len(watched) >= 3 and cov_ratio < min_watch_coverage)
            if is_empty or is_lazy_partial:
                missing_term_batches.append({
                    **cov_rec,
                    "reason": "empty_terms" if is_empty else f"low_watch_coverage<{int(min_watch_coverage*100)}%",
                })

        for t in valid_terms:
            src_term = str(t.get("term") or t.get("source") or "").strip()
            obs_zh = str(t.get("zh") or t.get("observed_zh") or "").strip()
            nk = normalize_term_key(src_term)
            if not nk or not obs_zh:
                continue
            total_reported += 1
            ed_hit = None
            if t.get("ref_id") is not None and int(t["ref_id"]) in edits_by_ref:
                ed_hit = edits_by_ref[int(t["ref_id"])]
            elif t.get("sup_event_id") is not None and int(t["sup_event_id"]) in edits_by_ev:
                ed_hit = edits_by_ev[int(t["sup_event_id"])]
            elif t.get("line_num") is not None and int(t["line_num"]) in edits_by_line:
                ed_hit = edits_by_line[int(t["line_num"])]
            sightings_by_nk.setdefault(nk, []).append({
                "term": src_term,
                "norm_key": nk,
                "batch_id": bid,
                "observed_zh": obs_zh,
                "effective_zh": obs_zh,
                "ref_id": t.get("ref_id"),
                "sup_event_id": t.get("sup_event_id"),
                "line_num": t.get("line_num"),
                "start_sec": t.get("start_sec"),
                "edited_row_zh": str(ed_hit.get("zh", "")) if ed_hit else None,
                "ed_hit": ed_hit,
            })

    # Track how many distinct normalized terms reference each edit object (prevents single-value `canonical_term_zh` cross-contamination!)
    edit_nk_sets: Dict[int, set] = {}
    for nk, rows in sightings_by_nk.items():
        for r in rows:
            if r.get("ed_hit") is not None:
                edit_nk_sets.setdefault(id(r["ed_hit"]), set()).add(nk)

    # Reconcile sightings whose row was fixed in `merged_edits` (longest-match-first + third-party C recovery)
    for nk, rows in sightings_by_nk.items():
        all_zhs = list(dict.fromkeys(r["observed_zh"] for r in rows))
        g_zh = glossary_norm[nk]["zh"] if nk in glossary_norm else None
        waiver = waivers.get(nk)
        w_canon = str(waiver["canonical_zh"]).strip() if (waiver and waiver.get("canonical_zh")) else None

        # Candidate pool sorted by length DESC so longer canonical terms (e.g. 奥斯本工业) beat substrings (奥斯本)!
        cand_pool: List[str] = []
        for z in ([g_zh, w_canon] + all_zhs):
            if z and z not in cand_pool:
                cand_pool.append(z)
        cand_pool.sort(key=len, reverse=True)

        unresolved_edited: List[dict] = []
        for r in rows:
            ed_zh = r.get("edited_row_zh")
            ed_hit = r.get("ed_hit") or {}
            if not ed_zh:
                continue

            # 1) Explicit per-edit term override (`term_updates: {"Oscorp": "奥斯本工业"}`; bare `canonical_term_zh` only if 1 term on that row!)
            explicit_zh = None
            tu = ed_hit.get("term_updates")
            if isinstance(tu, dict):
                for tk, tv in tu.items():
                    if normalize_term_key(tk) == nk and str(tv).strip():
                        explicit_zh = str(tv).strip()
                        break
            if not explicit_zh and ed_hit.get("canonical_term_zh") and len(edit_nk_sets.get(id(ed_hit), ())) <= 1:
                explicit_zh = str(ed_hit["canonical_term_zh"]).strip()
            if explicit_zh:
                r["effective_zh"] = explicit_zh
                r["unified_by_edit"] = True
                continue

            # 2) Longest-match-first against glossary / waiver canonical / observed variants
            longest_hit = next((z for z in cand_pool if z in ed_zh), None)
            if longest_hit is not None:
                if longest_hit != r["observed_zh"]:
                    r["effective_zh"] = longest_hit
                    r["unified_by_edit"] = True
                continue

            # 3) Old observed_zh disappeared and none of the old variants appear -> likely unified to brand-new C!
            if r["observed_zh"] not in ed_zh:
                unresolved_edited.append(r)

        # Recover shared brand-new canonical C across edited sightings when Coordinator unified A & B -> C without --glossary
        if len(unresolved_edited) >= 2:
            common_c = _longest_common_cjk_sub([r["edited_row_zh"] for r in unresolved_edited], min_len=2)
            if common_c and common_c not in all_zhs:
                for r in unresolved_edited:
                    r["effective_zh"] = common_c
                    r["unified_by_edit"] = True
        elif len(unresolved_edited) == 1 and w_canon and w_canon in unresolved_edited[0]["edited_row_zh"]:
            unresolved_edited[0]["effective_zh"] = w_canon
            unresolved_edited[0]["unified_by_edit"] = True

    term_conflicts: List[dict] = []
    glossary_mismatches: List[dict] = []
    resolved_waivers: List[dict] = []
    canonical_terms: Dict[str, str] = {}

    for nk, rows in sorted(sightings_by_nk.items()):
        disp_term = glossary_norm[nk]["term"] if nk in glossary_norm else rows[0]["term"]
        by_zh: Dict[str, List[dict]] = {}
        for r in rows:
            by_zh.setdefault(r["effective_zh"], []).append({
                "batch_id": r["batch_id"],
                "ref_id": r["ref_id"],
                "sup_event_id": r["sup_event_id"],
                "line_num": r["line_num"],
                "start_sec": r["start_sec"],
                "observed_zh": r["observed_zh"],
                "unified_by_edit": bool(r.get("unified_by_edit", False)),
            })

        waiver = waivers.get(nk)
        allowed_set = set(waiver.get("allow_variants", [])) if waiver else set()
        if waiver and waiver.get("canonical_zh"):
            allowed_set.add(str(waiver["canonical_zh"]))

        # Record unanimous or explicitly canonicalized term for cross-episode season rollup
        if len(by_zh) == 1:
            only_zh = next(iter(by_zh.keys()))
            if nk not in glossary_norm or only_zh == glossary_norm[nk]["zh"] or only_zh in allowed_set:
                canonical_terms[disp_term] = only_zh
        elif waiver and waiver.get("canonical_zh"):
            canonical_terms[disp_term] = str(waiver["canonical_zh"])

        # Check glossary mismatch first
        if nk in glossary_norm:
            g_zh = glossary_norm[nk]["zh"]
            bad_zhs = {z: occs for z, occs in by_zh.items() if z != g_zh and z not in allowed_set}
            if bad_zhs:
                glossary_mismatches.append({
                    "term": disp_term,
                    "norm_key": nk,
                    "expected_glossary_zh": g_zh,
                    "mismatched_variants": bad_zhs,
                })

        # Check cross-batch split (>= 2 distinct effective translations)
        if len(by_zh) >= 2:
            if waiver and set(by_zh.keys()).issubset(allowed_set):
                resolved_waivers.append({
                    "term": disp_term,
                    "variants": sorted(by_zh.keys()),
                    "reason": waiver.get("reason", "waived via resolved_terms"),
                })
            else:
                term_conflicts.append({
                    "term": disp_term,
                    "norm_key": nk,
                    "glossary_zh": glossary_norm[nk]["zh"] if nk in glossary_norm else None,
                    "variant_count": len(by_zh),
                    "variants": by_zh,
                })

    # Seed any untouched glossary entries into canonical_terms so season rollups never drop pre-locked terms
    for nk, g_item in glossary_norm.items():
        if g_item["term"] not in canonical_terms:
            canonical_terms[g_item["term"]] = g_item["zh"]

    # Pure-text full-film deterministic cross-check (Path B ASS/SRT): index all lines matching watched/conflicted terms
    full_text_term_index: Dict[str, List[dict]] = {}
    if text_index_rows:
        target_terms: Dict[str, str] = {}
        for wlist in expected_watch_by_batch.values():
            for w in wlist:
                target_terms[normalize_term_key(w["term"])] = w["term"]
        for cf in term_conflicts:
            target_terms[cf["norm_key"]] = cf["term"]
        for nk, disp in target_terms.items():
            rx = _compile_term_regex(disp)
            hits = []
            for row in text_index_rows:
                ref_s = str(row.get("ref_text") or "")
                sub_s = str(row.get("text") or "")
                if rx.search(ref_s) or rx.search(sub_s):
                    hits.append({
                        "row_idx": row.get("row_idx"),
                        "line_num": row.get("line_num"),
                        "start_tc": row.get("start_tc") or row.get("ref_tc"),
                        "ref_text": ref_s[:120],
                        "sub_text": sub_s[:120],
                    })
            if len(hits) >= 2:
                full_text_term_index[disp] = hits

    return {
        "total_term_sightings": total_reported,
        "unique_terms_tracked": len(sightings_by_nk),
        "canonical_terms_count": len(canonical_terms),
        "canonical_terms": canonical_terms,
        "term_conflicts_count": len(term_conflicts),
        "glossary_mismatches_count": len(glossary_mismatches),
        "missing_term_batches_count": len(missing_term_batches),
        "term_conflicts": term_conflicts,
        "glossary_mismatches": glossary_mismatches,
        "missing_term_batches": missing_term_batches,
        "batch_watch_coverage": batch_watch_coverage,
        "resolved_waivers": resolved_waivers,
        "full_text_term_index": full_text_term_index,
    }


# ------------------ Shared Tiered Audio Verification Classification ------------------
AUDIO_REQUIRED_KINDS = {"mistranslation", "missing", "disputed", "audio", "semantic_conflict"}
TEXT_ONLY_KINDS = {
    "typo", "term", "hk_tw_term", "diacritic", "punctuation",
    "format", "polish", "wording", "grammar", "deterministic",
}
AUDIO_TRIGGER_RE = re.compile(
    r"(误译|漏译|漏句|补录|争议|听音|语义反转|指代|mistranslat|missing|disputed)",
    re.IGNORECASE,
)


def item_requires_audio(item: dict, is_insert: bool = False) -> bool:
    """Single source of truth for tiered audio verification:
    - Tier 2 (Mandatory Audio): inserts (missing lines), forced_overlap rows, needs_audio=True,
      or verify_kind in AUDIO_REQUIRED_KINDS (mistranslation/missing/disputed/semantic_conflict).
    - Tier 1 (Zero Audio / Deterministic): verify_kind in TEXT_ONLY_KINDS (typo/term/diacritic/
      punctuation/polish/wording/grammar/deterministic) when needs_audio & forced_overlap are not True.
    """
    if item.get("needs_audio") is True or item.get("forced_overlap") is True:
        return True
    if is_insert:
        return True
    vk = str(item.get("verify_kind", "")).strip().lower()
    if vk in AUDIO_REQUIRED_KINDS:
        return True
    if vk in TEXT_ONLY_KINDS:
        return False
    note = str(item.get("note", ""))
    return bool(AUDIO_TRIGGER_RE.search(note))


# ------------------ Local 0-Token Bitmap OCR (RapidOCR ONNX) ------------------
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")
_LATIN_DIACRITIC_RE = re.compile(r"[\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F]")
_GLITCH_TEXT_RE = re.compile(r"(\ufffd|□|</?(?:i|b|u|font)\b|\{\\[a-zA-Z])", re.IGNORECASE)


def _init_rapidocr():
    """Instantiate local RapidOCR engine (use_cls=False for horizontal subtitles)."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        return RapidOCR(use_cls=False)
    except ImportError:
        from rapidocr import RapidOCR  # type: ignore
        return RapidOCR()


def _extract_rgba_line_crops(rgba: np.ndarray) -> Tuple[List[np.ndarray], bool]:
    """Split a rendered subtitle RGBA bitmap into tight horizontal text-line BGR crops via
    luminance-weighted alpha projection (separates Chinese & English lines cleanly even when
    black outlines touch). Returns (bgr_crops, needs_det_fallback).
    """
    h, w, _ = rgba.shape
    alpha = rgba[:, :, 3]
    opaque_mask = alpha > 128
    if not bool(np.any(opaque_mask)):
        return [], True
    lum = (0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]) * (alpha / 255.0)
    p95_lum = float(np.percentile(lum[opaque_mask], 95))
    thr = max(32.0, min(65.0, p95_lum * 0.35))
    row_has = np.any(lum > thr, axis=1)

    bands: List[Tuple[int, int]] = []
    in_b, b0 = False, 0
    for yi, fl in enumerate(row_has.tolist() + [False]):
        if fl and not in_b:
            in_b, b0 = True, yi
        elif not fl and in_b:
            if yi - b0 >= 10:
                bands.append((max(0, b0 - 4), min(h, yi + 4)))
            in_b = False

    if not bands or any((y1 - y0) > 120 for y0, y1 in bands) or len(bands) > 5:
        return [], True

    crops: List[np.ndarray] = []
    for y0, y1 in bands:
        sub = rgba[y0:y1, :, :]
        cols = np.flatnonzero(np.any(sub[:, :, 3] > 16, axis=0))
        if len(cols) == 0:
            continue
        x0 = max(0, int(cols[0]) - 4)
        x1 = min(w, int(cols[-1]) + 5)
        crop = sub[:, x0:x1, :]
        bg = Image.new("RGB", (crop.shape[1] + 16, crop.shape[0] + 12), (20, 24, 30))
        im_c = Image.fromarray(crop, "RGBA")
        bg.paste(im_c, (8, 6), im_c)
        crops.append(np.array(bg)[:, :, ::-1])
    return crops, (len(crops) == 0)


def _split_ocr_lines_zh_en(lines: Sequence[str]) -> Tuple[str, str, str]:
    """Partition recognized top-to-bottom subtitle lines into (ocr_zh, ocr_en, combined_ocr_text)."""
    clean_lines = [str(x).strip() for x in lines if str(x).strip()]
    if not clean_lines:
        return "", "", ""
    zh_lines: List[str] = []
    en_lines: List[str] = []
    in_en = False
    for idx, ln in enumerate(clean_lines):
        cjk_n = len(_CJK_CHAR_RE.findall(ln))
        lat_n = len(re.findall(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\uAC00-\uD7AF]", ln))
        if idx > 0 and not in_en and cjk_n == 0 and lat_n >= 2:
            in_en = True
        if in_en:
            en_lines.append(ln)
        elif cjk_n >= 1:
            zh_lines.append(ln)
        elif lat_n >= 2 and not zh_lines:
            # Monolingual non-Chinese line (or English above)
            en_lines.append(ln)
        else:
            (en_lines if in_en else zh_lines).append(ln)
    zh_s = " / ".join(zh_lines).strip()
    en_s = " ".join(en_lines).strip()
    if zh_s and en_s:
        return zh_s, en_s, f"{zh_s} / {en_s}"
    return zh_s, en_s, (zh_s or en_s)


def _group_det_boxes_into_lines(det_res: Sequence[Any]) -> Tuple[List[str], List[float]]:
    """Sort RapidOCR DBNet detection results top-to-bottom into horizontal text lines."""
    items = []
    for entry in det_res or []:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        box, txt, sc = entry[0], str(entry[1] or "").strip(), float(entry[2])
        if not txt:
            continue
        yc = sum(float(pt[1]) for pt in box) / max(1, len(box))
        xl = min(float(pt[0]) for pt in box)
        items.append((yc, xl, txt, sc))
    if not items:
        return [], []
    items.sort(key=lambda x: (x[0], x[1]))
    grouped: List[List[Tuple[float, float, str, float]]] = []
    for it in items:
        if grouped and abs(it[0] - grouped[-1][0][0]) <= 24.0:
            grouped[-1].append(it)
        else:
            grouped.append([it])
    lines: List[str] = []
    scores: List[float] = []
    for grp in grouped:
        grp.sort(key=lambda x: x[1])
        parts = []
        for _, _, txt, sc in grp:
            parts.append(txt)
            scores.append(sc)
        # Join adjacent Chinese chunks tightly without extra ASCII space, English chunks with space
        joined = parts[0]
        for nxt in parts[1:]:
            if _CJK_CHAR_RE.search(joined[-1:]) and _CJK_CHAR_RE.search(nxt[:1]):
                joined += nxt
            else:
                joined += " " + nxt
        lines.append(joined)
    return lines, scores


def compute_sup_ocr_cache_key(sup_path: str | Path, box_cfg: Optional[dict] = None) -> str:
    """Compute a deterministic cache key for local RapidOCR results on a .sup file."""
    box_norm = {k: int(box_cfg[k]) for k in ("y_min", "y2_min", "y2_max", "h_max") if box_cfg and k in box_cfg}
    h = hashlib.sha256(sha256_file(sup_path).encode("ascii"))
    h.update(json.dumps(box_norm, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:24]


def _batch_ocr_rgba_items(
    rgba_items: Sequence[np.ndarray],
    fallback_det_thr: Optional[float] = None,
    det_pad: int = 16,
) -> Dict[int, List[Tuple[str, float]]]:
    """Run fast alpha-band line projection + batched RapidOCR with automatic DBNet fallback."""
    ocr = _init_rapidocr()
    has_batch_rec = hasattr(ocr, "text_recognizer")
    all_crops: List[np.ndarray] = []
    crop_owners: List[int] = []
    need_det: set = set()

    for i, rgba in enumerate(rgba_items):
        crops, nd = _extract_rgba_line_crops(rgba)
        if nd or not crops:
            need_det.add(i)
        else:
            for c in crops:
                all_crops.append(c)
                crop_owners.append(i)

    per_item: Dict[int, List[Tuple[str, float]]] = {}
    if all_crops:
        if has_batch_rec:
            batch_out, _ = ocr.text_recognizer(all_crops)
            for owner_i, rec_pair in zip(crop_owners, batch_out or []):
                txt = str(rec_pair[0] or "").strip()
                sc = float(rec_pair[1]) if len(rec_pair) > 1 else 0.0
                if txt:
                    per_item.setdefault(owner_i, []).append((txt, sc))
        else:
            for owner_i, crop in zip(crop_owners, all_crops):
                r, _ = ocr(crop, use_det=False, use_cls=False, use_rec=True)
                if r and isinstance(r[0], (list, tuple)) and len(r[0]) >= 2 and str(r[0][0]).strip():
                    per_item.setdefault(owner_i, []).append((str(r[0][0]).strip(), float(r[0][1])))

    if fallback_det_thr is not None:
        for i in range(len(rgba_items)):
            if i in need_det:
                continue
            entries = per_item.get(i, [])
            if not entries or min(sc for _, sc in entries) < fallback_det_thr:
                need_det.add(i)

    for i in sorted(need_det):
        rgba = rgba_items[i]
        h, w, _ = rgba.shape
        bg = Image.new("RGB", (w + det_pad * 2, h + det_pad * 2), (20, 24, 30))
        im_r = Image.fromarray(rgba, "RGBA")
        bg.paste(im_r, (det_pad, det_pad), im_r)
        det_res, _ = ocr(np.array(bg)[:, :, ::-1], use_det=True, use_cls=False)
        d_lines, d_scores = _group_det_boxes_into_lines(det_res)
        if d_lines:
            old_entries = per_item.get(i, [])
            old_min = min((sc for _, sc in old_entries), default=-1.0)
            new_min = min(d_scores) if d_scores else 0.0
            if (not old_entries) or new_min >= old_min:
                per_item[i] = list(zip(d_lines, d_scores))
    return per_item


def ocr_pgs_bottom_dialogues(
    merged_dlgs: Sequence[dict],
    low_conf_thr: float = 0.62,
    low_avg_thr: float = 0.72,
    fallback_det_thr: float = 0.68,
    cache_path: Optional[str | Path] = None,
    cache_key: Optional[str] = None,
) -> Dict[int, dict]:
    """Run local 0-token RapidOCR over pixel-hash-deduped PGS bottom dialogues with optional JSON cache."""
    if not merged_dlgs:
        return {}

    cached_by_hash: Dict[str, dict] = {}
    cp = Path(cache_path) if cache_path else None
    if cp is not None and cache_key and cp.is_file():
        try:
            cdoc = json.loads(cp.read_text(encoding="utf-8-sig"))
            if cdoc.get("cache_key") == cache_key and isinstance(cdoc.get("by_pix_hash"), dict):
                cached_by_hash = dict(cdoc["by_pix_hash"])
        except Exception:
            cached_by_hash = {}

    out: Dict[int, dict] = {}
    todo_dlgs: List[dict] = []
    for d in merged_dlgs:
        ph = str(d.get("pix_hash") or "")
        if ph and ph in cached_by_hash:
            rec = dict(cached_by_hash[ph])
            c_min = float(rec.get("ocr_min_conf", 0.0))
            c_avg = float(rec.get("ocr_avg_conf", c_min))
            rec["low_ocr_conf"] = (
                (not rec.get("ocr_text"))
                or (not rec.get("ocr_zh"))
                or (c_min < low_conf_thr)
                or (c_avg < low_avg_thr)
            )
            out[d["dlg_id"]] = rec
        else:
            todo_dlgs.append(d)

    if not todo_dlgs:
        return out

    rgba_list = [np.array(render_objs_rgba(d["bot_objs"], d["pal"])[0]) for d in todo_dlgs]
    per_dlg_lines = _batch_ocr_rgba_items(rgba_list, fallback_det_thr=fallback_det_thr, det_pad=16)

    for i, d in enumerate(todo_dlgs):
        entries = per_dlg_lines.get(i, [])
        lines = [t for t, _ in entries]
        scores = [sc for _, sc in entries]
        zh_s, en_s, comb_s = _split_ocr_lines_zh_en(lines)
        min_c = round(min(scores), 3) if scores else 0.0
        avg_c = round(sum(scores) / len(scores), 3) if scores else 0.0
        rec = {
            "ocr_zh": zh_s,
            "ocr_en": en_s,
            "ocr_text": comb_s,
            "ocr_min_conf": min_c,
            "ocr_avg_conf": avg_c,
            "low_ocr_conf": (not comb_s) or (not zh_s) or (min_c < low_conf_thr) or (avg_c < low_avg_thr),
        }
        out[d["dlg_id"]] = rec
        ph = str(d.get("pix_hash") or "")
        if ph:
            cached_by_hash[ph] = rec

    if cp is not None and cache_key:
        try:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(
                json.dumps({"cache_key": cache_key, "by_pix_hash": cached_by_hash}, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
        except Exception:
            pass
    return out


_FANSUB_AD_RE = re.compile(
    r"(?:本字幕由|仅供学习交流|严禁用于商业|禁止商用|免费分享|双语特效字幕|倾情奉献|倾情制作|"
    r"翻译\s*[:：]|校对\s*[:：]|时间轴\s*[:：]|特效\s*[:：]|后期\s*[:：]|压制\s*[:：]|监制\s*[:：]|统筹\s*[:：]|听译\s*[:：]|"
    r"招新|微信公众号|关注公众号|字幕组|官方微博|QQ群|电报群?|Telegram|https?://|www\.[a-z0-9\-]+\.)",
    re.IGNORECASE,
)


def classify_nonbot_samples(
    nonbot_samples: Sequence[dict],
    canvas: Tuple[int, int] = (1920, 1080),
    total_dur_sec: float = 0.0,
    use_ocr: bool = True,
) -> dict:
    """0-token local classifier for non-bottom PGS clusters (signs/lyrics/credits vs fansub ads/marquees).
    When RapidOCR is available and `use_ocr=True`, OCRs each non-bottom sample (~1-3s total),
    detects ad keywords & opening/ending horizontal scrolling marquees, and synthesizes ready-to-use
    `suggested_strip_regions` so the Agent only needs to visually confirm ad/uncertain candidates!
    """
    cw, ch = canvas
    scale_y = ch / 1080.0
    if not nonbot_samples:
        return {
            "ocr_used": False,
            "classified_samples": [],
            "ad_candidates_count": 0,
            "uncertain_count": 0,
            "clean_fx_count": 0,
            "suggested_strip_regions": [],
        }

    ocr_texts: Dict[int, Tuple[str, float]] = {}
    ocr_used = False
    if use_ocr and find_rapidocr():
        try:
            rgba_list = [np.array(render_objs_rgba(s["objs"], s["pal"])[0]) for s in nonbot_samples]
            per_s = _batch_ocr_rgba_items(rgba_list, fallback_det_thr=None, det_pad=12)
            for i, entries in per_s.items():
                txt = " / ".join(t for t, _ in entries if t)
                mc = min((sc for _, sc in entries), default=0.0)
                ocr_texts[i] = (txt, round(mc, 3))
            ocr_used = True
        except Exception:
            ocr_used = False

    max_t = max([total_dur_sec] + [float(s.get("end", 0.0)) for s in nonbot_samples] + [1.0])
    scale_x = cw / 1920.0
    # Pre-detect horizontal scrolling marquee runs in opening (<=180s) or ending (>=max_t-240s) narrow banners.
    # Requires short per-frame duration (<=0.55s) AND monotonic horizontal center (`x_center`) motion so
    # static centered 2-5s top-bar lyrics (varying width, fixed center ~cw/2) are NEVER misclassified.
    # Edge-band marquees (top <=160px or bottom >=920px) are high-confidence fansub ads; mid-screen
    # horizontal scrolls without ad keywords (e.g. in-universe TV news tickers) are flagged `uncertain`.
    sample_geom: List[Tuple[float, float, float, float, float]] = []
    for s in nonbot_samples:
        st = float(s["start"])
        en = float(s.get("end", st))
        dur = max(0.0, en - st)
        boxes_s = [obj_bbox(r, od) for r, od in s["objs"]]
        x1_s = min(b[0] for b in boxes_s)
        x2_s = max(b[0] + b[2] for b in boxes_s)
        xc_s = 0.5 * (x1_s + x2_s)
        sample_geom.append((st, dur, xc_s, float(s["y_top"]), float(s["y_bot"])))

    edge_marquee_idxs: set = set()
    mid_marquee_idxs: set = set()
    min_xc_step = 20.0 * max(0.25, scale_x)
    for i, (st, dur_i, xc_i, y_top_i, y_bot_i) in enumerate(sample_geom):
        y_top_norm = y_top_i / max(0.1, scale_y)
        y_bot_norm = y_bot_i / max(0.1, scale_y)
        h_norm = y_bot_norm - y_top_norm
        in_edge_window = (st <= 180.0) or (max_t >= 600.0 and st >= max_t - 240.0)
        if not in_edge_window or h_norm > 95.0 or dur_i > 0.55:
            continue
        pos_dir = 0
        neg_dir = 0
        for j in range(max(0, i - 3), min(len(sample_geom), i + 4)):
            if j == i:
                continue
            st_j, dur_j, xc_j, y_top_j, _ = sample_geom[j]
            dt_ij = st_j - st
            if abs(dt_ij) < 1e-3 or abs(dt_ij) > 6.0 or dur_j > 0.55:
                continue
            if abs(y_top_j - y_top_i) > 18.0 * max(0.25, scale_y):
                continue
            # Signed horizontal shift along forward time direction
            signed_dx = (xc_j - xc_i) * (1.0 if dt_ij > 0.0 else -1.0)
            if signed_dx >= min_xc_step:
                pos_dir += 1
            elif signed_dx <= -min_xc_step:
                neg_dir += 1
        if max(pos_dir, neg_dir) >= 2:
            if y_top_norm <= 160.0 or y_bot_norm >= 920.0:
                edge_marquee_idxs.add(i)
            else:
                mid_marquee_idxs.add(i)

    classified: List[dict] = []
    ad_rows: List[dict] = []
    for i, s in enumerate(nonbot_samples):
        txt, conf = ocr_texts.get(i, ("", 0.0))
        boxes = [obj_bbox(r, od) for r, od in s["objs"]]
        x1 = min(b[0] for b in boxes)
        y1 = min(b[1] for b in boxes)
        x2 = max(b[0] + b[2] for b in boxes)
        y2 = max(b[1] + b[3] for b in boxes)
        is_kw_ad = bool(txt and _FANSUB_AD_RE.search(txt))
        is_edge_mq = i in edge_marquee_idxs
        is_mid_mq = i in mid_marquee_idxs
        is_top_bar = is_top_bar_lyric_or_note([x1, y1, x2, y2], cw, ch)
        st = float(s["start"])
        in_edge_banner = ((st <= 120.0) or (max_t >= 600.0 and st >= max_t - 180.0)) and (y1 <= int(140 * scale_y))

        if is_kw_ad or is_edge_mq:
            cat = "ad_candidate"
            reason = "ad_keyword" if is_kw_ad else "scrolling_marquee"
        elif is_mid_mq:
            cat = "uncertain"
            reason = "midscreen_scrolling_verify"
        elif ocr_used and txt and conf >= 0.78:
            cat = "top_bar_lyric_or_note" if is_top_bar else "sign_or_fx"
            reason = "clean_ocr_non_ad"
        elif in_edge_banner:
            cat = "uncertain"
            reason = "edge_banner_verify"
        else:
            cat = "top_bar_lyric_or_note" if is_top_bar else ("sign_or_fx" if ocr_used else "uncertain")
            reason = "layout_clean" if ocr_used else "no_ocr"

        rec = {
            "sample_idx": i,
            "ev_id": s["ev_id"],
            "start": round(st, 3),
            "end": round(float(s["end"]), 3),
            "tc": fmt_tc(st),
            "bbox": [x1, y1, x2, y2],
            "category": cat,
            "reason": reason,
            "ocr_text": txt[:120],
            "ocr_conf": conf,
        }
        classified.append(rec)
        if cat == "ad_candidate":
            ad_rows.append(rec)

    # Merge contiguous ad_candidate rows sharing compatible y-bands into suggested_strip_regions
    suggested_regions: List[dict] = []
    for r in ad_rows:
        y1, y2 = r["bbox"][1], r["bbox"][3]
        if (
            suggested_regions
            and (r["start"] - suggested_regions[-1]["t_end"]) <= 8.0
            and abs(y1 - suggested_regions[-1]["y_min"]) <= int(60 * scale_y)
        ):
            reg = suggested_regions[-1]
            reg["t_end"] = round(max(reg["t_end"], r["end"] + 0.5), 3)
            reg["y_min"] = max(0, min(reg["y_min"], y1 - 8))
            reg["y_max"] = min(ch, max(reg["y_max"], y2 + 8))
            reg["ev_ids"].append(r["ev_id"])
            if r["ocr_text"] and len(reg["sample_texts"]) < 3 and r["ocr_text"] not in reg["sample_texts"]:
                reg["sample_texts"].append(r["ocr_text"])
        else:
            suggested_regions.append({
                "t_start": round(max(0.0, r["start"] - 0.5), 3),
                "t_end": round(r["end"] + 0.5, 3),
                "y_min": max(0, y1 - 8),
                "y_max": min(ch, y2 + 8),
                "x_min": 0,
                "x_max": cw,
                "reason": r["reason"],
                "ev_ids": [r["ev_id"]],
                "sample_texts": [r["ocr_text"]] if r["ocr_text"] else [],
            })

    return {
        "ocr_used": ocr_used,
        "classified_samples": classified,
        "ad_candidates_count": len(ad_rows),
        "uncertain_count": sum(1 for c in classified if c["category"] == "uncertain"),
        "clean_fx_count": sum(1 for c in classified if c["category"] in ("sign_or_fx", "top_bar_lyric_or_note")),
        "suggested_strip_regions": suggested_regions,
    }


def ocr_sup_to_srt(sup_path: str | Path, out_srt: str | Path, box_cfg: Optional[dict] = None) -> int:
    """OCR a standalone PGS .sup file directly to .srt via local RapidOCR."""
    pgs = FastPgs(sup_path)
    if box_cfg is None:
        cal = calibrate_dialogue_box(pgs)
        box_cfg = {k: cal[k] for k in DEFAULT_DIALOGUE_BOX.keys() if k in cal}
    merged = group_bottom_dialogues(pgs, box_cfg, fallback_all_objs=True)
    for d in merged:
        d["end"] = max(d["end"], d["start"] + 0.2)
    ocr_map = ocr_pgs_bottom_dialogues(merged)

    blocks: List[str] = []
    cid = 0
    for d in merged:
        res = ocr_map.get(d["dlg_id"], {})
        lines = [x for x in (res.get("ocr_zh", ""), res.get("ocr_en", "")) if x]
        if not lines:
            continue
        cid += 1
        blocks.append(f"{cid}\n{sec_to_srt_tc(d['start'])} --> {sec_to_srt_tc(d['end'])}\n" + "\n".join(lines) + "\n")
    out_p = Path(out_srt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(blocks), encoding="utf-8")
    return cid


# ------------------ 0-Token Full-Film Pre-Scanner, Spot Sampler & Compact TSV Exporter ------------------
def _extract_row_zh_en(row: dict) -> Tuple[str, str]:
    """Return (zh_text, sub_en_text) uniformly for Path A (OCR'd SUP) and Path B (ASS/SRT)."""
    if row.get("ocr_zh") is not None or row.get("ocr_en") is not None:
        return str(row.get("ocr_zh") or "").strip(), str(row.get("ocr_en") or "").strip()
    raw = str(row.get("text") or "").strip()
    if not raw:
        return "", ""
    parts = [p.strip() for p in raw.split(" / ") if p.strip()]
    zh_p, en_p = _split_ocr_lines_zh_en(parts)[:2]
    return zh_p, en_p


def _norm_en_cmp(s: str) -> str:
    return re.sub(r"[^a-z0-9\u00c0-\u024f]+", "", str(s or "").casefold())


def _ascii_fold_cmp(s: str) -> str:
    """Fold Latin diacritics (e.g. Señor -> senor, café -> cafe) to test exact diacritic-only drift."""
    nfkd = unicodedata.normalize("NFKD", str(s or ""))
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", stripped.casefold())


_STRAY_HTML_TAG_RE = re.compile(r"</?(?:i|b|u|font(?:\s+[^>]*)?)>", re.IGNORECASE)

_CJK_NGRAM_STOPWORDS = {
    "我们", "你们", "他们", "她们", "它们", "这个", "那个", "什么", "怎么", "没有", "可以",
    "知道", "现在", "已经", "因为", "所以", "但是", "如果", "一下", "不是", "就是", "这里",
    "那里", "大家", "一起", "还是", "应该", "必须", "不要", "不能", "不会", "觉得", "告诉",
    "看到", "听到", "说话", "东西", "地方", "时候", "问题", "自己", "别人", "一直", "真的",
    "其实", "可能", "或者", "然后", "最后", "以前", "以后", "今天", "明天", "昨天", "过来",
    "回去", "出来", "进去", "起来", "下去", "这么", "那么", "为什么", "怎么样", "是不是",
    "对不起", "没关系", "不知道", "没办法", "怎么办", "怎么样", "有可能",
}

# High-precision curated whitelist for trivial 1-2 word universal interjections/confirmations.
# Only skipped when row has ZERO prescan flags, non-forced, high OCR confidence, and matching EN!
_TRIVIAL_PAIR_WHITELIST: Dict[str, set] = {
    "yeah": {"嗯", "是", "是的", "对", "好", "好的", "没错", "行", "好吧", "对啊", "是啊", "嗯嗯"},
    "yes": {"是", "是的", "对", "好", "好的", "嗯", "没错", "行", "好的", "遵命"},
    "yep": {"嗯", "是的", "对", "没错", "是"},
    "yup": {"嗯", "是的", "对", "没错", "是"},
    "uhhuh": {"嗯", "嗯哼", "对", "是"},
    "no": {"不", "不是", "没有", "不行", "别", "不要", "没", "不对", "不会", "不用"},
    "nope": {"不", "没有", "不是", "没", "不行"},
    "nah": {"不", "不用", "算了", "没有", "别"},
    "ok": {"好", "好的", "行", "没问题", "好吧", "可以", "知道了", "明白"},
    "okay": {"好", "好的", "行", "没问题", "好吧", "可以", "知道了", "明白"},
    "alright": {"好", "好的", "行", "好吧", "没问题", "可以"},
    "allright": {"好", "好的", "行", "好吧", "没问题", "可以"},
    "hey": {"嘿", "嗨", "喂", "你好", "哎"},
    "hi": {"嗨", "你好", "嘿"},
    "hello": {"你好", "喂", "嗨", "大家好", "哈喽"},
    "what": {"什么", "啥", "嗯", "啊", "怎么了"},
    "huh": {"嗯", "啊", "什么", "哈"},
    "wait": {"等等", "等一下", "慢着", "等会", "等等我"},
    "holdon": {"等等", "等一下", "坚持住", "稍等"},
    "thanks": {"谢谢", "多谢", "谢了", "感谢"},
    "thankyou": {"谢谢", "谢谢你", "多谢", "感谢", "谢谢您"},
    "sorry": {"抱歉", "对不起", "不好意思"},
    "excuseme": {"打扰一下", "不好意思", "借过", "请问", "抱歉", "对不起"},
    "please": {"拜托", "请", "求你了", "拜托了"},
    "comeon": {"快点", "来吧", "拜托", "走吧", "加油", "别这样"},
    "bye": {"再见", "拜拜", "拜"},
    "goodbye": {"再见", "拜拜", "永别了"},
    "really": {"真的吗", "真的", "当真"},
    "sure": {"当然", "好", "好的", "没问题", "行", "可以"},
    "fine": {"好吧", "行", "好的", "没事", "挺好"},
    "good": {"很好", "好", "不错", "好的"},
    "great": {"太好了", "很好", "太棒了", "好极了"},
    "nice": {"不错", "很好", "漂亮", "太棒了"},
    "stop": {"停", "停下", "住手", "别动", "够了"},
    "run": {"跑", "快跑"},
    "go": {"走", "快走", "走吧", "去吧", "上"},
    "wow": {"哇", "哇塞", "天哪"},
    "whoa": {"哇", "慢着", "等等", "喔"},
    "oh": {"哦", "噢", "啊", "喔"},
    "ah": {"啊", "哦", "噢"},
    "right": {"对", "没错", "好", "对吧", "是的", "好的"},
    "well": {"嗯", "好吧", "那个", "这个"},
    "why": {"为什么", "为啥", "干嘛"},
    "who": {"谁", "哪位"},
    "where": {"在哪", "哪里", "去哪"},
    "when": {"什么时候", "何时"},
    "look": {"看", "你看", "快看", "听着"},
    "listen": {"听着", "听我说", "你听"},
    "help": {"救命", "帮帮忙", "帮我"},
}


def is_trivial_ok_pair(row: dict) -> bool:
    """Return True ONLY when a row is a high-confidence, uncontested 1-2 word universal
    interjection/confirmation with matching EN and exact curated ZH.
    Tolerates PP-OCRv4's naturally slightly lower CTC score (~0.60-0.80) on 1-2 char crops
    ONLY when `ocr_en` matches `ref_text` 100% AND `ocr_zh` hits the exact whitelist!
    """
    non_ocr_flags = [f for f in (row.get("prescan_flags") or []) if f != "LOW_OCR"]
    if non_ocr_flags or row.get("forced_overlap") or row.get("auto_fixed"):
        return False
    if row.get("missing_in_sup") or row.get("missing_in_sub"):
        return False
    if row.get("low_ocr_conf") and float(row.get("ocr_min_conf", 0.0)) < 0.60:
        return False
    ref_t = str(row.get("ref_text") or "").strip()
    zh_t, sub_en = _extract_row_zh_en(row)
    if not ref_t or not zh_t:
        return False
    if sub_en and _norm_en_cmp(sub_en) != _norm_en_cmp(ref_t):
        return False
    if row.get("low_ocr_conf") and not sub_en:
        return False
    en_key = _norm_en_cmp(ref_t)
    allowed_zh = _TRIVIAL_PAIR_WHITELIST.get(en_key)
    if not allowed_zh:
        return False
    zh_clean = re.sub(r"[\s，。！？、…,.!?\-\"'“”‘’]+", "", zh_t)
    if not zh_clean or len(zh_clean) > 6:
        return False
    return zh_clean in allowed_zh


def _detect_term_translation_split(
    zh_lines: Sequence[str],
    glossary_zh: Optional[str] = None,
) -> Tuple[Optional[str], List[dict], bool]:
    """Frequency-based CJK n-gram clustering for proper-noun split detection.
    Unlike naive 100% intersection (which false-alarms whenever 1 line uses a pronoun),
    this finds the dominant CJK translation and flags a split ONLY when a competing
    non-overlapping translation appears in >= 2 lines, or glossary_zh is missed, or
    >= 5 lines have severely fragmented (<30%) top-ngram coverage.
    Returns (dominant_stem, competing_variants, is_suspected_split).
    """
    n_lines = len(zh_lines)
    if n_lines < 2:
        return None, [], False
    if glossary_zh:
        g_hits = sum(1 for z in zh_lines if glossary_zh in z)
        g_miss = n_lines - g_hits
        if g_miss > 0:
            return glossary_zh, [], True
        return glossary_zh, [], False

    # Count document frequency (unique line occurrences) of CJK 2..6-grams
    ngram_lines: Dict[str, set] = {}
    char_lines: Dict[str, set] = {}
    for li, z in enumerate(zh_lines):
        seen_in_line: set = set()
        for ch in set(re.findall(r"[\u4e00-\u9fff]", z)):
            char_lines.setdefault(ch, set()).add(li)
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", z):
            max_k = min(6, len(run))
            for k in range(2, max_k + 1):
                for pos in range(0, len(run) - k + 1):
                    g = run[pos : pos + k]
                    if g in _CJK_NGRAM_STOPWORDS or g in seen_in_line:
                        continue
                    seen_in_line.add(g)
                    ngram_lines.setdefault(g, set()).add(li)

    cands = [(g, lines_set) for g, lines_set in ngram_lines.items() if len(lines_set) >= 2]
    if not cands:
        # Handle consistent 1-character Chinese names (e.g., Ben -> 本, Sue -> 苏)
        if char_lines:
            top_c, top_c_lines = max(char_lines.items(), key=lambda x: len(x[1]))
            if len(top_c_lines) / n_lines >= 0.55:
                return top_c, [], False
        return None, [], False

    # Sort by doc frequency DESC, then length DESC; prune substrings dominated by longer n-gram
    cands.sort(key=lambda x: (-len(x[1]), -len(x[0]), x[0]))
    pruned: List[Tuple[str, set]] = []
    for g, lset in cands:
        dominated = False
        for pg, plset in pruned:
            if g in pg and len(lset & plset) >= int(0.8 * len(lset)):
                dominated = True
                break
        if not dominated:
            pruned.append((g, lset))

    dom_g, dom_lines = pruned[0]
    dom_cov = len(dom_lines) / n_lines
    # If dominant 2+ char stem is weaker than a consistent 1-char name (e.g. Ben->本 at 100% vs co-occurring 强尼 at 50%), prefer the 1-char name
    if char_lines:
        top_c, top_c_lines = max(char_lines.items(), key=lambda x: len(x[1]))
        top_c_cov = len(top_c_lines) / n_lines
        if top_c not in _CJK_NGRAM_STOPWORDS and (
            (dom_cov < 0.40 and top_c_cov >= 0.60)
            or (top_c_cov >= 0.75 and len(top_c_lines) > len(dom_lines) and top_c not in dom_g)
        ):
            return top_c, [], False

    # Look for a genuine competing translation on lines where dominant translation is ABSENT
    competing: List[dict] = []
    for g, lset in pruned[1:]:
        if g in dom_g or dom_g in g:
            continue
        disjoint = lset - dom_lines
        if len(disjoint) >= 2:
            # Match phonetic variants (e.g. 斯塔克 vs 史塔克, 奥斯本 vs 奥兹本) with similar length (avoids 4-char idioms like 移天动地 vs 地球)
            shares_char = bool(set(g) & set(dom_g)) and abs(len(g) - len(dom_g)) <= 1
            if shares_char or (len(disjoint) >= 3 and (len(disjoint) / n_lines) >= 0.25 and abs(len(g) - len(dom_g)) <= 2):
                competing.append({"variant": g, "disjoint_hits": len(disjoint)})
                if len(competing) >= 3:
                    break

    return dom_g, competing, bool(competing)


def generate_deterministic_autofixes(
    aligned_rows: Sequence[dict],
    ref_origin: str = "text",
    is_path_a: bool = False,
) -> List[dict]:
    """Generate 0-token deterministic Tier-1 edits (missing official Latin diacritics when
    ref_origin=='text' and ASCII-folded text is identical, or stray raw HTML tags like <i>).
    Marks auto-fixed rows with `row['auto_fixed'] = True`.
    """
    autofixes: List[dict] = []
    for row in aligned_rows:
        if row.get("missing_in_sup") or row.get("missing_in_sub") or row.get("forced_overlap") or row.get("low_ocr_conf"):
            continue
        ref_t = str(row.get("ref_text") or "").strip()
        zh_t, sub_en = _extract_row_zh_en(row)
        if not zh_t and not sub_en:
            continue

        new_zh = zh_t
        new_en = sub_en
        reasons: List[str] = []
        vkind = "format"

        # 1. Strip stray HTML markup (<i>, </i>, <b>, <font...>)
        if _STRAY_HTML_TAG_RE.search(new_zh):
            new_zh = _STRAY_HTML_TAG_RE.sub("", new_zh).strip()
            reasons.append("strip_stray_html_zh")
        if _STRAY_HTML_TAG_RE.search(new_en):
            new_en = _STRAY_HTML_TAG_RE.sub("", new_en).strip()
            reasons.append("strip_stray_html_en")

        # 2. Restore missing official Latin diacritics when ref_origin == 'text' and ASCII-folded text matches 100%
        if ref_origin == "text" and ref_t and new_en:
            ref_diac = set(_LATIN_DIACRITIC_RE.findall(ref_t))
            if ref_diac and not ref_diac.issubset(set(_LATIN_DIACRITIC_RE.findall(new_en))):
                if _ascii_fold_cmp(new_en) and _ascii_fold_cmp(new_en) == _ascii_fold_cmp(ref_t):
                    new_en = ref_t
                    vkind = "diacritic"
                    reasons.append("restore_latin_diacritic")

        if reasons and (new_zh != zh_t or new_en != sub_en):
            row["auto_fixed"] = True
            ed = {
                "row_idx": row.get("row_idx"),
                "ref_id": row.get("ref_id"),
                "start_sec": row.get("sup_start") if is_path_a else row.get("start_sec"),
                "zh": new_zh,
                "en": new_en,
                "verify_kind": vkind,
                "auto_fixed": True,
                "source_batch": "__AUTOFIX__",
                "note": "0-token auto-fix: " + ", ".join(reasons),
            }
            if is_path_a and row.get("sup_event_id") is not None:
                ed["sup_event_id"] = row["sup_event_id"]
            if not is_path_a and row.get("line_num") is not None:
                ed["line_num"] = row["line_num"]
            if ed["start_sec"] is None:
                ed["start_sec"] = row.get("ref_start")
            autofixes.append(ed)
    return autofixes


def _row_compact_id(row: dict) -> str:
    """Short stable identifier printed in column 1 of review TSVs."""
    parts = []
    if row.get("line_num") is not None:
        parts.append(f"L{row['line_num']}")
    if row.get("sup_event_id") is not None:
        parts.append(f"e{row['sup_event_id']}")
    if row.get("ref_id") is not None:
        parts.append(f"r{row['ref_id']}")
    if not parts:
        parts.append(f"#{row.get('row_idx', 0)}")
    return "|".join(parts)


def prescan_aligned_rows(
    aligned_rows: Sequence[dict],
    glossary_norm: Optional[Dict[str, dict]] = None,
    watch_terms: Optional[Sequence[dict]] = None,
    ref_origin: str = "text",
    source_audio_lang: str = "und",
) -> dict:
    """Deterministic 0-token full-film anomaly & terminology pre-scanner shared by Path A & Path B.
    Mutates each row in-place to add `prescan_flags` (list of terse codes like MISS/FORCED/LEN/GLITCH/GLOSS/LOW_OCR/TERM?).
    Uses frequency n-gram clustering for TERM? splits (eliminates pronoun-omission false alarms).
    """
    glossary_norm = glossary_norm or {}
    is_zh_orig = normalize_lang_code(source_audio_lang) == "zh"

    missing_rows: List[dict] = []
    forced_rows: List[dict] = []
    length_anomalies: List[dict] = []
    text_glitches: List[dict] = []
    low_ocr_rows: List[dict] = []
    dark_bot_palette_rows: List[dict] = []
    glossary_drifts: List[dict] = []

    gloss_compiled = [
        (nk, g["term"], g["zh"], _compile_term_regex(g["term"]))
        for nk, g in glossary_norm.items()
        if g.get("term") and g.get("zh")
    ]
    gloss_super_map = _build_super_term_map([(nk, g_term) for nk, g_term, _, _ in gloss_compiled])

    row_refs = [str(r.get("ref_text") or "").strip() for r in aligned_rows]
    row_zh_en = [_extract_row_zh_en(r) for r in aligned_rows]
    row_zhs = [p[0] for p in row_zh_en]
    row_spans = [_row_time_span(r) for r in aligned_rows]
    row_metas: List[dict] = []

    for idx_r, row in enumerate(aligned_rows):
        flags: List[str] = []
        ref_t = row_refs[idx_r]
        zh_t, sub_en = row_zh_en[idx_r]
        r_meta = {
            "row_idx": row.get("row_idx"),
            "id": _row_compact_id(row),
            "tc": row.get("ref_tc") or row.get("sup_tc") or row.get("start_tc") or "",
            "ref_id": row.get("ref_id"),
            "sup_event_id": row.get("sup_event_id"),
            "line_num": row.get("line_num"),
        }
        row_metas.append(r_meta)

        is_miss = bool(row.get("missing_in_sup") or row.get("missing_in_sub"))
        if is_miss and not is_placeholder_ref_text(ref_t) and not row.get("covered_by_top_lyric"):
            flags.append("MISS")
            missing_rows.append({**r_meta, "ref_text": ref_t[:100]})

        if row.get("forced_overlap"):
            flags.append("FORCED")
            forced_rows.append({**r_meta, "ref_text": ref_t[:80], "zh": zh_t[:80]})

        if row.get("dark_bot_palette"):
            flags.append("DARK_BOT_PALETTE")
            dark_bot_palette_rows.append({**r_meta, "bot_y_max": row.get("bot_y_max"), "ref_text": ref_t[:80]})

        if row.get("low_ocr_conf"):
            flags.append("LOW_OCR")
            low_ocr_rows.append({**r_meta, "ocr_min_conf": row.get("ocr_min_conf", 0.0), "ocr_text": str(row.get("ocr_text") or "")[:90]})

        # Length-ratio anomaly (Latin ref vs Chinese translation)
        if ref_t and zh_t and not is_zh_orig and not row.get("forced_overlap"):
            en_words = len(_LATIN_WORD_RE.findall(ref_t))
            zh_cjk = len(_CJK_CHAR_RE.findall(zh_t))
            if (en_words >= 7 and zh_cjk <= 2) or (en_words >= 12 and zh_cjk > 0 and (zh_cjk / en_words) < 0.35):
                flags.append("LEN")
                length_anomalies.append({**r_meta, "reason": "short_zh", "en_words": en_words, "zh_cjk": zh_cjk, "ref": ref_t[:80], "zh": zh_t[:80]})
            elif en_words <= 2 and en_words >= 1 and zh_cjk >= 22:
                flags.append("LEN")
                length_anomalies.append({**r_meta, "reason": "long_zh", "en_words": en_words, "zh_cjk": zh_cjk, "ref": ref_t[:80], "zh": zh_t[:80]})

        # Encoding/mojibake/stray tag/missing diacritic glitch check
        glitch_reasons = []
        full_sub = f"{zh_t} {sub_en}".strip()
        if full_sub and _GLITCH_TEXT_RE.search(full_sub):
            glitch_reasons.append("mojibake_or_tag")
        if ref_origin == "text" and ref_t and sub_en:
            ref_diac = set(_LATIN_DIACRITIC_RE.findall(ref_t))
            if ref_diac and not ref_diac.issubset(set(_LATIN_DIACRITIC_RE.findall(sub_en))):
                glitch_reasons.append("missing_diacritic")
        if glitch_reasons:
            flags.append("GLITCH")
            text_glitches.append({**r_meta, "reasons": glitch_reasons, "ref": ref_t[:80], "sub": full_sub[:80]})

        if flags:
            row["prescan_flags"] = flags

    # Deterministic glossary mismatch check (0-token, with case guard, super-term masking & ±1 adjacent row window!)
    if gloss_compiled:
        for nk, g_term, g_zh, rx in gloss_compiled:
            super_rxs = gloss_super_map.get(nk, ())
            match_cnts = [
                len(_term_matches_in_text(g_term, rx, _mask_super_terms(rt, super_rxs))) if rt else 0
                for rt in row_refs
            ]
            for idx_r, m_cnt in enumerate(match_cnts):
                zh_t = row_zhs[idx_r]
                if m_cnt <= 0 or not zh_t or g_zh in zh_t:
                    continue
                if _covered_by_adjacent_row(idx_r, g_zh, row_zhs, match_cnts, row_spans):
                    continue
                fl = aligned_rows[idx_r].setdefault("prescan_flags", [])
                if "GLOSS" not in fl:
                    fl.append("GLOSS")
                glossary_drifts.append({
                    **row_metas[idx_r], "term": g_term, "expected_zh": g_zh, "observed_zh_line": zh_t[:90],
                })

    # 0-token full-film proper-noun co-occurrence & frequency-clustered split detector
    target_terms: Dict[str, Tuple[str, Optional[str]]] = {}
    for nk, g in glossary_norm.items():
        target_terms[nk] = (g["term"], g["zh"])
    for w in (watch_terms or []):
        t_disp = str(w.get("term") or "").strip()
        nk = normalize_term_key(t_disp)
        if nk and nk not in target_terms:
            target_terms[nk] = (t_disp, w.get("glossary_zh"))

    term_cooccurrence: List[dict] = []
    suspected_term_splits: List[dict] = []
    row_by_idx = {r.get("row_idx"): r for r in aligned_rows}

    for nk, (disp, g_zh) in sorted(target_terms.items()):
        rx = _compile_term_regex(disp)
        hits = []
        zh_lines = []
        for idx_r, row in enumerate(aligned_rows):
            ref_t = row_refs[idx_r]
            zh_t = row_zhs[idx_r]
            if not zh_t or not ref_t:
                continue
            if _term_matches_in_text(disp, rx, ref_t):
                hits.append({
                    "row_idx": row.get("row_idx"),
                    "id": _row_compact_id(row),
                    "tc": row.get("ref_tc") or row.get("sup_tc") or row.get("start_tc") or "",
                    "zh": zh_t[:80],
                })
                zh_lines.append(zh_t)
        if len(hits) < 2:
            continue
        dom_stem, competing, is_split = _detect_term_translation_split(zh_lines, glossary_zh=g_zh)
        g_miss = sum(1 for z in zh_lines if g_zh and g_zh not in z) if g_zh else 0
        rec = {
            "term": disp,
            "norm_key": nk,
            "hits_count": len(hits),
            "glossary_zh": g_zh,
            "common_cjk_stem": dom_stem,
            "competing_variants": competing,
            "glossary_mismatches": g_miss,
            "row_idxs": [h["row_idx"] for h in hits],
            "samples": hits[:6],
        }
        term_cooccurrence.append(rec)
        if is_split:
            suspected_term_splits.append(rec)
            for h in hits[:12]:
                r_obj = row_by_idx.get(h["row_idx"])
                if r_obj is not None:
                    fl = r_obj.setdefault("prescan_flags", [])
                    if "TERM?" not in fl:
                        fl.append("TERM?")

    return {
        "total_rows_scanned": len(aligned_rows),
        "missing_gaps_count": len(missing_rows),
        "forced_overlap_count": len(forced_rows),
        "length_anomalies_count": len(length_anomalies),
        "text_glitches_count": len(text_glitches),
        "low_ocr_rows_count": len(low_ocr_rows),
        "dark_bot_palette_count": len(dark_bot_palette_rows),
        "glossary_drifts_count": len(glossary_drifts),
        "suspected_term_splits_count": len(suspected_term_splits),
        "missing_rows": missing_rows[:40],
        "forced_rows": forced_rows[:40],
        "length_anomalies": length_anomalies[:30],
        "text_glitches": text_glitches[:30],
        "low_ocr_rows": low_ocr_rows[:40],
        "dark_bot_palette_rows": dark_bot_palette_rows[:40],
        "glossary_drifts": glossary_drifts[:40],
        "suspected_term_splits": suspected_term_splits[:30],
        "term_cooccurrence_count": len(term_cooccurrence),
    }


def select_spot_check_rows(
    aligned_rows: Sequence[dict],
    target_samples: int = 40,
    max_anomaly_rows: int = 25,
) -> List[dict]:
    """Select stratified spot-check rows across 6 film segments (opening, Q1, Q2, Q3, ending,
    post-credits) PLUS high-priority 0-token flagged anomaly rows (MISS > FORCED > GLOSS > GLITCH > LEN > LOW_OCR).
    """
    n = len(aligned_rows)
    if n == 0:
        return []
    if n <= target_samples:
        return [{**r, "spot_reason": "full_small_sub"} for r in aligned_rows]

    def _row_t(r: dict) -> float:
        for k in ("ref_start", "sup_start", "start_sec"):
            if r.get(k) is not None:
                return float(r[k])
        return 0.0

    # 1. High-priority 0-token anomalies
    prio_rank = {"MISS": 0, "DARK_BOT_PALETTE": 1, "FORCED": 2, "GLOSS": 3, "GLITCH": 4, "LEN": 5, "LOW_OCR": 6}
    anom_cands: List[Tuple[int, int, str]] = []
    for i, r in enumerate(aligned_rows):
        fls = [f for f in (r.get("prescan_flags") or []) if f in prio_rank]
        if fls:
            best_f = min(fls, key=lambda f: prio_rank[f])
            anom_cands.append((prio_rank[best_f], i, f"anomaly:{best_f}"))
    anom_cands.sort(key=lambda x: (x[0], x[1]))

    selected: Dict[int, str] = {}
    for _, idx_r, reason in anom_cands[:max_anomaly_rows]:
        selected[idx_r] = reason

    # 2. Stratified sampling across 6 narrative windows
    strata = [
        ("opening", 0.00, 0.08, 0.16),
        ("q1", 0.20, 0.30, 0.16),
        ("q2", 0.45, 0.55, 0.18),
        ("q3", 0.70, 0.80, 0.16),
        ("ending", 0.88, 0.96, 0.20),
        ("post_credits", 0.96, 1.01, 0.14),
    ]
    t_min = min(_row_t(r) for r in aligned_rows)
    t_max = max(_row_t(r) for r in aligned_rows)
    span = max(1.0, t_max - t_min)

    for s_name, lo_f, hi_f, frac in strata:
        want = max(2, int(round(target_samples * frac)))
        pool = [
            i for i, r in enumerate(aligned_rows)
            if lo_f <= ((_row_t(r) - t_min) / span) < hi_f
            and not is_placeholder_ref_text(str(r.get("ref_text") or ""))
        ]
        if not pool:
            i_lo = int(lo_f * n)
            i_hi = max(i_lo + 1, min(n, int(hi_f * n)))
            pool = list(range(i_lo, i_hi))
        picks = sorted(set(int(pool[int(k)]) for k in np.linspace(0, len(pool) - 1, min(want, len(pool)))))
        for idx_r in picks:
            selected.setdefault(idx_r, f"stratum:{s_name}")

    return [{**aligned_rows[i], "spot_reason": selected[i]} for i in sorted(selected.keys())]


def write_compact_tsv_batches(
    rows: Sequence[dict],
    batches_in_dir: Path,
    batches_out_dir: Path,
    review_mode: str,
    lines_per_batch: int,
    source_audio_lang: str,
    ref_origin: str,
    ref_lang: str,
    glossary_disp: Dict[str, str],
    review_rules: List[str],
    prescan_summary: dict,
    is_path_a: bool = False,
    page_prefix: str = "chunk",
    skip_trivial: bool = True,
) -> Tuple[List[dict], List[str]]:
    """Write ultra-compact, self-contained TSV text review batches (`B0X_review.tsv` + slim `B0X_input.json`).
    Optimizations:
      - 1-file read: all batch metadata, filtered glossary & rules embedded as `#` header lines in TSV.
      - Drops redundant per-row TIME column (emits `# @HH:MM` markers every ~30 rows + `MISS@HH:MM:SS` on missing rows).
      - Uses bare integer `row_idx` in Col 1 (auto-resolved to exact `sup_event_id`/`line_num`/`start_sec` by `merge-batches`).
      - Omits redundant `SUB_EN` when matching `REF`, filters `glossary` & `splits` per batch, and skips uncontested
        trivial 1-2 word interjection pairs (`Yes/No/Okay`) when `skip_trivial=True`.
    Returns (batches_manifest_list, tsv_paths).
    """
    batches_in_dir.mkdir(parents=True, exist_ok=True)
    batches_out_dir.mkdir(parents=True, exist_ok=True)
    step = max(30, int(lines_per_batch))
    batches: List[dict] = []
    tsv_paths: List[str] = []

    gloss_compiled = [(g_term, g_zh, _compile_term_regex(g_term)) for g_term, g_zh in (glossary_disp or {}).items()]
    all_splits = prescan_summary.get("suspected_term_splits") or []

    # Filter out trivial 1-2 word uncontested confirmations (only in `review` mode when skip_trivial=True)
    filtered_rows: List[dict] = []
    skipped_trivial_total = 0
    for r in rows:
        if skip_trivial and review_mode == "review" and is_trivial_ok_pair(r):
            skipped_trivial_total += 1
            continue
        filtered_rows.append(r)

    prescan_summary["skipped_trivial_rows_count"] = skipped_trivial_total

    total_rows = len(filtered_rows)
    chunk_starts = list(range(0, max(1, total_rows), step))
    for b_idx, start_i in enumerate(chunk_starts, 1):
        chunk = list(filtered_rows[start_i : start_i + step])
        bid = f"B{b_idx:02d}"
        page_token = f"{page_prefix}_{b_idx:02d}"
        tsv_name = f"{bid}_{'spot' if review_mode == 'spot' else 'review'}.tsv"
        tsv_p = batches_in_dir / tsv_name
        in_p = batches_in_dir / f"{bid}_input.json"
        out_p = batches_out_dir / f"{bid}_output.json"

        # Filter glossary and suspected splits strictly to terms appearing in THIS batch
        chunk_row_idxs = {r.get("row_idx") for r in chunk}
        chunk_text_blob = "\n".join(str(r.get("ref_text") or "") for r in chunk)
        batch_glossary = {
            g_term: g_zh for g_term, g_zh, rx in gloss_compiled if rx.search(chunk_text_blob)
        }
        batch_splits = []
        for sp in all_splits:
            sp_ridxs = set(sp.get("row_idxs") or [])
            if sp_ridxs & chunk_row_idxs:
                batch_splits.append({
                    "term": sp["term"],
                    "dominant": sp.get("common_cjk_stem"),
                    "variants": [v["variant"] for v in (sp.get("competing_variants") or [])],
                    "glossary_zh": sp.get("glossary_zh"),
                })

        tsv_lines = [
            f"# BATCH={bid} PAGE={page_token} MODE={review_mode} AUDIO_LANG={source_audio_lang} REF_ORIGIN={ref_origin} OUT={out_p.resolve()}",
        ]
        if batch_glossary:
            tsv_lines.append("# GLOSSARY=" + json.dumps(batch_glossary, ensure_ascii=False, separators=(",", ":")))
        if batch_splits:
            tsv_lines.append("# SPLITS=" + json.dumps(batch_splits[:10], ensure_ascii=False, separators=(",", ":")))
        eff_rules = list(review_rules or [])
        if is_path_a:
            eff_rules.append(
                "SUP_OCR INPUT: ZH & SUB_EN come from local RapidOCR of bitmaps (NOT raw text). "
                "NEVER propose edits purely for obvious OCR artifacts: missing Chinese inter-clause spaces or trailing punctuation "
                "(RapidOCR systematically drops Chinese spaces/punctuation), speaker dashes misread as '一'/'－', "
                "ellipses misread as '·'/'··'/'····', minor 1-2 char EN OCR slips ('litle'/'Wel...'/'jus...'), "
                "or blank ZH on LOW_OCR rows (proof-sheet visually inspects blank/low-OCR bitmaps automatically). "
                "ONLY flag real semantic mistranslations, omissions, HK/TW phrasing, term inconsistencies, or genuine typos."
            )
        eff_rules.append("Keep short dual-speaker edits on 1 ZH + 1 EN line ('- A  - B'); avoid \\n in both zh and en (causes 4-line stack).")
        tsv_lines.append("# RULES=" + " | ".join(eff_rules))
        tsv_lines.append(
            "# OUT_JSON: {batch_id,pages:[PAGE],status:'done',edits:[{row_idx,zh,en?,verify_kind:'typo|term|diacritic|polish|mistranslation|disputed',note}],inserts:[{start_sec,end_sec,zh,en,verify_kind:'missing',note}],terms:[]}"
        )
        tsv_lines.append("# COLS: ROW\tFLAGS\tREF\tZH\t[SUB_EN_IF_DIFF]")

        anomalies_count = 0
        forced_cnt_b = 0
        last_tc_marker = ""
        for local_i, r in enumerate(chunk):
            ridx = r.get("row_idx", start_i + local_i + 1)
            tc_full = (r.get("ref_tc") or r.get("sup_tc") or r.get("start_tc") or "00:00:00.000")[:8]
            if local_i % 30 == 0 and tc_full[:5] != last_tc_marker:
                tsv_lines.append(f"# @{tc_full[:5]}")
                last_tc_marker = tc_full[:5]

            fl_list = list(r.get("prescan_flags") or [])
            if r.get("forced_overlap"):
                forced_cnt_b += 1
            if fl_list:
                anomalies_count += 1
            if r.get("auto_fixed"):
                fl_list = [f for f in fl_list if f != "GLITCH"] + ["AUTOFIXED"]
            if "MISS" in fl_list:
                fl_list = [f"MISS@{tc_full}" if f == "MISS" else f for f in fl_list]
            fl_s = ",".join(fl_list)

            ref_s = re.sub(r"[\t\r\n]+", " ", str(r.get("ref_text") or "")).strip()
            zh_s, sub_en = _extract_row_zh_en(r)
            zh_s = re.sub(r"[\t\r\n]+", " ", zh_s).strip()
            sub_en = re.sub(r"[\t\r\n]+", " ", sub_en).strip()

            # Omit redundant sub_en when matching ref (or minor RapidOCR slip/confusable on Path A without diacritic diff)
            n_sub = _norm_en_cmp(sub_en) if sub_en else ""
            n_ref = _norm_en_cmp(ref_s) if ref_s else ""
            has_diacritic_diff = any(ord(ch) > 127 for ch in ref_s) and (
                {ch for ch in ref_s if ord(ch) > 127} != {ch for ch in sub_en if ord(ch) > 127}
            )
            f_sub = n_sub.replace("1", "l").replace("0", "o") if (is_path_a and not has_diacritic_diff) else n_sub
            f_ref = n_ref.replace("1", "l").replace("0", "o") if (is_path_a and not has_diacritic_diff) else n_ref
            en_matches = bool(
                not sub_en
                or r.get("auto_fixed")
                or (n_ref and n_sub == n_ref)
                or (
                    is_path_a
                    and not has_diacritic_diff
                    and min(len(f_sub), len(f_ref)) >= 4
                    and (f_sub == f_ref or difflib.SequenceMatcher(None, f_sub, f_ref).ratio() >= 0.88)
                )
            )
            if en_matches:
                tsv_lines.append(f"{ridx}\t{fl_s}\t{ref_s}\t{zh_s}")
            else:
                tsv_lines.append(f"{ridx}\t{fl_s}\t{ref_s}\t{zh_s}\t{sub_en}")

        tsv_p.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
        tsv_paths.append(str(tsv_p.resolve()))

        t0 = (chunk[0].get("ref_tc") or chunk[0].get("sup_tc") or chunk[0].get("start_tc") or "00:00:00.000") if chunk else "00:00:00.000"
        t1 = (chunk[-1].get("ref_tc") or chunk[-1].get("sup_tc") or chunk[-1].get("start_tc") or "00:00:00.000") if chunk else "00:00:00.000"

        # Ultra-slim input JSON (subagents only need to read `tsv_path` directly!)
        in_doc = {
            "batch_id": bid,
            "pages": [page_token],
            "review_mode": review_mode,
            "recommended_model": "flash" if review_mode == "review" else "inherit",
            "tsv_path": str(tsv_p.resolve()),
            "output_path": str(out_p.resolve()),
            "rows_count": len(chunk),
            "t_start": t0,
            "t_end": t1,
            "source_audio_lang": source_audio_lang,
            "ref_origin": ref_origin,
            "ref_lang": ref_lang,
            "forced_overlap_rows_count": forced_cnt_b,
            "glossary": batch_glossary,
            "suspected_term_splits": batch_splits[:10],
            "review_rules": review_rules,
        }
        in_p.write_text(json.dumps(in_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        batches.append({
            "batch_id": bid,
            "pages": [page_token],
            "tsv_path": str(tsv_p.resolve()),
            "input_json": str(in_p.resolve()),
            "output_json": str(out_p.resolve()),
            "row_range": [start_i + 1, start_i + len(chunk)],
            "rows_count": len(chunk),
            "t_start": t0,
            "t_end": t1,
            "anomalies_count": anomalies_count,
            "status": "pending",
            "edits": [],
            "inserts": [],
            "terms": [],
            "notes": "",
        })
    return batches, tsv_paths


def extract_fulltext_canonical_terms(
    full_rows: Sequence[dict],
    glossary_norm: Dict[str, dict],
    watch_terms: Sequence[dict],
    merged_edits: Sequence[dict],
) -> Tuple[Dict[str, str], List[dict]]:
    """Deterministic 0-token canonical-term extraction & glossary drift check over full-text rows
    (Path B text_audit_index or Path A OCR'd audit_index), applying `merged_edits` first.
    Enables `season rollup` and glossary enforcement in low-token `review`/`spot` modes without
    forcing LLM subagents to echo every proper noun!
    """
    edits_by_ref = {int(ed["ref_id"]): ed for ed in merged_edits if ed.get("ref_id") is not None}
    edits_by_ev = {int(ed["sup_event_id"]): ed for ed in merged_edits if ed.get("sup_event_id") is not None}
    edits_by_line = {int(ed["line_num"]): ed for ed in merged_edits if ed.get("line_num") is not None}

    def _effective_zh(row: dict) -> str:
        ed = None
        if row.get("line_num") is not None and int(row["line_num"]) in edits_by_line:
            ed = edits_by_line[int(row["line_num"])]
        elif row.get("sup_event_id") is not None and int(row["sup_event_id"]) in edits_by_ev:
            ed = edits_by_ev[int(row["sup_event_id"])]
        elif row.get("ref_id") is not None and int(row["ref_id"]) in edits_by_ref:
            ed = edits_by_ref[int(row["ref_id"])]
        if ed is not None and str(ed.get("zh") or "").strip():
            return str(ed["zh"]).strip()
        return _extract_row_zh_en(row)[0]

    ref_texts = [str(r.get("ref_text") or "") for r in full_rows]
    eff_zhs = [_effective_zh(r) for r in full_rows]
    row_spans = [_row_time_span(r) for r in full_rows]

    canonical: Dict[str, str] = {}
    gloss_mismatches: List[dict] = []

    gloss_super_map = _build_super_term_map([(nk, g["term"]) for nk, g in glossary_norm.items() if g.get("term")])

    # 1. Verify glossary terms across 100% of full-text rows (with case guard, super-term masking & ±1 adjacent row window)
    for nk, g in glossary_norm.items():
        disp, g_zh = g["term"], g["zh"]
        canonical[disp] = g_zh
        rx = _compile_term_regex(disp)
        super_rxs = gloss_super_map.get(nk, ())
        match_cnts = [
            len(_term_matches_in_text(disp, rx, _mask_super_terms(rt, super_rxs))) if rt else 0
            for rt in ref_texts
        ]
        bad_rows = []
        for idx_r, m_cnt in enumerate(match_cnts):
            eff_zh = eff_zhs[idx_r]
            if m_cnt <= 0 or not eff_zh or g_zh in eff_zh:
                continue
            if _covered_by_adjacent_row(idx_r, g_zh, eff_zhs, match_cnts, row_spans):
                continue
            row = full_rows[idx_r]
            bad_rows.append({
                "row_idx": row.get("row_idx"),
                "id": _row_compact_id(row),
                "tc": row.get("ref_tc") or row.get("sup_tc") or row.get("start_tc") or "",
                "effective_zh": eff_zh[:90],
            })
        if bad_rows:
            gloss_mismatches.append({
                "term": disp,
                "norm_key": nk,
                "expected_glossary_zh": g_zh,
                "mismatched_rows": bad_rows[:20],
            })

    # 2. Infer consistent CJK canonical stems for high-frequency cross-film watch_terms (>= 3 standalone hits).
    # Mask longer compound terms first so surname-only keys (`Maximoff`) never inherit a full name
    # (`旺达·马克西莫夫` from `Wanda Maximoff`), and reject multi-part `A·B` stems for pure single-word keys.
    all_term_pairs: List[Tuple[str, str]] = [(nk, g["term"]) for nk, g in glossary_norm.items() if g.get("term")]
    watch_sorted = sorted(
        watch_terms,
        key=lambda w: (-len(_term_word_tokens(normalize_term_key(str(w.get("term") or "")))), -len(str(w.get("term") or ""))),
    )
    for w in watch_sorted:
        disp_w = str(w.get("term") or "").strip()
        nk_w = normalize_term_key(disp_w)
        if nk_w and disp_w:
            all_term_pairs.append((nk_w, disp_w))
    all_super_map = _build_super_term_map(all_term_pairs)

    for w in watch_sorted:
        disp = str(w.get("term") or "").strip()
        nk = normalize_term_key(disp)
        if not nk or disp in canonical or nk in glossary_norm:
            continue
        rx = _compile_term_regex(disp)
        super_rxs = all_super_map.get(nk, ())
        zhs = []
        for idx_r, rt in enumerate(ref_texts):
            eff_zh = eff_zhs[idx_r]
            if not rt or not eff_zh:
                continue
            masked = _mask_super_terms(rt, super_rxs)
            if _term_matches_in_text(disp, rx, masked):
                zhs.append(eff_zh)
        if len(zhs) >= 3:
            stem = _longest_common_cjk_sub(zhs, min_len=2)
            if stem and 2 <= len(stem) <= 10:
                if re.fullmatch(r"[A-Za-z]+", disp) and re.search(r"[\u4e00-\u9fff][·•・][\u4e00-\u9fff]", stem):
                    continue
                canonical[disp] = stem
    return canonical, gloss_mismatches
