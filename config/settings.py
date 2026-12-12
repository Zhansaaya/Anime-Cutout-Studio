"""Application settings: a typed dataclass persisted as JSON.

Settings live in %APPDATA%/AnimeCutoutStudio/settings.json on Windows
(~/.config/AnimeCutoutStudio on other systems). A corrupt or partial file
never crashes the app: unknown keys are ignored, missing keys get defaults.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

log = logging.getLogger(__name__)

APP_NAME = "AnimeCutoutStudio"
APP_DISPLAY_NAME = "Anime Cutout Studio"
APP_VERSION = "1.1.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
TEMP_DIR = PROJECT_ROOT / "temp"


def user_config_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / APP_NAME


@dataclass
class AppSettings:
    # Hardware / processing
    device: str = "auto"                 # auto | cuda | cpu
    processing_max_side: int = 1024      # long side used for AI processing (0 = original)
    batch_size: int = 8                  # frames per processing batch
    frame_cache_mb: int = 512            # RAM budget for decoded preview frames

    # Preview
    preview_mode: str = "original"       # original | checker | background
    background_color: str = "#00b140"    # custom preview background
    background_image: str = ""

    # Analysis / quality (stage 3)
    scene_cut_threshold: float = 0.45    # 0..1, histogram distance that counts as a cut
    detail_mode: bool = True             # second, zoomed network pass per character
    refine_cleanup: bool = True          # remove crumbs, fill tiny holes
    refine_temporal: bool = True         # flicker suppression with optical flow
    refine_edges: bool = True            # guided-filter edge alignment + crisp edges
    character_mode: str = "all"          # all | auto | select
    refine_details: bool = True          # keep eyes / mouth / interior details (stage 4)
    preview_decontaminate: bool = True   # show colour-cleaned edges in the preview

    # Manual correction (stage 5)
    brush_size: int = 30
    brush_hardness: int = 70

    # Export (stage 6)
    export_format: str = "webm"
    export_quality: str = "high"
    export_audio: bool = True
    export_decontaminate: bool = True
    export_dir: str = ""

    # Paths
    ffmpeg_path: str = ""                # empty = auto-detect
    last_open_dir: str = ""
    recent_files: list[str] = field(default_factory=list)

    @classmethod
    def path(cls) -> Path:
        return user_config_dir() / "settings.json"

    @classmethod
    def load(cls) -> "AppSettings":
        p = cls.path()
        if not p.exists():
            return cls()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Не удалось прочитать настройки %s: %s — используются значения по умолчанию", p, exc)
            return cls()
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        try:
            s = cls(**clean)
        except TypeError as exc:
            log.warning("Некорректные настройки: %s", exc)
            return cls()
        s.validate()
        return s

    def validate(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            self.device = "auto"
        if self.character_mode not in ("all", "auto", "select"):
            self.character_mode = "all"
        self.brush_size = min(max(2, int(self.brush_size)), 300)
        self.brush_hardness = min(max(0, int(self.brush_hardness)), 95)
        if self.export_format not in ("webm", "mov", "png", "mask_png", "mask_mp4"):
            self.export_format = "webm"
        if self.export_quality not in ("high", "medium", "small"):
            self.export_quality = "high"
        for name in ("detail_mode", "refine_cleanup", "refine_temporal", "refine_edges", "refine_details",
                     "preview_decontaminate", "export_audio", "export_decontaminate"):
            setattr(self, name, bool(getattr(self, name)))
        if self.preview_mode not in ("original", "checker", "background"):
            self.preview_mode = "original"
        self.processing_max_side = max(0, int(self.processing_max_side))
        self.batch_size = min(max(1, int(self.batch_size)), 256)
        self.frame_cache_mb = min(max(64, int(self.frame_cache_mb)), 16384)
        self.scene_cut_threshold = float(min(max(self.scene_cut_threshold, 0.05), 0.95))
        self.recent_files = [str(x) for x in self.recent_files][:10]

    def save(self) -> None:
        p = self.path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, p)
        except OSError as exc:
            log.error("Не удалось сохранить настройки: %s", exc)

    def add_recent(self, path: str) -> None:
        path = str(path)
        self.recent_files = [path] + [p for p in self.recent_files if p != path]
        self.recent_files = self.recent_files[:10]
