"""Locating and calling FFmpeg / FFprobe.

Search order: path from settings → ./bin next to the app → PATH.
Used for accurate video metadata (stage 1) and alpha export (stage 6).
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from config.settings import PROJECT_ROOT

log = logging.getLogger(__name__)

_EXE = ".exe" if sys.platform.startswith("win") else ""
# Hide console windows spawned from the GUI on Windows.
_CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FFmpegError(RuntimeError):
    pass


def _candidate_dirs(custom: str) -> list[Path]:
    dirs: list[Path] = []
    if custom:
        p = Path(custom)
        dirs.append(p.parent if p.is_file() else p)
    dirs.append(PROJECT_ROOT / "bin")
    return dirs


def _find(tool: str, custom: str) -> str | None:
    for d in _candidate_dirs(custom):
        exe = d / f"{tool}{_EXE}"
        if exe.is_file():
            return str(exe)
    return shutil.which(tool)


class FFmpegManager:
    def __init__(self, custom_path: str = "") -> None:
        self.ffmpeg = _find("ffmpeg", custom_path)
        self.ffprobe = _find("ffprobe", custom_path)
        self._encoders: set[str] | None = None
        if not self.ffmpeg:
            log.warning("ffmpeg не найден (PATH / bin / настройки)")
        if not self.ffprobe:
            log.warning("ffprobe не найден — метаданные будут читаться через OpenCV")

    @property
    def available(self) -> bool:
        return bool(self.ffmpeg and self.ffprobe)

    def _run(self, args: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                args, capture_output=True, timeout=timeout, check=False,
                creationflags=_CREATE_FLAGS,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FFmpegError(f"Не удалось выполнить {Path(args[0]).name}: {exc}") from exc

    def version(self) -> str | None:
        if not self.ffmpeg:
            return None
        res = self._run([self.ffmpeg, "-hide_banner", "-version"], timeout=10)
        first = res.stdout.decode("utf-8", "replace").splitlines()
        return first[0].strip() if first else None

    def probe(self, path: str | Path) -> dict:
        """Return ffprobe JSON (format + streams). Raises FFmpegError."""
        if not self.ffprobe:
            raise FFmpegError("ffprobe не найден")
        res = self._run([
            self.ffprobe, "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ])
        if res.returncode != 0:
            msg = res.stderr.decode("utf-8", "replace").strip()
            raise FFmpegError(f"ffprobe не смог прочитать файл: {msg or 'код ' + str(res.returncode)}")
        try:
            return json.loads(res.stdout.decode("utf-8", "replace"))
        except json.JSONDecodeError as exc:
            raise FFmpegError(f"Некорректный ответ ffprobe: {exc}") from exc

    def encoders(self) -> set[str]:
        if self._encoders is None:
            names: set[str] = set()
            if self.ffmpeg:
                res = self._run([self.ffmpeg, "-hide_banner", "-encoders"], timeout=15)
                for line in res.stdout.decode("utf-8", "replace").splitlines():
                    parts = line.split()
                    # lines look like: " V....D libvpx-vp9   libvpx VP9 ..."
                    if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
                        names.add(parts[1])
            self._encoders = names
        return self._encoders

    def has_encoder(self, name: str) -> bool:
        return name in self.encoders()

    def alpha_export_support(self) -> dict[str, bool]:
        """Which alpha-capable encoders this ffmpeg build has (needed at stage 6)."""
        return {
            "WebM VP9 (libvpx-vp9)": self.has_encoder("libvpx-vp9"),
            "MOV ProRes 4444 (prores_ks)": self.has_encoder("prores_ks"),
            "PNG (png)": self.has_encoder("png"),
        }


@lru_cache(maxsize=4)
def get_ffmpeg(custom_path: str = "") -> FFmpegManager:
    return FFmpegManager(custom_path)
