"""Lightweight preview data for the editor: frame thumbnails and audio waveforms.

* Thumbnails are small JPEGs (default 90 px high) cached on disk under
  temp/thumbs/<source id>/ and in a small in-memory LRU, so the filmstrip and
  the timeline never hold full frames.
* Waveform peaks are computed once per source by ffmpeg (mono, 2 kHz) and
  cached as .npy; memory ≈ 4 bytes per 1/100 s of audio.
"""
from __future__ import annotations

import hashlib
import logging
import subprocess
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from config.settings import TEMP_DIR
from core.video_loader import VideoInfo, VideoLoader
from utils.ffmpeg_manager import FFmpegManager

log = logging.getLogger(__name__)
_CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PEAKS_PER_SECOND = 100


def source_id(path: str) -> str:
    p = Path(path)
    try:
        st = p.stat()
        key = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        key = str(p)
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def make_thumbnail(frame_bgr: np.ndarray, height: int = 90) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    tw = max(1, int(round(w * height / h)))
    return cv2.resize(frame_bgr, (tw, height), interpolation=cv2.INTER_AREA)


class ThumbnailStore:
    """Thread-safe thumbnail cache for one source video."""

    def __init__(self, info: VideoInfo, height: int = 90, root: Path | None = None, memory_items: int = 600) -> None:
        self.info, self.height = info, height
        self.dir = (root or TEMP_DIR / "thumbs") / f"{source_id(info.path)}_{height}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._mem: OrderedDict[int, np.ndarray] = OrderedDict()
        self._max = memory_items
        self._lock = threading.Lock()
        self._loader: VideoLoader | None = None

    def _path(self, idx: int) -> Path:
        return self.dir / f"{idx:07d}.jpg"

    def cached(self, idx: int) -> np.ndarray | None:
        with self._lock:
            t = self._mem.get(idx)
            if t is not None:
                self._mem.move_to_end(idx)
                return t
        p = self._path(idx)
        if p.is_file():
            t = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            if t is not None:
                self._remember(idx, t)
                return t
        return None

    def _remember(self, idx: int, t: np.ndarray) -> None:
        with self._lock:
            self._mem[idx] = t
            self._mem.move_to_end(idx)
            while len(self._mem) > self._max:
                self._mem.popitem(last=False)

    def get(self, idx: int) -> np.ndarray | None:
        """Thumbnail of a source frame (decodes it if needed — call from a worker thread)."""
        idx = min(max(0, idx), self.info.frame_count - 1)
        t = self.cached(idx)
        if t is not None:
            return t
        if self._loader is None:
            self._loader = VideoLoader(self.info)
        try:
            frame = self._loader.read_frame(idx)
        except (IndexError, RuntimeError) as exc:
            log.debug("Миниатюра %d: %s", idx, exc)
            return None
        t = make_thumbnail(frame, self.height)
        ok, buf = cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            try:
                self._path(idx).write_bytes(buf.tobytes())
            except OSError:
                pass
        self._remember(idx, t)
        return t

    def close(self) -> None:
        if self._loader is not None:
            self._loader.close()
            self._loader = None


def waveform_peaks(path: str, ffmpeg: FFmpegManager, root: Path | None = None) -> np.ndarray | None:
    """Peak amplitude (0..1) for every 1/PEAKS_PER_SECOND s of the file's audio, or None if no audio."""
    cache = (root or TEMP_DIR / "waveforms") / f"{source_id(path)}.npy"
    if cache.is_file():
        try:
            return np.load(cache)
        except (OSError, ValueError):
            pass
    if not ffmpeg.ffmpeg:
        return None
    rate = 2000
    cmd = [ffmpeg.ffmpeg, "-hide_banner", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(rate),
           "-f", "s16le", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=600, creationflags=_CREATE_FLAGS, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("Волна звука не построена: %s", exc)
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    s = np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0
    step = rate // PEAKS_PER_SECOND
    n = len(s) // step
    if n == 0:
        return None
    peaks = np.abs(s[: n * step]).reshape(n, step).max(axis=1).astype(np.float32)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, peaks)
    except OSError:
        pass
    return peaks
