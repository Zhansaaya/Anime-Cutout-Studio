"""Read-only video access: metadata, random-access frames, batched iteration.

* The source file is opened read-only and never modified.
* Frames are decoded on demand; only an LRU window lives in RAM (FrameCache).
* Metadata comes from ffprobe when available (exact fps, codec, audio, VFR),
  with OpenCV as a fallback.
* Frames are returned as BGR uint8 numpy arrays (OpenCV convention).
"""
from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from utils.cache_manager import FrameCache
from utils.ffmpeg_manager import FFmpegError, FFmpegManager

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".mts", ".gif")

# Seeking forward by up to this many frames is done by decoding sequentially,
# which is always frame-exact; larger jumps use the container seek.
_SEQUENTIAL_SEEK_WINDOW = 48


class VideoLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    codec: str
    pix_fmt: str
    has_audio: bool
    audio_codec: str
    is_vfr: bool
    file_size: int
    has_alpha: bool

    @property
    def resolution(self) -> str:
        return f"{self.width}×{self.height}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VideoInfo":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _parse_rate(s: str | None) -> float:
    if not s or s in ("0/0", "0"):
        return 0.0
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _open_capture(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise VideoLoadError(f"OpenCV не может открыть видео: {path}")
    return cap


def probe_video(path: str | Path, ffmpeg: FFmpegManager | None = None) -> VideoInfo:
    """Collect metadata. Raises VideoLoadError with a readable message."""
    p = Path(path)
    if not p.is_file():
        raise VideoLoadError(f"Файл не найден: {p}")
    if p.stat().st_size == 0:
        raise VideoLoadError("Файл пустой")

    meta: dict = {}
    if ffmpeg is not None and ffmpeg.ffprobe:
        try:
            meta = ffmpeg.probe(p)
        except FFmpegError as exc:
            log.warning("ffprobe: %s — пробую OpenCV", exc)

    vstream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"
                    and not s.get("disposition", {}).get("attached_pic")), None)
    astream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "audio"), None)

    # OpenCV is the decoder we will use, so its view of frame size is authoritative
    # (it applies rotation metadata automatically).
    cap = _open_capture(str(p))
    try:
        ok, first = cap.read()
        if not ok or first is None:
            raise VideoLoadError("Не удалось декодировать первый кадр (кодек не поддерживается или файл повреждён)")
        height, width = first.shape[:2]
        cv_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        cv_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    fps = 0.0
    is_vfr = False
    codec = pix_fmt = ""
    frame_count = 0
    duration = 0.0
    if vstream:
        r = _parse_rate(vstream.get("r_frame_rate"))
        avg = _parse_rate(vstream.get("avg_frame_rate"))
        fps = avg or r
        if r and avg and abs(r - avg) / max(r, avg) > 0.01:
            is_vfr = True
        codec = vstream.get("codec_name", "")
        pix_fmt = vstream.get("pix_fmt", "")
        try:
            frame_count = int(vstream.get("nb_frames") or 0)
        except ValueError:
            frame_count = 0
        duration = float(vstream.get("duration") or meta.get("format", {}).get("duration") or 0.0)
    if fps <= 0:
        fps = cv_fps if cv_fps > 0 else 25.0
    if frame_count <= 0:
        frame_count = cv_count if cv_count > 0 else int(round(duration * fps))
    if frame_count <= 0:
        raise VideoLoadError("Не удалось определить число кадров")
    if duration <= 0:
        duration = frame_count / fps

    alpha_fmts = ("yuva", "rgba", "bgra", "argb", "abgr", "ya8", "gbrap")
    return VideoInfo(
        path=str(p.resolve()),
        width=int(width), height=int(height),
        fps=float(fps), frame_count=int(frame_count), duration=float(duration),
        codec=codec or "?", pix_fmt=pix_fmt or "?",
        has_audio=astream is not None,
        audio_codec=(astream or {}).get("codec_name", ""),
        is_vfr=is_vfr,
        file_size=p.stat().st_size,
        has_alpha=any(pix_fmt.startswith(a) for a in alpha_fmts),
    )


class VideoLoader:
    """Frame-accurate reader. Thread-safe (one internal lock per instance).

    Use one loader per thread when decoding concurrently: a single
    VideoCapture cannot decode in parallel anyway.
    """

    def __init__(self, info: VideoInfo, cache: FrameCache | None = None) -> None:
        self.info = info
        self.cache = cache
        self._lock = threading.Lock()
        self._cap = _open_capture(info.path)
        self._next_idx = 0  # index of the frame the next cap.read() returns
        self._frame_count = info.frame_count

    # -- context manager -------------------------------------------------
    def __enter__(self) -> "VideoLoader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    @property
    def frame_count(self) -> int:
        """May shrink if the container over-reports frames (detected on read)."""
        return self._frame_count

    # -- random access ---------------------------------------------------
    def read_frame(self, index: int) -> np.ndarray:
        if not 0 <= index < self._frame_count:
            raise IndexError(f"Кадр {index} вне диапазона 0..{self._frame_count - 1}")
        if self.cache is not None:
            hit = self.cache.get(index)
            if hit is not None:
                return hit
        with self._lock:
            frame = self._read_locked(index)
        if self.cache is not None:
            self.cache.put(index, frame)
        return frame

    def _read_locked(self, index: int) -> np.ndarray:
        if self._cap is None:
            raise VideoLoadError("Видео закрыто")
        cap = self._cap
        delta = index - self._next_idx
        if delta < 0 or delta > _SEQUENTIAL_SEEK_WINDOW:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            self._next_idx = pos if pos >= 0 else index
            if self._next_idx > index:  # some backends land after the target
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._next_idx = 0
        while self._next_idx < index:  # exact: decode-and-drop up to the target
            if not cap.grab():
                return self._handle_eof(index)
            self._next_idx += 1
        ok, frame = cap.read()
        if not ok or frame is None:
            return self._handle_eof(index)
        self._next_idx = index + 1
        return frame

    def _handle_eof(self, index: int) -> np.ndarray:
        # Container reported more frames than can actually be decoded.
        real = max(1, min(self._frame_count, self._next_idx))
        if real < self._frame_count:
            log.warning("Фактически кадров %d (контейнер сообщил %d)", real, self._frame_count)
            self._frame_count = real
        raise IndexError(f"Кадр {index} не декодируется (конец потока)")

    # -- sequential access (processing pipeline) -------------------------
    def iter_frames(self, start: int = 0, end: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (index, frame) for [start, end). Does not fill the cache."""
        end = self._frame_count if end is None else min(end, self._frame_count)
        idx = start
        while idx < end:
            with self._lock:
                try:
                    frame = self._read_locked(idx)
                except IndexError:
                    return
            yield idx, frame
            idx += 1

    def iter_batches(self, batch_size: int, start: int = 0, end: int | None = None
                     ) -> Iterator[list[tuple[int, np.ndarray]]]:
        batch: list[tuple[int, np.ndarray]] = []
        for item in self.iter_frames(start, end):
            batch.append(item)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def timestamp(self, index: int) -> float:
        return index / self.info.fps if self.info.fps > 0 else 0.0


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    return f"{h:d}:{m:02d}:{s:06.3f}" if h else f"{m:02d}:{s:06.3f}"
