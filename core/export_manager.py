"""Export with transparency.

Formats
  webm      WebM, VP9 with alpha (libvpx-vp9, yuva420p) + Opus audio
  mov       QuickTime, ProRes 4444 with alpha (prores_ks, yuva444p10le) + PCM audio
  png       PNG sequence, RGBA 8-bit (+ audio.wav next to it)
  mask_png  alpha mask only, 8-bit grey PNG sequence
  mask_mp4  alpha mask only, grey H.264 video (a matte for editors; no transparency needed)

Frames are streamed to ffmpeg one by one (raw RGBA on stdin), so memory use
does not depend on the video length. The source file is only read.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.alpha_matting import to_rgba
from core.mask_store import MaskSet
from core.video_loader import VideoInfo, VideoLoader
from utils.ffmpeg_manager import FFmpegManager

log = logging.getLogger(__name__)
_CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

FORMATS = {
    "webm": ("WebM VP9 с прозрачностью", ".webm"),
    "mov": ("MOV ProRes 4444 с прозрачностью", ".mov"),
    "png": ("PNG-последовательность (RGBA)", ""),
    "mask_png": ("Только маска — PNG-последовательность", ""),
    "mask_mp4": ("Только маска — ч/б видео MP4", ".mp4"),
}
QUALITY_CRF = {"high": 15, "medium": 24, "small": 34}       # VP9 CRF (lower = better)
QUALITY_CRF_H264 = {"high": 12, "medium": 18, "small": 24}


class ExportError(RuntimeError):
    pass


@dataclass
class ExportOptions:
    fmt: str
    path: Path                     # file for video formats, folder for sequences
    start: int = 0
    end: int | None = None         # exclusive
    fps: float | None = None       # None = source fps
    quality: str = "high"          # high | medium | small
    audio: bool = True
    decontaminate: bool = True
    missing_as_transparent: bool = False


@dataclass
class ExportResult:
    path: Path
    frames: int
    seconds: float
    audio: bool
    notes: list[str]


def _check_encoders(ff: FFmpegManager, fmt: str) -> None:
    need = {"webm": "libvpx-vp9", "mov": "prores_ks", "mask_mp4": "libx264"}.get(fmt)
    if fmt in ("webm", "mov", "mask_mp4") and not ff.ffmpeg:
        raise ExportError("ffmpeg не найден. Установите его: winget install Gyan.FFmpeg")
    if need and not ff.has_encoder(need):
        raise ExportError(f"В установленном ffmpeg нет кодировщика {need}. "
                          "Установите полную сборку: winget install Gyan.FFmpeg")


def _audio_args(info: VideoInfo, opts: ExportOptions, n_frames: int, codec: list[str]) -> tuple[list, list]:
    if not (opts.audio and info.has_audio):
        return [], ["-an"]
    t0 = opts.start / info.fps
    dur = n_frames / info.fps
    return (["-ss", f"{t0:.6f}", "-t", f"{dur:.6f}", "-i", info.path],
            ["-map", "0:v:0", "-map", "1:a:0?", *codec, "-shortest"])


class Exporter:
    def __init__(self, info: VideoInfo, masks: MaskSet, ffmpeg: FFmpegManager) -> None:
        self.info, self.masks, self.ff = info, masks, ffmpeg

    def missing_frames(self, start: int, end: int) -> list[int]:
        done = self.masks.raw.done_indices() | self.masks.edits.done_indices()
        return [i for i in range(start, end) if i not in done]

    def _alpha(self, idx: int, shape, opts: ExportOptions) -> np.ndarray:
        a = self.masks.display_alpha(idx)
        if a is None:
            if not opts.missing_as_transparent:
                raise ExportError(f"Для кадра {idx} нет маски. Обработайте видео или разрешите "
                                  "экспорт необработанных кадров как прозрачных.")
            a = np.zeros(shape, np.float32)
        return a

    def run(self, opts: ExportOptions, on_progress: Callable[[int, int], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> ExportResult:
        info = self.info
        if opts.fmt not in FORMATS:
            raise ExportError(f"Неизвестный формат: {opts.fmt}")
        start = max(0, opts.start)
        end = info.frame_count if opts.end is None else min(opts.end, info.frame_count)
        if end <= start:
            raise ExportError("Пустой диапазон кадров")
        out = Path(opts.path)
        if out.resolve() == Path(info.path).resolve():
            raise ExportError("Нельзя записывать результат поверх исходного видео")
        _check_encoders(self.ff, opts.fmt)
        if not opts.missing_as_transparent:
            miss = self.missing_frames(start, end)
            if miss:
                raise ExportError(f"У {len(miss)} кадров нет маски (первый: {miss[0]}). Обработайте видео "
                                  "или разрешите экспорт необработанных кадров как прозрачных.")
        t0 = time.monotonic()
        if opts.fmt in ("png", "mask_png"):
            res = self._run_sequence(opts, start, end, on_progress, should_stop)
        else:
            res = self._run_ffmpeg(opts, start, end, on_progress, should_stop)
        res.seconds = time.monotonic() - t0
        log.info("Экспорт %s: %d кадров за %.1f с → %s", opts.fmt, res.frames, res.seconds, res.path)
        return res

    # -- image sequences ------------------------------------------------------------
    def _frame_plan(self, opts: ExportOptions, start: int, end: int) -> list[int]:
        """Source frame index for every output frame (handles a different output FPS)."""
        src_fps = self.info.fps
        out_fps = opts.fps or src_fps
        if abs(out_fps - src_fps) < 1e-3:
            return list(range(start, end))
        n_out = max(1, int(round((end - start) * out_fps / src_fps)))
        return [min(end - 1, start + int(k * src_fps / out_fps)) for k in range(n_out)]

    def _run_sequence(self, opts, start, end, on_progress, should_stop) -> ExportResult:
        folder = Path(opts.path)
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.glob("frame_*.png")) or any(folder.glob("mask_*.png")):
            raise ExportError(f"В папке {folder} уже есть кадры. Выберите пустую папку.")
        plan = self._frame_plan(opts, start, end)
        prefix = "mask" if opts.fmt == "mask_png" else "frame"
        notes: list[str] = []
        written = 0
        with VideoLoader(self.info) as loader:
            cur_idx, cur_frame = -1, None
            frames = loader.iter_frames(start, end)
            for k, src in enumerate(plan):
                if should_stop and should_stop():
                    notes.append("Экспорт остановлен пользователем")
                    break
                while cur_idx < src:
                    try:
                        cur_idx, cur_frame = next(frames)
                    except StopIteration:
                        break
                a = self._alpha(src, cur_frame.shape[:2], opts)
                if opts.fmt == "mask_png":
                    img = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
                else:
                    img = cv2.cvtColor(to_rgba(cur_frame, a, opts.decontaminate), cv2.COLOR_RGBA2BGRA)
                ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not ok:
                    raise ExportError(f"Не удалось закодировать кадр {src}")
                (folder / f"{prefix}_{k + 1:06d}.png").write_bytes(buf.tobytes())
                written += 1
                if on_progress:
                    on_progress(k + 1, len(plan))
        has_audio = False
        if opts.fmt == "png" and opts.audio and self.info.has_audio and written and self.ff.ffmpeg:
            dur = len(plan) / (opts.fps or self.info.fps)
            cmd = [self.ff.ffmpeg, "-hide_banner", "-v", "error", "-y", "-ss", f"{start / self.info.fps:.6f}",
                   "-t", f"{dur:.6f}", "-i", self.info.path, "-vn", "-c:a", "pcm_s16le", str(folder / "audio.wav")]
            r = subprocess.run(cmd, capture_output=True, creationflags=_CREATE_FLAGS, check=False)
            has_audio = r.returncode == 0
            if not has_audio:
                notes.append("Звук не сохранён: " + r.stderr.decode("utf-8", "replace")[-300:])
        return ExportResult(folder, written, 0.0, has_audio, notes)

    # -- video files ------------------------------------------------------------------
    def _run_ffmpeg(self, opts, start, end, on_progress, should_stop) -> ExportResult:
        info = self.info
        out = Path(opts.path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = end - start
        w, h = info.width, info.height
        mask_only = opts.fmt == "mask_mp4"
        in_args = ["-f", "rawvideo", "-pix_fmt", "gray" if mask_only else "rgba", "-s", f"{w}x{h}",
                   "-r", f"{info.fps:.6f}", "-i", "-"]
        vf = []
        if opts.fps and abs(opts.fps - info.fps) > 1e-3:
            vf = ["-vf", f"fps={opts.fps:.6f}"]
        if opts.fmt == "webm":
            a_in, a_out = _audio_args(info, opts, n, ["-c:a", "libopus", "-b:a", "160k"])
            v = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0",
                 "-crf", str(QUALITY_CRF.get(opts.quality, 15)), "-row-mt", "1", "-deadline", "good",
                 "-cpu-used", "2", "-auto-alt-ref", "0", "-metadata:s:v:0", "alpha_mode=1"]
        elif opts.fmt == "mov":
            a_in, a_out = _audio_args(info, opts, n, ["-c:a", "pcm_s16le"])
            v = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                 "-alpha_bits", "16", "-vendor", "apl0"]
        else:   # mask_mp4
            a_in, a_out = [], ["-an"]
            v = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(QUALITY_CRF_H264.get(opts.quality, 12))]
        if not a_out or a_out == ["-an"]:
            maps = ["-map", "0:v:0"]
        else:
            maps = []
        cmd = [self.ff.ffmpeg, "-hide_banner", "-v", "error", "-y", *in_args, *a_in, *maps, *vf, *v, *a_out,
               str(out)]
        log.info("ffmpeg: %s", " ".join(cmd))
        err_log = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_log,
                                creationflags=_CREATE_FLAGS)
        written = 0
        cancelled = False
        try:
            with VideoLoader(info) as loader:
                for idx, frame in loader.iter_frames(start, end):
                    if should_stop and should_stop():
                        cancelled = True
                        break
                    a = self._alpha(idx, frame.shape[:2], opts)
                    if mask_only:
                        data = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
                    else:
                        data = to_rgba(frame, a, opts.decontaminate)
                    try:
                        proc.stdin.write(data.tobytes())
                    except (BrokenPipeError, OSError):
                        break                       # ffmpeg died — the reason is in its log below
                    written += 1
                    if on_progress:
                        on_progress(written, n)
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            if cancelled:
                proc.kill()
            code = proc.wait()
            err_log.seek(0)
            err = err_log.read().decode("utf-8", "replace").strip()
            err_log.close()
        if cancelled:
            try:
                os.remove(out)
            except OSError:
                pass
            raise ExportError("Экспорт остановлен, незавершённый файл удалён")
        if code != 0:
            raise ExportError(f"ffmpeg завершился с ошибкой ({code}):\n{err[-1500:]}")
        notes = []
        if opts.audio and info.has_audio and opts.fmt in ("webm", "mov"):
            notes.append("Звук сохранён и синхронизирован с видео")
        return ExportResult(out, written, 0.0, bool(opts.audio and info.has_audio and opts.fmt != "mask_mp4"),
                            notes)


def verify_alpha(path: Path, ff: FFmpegManager, frame_index: int = 0) -> np.ndarray | None:
    """Decode one frame of an exported video back to RGBA (for self-checks).
    VP9 alpha needs the libvpx decoder: the built-in vp9 decoder drops it."""
    path = Path(path)
    pre = ["-c:v", "libvpx-vp9"] if path.suffix.lower() == ".webm" else []
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "f.png"
        cmd = [ff.ffmpeg, "-hide_banner", "-v", "error", "-y", *pre, "-i", str(path),
               "-vf", f"select=eq(n\\,{frame_index})", "-frames:v", "1", "-pix_fmt", "rgba", str(png)]
        r = subprocess.run(cmd, capture_output=True, creationflags=_CREATE_FLAGS, check=False)
        if r.returncode != 0 or not png.exists():
            return None
        img = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_UNCHANGED)
        return img      # BGRA
