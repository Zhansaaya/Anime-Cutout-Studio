"""Rendering / export of an edited timeline.

Video: frames are read in timeline order (one decoder per source, sequential
reads), optionally cut out with the existing background-removal masks
(MaskSet of that source — the same masks, models and refinement as the
cut-out module), scaled/letterboxed to the output size and streamed to ffmpeg
as raw frames. Memory use does not depend on the video length.

Audio: built by ffmpeg from the source files with atrim per segment (exact
segment times) + concat, so every kept frame keeps its own sound. Sources
without audio contribute silence of the right length. Volume, mute, removal,
an external audio file (mix or replace) are applied in the same filter graph.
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

from core.alpha_matting import decontaminate
from core.compositing import hex_to_bgr
from core.edit_timeline import Timeline
from core.mask_store import MaskSet
from core.video_loader import VideoLoader, probe_video
from utils.ffmpeg_manager import FFmpegManager

log = logging.getLogger(__name__)
_CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

FORMATS = {
    "mp4_h264": ("MP4 (H.264)", ".mp4"),
    "mp4_h265": ("MP4 (H.265 / HEVC)", ".mp4"),
    "mov": ("MOV (H.264; с прозрачностью — ProRes 4444)", ".mov"),
    "webm": ("WebM (VP9, поддерживает прозрачность)", ".webm"),
}
RESOLUTIONS = {"original": None, "1080": 1080, "720": 720, "480": 480}
CRF = {
    "mp4_h264": {"high": 18, "medium": 23, "small": 28},
    "mp4_h265": {"high": 20, "medium": 26, "small": 31},
    "mov": {"high": 18, "medium": 23, "small": 28},
    "webm": {"high": 18, "medium": 28, "small": 36},
}
ALPHA_FORMATS = ("webm", "mov")
SAMPLE_RATE = 48000

MaskProvider = Callable[[str], "MaskSet | None"]


class RenderError(RuntimeError):
    pass


@dataclass
class RenderResult:
    path: Path
    frames: int
    seconds: float
    has_audio: bool
    transparent: bool


def output_size(tl: Timeline, resolution: str) -> tuple[int, int]:
    w, h = tl.base_size
    target = RESOLUTIONS.get(resolution)
    if target and target < h:
        w = int(round(w * target / h / 2)) * 2          # nearest even width keeps the aspect ratio
        h = target
    return max(2, w - (w % 2)), max(2, h - (h % 2))      # most encoders need even sizes


def fit_frame(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale keeping the aspect ratio and centre on a black (or transparent) canvas."""
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    small = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.zeros((h, w, img.shape[2]), img.dtype)
    y, x = (h - nh) // 2, (w - nw) // 2
    canvas[y:y + nh, x:x + nw] = small
    return canvas


class TimelineRenderer:
    def __init__(self, tl: Timeline, ffmpeg: FFmpegManager, masks_for: MaskProvider | None = None) -> None:
        self.tl, self.ff, self.masks_for = tl, ffmpeg, masks_for
        self._bg_image_cache: dict[tuple, np.ndarray] = {}

    # -- checks ------------------------------------------------------------------------
    def transparent(self) -> bool:
        b = self.tl.background
        return b.enabled and b.mode == "transparent"

    def missing_masks(self) -> dict[str, list[int]]:
        """Source frames used by the timeline that have no cut-out mask yet."""
        out: dict[str, list[int]] = {}
        if not self.tl.background.enabled:
            return out
        for seg in self.tl.segments:
            ms = self.masks_for(seg.source) if self.masks_for else None
            have = (ms.raw.done_indices() | ms.edits.done_indices()) if ms else set()
            miss = [i for i in range(seg.start, seg.end) if i not in have]
            if miss:
                out.setdefault(seg.source, []).extend(miss)
        return out

    # -- frames ----------------------------------------------------------------------------
    def _background(self, w: int, h: int) -> np.ndarray:
        b = self.tl.background
        if b.mode == "image" and b.image:
            key = (b.image, w, h)
            if key not in self._bg_image_cache:
                img = cv2.imdecode(np.fromfile(b.image, np.uint8), cv2.IMREAD_COLOR) \
                    if Path(b.image).is_file() else None
                if img is None:
                    raise RenderError(f"Не удалось открыть фоновое изображение: {b.image}")
                ih, iw = img.shape[:2]                     # "cover": fill, crop the overflow
                s = max(w / iw, h / ih)
                img = cv2.resize(img, (int(np.ceil(iw * s)), int(np.ceil(ih * s))), interpolation=cv2.INTER_AREA)
                y, x = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
                self._bg_image_cache[key] = img[y:y + h, x:x + w].copy()
            return self._bg_image_cache[key]
        bg = np.empty((h, w, 3), np.uint8)
        bg[:] = hex_to_bgr(b.color)
        return bg

    def compose(self, frame: np.ndarray, src: str, src_idx: int, w: int, h: int,
                allow_missing: bool = True) -> np.ndarray:
        """One output frame: BGR, or BGRA when exporting with transparency."""
        b = self.tl.background
        if not b.enabled:
            return fit_frame(frame, w, h)
        ms = self.masks_for(src) if self.masks_for else None
        alpha = ms.display_alpha(src_idx) if ms else None
        if alpha is None:
            if not allow_missing:
                raise RenderError(f"Нет маски для кадра {src_idx} видео {Path(src).name}")
            alpha = np.ones(frame.shape[:2], np.float32)      # preview: show the frame as is
        clean = decontaminate(frame, alpha)
        if b.mode == "transparent":
            bgra = cv2.cvtColor(clean, cv2.COLOR_BGR2BGRA)
            bgra[..., 3] = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
            return fit_frame(bgra, w, h)
        fitted = fit_frame(clean, w, h)
        a = fit_frame(alpha[..., None], w, h)[..., 0] if fitted.shape[:2] != alpha.shape else alpha
        bg = self._background(w, h)
        out = fitted.astype(np.float32) * a[..., None] + bg.astype(np.float32) * (1 - a[..., None])
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def iter_frames(self, w: int, h: int, should_stop=None, allow_missing: bool = False):
        """Yield (timeline index, output frame) for the whole timeline."""
        tl = self.tl
        loaders: dict[str, VideoLoader] = {}
        t = 0
        try:
            for seg in tl.segments:
                src = tl.sources[seg.source]
                if seg.source not in loaders:
                    loaders[seg.source] = VideoLoader(probe_video(seg.source, self.ff))
                vl = loaders[seg.source]
                n = tl.tl_length(seg)
                same = abs(src.fps - tl.fps) < 1e-3
                last_frame, last_idx = None, -1
                for k in range(n):
                    if should_stop and should_stop():
                        return
                    idx = min(seg.end - 1, seg.start + (k if same else int(k * src.fps / tl.fps)))
                    if idx != last_idx:
                        try:
                            last_frame = vl.read_frame(idx)
                        except IndexError:                      # source shorter than reported
                            if last_frame is None:
                                raise RenderError(f"Не удалось прочитать кадр {idx} из {Path(seg.source).name}") from None
                        last_idx = idx
                    yield t, self.compose(last_frame, seg.source, idx, w, h, allow_missing)
                    t += 1
        finally:
            for vl in loaders.values():
                vl.close()

    # -- audio graph ---------------------------------------------------------------------------
    def _audio_graph(self, first_input: int) -> tuple[list[str], str | None, list[str]]:
        """Returns (extra ffmpeg inputs, final audio label or None, filter lines)."""
        tl, a = self.tl, self.tl.audio
        total = tl.duration
        if a.remove and not (a.external_path and a.external_mode in ("mix", "replace")):
            return [], None, []
        inputs: list[str] = []
        index: dict[str, int] = {}
        uses: dict[str, int] = {}
        for seg in tl.segments:
            if tl.sources[seg.source].has_audio:
                uses[seg.source] = uses.get(seg.source, 0) + 1
                if seg.source not in index:
                    index[seg.source] = first_input + len(inputs) // 2
                    inputs += ["-i", seg.source]
        lines: list[str] = []
        fmt = f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
        split_labels: dict[str, list[str]] = {}
        for src, n in uses.items():
            if n > 1:
                labels = [f"s{index[src]}_{k}" for k in range(n)]
                lines.append(f"[{index[src]}:a:0]asplit={n}" + "".join(f"[{x}]" for x in labels))
                split_labels[src] = labels
        orig = None
        use_original = not a.remove and not (a.external_path and a.external_mode == "replace")
        if use_original:
            seg_labels = []
            for k, seg in enumerate(tl.segments):
                d = tl.tl_length(seg) / tl.fps
                src = tl.sources[seg.source]
                if src.has_audio:
                    lbl = split_labels[seg.source].pop(0) if seg.source in split_labels \
                        else f"{index[seg.source]}:a:0"
                    t0, t1 = seg.start / src.fps, seg.end / src.fps
                    lines.append(f"[{lbl}]atrim=start={t0:.6f}:end={t1:.6f},asetpts=PTS-STARTPTS,{fmt},"
                                 f"apad,atrim=duration={d:.6f}[a{k}]")
                else:
                    lines.append(f"anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=duration={d:.6f}[a{k}]")
                seg_labels.append(f"[a{k}]")
            vol = 0.0 if a.mute else max(0.0, a.volume)
            lines.append("".join(seg_labels) + f"concat=n={len(seg_labels)}:v=0:a=1,volume={vol:.3f}[aorig]")
            orig = "aorig"
        ext = None
        if a.external_path:
            if not Path(a.external_path).is_file():
                raise RenderError(f"Внешний аудиофайл не найден: {a.external_path}")
            ei = first_input + len(inputs) // 2
            inputs += ["-i", a.external_path]
            off = a.external_offset
            pre = f"adelay={int(off * 1000)}:all=1," if off > 0 else (f"atrim=start={-off:.6f},asetpts=PTS-STARTPTS,"
                                                                     if off < 0 else "")
            lines.append(f"[{ei}:a:0]{fmt},{pre}volume={max(0.0, a.external_volume):.3f},apad,"
                         f"atrim=duration={total:.6f}[aext]")
            ext = "aext"
        if orig and ext:
            lines.append("[aorig][aext]amix=inputs=2:duration=first:normalize=0[aout]")
            return inputs, "aout", lines
        return inputs, orig or ext, lines

    # -- export ----------------------------------------------------------------------------------
    def render(self, out_path: Path, on_progress: Callable[[int, int], None] | None = None,
               should_stop: Callable[[], bool] | None = None, allow_missing_masks: bool = False) -> RenderResult:
        tl, ex = self.tl, self.tl.export
        if not tl.segments:
            raise RenderError("Монтажный лист пуст")
        if not self.ff.ffmpeg:
            raise RenderError("ffmpeg не найден. Установите его: winget install Gyan.FFmpeg")
        fmt = ex.format
        if fmt not in FORMATS:
            raise RenderError(f"Неизвестный формат: {fmt}")
        out = Path(out_path)
        if out.suffix.lower() != FORMATS[fmt][1]:
            out = out.with_suffix(FORMATS[fmt][1])
        for src in tl.sources:
            if out.resolve() == Path(src).resolve():
                raise RenderError("Нельзя записывать результат поверх исходного видео")
        transparent = self.transparent()
        if transparent and fmt not in ALPHA_FORMATS:
            raise RenderError("Прозрачный фон поддерживают только WebM и MOV. Выберите один из них "
                              "или фон цветом/картинкой.")
        enc = {"mp4_h264": "libx264", "mp4_h265": "libx265", "webm": "libvpx-vp9",
               "mov": "prores_ks" if transparent else "libx264"}[fmt]
        if not self.ff.has_encoder(enc):
            raise RenderError(f"В установленном ffmpeg нет кодировщика {enc}. "
                              "Установите полную сборку: winget install Gyan.FFmpeg")
        if tl.background.enabled and not allow_missing_masks:
            miss = self.missing_masks()
            if miss:
                n = sum(len(v) for v in miss.values())
                raise RenderError(f"Для {n} кадров ещё нет масок удаления фона. Нажмите «Удалить фон» "
                                  "в редакторе (обработает только нужные кадры) и повторите экспорт.")
        w, h = output_size(tl, ex.resolution)
        n_frames = tl.total_frames
        pix_in = "bgra" if transparent else "bgr24"
        cmd = [self.ff.ffmpeg, "-hide_banner", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{w}x{h}", "-r", f"{tl.fps:.6f}", "-i", "-"]
        a_inputs, a_label, a_lines = self._audio_graph(first_input=1)
        cmd += a_inputs
        vf = []
        if ex.fps and abs(ex.fps - tl.fps) > 1e-3:
            vf.append(f"fps={ex.fps:.6f}")
        graph = list(a_lines)
        if vf:
            graph.append(f"[0:v]{','.join(vf)}[vout]")
            vmap = "[vout]"
        else:
            vmap = "0:v"
        if graph:
            cmd += ["-filter_complex", ";".join(graph)]
        cmd += ["-map", vmap]
        if a_label:
            cmd += ["-map", f"[{a_label}]"]
        crf = CRF[fmt][ex.quality if ex.quality in CRF[fmt] else "high"]
        br = ["-b:v", f"{ex.video_bitrate_kbps}k"] if ex.video_bitrate_kbps > 0 else []
        abr = f"{max(32, ex.audio_bitrate_kbps)}k"
        if fmt == "mp4_h264" or (fmt == "mov" and not transparent):
            cmd += ["-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p"]
            cmd += br if br else ["-crf", str(crf)]
            cmd += ["-c:a", "aac", "-b:a", abr]
        elif fmt == "mp4_h265":
            cmd += ["-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv420p", "-tag:v", "hvc1",
                    "-x265-params", "log-level=error"]
            cmd += br if br else ["-crf", str(crf)]
            cmd += ["-c:a", "aac", "-b:a", abr]
        elif fmt == "webm":
            cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p" if transparent else "yuv420p",
                    "-row-mt", "1", "-deadline", "good", "-cpu-used", "2"]
            cmd += br if br else ["-b:v", "0", "-crf", str(crf)]
            if transparent:
                cmd += ["-auto-alt-ref", "0", "-metadata:s:v:0", "alpha_mode=1"]
            cmd += ["-c:a", "libopus", "-b:a", abr]
        else:   # mov + transparency
            cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                    "-alpha_bits", "16", "-vendor", "apl0", "-c:a", "pcm_s16le"]
        if fmt.startswith("mp4"):
            cmd += ["-movflags", "+faststart"]
        if not a_label:
            cmd += ["-an"]
        cmd += ["-t", f"{tl.duration:.6f}", str(out)]
        log.info("Экспорт монтажа: %s", " ".join(cmd))
        out.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        err = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err,
                                creationflags=_CREATE_FLAGS)
        written, cancelled = 0, False
        try:
            for _t, frame in self.iter_frames(w, h, should_stop, allow_missing_masks):
                try:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                except (BrokenPipeError, OSError):
                    break
                written += 1
                if on_progress and (written % 3 == 0 or written == n_frames):
                    on_progress(written, n_frames)
            cancelled = bool(should_stop and should_stop())
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            if cancelled:
                proc.kill()
            code = proc.wait()
            err.seek(0)
            msg = err.read().decode("utf-8", "replace").strip()
            err.close()
        if cancelled:
            try:
                os.remove(out)
            except OSError:
                pass
            raise RenderError("Экспорт отменён, незавершённый файл удалён")
        if code != 0:
            try:
                os.remove(out)
            except OSError:
                pass
            raise RenderError(f"ffmpeg завершился с ошибкой ({code}):\n{msg[-1500:]}")
        return RenderResult(out, written, time.monotonic() - t0, a_label is not None, transparent)


def extract_audio(source: str, out_path: Path, ffmpeg: FFmpegManager, start: float = 0.0,
                  duration: float | None = None) -> Path:
    """Save the audio of a video (or of a part of it) to WAV / MP3 / M4A by the file extension."""
    out = Path(out_path)
    if out.resolve() == Path(source).resolve():
        raise RenderError("Нельзя перезаписать исходный файл")
    codec = {".wav": ["-c:a", "pcm_s16le"], ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
             ".m4a": ["-c:a", "aac", "-b:a", "192k"]}.get(out.suffix.lower())
    if codec is None:
        raise RenderError("Поддерживаются .wav, .mp3 и .m4a")
    cmd = [ffmpeg.ffmpeg, "-hide_banner", "-v", "error", "-y"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    if duration:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-i", source, "-vn", *codec, str(out)]
    r = subprocess.run(cmd, capture_output=True, creationflags=_CREATE_FLAGS, check=False)
    if r.returncode != 0:
        raise RenderError("Не удалось извлечь звук: " + r.stderr.decode("utf-8", "replace")[-500:])
    return out


def render_timeline_audio(tl: Timeline, out_path: Path, ffmpeg: FFmpegManager) -> Path:
    """Audio of the edited timeline (with cuts, volume, external audio) to WAV."""
    r = TimelineRenderer(tl, ffmpeg)
    inputs, label, lines = r._audio_graph(first_input=0)
    if not label:
        raise RenderError("В монтаже нет звука")
    out = Path(out_path)
    cmd = [ffmpeg.ffmpeg, "-hide_banner", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(lines),
           "-map", f"[{label}]", "-c:a", "pcm_s16le", "-t", f"{tl.duration:.6f}", str(out)]
    p = subprocess.run(cmd, capture_output=True, creationflags=_CREATE_FLAGS, check=False)
    if p.returncode != 0:
        raise RenderError("Не удалось собрать звук: " + p.stderr.decode("utf-8", "replace")[-500:])
    return out
