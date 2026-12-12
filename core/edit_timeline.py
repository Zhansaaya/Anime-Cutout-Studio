"""Non-destructive editing timeline (video editor module).

The edit is a list of segments; each segment points to a frame range of a
source video. Cutting, trimming, deleting frames, joining and reordering only
change this list — nothing is re-encoded until export, and source files are
never modified. Audio for every segment is taken from exactly the same time
range of its source, so it stays in sync after any edit.

Timeline frames are counted at the timeline FPS (the FPS of the first source
added). A source with a different FPS is time-mapped (its segment keeps its
real duration).
"""
from __future__ import annotations

import copy
import uuid
from dataclasses import asdict, dataclass, field

from core.video_loader import VideoInfo

MAX_UNDO = 200


@dataclass
class SourceMeta:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    has_audio: bool
    duration: float

    @classmethod
    def from_info(cls, info: VideoInfo) -> "SourceMeta":
        return cls(info.path, info.fps, info.width, info.height, info.frame_count, info.has_audio, info.duration)


@dataclass
class Segment:
    source: str
    start: int                     # first source frame (inclusive)
    end: int                       # last source frame + 1
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    @property
    def length(self) -> int:       # in source frames
        return self.end - self.start


@dataclass
class AudioSettings:
    remove: bool = False           # no audio track at all
    mute: bool = False             # silent audio track
    volume: float = 1.0            # original audio, 0..4
    external_path: str = ""
    external_offset: float = 0.0   # seconds on the timeline where the external audio starts
    external_volume: float = 1.0
    external_mode: str = "mix"     # mix | replace


@dataclass
class BackgroundSettings:
    enabled: bool = False          # apply AI background removal from the cut-out module
    mode: str = "transparent"      # transparent | color | image
    color: str = "#00b140"
    image: str = ""


@dataclass
class ExportSettings:
    format: str = "mp4_h264"       # mp4_h264 | mp4_h265 | mov | webm
    resolution: str = "original"   # original | 1080 | 720 | 480
    fps: float = 0.0               # 0 = timeline fps
    quality: str = "high"          # high | medium | small
    video_bitrate_kbps: int = 0    # 0 = automatic (constant quality)
    audio_bitrate_kbps: int = 192
    folder: str = ""
    filename: str = ""


class EditError(ValueError):
    pass


class Timeline:
    def __init__(self) -> None:
        self.sources: dict[str, SourceMeta] = {}
        self.segments: list[Segment] = []
        self.audio = AudioSettings()
        self.background = BackgroundSettings()
        self.export = ExportSettings()
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self.revision = 0              # increases on every change (for the UI)

    # -- basic properties --------------------------------------------------------------
    @property
    def fps(self) -> float:
        if self.segments:
            return self.sources[self.segments[0].source].fps
        return next(iter(self.sources.values())).fps if self.sources else 25.0

    @property
    def base_size(self) -> tuple[int, int]:
        """(width, height) of the output at "original" resolution = first segment's source."""
        if self.segments:
            s = self.sources[self.segments[0].source]
        elif self.sources:
            s = next(iter(self.sources.values()))
        else:
            return 1920, 1080
        return s.width, s.height

    def tl_length(self, seg: Segment) -> int:
        """Length of a segment in timeline frames."""
        src_fps = self.sources[seg.source].fps
        if abs(src_fps - self.fps) < 1e-3:
            return seg.length
        return max(1, int(round(seg.length * self.fps / src_fps)))

    def starts(self) -> list[int]:
        out, t = [], 0
        for s in self.segments:
            out.append(t)
            t += self.tl_length(s)
        return out

    @property
    def total_frames(self) -> int:
        return sum(self.tl_length(s) for s in self.segments)

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps if self.segments else 0.0

    def locate(self, t: int) -> tuple[int, int]:
        """Timeline frame → (segment index, frame offset inside the segment in timeline frames)."""
        if not self.segments:
            raise EditError("Монтажный лист пуст")
        t = min(max(0, t), self.total_frames - 1)
        acc = 0
        for i, s in enumerate(self.segments):
            n = self.tl_length(s)
            if t < acc + n:
                return i, t - acc
            acc += n
        return len(self.segments) - 1, self.tl_length(self.segments[-1]) - 1

    def source_frame(self, t: int) -> tuple[Segment, int]:
        """Timeline frame → (segment, source frame index)."""
        i, off = self.locate(t)
        seg = self.segments[i]
        src_fps = self.sources[seg.source].fps
        k = off if abs(src_fps - self.fps) < 1e-3 else int(off * src_fps / self.fps)
        return seg, min(seg.end - 1, seg.start + k)

    def frames_to_ms(self, t: int) -> float:
        return t * 1000.0 / self.fps

    def ms_to_frame(self, ms: float) -> int:
        return int(round(ms * self.fps / 1000.0))

    # -- undo / redo -------------------------------------------------------------------
    def _state(self) -> dict:
        return {"segments": [asdict(s) for s in self.segments], "audio": asdict(self.audio),
                "background": asdict(self.background)}

    def _restore(self, st: dict) -> None:
        self.segments = [Segment(**s) for s in st["segments"]]
        self.audio = AudioSettings(**st["audio"])
        self.background = BackgroundSettings(**st["background"])

    def checkpoint(self) -> None:
        """Call before any change that should be undoable."""
        self._undo.append(copy.deepcopy(self._state()))
        del self._undo[:-MAX_UNDO]
        self._redo.clear()

    def _changed(self) -> None:
        self.revision += 1

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._state())
        self._restore(self._undo.pop())
        self._changed()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._state())
        self._restore(self._redo.pop())
        self._changed()
        return True

    # -- sources -------------------------------------------------------------------------
    def add_source(self, info: VideoInfo, append: bool = True) -> None:
        """Register a source video; with append=True the whole video is added to the end."""
        self.sources[info.path] = SourceMeta.from_info(info)
        if append:
            self.checkpoint()
            self.segments.append(Segment(info.path, 0, info.frame_count))
            self._changed()

    def remove_source(self, path: str) -> None:
        self.checkpoint()
        self.segments = [s for s in self.segments if s.source != path]
        self.sources.pop(path, None)
        self._changed()

    # -- editing operations (timeline frames; end is exclusive) ----------------------------------
    def _split_inplace(self, t: int) -> None:
        """Make sure a segment boundary exists at timeline frame t (no undo)."""
        if t <= 0 or t >= self.total_frames:
            return
        i, off = self.locate(t)
        if off == 0:
            return
        seg = self.segments[i]
        src_fps = self.sources[seg.source].fps
        k = off if abs(src_fps - self.fps) < 1e-3 else int(round(off * src_fps / self.fps))
        cut = seg.start + k
        if cut <= seg.start or cut >= seg.end:
            return
        self.segments[i:i + 1] = [Segment(seg.source, seg.start, cut), Segment(seg.source, cut, seg.end)]

    def split(self, t: int) -> bool:
        """Cut at timeline frame t (the frame at t starts the new segment)."""
        if t <= 0 or t >= self.total_frames:
            return False
        i, off = self.locate(t)
        if off == 0:
            return False
        self.checkpoint()
        self._split_inplace(t)
        self._changed()
        return True

    def delete_range(self, t0: int, t1: int) -> int:
        """Remove timeline frames [t0, t1); the rest is joined. Returns frames removed."""
        total = self.total_frames
        t0, t1 = max(0, t0), min(total, t1)
        if t1 <= t0:
            return 0
        if t0 == 0 and t1 == total:
            raise EditError("Нельзя удалить всё видео: должен остаться хотя бы один кадр")
        self.checkpoint()
        self._split_inplace(t0)
        self._split_inplace(t1)
        keep, acc = [], 0
        for s in self.segments:
            n = self.tl_length(s)
            if not (acc >= t0 and acc + n <= t1):
                keep.append(s)
            acc += n
        self.segments = keep
        self._changed()
        return total - self.total_frames

    def delete_frames(self, frames: list[int]) -> int:
        """Delete individual timeline frames (any set; consecutive ones are grouped)."""
        fs = sorted({f for f in frames if 0 <= f < self.total_frames})
        if not fs:
            return 0
        if len(fs) >= self.total_frames:
            raise EditError("Нельзя удалить все кадры")
        ranges, a, prev = [], fs[0], fs[0]
        for f in fs[1:]:
            if f != prev + 1:
                ranges.append((a, prev + 1))
                a = f
            prev = f
        ranges.append((a, prev + 1))
        self.checkpoint()
        removed = 0
        undo_len = len(self._undo)
        for r0, r1 in reversed(ranges):              # from the end, so earlier indices stay valid
            removed += self.delete_range(r0, r1)
        del self._undo[undo_len:]                    # one undo step for the whole deletion
        return removed

    def trim_start(self, t: int) -> int:
        """Remove everything before timeline frame t."""
        return self.delete_range(0, t)

    def trim_end(self, t: int) -> int:
        """Remove everything from timeline frame t (inclusive) to the end."""
        return self.delete_range(t, self.total_frames)

    def keep_range(self, t0: int, t1: int) -> int:
        """Keep only [t0, t1)."""
        total = self.total_frames
        t0, t1 = max(0, t0), min(total, t1)
        if t1 <= t0:
            raise EditError("Пустой диапазон")
        self.checkpoint()
        n = len(self._undo)
        removed = self.delete_range(t1, total) + self.delete_range(0, t0)
        del self._undo[n:]
        return removed

    def keep_ranges(self, ranges: list[tuple[int, int]]) -> int:
        """Keep only the given timeline ranges (in timeline order) and join them,
        e.g. [(0, 5s), (12s, 20s), (25s, 30s)]."""
        rs = sorted((max(0, a), min(self.total_frames, b)) for a, b in ranges if b > a)
        if not rs:
            raise EditError("Не выбрано ни одного фрагмента")
        remove, cur = [], 0
        for a, b in rs:
            if a > cur:
                remove.append((cur, a))
            cur = max(cur, b)
        if cur < self.total_frames:
            remove.append((cur, self.total_frames))
        self.checkpoint()
        n = len(self._undo)
        removed = sum(self.delete_range(a, b) for a, b in reversed(remove))
        del self._undo[n:]
        return removed

    def delete_segment(self, i: int) -> None:
        if not 0 <= i < len(self.segments):
            raise EditError("Нет такого фрагмента")
        if len(self.segments) == 1:
            raise EditError("Нельзя удалить единственный фрагмент")
        self.checkpoint()
        self.segments.pop(i)
        self._changed()

    def move_segment(self, i: int, j: int) -> None:
        """Move segment i so that it ends up at index j."""
        n = len(self.segments)
        if not (0 <= i < n and 0 <= j < n) or i == j:
            return
        self.checkpoint()
        seg = self.segments.pop(i)
        self.segments.insert(j, seg)
        self._changed()

    def set_segment_bounds(self, i: int, start: int, end: int) -> None:
        """Precise trim of one segment in source frames (within its source)."""
        seg = self.segments[i]
        src = self.sources[seg.source]
        start, end = max(0, start), min(src.frame_count, end)
        if end - start < 1:
            raise EditError("Фрагмент должен содержать хотя бы один кадр")
        self.checkpoint()
        seg.start, seg.end = start, end
        self._changed()

    def insert_source_range(self, path: str, start: int, end: int, at: int | None = None) -> None:
        if path not in self.sources:
            raise EditError("Видео не добавлено в медиатеку")
        self.checkpoint()
        seg = Segment(path, max(0, start), min(self.sources[path].frame_count, end))
        if at is None:
            self.segments.append(seg)
        else:
            self.segments.insert(max(0, min(at, len(self.segments))), seg)
        self._changed()

    # -- persistence ---------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": 1, "sources": {k: asdict(v) for k, v in self.sources.items()},
                **self._state(), "export": asdict(self.export)}

    @classmethod
    def from_dict(cls, d: dict) -> "Timeline":
        tl = cls()
        try:
            tl.sources = {k: SourceMeta(**v) for k, v in d.get("sources", {}).items()}
            tl._restore({"segments": d.get("segments", []), "audio": d.get("audio", {}),
                         "background": d.get("background", {})})
            tl.export = ExportSettings(**d.get("export", {}))
        except TypeError as exc:
            raise EditError(f"Монтаж в проекте повреждён: {exc}") from exc
        for s in tl.segments:
            if s.source not in tl.sources:
                raise EditError(f"Фрагмент ссылается на неизвестное видео: {s.source}")
        return tl
