"""Background workers of the video editor: frame decoding for the preview and thumbnails."""
from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QThread, Signal

from core.edit_render import TimelineRenderer
from core.media_cache import ThumbnailStore
from core.video_loader import VideoLoader, probe_video

log = logging.getLogger(__name__)


class EditorFrameWorker(QThread):
    """Decodes the frame under the playhead. The GUI resolves timeline → (source, frame)
    and sends that; requests are coalesced and back-pressured like the cut-out preview."""
    frameReady = Signal(int, object)          # timeline index, BGR / BGRA frame
    failed = Signal(str)

    def __init__(self, ffmpeg, parent=None) -> None:
        super().__init__(parent)
        self.ff = ffmpeg
        self._cond = threading.Condition()
        self._pending: tuple | None = None
        self._stop = False
        self._awaiting_ack = False
        self.renderer: TimelineRenderer | None = None   # set when background preview is on
        self.size: tuple[int, int] | None = None

    def request(self, t: int, source: str, src_idx: int) -> None:
        with self._cond:
            self._pending = (t, source, src_idx)
            self._cond.notify()

    def ack(self) -> None:
        with self._cond:
            self._awaiting_ack = False
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait(5000)

    def run(self) -> None:
        loaders: dict[str, VideoLoader] = {}
        try:
            while True:
                with self._cond:
                    while not self._stop and (self._pending is None or self._awaiting_ack):
                        if not self._cond.wait(timeout=1.0) and self._awaiting_ack:
                            self._awaiting_ack = False
                    if self._stop:
                        break
                    (t, src, idx), self._pending = self._pending, None
                try:
                    vl = loaders.get(src)
                    if vl is None:
                        if len(loaders) > 6:                    # keep a few decoders open at most
                            for v in loaders.values():
                                v.close()
                            loaders.clear()
                        vl = loaders[src] = VideoLoader(probe_video(src, self.ff))
                    frame = vl.read_frame(idx)
                    r = self.renderer
                    if r is not None and self.size is not None:
                        frame = r.compose(frame, src, idx, self.size[0], self.size[1], allow_missing=True)
                    with self._cond:
                        self._awaiting_ack = True
                    self.frameReady.emit(t, frame)
                except Exception as exc:
                    log.warning("Кадр %s/%d: %s", src, idx, exc)
                    self.failed.emit(str(exc))
        finally:
            for v in loaders.values():
                v.close()


class ThumbnailWorker(QThread):
    """Produces thumbnails in the background; newest requests first, duplicates ignored."""
    thumbReady = Signal(str, int, object)     # source path, source frame, BGR thumbnail

    def __init__(self, ffmpeg, height: int = 72, parent=None) -> None:
        super().__init__(parent)
        self.ff, self.height = ffmpeg, height
        self._cond = threading.Condition()
        self._queue: list[tuple[str, int]] = []
        self._queued: set[tuple[str, int]] = set()
        self._stores: dict[str, ThumbnailStore] = {}
        self._stop = False

    def store(self, path: str) -> ThumbnailStore | None:
        st = self._stores.get(path)
        if st is None:
            try:
                st = self._stores[path] = ThumbnailStore(probe_video(path, self.ff), self.height)
            except Exception as exc:
                log.warning("Миниатюры для %s: %s", path, exc)
                return None
        return st

    def cached(self, path: str, idx: int):
        st = self._stores.get(path)
        return st.cached(idx) if st else None

    def request(self, path: str, idx: int) -> None:
        key = (path, idx)
        with self._cond:
            if key in self._queued:
                return
            self._queue.append(key)
            self._queued.add(key)
            if len(self._queue) > 400:                    # forget stale requests (scrolled away)
                for old in self._queue[:-400]:
                    self._queued.discard(old)
                del self._queue[:-400]
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait(5000)

    def run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._stop and not self._queue:
                        self._cond.wait()
                    if self._stop:
                        break
                    key = self._queue.pop()                 # newest first
                    self._queued.discard(key)
                path, idx = key
                st = self.store(path)
                if st is None:
                    continue
                try:
                    t = st.get(idx)
                except Exception as exc:
                    log.debug("Миниатюра %s/%d: %s", path, idx, exc)
                    t = None
                if t is not None:
                    self.thumbReady.emit(path, idx, t)
        finally:
            for st in self._stores.values():
                st.close()
