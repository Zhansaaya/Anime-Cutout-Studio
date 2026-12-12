"""Background decoding so the UI never freezes while scrubbing or playing.

Requests are coalesced: if the user drags the playhead fast, only the newest
requested frame is decoded.

Back-pressure: after emitting a frame the worker waits until the UI calls
ack() (i.e. has actually drawn it) before sending the next one. Without this,
fast playback (60 fps 1080p) floods the GUI event queue and the window freezes.
"""
from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QThread, Signal

from core.alpha_matting import decontaminate
from core.mask_edits import apply_edits
from core.mask_store import MaskSet
from core.video_loader import VideoInfo, VideoLoader
from utils.cache_manager import FrameCache

log = logging.getLogger(__name__)


class FramePayload:
    """Everything the window needs to show one frame and edit its mask."""
    __slots__ = ("base", "edit", "alpha", "display")

    def __init__(self, base, edit, alpha, display) -> None:
        self.base = base          # automatic alpha (without manual edits) or None
        self.edit = edit          # manual edit layer or None
        self.alpha = alpha        # final alpha shown / exported
        self.display = display    # frame with colour-cleaned edges (or the original frame)


class FrameWorker(QThread):
    frameReady = Signal(int, object, object)  # index, BGR ndarray, FramePayload
    frameFailed = Signal(int, str)        # index (-1 = could not open), message
    frameCountChanged = Signal(int)       # container over-reported frames

    def __init__(self, info: VideoInfo, cache: FrameCache, parent=None) -> None:
        super().__init__(parent)
        self._info = info
        self._cache = cache
        self._cond = threading.Condition()
        self._pending: int | None = None
        self._stop = False
        self._awaiting_ack = False
        self._store: MaskSet | None = None
        self.decontaminate = False        # set by the window: colour-clean edges for the preview

    def set_mask_store(self, store: MaskSet | None) -> None:
        self._store = store

    def request(self, index: int) -> None:
        with self._cond:
            self._pending = int(index)
            self._cond.notify()

    def ack(self) -> None:
        """Called by the UI after it has displayed the last emitted frame."""
        with self._cond:
            self._awaiting_ack = False
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait(5000)

    def run(self) -> None:
        try:
            loader = VideoLoader(self._info, self._cache)
        except Exception as exc:
            log.exception("Не удалось открыть видео в потоке декодирования")
            self.frameFailed.emit(-1, str(exc))
            return
        known_count = loader.frame_count
        try:
            while True:
                with self._cond:
                    # Wait for a request AND for the UI to finish the previous frame.
                    # The 1 s timeout guards against a lost ack (never blocks forever).
                    while not self._stop and (self._pending is None or self._awaiting_ack):
                        if not self._cond.wait(timeout=1.0) and self._awaiting_ack:
                            self._awaiting_ack = False
                    if self._stop:
                        break
                    idx, self._pending = self._pending, None
                try:
                    frame = loader.read_frame(idx)
                    payload = self._payload(idx, frame)
                    with self._cond:
                        self._awaiting_ack = True
                    self.frameReady.emit(idx, frame, payload)
                except IndexError as exc:
                    self.frameFailed.emit(idx, str(exc))
                except Exception as exc:  # decoder errors must not kill the thread
                    log.exception("Ошибка декодирования кадра %d", idx)
                    self.frameFailed.emit(idx, str(exc))
                if loader.frame_count != known_count:
                    known_count = loader.frame_count
                    self.frameCountChanged.emit(known_count)
        finally:
            loader.close()

    def _payload(self, idx: int, frame) -> FramePayload:
        store = self._store
        base = edit = None
        if store is not None:
            try:
                base = store.base_alpha(idx)
                edit = store.edits.load(idx)
            except Exception as exc:
                log.warning("Маска кадра %d не прочитана: %s", idx, exc)
        if base is not None and base.shape != frame.shape[:2]:
            log.warning("Размер маски кадра %d не совпадает с кадром", idx)
            base = None
        if edit is not None and edit.shape != frame.shape[:2]:
            edit = None
        alpha = apply_edits(base, edit)
        display = frame
        if alpha is not None and self.decontaminate:
            try:
                display = decontaminate(frame, alpha)
            except Exception as exc:
                log.warning("Очистка цвета краёв: %s", exc)
        return FramePayload(base, edit, alpha, display)
