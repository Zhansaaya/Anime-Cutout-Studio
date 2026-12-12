"""Filmstrip: thumbnails of individual frames around the playhead.

Click — go to the frame; Shift+click — select a range of frames from the last
clicked one; Ctrl+click — add/remove one frame. Selected frames are marked in
red and can be deleted with Delete.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from core.edit_timeline import Timeline
from gui import theme
from gui.editor.timeline_view import to_pixmap

THUMB_H = 64


class FilmStrip(QWidget):
    seekRequested = Signal(int)
    framesSelected = Signal(object)          # sorted list of timeline frames

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(THUMB_H + 22)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.tl: Timeline | None = None
        self.current = 0
        self.selected: set[int] = set()
        self._anchor: int | None = None
        self.thumb_source = None                     # callable(path, idx) -> BGR or None
        self._pix: dict[tuple[str, int], object] = {}

    def set_timeline(self, tl: Timeline | None) -> None:
        self.tl = tl
        self.clear_selection()

    def set_current(self, t: int) -> None:
        self.current = t
        self.update()

    def clear_selection(self) -> None:
        self.selected.clear()
        self._anchor = None
        self.framesSelected.emit([])
        self.update()

    def _tile_w(self) -> float:
        if self.tl and self.tl.segments:
            w, h = self.tl.base_size
            return THUMB_H * w / max(1, h) + 4
        return THUMB_H * 16 / 9 + 4

    def visible_frames(self) -> list[int]:
        if not self.tl or not self.tl.segments:
            return []
        tw = self._tile_w()
        n = max(1, int(self.width() / tw))
        first = max(0, min(self.current - n // 2, self.tl.total_frames - n))
        return list(range(first, min(self.tl.total_frames, first + n)))

    def _frame_at(self, x: float) -> int | None:
        frames = self.visible_frames()
        k = int(x / self._tile_w())
        return frames[k] if 0 <= k < len(frames) else None

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#16171c"))
        frames = self.visible_frames()
        if not frames:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Лента кадров")
            return
        tw = self._tile_w()
        for k, t in enumerate(frames):
            seg, idx = self.tl.source_frame(t)
            r = QRectF(k * tw + 2, 2, tw - 4, THUMB_H)
            key = (seg.source, idx)
            pm = self._pix.get(key)
            if pm is None and self.thumb_source is not None:
                bgr = self.thumb_source(seg.source, idx)
                if bgr is not None:
                    pm = to_pixmap(bgr)
                    if len(self._pix) > 300:
                        self._pix.clear()
                    self._pix[key] = pm
            if pm is not None:
                p.drawPixmap(r, pm, QRectF(pm.rect()))
            else:
                p.fillRect(r, QColor("#2a2c35"))
            if t in self.selected:
                p.fillRect(r, QColor(255, 60, 80, 110))
                p.setPen(QPen(QColor("#ff5470"), 2))
                p.drawLine(r.topLeft(), r.bottomRight())
                p.drawLine(r.topRight(), r.bottomLeft())
            if t == self.current:
                p.setPen(QPen(QColor("#ffffff"), 3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(r)
            p.setPen(QColor(theme.MUTED if t != self.current else "#ffffff"))
            p.drawText(QRectF(r.left(), THUMB_H + 3, r.width(), 16), Qt.AlignmentFlag.AlignCenter, str(t))

    def mousePressEvent(self, e: QMouseEvent) -> None:
        t = self._frame_at(e.position().x())
        if t is None:
            return
        mods = e.modifiers()
        if mods & Qt.KeyboardModifier.ShiftModifier and self._anchor is not None:
            a, b = sorted((self._anchor, t))
            self.selected = set(range(a, b + 1))
        elif mods & Qt.KeyboardModifier.ControlModifier:
            self.selected ^= {t}
            self._anchor = t
        else:
            self.selected = set()
            self._anchor = t
        self.framesSelected.emit(sorted(self.selected))
        self.seekRequested.emit(t)
        self.update()

    def wheelEvent(self, e: QWheelEvent) -> None:
        step = -1 if e.angleDelta().y() > 0 else 1
        if self.tl and self.tl.segments:
            self.seekRequested.emit(min(max(0, self.current + step), self.tl.total_frames - 1))

    def clear_pixmaps(self) -> None:
        self._pix.clear()
