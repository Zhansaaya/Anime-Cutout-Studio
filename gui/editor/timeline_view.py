"""Editor timeline: time ruler, video track with thumbnails, audio track with waveform,
playhead, zoom, selection with draggable handles, segment reordering by drag."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QScrollBar, QSizePolicy, QVBoxLayout, QWidget

from core.edit_timeline import Timeline
from core.media_cache import PEAKS_PER_SECOND
from core.video_loader import format_time
from gui import theme

RULER_H, VIDEO_H, AUDIO_H, GAP, LABEL_W = 24, 64, 40, 6, 56
SEG_COLORS = ["#3a5f8a", "#5a4a8a", "#3f7a6a", "#7a5a3a", "#6a3a5a"]


def to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy())


class TimelineCanvas(QWidget):
    seekRequested = Signal(int)
    selectionChanged = Signal(int, int)        # timeline [a, b) or (-1, -1)
    segmentSelected = Signal(int)
    segmentMoved = Signal(int, int)
    zoomChanged = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(RULER_H + VIDEO_H + AUDIO_H + 3 * GAP + 4)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.tl: Timeline | None = None
        self.current = 0
        self.sel: tuple[int, int] | None = None
        self.sel_segment = -1
        self.px_per_frame = 4.0
        self.offset = 0.0                           # scroll, in pixels
        self.thumb_source = None                    # callable(path, src_idx) -> BGR or None
        self.waveforms: dict[str, np.ndarray | None] = {}
        self._pix_cache: dict[tuple[str, int], QPixmap] = {}
        self._drag: dict | None = None
        self._hover_x: float | None = None

    # -- model ----------------------------------------------------------------------
    def set_timeline(self, tl: Timeline | None) -> None:
        self.tl = tl
        self.sel, self.sel_segment = None, -1
        self.update()

    def clear_thumb_cache(self) -> None:
        self._pix_cache.clear()

    def set_current(self, t: int) -> None:
        self.current = t
        x = self.x_for(t)
        if x < LABEL_W + 20 or x > self.width() - 20:       # keep the playhead visible
            self.offset = max(0.0, t * self.px_per_frame - (self.width() - LABEL_W) / 2)
            self.zoomChanged.emit()
        self.update()

    def set_selection(self, a: int, b: int) -> None:
        self.sel = (min(a, b), max(a, b)) if b != a else None
        self.selectionChanged.emit(*(self.sel or (-1, -1)))
        self.update()

    def content_width(self) -> float:
        return (self.tl.total_frames if self.tl else 0) * self.px_per_frame

    def fit(self) -> None:
        if self.tl and self.tl.total_frames:
            self.px_per_frame = max(0.02, (self.width() - LABEL_W - 10) / self.tl.total_frames)
            self.offset = 0.0
            self.zoomChanged.emit()
            self.update()

    def zoom(self, factor: float, anchor_x: float | None = None) -> None:
        anchor_x = anchor_x if anchor_x is not None else self.x_for(self.current)
        frame_at = self.frame_at(anchor_x, clamp=False)
        self.px_per_frame = float(np.clip(self.px_per_frame * factor, 0.02, 60.0))
        self.offset = max(0.0, frame_at * self.px_per_frame - (anchor_x - LABEL_W))
        self.zoomChanged.emit()
        self.update()

    # -- geometry ---------------------------------------------------------------------
    def x_for(self, t: float) -> float:
        return LABEL_W + t * self.px_per_frame - self.offset

    def frame_at(self, x: float, clamp: bool = True) -> int:
        t = int((x - LABEL_W + self.offset) / self.px_per_frame)
        if clamp and self.tl:
            t = min(max(0, t), max(0, self.tl.total_frames - 1))
        return t

    def _video_rect(self) -> QRectF:
        return QRectF(LABEL_W, RULER_H + GAP, self.width() - LABEL_W, VIDEO_H)

    def _audio_rect(self) -> QRectF:
        return QRectF(LABEL_W, RULER_H + 2 * GAP + VIDEO_H, self.width() - LABEL_W, AUDIO_H)

    def segment_at(self, x: float) -> int:
        if not self.tl:
            return -1
        t = self.frame_at(x, clamp=False)
        acc = 0
        for i, s in enumerate(self.tl.segments):
            n = self.tl.tl_length(s)
            if acc <= t < acc + n:
                return i
            acc += n
        return -1

    # -- painting ---------------------------------------------------------------------
    def _thumb(self, path: str, idx: int) -> QPixmap | None:
        key = (path, idx)
        pm = self._pix_cache.get(key)
        if pm is None and self.thumb_source is not None:
            bgr = self.thumb_source(path, idx)
            if bgr is not None:
                pm = to_pixmap(bgr)
                if len(self._pix_cache) > 800:
                    self._pix_cache.clear()
                self._pix_cache[key] = pm
        return pm

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(theme.PANEL))
        p.fillRect(QRectF(0, 0, LABEL_W, h), QColor("#1f2027"))
        p.setPen(QColor(theme.MUTED))
        vr, ar = self._video_rect(), self._audio_rect()
        p.drawText(QRectF(4, vr.top(), LABEL_W - 8, vr.height()), Qt.AlignmentFlag.AlignCenter, "🎬 Видео")
        p.drawText(QRectF(4, ar.top(), LABEL_W - 8, ar.height()), Qt.AlignmentFlag.AlignCenter, "🔊 Звук")
        if not self.tl or not self.tl.segments:
            p.drawText(QRectF(LABEL_W, 0, w - LABEL_W, h), Qt.AlignmentFlag.AlignCenter,
                       "Добавьте видео из медиатеки или перетащите файл в окно")
            return
        tl = self.tl
        fps = tl.fps
        p.setClipRect(QRectF(LABEL_W, 0, w - LABEL_W, h))

        # ruler
        font = QFont(p.font())
        font.setPointSizeF(7.5)
        p.setFont(font)
        step = 1
        for sec in (1 / fps, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800):
            step = max(1, int(round(sec * fps)))
            if step * self.px_per_frame >= 80:
                break
        first = max(0, self.frame_at(LABEL_W, clamp=False) // step * step)
        last = self.frame_at(w, clamp=False)
        p.setPen(QColor("#5a5e6e"))
        for t in range(first, min(last, tl.total_frames) + step, step):
            x = self.x_for(t)
            p.drawLine(QPointF(x, RULER_H - 8), QPointF(x, RULER_H))
            lbl = format_time(t / fps) if step >= fps * 0.2 else f"{t}"
            p.drawText(QPointF(x + 3, RULER_H - 10), lbl)
        if self.px_per_frame >= 6:                           # individual frame ticks when zoomed in
            p.setPen(QColor("#3a3d48"))
            for t in range(max(0, self.frame_at(LABEL_W, clamp=False)), min(last, tl.total_frames) + 1):
                x = self.x_for(t)
                p.drawLine(QPointF(x, RULER_H - 3), QPointF(x, RULER_H))

        # segments
        acc = 0
        for i, seg in enumerate(tl.segments):
            n = tl.tl_length(seg)
            x0, x1 = self.x_for(acc), self.x_for(acc + n)
            if x1 >= LABEL_W and x0 <= w:
                col = QColor(SEG_COLORS[hash(seg.source) % len(SEG_COLORS)])
                rv = QRectF(x0 + 1, vr.top(), max(1.0, x1 - x0 - 2), vr.height())
                p.fillRect(rv, col.darker(150))
                self._paint_thumbs(p, seg, acc, n, rv)
                ra = QRectF(x0 + 1, ar.top(), max(1.0, x1 - x0 - 2), ar.height())
                p.fillRect(ra, QColor("#2b3a33"))
                self._paint_wave(p, seg, ra)
                pen = QPen(QColor(theme.ACCENT) if i == self.sel_segment else col.lighter(140),
                           2.5 if i == self.sel_segment else 1)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rv)
                p.drawRect(ra)
                if rv.width() > 60:
                    p.setPen(QColor("#ffffff"))
                    name = seg.source.replace("\\", "/").rsplit("/", 1)[-1]
                    p.drawText(QRectF(rv.left() + 4, rv.top() + 2, rv.width() - 8, 14),
                               Qt.AlignmentFlag.AlignLeft, f"{i + 1}. {name}")
            acc += n

        # selection
        if self.sel:
            a, b = self.sel
            xa, xb = self.x_for(a), self.x_for(b)
            p.fillRect(QRectF(xa, RULER_H, xb - xa, h - RULER_H), QColor(224, 69, 123, 55))
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            for x in (xa, xb):
                p.drawLine(QPointF(x, RULER_H), QPointF(x, h))
                p.setBrush(QColor(theme.ACCENT))
                p.drawRect(QRectF(x - 4, RULER_H, 8, 12))          # draggable handle

        # drag-and-drop marker while reordering
        if self._drag and self._drag.get("kind") == "move" and self._drag.get("moved"):
            x = self._drag["drop_x"]
            p.setPen(QPen(QColor("#f2c94c"), 3))
            p.drawLine(QPointF(x, vr.top() - 4), QPointF(x, ar.bottom() + 4))

        # playhead
        x = self.x_for(self.current)
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.setBrush(QColor("#ffffff"))
        p.drawPolygon(QPolygonF([QPointF(x - 6, 0), QPointF(x + 6, 0), QPointF(x, 9)]))

    def _paint_thumbs(self, p: QPainter, seg, acc: int, n: int, r: QRectF) -> None:
        tw = VIDEO_H * 16 / 9
        if r.width() < 8:
            return
        x = max(r.left(), float(LABEL_W))
        while x < min(r.right(), self.width()):
            t = acc + int((x - r.left()) / self.px_per_frame)
            src_fps = self.tl.sources[seg.source].fps
            k = t - acc
            idx = seg.start + (k if abs(src_fps - self.tl.fps) < 1e-3 else int(k * src_fps / self.tl.fps))
            idx = min(seg.end - 1, idx)
            # snap to a grid so scrolling does not request new thumbnails every pixel
            idx = seg.start + ((idx - seg.start) // max(1, int(tw / self.px_per_frame))) * max(1, int(tw / self.px_per_frame))
            pm = self._thumb(seg.source, idx)
            if pm is not None:
                tgt = QRectF(x, r.top() + 16, min(tw, r.right() - x), r.height() - 18)
                src_w = pm.width() * tgt.width() / tw
                p.drawPixmap(tgt, pm, QRectF(0, 0, src_w, pm.height()))
            x += tw

    def _paint_wave(self, p: QPainter, seg, r: QRectF) -> None:
        peaks = self.waveforms.get(seg.source)
        src = self.tl.sources[seg.source]
        if peaks is None or not src.has_audio:
            p.setPen(QColor(theme.MUTED))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "нет звука" if not src.has_audio else "")
            return
        a = self.tl.audio
        gain = 0.0 if (a.mute or a.remove) else a.volume
        mid = r.center().y()
        p.setPen(QColor("#5fd39a") if gain > 0 else QColor("#4a5a52"))
        x = max(r.left(), float(LABEL_W))
        end = min(r.right(), float(self.width()))
        t0 = seg.start / src.fps
        dur = seg.length / src.fps
        while x < end:
            tt = t0 + (x - r.left()) / max(1e-6, r.width()) * dur
            t1 = t0 + (x + 2 - r.left()) / max(1e-6, r.width()) * dur
            i0, i1 = int(tt * PEAKS_PER_SECOND), max(int(tt * PEAKS_PER_SECOND) + 1, int(t1 * PEAKS_PER_SECOND))
            v = float(peaks[i0:i1].max()) if i0 < len(peaks) else 0.0
            hh = min(1.0, v * max(gain, 0.15)) * (r.height() / 2 - 2)
            p.drawLine(QPointF(x, mid - hh), QPointF(x, mid + hh))
            x += 2

    # -- interaction -------------------------------------------------------------------
    def mousePressEvent(self, e: QMouseEvent) -> None:
        if not self.tl or not self.tl.segments or e.button() != Qt.MouseButton.LeftButton:
            return
        x, y = e.position().x(), e.position().y()
        if x < LABEL_W:
            return
        if self.sel:                                             # grab a selection handle
            for k, edge in enumerate(self.sel):
                if abs(x - self.x_for(edge)) <= 6:
                    self._drag = {"kind": "handle", "which": k}
                    return
        if y <= RULER_H or e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            t = self.frame_at(x)
            self._drag = {"kind": "select", "anchor": t}
            self.seekRequested.emit(t)
            self.set_selection(t, t)
            return
        i = self.segment_at(x)
        self.seekRequested.emit(self.frame_at(x))
        if i >= 0:
            self.sel_segment = i
            self.segmentSelected.emit(i)
            self._drag = {"kind": "move", "index": i, "start_x": x, "moved": False, "drop_x": x}
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        x = e.position().x()
        d = self._drag
        if d is None:
            near = self.sel and any(abs(x - self.x_for(v)) <= 6 for v in self.sel)
            self.setCursor(Qt.CursorShape.SizeHorCursor if near else Qt.CursorShape.ArrowCursor)
            return
        if d["kind"] == "select":
            t = self.frame_at(x)
            self.set_selection(d["anchor"], t + (1 if t >= d["anchor"] else 0))
            self.seekRequested.emit(t)
        elif d["kind"] == "handle" and self.sel:
            t = self.frame_at(x)
            a, b = self.sel
            if d["which"] == 0:
                a = t
            else:
                b = t + 1
            self.set_selection(a, b)
            self.seekRequested.emit(t)
        elif d["kind"] == "move":
            if abs(x - d["start_x"]) > 8:
                d["moved"] = True
                # drop position = nearest segment boundary
                acc, best, best_x = 0, 0, self.x_for(0)
                for j, s in enumerate(self.tl.segments + [None]):
                    bx = self.x_for(acc)
                    if abs(bx - x) < abs(best_x - x):
                        best, best_x = j, bx
                    if s is not None:
                        acc += self.tl.tl_length(s)
                d["drop"], d["drop_x"] = best, best_x
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:
        d, self._drag = self._drag, None
        self.setCursor(Qt.CursorShape.ArrowCursor)
        if d and d["kind"] == "move" and d.get("moved") and "drop" in d:
            src, drop = d["index"], d["drop"]
            dst = drop - 1 if drop > src else drop
            if dst != src:
                self.segmentMoved.emit(src, dst)
                self.sel_segment = dst
        if d and d["kind"] == "select" and self.sel and self.sel[1] - self.sel[0] <= 1:
            self.set_selection(-1, -1)
        self.update()

    def wheelEvent(self, e: QWheelEvent) -> None:
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(1.0015 ** e.angleDelta().y(), e.position().x())
        else:
            delta = e.angleDelta().y() or e.angleDelta().x()
            self.offset = float(np.clip(self.offset - delta, 0, max(0.0, self.content_width() - 50)))
            self.zoomChanged.emit()
            self.update()


class EditorTimeline(QWidget):
    """Canvas + horizontal scrollbar."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.canvas = TimelineCanvas()
        self.scroll = QScrollBar(Qt.Orientation.Horizontal)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.canvas)
        lay.addWidget(self.scroll)
        self.canvas.zoomChanged.connect(self._sync_scroll)
        self.scroll.valueChanged.connect(self._scrolled)
        self._guard = False

    def _sync_scroll(self) -> None:
        self._guard = True
        c = self.canvas
        self.scroll.setRange(0, int(max(0.0, c.content_width() - (c.width() - LABEL_W) + 40)))
        self.scroll.setPageStep(max(1, c.width() - LABEL_W))
        self.scroll.setValue(int(c.offset))
        self._guard = False

    def _scrolled(self, v: int) -> None:
        if not self._guard:
            self.canvas.offset = float(v)
            self.canvas.update()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._sync_scroll()
