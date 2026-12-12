"""Preview canvas: fit/zoom/pan, three display modes, click → image coords."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from core.compositing import composite
from gui import theme


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    # .copy() detaches the QImage from the numpy buffer.
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()


class VideoPreview(QWidget):
    zoomChanged = Signal(float)              # effective scale (1.0 = 100%)
    imageClicked = Signal(int, int, object)  # x, y in source pixels, Qt.MouseButton
    strokeBegan = Signal(float, float, object)   # brush: x, y (source px), Qt.MouseButton
    strokeMoved = Signal(float, float)
    strokeEnded = Signal()

    MIN_ZOOM, MAX_ZOOM = 0.05, 16.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 200)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._frame: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._mode = "original"
        self._bg_color = "#00b140"
        self._zoom: float | None = None   # None = fit to window
        self._offset = QPointF(0, 0)
        self._drag_from: QPointF | None = None
        self._markers: list[tuple[float, float]] = []
        self._tool = "view"                    # view | brush
        self._brush_radius = 20.0
        self._brush_color = QColor("#3ecf8e")
        self._painting = False
        self._cursor_pos: QPointF | None = None
        self._overlay: QPixmap | None = None
        self._message = "Перетащите видео сюда или выберите «Файл → Открыть видео» (Ctrl+O)"

    # -- content -------------------------------------------------------------
    def set_frame(self, frame_bgr: np.ndarray | None, alpha: np.ndarray | None = None) -> None:
        self._frame, self._alpha = frame_bgr, alpha
        self._rebuild()

    def clear(self, message: str | None = None) -> None:
        self._frame = self._alpha = None
        self._pixmap = None
        if message:
            self._message = message
        self.update()

    def set_markers(self, points: list[tuple[float, float]]) -> None:
        """Character-selection clicks (source pixel coordinates) drawn over the image."""
        self._markers = list(points)
        self.update()

    # -- brush tool -------------------------------------------------------------
    def set_tool(self, tool: str) -> None:
        self._tool = tool
        self._painting = False
        if tool == "brush":
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()
        self.update()

    def set_brush(self, radius: float, add: bool) -> None:
        self._brush_radius = float(radius)
        self._brush_color = QColor("#3ecf8e" if add else "#ff5470")
        self.update()

    def set_overlay(self, bgra: np.ndarray | None) -> None:
        """Tint of manual corrections drawn over the image (BGRA, frame size) or None."""
        if bgra is None:
            self._overlay = None
        else:
            h, w = bgra.shape[:2]
            img = QImage(np.ascontiguousarray(bgra).data, w, h, w * 4, QImage.Format.Format_ARGB32).copy()
            self._overlay = QPixmap.fromImage(img)
        self.update()

    def _image_point(self, pos: QPointF) -> tuple[float, float] | None:
        if self._pixmap is None:
            return None
        r = self._image_rect()
        s = self.scale()
        return (pos.x() - r.left()) / s, (pos.y() - r.top()) / s

    def has_markers(self) -> bool:
        return bool(self._markers)

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._rebuild()

    def set_background_color(self, color: str) -> None:
        self._bg_color = color
        self._rebuild()

    def has_mask(self) -> bool:
        return self._alpha is not None

    def _rebuild(self) -> None:
        if self._frame is None:
            self._pixmap = None
        else:
            shown = composite(self._frame, self._alpha, self._mode, self._bg_color)
            self._pixmap = QPixmap.fromImage(bgr_to_qimage(shown))
        self.update()

    # -- geometry ------------------------------------------------------------
    def _fit_scale(self) -> float:
        if self._pixmap is None:
            return 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        return max(0.01, min((self.width() - 16) / pw, (self.height() - 16) / ph))

    def scale(self) -> float:
        return self._fit_scale() if self._zoom is None else self._zoom

    def _image_rect(self) -> QRectF:
        s = self.scale()
        w, h = self._pixmap.width() * s, self._pixmap.height() * s
        cx = self.width() / 2 + self._offset.x()
        cy = self.height() / 2 + self._offset.y()
        return QRectF(cx - w / 2, cy - h / 2, w, h)

    def widget_to_image(self, pos: QPointF) -> tuple[int, int] | None:
        if self._pixmap is None:
            return None
        r = self._image_rect()
        s = self.scale()
        x, y = (pos.x() - r.left()) / s, (pos.y() - r.top()) / s
        if 0 <= x < self._pixmap.width() and 0 <= y < self._pixmap.height():
            return int(x), int(y)
        return None

    def zoom_fit(self) -> None:
        self._zoom = None
        self._offset = QPointF(0, 0)
        self.update()
        self.zoomChanged.emit(self.scale())

    def zoom_to(self, z: float, anchor: QPointF | None = None) -> None:
        if self._pixmap is None:
            return
        old = self.scale()
        z = float(np.clip(z, self.MIN_ZOOM, self.MAX_ZOOM))
        if anchor is not None:  # keep the pixel under the cursor in place
            center = QPointF(self.width() / 2, self.height() / 2) + self._offset
            self._offset += (anchor - center) * (1 - z / old)
        self._zoom = z
        self.update()
        self.zoomChanged.emit(z)

    # -- painting ------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#121318"))
        if self._pixmap is None:
            p.setPen(QColor(theme.MUTED))
            flags = int(Qt.AlignmentFlag.AlignCenter.value) | int(Qt.TextFlag.TextWordWrap.value)
            p.drawText(self.rect(), flags, self._message)
            return
        # Smooth when shrinking; crisp pixels when inspecting edges up close.
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale() < 2.0)
        r = self._image_rect()
        p.drawPixmap(r, self._pixmap, QRectF(self._pixmap.rect()))
        if self._overlay is not None and self._overlay.size() == self._pixmap.size():
            p.drawPixmap(r, self._overlay, QRectF(self._overlay.rect()))
        if self._tool == "brush" and self._cursor_pos is not None:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rad = self._brush_radius * self.scale()
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 160), 3))
            p.drawEllipse(self._cursor_pos, rad, rad)
            p.setPen(QPen(self._brush_color, 1.5))
            p.drawEllipse(self._cursor_pos, rad, rad)
        if self._markers:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            sc = self.scale()
            for x, y in self._markers:
                c = QPointF(r.left() + (x + 0.5) * sc, r.top() + (y + 0.5) * sc)
                p.setPen(QPen(QColor("#ffffff"), 3))
                p.setBrush(QColor(theme.ACCENT))
                p.drawEllipse(c, 9, 9)
                p.setPen(QPen(QColor("#ffffff"), 2))
                p.drawLine(c + QPointF(-4, 0), c + QPointF(4, 0))
                p.drawLine(c + QPointF(0, -4), c + QPointF(0, 4))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._zoom is None:
            self.zoomChanged.emit(self.scale())

    # -- interaction ---------------------------------------------------------
    def wheelEvent(self, e: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        factor = 1.0015 ** e.angleDelta().y()
        self.zoom_to(self.scale() * factor, e.position())

    def leaveEvent(self, _e) -> None:
        self._cursor_pos = None
        self.update()

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if (self._tool == "brush" and e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton)
                and not e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            pt = self._image_point(e.position())
            if pt is not None:
                self._painting = True
                self.strokeBegan.emit(pt[0], pt[1], e.button())
            return
        self._view_press(e)

    def _view_press(self, e: QMouseEvent) -> None:
        if e.button() == Qt.MouseButton.MiddleButton or (
                e.button() == Qt.MouseButton.LeftButton
                and e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self._drag_from = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        pt = self.widget_to_image(e.position())
        if pt is not None:
            self.imageClicked.emit(pt[0], pt[1], e.button())

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._tool == "brush":
            self._cursor_pos = e.position()
            self.update()
            if self._painting:
                pt = self._image_point(e.position())
                if pt is not None:
                    self.strokeMoved.emit(pt[0], pt[1])
                return
        if self._drag_from is not None:
            self._offset += e.position() - self._drag_from
            self._drag_from = e.position()
            if self._zoom is None:
                self._zoom = self._fit_scale()
            self.update()

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:
        if self._painting:
            self._painting = False
            self.strokeEnded.emit()
            return
        if self._drag_from is not None:
            self._drag_from = None
            if self._tool == "brush":
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()

    def mouseDoubleClickEvent(self, _e: QMouseEvent) -> None:
        if self._tool == "brush":
            return
        self.zoom_fit()
