"""Timeline: scrub bar with time ruler + keyframe markers, and transport controls."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QSizePolicy, QSpinBox, QStyle, QToolButton,
                               QVBoxLayout, QWidget)

from core.video_loader import format_time
from gui import theme


class TimelineBar(QWidget):
    seekRequested = Signal(int)

    PAD = 10

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(52)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._count = 0
        self._fps = 25.0
        self._current = 0
        self._keyframes: list[int] = []
        self._processed: list[tuple[int, int]] = []
        self._cuts: list[int] = []
        self._hover: int | None = None
        self.setToolTip("Розовая полоса — позиция; зелёная — кадры с готовой маской; "
                        "белые черты — смены сцены; ◆ — ключевые кадры")

    def set_video(self, frame_count: int, fps: float) -> None:
        self._count, self._fps = max(0, frame_count), fps if fps > 0 else 25.0
        self._current = 0
        self.update()

    def set_current(self, idx: int) -> None:
        self._current = idx
        self.update()

    def set_keyframes(self, frames: list[int]) -> None:
        self._keyframes = list(frames)
        self.update()

    def set_processed(self, ranges: list[tuple[int, int]]) -> None:
        self._processed = list(ranges)
        self.update()

    def set_scene_cuts(self, cuts: list[int]) -> None:
        self._cuts = list(cuts)
        self.update()

    # -- mapping -------------------------------------------------------------
    def _x_for(self, idx: int) -> float:
        span = max(1, self._count - 1)
        return self.PAD + (self.width() - 2 * self.PAD) * idx / span

    def _idx_for(self, x: float) -> int:
        span = max(1, self._count - 1)
        frac = (x - self.PAD) / max(1, self.width() - 2 * self.PAD)
        return int(round(min(max(frac, 0.0), 1.0) * span))

    def _tick_step(self) -> int:
        """Frames between labelled ticks so labels are ≥ ~90 px apart."""
        if self._count <= 1:
            return 1
        px_per_frame = (self.width() - 2 * self.PAD) / (self._count - 1)
        for sec in (0.04, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600):
            step = max(1, int(round(sec * self._fps)))
            if step * px_per_frame >= 90:
                return step
        return max(1, self._count // 4)

    # -- painting ------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(theme.PANEL))
        if self._count <= 0:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет видео")
            return

        # ruler
        font = QFont(p.font())
        font.setPointSizeF(7.5)
        p.setFont(font)
        step = self._tick_step()
        p.setPen(QColor("#4a4d5a"))
        for idx in range(0, self._count, step):
            x = self._x_for(idx)
            p.drawLine(QPointF(x, 2), QPointF(x, 10))
            p.drawText(QPointF(x + 3, 11), format_time(idx / self._fps))

        # track
        track = QRectF(self.PAD, 22, w - 2 * self.PAD, 14)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.PANEL_2))
        p.drawRoundedRect(track, 4, 4)
        done = QRectF(track.left(), track.top(), self._x_for(self._current) - track.left(), track.height())
        p.setBrush(QColor(theme.ACCENT_DARK))
        p.drawRoundedRect(done, 4, 4)

        # processed frames (green band under the track)
        if self._processed:
            p.setBrush(QColor(theme.PROCESSED))
            for a, b in self._processed:
                x0 = self._x_for(a)
                x1 = max(self._x_for(b - 1), x0 + 1.5)
                p.drawRect(QRectF(x0, track.bottom() + 2, x1 - x0, 4))

        # scene cuts (thin white marks across the track)
        if self._cuts:
            p.setPen(QPen(QColor(255, 255, 255, 150), 1))
            for c in self._cuts:
                x = self._x_for(c)
                p.drawLine(QPointF(x, track.top() - 3), QPointF(x, track.bottom() + 7))
            p.setPen(Qt.PenStyle.NoPen)

        # keyframes (diamonds)
        p.setBrush(QColor(theme.KEYFRAME))
        for k in self._keyframes:
            if 0 <= k < self._count:
                x, y = self._x_for(k), track.center().y()
                p.drawPolygon(QPolygonF([QPointF(x, y - 6), QPointF(x + 5, y),
                                         QPointF(x, y + 6), QPointF(x - 5, y)]))

        # hover ghost
        if self._hover is not None:
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            hx = self._x_for(self._hover)
            p.drawLine(QPointF(hx, 18), QPointF(hx, h - 4))
            p.drawText(QPointF(min(hx + 4, w - 60), h - 4), f"{self._hover}")

        # playhead
        x = self._x_for(self._current)
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawLine(QPointF(x, 16), QPointF(x, h - 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT))
        p.drawPolygon(QPolygonF([QPointF(x - 6, 14), QPointF(x + 6, 14), QPointF(x, 22)]))

    # -- mouse ---------------------------------------------------------------
    def mousePressEvent(self, e: QMouseEvent) -> None:
        if self._count and e.button() == Qt.MouseButton.LeftButton:
            self.seekRequested.emit(self._idx_for(e.position().x()))

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if not self._count:
            return
        idx = self._idx_for(e.position().x())
        self._hover = idx
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.seekRequested.emit(idx)
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hover = None
        self.update()


class Timeline(QWidget):
    """Bar + transport. Emits intents; the main window owns playback state."""
    seekRequested = Signal(int)
    playToggled = Signal()
    keyframeToggleRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._count = 0
        self._fps = 25.0
        self._keyframes: list[int] = []
        self._current = 0

        self.bar = TimelineBar()
        self.bar.seekRequested.connect(self.seekRequested)

        st = self.style()

        def btn(icon, tip, slot):
            b = QToolButton()
            b.setIcon(st.standardIcon(icon))
            b.setToolTip(tip)
            b.clicked.connect(slot)
            b.setAutoRaise(False)
            return b

        P = QStyle.StandardPixmap
        self.btn_start = btn(P.SP_MediaSkipBackward, "В начало (Home)", lambda: self.seekRequested.emit(0))
        self.btn_prev_key = btn(P.SP_ArrowLeft, "Предыдущий ключевой кадр (Shift+K)", self.goto_prev_keyframe)
        self.btn_back = btn(P.SP_MediaSeekBackward, "Кадр назад (←)", lambda: self.step(-1))
        self.btn_play = btn(P.SP_MediaPlay, "Воспроизведение / пауза (Пробел)", lambda: self.playToggled.emit())
        self.btn_fwd = btn(P.SP_MediaSeekForward, "Кадр вперёд (→)", lambda: self.step(1))
        self.btn_next_key = btn(P.SP_ArrowRight, "Следующий ключевой кадр (Ctrl+K)", self.goto_next_keyframe)
        self.btn_end = btn(P.SP_MediaSkipForward, "В конец (End)",
                           lambda: self.seekRequested.emit(max(0, self._count - 1)))

        self.btn_key = QToolButton()
        self.btn_key.setText("◆ Ключевой кадр")
        self.btn_key.setCheckable(True)
        self.btn_key.setToolTip("Отметить/снять ключевой кадр (K)")
        self.btn_key.clicked.connect(lambda: self.keyframeToggleRequested.emit())

        self.spin = QSpinBox()
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(90)
        self.spin.setToolTip("Номер кадра (с 0)")
        self.spin.valueChanged.connect(self._spin_changed)
        self._spin_guard = False

        self.lbl_time = QLabel("00:00.000 / 00:00.000")
        self.lbl_time.setObjectName("muted")
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("muted")

        row = QHBoxLayout()
        row.setContentsMargins(6, 2, 6, 2)
        for b in (self.btn_start, self.btn_prev_key, self.btn_back, self.btn_play,
                  self.btn_fwd, self.btn_next_key, self.btn_end):
            row.addWidget(b)
        row.addSpacing(12)
        row.addWidget(QLabel("Кадр:"))
        row.addWidget(self.spin)
        row.addWidget(self.lbl_count)
        row.addSpacing(12)
        row.addWidget(self.lbl_time)
        row.addStretch(1)
        row.addWidget(self.btn_key)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.bar)
        lay.addLayout(row)
        self.set_enabled(False)

    # -- state ---------------------------------------------------------------
    def set_enabled(self, on: bool) -> None:
        for w in (self.btn_start, self.btn_prev_key, self.btn_back, self.btn_play, self.btn_fwd,
                  self.btn_next_key, self.btn_end, self.btn_key, self.spin):
            w.setEnabled(on)

    def set_video(self, frame_count: int, fps: float) -> None:
        self._count, self._fps = frame_count, fps
        self.bar.set_video(frame_count, fps)
        self._spin_guard = True
        self.spin.setRange(0, max(0, frame_count - 1))
        self.spin.setValue(0)
        self._spin_guard = False
        self.lbl_count.setText(f"из {frame_count}")
        self.set_enabled(frame_count > 0)
        self.set_current(0)

    def set_frame_count(self, frame_count: int) -> None:
        """Container over-reported frames; shrink range without resetting position."""
        cur = min(self._current, frame_count - 1)
        self._count = frame_count
        self.bar.set_video(frame_count, self._fps)
        self.spin.setMaximum(max(0, frame_count - 1))
        self.lbl_count.setText(f"из {frame_count}")
        self.set_current(cur)

    def set_current(self, idx: int) -> None:
        self._current = idx
        self.bar.set_current(idx)
        self._spin_guard = True
        self.spin.setValue(idx)
        self._spin_guard = False
        total = self._count / self._fps if self._fps else 0
        self.lbl_time.setText(f"{format_time(idx / self._fps if self._fps else 0)} / {format_time(total)}")
        self.btn_key.setChecked(idx in self._keyframes)

    def set_processed(self, ranges: list[tuple[int, int]]) -> None:
        self.bar.set_processed(ranges)

    def set_scene_cuts(self, cuts: list[int]) -> None:
        self.bar.set_scene_cuts(cuts)

    def set_keyframes(self, frames: list[int]) -> None:
        self._keyframes = sorted(frames)
        self.bar.set_keyframes(self._keyframes)
        self.btn_key.setChecked(self._current in self._keyframes)

    def set_playing(self, playing: bool) -> None:
        P = QStyle.StandardPixmap
        self.btn_play.setIcon(self.style().standardIcon(P.SP_MediaPause if playing else P.SP_MediaPlay))

    # -- navigation ----------------------------------------------------------
    def step(self, delta: int) -> None:
        if self._count:
            self.seekRequested.emit(min(max(self._current + delta, 0), self._count - 1))

    def goto_prev_keyframe(self) -> None:
        prev = [k for k in self._keyframes if k < self._current]
        if prev:
            self.seekRequested.emit(prev[-1])

    def goto_next_keyframe(self) -> None:
        nxt = [k for k in self._keyframes if k > self._current]
        if nxt:
            self.seekRequested.emit(nxt[0])

    def _spin_changed(self, v: int) -> None:
        if not self._spin_guard:
            self.seekRequested.emit(v)
