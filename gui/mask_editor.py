"""Manual correction panel (stage 5): brush on/off, add/remove, size, hardness,
undo, reset, and copying the current frame's correction to a range of frames."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QRadioButton, QSlider, QSpinBox, QVBoxLayout)


class MaskEditorPanel(QGroupBox):
    brushToggled = Signal(bool)
    brushChanged = Signal()                 # size / hardness / mode
    undoRequested = Signal()
    resetFrameRequested = Signal()
    applyRangeRequested = Signal(int, int)  # first, last (inclusive)
    sceneRangeRequested = Signal()
    overlayToggled = Signal(bool)

    def __init__(self, size: int = 30, hardness: int = 70, parent=None) -> None:
        super().__init__("Ручная коррекция", parent)
        v = QVBoxLayout(self)

        self.btn_brush = QPushButton("🖌 Кисть (B)")
        self.btn_brush.setCheckable(True)
        self.btn_brush.setToolTip("Рисовать по маске в окне предпросмотра.\n"
                                  "Левая кнопка — выбранным режимом, правая — противоположным.\n"
                                  "Ctrl+перетаскивание — двигать изображение, колесо — масштаб.")
        self.btn_brush.toggled.connect(self.brushToggled)
        v.addWidget(self.btn_brush)

        modes = QHBoxLayout()
        self.rb_add = QRadioButton("Добавить (зелёная)")
        self.rb_remove = QRadioButton("Убрать (красная)")
        self.rb_add.setChecked(True)
        self._grp = QButtonGroup(self)
        self._grp.addButton(self.rb_add)
        self._grp.addButton(self.rb_remove)
        self.rb_add.toggled.connect(lambda _: self.brushChanged.emit())
        self.rb_add.setToolTip("Вернуть в маску то, что нейросеть потеряла (X — переключить)")
        self.rb_remove.setToolTip("Убрать из маски остатки фона (X — переключить)")
        modes.addWidget(self.rb_add)
        modes.addWidget(self.rb_remove)
        v.addLayout(modes)

        grid = QGridLayout()
        self.sl_size = QSlider(Qt.Orientation.Horizontal)
        self.sl_size.setRange(2, 300)
        self.sl_size.setValue(size)
        self.lbl_size = QLabel()
        self.sl_hard = QSlider(Qt.Orientation.Horizontal)
        self.sl_hard.setRange(0, 95)
        self.sl_hard.setValue(hardness)
        self.lbl_hard = QLabel()
        grid.addWidget(QLabel("Размер:"), 0, 0)
        grid.addWidget(self.sl_size, 0, 1)
        grid.addWidget(self.lbl_size, 0, 2)
        grid.addWidget(QLabel("Жёсткость:"), 1, 0)
        grid.addWidget(self.sl_hard, 1, 1)
        grid.addWidget(self.lbl_hard, 1, 2)
        v.addLayout(grid)
        self.sl_size.valueChanged.connect(self._sliders)
        self.sl_hard.valueChanged.connect(self._sliders)
        self.sl_size.setToolTip("Радиус кисти в пикселях видео ( [ и ] — меньше/больше )")
        self.sl_hard.setToolTip("0 — мягкий край кисти, 95 — почти жёсткий")
        self._sliders()

        row = QHBoxLayout()
        self.btn_undo = QPushButton("Отменить")
        self.btn_undo.setToolTip("Отменить последний мазок (Ctrl+Z)")
        self.btn_undo.clicked.connect(lambda: self.undoRequested.emit())
        self.btn_reset = QPushButton("Сбросить кадр")
        self.btn_reset.setToolTip("Удалить все ручные правки этого кадра")
        self.btn_reset.clicked.connect(lambda: self.resetFrameRequested.emit())
        row.addWidget(self.btn_undo)
        row.addWidget(self.btn_reset)
        v.addLayout(row)

        self.chk_overlay = QCheckBox("Подсвечивать правки")
        self.chk_overlay.setChecked(True)
        self.chk_overlay.toggled.connect(self.overlayToggled)
        v.addWidget(self.chk_overlay)

        rng = QGroupBox("Перенести правку кадра на диапазон")
        rg = QGridLayout(rng)
        self.sp_from = QSpinBox()
        self.sp_to = QSpinBox()
        for sp in (self.sp_from, self.sp_to):
            sp.setRange(0, 0)
        btn_scene = QPushButton("Текущая сцена")
        btn_scene.clicked.connect(lambda: self.sceneRangeRequested.emit())
        self.btn_apply = QPushButton("Применить к диапазону")
        self.btn_apply.setToolTip("Скопировать правки текущего кадра на кадры диапазона.\n"
                                  "Удобно для неподвижных предметов фона (столбы, рамки).\n"
                                  "Уже сделанные правки на тех кадрах сохраняются — побеждает более сильная.")
        self.btn_apply.clicked.connect(lambda: self.applyRangeRequested.emit(
            min(self.sp_from.value(), self.sp_to.value()), max(self.sp_from.value(), self.sp_to.value())))
        rg.addWidget(QLabel("с кадра"), 0, 0)
        rg.addWidget(self.sp_from, 0, 1)
        rg.addWidget(QLabel("по"), 0, 2)
        rg.addWidget(self.sp_to, 0, 3)
        rg.addWidget(btn_scene, 1, 0, 1, 2)
        rg.addWidget(self.btn_apply, 1, 2, 1, 2)
        v.addWidget(rng)

        hint = QLabel("Правки хранятся отдельно и не пропадают при повторной обработке видео.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        v.addWidget(hint)

    def _sliders(self) -> None:
        self.lbl_size.setText(f"{self.sl_size.value()} px")
        self.lbl_hard.setText(f"{self.sl_hard.value()}%")
        self.brushChanged.emit()

    # -- state -------------------------------------------------------------------
    @property
    def add_mode(self) -> bool:
        return self.rb_add.isChecked()

    def toggle_mode(self) -> None:
        (self.rb_remove if self.add_mode else self.rb_add).setChecked(True)

    @property
    def radius(self) -> int:
        return self.sl_size.value()

    @property
    def hardness(self) -> float:
        return self.sl_hard.value() / 100.0

    def change_size(self, factor: float) -> None:
        self.sl_size.setValue(int(round(min(300, max(2, self.sl_size.value() * factor)))))

    def set_frame_count(self, n: int) -> None:
        for sp in (self.sp_from, self.sp_to):
            sp.setRange(0, max(0, n - 1))

    def set_range(self, a: int, b: int) -> None:
        self.sp_from.setValue(a)
        self.sp_to.setValue(b)
