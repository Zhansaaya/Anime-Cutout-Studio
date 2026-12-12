"""Right-side panel: video info, AI/processing settings, memory, hardware, models."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel, QPushButton,
                               QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from config.settings import MODELS_DIR, AppSettings
from core.video_loader import VideoInfo, format_time
from utils.hardware_detection import HardwareInfo, resolve_device

log = logging.getLogger(__name__)

RESOLUTIONS = [(0, "Оригинал"), (2048, "2048 px"), (1536, "1536 px"), (1024, "1024 px (рекоменд.)"),
               (768, "768 px"), (512, "512 px (быстро)")]
DEVICES = [("auto", "Авто (видеокарта, если доступна)"), ("cuda", "Видеокарта (CUDA / DirectML)"),
           ("cpu", "Только CPU")]


def load_model_registry() -> list[dict]:
    try:
        return json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))["models"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        log.error("Не удалось прочитать models/registry.json: %s", exc)
        return []


def _muted(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("muted")
    lbl.setWordWrap(True)
    return lbl


CHARACTER_MODES = [("all", "Все персонажи"), ("auto", "Главный персонаж (авто)"),
                   ("select", "Выбрать кликом")]


class SettingsPanel(QScrollArea):
    settingsChanged = Signal()
    characterModeChanged = Signal()
    applySelectionRequested = Signal()

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._hw: HardwareInfo | None = None
        self.setWidgetResizable(True)
        self.setMinimumWidth(300)
        body = QWidget()
        lay = QVBoxLayout(body)

        # --- video ------------------------------------------------------------
        g_video = QGroupBox("Видео")
        self.video_form = QFormLayout(g_video)
        self.lbl_file = _muted("—")
        self.lbl_res, self.lbl_fps, self.lbl_frames = QLabel("—"), QLabel("—"), QLabel("—")
        self.lbl_dur, self.lbl_codec, self.lbl_audio = QLabel("—"), QLabel("—"), QLabel("—")
        self.lbl_video_warn = QLabel("")
        self.lbl_video_warn.setObjectName("warning")
        self.lbl_video_warn.setWordWrap(True)
        for name, w in (("Файл", self.lbl_file), ("Разрешение", self.lbl_res), ("FPS", self.lbl_fps),
                        ("Кадров", self.lbl_frames), ("Длительность", self.lbl_dur),
                        ("Кодек", self.lbl_codec), ("Звук", self.lbl_audio)):
            self.video_form.addRow(name + ":", w)
        self.video_form.addRow(self.lbl_video_warn)
        lay.addWidget(g_video)

        # --- processing ---------------------------------------------------------
        g_ai = QGroupBox("AI-обработка")
        f = QFormLayout(g_ai)
        self.cmb_device = QComboBox()
        for key, label in DEVICES:
            self.cmb_device.addItem(label, key)
        self.cmb_device.setCurrentIndex(max(0, [k for k, _ in DEVICES].index(settings.device)))
        self.cmb_device.currentIndexChanged.connect(self._changed)
        self.lbl_device_eff = _muted("определение оборудования…")

        self.cmb_res = QComboBox()
        for val, label in RESOLUTIONS:
            self.cmb_res.addItem(label, val)
        idx = next((i for i, (v, _) in enumerate(RESOLUTIONS) if v == settings.processing_max_side), 3)
        self.cmb_res.setCurrentIndex(idx)
        self.cmb_res.setToolTip("Длинная сторона кадра при обработке нейросетью. "
                                "Итоговая маска всегда масштабируется до оригинального разрешения.\n"
                                "Если модель имеет фиксированный вход (ISNet-Anime — 1024 px), "
                                "используется размер модели.")
        self.cmb_res.currentIndexChanged.connect(self._changed)

        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 256)
        self.spin_batch.setValue(settings.batch_size)
        self.spin_batch.setToolTip("Сколько кадров обрабатывается за один проход")
        self.spin_batch.valueChanged.connect(self._changed)

        f.addRow("Устройство:", self.cmb_device)
        f.addRow("", self.lbl_device_eff)
        f.addRow("Разрешение обработки:", self.cmb_res)
        f.addRow("Пакет кадров:", self.spin_batch)
        lay.addWidget(g_ai)

        # --- characters -------------------------------------------------------
        g_char = QGroupBox("Персонажи")
        vc = QVBoxLayout(g_char)
        self.cmb_char = QComboBox()
        for key, label in CHARACTER_MODES:
            self.cmb_char.addItem(label, key)
        self.cmb_char.setCurrentIndex([k for k, _ in CHARACTER_MODES].index(settings.character_mode))
        self.cmb_char.currentIndexChanged.connect(self._char_changed)
        self.lbl_char = _muted("")
        self.btn_apply_sel = QPushButton("Применить выбор")
        self.btn_apply_sel.setToolTip("Отследить выбранного персонажа по всем сценам (быстро, без нейросети)")
        self.btn_apply_sel.clicked.connect(lambda: self.applySelectionRequested.emit())
        vc.addWidget(self.cmb_char)
        vc.addWidget(self.lbl_char)
        vc.addWidget(self.btn_apply_sel)
        lay.addWidget(g_char)
        self._update_char_hint()

        # --- quality ----------------------------------------------------------
        g_q = QGroupBox("Качество выделения")
        vq = QVBoxLayout(g_q)
        self.chk_detail = QCheckBox("Детальный режим (увеличение персонажа)")
        self.chk_detail.setToolTip("Нейросеть второй раз обрабатывает каждого персонажа крупным планом: "
                                   "чётче волосы и мелкие детали. Обработка в 2–3 раза дольше.")
        self.chk_cleanup = QCheckBox("Убирать крошки фона и мелкие дыры")
        self.chk_temporal = QCheckBox("Подавлять мерцание между кадрами")
        self.chk_temporal.setToolTip("Сравнивает маску с соседними кадрами по оптическому потоку. "
                                     "Через смену сцены сглаживание не переходит.")
        self.chk_edges = QCheckBox("Чёткие края по контуру рисунка")
        self.chk_edges.setToolTip("Подгоняет край маски к линиям исходного кадра в полном разрешении "
                                  "и делает его чётким, сохраняя тонкие пряди.")
        self.chk_details = QCheckBox("Сохранять глаза, рот и детали внутри персонажа")
        self.chk_details.setToolTip("Закрывает дыры на месте глаз/рта, если их цвет не похож на фон. "
                                    "Настоящие просветы фона (между рукой и телом) остаются.")
        self.chk_decon = QCheckBox("Очищать цвет краёв в предпросмотре")
        self.chk_decon.setToolTip("Убирает кайму старого фона на полупрозрачных краях — так же, как при экспорте")
        for chk, val in ((self.chk_detail, settings.detail_mode), (self.chk_cleanup, settings.refine_cleanup),
                         (self.chk_details, settings.refine_details),
                         (self.chk_temporal, settings.refine_temporal), (self.chk_edges, settings.refine_edges),
                         (self.chk_decon, settings.preview_decontaminate)):
            chk.setChecked(val)
            chk.toggled.connect(self._changed)
            vq.addWidget(chk)
        vq.addWidget(_muted("Изменения применятся при следующем нажатии «Обработать видео». "
                            "Готовые маски нейросети пересчитываются только при смене детального режима."))
        lay.addWidget(g_q)

        # --- memory -----------------------------------------------------------
        g_mem = QGroupBox("Память")
        fm = QFormLayout(g_mem)
        self.spin_cache = QSpinBox()
        self.spin_cache.setRange(64, 16384)
        self.spin_cache.setSingleStep(128)
        self.spin_cache.setSuffix(" МБ")
        self.spin_cache.setValue(settings.frame_cache_mb)
        self.spin_cache.setToolTip("Лимит RAM для кэша декодированных кадров предпросмотра. "
                                   "Видео целиком в память не загружается.")
        self.spin_cache.valueChanged.connect(self._changed)
        self.lbl_cache = _muted("")
        fm.addRow("Кэш кадров:", self.spin_cache)
        fm.addRow("", self.lbl_cache)
        lay.addWidget(g_mem)

        # --- hardware ---------------------------------------------------------
        g_hw = QGroupBox("Оборудование")
        vh = QVBoxLayout(g_hw)
        self.lbl_hw = _muted("определение…")
        vh.addWidget(self.lbl_hw)
        lay.addWidget(g_hw)

        # --- models -----------------------------------------------------------
        g_models = QGroupBox("Модели")
        vm = QVBoxLayout(g_models)
        self.lbl_models = _muted("")
        vm.addWidget(self.lbl_models)
        lay.addWidget(g_models)
        self.refresh_models()

        lay.addStretch(1)
        self.setWidget(body)

    # -- updates -------------------------------------------------------------
    def _changed(self) -> None:
        s = self.settings
        s.device = self.cmb_device.currentData()
        s.processing_max_side = int(self.cmb_res.currentData())
        s.batch_size = self.spin_batch.value()
        s.frame_cache_mb = self.spin_cache.value()
        s.detail_mode = self.chk_detail.isChecked()
        s.refine_cleanup = self.chk_cleanup.isChecked()
        s.refine_temporal = self.chk_temporal.isChecked()
        s.refine_edges = self.chk_edges.isChecked()
        s.refine_details = self.chk_details.isChecked()
        s.preview_decontaminate = self.chk_decon.isChecked()
        s.validate()
        s.save()
        self._update_device_label()
        self.settingsChanged.emit()

    def _char_changed(self) -> None:
        self.settings.character_mode = self.cmb_char.currentData()
        self.settings.save()
        self._update_char_hint()
        self.characterModeChanged.emit()

    def _update_char_hint(self) -> None:
        hints = {
            "all": "Остаются все персонажи, найденные нейросетью.",
            "auto": "В каждой сцене остаётся главный персонаж (самый крупный, ближе к центру).",
            "select": "Левый щелчок по персонажу в предпросмотре — выбрать (на любом кадре сцены), "
                      "правый — удалить точку. Затем «Применить выбор». "
                      "В сценах без щелчков остаются все. Персонажи, которые касаются друг друга, "
                      "выделяются вместе.",
        }
        self.lbl_char.setText(hints[self.settings.character_mode])

    def set_selection_pending(self, pending: bool) -> None:
        self.btn_apply_sel.setObjectName("primary" if pending else "")
        self.btn_apply_sel.style().unpolish(self.btn_apply_sel)
        self.btn_apply_sel.style().polish(self.btn_apply_sel)

    def set_video_info(self, info: VideoInfo | None) -> None:
        if info is None:
            for lbl in (self.lbl_file, self.lbl_res, self.lbl_fps, self.lbl_frames,
                        self.lbl_dur, self.lbl_codec, self.lbl_audio):
                lbl.setText("—")
            self.lbl_video_warn.setText("")
            return
        self.lbl_file.setText(Path(info.path).name)
        self.lbl_file.setToolTip(info.path)
        self.lbl_res.setText(info.resolution)
        self.lbl_fps.setText(f"{info.fps:.3f}".rstrip("0").rstrip("."))
        self.lbl_frames.setText(str(info.frame_count))
        self.lbl_dur.setText(format_time(info.duration))
        self.lbl_codec.setText(f"{info.codec} ({info.pix_fmt})")
        self.lbl_audio.setText(info.audio_codec if info.has_audio else "нет")
        warns = []
        if info.is_vfr:
            warns.append("Переменная частота кадров (VFR): позиции кадров могут быть неточными. "
                         "При экспорте будет использована постоянная частота.")
        if info.has_alpha:
            warns.append("Исходник уже содержит альфа-канал; предпросмотр показывает его без прозрачности.")
        self.lbl_video_warn.setText("\n".join(warns))

    def set_hardware(self, hw: HardwareInfo, alpha_support: dict[str, bool] | None = None) -> None:
        self._hw = hw
        lines = hw.summary_lines()
        if alpha_support:
            lines.append("Экспорт с альфой (ffmpeg): " + ", ".join(
                f"{k} {'✓' if ok else '✗'}" for k, ok in alpha_support.items()))
        self.lbl_hw.setText("\n".join(lines))
        self._update_device_label()

    def set_cache_usage(self, used_bytes: int, frames: int, limit_bytes: int | None = None) -> None:
        text = f"Занято {used_bytes / 1024**2:.0f} МБ, кадров: {frames}"
        if limit_bytes is not None and limit_bytes < self.settings.frame_cache_mb * 1024**2:
            text += f"\nЛимит снижен до {limit_bytes / 1024**2:.0f} МБ: мало свободной RAM"
        self.lbl_cache.setText(text)

    def _update_device_label(self) -> None:
        if self._hw is None:
            return
        dev, why = resolve_device(self.settings.device, self._hw)
        self.lbl_device_eff.setText(f"Будет использовано: {dev.upper()} — {why}")

    def refresh_models(self) -> None:
        rows = []
        for m in load_model_registry():
            present = (MODELS_DIR / m.get("file", "")).is_file()
            state = "найден" if present else "не загружен"
            rows.append(f"• {m.get('name')} — {state}\n  {m.get('role', '')}; лицензия {m.get('license', '?')};"
                        f" подключается на этапе {m.get('stage', '?')}")
        self.lbl_models.setText("\n".join(rows) if rows else "Реестр моделей не найден")
