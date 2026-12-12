"""Video editor page: preview + transport, editing tools, filmstrip, timeline, property panel."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QThread, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressDialog,
                               QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QStyle, QToolButton,
                               QVBoxLayout, QWidget)

from config.settings import OUTPUT_DIR, TEMP_DIR
from core.edit_render import FORMATS, RESOLUTIONS, RenderError, TimelineRenderer, extract_audio, output_size, \
    render_timeline_audio
from core.edit_timeline import EditError, Timeline
from core.mask_store import MaskSet
from core.media_cache import waveform_peaks
from core.video_loader import VideoInfo, format_time
from gui.editor.filmstrip import FilmStrip
from gui.editor.timeline_view import EditorTimeline
from gui.editor.workers import EditorFrameWorker, ThumbnailWorker
from gui.video_preview import VideoPreview
from utils.project_manager import file_fingerprint

log = logging.getLogger(__name__)
SPEEDS = [0.25, 0.5, 1.0, 1.5, 2.0]
QUALITIES = [("high", "Высокое"), ("medium", "Среднее"), ("small", "Компактный файл")]


class MaskProvider:
    """MaskSet of any source video — the same folders the cut-out module uses (temp/<id>)."""

    def __init__(self) -> None:
        self._cache: dict[str, MaskSet] = {}

    def __call__(self, path: str, frame_count: int | None = None) -> MaskSet | None:
        ms = self._cache.get(path)
        if ms is None:
            try:
                fid = file_fingerprint(path)["partial_sha256"][:16]
            except OSError:
                return None
            if frame_count is None:
                return None
            ms = self._cache[path] = MaskSet(TEMP_DIR / fid, frame_count)
        return ms

    def forget(self) -> None:
        self._cache.clear()


class EditExportThread(QThread):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, renderer: TimelineRenderer, out: Path, parent=None) -> None:
        super().__init__(parent)
        self.renderer, self.out = renderer, out
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            res = self.renderer.render(self.out, lambda d, t: self.progress.emit(d, t), lambda: self._stop)
            self.done.emit(res)
        except RenderError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            log.exception("Ошибка экспорта монтажа")
            self.failed.emit(f"Ошибка экспорта: {exc}\nПодробности в логе.")


class FullscreenPreview(QWidget):
    def __init__(self, on_key, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Просмотр")
        self.preview = VideoPreview()
        self.on_key = on_key
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.preview)
        self.setStyleSheet("background: black;")

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            self.on_key(e)


class EditorPage(QWidget):
    changed = Signal()                                   # timeline edited (project becomes dirty)
    removeBackgroundRequested = Signal(object)           # list of (path, start, end)
    exported = Signal(object)                            # RenderResult + format info (for history)

    def __init__(self, ffmpeg, settings, parent=None) -> None:
        super().__init__(parent)
        self.ff, self.settings = ffmpeg, settings
        self.tl = Timeline()
        self.masks = MaskProvider()
        self.current = 0
        self._requested = -1
        self.playing = False
        self.speed = 1.0
        self._clock = QElapsedTimer()
        self._play_start = 0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self.selected_frames: list[int] = []
        self.fullscreen: FullscreenPreview | None = None
        self.export_thread: EditExportThread | None = None

        self.worker = EditorFrameWorker(ffmpeg, self)
        self.worker.frameReady.connect(self._on_frame)
        self.worker.start()
        self.thumbs = ThumbnailWorker(ffmpeg, 72, self)
        self.thumbs.thumbReady.connect(self._on_thumb)
        self.thumbs.start()
        self._thumb_repaint = False

        self._build()
        self._build_actions()
        self.refresh()

    # ======================================================================
    # UI
    # ======================================================================
    def _build(self) -> None:
        P = QStyle.StandardPixmap
        st = self.style()

        def tb(icon_or_text, tip, slot, shortcut_hint=""):
            b = QToolButton()
            if isinstance(icon_or_text, str):
                b.setText(icon_or_text)
            else:
                b.setIcon(st.standardIcon(icon_or_text))
            b.setToolTip(tip + (f" ({shortcut_hint})" if shortcut_hint else ""))
            b.clicked.connect(slot)
            return b

        # --- preview + transport ---------------------------------------------------
        self.preview = VideoPreview()
        self.preview.clear("Видеоредактор: добавьте видео из «Медиатеки» или перетащите файл в окно")
        self.btn_play = tb(P.SP_MediaPlay, "Воспроизведение / пауза", self.toggle_play, "Пробел")
        transport = QHBoxLayout()
        for w in (tb(P.SP_MediaSkipBackward, "В начало", lambda: self.seek(0), "Home"),
                  tb(P.SP_MediaSeekBackward, "Кадр назад", lambda: self.step(-1), "←"),
                  self.btn_play,
                  tb(P.SP_MediaStop, "Стоп (в начало)", self.stop),
                  tb(P.SP_MediaSeekForward, "Кадр вперёд", lambda: self.step(1), "→"),
                  tb(P.SP_MediaSkipForward, "В конец", lambda: self.seek(self.tl.total_frames - 1), "End")):
            transport.addWidget(w)
        self.cmb_speed = QComboBox()
        for s in SPEEDS:
            self.cmb_speed.addItem(f"{s:g}×", s)
        self.cmb_speed.setCurrentIndex(SPEEDS.index(1.0))
        self.cmb_speed.currentIndexChanged.connect(self._speed_changed)
        self.cmb_speed.setToolTip("Скорость воспроизведения (только просмотр, на экспорт не влияет)")
        transport.addWidget(self.cmb_speed)
        self.lbl_time = QLabel("00:00.000 / 00:00.000")
        self.lbl_time.setObjectName("muted")
        transport.addSpacing(10)
        transport.addWidget(self.lbl_time)
        transport.addStretch(1)
        self.chk_bgprev = QCheckBox("Показать удаление фона")
        self.chk_bgprev.setToolTip("Предпросмотр с удалённым фоном (нужны маски — кнопка «Удалить фон» справа)")
        self.chk_bgprev.toggled.connect(self._bg_preview_changed)
        transport.addWidget(self.chk_bgprev)
        transport.addWidget(tb("⛶", "Во весь экран (Esc — выход)", self.show_fullscreen, "F11"))

        # --- tools -----------------------------------------------------------------
        tools = QHBoxLayout()
        self.tool_buttons = []
        for text, tip, slot, sc in (
                ("✂ Разрезать", "Разрезать фрагмент в позиции курсора", self.split, "S"),
                ("⇤ Обрезать начало", "Удалить всё ДО курсора", self.trim_start, "Q"),
                ("⇥ Обрезать конец", "Удалить всё ПОСЛЕ курсора (кадр под курсором остаётся)", self.trim_end, "W"),
                ("[ Начало", "Начало выделения в позиции курсора", self.mark_in, "I"),
                ("] Конец", "Конец выделения в позиции курсора", self.mark_out, "O"),
                ("🗑 Удалить", "Удалить выделенный участок / выбранные кадры и склеить остальное",
                 self.delete_selection, "Del"),
                ("✔ Оставить выделенное", "Удалить всё, кроме выделенного участка", self.keep_selection, ""),
                ("↶", "Отменить", self.undo, "Ctrl+Z"),
                ("↷", "Повторить", self.redo, "Ctrl+Y")):
            b = tb(text, tip, slot, sc)
            tools.addWidget(b)
            self.tool_buttons.append(b)
        tools.addSpacing(12)
        tools.addWidget(QLabel("Кадр:"))
        self.sp_frame = QSpinBox()
        self.sp_frame.setKeyboardTracking(False)
        self.sp_frame.setToolTip("Точный переход к кадру монтажа")
        self.sp_frame.valueChanged.connect(lambda v: self.seek(v) if v != self.current else None)
        tools.addWidget(self.sp_frame)
        tools.addWidget(QLabel("мс:"))
        self.sp_ms = QDoubleSpinBox()
        self.sp_ms.setDecimals(0)
        self.sp_ms.setRange(0, 10 ** 9)
        self.sp_ms.setKeyboardTracking(False)
        self.sp_ms.setToolTip("Точный переход по времени в миллисекундах")
        self.sp_ms.valueChanged.connect(self._ms_changed)
        tools.addWidget(self.sp_ms)
        tools.addStretch(1)
        self.lbl_sel = QLabel("")
        self.lbl_sel.setObjectName("muted")
        tools.addWidget(self.lbl_sel)
        zoom_out = tb("−", "Уменьшить масштаб таймлайна", lambda: self.timeline.canvas.zoom(0.7), "Ctrl+колесо")
        zoom_in = tb("+", "Увеличить масштаб таймлайна", lambda: self.timeline.canvas.zoom(1.4), "Ctrl+колесо")
        fit = tb("↔", "Весь монтаж в окне", lambda: self.timeline.canvas.fit())
        for w in (zoom_out, zoom_in, fit):
            tools.addWidget(w)

        self.filmstrip = FilmStrip()
        self.filmstrip.thumb_source = self._thumb_for
        self.filmstrip.seekRequested.connect(self.seek)
        self.filmstrip.framesSelected.connect(self._frames_selected)
        self.timeline = EditorTimeline()
        c = self.timeline.canvas
        c.thumb_source = self._thumb_for
        c.seekRequested.connect(self.seek)
        c.selectionChanged.connect(self._selection_changed)
        c.segmentSelected.connect(self._segment_selected)
        c.segmentMoved.connect(self._segment_moved)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 6, 6)
        lv.addWidget(self.preview, 1)
        lv.addLayout(transport)
        lv.addLayout(tools)
        lv.addWidget(self.filmstrip)
        lv.addWidget(self.timeline)

        # --- right panel -------------------------------------------------------------
        self.panel = self._build_panel()
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.panel)
        split.setStretchFactor(0, 1)
        split.setSizes([1100, 340])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    def _build_panel(self) -> QScrollArea:
        body = QWidget()
        v = QVBoxLayout(body)

        g = QGroupBox("Свойства видео")
        self.lbl_props = QLabel("—")
        self.lbl_props.setWordWrap(True)
        self.lbl_props.setObjectName("muted")
        QVBoxLayout(g).addWidget(self.lbl_props)
        v.addWidget(g)

        g = QGroupBox("Выбранный фрагмент")
        f = QFormLayout(g)
        self.lbl_seg = QLabel("Щёлкните по фрагменту на таймлайне")
        self.lbl_seg.setWordWrap(True)
        self.lbl_seg.setObjectName("muted")
        f.addRow(self.lbl_seg)
        self.sp_in, self.sp_out = QSpinBox(), QSpinBox()
        for sp in (self.sp_in, self.sp_out):
            sp.setRange(0, 10 ** 7)
            sp.setKeyboardTracking(False)
        self.sp_in.setToolTip("Первый кадр фрагмента в исходном видео")
        self.sp_out.setToolTip("Последний кадр фрагмента в исходном видео (включительно)")
        f.addRow("Начало (кадр исх.):", self.sp_in)
        f.addRow("Конец (кадр исх.):", self.sp_out)
        row = QHBoxLayout()
        b_apply = QPushButton("Применить")
        b_apply.clicked.connect(self._apply_segment_bounds)
        b_left = QPushButton("◀")
        b_left.setToolTip("Переместить фрагмент левее")
        b_left.clicked.connect(lambda: self._move_selected(-1))
        b_right = QPushButton("▶")
        b_right.setToolTip("Переместить фрагмент правее")
        b_right.clicked.connect(lambda: self._move_selected(1))
        b_del = QPushButton("Удалить")
        b_del.clicked.connect(self._delete_selected_segment)
        for b in (b_apply, b_left, b_right, b_del):
            row.addWidget(b)
        f.addRow(row)
        self.grp_seg = g
        v.addWidget(g)

        g = QGroupBox("Звук")
        f = QFormLayout(g)
        self.chk_remove = QCheckBox("Убрать звук полностью")
        self.chk_mute = QCheckBox("Без звука (тихая дорожка)")
        self.sl_vol = QSlider(Qt.Orientation.Horizontal)
        self.sl_vol.setRange(0, 200)
        self.lbl_vol = QLabel()
        vr = QHBoxLayout()
        vr.addWidget(self.sl_vol, 1)
        vr.addWidget(self.lbl_vol)
        f.addRow(self.chk_remove)
        f.addRow(self.chk_mute)
        f.addRow("Громкость:", vr)
        self.chk_remove.toggled.connect(lambda on: self._set_audio("remove", on))
        self.chk_mute.toggled.connect(lambda on: self._set_audio("mute", on))
        self.sl_vol.valueChanged.connect(lambda val: self._set_audio("volume", val / 100, checkpoint=False))
        self.sl_vol.sliderPressed.connect(self.tl_checkpoint)
        b_ext = QPushButton("Извлечь звук…")
        b_ext.setToolTip("Сохранить звук монтажа (или исходного видео) в WAV / MP3 / M4A")
        b_ext.clicked.connect(self.extract_audio)
        f.addRow(b_ext)
        self.lbl_ext = QLabel("Внешний звук: нет")
        self.lbl_ext.setWordWrap(True)
        self.lbl_ext.setObjectName("muted")
        f.addRow(self.lbl_ext)
        er = QHBoxLayout()
        b_imp = QPushButton("Импорт аудио…")
        b_imp.clicked.connect(self.import_audio)
        b_clr = QPushButton("Убрать")
        b_clr.clicked.connect(lambda: self._set_audio("external_path", ""))
        er.addWidget(b_imp)
        er.addWidget(b_clr)
        f.addRow(er)
        self.sp_ext_off = QDoubleSpinBox()
        self.sp_ext_off.setRange(-3600, 3600)
        self.sp_ext_off.setDecimals(3)
        self.sp_ext_off.setSuffix(" с")
        self.sp_ext_off.setToolTip("Сдвиг внешнего звука относительно начала монтажа (синхронизация)")
        self.sp_ext_off.valueChanged.connect(lambda val: self._set_audio("external_offset", val, checkpoint=False))
        f.addRow("Сдвиг:", self.sp_ext_off)
        self.sl_ext_vol = QSlider(Qt.Orientation.Horizontal)
        self.sl_ext_vol.setRange(0, 200)
        self.sl_ext_vol.valueChanged.connect(lambda val: self._set_audio("external_volume", val / 100,
                                                                         checkpoint=False))
        f.addRow("Громкость внеш.:", self.sl_ext_vol)
        self.cmb_ext_mode = QComboBox()
        self.cmb_ext_mode.addItem("Смешать с исходным", "mix")
        self.cmb_ext_mode.addItem("Заменить исходный", "replace")
        self.cmb_ext_mode.currentIndexChanged.connect(
            lambda _: self._set_audio("external_mode", self.cmb_ext_mode.currentData()))
        f.addRow("Режим:", self.cmb_ext_mode)
        v.addWidget(g)

        g = QGroupBox("Удаление фона (ИИ)")
        f = QFormLayout(g)
        self.chk_bg = QCheckBox("Удалить фон в монтаже")
        self.chk_bg.setToolTip("Используются те же нейросеть и маски, что на странице «Удаление фона»")
        self.chk_bg.toggled.connect(lambda on: self._set_bg("enabled", on))
        f.addRow(self.chk_bg)
        self.cmb_bg = QComboBox()
        self.cmb_bg.addItem("Прозрачный фон (WebM / MOV)", "transparent")
        self.cmb_bg.addItem("Цвет", "color")
        self.cmb_bg.addItem("Картинка", "image")
        self.cmb_bg.currentIndexChanged.connect(lambda _: self._set_bg("mode", self.cmb_bg.currentData()))
        f.addRow("Новый фон:", self.cmb_bg)
        br = QHBoxLayout()
        self.btn_bg_color = QPushButton("Цвет…")
        self.btn_bg_color.clicked.connect(self._pick_bg_color)
        self.btn_bg_img = QPushButton("Картинка…")
        self.btn_bg_img.clicked.connect(self._pick_bg_image)
        br.addWidget(self.btn_bg_color)
        br.addWidget(self.btn_bg_img)
        f.addRow(br)
        self.lbl_bg = QLabel("")
        self.lbl_bg.setWordWrap(True)
        self.lbl_bg.setObjectName("muted")
        f.addRow(self.lbl_bg)
        self.btn_bg_run = QPushButton("Удалить фон (нужные кадры)")
        self.btn_bg_run.setObjectName("primary")
        self.btn_bg_run.setToolTip("Запустить нейросеть только для кадров, которые есть в монтаже и ещё не обработаны")
        self.btn_bg_run.clicked.connect(self.request_background_removal)
        f.addRow(self.btn_bg_run)
        v.addWidget(g)

        g = QGroupBox("Экспорт")
        f = QFormLayout(g)
        self.cmb_fmt = QComboBox()
        for k, (label, _) in FORMATS.items():
            self.cmb_fmt.addItem(label, k)
        self.cmb_res = QComboBox()
        for k, label in (("original", "Оригинал"), ("1080", "1080p"), ("720", "720p"), ("480", "480p")):
            self.cmb_res.addItem(label, k)
        self.cmb_fps = QComboBox()
        for val, label in ((0.0, "Как в исходнике"), (24.0, "24"), (25.0, "25"), (30.0, "30"), (50.0, "50"),
                           (60.0, "60")):
            self.cmb_fps.addItem(label, val)
        self.cmb_q = QComboBox()
        for k, label in QUALITIES:
            self.cmb_q.addItem(label, k)
        self.sp_vbr = QSpinBox()
        self.sp_vbr.setRange(0, 200000)
        self.sp_vbr.setSingleStep(500)
        self.sp_vbr.setSpecialValueText("авто (по качеству)")
        self.sp_vbr.setSuffix(" кбит/с")
        self.cmb_abr = QComboBox()
        for val in (96, 128, 192, 256, 320):
            self.cmb_abr.addItem(f"{val} кбит/с", val)
        self.ed_folder = QLineEdit()
        b_folder = QPushButton("…")
        b_folder.setFixedWidth(32)
        b_folder.clicked.connect(self._pick_folder)
        fr = QHBoxLayout()
        fr.addWidget(self.ed_folder, 1)
        fr.addWidget(b_folder)
        self.ed_name = QLineEdit()
        f.addRow("Формат:", self.cmb_fmt)
        f.addRow("Разрешение:", self.cmb_res)
        f.addRow("FPS:", self.cmb_fps)
        f.addRow("Качество:", self.cmb_q)
        f.addRow("Битрейт видео:", self.sp_vbr)
        f.addRow("Битрейт звука:", self.cmb_abr)
        f.addRow("Папка:", fr)
        f.addRow("Имя файла:", self.ed_name)
        for w in (self.cmb_fmt, self.cmb_res, self.cmb_fps, self.cmb_q, self.cmb_abr):
            w.currentIndexChanged.connect(self._export_settings_changed)
        self.sp_vbr.valueChanged.connect(self._export_settings_changed)
        self.ed_folder.editingFinished.connect(self._export_settings_changed)
        self.ed_name.editingFinished.connect(self._export_settings_changed)
        self.btn_export = QPushButton("⬇ Экспортировать видео")
        self.btn_export.setObjectName("primary")
        self.btn_export.clicked.connect(self.export)
        f.addRow(self.btn_export)
        v.addWidget(g)
        v.addStretch(1)

        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setMinimumWidth(320)
        sa.setWidget(body)
        return sa

    def _build_actions(self) -> None:
        """Shortcuts active only while the editor page has focus (the cut-out page has its own)."""
        self.page_actions: list[QAction] = []
        for sc, slot in (("Space", self.toggle_play), ("Left", lambda: self.step(-1)),
                         ("Right", lambda: self.step(1)), ("Shift+Left", lambda: self.step(-10)),
                         ("Shift+Right", lambda: self.step(10)), ("Home", lambda: self.seek(0)),
                         ("End", lambda: self.seek(self.tl.total_frames - 1)), ("S", self.split),
                         ("Q", self.trim_start), ("W", self.trim_end), ("I", self.mark_in), ("O", self.mark_out),
                         ("Delete", self.delete_selection), ("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                         ("Ctrl+Shift+Z", self.redo), ("F11", self.show_fullscreen)):
            a = QAction(self)
            a.setShortcut(QKeySequence(sc))
            a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            a.triggered.connect(slot)
            self.addAction(a)
            self.page_actions.append(a)

    # ======================================================================
    # Model ↔ UI
    # ======================================================================
    def set_timeline(self, tl: Timeline) -> None:
        self.pause()
        self.tl = tl
        self.masks.forget()
        self.current = 0
        self._requested = -1
        self.timeline.canvas.set_timeline(tl)
        self.filmstrip.set_timeline(tl)
        self.timeline.canvas.clear_thumb_cache()
        self.filmstrip.clear_pixmaps()
        self._load_waveforms()
        self.refresh()
        QTimer.singleShot(50, self.timeline.canvas.fit)
        self._request(0)

    def add_video(self, info: VideoInfo, append: bool = True) -> None:
        first = not self.tl.segments
        self.tl.add_source(info, append=append)
        self._load_waveforms()
        self.refresh(edited=True)
        if first:
            QTimer.singleShot(50, self.timeline.canvas.fit)
            self._request(0)

    def _load_waveforms(self) -> None:
        for path in self.tl.sources:
            if path not in self.timeline.canvas.waveforms:
                self.timeline.canvas.waveforms[path] = waveform_peaks(path, self.ff) \
                    if self.tl.sources[path].has_audio else None

    def tl_checkpoint(self) -> None:
        self.tl.checkpoint()

    def refresh(self, edited: bool = False) -> None:
        tl = self.tl
        n = tl.total_frames
        has = n > 0
        self.sp_frame.blockSignals(True)
        self.sp_frame.setRange(0, max(0, n - 1))
        self.sp_frame.setValue(min(self.current, max(0, n - 1)))
        self.sp_frame.blockSignals(False)
        for b in self.tool_buttons:
            b.setEnabled(has)
        self.btn_export.setEnabled(has)
        if self.current >= n:
            self.current = max(0, n - 1)
        if has:
            w, h = tl.base_size
            segs = len(tl.segments)
            srcs = len({s.source for s in tl.segments})
            self.lbl_props.setText(
                f"Длительность: {format_time(tl.duration)} ({n} кадров)\nРазрешение: {w}×{h}, {tl.fps:.3f} fps\n"
                f"Фрагментов: {segs}, исходных видео: {srcs}\n"
                + "\n".join(f"• {Path(p).name}: {m.width}×{m.height}, {m.fps:.2f} fps, "
                            f"{format_time(m.duration)}, звук: {'да' if m.has_audio else 'нет'}"
                            for p, m in tl.sources.items()))
        else:
            self.lbl_props.setText("Монтаж пуст")
            self.preview.clear("Видеоредактор: добавьте видео из «Медиатеки» или перетащите файл в окно")
        self._sync_panels()
        self.timeline.canvas.update()
        self.timeline._sync_scroll()
        self.filmstrip.update()
        self._update_time_label()
        self._update_bg_status()
        if edited:
            self.changed.emit()

    def _sync_panels(self) -> None:
        a, b, e = self.tl.audio, self.tl.background, self.tl.export
        widgets = (self.chk_remove, self.chk_mute, self.sl_vol, self.sp_ext_off, self.sl_ext_vol, self.cmb_ext_mode,
                   self.chk_bg, self.cmb_bg, self.cmb_fmt, self.cmb_res, self.cmb_fps, self.cmb_q, self.sp_vbr,
                   self.cmb_abr, self.ed_folder, self.ed_name)
        for w in widgets:
            w.blockSignals(True)
        self.chk_remove.setChecked(a.remove)
        self.chk_mute.setChecked(a.mute)
        self.sl_vol.setValue(int(round(a.volume * 100)))
        self.lbl_vol.setText(f"{int(round(a.volume * 100))}%")
        self.lbl_ext.setText(f"Внешний звук: {Path(a.external_path).name}" if a.external_path else "Внешний звук: нет")
        self.sp_ext_off.setValue(a.external_offset)
        self.sl_ext_vol.setValue(int(round(a.external_volume * 100)))
        self.cmb_ext_mode.setCurrentIndex(0 if a.external_mode == "mix" else 1)
        self.chk_bg.setChecked(b.enabled)
        self.cmb_bg.setCurrentIndex(["transparent", "color", "image"].index(b.mode))
        self.btn_bg_color.setStyleSheet(f"QPushButton {{ border-left: 14px solid {b.color}; }}")
        self.cmb_fmt.setCurrentIndex(max(0, list(FORMATS).index(e.format) if e.format in FORMATS else 0))
        self.cmb_res.setCurrentIndex(max(0, list(RESOLUTIONS).index(e.resolution)
                                         if e.resolution in RESOLUTIONS else 0))
        fps_vals = [self.cmb_fps.itemData(i) for i in range(self.cmb_fps.count())]
        self.cmb_fps.setCurrentIndex(fps_vals.index(e.fps) if e.fps in fps_vals else 0)
        self.cmb_q.setCurrentIndex([k for k, _ in QUALITIES].index(e.quality) if e.quality in dict(QUALITIES) else 0)
        self.sp_vbr.setValue(e.video_bitrate_kbps)
        abr = [self.cmb_abr.itemData(i) for i in range(self.cmb_abr.count())]
        self.cmb_abr.setCurrentIndex(abr.index(e.audio_bitrate_kbps) if e.audio_bitrate_kbps in abr else 2)
        self.ed_folder.setText(e.folder or str(OUTPUT_DIR))
        if not e.filename and self.tl.segments:
            e.filename = Path(self.tl.segments[0].source).stem + "_edit"
        self.ed_name.setText(e.filename)
        for w in widgets:
            w.blockSignals(False)
        seg_i = self.timeline.canvas.sel_segment
        self.grp_seg.setEnabled(0 <= seg_i < len(self.tl.segments))
        if 0 <= seg_i < len(self.tl.segments):
            s = self.tl.segments[seg_i]
            m = self.tl.sources[s.source]
            self.lbl_seg.setText(f"№{seg_i + 1}: {Path(s.source).name}\n"
                                 f"{format_time(s.start / m.fps)} – {format_time(s.end / m.fps)} "
                                 f"({s.length} кадров, {s.length / m.fps * 1000:.0f} мс)")
            for sp in (self.sp_in, self.sp_out):
                sp.blockSignals(True)
                sp.setRange(0, m.frame_count - 1)
            self.sp_in.setValue(s.start)
            self.sp_out.setValue(s.end - 1)
            for sp in (self.sp_in, self.sp_out):
                sp.blockSignals(False)

    def _update_time_label(self) -> None:
        tl = self.tl
        if not tl.segments:
            self.lbl_time.setText("00:00.000 / 00:00.000")
            return
        self.lbl_time.setText(f"{format_time(self.current / tl.fps)} / {format_time(tl.duration)}   "
                              f"кадр {self.current} из {tl.total_frames}")
        self.sp_ms.blockSignals(True)
        self.sp_ms.setValue(round(tl.frames_to_ms(self.current)))
        self.sp_ms.blockSignals(False)

    # ======================================================================
    # Playback
    # ======================================================================
    def seek(self, t: int) -> None:
        if not self.tl.segments:
            return
        t = min(max(0, int(t)), self.tl.total_frames - 1)
        if self.playing:
            self._play_start = t
            self._clock.restart()
        self._request(t)

    def _request(self, t: int) -> None:
        if not self.tl.segments:
            return
        t = min(max(0, t), self.tl.total_frames - 1)
        seg, idx = self.tl.source_frame(t)
        self._requested = t
        self.worker.request(t, seg.source, idx)

    def step(self, d: int) -> None:
        self.pause()
        self.seek(self.current + d)

    def toggle_play(self) -> None:
        self.pause() if self.playing else self.play()

    def play(self) -> None:
        if not self.tl.segments:
            return
        if self.current >= self.tl.total_frames - 1:
            self.seek(0)
            self.current = 0
        self.playing = True
        self._play_start = self.current
        self._clock.start()
        self._timer.start(max(5, int(1000 / (self.tl.fps * self.speed) / 2)))
        self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))

    def pause(self) -> None:
        if self.playing:
            self.playing = False
            self._timer.stop()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))

    def stop(self) -> None:
        self.pause()
        self.seek(0)

    def _speed_changed(self) -> None:
        self.speed = self.cmb_speed.currentData()
        if self.playing:
            self._play_start = self.current
            self._clock.restart()
            self._timer.start(max(5, int(1000 / (self.tl.fps * self.speed) / 2)))

    def _tick(self) -> None:
        t = self._play_start + int(self._clock.elapsed() / 1000.0 * self.tl.fps * self.speed)
        if t >= self.tl.total_frames:
            self.seek(self.tl.total_frames - 1)
            self.pause()
            return
        if t != self.current and t != self._requested:
            self._request(t)

    def _on_frame(self, t: int, frame) -> None:
        try:
            self.current = t
            alpha = None
            if frame.ndim == 3 and frame.shape[2] == 4:           # transparent preview
                alpha = frame[..., 3].astype("float32") / 255.0
                frame = frame[..., :3].copy()
            mode = "checker" if alpha is not None else "original"
            if self.preview._mode != mode:
                self.preview._mode = mode                           # set without an extra redraw
            self.preview.set_frame(frame, alpha)
            if self.fullscreen is not None and self.fullscreen.isVisible():
                self.fullscreen.preview.set_mode("checker" if alpha is not None else "original")
                self.fullscreen.preview.set_frame(frame, alpha)
            self.timeline.canvas.set_current(t)
            self.filmstrip.set_current(t)
            self.sp_frame.blockSignals(True)
            self.sp_frame.setValue(t)
            self.sp_frame.blockSignals(False)
            self._update_time_label()
        finally:
            self.worker.ack()

    def show_fullscreen(self) -> None:
        if not self.tl.segments:
            return
        if self.fullscreen is None:
            self.fullscreen = FullscreenPreview(self._fullscreen_key)
        self.fullscreen.showFullScreen()
        self._requested = -1
        self._request(self.current)

    def _fullscreen_key(self, e) -> None:
        k = e.key()
        if k == Qt.Key.Key_Space:
            self.toggle_play()
        elif k == Qt.Key.Key_Left:
            self.step(-1)
        elif k == Qt.Key.Key_Right:
            self.step(1)

    def _bg_preview_changed(self) -> None:
        on = self.chk_bgprev.isChecked() and self.tl.background.enabled
        self.worker.renderer = TimelineRenderer(self.tl, self.ff, self._masks_for) if on else None
        self.worker.size = self.tl.base_size if on else None
        if self.chk_bgprev.isChecked() and not self.tl.background.enabled:
            self.chk_bg.setChecked(True)
            return
        self._requested = -1
        self._request(self.current)

    # ======================================================================
    # Thumbnails
    # ======================================================================
    def _thumb_for(self, path: str, idx: int):
        t = self.thumbs.cached(path, idx)
        if t is None:
            self.thumbs.request(path, idx)
        return t

    def _on_thumb(self, _path: str, _idx: int, _t) -> None:
        if not self._thumb_repaint:
            self._thumb_repaint = True
            QTimer.singleShot(80, self._repaint_thumbs)

    def _repaint_thumbs(self) -> None:
        self._thumb_repaint = False
        self.timeline.canvas.update()
        self.filmstrip.update()

    # ======================================================================
    # Editing
    # ======================================================================
    def _edit(self, fn, *args, msg: str = "") -> None:
        if not self.tl.segments:
            return
        self.pause()
        try:
            fn(*args)
        except EditError as exc:
            QMessageBox.warning(self, "Монтаж", str(exc))
            return
        self.filmstrip.clear_selection()
        if msg:
            self.window().statusBar().showMessage(msg, 3000)
        self.refresh(edited=True)
        self._requested = -1
        self._request(min(self.current, self.tl.total_frames - 1))

    def split(self) -> None:
        if not self.tl.split(self.current):
            self.window().statusBar().showMessage("Здесь уже граница фрагментов", 2000)
            return
        self.refresh(edited=True)

    def trim_start(self) -> None:
        t = self.current
        self._edit(self.tl.trim_start, t, msg=f"Удалено {t} кадров в начале")
        self.seek(0)

    def trim_end(self) -> None:
        t = self.current + 1
        self._edit(self.tl.trim_end, t, msg="Конец обрезан")

    def mark_in(self) -> None:
        c = self.timeline.canvas
        b = c.sel[1] if c.sel else self.tl.total_frames
        c.set_selection(self.current, max(b, self.current + 1))

    def mark_out(self) -> None:
        c = self.timeline.canvas
        a = c.sel[0] if c.sel else 0
        c.set_selection(min(a, self.current), self.current + 1)

    def delete_selection(self) -> None:
        if self.selected_frames:
            frames = list(self.selected_frames)
            self._edit(self.tl.delete_frames, frames, msg=f"Удалено кадров: {len(frames)}")
            return
        sel = self.timeline.canvas.sel
        if sel:
            a, b = sel
            self.timeline.canvas.set_selection(-1, -1)
            self._edit(self.tl.delete_range, a, b, msg=f"Удалён участок: {b - a} кадров")
            self.seek(a)
            return
        self._edit(self.tl.delete_frames, [self.current], msg=f"Удалён кадр {self.current}")

    def keep_selection(self) -> None:
        sel = self.timeline.canvas.sel
        if not sel:
            QMessageBox.information(self, "Монтаж", "Выделите участок на линейке таймлайна "
                                                    "(протяните мышью) или кнопками [ и ].")
            return
        self.timeline.canvas.set_selection(-1, -1)
        self._edit(self.tl.keep_range, sel[0], sel[1], msg="Оставлен выделенный участок")
        self.seek(0)

    def undo(self) -> None:
        if self.tl.undo():
            self.refresh(edited=True)
            self._requested = -1
            self._request(self.current)

    def redo(self) -> None:
        if self.tl.redo():
            self.refresh(edited=True)
            self._requested = -1
            self._request(self.current)

    def _frames_selected(self, frames) -> None:
        self.selected_frames = list(frames)
        self._update_sel_label()

    def _selection_changed(self, a: int, b: int) -> None:
        self._update_sel_label()

    def _update_sel_label(self) -> None:
        c = self.timeline.canvas
        if self.selected_frames:
            self.lbl_sel.setText(f"Выбрано кадров: {len(self.selected_frames)} (Del — удалить)")
        elif c.sel:
            a, b = c.sel
            self.lbl_sel.setText(f"Выделено {a}–{b - 1}: {b - a} кадров, "
                                 f"{(b - a) * 1000 / self.tl.fps:.0f} мс (Del — удалить)")
        else:
            self.lbl_sel.setText("")

    def _segment_selected(self, i: int) -> None:
        self._sync_panels()

    def _segment_moved(self, i: int, j: int) -> None:
        self._edit(self.tl.move_segment, i, j, msg=f"Фрагмент {i + 1} перемещён")

    def _move_selected(self, d: int) -> None:
        i = self.timeline.canvas.sel_segment
        j = i + d
        if 0 <= i < len(self.tl.segments) and 0 <= j < len(self.tl.segments):
            self.timeline.canvas.sel_segment = j
            self._edit(self.tl.move_segment, i, j)

    def _delete_selected_segment(self) -> None:
        i = self.timeline.canvas.sel_segment
        if 0 <= i < len(self.tl.segments):
            self.timeline.canvas.sel_segment = -1
            self._edit(self.tl.delete_segment, i, msg=f"Фрагмент {i + 1} удалён")

    def _apply_segment_bounds(self) -> None:
        i = self.timeline.canvas.sel_segment
        if 0 <= i < len(self.tl.segments):
            self._edit(self.tl.set_segment_bounds, i, self.sp_in.value(), self.sp_out.value() + 1)

    def _ms_changed(self, ms: float) -> None:
        if self.tl.segments:
            t = self.tl.ms_to_frame(ms)
            if t != self.current:
                self.seek(t)

    # ======================================================================
    # Audio
    # ======================================================================
    def _set_audio(self, name: str, value, checkpoint: bool = True) -> None:
        if checkpoint:
            self.tl.checkpoint()
        setattr(self.tl.audio, name, value)
        if name == "volume":
            self.lbl_vol.setText(f"{int(round(value * 100))}%")
        self.timeline.canvas.update()
        self._sync_panels() if checkpoint else None
        self.changed.emit()

    def import_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Внешний звук", "",
                                              "Аудио (*.mp3 *.wav *.m4a *.aac *.ogg *.flac *.opus);;"
                                              "Видео со звуком (*.mp4 *.mov *.mkv *.webm);;Все файлы (*)")
        if path:
            self._set_audio("external_path", path)

    def extract_audio(self) -> None:
        if not self.tl.segments:
            return
        default = Path(self.ed_folder.text() or OUTPUT_DIR) / (self.ed_name.text() or "audio")
        path, flt = QFileDialog.getSaveFileName(self, "Сохранить звук монтажа", str(default.with_suffix(".wav")),
                                                "WAV (*.wav);;MP3 (*.mp3);;M4A (*.m4a)")
        if not path:
            return
        out = Path(path)
        try:
            if out.suffix.lower() == ".wav":
                render_timeline_audio(self.tl, out, self.ff)
            else:
                tmp = out.with_suffix(".tmp.wav")
                render_timeline_audio(self.tl, tmp, self.ff)
                extract_audio(str(tmp), out, self.ff)
                tmp.unlink(missing_ok=True)
        except RenderError as exc:
            QMessageBox.critical(self, "Звук не сохранён", str(exc))
            return
        QMessageBox.information(self, "Звук сохранён", f"{out}")

    # ======================================================================
    # Background removal (existing pipeline)
    # ======================================================================
    def _masks_for(self, path: str):
        m = self.tl.sources.get(path)
        return self.masks(path, m.frame_count if m else None)

    def _set_bg(self, name: str, value) -> None:
        self.tl.checkpoint()
        setattr(self.tl.background, name, value)
        self._sync_panels()
        self._update_bg_status()
        self._bg_preview_changed()
        self.changed.emit()

    def _pick_bg_color(self) -> None:
        c = QColorDialog.getColor(QColor(self.tl.background.color), self, "Цвет фона")
        if c.isValid():
            self._set_bg("color", c.name())
            if self.tl.background.mode != "color":
                self._set_bg("mode", "color")

    def _pick_bg_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Фоновая картинка", "",
                                              "Изображения (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self._set_bg("image", path)
            if self.tl.background.mode != "image":
                self._set_bg("mode", "image")

    def _update_bg_status(self) -> None:
        if not self.tl.background.enabled or not self.tl.segments:
            self.lbl_bg.setText("Выключено" if not self.tl.background.enabled else "")
            self.btn_bg_run.setEnabled(False)
            return
        miss = TimelineRenderer(self.tl, self.ff, self._masks_for).missing_masks()
        n = sum(len(v) for v in miss.values())
        self.btn_bg_run.setEnabled(n > 0)
        self.lbl_bg.setText(f"Нужно обработать кадров: {n}" if n else "Все кадры монтажа обработаны ✓")

    def request_background_removal(self) -> None:
        miss = TimelineRenderer(self.tl, self.ff, self._masks_for).missing_masks()
        jobs = []
        for path, frames in miss.items():
            fs = sorted(set(frames))
            a = prev = fs[0]
            for f in fs[1:]:
                if f != prev + 1:
                    jobs.append((path, a, prev + 1))
                    a = f
                prev = f
            jobs.append((path, a, prev + 1))
        if jobs:
            self.removeBackgroundRequested.emit(jobs)

    def background_progress_done(self) -> None:
        self.masks.forget()
        self._update_bg_status()
        self._bg_preview_changed()

    # ======================================================================
    # Export
    # ======================================================================
    def _export_settings_changed(self) -> None:
        e = self.tl.export
        e.format = self.cmb_fmt.currentData()
        e.resolution = self.cmb_res.currentData()
        e.fps = float(self.cmb_fps.currentData())
        e.quality = self.cmb_q.currentData()
        e.video_bitrate_kbps = self.sp_vbr.value()
        e.audio_bitrate_kbps = int(self.cmb_abr.currentData())
        e.folder = self.ed_folder.text().strip()
        e.filename = self.ed_name.text().strip()
        self.changed.emit()

    def _pick_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Папка для экспорта", self.ed_folder.text() or str(OUTPUT_DIR))
        if d:
            self.ed_folder.setText(d)
            self._export_settings_changed()

    def export(self) -> None:
        if not self.tl.segments:
            return
        if self.export_thread is not None and self.export_thread.isRunning():
            return
        self.pause()
        self._export_settings_changed()
        e = self.tl.export
        name = (e.filename or "video_edit").strip()
        for ch in '<>:"/\\|?*':
            name = name.replace(ch, "_")
        out = Path(e.folder or OUTPUT_DIR) / (name + FORMATS[e.format][1])
        if any(out.resolve() == Path(s).resolve() for s in self.tl.sources):
            QMessageBox.critical(self, "Экспорт", "Это имя совпадает с исходным видео. Выберите другое имя — "
                                                  "исходный файл никогда не перезаписывается.")
            return
        if out.exists():
            r = QMessageBox.question(self, "Файл существует", f"{out}\n\nПерезаписать этот файл экспорта?")
            if r != QMessageBox.StandardButton.Yes:
                return
        r = TimelineRenderer(self.tl, self.ff, self._masks_for)
        if self.tl.background.enabled:
            miss = r.missing_masks()
            if miss:
                n = sum(len(v) for v in miss.values())
                q = QMessageBox.question(self, "Фон удалён не на всех кадрах",
                                         f"Для {n} кадров ещё нет масок. Сначала удалить фон для них?")
                if q == QMessageBox.StandardButton.Yes:
                    self.request_background_removal()
                return
            if r.transparent() and e.format not in ("webm", "mov"):
                QMessageBox.warning(self, "Прозрачность", "Прозрачный фон сохраняется только в WebM и MOV. "
                                                          "Выберите формат WebM/MOV или фон цветом/картинкой.")
                return
        w, h = output_size(self.tl, e.resolution)
        dlg = QProgressDialog(f"Экспорт {out.name} ({w}×{h})…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Экспорт видео")
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        th = self.export_thread = EditExportThread(r, out, self)
        t0 = time.monotonic()

        def prog(d: int, total: int) -> None:
            dlg.setValue(int(d / max(1, total) * 1000))
            el = time.monotonic() - t0
            eta = el / max(1, d) * (total - d)
            dlg.setLabelText(f"Экспорт {out.name} ({w}×{h})\nкадр {d} из {total} · осталось ≈ {format_time(eta)[:-4]}")

        def done(res) -> None:
            dlg.close()
            self.exported.emit({"path": str(res.path), "format": FORMATS[e.format][0], "frames": res.frames,
                                "duration": self.tl.duration, "size": f"{w}×{h}", "seconds": res.seconds})
            box = QMessageBox(self)
            box.setWindowTitle("Экспорт завершён")
            box.setText(f"Видео сохранено:\n{res.path}\n\n{res.frames} кадров, {w}×{h}, "
                        f"{'со звуком' if res.has_audio else 'без звука'}"
                        f"{', прозрачный фон' if res.transparent else ''}. Время: {res.seconds:.0f} с")
            ob = box.addButton("Открыть папку", QMessageBox.ButtonRole.ActionRole)
            box.addButton("OK", QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            if box.clickedButton() is ob:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(res.path.parent)))

        def failed(msg: str) -> None:
            dlg.close()
            QMessageBox.critical(self, "Экспорт не выполнен", msg)

        th.progress.connect(prog)
        th.done.connect(done)
        th.failed.connect(failed)
        dlg.canceled.connect(th.cancel)
        th.start()

    # ======================================================================
    def shutdown(self) -> None:
        self.pause()
        if self.export_thread is not None and self.export_thread.isRunning():
            self.export_thread.cancel()
            self.export_thread.wait(30000)
        self.worker.stop()
        self.thumbs.stop()
        if self.fullscreen is not None:
            self.fullscreen.close()
