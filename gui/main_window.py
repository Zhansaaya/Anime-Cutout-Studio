"""Main window: wires preview, timeline, settings, project and playback."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QColor, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QDockWidget, QFileDialog,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QProgressDialog,
                               QPushButton, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from config.settings import APP_DISPLAY_NAME, APP_VERSION, AppSettings
from core.mask_store import MaskSet
from core.model_manager import ModelError, get_spec, is_installed
from core.video_loader import VIDEO_EXTENSIONS, VideoInfo, VideoLoadError, format_time, probe_video
from core import mask_edits
from core.edit_timeline import EditError
from core.edit_timeline import Timeline as EditTimeline
from gui.editor.editor_page import EditorPage
from gui.export_dialog import ExportDialog
from gui.pages import HistoryPage, LibraryPage, SettingsPage, Sidebar, add_history, ask_video_files
from gui.frame_worker import FrameWorker
from gui.mask_editor import MaskEditorPanel
from gui.quality_dialog import QualityDialog
from core.video_processor import RefineOptions, SceneIndex
from gui.processing import ModelDownloadThread, ProcessingThread, SelectionThread
from gui.settings_panel import SettingsPanel
from gui.timeline import Timeline
from gui.video_preview import VideoPreview
from utils.cache_manager import FrameCache
from utils.ffmpeg_manager import get_ffmpeg
from utils.hardware_detection import HardwareInfo, detect_hardware, ram_gb
from utils.project_manager import (PROJECT_EXT, Project, ProjectError, load_project, new_project,
                                   save_project)

log = logging.getLogger(__name__)

VIDEO_FILTER = "Видео (" + " ".join(f"*{e}" for e in VIDEO_EXTENSIONS) + ");;Все файлы (*)"
PROJECT_FILTER = f"Проект Anime Cutout Studio (*{PROJECT_EXT})"


def effective_cache_bytes(setting_mb: int) -> int:
    """User limit, but never more than ~25% of currently free RAM (min 128 MB).
    On a laptop with 1 GB free a 512 MB cache pushes Windows into swapping."""
    limit = setting_mb * 1024 * 1024
    _total, avail = ram_gb()
    if avail:
        limit = min(limit, max(128 * 1024 * 1024, int(avail * 1024**3 * 0.25)))
    return limit


class _HardwareProbe(QThread):
    done = Signal(object, object)  # HardwareInfo, alpha support dict

    def run(self) -> None:
        hw = detect_hardware()
        try:
            support = get_ffmpeg(AppSettings.load().ffmpeg_path).alpha_export_support()
        except Exception as exc:
            log.warning("Проверка кодеков ffmpeg не удалась: %s", exc)
            support = {}
        self.done.emit(hw, support)


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.settings = settings
        self.ffmpeg = get_ffmpeg(settings.ffmpeg_path)
        self.cache = FrameCache(effective_cache_bytes(settings.frame_cache_mb))
        self.info: VideoInfo | None = None
        self.project: Project | None = None
        self.project_path: Path | None = None
        self.dirty = False
        self.worker: FrameWorker | None = None
        self.hw: HardwareInfo | None = None
        self.store: MaskSet | None = None
        self.sel_thread: SelectionThread | None = None
        self._cur_frame = None            # original BGR frame on screen
        self._cur_payload = None          # FramePayload of that frame (None for processing previews)
        self._edit = None                 # edit layer being painted on the current frame
        self._edit_idx = -1
        self._undo: list[tuple[int, object]] = []
        self._stroke_last: tuple[float, float] | None = None
        self._stroke_mode = "add"
        self._repaint_pending = False
        self._editor_jobs: list[tuple[str, int, int]] = []
        self._editor_jobs_total = 0
        self.editor_proc: ProcessingThread | None = None
        self._editor_dlg: QProgressDialog | None = None
        self._resume_editor_jobs = False
        self.page = "cutout"
        self.proc: ProcessingThread | None = None
        self._download: ModelDownloadThread | None = None
        self._pending_range: tuple[int, int] | None = None

        self.current = 0
        self._requested = -1   # last index sent to the worker (avoid duplicate requests)
        self.frame_count = 0
        self.playing = False
        self._play_clock = QElapsedTimer()
        self._play_start_idx = 0
        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.timeout.connect(self._on_play_tick)

        self.setWindowTitle(APP_DISPLAY_NAME)
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menus()
        self._update_title()

        self._hw_probe = _HardwareProbe(self)
        self._hw_probe.done.connect(self._on_hardware)
        self._hw_probe.start()

        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._update_cache_stats)
        self._stats_timer.start(1000)

        if not self.ffmpeg.available:
            QTimer.singleShot(300, lambda: QMessageBox.warning(
                self, "FFmpeg не найден",
                "ffmpeg/ffprobe не найдены в PATH и в папке bin.\n\n"
                "Просмотр видео будет работать через OpenCV, но точные метаданные и экспорт "
                "с прозрачностью (этап 6) требуют FFmpeg. См. README → «Установка FFmpeg»."))

    # ======================================================================
    # UI
    # ======================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)

        # preview mode bar
        bar = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: dict[str, QToolButton] = {}
        for key, label, tip in (("original", "Оригинал", "Исходное видео"),
                                ("checker", "Прозрачность", "Персонаж на шахматном фоне"),
                                ("background", "Свой фон", "Персонаж на выбранном цвете")):
            b = QToolButton()
            b.setText(label)
            b.setToolTip(tip)
            b.setCheckable(True)
            self.mode_group.addButton(b)
            self.mode_buttons[key] = b
            b.clicked.connect(lambda _=False, k=key: self.set_preview_mode(k))
            bar.addWidget(b)
        self.btn_bg = QToolButton()
        self.btn_bg.setToolTip("Цвет пользовательского фона")
        self.btn_bg.clicked.connect(self._pick_bg_color)
        self._paint_bg_button()
        bar.addWidget(self.btn_bg)
        self.lbl_mask_hint = QLabel("")
        self.lbl_mask_hint.setObjectName("muted")
        bar.addWidget(self.lbl_mask_hint)
        bar.addStretch(1)
        self.lbl_zoom = QLabel("")
        self.lbl_zoom.setObjectName("muted")
        bar.addWidget(self.lbl_zoom)
        b_fit = QToolButton()
        b_fit.setText("По размеру")
        b_fit.setToolTip("Вписать в окно (F, двойной клик)")
        b_fit.clicked.connect(lambda: self.preview.zoom_fit())
        b_100 = QToolButton()
        b_100.setText("100%")
        b_100.setToolTip("Пиксель в пиксель (1)")
        b_100.clicked.connect(lambda: self.preview.zoom_to(1.0))
        bar.addWidget(b_fit)
        bar.addWidget(b_100)
        v.addLayout(bar)

        self.preview = VideoPreview()
        self.preview.zoomChanged.connect(lambda z: self.lbl_zoom.setText(f"Масштаб: {z * 100:.0f}%"))
        self.preview.imageClicked.connect(self._on_image_clicked)
        v.addWidget(self.preview, 1)

        self.timeline = Timeline()
        self.timeline.seekRequested.connect(self.seek)
        self.timeline.playToggled.connect(self.toggle_play)
        self.timeline.keyframeToggleRequested.connect(self.toggle_keyframe)
        v.addWidget(self.timeline)

        # processing row
        proc = QHBoxLayout()
        self.btn_process = QPushButton("▶ Обработать видео")
        self.btn_process.setObjectName("primary")
        self.btn_process.setToolTip("Вырезать персонажей на всех кадрах нейросетью ISNet-Anime.\n"
                                    "Уже готовые кадры пропускаются — можно остановить и продолжить позже.")
        self.btn_process.clicked.connect(self.process_all)
        self.btn_test = QPushButton("Тест на кадре")
        self.btn_test.setToolTip("Обработать только текущий кадр, чтобы быстро проверить качество")
        self.btn_test.clicked.connect(self.process_current_frame)
        self.btn_stop = QPushButton("■ Остановить")
        self.btn_stop.setToolTip("Остановить обработку. Готовые кадры сохраняются.")
        self.btn_stop.clicked.connect(self.stop_processing)
        self.chk_follow = QCheckBox("Показывать ход")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip("Во время обработки показывать только что обработанные кадры")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("Ожидание")
        proc.addWidget(self.btn_process)
        proc.addWidget(self.btn_test)
        proc.addWidget(self.btn_stop)
        proc.addWidget(self.chk_follow)
        proc.addWidget(self.progress, 1)
        v.addLayout(proc)
        # --- pages: the existing cut-out screen becomes one page of the app -----------------
        self.cutout_page = central
        self.library_page = LibraryPage()
        self.video_editor = EditorPage(self.ffmpeg, self.settings)
        self.history_page = HistoryPage()
        self.settings_page = SettingsPage(self.ffmpeg)
        self.pages = QStackedWidget()
        self._page_widgets = {"library": self.library_page, "editor": self.video_editor,
                              "cutout": self.cutout_page, "history": self.history_page,
                              "settings": self.settings_page}
        for w in self._page_widgets.values():
            self.pages.addWidget(w)
        self.sidebar = Sidebar()
        root = QWidget()
        rl = QHBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self.sidebar)
        rl.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.library_page.importRequested.connect(self.import_videos_dialog)
        self.library_page.addToTimeline.connect(self._library_add_to_timeline)
        self.library_page.openInCutout.connect(self._library_open_cutout)
        self.library_page.removeRequested.connect(self._library_remove)
        self.video_editor.changed.connect(self._mark_dirty)
        self.video_editor.removeBackgroundRequested.connect(self._run_editor_bg_jobs)
        self.video_editor.exported.connect(self._on_editor_exported)
        self.settings_page.openCutoutSettings.connect(lambda: (self.sidebar.select("cutout"),
                                                               self.settings_dock.raise_()))

        self.panel = SettingsPanel(self.settings)
        self.panel.settingsChanged.connect(self._on_settings_changed)
        self.panel.characterModeChanged.connect(self._on_character_mode_changed)
        self.panel.applySelectionRequested.connect(self.apply_selection)
        dock = QDockWidget("Настройки", self)
        dock.setObjectName("settings_dock")
        dock.setWidget(self.panel)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                         | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.settings_dock = dock

        self.editor = MaskEditorPanel(self.settings.brush_size, self.settings.brush_hardness)
        edit_dock = QDockWidget("Коррекция", self)
        edit_dock.setObjectName("editor_dock")
        edit_dock.setWidget(self.editor)
        edit_dock.setFeatures(dock.features())
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, edit_dock)
        self.tabifyDockWidget(dock, edit_dock)
        dock.raise_()
        self.editor_dock = edit_dock
        self.editor.brushToggled.connect(self._on_brush_toggled)
        self.editor.brushChanged.connect(self._on_brush_changed)
        self.editor.undoRequested.connect(self.undo_stroke)
        self.editor.resetFrameRequested.connect(self.reset_frame_edits)
        self.editor.applyRangeRequested.connect(self.apply_edit_to_range)
        self.editor.sceneRangeRequested.connect(self._editor_scene_range)
        self.editor.overlayToggled.connect(lambda _: self._refresh_edit_view())
        self.preview.strokeBegan.connect(self._stroke_begin)
        self.preview.strokeMoved.connect(self._stroke_move)
        self.preview.strokeEnded.connect(self._stroke_end)

        self.status_video = QLabel("Видео не открыто")
        self.status_device = QLabel("Оборудование: определение…")
        self.statusBar().addWidget(self.status_video, 1)
        self.statusBar().addPermanentWidget(self.status_device)

        self.set_preview_mode(self.settings.preview_mode, save=False)

    def _build_menus(self) -> None:
        mb = self.menuBar()

        def act(menu, text, slot, shortcut=None, tip=None) -> QAction:
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setStatusTip(tip)
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        m = mb.addMenu("&Файл")
        act(m, "Открыть видео…", self.open_video_dialog, "Ctrl+O")
        act(m, "Открыть проект…", self.open_project_dialog, "Ctrl+Shift+O")
        self.recent_menu = m.addMenu("Недавние")
        self._rebuild_recent()
        m.addSeparator()
        self.act_save = act(m, "Сохранить проект", self.save_project, "Ctrl+S")
        self.act_save_as = act(m, "Сохранить проект как…", self.save_project_as, "Ctrl+Shift+S")
        self.act_export = act(m, "Экспорт с прозрачностью…", self.open_export, "Ctrl+E")
        self.act_close = act(m, "Закрыть видео", self.close_video, "Ctrl+W")
        m.addSeparator()
        act(m, "Выход", self.close, "Ctrl+Q")

        m = mb.addMenu("&Воспроизведение")
        act(m, "Воспроизведение / пауза", self.toggle_play, "Space")
        act(m, "Кадр вперёд", lambda: self.timeline.step(1), "Right")
        act(m, "Кадр назад", lambda: self.timeline.step(-1), "Left")
        act(m, "+10 кадров", lambda: self.timeline.step(10), "Shift+Right")
        act(m, "−10 кадров", lambda: self.timeline.step(-10), "Shift+Left")
        act(m, "В начало", lambda: self.seek(0), "Home")
        act(m, "В конец", lambda: self.seek(self.frame_count - 1), "End")
        m.addSeparator()
        act(m, "Отметить ключевой кадр", self.toggle_keyframe, "K")
        act(m, "Следующий ключевой кадр", self.timeline.goto_next_keyframe, "Ctrl+K")
        act(m, "Предыдущий ключевой кадр", self.timeline.goto_prev_keyframe, "Shift+K")

        m = mb.addMenu("&Вид")
        grp = QActionGroup(self)
        self.mode_actions: dict[str, QAction] = {}
        for key, text, sc in (("original", "Оригинал", "Ctrl+1"), ("checker", "Прозрачность (шахматка)", "Ctrl+2"),
                              ("background", "Свой фон", "Ctrl+3")):
            a = act(m, text, lambda _=False, k=key: self.set_preview_mode(k), sc)
            a.setCheckable(True)
            grp.addAction(a)
            self.mode_actions[key] = a
        self.mode_actions[self.settings.preview_mode].setChecked(True)
        m.addSeparator()
        act(m, "Цвет фона…", self._pick_bg_color)
        act(m, "Вписать в окно", lambda: self.preview.zoom_fit(), "F")
        act(m, "Масштаб 100%", lambda: self.preview.zoom_to(1.0), "1")
        m.addSeparator()
        m.addAction(self.settings_dock.toggleViewAction())

        m = mb.addMenu("&Инструменты")
        self.act_brush = act(m, "Кисть коррекции", lambda: self.editor.btn_brush.toggle(), "B")
        act(m, "Кисть: добавить / убрать", self.editor.toggle_mode, "X")
        act(m, "Кисть больше", lambda: self.editor.change_size(1.25), "]")
        act(m, "Кисть меньше", lambda: self.editor.change_size(0.8), "[")
        act(m, "Отменить мазок", self.undo_stroke, "Ctrl+Z")
        m.addSeparator()
        self.act_quality = act(m, "Отчёт о качестве…", self.open_quality_report, "Ctrl+R")

        self._cutout_menus = [a.menu() for a in mb.actions()
                              if a.menu() is not None and a.text() in ("&Воспроизведение", "&Вид", "&Инструменты")]
        m = mb.addMenu("&Справка")
        act(m, "Оборудование и зависимости", self._show_hardware)
        act(m, "О программе", self._about)
        self._update_actions()
        self.sidebar.pageRequested.connect(self.show_page)
        self.sidebar.select("cutout")

    # ======================================================================
    # Pages (sidebar)
    # ======================================================================
    def show_page(self, key: str) -> None:
        if key not in self._page_widgets:
            return
        if self.page == "editor" and key != "editor":
            self.video_editor.pause()
        if self.page == "cutout" and key != "cutout":
            self.pause()
        self.page = key
        self.pages.setCurrentWidget(self._page_widgets[key])
        cut = key == "cutout"
        # cut-out shortcuts (Space, arrows, Ctrl+Z, brush keys) only on the cut-out page,
        # so they never collide with the editor's own shortcuts
        for menu in self._cutout_menus:
            menu.menuAction().setVisible(cut)
            for a in menu.actions():
                a.setEnabled(cut)
        if cut:
            self._update_actions()
        self.settings_dock.setVisible(cut)
        self.editor_dock.setVisible(cut)
        if key == "history":
            self.history_page.reload()
        elif key == "settings":
            self.settings_page.set_info(self.hw.summary_lines() if self.hw else ["Оборудование: определение…"])
        elif key == "editor":
            self.video_editor.timeline.canvas.setFocus()

    # -- media library ------------------------------------------------------------------
    def import_videos_dialog(self) -> None:
        files = ask_video_files(self, self.settings.last_open_dir)
        if files:
            self.import_videos(files)

    def import_videos(self, files: list[str]) -> list[VideoInfo]:
        infos, errors = [], []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for f in files:
                try:
                    info = probe_video(f, self.ffmpeg)
                except VideoLoadError as exc:
                    errors.append(f"{Path(f).name}: {exc}")
                    continue
                self.library_page.add(info)
                infos.append(info)
                self.settings.last_open_dir = str(Path(f).parent)
        finally:
            QApplication.restoreOverrideCursor()
        if infos and not self.video_editor.tl.segments:
            for info in infos:
                self.video_editor.add_video(info)
        if errors:
            QMessageBox.warning(self, "Не все файлы открыты", "\n".join(errors))
        self.settings.save()
        return infos

    def _probe(self, path: str) -> VideoInfo | None:
        try:
            return probe_video(path, self.ffmpeg)
        except VideoLoadError as exc:
            QMessageBox.critical(self, "Видео недоступно", f"{path}\n\n{exc}")
            return None

    def _library_add_to_timeline(self, path: str) -> None:
        info = self._probe(path)
        if info:
            self.video_editor.add_video(info)
            self.sidebar.select("editor")

    def _library_open_cutout(self, path: str) -> None:
        self.sidebar.select("cutout")
        self._open_video(Path(path))

    def _library_remove(self, path: str) -> None:
        tl = self.video_editor.tl
        if any(s.source == path for s in tl.segments):
            r = QMessageBox.question(self, "Видео используется в монтаже",
                                     "Убрать его фрагменты из монтажа? (Можно отменить Ctrl+Z в редакторе)")
            if r != QMessageBox.StandardButton.Yes:
                return
            try:
                tl.remove_source(path)
            except EditError as exc:
                QMessageBox.warning(self, "Монтаж", str(exc))
                return
            self.video_editor.refresh(edited=True)
        self.library_page.remove(path)

    def _on_editor_exported(self, entry: dict) -> None:
        add_history(entry)
        self.history_page.reload()

    # -- background removal requested by the editor (existing pipeline) ------------------
    def _run_editor_bg_jobs(self, jobs) -> None:
        if self.is_processing() or (self.editor_proc is not None and self.editor_proc.isRunning()):
            QMessageBox.information(self, "Идёт обработка", "Дождитесь окончания текущей обработки.")
            return
        try:
            spec = get_spec("isnet_anime")
        except ModelError as exc:
            QMessageBox.critical(self, "Модель", str(exc))
            return
        self._editor_jobs = list(jobs)
        self._editor_jobs_total = sum(b - a for _, a, b in jobs)
        if not is_installed(spec):
            r = QMessageBox.question(self, "Нужна модель ISNet-Anime",
                                     f"Для удаления фона нужна нейросеть «{spec.name}» ({spec.size_mb:.0f} МБ). "
                                     "Скачать её сейчас?")
            if r == QMessageBox.StandardButton.Yes:
                self._resume_editor_jobs = True
                self._start_download(spec)
            return
        dlg = self._editor_dlg = QProgressDialog("Удаление фона…", "Остановить", 0, 1000, self)
        dlg.setWindowTitle("Удаление фона для монтажа")
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.canceled.connect(lambda: self.editor_proc and self.editor_proc.cancel())
        self._editor_done_frames = 0
        self._next_editor_job()

    def _next_editor_job(self) -> None:
        if not self._editor_jobs:
            if self._editor_dlg:
                self._editor_dlg.close()
            self.editor_proc = None
            self.video_editor.background_progress_done()
            self.statusBar().showMessage("Фон удалён для всех кадров монтажа", 5000)
            return
        path, a, b = self._editor_jobs[0]
        info = self._probe(path)
        masks = self.video_editor.masks(path, info.frame_count) if info else None
        if info is None or masks is None:
            self._editor_jobs.clear()
            self._next_editor_job()
            return
        s = self.settings
        refine = RefineOptions(cleanup=s.refine_cleanup, details=s.refine_details, temporal=s.refine_temporal,
                               edges=s.refine_edges, scene_threshold=s.scene_cut_threshold)
        th = self.editor_proc = ProcessingThread(
            info, masks, get_spec("isnet_anime"), device=s.device,
            input_size=s.processing_max_side or max(info.width, info.height), batch_size=s.batch_size,
            start=a, end=b, detail=s.detail_mode, refine=refine, character_mode=s.character_mode,
            selections={}, parent=self)
        dlg = self._editor_dlg
        done_before = self._editor_done_frames
        total = max(1, self._editor_jobs_total)

        def prog(phase: int, st) -> None:
            frac = (done_before + st.done * (0.85 if phase == 1 else 1.0)) / total if phase == 1 else \
                (done_before + (b - a) * (0.85 + 0.15 * st.fraction)) / total
            dlg.setValue(int(min(1.0, frac) * 1000))
            dlg.setLabelText(f"{Path(path).name}: кадры {a}–{b - 1}\n"
                             f"{'нейросеть' if phase == 1 else 'края и стабилизация'}: {st.done} / {st.total}")

        def finished(st) -> None:
            if st.cancelled:
                self._editor_jobs.clear()
            else:
                self._editor_jobs.pop(0)
                self._editor_done_frames += b - a

        def failed(msg: str) -> None:
            self._editor_jobs.clear()
            if msg:
                QMessageBox.critical(self, "Удаление фона", msg)

        def incompatible() -> None:
            r = QMessageBox.question(self, "Маски с другими настройками",
                                     f"Для «{Path(path).name}» уже есть маски с другими настройками. "
                                     "Удалить их и обработать заново?")
            if r == QMessageBox.StandardButton.Yes:
                masks.raw.clear()
                masks.final.clear()
                masks.select.clear()
            else:
                self._editor_jobs.clear()

        th.status.connect(lambda t: dlg.setLabelText(f"{Path(path).name}: {t}"))
        th.progress.connect(prog)
        th.finished_ok.connect(finished)
        th.failed.connect(failed)
        th.incompatible.connect(incompatible)
        th.finished.connect(self._next_editor_job)
        th.start()

    # ======================================================================
    # Video / project lifecycle
    # ======================================================================
    def open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть видео", self.settings.last_open_dir, VIDEO_FILTER)
        if path:
            self.open_path(path)

    def open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть проект", self.settings.last_open_dir, PROJECT_FILTER)
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> None:
        if Path(path).suffix.lower() == PROJECT_EXT:
            self._open_project(Path(path))
        else:
            self._open_video(Path(path))

    def _confirm_discard(self) -> bool:
        if not self.dirty or (self.project is None and not self.video_editor.tl.segments):
            return True
        r = QMessageBox.question(
            self, "Несохранённые изменения", "Сохранить изменения проекта?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Cancel:
            return False
        if r == QMessageBox.StandardButton.Save:
            return self.save_project()
        return True

    def _open_video(self, path: Path, project: Project | None = None, project_path: Path | None = None) -> bool:
        if project is None and not self._confirm_discard():
            return False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            info = probe_video(path, self.ffmpeg)
        except VideoLoadError as exc:
            QApplication.restoreOverrideCursor()
            log.error("Ошибка открытия %s: %s", path, exc)
            QMessageBox.critical(self, "Не удалось открыть видео", f"{path}\n\n{exc}")
            return False
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            log.exception("Неожиданная ошибка при открытии %s", path)
            QMessageBox.critical(self, "Ошибка", f"Неожиданная ошибка: {exc}\nПодробности в логе.")
            return False
        QApplication.restoreOverrideCursor()

        self._teardown_video()
        self.info = info
        self.frame_count = info.frame_count
        self.project = project or new_project(info)
        self.project_path = project_path
        self.dirty = project is None  # a brand-new project is unsaved
        self.cache.clear()

        try:
            self.store = MaskSet(self.project.work_dir(), info.frame_count)
        except OSError as exc:
            log.error("Папка промежуточных результатов недоступна: %s", exc)
            self.store = None
            QMessageBox.warning(self, "Папка temp недоступна",
                                f"Не удалось создать папку для масок:\n{exc}\nОбработка будет недоступна.")

        self.worker = FrameWorker(info, self.cache, self)
        self.worker.set_mask_store(self.store)
        self.worker.decontaminate = self.settings.preview_mode != "original" and self.settings.preview_decontaminate
        self.worker.frameReady.connect(self._on_frame)
        self.worker.frameFailed.connect(self._on_frame_failed)
        self.worker.frameCountChanged.connect(self._on_frame_count_changed)
        self.worker.start()

        self.timeline.set_video(info.frame_count, info.fps)
        self.editor.set_frame_count(info.frame_count)
        self._undo.clear()
        self._edit, self._edit_idx = None, -1
        self.timeline.set_keyframes(self.project.keyframes)
        self._refresh_processed()
        self.panel.set_video_info(info)
        self.preview.zoom_fit()
        self.status_video.setText(
            f"{Path(info.path).name} — {info.resolution}, {info.fps:.2f} fps, {info.frame_count} кадров")
        self._update_mask_hint()

        self.settings.last_open_dir = str(Path(info.path).parent)
        self.settings.add_recent(str(project_path or info.path))
        self.settings.save()
        self._rebuild_recent()
        self._update_actions()
        self._update_title()
        self.seek(min(self.project.current_frame, info.frame_count - 1))
        self.library_page.add(info)
        log.info("Открыто видео: %s (%s)", info.path, info)
        return True

    def _open_project(self, path: Path) -> None:
        if not self._confirm_discard():
            return
        try:
            proj = load_project(path)
        except ProjectError as exc:
            QMessageBox.critical(self, "Ошибка проекта", str(exc))
            return
        src = Path(proj.source_path)
        if not src.is_file():
            r = QMessageBox.question(
                self, "Исходное видео не найдено",
                f"Файл не найден:\n{src}\n\nУказать новое расположение?")
            if r != QMessageBox.StandardButton.Yes:
                return
            new, _ = QFileDialog.getOpenFileName(self, "Где теперь видео?", str(path.parent), VIDEO_FILTER)
            if not new:
                return
            proj.source_path = str(Path(new).resolve())
        if proj.source_changed():
            r = QMessageBox.warning(
                self, "Исходное видео изменилось",
                "Видео отличается от того, с которым был создан проект. Ключевые кадры и маски "
                "могут не совпасть. Продолжить?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                return
        if self._open_video(Path(proj.source_path), project=proj, project_path=path):
            self._restore_editor(proj)
            if proj.source_changed():
                # rebind project to the current file so the warning is shown once
                fresh = new_project(self.info)
                proj.source_path, proj.source_fingerprint = fresh.source_path, fresh.source_fingerprint
                proj.video_info = fresh.video_info
                self._mark_dirty()

    def _ensure_project(self) -> bool:
        """A project is normally bound to the cut-out video; if only the editor is used,
        it is bound to the first video of the edit."""
        if self.project is not None:
            return True
        tl = self.video_editor.tl
        if not tl.segments:
            return False
        info = self._probe(tl.segments[0].source)
        if info is None:
            return False
        self.project = new_project(info)
        self.project_path = None
        return True

    def _restore_editor(self, proj) -> None:
        self.library_page.clear()
        paths = list(dict.fromkeys(list(proj.settings.get("library", [])) + [proj.source_path]))
        missing = []
        if proj.edit:
            try:
                tl = EditTimeline.from_dict(proj.edit)
            except EditError as exc:
                QMessageBox.warning(self, "Монтаж не загружен", str(exc))
                tl = EditTimeline()
            for src in list(tl.sources):
                if not Path(src).is_file():
                    missing.append(src)
                    tl.sources.pop(src)
                    tl.segments = [s for s in tl.segments if s.source != src]
            paths += [p for p in tl.sources if p not in paths]
            self.video_editor.set_timeline(tl)
        else:
            self.video_editor.set_timeline(EditTimeline())
        for p in paths:
            if Path(p).is_file():
                try:
                    self.library_page.add(probe_video(p, self.ffmpeg))
                except VideoLoadError:
                    missing.append(p)
        if missing:
            QMessageBox.warning(self, "Не найдены видео монтажа",
                                "Эти файлы перемещены или удалены, их фрагменты убраны из монтажа:\n"
                                + "\n".join(dict.fromkeys(missing)))

    def save_project(self) -> bool:
        if not self._ensure_project():
            return False
        if self.project_path is None:
            return self.save_project_as()
        return self._write_project(self.project_path)

    def save_project_as(self) -> bool:
        if not self._ensure_project():
            return False
        default = self.project_path or Path(self.project.source_path).with_suffix(PROJECT_EXT)
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить проект", str(default), PROJECT_FILTER)
        if not path:
            return False
        return self._write_project(Path(path))

    def _write_project(self, path: Path) -> bool:
        self.project.current_frame = self.current
        self.project.settings = {"preview_mode": self.settings.preview_mode,
                                 "background_color": self.settings.background_color,
                                 "library": self.library_page.paths()}
        self.project.edit = self.video_editor.tl.to_dict() if self.video_editor.tl.sources else {}
        try:
            self.project_path = save_project(self.project, path)
        except ProjectError as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))
            return False
        self.dirty = False
        self.settings.add_recent(str(self.project_path))
        self.settings.save()
        self._rebuild_recent()
        self._update_title()
        self.statusBar().showMessage(f"Проект сохранён: {self.project_path}", 4000)
        return True

    def close_video(self) -> None:
        if not self._confirm_discard():
            return
        self._teardown_video()
        self.info = self.project = self.project_path = None
        self.store = None
        self.dirty = False
        self.frame_count = 0
        self.timeline.set_video(0, 25.0)
        self.timeline.set_processed([])
        self.progress.setValue(0)
        self.progress.setFormat("Ожидание")
        self.panel.set_video_info(None)
        self.preview.clear()
        self.status_video.setText("Видео не открыто")
        self._update_mask_hint()
        self._update_actions()
        self._update_title()

    def _teardown_video(self) -> None:
        if self.sel_thread is not None and self.sel_thread.isRunning():
            self.sel_thread.cancel()
            self.sel_thread.wait(10000)
        self._stop_processing_and_wait()
        self.pause()
        if self.worker is not None:
            self.worker.frameReady.disconnect()
            self.worker.frameFailed.disconnect()
            self.worker.frameCountChanged.disconnect()
            self.worker.stop()
            self.worker = None
        self.cache.clear()

    # ======================================================================
    # Navigation & playback
    # ======================================================================
    def seek(self, idx: int) -> None:
        if self.worker is None or self.frame_count <= 0:
            return
        idx = min(max(int(idx), 0), self.frame_count - 1)
        if self.playing:  # scrubbing during playback restarts the clock from there
            self._play_start_idx = idx
            self._play_clock.restart()
        self._request(idx)

    def _request(self, idx: int) -> None:
        self._requested = idx
        self.worker.request(idx)

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self.worker is None or self.info is None:
            return
        if self.current >= self.frame_count - 1:
            self.seek(0)
            self.current = 0
        self.playing = True
        self._play_start_idx = self.current
        self._play_clock.start()
        self._play_timer.start(max(5, int(1000 / max(self.info.fps, 1) / 2)))
        self.timeline.set_playing(True)

    def pause(self) -> None:
        if self.playing:
            self.playing = False
            self._play_timer.stop()
            self.timeline.set_playing(False)

    def _on_play_tick(self) -> None:
        # Frame chosen by wall clock: if decoding is slow, frames are skipped
        # instead of the video slowing down.
        target = self._play_start_idx + int(self._play_clock.elapsed() / 1000.0 * self.info.fps)
        if target >= self.frame_count:
            self.seek(self.frame_count - 1)
            self.pause()
            return
        if target != self.current and target != self._requested:
            self._request(target)

    def _on_frame(self, idx: int, frame, payload) -> None:
        if self.worker is None or self.sender() is not self.worker:
            return
        try:
            self._cur_frame, self._cur_payload = frame, payload
            if self._edit_idx != idx:
                self._edit, self._edit_idx = None, -1
            self._show_frame(idx, payload.display, payload.alpha)
            self._refresh_overlay()
        finally:
            self.worker.ack()  # let the worker send the next frame

    def _show_frame(self, idx: int, frame, alpha=None) -> None:
        changed = idx != self.current
        self.current = idx
        self.preview.set_frame(frame, alpha)
        self.timeline.set_current(idx)
        self._update_mask_hint()
        if changed or not self.preview.has_markers():
            self._update_markers()
        if self.project is not None and self.project.current_frame != idx:
            self.project.current_frame = idx

    def _on_frame_failed(self, idx: int, msg: str) -> None:
        if idx < 0:
            QMessageBox.critical(self, "Ошибка декодирования", msg)
            self._teardown_video()
            return
        log.warning("Кадр %d: %s", idx, msg)
        self.statusBar().showMessage(f"Кадр {idx} не удалось прочитать: {msg}", 5000)
        if self.playing:
            self.pause()

    def _on_frame_count_changed(self, n: int) -> None:
        self.frame_count = n
        self.timeline.set_frame_count(n)
        self.seek(n - 1)

    def toggle_keyframe(self) -> None:
        if self.project is None:
            return
        on = self.project.toggle_keyframe(self.current)
        self.timeline.set_keyframes(self.project.keyframes)
        self.statusBar().showMessage(
            f"Кадр {self.current} {'отмечен как ключевой' if on else 'больше не ключевой'}", 2500)
        self._mark_dirty()

    # ======================================================================
    # Preview options
    # ======================================================================
    def set_preview_mode(self, mode: str, save: bool = True) -> None:
        self.settings.preview_mode = mode
        if self.worker is not None:
            self.worker.decontaminate = mode != "original" and self.settings.preview_decontaminate
            self._redisplay_current()
        self.preview.set_mode(mode)
        self.mode_buttons[mode].setChecked(True)
        if hasattr(self, "mode_actions"):
            self.mode_actions[mode].setChecked(True)
        self.preview.set_background_color(self.settings.background_color)
        self._update_mask_hint()
        if save:
            self.settings.save()

    def _update_mask_hint(self) -> None:
        need = self.settings.preview_mode != "original" and self.info is not None and not self.preview.has_mask()
        self.lbl_mask_hint.setText("Для этого кадра маски ещё нет — показан исходный кадр" if need else "")

    def _pick_bg_color(self) -> None:
        c = QColorDialog.getColor(QColor(self.settings.background_color), self, "Цвет фона предпросмотра")
        if c.isValid():
            self.settings.background_color = c.name()
            self.settings.save()
            self._paint_bg_button()
            self.preview.set_background_color(c.name())
            self.set_preview_mode("background")

    def _paint_bg_button(self) -> None:
        self.btn_bg.setText("  ")
        self.btn_bg.setStyleSheet(f"QToolButton {{ background: {self.settings.background_color}; min-width: 22px; }}")

    def _on_image_clicked(self, x: int, y: int, button) -> None:
        if self.settings.character_mode != "select" or self.project is None:
            self.statusBar().showMessage(f"Пиксель ({x}, {y}) в кадре {self.current}", 2500)
            return
        if button == Qt.MouseButton.RightButton:
            radius = 0.03 * max(self.info.width, self.info.height)
            if self.project.remove_selection_point(self.current, x, y, radius):
                self.statusBar().showMessage("Точка выбора удалена", 2500)
        elif button == Qt.MouseButton.LeftButton:
            self.project.add_selection_point(self.current, x, y)
            self.statusBar().showMessage(
                f"Персонаж отмечен на кадре {self.current}. Нажмите «Применить выбор», "
                "чтобы отследить его по сцене.", 5000)
        else:
            return
        self._mark_dirty()
        self._update_markers()
        self.panel.set_selection_pending(True)

    def _update_markers(self) -> None:
        pts = []
        if self.project is not None and self.settings.character_mode == "select":
            pts = self.project.selection_points().get(self.current, [])
        self.preview.set_markers(pts)

    def apply_selection(self) -> None:
        if self.store is None or self.info is None or self.is_processing():
            return
        if self.sel_thread is not None and self.sel_thread.isRunning():
            return
        mode = self.settings.character_mode
        sels = self.project.selection_points() if self.project else {}
        if mode == "select" and not sels:
            QMessageBox.information(self, "Выбор персонажа",
                                    "Щёлкните левой кнопкой по нужному персонажу в окне предпросмотра "
                                    "(на любом кадре сцены), затем нажмите «Применить выбор».\n"
                                    "Правый щелчок удаляет точку.")
            return
        self.sel_thread = SelectionThread(self.store, self.frame_count, mode, sels, self)
        self.sel_thread.done.connect(self._on_selection_done)
        self.sel_thread.failed.connect(lambda m: QMessageBox.warning(self, "Выбор персонажа", m))
        self.sel_thread.finished.connect(self._update_actions)
        self.progress.setFormat("Выбор персонажа…")
        self.sel_thread.start()
        self._update_actions()

    def _on_selection_done(self, st) -> None:
        self.panel.set_selection_pending(False)
        names = {"all": "все персонажи", "auto": "главный персонаж", "select": "выбранные персонажи"}
        msg = f"Выбор применён: {names.get(self.settings.character_mode, '')}"
        if self.settings.character_mode != "all":
            msg += f" — сцен: {st.scenes_filtered} из {st.scenes_total}"
            if st.frames_lost:
                msg += f", кадров без персонажа: {st.frames_lost}"
        self.progress.setFormat(msg)
        self._redisplay_current()

    def _on_character_mode_changed(self) -> None:
        self._update_markers()
        if self.store is not None and SceneIndex(self.store.root, self.frame_count).complete():
            self.panel.set_selection_pending(True)

    # ======================================================================
    # Settings / hardware
    # ======================================================================
    def _on_settings_changed(self) -> None:
        self.cache.resize(effective_cache_bytes(self.settings.frame_cache_mb))
        if self.worker is not None:
            flag = self.settings.preview_mode != "original" and self.settings.preview_decontaminate
            if flag != self.worker.decontaminate:
                self.worker.decontaminate = flag
                self._redisplay_current()
        self._update_device_status()

    def _on_hardware(self, hw: HardwareInfo, support: dict) -> None:
        self.hw = hw
        self.panel.set_hardware(hw, support)
        self._update_device_status()

    def _update_device_status(self) -> None:
        hw = self.hw
        if hw is None:
            return
        gpu = hw.nvidia_gpus[0].name if hw.nvidia_gpus else None
        if self.settings.device != "cpu" and hw.gpu_usable:
            self.status_device.setText(f"GPU ({hw.gpu_backend}){': ' + gpu if gpu else ''}")
        elif gpu and self.settings.device != "cpu":
            self.status_device.setText(f"{gpu} найден, но не подключён (install_gpu.bat) → CPU")
        else:
            self.status_device.setText(f"CPU: {hw.cpu_threads} потоков")

    def _update_cache_stats(self) -> None:
        self.panel.set_cache_usage(self.cache.used_bytes, len(self.cache), self.cache.max_bytes)
        if self.is_processing():
            self._refresh_processed()

    def _show_hardware(self) -> None:
        lines = self.hw.summary_lines() if self.hw else ["Определение ещё не завершено"]
        lines.append("")
        lines.append(f"FFmpeg: {self.ffmpeg.version() or 'не найден'}")
        QMessageBox.information(self, "Оборудование и зависимости", "\n".join(lines))

    def _about(self) -> None:
        QMessageBox.about(self, "О программе",
                          f"<b>{APP_DISPLAY_NAME}</b> {APP_VERSION}<br>"
                          "Извлечение аниме-персонажей из видео с прозрачным фоном.<br><br>"
                          "Все 7 этапов: нейросеть ISNet-Anime (детальный режим), чёткие края и очистка цвета, "
                          "подавление мерцания, выбор персонажа, ручная коррекция кистью, экспорт "
                          "WebM/ProRes 4444/PNG с прозрачностью, отчёт о качестве.")

    # ======================================================================
    # Processing (stage 2)
    # ======================================================================
    def is_processing(self) -> bool:
        return self.proc is not None and self.proc.isRunning()

    def process_all(self) -> None:
        if self.info is not None:
            self.start_processing(0, self.frame_count)

    def process_current_frame(self) -> None:
        if self.info is None or self.store is None:
            return
        if self.store.raw.has(self.current):
            r = QMessageBox.question(self, "Кадр уже обработан",
                                     "Для этого кадра маска уже есть. Пересчитать её?")
            if r != QMessageBox.StandardButton.Yes:
                return
            self.store.raw.remove(self.current)
            self.store.final.remove(self.current)
        self.start_processing(self.current, self.current + 1)

    def start_processing(self, start: int, end: int, skip_segmentation: bool = False) -> None:
        if self.is_processing() or self.info is None or self.store is None:
            return
        try:
            spec = get_spec("isnet_anime")
        except ModelError as exc:
            QMessageBox.critical(self, "Модель", str(exc))
            return
        if not is_installed(spec):
            r = QMessageBox.question(
                self, "Нужна модель ISNet-Anime",
                f"Для обработки нужна нейросеть «{spec.name}» ({spec.size_mb:.0f} МБ).\n\n"
                "Скачать её сейчас с huggingface.co?\n"
                f"Лицензия: {spec.license}. После скачивания файл проверяется по SHA-256.")
            if r != QMessageBox.StandardButton.Yes:
                return
            self._pending_range = (start, end)
            self._start_download(spec)
            return

        if self.settings.preview_mode == "original":
            self.set_preview_mode("checker")
        input_size = self.settings.processing_max_side or max(self.info.width, self.info.height)
        s = self.settings
        refine = RefineOptions(cleanup=s.refine_cleanup, details=s.refine_details, temporal=s.refine_temporal,
                               edges=s.refine_edges, scene_threshold=s.scene_cut_threshold)
        self.proc = ProcessingThread(
            self.info, self.store, spec, device=s.device, input_size=input_size, batch_size=s.batch_size,
            start=start, end=end, detail=s.detail_mode, refine=refine, character_mode=s.character_mode,
            selections=self.project.selection_points() if self.project else {},
            skip_segmentation=skip_segmentation, parent=self)
        self.proc.status.connect(lambda t: self.progress.setFormat(t))
        self.proc.device.connect(lambda d: self.status_device.setText(f"Обработка: {d}"))
        self.proc.progress.connect(self._on_proc_progress)
        self.proc.preview.connect(self._on_proc_preview)
        self.proc.incompatible.connect(lambda: self._on_proc_incompatible(start, end))
        self.proc.finished_ok.connect(self._on_proc_finished)
        self.proc.failed.connect(self._on_proc_failed)
        self.proc.finished.connect(self._on_proc_thread_done)
        self.pause()
        self.progress.setValue(0)
        self.progress.setFormat("Подготовка…")
        self.proc.start()
        self._update_actions()

    def stop_processing(self) -> None:
        if self._download is not None:
            self._download.cancel()
        if self.is_processing():
            self.proc.cancel()
            self.progress.setFormat("Остановка после текущего кадра…")
            self.btn_stop.setEnabled(False)

    def _stop_processing_and_wait(self) -> None:
        if self.is_processing():
            self.proc.cancel()
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.proc.wait(60000)
            finally:
                QApplication.restoreOverrideCursor()
        self.proc = None

    def _on_proc_progress(self, phase: int, st) -> None:
        self.progress.setValue(int(st.fraction * 1000))
        step = {1: "Шаг 1/3 нейросеть", 2: "Шаг 2/3 края и стабилизация"}.get(phase, "")
        eta = format_time(st.eta_s).split(".")[0] if st.eta_s > 0 else "—"
        speed = f"{st.fps:.2f} кадр/с" if st.fps < 10 else f"{st.fps:.0f} кадр/с"
        self.progress.setFormat(f"{step}: {st.done} / {st.total} · {speed} · осталось {eta}")

    def _on_proc_preview(self, idx: int, frame, alpha) -> None:
        if self.chk_follow.isChecked() and not self.playing and not self.editor.btn_brush.isChecked():
            self._cur_frame, self._cur_payload = frame, None
            self._show_frame(idx, frame, alpha)
            self.preview.set_overlay(None)

    def _on_proc_incompatible(self, start: int, end: int) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Маски сделаны с другими настройками")
        box.setText("Для этого видео уже есть маски нейросети, сделанные с другими настройками "
                    "(например, без детального режима). Смешивать их нельзя.")
        box.setInformativeText("«Пересчитать» — заново прогнать нейросеть (дольше, качество выше).\n"
                               "«Оставить готовые» — не трогать маски нейросети, только улучшить края, "
                               "убрать мерцание и применить выбор персонажа (быстро).")
        redo = box.addButton("Пересчитать", QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Оставить готовые", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if self.store is None:
            return
        if box.clickedButton() is redo:
            self.store.raw.clear()
            self.store.final.clear()
            self.store.select.clear()
            self._refresh_processed()
            QTimer.singleShot(0, lambda: self.start_processing(start, end))
        elif box.clickedButton() is keep:
            missing = self.store.raw.missing(start, end)
            if missing:
                QMessageBox.warning(self, "Не все кадры обработаны",
                                    f"У {len(missing)} кадров нет масок нейросети. Выберите «Пересчитать».")
                return
            QTimer.singleShot(0, lambda: self.start_processing(start, end, skip_segmentation=True))

    def _on_proc_finished(self, st) -> None:
        self._refresh_processed()
        if not st.cancelled:
            self.panel.set_selection_pending(False)
        if st.cancelled:
            self.progress.setFormat(f"Остановлено: готово {st.done} из {st.total}. "
                                    "«Обработать видео» продолжит с этого места")
        else:
            self.progress.setValue(1000)
            msg = f"Готово: {st.done} из {st.total} кадров"
            if st.processed_now:
                msg += f" ({st.fps:.2f} кадр/с)"
            self.progress.setFormat(msg)
            self.statusBar().showMessage("Обработка завершена", 5000)
        self._redisplay_current()

    def _on_proc_failed(self, msg: str) -> None:
        self._refresh_processed()
        self.progress.setFormat("Ошибка обработки" if msg else "Отменено")
        if msg:
            QMessageBox.critical(self, "Ошибка обработки", msg)

    def _on_proc_thread_done(self) -> None:
        self.proc = None
        self._update_actions()
        self._update_device_status()

    def _redisplay_current(self) -> None:
        if self.worker is not None and self.frame_count:
            self._requested = -1
            self._request(self.current)

    def _refresh_processed(self) -> None:
        if self.store is None:
            self.timeline.set_processed([])
            return
        self.timeline.set_processed(self.store.raw.ranges())
        self.timeline.set_scene_cuts(sorted(SceneIndex(self.store.root, self.frame_count).cuts))

    # -- model download -------------------------------------------------------
    def _start_download(self, spec) -> None:
        dlg = QProgressDialog(f"Скачивание {spec.name}…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Скачивание модели")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        self._download = ModelDownloadThread(spec, self)
        self._download_dialog = dlg

        def on_progress(done: int, total: int) -> None:
            mb = done / 1024**2
            if total:
                dlg.setValue(int(done / total * 1000))
                dlg.setLabelText(f"Скачивание {spec.name}\n{mb:.0f} из {total / 1024**2:.0f} МБ")
            else:
                dlg.setLabelText(f"Скачивание {spec.name}\n{mb:.0f} МБ")

        def finish() -> None:
            dlg.close()
            self._download = None
            self.panel.refresh_models()
            self._update_actions()

        def on_done(_path: str) -> None:
            finish()
            self.statusBar().showMessage("Модель скачана и проверена", 5000)
            rng, self._pending_range = self._pending_range, None
            if rng:
                self.start_processing(*rng)
            if self._resume_editor_jobs:
                self._resume_editor_jobs = False
                QTimer.singleShot(0, lambda: self._run_editor_bg_jobs(list(self._editor_jobs)))

        def on_failed(msg: str) -> None:
            finish()
            self._pending_range = None
            if msg:
                QMessageBox.critical(self, "Модель не скачана", msg)

        self._download.progress.connect(on_progress)
        self._download.done.connect(on_done)
        self._download.failed.connect(on_failed)
        dlg.canceled.connect(self._download.cancel)
        self._download.start()
        self._update_actions()

    # ======================================================================
    # Manual correction (stage 5)
    # ======================================================================
    def _on_brush_toggled(self, on: bool) -> None:
        if on:
            self.pause()
            self.editor_dock.raise_()
            if self.settings.preview_mode == "original":
                self.set_preview_mode("checker")
        self.preview.set_tool("brush" if on else "view")
        self._on_brush_changed()
        self._refresh_overlay()

    def _on_brush_changed(self) -> None:
        self.preview.set_brush(self.editor.radius, self.editor.add_mode)
        self.settings.brush_size = self.editor.radius
        self.settings.brush_hardness = int(self.editor.hardness * 100)

    def _current_edit(self):
        """Edit layer of the frame on screen (created on first stroke)."""
        if self._edit is not None and self._edit_idx == self.current:
            return self._edit
        p = self._cur_payload
        if p is None or self._cur_frame is None:
            return None
        self._edit = p.edit.copy() if p.edit is not None else mask_edits.blank(self._cur_frame.shape[:2])
        self._edit_idx = self.current
        return self._edit

    def _stroke_begin(self, x: float, y: float, button) -> None:
        if self.store is None or self.is_processing():
            return
        edit = self._current_edit()
        if edit is None:
            self.statusBar().showMessage("Дождитесь загрузки кадра", 2000)
            return
        self._undo.append((self.current, edit.copy()))
        del self._undo[:-30]
        add = self.editor.add_mode
        if button == Qt.MouseButton.RightButton:
            add = not add
        self._stroke_mode = "add" if add else "remove"
        self._stroke_last = (x, y)
        mask_edits.paint(edit, [(x, y)], self.editor.radius, self._stroke_mode, self.editor.hardness)
        self._schedule_edit_repaint()

    def _stroke_move(self, x: float, y: float) -> None:
        if self._stroke_last is None or self._edit is None:
            return
        mask_edits.paint(self._edit, [self._stroke_last, (x, y)], self.editor.radius, self._stroke_mode,
                         self.editor.hardness)
        self._stroke_last = (x, y)
        self._schedule_edit_repaint()

    def _stroke_end(self) -> None:
        if self._stroke_last is None:
            return
        self._stroke_last = None
        self._save_current_edit()
        self._refresh_edit_view()

    def _save_current_edit(self) -> None:
        if self.store is None or self._edit is None:
            return
        try:
            if mask_edits.is_blank(self._edit):
                self.store.edits.remove(self._edit_idx)
            else:
                self.store.edits.save(self._edit_idx, self._edit)
        except OSError as exc:
            QMessageBox.critical(self, "Правка не сохранена", str(exc))
        if self._cur_payload is not None and self._edit_idx == self.current:
            self._cur_payload.edit = None if mask_edits.is_blank(self._edit) else self._edit.copy()

    def _schedule_edit_repaint(self) -> None:
        if not self._repaint_pending:
            self._repaint_pending = True
            QTimer.singleShot(30, self._refresh_edit_view)

    def _refresh_edit_view(self) -> None:
        self._repaint_pending = False
        p = self._cur_payload
        if p is None or self._cur_frame is None:
            return
        edit = self._edit if self._edit_idx == self.current else p.edit
        alpha = mask_edits.apply_edits(p.base, edit)
        p.alpha = alpha
        # while painting, show the plain frame (colour cleaning is recomputed on the next frame load)
        self.preview.set_frame(self._cur_frame if self._stroke_last is not None else p.display, alpha)
        self._refresh_overlay()

    def _refresh_overlay(self) -> None:
        p = self._cur_payload
        if not self.editor.btn_brush.isChecked() or not self.editor.chk_overlay.isChecked() or p is None:
            self.preview.set_overlay(None)
            return
        edit = self._edit if self._edit_idx == self.current else p.edit
        self.preview.set_overlay(None if edit is None else mask_edits.overlay(edit))

    def undo_stroke(self) -> None:
        if not self._undo or self.store is None:
            return
        idx, prev = self._undo.pop()
        if idx != self.current:
            self.seek(idx)
            self._undo.append((idx, prev))
            self.statusBar().showMessage(f"Переход к кадру {idx}; нажмите Ctrl+Z ещё раз для отмены", 3000)
            return
        self._edit, self._edit_idx = prev, idx
        self._save_current_edit()
        self._refresh_edit_view()

    def reset_frame_edits(self) -> None:
        if self.store is None or self._cur_payload is None:
            return
        cur = self._current_edit()
        if cur is not None and not mask_edits.is_blank(cur):
            self._undo.append((self.current, cur.copy()))
        self._edit = mask_edits.blank(self._cur_frame.shape[:2])
        self._edit_idx = self.current
        self._save_current_edit()
        self._refresh_edit_view()

    def _editor_scene_range(self) -> None:
        if self.store is None:
            return
        a, b = SceneIndex(self.store.root, self.frame_count).scene_of(self.current)
        self.editor.set_range(a, b - 1)

    def apply_edit_to_range(self, first: int, last: int) -> None:
        if self.store is None or self._cur_payload is None:
            return
        src = self._edit if self._edit_idx == self.current else self._cur_payload.edit
        if src is None or mask_edits.is_blank(src):
            QMessageBox.information(self, "Нет правок", "Сначала поправьте маску кистью на текущем кадре.")
            return
        n = last - first + 1
        r = QMessageBox.question(self, "Перенести правку",
                                 f"Скопировать правки кадра {self.current} на кадры {first}–{last} ({n} шт.)?\n"
                                 "Существующие правки на этих кадрах сохранятся.")
        if r != QMessageBox.StandardButton.Yes:
            return
        dlg = QProgressDialog("Перенос правок…", "Отмена", 0, n, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)
        try:
            for k, i in enumerate(range(first, last + 1)):
                if dlg.wasCanceled():
                    break
                if i != self.current:
                    self.store.edits.save(i, mask_edits.merge(self.store.edits.load(i), src))
                if k % 5 == 0:
                    dlg.setValue(k)
                    QApplication.processEvents()
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка", str(exc))
        dlg.close()
        self.statusBar().showMessage(f"Правка перенесена на кадры {first}–{last}", 4000)

    # ======================================================================
    # Export & quality (stages 6–7)
    # ======================================================================
    def open_export(self) -> None:
        if self.info is None or self.store is None:
            return
        if self.is_processing():
            QMessageBox.information(self, "Идёт обработка", "Дождитесь окончания обработки или остановите её.")
            return
        scene = SceneIndex(self.store.root, self.frame_count).scene_of(self.current)
        ExportDialog(self.info, self.store, self.ffmpeg, self.settings, self.current, scene, self).exec()

    def open_quality_report(self) -> None:
        if self.info is None or self.store is None:
            return
        if self.store.raw.count() == 0:
            QMessageBox.information(self, "Нет масок", "Сначала обработайте видео.")
            return
        scenes = SceneIndex(self.store.root, self.frame_count).scenes()
        dlg = QualityDialog(self.store, scenes, self.info.fps, self)
        dlg.goToFrame.connect(self.seek)
        dlg.show()

    # ======================================================================
    # Misc
    # ======================================================================
    def _mark_dirty(self) -> None:
        if not self.dirty:
            self.dirty = True
            self._update_title()

    def _update_title(self) -> None:
        if self.info is None:
            self.setWindowTitle(APP_DISPLAY_NAME)
            return
        name = self.project_path.name if self.project_path else f"{Path(self.info.path).name} (новый проект)"
        self.setWindowTitle(f"{'● ' if self.dirty else ''}{name} — {APP_DISPLAY_NAME}")

    def _update_actions(self) -> None:
        has = self.info is not None
        busy = self.is_processing() or self._download is not None or (
            self.sel_thread is not None and self.sel_thread.isRunning())
        for a in (self.act_save, self.act_save_as, self.act_close, self.act_export, self.act_quality):
            a.setEnabled(has)
        self.editor.setEnabled(has and self.store is not None)
        self.btn_process.setEnabled(has and self.store is not None and not busy)
        self.btn_test.setEnabled(has and self.store is not None and not busy)
        self.btn_stop.setEnabled(busy)

    def _rebuild_recent(self) -> None:
        self.recent_menu.clear()
        items = [p for p in self.settings.recent_files if Path(p).exists()]
        for p in items:
            a = QAction(Path(p).name, self)
            a.setToolTip(p)
            a.triggered.connect(lambda _=False, path=p: self.open_path(path))
            self.recent_menu.addAction(a)
        self.recent_menu.setEnabled(bool(items))

    def dragEnterEvent(self, e: QDragEnterEvent) -> None:
        for u in e.mimeData().urls():
            if u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in (*VIDEO_EXTENSIONS, PROJECT_EXT):
                e.acceptProposedAction()
                return

    def dropEvent(self, e: QDropEvent) -> None:
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        projects = [f for f in files if Path(f).suffix.lower() == PROJECT_EXT]
        videos = [f for f in files if Path(f).suffix.lower() in VIDEO_EXTENSIONS]
        if projects:
            self.open_path(projects[0])
        elif videos and self.page == "cutout":
            self.open_path(videos[0])
            self.import_videos(videos)
        elif videos:
            infos = self.import_videos(videos)
            if self.page == "editor" and infos and self.video_editor.tl.segments \
                    and not any(s.source == infos[0].path for s in self.video_editor.tl.segments):
                for info in infos:
                    self.video_editor.add_video(info)

    def closeEvent(self, e: QCloseEvent) -> None:
        if self.is_processing():
            r = QMessageBox.question(self, "Идёт обработка",
                                     "Остановить обработку и выйти? Готовые кадры сохранятся, "
                                     "в следующий раз обработка продолжится с места остановки.")
            if r != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        if self._download is not None:
            self._download.cancel()
            self._download.wait(5000)
        if not self._confirm_discard():
            e.ignore()
            return
        if self.editor_proc is not None and self.editor_proc.isRunning():
            self._editor_jobs.clear()
            self.editor_proc.cancel()
            self.editor_proc.wait(60000)
        self.video_editor.shutdown()
        self._teardown_video()
        if self._hw_probe.isRunning():
            self._hw_probe.wait(3000)
        self.settings.save()
        e.accept()
