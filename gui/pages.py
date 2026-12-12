"""Sidebar navigation and the small pages: media library, export history, settings."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from config.settings import TEMP_DIR, user_config_dir
from core.media_cache import ThumbnailStore
from core.video_loader import VIDEO_EXTENSIONS, VideoInfo, format_time
from gui.editor.timeline_view import to_pixmap

log = logging.getLogger(__name__)

PAGES = [("library", "📁  Медиатека"), ("editor", "🎬  Видеоредактор"), ("cutout", "✂  Удаление фона"),
         ("history", "🕘  История экспорта"), ("settings", "⚙  Настройки")]


class Sidebar(QListWidget):
    pageRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedWidth(190)
        self.setIconSize(QSize(18, 18))
        self.setStyleSheet("QListWidget { background: #1f2027; border: none; padding-top: 8px; }"
                           "QListWidget::item { padding: 12px 10px; border-radius: 6px; margin: 2px 6px; }"
                           "QListWidget::item:selected { background: #b8325f; color: white; }"
                           "QListWidget::item:hover:!selected { background: #2c2f39; }")
        for key, label in PAGES:
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, key)
            self.addItem(it)
        self.currentItemChanged.connect(
            lambda cur, _prev: cur and self.pageRequested.emit(cur.data(Qt.ItemDataRole.UserRole)))

    def select(self, key: str) -> None:
        for i in range(self.count()):
            if self.item(i).data(Qt.ItemDataRole.UserRole) == key:
                self.setCurrentRow(i)
                return


def _fmt_size(n: int) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024 or unit == "ГБ":
            return f"{n:.0f} {unit}" if unit == "Б" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


class LibraryPage(QWidget):
    importRequested = Signal()
    addToTimeline = Signal(str)
    openInCutout = Signal(str)
    removeRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        title = QLabel("Медиатека")
        title.setStyleSheet("font-size: 16pt; font-weight: 600;")
        top.addWidget(title)
        top.addStretch(1)
        b_imp = QPushButton("＋ Импорт видео…")
        b_imp.setObjectName("primary")
        b_imp.clicked.connect(lambda: self.importRequested.emit())
        top.addWidget(b_imp)
        lay.addLayout(top)
        hint = QLabel("MP4, MOV, AVI, MKV, WebM и др. Можно перетащить файлы в окно. "
                      "Двойной щелчок — добавить в конец монтажа.")
        hint.setObjectName("muted")
        lay.addWidget(hint)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setIconSize(QSize(240, 135))
        self.list.setGridSize(QSize(270, 230))
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setWordWrap(True)
        self.list.itemDoubleClicked.connect(lambda it: self.addToTimeline.emit(it.data(Qt.ItemDataRole.UserRole)))
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        for text, sig in (("Добавить в монтаж", self.addToTimeline), ("Открыть в «Удалении фона»", self.openInCutout),
                          ("Убрать из медиатеки", self.removeRequested)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, s=sig: self._emit_selected(s))
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self._paths: list[str] = []

    def _emit_selected(self, sig) -> None:
        it = self.list.currentItem()
        if it is None:
            QMessageBox.information(self, "Медиатека", "Выберите видео в списке.")
            return
        sig.emit(it.data(Qt.ItemDataRole.UserRole))

    def paths(self) -> list[str]:
        return list(self._paths)

    def add(self, info: VideoInfo) -> None:
        if info.path in self._paths:
            return
        self._paths.append(info.path)
        it = QListWidgetItem(f"{Path(info.path).name}\n{format_time(info.duration)} · {info.resolution} · "
                             f"{info.fps:.2f} fps · {_fmt_size(info.file_size)}")
        it.setData(Qt.ItemDataRole.UserRole, info.path)
        it.setToolTip(f"{info.path}\nКодек: {info.codec}\nЗвук: {info.audio_codec or 'нет'}\n"
                      f"Кадров: {info.frame_count}")
        try:
            st = ThumbnailStore(info, height=135)
            t = st.get(min(info.frame_count - 1, int(info.fps)))      # a frame at ~1 s
            st.close()
            if t is not None:
                it.setIcon(QIcon(to_pixmap(t)))
        except Exception as exc:
            log.warning("Обложка %s: %s", info.path, exc)
            it.setIcon(QIcon(QPixmap(240, 135)))
        self.list.addItem(it)

    def remove(self, path: str) -> None:
        if path in self._paths:
            self._paths.remove(path)
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == path:
                self.list.takeItem(i)
                return

    def clear(self) -> None:
        self._paths.clear()
        self.list.clear()


def history_path() -> Path:
    return user_config_dir() / "export_history.json"


def load_history() -> list[dict]:
    try:
        data = json.loads(history_path().read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def add_history(entry: dict) -> None:
    items = load_history()
    items.insert(0, {**entry, "time": time.strftime("%Y-%m-%d %H:%M")})
    try:
        history_path().parent.mkdir(parents=True, exist_ok=True)
        history_path().write_text(json.dumps(items[:300], ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as exc:
        log.warning("История экспорта не сохранена: %s", exc)


class HistoryPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        title = QLabel("История экспорта")
        title.setStyleSheet("font-size: 16pt; font-weight: 600;")
        lay.addWidget(title)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Когда", "Файл", "Формат", "Длительность", "Размер кадра"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._open(r, folder=False))
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        b1 = QPushButton("Открыть файл")
        b1.clicked.connect(lambda: self._open(self.table.currentRow(), folder=False))
        b2 = QPushButton("Открыть папку")
        b2.clicked.connect(lambda: self._open(self.table.currentRow(), folder=True))
        b3 = QPushButton("Очистить историю")
        b3.clicked.connect(self._clear)
        for b in (b1, b2, b3):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.items: list[dict] = []
        self.reload()

    def reload(self) -> None:
        self.items = load_history()
        self.table.setRowCount(len(self.items))
        for r, e in enumerate(self.items):
            exists = Path(e.get("path", "")).exists()
            vals = [e.get("time", ""), e.get("path", "") + ("" if exists else "  (файл удалён)"), e.get("format", ""),
                    format_time(float(e.get("duration", 0))), e.get("size", "")]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))

    def _open(self, row: int, folder: bool) -> None:
        if not 0 <= row < len(self.items):
            return
        p = Path(self.items[row].get("path", ""))
        target = p.parent if folder else p
        if not target.exists():
            QMessageBox.warning(self, "Не найдено", f"{target}\nне существует.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _clear(self) -> None:
        if QMessageBox.question(self, "История", "Очистить список? Сами файлы не удаляются.") \
                == QMessageBox.StandardButton.Yes:
            try:
                history_path().unlink(missing_ok=True)
            except OSError:
                pass
            self.reload()


class SettingsPage(QWidget):
    openCutoutSettings = Signal()

    def __init__(self, ffmpeg, parent=None) -> None:
        super().__init__(parent)
        self.ff = ffmpeg
        lay = QVBoxLayout(self)
        title = QLabel("Настройки")
        title.setStyleSheet("font-size: 16pt; font-weight: 600;")
        lay.addWidget(title)
        self.lbl = QLabel()
        self.lbl.setWordWrap(True)
        self.lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.lbl)
        row = QHBoxLayout()
        b1 = QPushButton("Настройки нейросети и качества…")
        b1.clicked.connect(lambda: self.openCutoutSettings.emit())
        b2 = QPushButton("Открыть папку логов и настроек")
        b2.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(user_config_dir()))))
        b3 = QPushButton("Очистить кэш миниатюр")
        b3.clicked.connect(self._clear_thumbs)
        for b in (b1, b2, b3):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)

    def set_info(self, hw_lines: list[str]) -> None:
        enc = self.ff.encoders() if self.ff.ffmpeg else set()
        codecs = ", ".join(f"{n} {'✓' if c in enc else '✗'}" for n, c in
                           (("H.264", "libx264"), ("H.265", "libx265"), ("VP9", "libvpx-vp9"),
                            ("ProRes 4444", "prores_ks"), ("Opus", "libopus"), ("AAC", "aac")))
        self.lbl.setText("\n".join(hw_lines + ["", f"FFmpeg: {self.ff.version() or 'не найден'}",
                                               f"Кодировщики: {codecs}", "",
                                               f"Папка промежуточных файлов: {TEMP_DIR}"]))

    def _clear_thumbs(self) -> None:
        d = TEMP_DIR / "thumbs"
        n = 0
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.endswith(".jpg"):
                    try:
                        os.remove(os.path.join(root, f))
                        n += 1
                    except OSError:
                        pass
        QMessageBox.information(self, "Кэш", f"Удалено миниатюр: {n}")


def ask_video_files(parent, start_dir: str) -> list[str]:
    flt = "Видео (" + " ".join(f"*{e}" for e in VIDEO_EXTENSIONS) + ");;Все файлы (*)"
    files, _ = QFileDialog.getOpenFileNames(parent, "Импорт видео", start_dir, flt)
    return files
