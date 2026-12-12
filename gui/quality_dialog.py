"""Quality report dialog (stage 7): summary + list of problem frames."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from core.mask_store import MaskSet
from core.quality_metrics import QualityReport, analyze
from core.video_loader import format_time

log = logging.getLogger(__name__)


class QualityThread(QThread):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, masks: MaskSet, scenes, parent=None) -> None:
        super().__init__(parent)
        self.masks, self.scenes = masks, scenes
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            rep = analyze(self.masks, self.scenes, on_progress=lambda d, t: self.progress.emit(d, t),
                          should_stop=lambda: self._stop)
            self.done.emit(rep)
        except Exception as exc:
            log.exception("Ошибка анализа качества")
            self.failed.emit(str(exc))


class QualityDialog(QDialog):
    goToFrame = Signal(int)

    def __init__(self, masks: MaskSet, scenes, fps: float, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Отчёт о качестве выделения")
        self.resize(720, 640)
        self.fps = fps
        self.report: QualityReport | None = None
        lay = QVBoxLayout(self)
        self.lbl_score = QLabel("Анализ масок…")
        self.lbl_score.setStyleSheet("font-size: 15pt; font-weight: 600;")
        lay.addWidget(self.lbl_score)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        lay.addWidget(self.bar)
        self.summary = QTableWidget(0, 2)
        self.summary.setHorizontalHeaderLabels(["Проверка", "Результат"])
        self.summary.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.summary.horizontalHeader().setStretchLastSection(True)
        self.summary.verticalHeader().setVisible(False)
        lay.addWidget(self.summary, 2)
        lbl = QLabel("Проблемные кадры (двойной щелчок — перейти к кадру и исправить кистью):")
        lbl.setObjectName("muted")
        lay.addWidget(lbl)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Кадр", "Время", "Проблемы"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(self._go)
        lay.addWidget(self.table, 3)
        row = QHBoxLayout()
        self.btn_csv = QPushButton("Сохранить CSV…")
        self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self._save_csv)
        btn_close = QPushButton("Закрыть")
        btn_close.clicked.connect(self.close)
        row.addWidget(self.btn_csv)
        row.addStretch(1)
        row.addWidget(btn_close)
        lay.addLayout(row)

        self.thread = QualityThread(masks, scenes, self)
        self.thread.progress.connect(lambda d, t: self.bar.setValue(int(d / max(1, t) * 1000)))
        self.thread.done.connect(self._show)
        self.thread.failed.connect(lambda m: QMessageBox.critical(self, "Ошибка", m))
        self.thread.start()

    def _show(self, rep: QualityReport) -> None:
        self.report = rep
        self.bar.setValue(1000)
        self.bar.hide()
        score = rep.score()
        verdict = "отлично" if score >= 95 else "хорошо" if score >= 85 else "есть что исправить"
        self.lbl_score.setText(f"Кадров без проблем: {score}% — {verdict}")
        items = list(rep.summary().items())
        self.summary.setRowCount(len(items))
        for r, (k, v) in enumerate(items):
            self.summary.setItem(r, 0, QTableWidgetItem(k))
            self.summary.setItem(r, 1, QTableWidgetItem(v))
        probs = rep.problem_frames()
        self.table.setRowCount(len(probs))
        for r, q in enumerate(probs):
            self.table.setItem(r, 0, QTableWidgetItem(str(q.index)))
            self.table.setItem(r, 1, QTableWidgetItem(format_time(q.index / self.fps if self.fps else 0)))
            self.table.setItem(r, 2, QTableWidgetItem(", ".join(q.problems)))
        self.btn_csv.setEnabled(True)

    def _go(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item:
            self.goToFrame.emit(int(item.text()))

    def _save_csv(self) -> None:
        if self.report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить отчёт", "quality_report.csv", "CSV (*.csv)")
        if path:
            try:
                self.report.save_csv(Path(path))
            except OSError as exc:
                QMessageBox.critical(self, "Ошибка", str(exc))

    def closeEvent(self, e) -> None:
        if self.thread.isRunning():
            self.thread.cancel()
            self.thread.wait(10000)
        super().closeEvent(e)
