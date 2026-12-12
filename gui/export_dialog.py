"""Export dialog (stage 6) and its background thread."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QProgressDialog, QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from config.settings import OUTPUT_DIR, AppSettings
from core.export_manager import FORMATS, ExportError, Exporter, ExportOptions
from core.mask_store import MaskSet
from core.video_loader import VideoInfo
from utils.ffmpeg_manager import FFmpegManager

log = logging.getLogger(__name__)

QUALITIES = [("high", "Высокое"), ("medium", "Среднее"), ("small", "Компактный файл")]


class ExportThread(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)          # list[ExportResult]
    failed = Signal(str)

    def __init__(self, exporter: Exporter, jobs: list[ExportOptions], parent=None) -> None:
        super().__init__(parent)
        self.exporter, self.jobs = exporter, jobs
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        results = []
        try:
            for k, job in enumerate(self.jobs):
                label = FORMATS[job.fmt][0] + (f" ({k + 1}/{len(self.jobs)})" if len(self.jobs) > 1 else "")
                results.append(self.exporter.run(job, lambda d, t, lb=label: self.progress.emit(d, t, lb),
                                                 lambda: self._stop))
                if self._stop:
                    break
            self.done.emit(results)
        except ExportError as exc:
            self.failed.emit(str(exc))
        except OSError as exc:
            log.exception("Ошибка записи при экспорте")
            self.failed.emit(f"Ошибка записи: {exc}")
        except Exception as exc:
            log.exception("Ошибка экспорта")
            self.failed.emit(f"Ошибка экспорта: {exc}\nПодробности в логе.")


class ExportDialog(QDialog):
    def __init__(self, info: VideoInfo, masks: MaskSet, ffmpeg: FFmpegManager, settings: AppSettings,
                 current: int, scene: tuple[int, int], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Экспорт с прозрачностью")
        self.setMinimumWidth(560)
        self.info, self.masks, self.ff, self.settings = info, masks, ffmpeg, settings
        self.scene = scene
        self.exporter = Exporter(info, masks, ffmpeg)
        self.thread: ExportThread | None = None

        form = QFormLayout()
        self.cmb_fmt = QComboBox()
        for key, (label, _) in FORMATS.items():
            self.cmb_fmt.addItem(label, key)
        self.cmb_fmt.setCurrentIndex(max(0, list(FORMATS).index(settings.export_format)
                                         if settings.export_format in FORMATS else 0))
        self.cmb_fmt.currentIndexChanged.connect(self._format_changed)
        form.addRow("Формат:", self.cmb_fmt)
        self.lbl_fmt = QLabel()
        self.lbl_fmt.setObjectName("muted")
        self.lbl_fmt.setWordWrap(True)
        form.addRow("", self.lbl_fmt)

        path_row = QHBoxLayout()
        self.ed_path = QLineEdit()
        btn = QPushButton("Обзор…")
        btn.clicked.connect(self._browse)
        path_row.addWidget(self.ed_path, 1)
        path_row.addWidget(btn)
        w = QWidget()
        w.setLayout(path_row)
        form.addRow("Куда:", w)

        rng = QHBoxLayout()
        self.rb_all = QRadioButton("Всё видео")
        self.rb_scene = QRadioButton(f"Текущая сцена ({scene[0]}–{scene[1] - 1})")
        self.rb_custom = QRadioButton("Кадры")
        self.rb_all.setChecked(True)
        grp = QButtonGroup(self)
        for rb in (self.rb_all, self.rb_scene, self.rb_custom):
            grp.addButton(rb)
            rng.addWidget(rb)
        self.sp_from = QSpinBox()
        self.sp_to = QSpinBox()
        for sp in (self.sp_from, self.sp_to):
            sp.setRange(0, info.frame_count - 1)
        self.sp_from.setValue(current)
        self.sp_to.setValue(info.frame_count - 1)
        rng.addWidget(self.sp_from)
        rng.addWidget(QLabel("–"))
        rng.addWidget(self.sp_to)
        w = QWidget()
        w.setLayout(rng)
        form.addRow("Диапазон:", w)

        fps_row = QHBoxLayout()
        self.chk_fps = QCheckBox("Как в исходнике")
        self.chk_fps.setChecked(True)
        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(1.0, 240.0)
        self.sp_fps.setDecimals(3)
        self.sp_fps.setValue(round(info.fps, 3))
        self.sp_fps.setEnabled(False)
        self.chk_fps.toggled.connect(lambda on: self.sp_fps.setEnabled(not on))
        fps_row.addWidget(self.chk_fps)
        fps_row.addWidget(self.sp_fps)
        fps_row.addWidget(QLabel(f"(исходник {info.fps:.3f})"))
        w = QWidget()
        w.setLayout(fps_row)
        form.addRow("FPS:", w)

        self.cmb_q = QComboBox()
        for key, label in QUALITIES:
            self.cmb_q.addItem(label, key)
        self.cmb_q.setCurrentIndex(max(0, [k for k, _ in QUALITIES].index(settings.export_quality)
                                       if settings.export_quality in dict(QUALITIES) else 0))
        form.addRow("Качество:", self.cmb_q)

        self.chk_audio = QCheckBox("Сохранить звук" + ("" if info.has_audio else " (в исходнике звука нет)"))
        self.chk_audio.setChecked(settings.export_audio and info.has_audio)
        self.chk_audio.setEnabled(info.has_audio)
        self.chk_decon = QCheckBox("Очистить цвет краёв от старого фона")
        self.chk_decon.setChecked(settings.export_decontaminate)
        self.chk_decon.setToolTip("Убирает кайму исходного фона на полупрозрачных краях (волосы, сглаживание)")
        self.chk_mask = QCheckBox("Дополнительно сохранить маску (ч/б PNG) в соседнюю папку")
        self.chk_missing = QCheckBox("Кадры без маски экспортировать прозрачными")
        for c in (self.chk_audio, self.chk_decon, self.chk_mask, self.chk_missing):
            form.addRow("", c)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        bb = QDialogButtonBox()
        self.btn_go = bb.addButton("Экспортировать", QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton("Закрыть", QDialogButtonBox.ButtonRole.RejectRole)
        bb.accepted.connect(self._start)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._format_changed()

    # -- helpers --------------------------------------------------------------------
    def _fmt(self) -> str:
        return self.cmb_fmt.currentData()

    def _default_path(self) -> Path:
        base = Path(self.settings.export_dir) if self.settings.export_dir else OUTPUT_DIR
        stem = Path(self.info.path).stem + "_cutout"
        ext = FORMATS[self._fmt()][1]
        if self._fmt() == "mask_png":
            stem = Path(self.info.path).stem + "_mask"
        return base / (stem + ext)

    def _format_changed(self) -> None:
        f = self._fmt()
        notes = {
            "webm": "Прозрачность поддерживают браузеры, OBS, CapCut, After Effects (через плагин), Premiere.",
            "mov": "Профессиональный формат для монтажа (Premiere, DaVinci Resolve, After Effects, "
                   "Final Cut). Файлы большие.",
            "png": "Каждый кадр — отдельный PNG с прозрачностью; звук сохраняется в audio.wav рядом.",
            "mask_png": "Чёрно-белая маска: белое — персонаж, чёрное — фон.",
            "mask_mp4": "Чёрно-белая маска одним видео — для эффектов Track Matte / Luma Key.",
        }
        self.lbl_fmt.setText(notes.get(f, ""))
        self.ed_path.setText(str(self._default_path()))
        video = f in ("webm", "mov")
        self.chk_audio.setEnabled(self.info.has_audio and f in ("webm", "mov", "png"))
        self.chk_decon.setEnabled(f in ("webm", "mov", "png"))
        self.chk_mask.setEnabled(f in ("webm", "mov", "png"))
        self.cmb_q.setEnabled(f in ("webm", "mask_mp4"))
        if not video and f == "mov":
            pass

    def _browse(self) -> None:
        f = self._fmt()
        if FORMATS[f][1]:
            ext = FORMATS[f][1]
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить как", self.ed_path.text(), f"*{ext}")
            if path and not path.lower().endswith(ext):
                path += ext
        else:
            path = QFileDialog.getExistingDirectory(self, "Папка для кадров", str(Path(self.ed_path.text()).parent))
            if path:
                path = str(Path(path) / Path(self.ed_path.text()).name)
        if path:
            self.ed_path.setText(path)

    def _range(self) -> tuple[int, int]:
        if self.rb_scene.isChecked():
            return self.scene
        if self.rb_custom.isChecked():
            a, b = sorted((self.sp_from.value(), self.sp_to.value()))
            return a, b + 1
        return 0, self.info.frame_count

    # -- run --------------------------------------------------------------------------
    def _start(self) -> None:
        f = self._fmt()
        out = Path(self.ed_path.text().strip())
        if not str(out):
            return
        start, end = self._range()
        if FORMATS[f][1] and out.exists():
            r = QMessageBox.question(self, "Файл существует", f"{out}\n\nПерезаписать?")
            if r != QMessageBox.StandardButton.Yes:
                return
        if not self.chk_missing.isChecked():
            miss = self.exporter.missing_frames(start, end)
            if miss:
                QMessageBox.warning(self, "Не все кадры обработаны",
                                    f"У {len(miss)} кадров диапазона нет маски (первый — {miss[0]}).\n"
                                    "Обработайте видео или включите «Кадры без маски экспортировать прозрачными».")
                return
        common = dict(start=start, end=end, fps=None if self.chk_fps.isChecked() else self.sp_fps.value(),
                      quality=self.cmb_q.currentData(), audio=self.chk_audio.isChecked(),
                      decontaminate=self.chk_decon.isChecked(),
                      missing_as_transparent=self.chk_missing.isChecked())
        jobs = [ExportOptions(f, out, **common)]
        if self.chk_mask.isEnabled() and self.chk_mask.isChecked():
            mask_dir = out.with_name(out.stem + "_mask") if FORMATS[f][1] else out.with_name(out.name + "_mask")
            jobs.append(ExportOptions("mask_png", mask_dir, **common))

        s = self.settings
        s.export_format, s.export_quality = f, self.cmb_q.currentData()
        s.export_audio, s.export_decontaminate = self.chk_audio.isChecked(), self.chk_decon.isChecked()
        s.export_dir = str(out.parent)
        s.save()

        dlg = QProgressDialog("Подготовка…", "Остановить", 0, 1000, self)
        dlg.setWindowTitle("Экспорт")
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        self.thread = ExportThread(self.exporter, jobs, self)

        def prog(d: int, t: int, label: str) -> None:
            dlg.setValue(int(d / max(1, t) * 1000))
            dlg.setLabelText(f"{label}\nкадр {d} из {t}")

        def done(results) -> None:
            dlg.close()
            lines = []
            for r in results:
                lines.append(f"{r.path}\n{r.frames} кадров за {r.seconds:.0f} с"
                             + (", со звуком" if r.audio else ""))
                lines += [f"  • {n}" for n in r.notes]
            box = QMessageBox(self)
            box.setWindowTitle("Экспорт завершён")
            box.setText("Готово:\n\n" + "\n\n".join(lines))
            open_btn = box.addButton("Открыть папку", QMessageBox.ButtonRole.ActionRole)
            box.addButton("OK", QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            if box.clickedButton() is open_btn and results:
                target = results[0].path if results[0].path.is_dir() else results[0].path.parent
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

        def failed(msg: str) -> None:
            dlg.close()
            QMessageBox.critical(self, "Экспорт не выполнен", msg)

        self.thread.progress.connect(prog)
        self.thread.done.connect(done)
        self.thread.failed.connect(failed)
        dlg.canceled.connect(self.thread.cancel)
        self.thread.start()

    def reject(self) -> None:
        if self.thread is not None and self.thread.isRunning():
            self.thread.cancel()
            self.thread.wait(30000)
        super().reject()
