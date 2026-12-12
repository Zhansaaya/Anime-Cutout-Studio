"""Background threads: model download, full processing pipeline, character selection."""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

from core.anime_segmentation import IsnetAnimeSegmenter, SegmentationError
from core.character_tracker import CharacterTracker
from core.mask_store import MaskSet
from core.model_manager import DownloadCancelled, ModelError, ModelSpec, download_model, verify_model
from core.video_loader import VideoInfo
from core.video_processor import ProcessStats, RefineOptions, RefinePass, SceneIndex, VideoProcessor

log = logging.getLogger(__name__)

PHASES = {1: "нейросеть", 2: "уточнение краёв и стабилизация", 3: "выбор персонажа"}


class ModelDownloadThread(QThread):
    progress = Signal(int, int)    # done bytes, total bytes
    done = Signal(str)             # path
    failed = Signal(str)           # message ("" = cancelled by user)

    def __init__(self, spec: ModelSpec, parent=None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            path = download_model(self.spec, progress=lambda d, t: self.progress.emit(d, t),
                                  should_stop=lambda: self._stop)
            self.done.emit(str(path))
        except DownloadCancelled:
            self.failed.emit("")
        except ModelError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            log.exception("Ошибка скачивания модели")
            self.failed.emit(f"Неожиданная ошибка: {exc}")


def raw_signature(spec: ModelSpec, input_size: int, detail: bool) -> dict:
    sig = {"model": spec.id, "sha256": spec.sha256, "input_size": input_size}
    if detail:                      # masks from stage 2 (no "detail" key) stay compatible with detail off
        sig["detail"] = True
    return sig


class ProcessingThread(QThread):
    status = Signal(str)
    device = Signal(str)
    progress = Signal(int, object)         # phase (1..3), ProcessStats
    preview = Signal(int, object, object)  # index, frame BGR, alpha
    incompatible = Signal()                # existing masks were made with other model/settings
    finished_ok = Signal(object)           # ProcessStats of the last phase (check .cancelled)
    failed = Signal(str)

    def __init__(self, info: VideoInfo, masks: MaskSet, spec: ModelSpec, *, device: str, input_size: int,
                 batch_size: int, start: int, end: int, detail: bool, refine: RefineOptions,
                 character_mode: str, selections: dict, skip_segmentation: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.info, self.masks, self.spec = info, masks, spec
        self.device_pref, self.input_size, self.batch_size = device, input_size, batch_size
        self.start_idx, self.end_idx = start, end
        self.detail, self.refine_opts = detail, refine
        self.character_mode, self.selections = character_mode, selections
        self.skip_segmentation = skip_segmentation
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def _stopped(self) -> bool:
        return self._stop

    def run(self) -> None:
        try:
            stats = self._run()
            if stats is not None:
                self.finished_ok.emit(stats)
        except DownloadCancelled:
            self.failed.emit("")
        except (ModelError, SegmentationError) as exc:
            self.failed.emit(str(exc))
        except OSError as exc:
            log.exception("Ошибка записи результата")
            self.failed.emit(f"Не удалось сохранить маски (диск заполнен или нет доступа?): {exc}")
        except MemoryError:
            self.failed.emit("Недостаточно оперативной памяти. Уменьшите «Пакет кадров», выключите "
                             "детальный режим и закройте другие программы.")
        except Exception as exc:
            log.exception("Ошибка обработки")
            self.failed.emit(f"Ошибка обработки: {exc}\nПодробности в логе.")

    def _run(self) -> ProcessStats | None:
        m = self.masks
        stats: ProcessStats | None = None

        # ---- phase 1: neural network -------------------------------------------
        if not self.skip_segmentation:
            self.status.emit("Проверка модели (SHA-256)…")
            path = verify_model(self.spec, should_stop=self._stopped)
            self.status.emit("Загрузка нейросети…")
            seg = IsnetAnimeSegmenter(path, self.device_pref, self.input_size, detail=self.detail)
            self.device.emit(seg.device_name)
            sig = raw_signature(self.spec, seg.size, self.detail)
            if not m.raw.compatible(sig):
                self.incompatible.emit()
                return None
            m.raw.set_signature(sig)
            if self._stop:
                return None
            todo = m.raw.missing(self.start_idx, self.end_idx)
            self.status.emit(f"Шаг 1/3: нейросеть ({seg.device_name})…")
            proc = VideoProcessor(self.info, seg, m.raw, self.batch_size, self.start_idx, self.end_idx)
            stats = proc.run(on_progress=lambda s: self.progress.emit(1, s), should_stop=self._stopped,
                             on_preview=lambda i, f, a: self.preview.emit(i, f, a))
            for i in todo:                 # refined masks of re-computed frames are stale
                if m.raw.has(i):
                    m.final.remove(i)
            if stats.cancelled:
                return stats

        # ---- phase 2: clean-up, temporal stabilisation, edges ---------------------------
        fsig = self.refine_opts.signature(m.raw.signature())
        full_range = self.start_idx == 0 and self.end_idx >= self.info.frame_count
        scenes_known = SceneIndex(m.root, self.info.frame_count).complete()
        if m.final.signature() != fsig or (full_range and not scenes_known):
            # different settings, or earlier single-frame tests refined without neighbours/scenes
            m.final.clear()
            m.final.set_signature(fsig)
        self.status.emit("Шаг 2/3: уточнение краёв и стабилизация…")
        refine = RefinePass(self.info, m.raw, m.final, self.refine_opts, self.start_idx, self.end_idx)
        stats = refine.run(on_progress=lambda s: self.progress.emit(2, s), should_stop=self._stopped)
        if stats.cancelled:
            return stats

        # ---- phase 3: character selection --------------------------------------------------
        scenes = SceneIndex(m.root, self.info.frame_count)
        if scenes.complete() and (self.character_mode != "all" or m.select.count()):
            self.status.emit("Шаг 3/3: выбор персонажа…")
            CharacterTracker(m.final, m.raw, m.select, scenes).run(
                self.character_mode, self.selections, should_stop=self._stopped)
        return stats


class SelectionThread(QThread):
    """Re-applies the character selection only (fast; no network, no video decoding)."""
    done = Signal(object)        # TrackStats
    failed = Signal(str)

    def __init__(self, masks: MaskSet, frame_count: int, mode: str, selections: dict, parent=None) -> None:
        super().__init__(parent)
        self.masks, self.frame_count, self.mode, self.selections = masks, frame_count, mode, selections
        self._stop = False

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            scenes = SceneIndex(self.masks.root, self.frame_count)
            if not scenes.complete():
                self.failed.emit("Сначала обработайте видео целиком: для отслеживания персонажа "
                                 "нужно знать все сцены.")
                return
            st = CharacterTracker(self.masks.final, self.masks.raw, self.masks.select, scenes).run(
                self.mode, self.selections, should_stop=lambda: self._stop)
            self.done.emit(st)
        except Exception as exc:
            log.exception("Ошибка выбора персонажа")
            self.failed.emit(f"Ошибка выбора персонажа: {exc}")
