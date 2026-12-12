"""Batch processing: video → per-frame masks, resumable.

The processor only decodes frames that still have no mask, in batches, so RAM
stays bounded and a crash/stop loses at most the current batch.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from core.detail_protection import fill_interior_details
from core.mask_refinement import clean_mask, refine_edges
from core.mask_store import MaskStore
from core.temporal_consistency import FlowWarper, SceneCutDetector, small_gray, stabilize
from core.video_loader import VideoInfo, VideoLoader

log = logging.getLogger(__name__)


class Segmenter(Protocol):
    batch_dynamic: bool

    def predict_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]: ...


@dataclass
class ProcessStats:
    total: int            # frames in the requested range
    done: int             # frames with a mask in that range (incl. earlier runs)
    processed_now: int    # frames computed in this run
    fps: float
    eta_s: float
    last_index: int
    cancelled: bool = False

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 1.0


def _runs(indices: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for i in indices:
        if runs and runs[-1][1] == i:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return runs


class VideoProcessor:
    def __init__(self, info: VideoInfo, segmenter: Segmenter, store: MaskStore,
                 batch_size: int = 4, start: int = 0, end: int | None = None) -> None:
        self.info = info
        self.seg = segmenter
        self.store = store
        self.batch_size = max(1, batch_size)
        self.start = max(0, start)
        self.end = info.frame_count if end is None else min(end, info.frame_count)

    def run(self,
            on_progress: Callable[[ProcessStats], None] | None = None,
            should_stop: Callable[[], bool] | None = None,
            on_preview: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
            preview_interval: float = 0.7) -> ProcessStats:
        total = self.end - self.start
        todo = self.store.missing(self.start, self.end)
        already = total - len(todo)
        stats = ProcessStats(total, already, 0, 0.0, 0.0, -1)
        if not todo:
            if on_progress:
                on_progress(stats)
            return stats
        log.info("Обработка: %d кадров из %d (уже готово %d)", len(todo), total, already)

        # Static-batch models run frame by frame; then Stop reacts after one frame.
        step = self.batch_size if getattr(self.seg, "batch_dynamic", False) else 1
        t0 = time.monotonic()
        last_preview = 0.0
        with VideoLoader(self.info) as loader:  # own decoder, preview cache untouched
            for a, b in _runs(todo):
                for batch in loader.iter_batches(step, a, b):
                    if should_stop and should_stop():
                        stats.cancelled = True
                        return stats
                    idxs = [i for i, _ in batch]
                    frames = [f for _, f in batch]
                    alphas = self.seg.predict_batch(frames)
                    if len(alphas) != len(idxs):
                        raise RuntimeError(f"Модель вернула {len(alphas)} масок на {len(idxs)} кадров")
                    for i, alpha in zip(idxs, alphas, strict=True):
                        self.store.save(i, alpha)
                    stats.processed_now += len(batch)
                    stats.done += len(batch)
                    stats.last_index = idxs[-1]
                    elapsed = max(1e-6, time.monotonic() - t0)
                    stats.fps = stats.processed_now / elapsed
                    stats.eta_s = (total - stats.done) / stats.fps if stats.fps > 0 else 0.0
                    if on_progress:
                        on_progress(stats)
                    now = time.monotonic()
                    if on_preview and now - last_preview >= preview_interval:
                        last_preview = now
                        on_preview(idxs[-1], frames[-1], alphas[-1])
                if loader.frame_count < self.end:  # container over-reported frames
                    log.warning("Видео короче, чем указано в контейнере: %d кадров", loader.frame_count)
                    stats.total = total = loader.frame_count - self.start
                    break
        log.info("Обработка завершена: %d кадров за %.1f с (%.2f кадр/с)",
                 stats.processed_now, time.monotonic() - t0, stats.fps)
        return stats


# ============================================================================
# Refinement pass (stage 3): clean-up → temporal stabilisation → edge refinement
# ============================================================================
REFINE_VERSION = 2


@dataclass(frozen=True)
class RefineOptions:
    cleanup: bool = True
    details: bool = True          # keep eyes / mouth / interior details (stage 4)
    temporal: bool = True
    edges: bool = True
    scene_threshold: float = 0.45

    def signature(self, raw_signature: dict | None) -> dict:
        return {"version": REFINE_VERSION, "raw": raw_signature, **asdict(self)}


class SceneIndex:
    """Scene cuts found so far, persisted in <work dir>/scenes.json.
    cuts = indices of the first frame of each new scene (frame 0 implied)."""

    def __init__(self, root: Path, frame_count: int) -> None:
        self.path = Path(root) / "scenes.json"
        self.frame_count = frame_count
        self.cuts: set[int] = set()
        self.scanned: set[int] = set()       # frames whose cut flag is known
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("frame_count") == frame_count:
                self.cuts = {int(c) for c in data.get("cuts", [])}
                self.scanned = set(range(int(data.get("scanned_to", 0))))
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    def save(self) -> None:
        upto = 0
        while upto in self.scanned:
            upto += 1
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"frame_count": self.frame_count, "cuts": sorted(self.cuts),
                                   "scanned_to": upto}), encoding="utf-8")
        os.replace(tmp, self.path)

    def complete(self) -> bool:
        return len(self.scanned) >= self.frame_count

    def scenes(self) -> list[tuple[int, int]]:
        """[start, end) of every scene."""
        bounds = [0] + sorted(c for c in self.cuts if 0 < c < self.frame_count) + [self.frame_count]
        return [(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b > a]

    def scene_of(self, idx: int) -> tuple[int, int]:
        for a, b in self.scenes():
            if a <= idx < b:
                return a, b
        return 0, self.frame_count


class RefinePass:
    def __init__(self, info: VideoInfo, raw: MaskStore, final: MaskStore, opts: RefineOptions,
                 start: int = 0, end: int | None = None) -> None:
        self.info, self.raw, self.final, self.opts = info, raw, final, opts
        self.start = max(0, start)
        self.end = info.frame_count if end is None else min(end, info.frame_count)
        self.scenes = SceneIndex(final.root, info.frame_count)

    def _cleaned(self, idx: int) -> np.ndarray | None:
        a = self.raw.load(idx)
        if a is None:
            return None
        return clean_mask(a) if self.opts.cleanup else a

    def run(self, on_progress: Callable[[ProcessStats], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> ProcessStats:
        total = self.end - self.start
        todo = self.final.missing(self.start, self.end)
        need_scan = any(i not in self.scenes.scanned for i in range(self.start, self.end))
        stats = ProcessStats(total, total - len(todo), 0, 0.0, 0.0, -1)
        if not todo and not need_scan:
            if on_progress:
                on_progress(stats)
            return stats
        todo_set = set(todo)
        # start one frame early so the previous final mask / histogram are known
        begin = max(0, (todo[0] if todo else self.start) - 1)
        if need_scan:
            begin = min(begin, min(i for i in range(self.start, self.end) if i not in self.scenes.scanned))
            begin = max(0, begin - 1)
        log.info("Уточнение масок: %d кадров (сцены %s)", len(todo), "сканируются" if need_scan else "известны")

        cutdet = SceneCutDetector(self.opts.scene_threshold)
        warper = FlowWarper()
        t0 = time.monotonic()
        prev = None   # dict(idx, gray, final)
        cur = None    # dict(idx, frame, gray, mask)

        def finish(c: dict, nxt: dict | None) -> np.ndarray:
            i = c["idx"]
            if i not in todo_set:
                done = self.final.load(i)
                if done is not None:
                    return done
            m = c["mask"]
            if self.opts.temporal and prev is not None and nxt is not None and prev["valid"] and nxt["valid"] \
                    and prev["idx"] == i - 1 and i not in self.scenes.cuts and (i + 1) not in self.scenes.cuts:
                pw, pok = warper.warp_to(c["gray"], prev["gray"], prev["final"])
                nw, nok = warper.warp_to(c["gray"], nxt["gray"], nxt["mask"])
                m = stabilize(m, pw, pok, nw, nok)
            if self.opts.edges:
                m = refine_edges(m, c["frame"])
            return m

        with VideoLoader(self.info) as loader:
            for idx, frame in loader.iter_frames(begin, self.end):
                if should_stop and should_stop():
                    stats.cancelled = True
                    break
                is_cut, _ = cutdet.update(frame)
                if idx == begin and idx > 0:
                    is_cut = idx in self.scenes.cuts      # no previous frame decoded
                elif is_cut:
                    self.scenes.cuts.add(idx)
                else:
                    self.scenes.cuts.discard(idx)
                self.scenes.scanned.add(idx)
                mask = self._cleaned(idx)
                valid = mask is not None
                if valid and self.opts.details:
                    mask = fill_interior_details(mask, frame)
                if mask is None:
                    if idx >= self.start:
                        raise RuntimeError(f"Нет маски нейросети для кадра {idx}: сначала выполните обработку")
                    mask = np.zeros(frame.shape[:2], np.float32)
                nxt = {"idx": idx, "frame": frame, "gray": small_gray(frame), "mask": mask, "valid": valid}
                if cur is not None:
                    self._emit(cur, finish(cur, nxt), stats, todo_set, t0, total, on_progress)
                    prev = {"idx": cur["idx"], "gray": cur["gray"], "final": self._last_final,
                            "valid": cur["valid"]}
                cur = nxt
                if idx % 200 == 0:
                    self.scenes.save()
            if cur is not None and not stats.cancelled:
                self._emit(cur, finish(cur, None), stats, todo_set, t0, total, on_progress)
        self.scenes.save()
        log.info("Уточнение: %d кадров за %.1f с, сцен: %d", stats.processed_now,
                 time.monotonic() - t0, len(self.scenes.scenes()))
        return stats

    def _emit(self, c: dict, final: np.ndarray, stats: ProcessStats, todo_set: set[int], t0: float,
              total: int, on_progress) -> None:
        self._last_final = final
        i = c["idx"]
        if i in todo_set:
            self.final.save(i, final)
            stats.processed_now += 1
            stats.done += 1
            stats.last_index = i
            elapsed = max(1e-6, time.monotonic() - t0)
            stats.fps = stats.processed_now / elapsed
            stats.eta_s = (total - stats.done) / stats.fps if stats.fps > 0 else 0.0
            if on_progress:
                on_progress(stats)
