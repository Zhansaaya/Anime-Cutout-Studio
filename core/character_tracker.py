"""Character selection and tracking.

Modes:
  all    — every character the network found (no filtering).
  auto   — in every scene, the main character: the largest region, preferring
           the centre of the frame, tracked through the scene.
  select — the user clicks on characters on any frame(s). Each click marks the
           region under it; the selection is tracked forward and backward
           through that scene. Scenes without clicks keep all characters.

Tracking works on the refined masks at ¼ resolution: in each frame the
regions that overlap the (slightly widened) selection of the neighbouring
frame are kept. If the character leaves the frame, nothing is kept (no
invented pixels); when a region reappears near where it was last seen, it is
picked up again.

Limitation: characters that touch each other form one region and are kept or
dropped together (separating them needs an instance model such as SAM 2).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from core.mask_store import MaskStore
from core.video_processor import SceneIndex

log = logging.getLogger(__name__)

SCALE = 4                   # selection masks are stored at 1/SCALE resolution
MODES = ("all", "auto", "select")


@dataclass
class TrackStats:
    scenes_total: int = 0
    scenes_filtered: int = 0
    frames_written: int = 0
    frames_lost: int = 0


def _components(alpha_small: np.ndarray):
    solid = (alpha_small > 0.5).astype(np.uint8)
    return cv2.connectedComponentsWithStats(solid, connectivity=8)


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def pick_main(alpha_small: np.ndarray) -> np.ndarray | None:
    """Largest region, weighted towards the frame centre."""
    n, lab, st, cen = _components(alpha_small)
    if n <= 1:
        return None
    h, w = alpha_small.shape
    best, score = 0, -1.0
    for k in range(1, n):
        dx = (cen[k][0] - w / 2) / (w / 2)
        dy = (cen[k][1] - h / 2) / (h / 2)
        s = st[k, cv2.CC_STAT_AREA] * (1.0 - 0.4 * min(1.0, (dx * dx + dy * dy) ** 0.5))
        if s > score:
            best, score = k, s
    return (lab == best).astype(np.uint8)


def seed_from_points(alpha_small: np.ndarray, points_small: list[tuple[float, float]]) -> np.ndarray | None:
    """Regions under the clicked points (or the nearest region within ~4% of the diagonal)."""
    n, lab, st, _ = _components(alpha_small)
    if n <= 1:
        return None
    h, w = alpha_small.shape
    radius = 0.04 * (h * h + w * w) ** 0.5
    chosen: set[int] = set()
    for x, y in points_small:
        xi, yi = int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))
        k = lab[yi, xi]
        if k == 0:
            # nearest foreground pixel
            win = lab[max(0, int(yi - radius)):int(yi + radius) + 1, max(0, int(xi - radius)):int(xi + radius) + 1]
            ys, xs = np.nonzero(win)
            if len(ys):
                oy, ox = max(0, int(yi - radius)), max(0, int(xi - radius))
                d = (ys + oy - yi) ** 2 + (xs + ox - xi) ** 2
                j = int(np.argmin(d))
                if d[j] <= radius * radius:
                    k = win[ys[j], xs[j]]
        if k:
            chosen.add(int(k))
    if not chosen:
        return None
    return np.isin(lab, list(chosen)).astype(np.uint8)


def track_step(prev_sel: np.ndarray, alpha_small: np.ndarray, search: float) -> np.ndarray | None:
    """Regions of the current frame that overlap the widened previous selection."""
    n, lab, st, _ = _components(alpha_small)
    if n <= 1 or not prev_sel.any():
        return None
    h, w = alpha_small.shape
    dil = cv2.dilate(prev_sel, _disk(search * (h * h + w * w) ** 0.5))
    prev_area = int(prev_sel.sum())
    keep = []
    hits = np.bincount(lab[dil > 0].ravel(), minlength=n)
    for k in range(1, n):
        ov = hits[k]
        if ov and (ov >= 0.15 * st[k, cv2.CC_STAT_AREA] or ov >= 0.15 * prev_area):
            keep.append(k)
    if not keep:
        return None
    return np.isin(lab, keep).astype(np.uint8)


class CharacterTracker:
    def __init__(self, final: MaskStore, raw: MaskStore, select: MaskStore, scenes: SceneIndex) -> None:
        self.final, self.raw, self.select, self.scenes = final, raw, select, scenes
        self._cache: dict[int, np.ndarray] = {}

    def _small(self, idx: int) -> np.ndarray | None:
        if idx in self._cache:
            return self._cache[idx]
        a = self.final.load(idx)
        if a is None:
            a = self.raw.load(idx)
        if a is None:
            return None
        h, w = a.shape
        s = cv2.resize(a, (max(1, w // SCALE), max(1, h // SCALE)), interpolation=cv2.INTER_AREA)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[idx] = s
        return s

    def _write(self, idx: int, sel: np.ndarray | None, stats: TrackStats) -> None:
        small = self._small(idx)
        if small is None:
            return
        if sel is None:
            out = np.zeros(small.shape, np.float32)
            stats.frames_lost += 1
        else:
            # widen a little so soft edges / thin strands of the kept character are not clipped
            h, w = small.shape
            out = cv2.dilate(sel, _disk(0.012 * (h * h + w * w) ** 0.5)).astype(np.float32)
        self.select.save(idx, out)
        stats.frames_written += 1

    def _walk(self, start_sel: np.ndarray, frames: range, stats: TrackStats, should_stop) -> None:
        sel, last_seen, lost_for = start_sel, start_sel, 0
        for i in frames:
            if should_stop and should_stop():
                return
            small = self._small(i)
            if small is None:
                continue
            search = min(0.10, 0.02 + 0.01 * lost_for)       # look wider the longer it is lost
            nxt = track_step(last_seen if sel is None else sel, small, search)
            if nxt is None:
                lost_for += 1
                sel = None
            else:
                sel, last_seen, lost_for = nxt, nxt, 0
            self._write(i, sel, stats)

    def run(self, mode: str, selections: dict[int, list[tuple[float, float]]] | None = None,
            on_progress: Callable[[int, int], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> TrackStats:
        if mode not in MODES:
            raise ValueError(f"Неизвестный режим выбора персонажа: {mode}")
        self.select.clear()
        scenes = self.scenes.scenes()
        stats = TrackStats(scenes_total=len(scenes))
        if mode == "all":
            return stats
        selections = selections or {}
        for si, (a, b) in enumerate(scenes):
            if should_stop and should_stop():
                break
            seeds: list[tuple[int, np.ndarray]] = []
            if mode == "auto":
                mid = (a + b) // 2
                small = self._small(mid)
                main = pick_main(small) if small is not None else None
                if main is not None:
                    seeds.append((mid, main))
            else:
                for k in sorted(i for i in selections if a <= i < b and selections[i]):
                    small = self._small(k)
                    if small is None:
                        continue
                    pts = [(x / SCALE, y / SCALE) for x, y in selections[k]]
                    sel = seed_from_points(small, pts)
                    if sel is not None:
                        seeds.append((k, sel))
            if not seeds:
                if on_progress:
                    on_progress(si + 1, len(scenes))
                continue
            stats.scenes_filtered += 1
            # backward from the first seed to the scene start
            k0, s0 = seeds[0]
            self._write(k0, s0, stats)
            self._walk(s0, range(k0 - 1, a - 1, -1), stats, should_stop)
            # forward from every seed up to the next seed (a later click wins)
            for j, (k, s) in enumerate(seeds):
                stop = seeds[j + 1][0] if j + 1 < len(seeds) else b
                if j > 0:
                    self._write(k, s, stats)
                self._walk(s, range(k + 1, stop), stats, should_stop)
            if on_progress:
                on_progress(si + 1, len(scenes))
        log.info("Выбор персонажа (%s): сцен с фильтром %d из %d, кадров %d, без персонажа %d",
                 mode, stats.scenes_filtered, stats.scenes_total, stats.frames_written, stats.frames_lost)
        return stats


def apply_selection(alpha: np.ndarray, select_small: np.ndarray | None) -> np.ndarray:
    """Final alpha for display/export: mask × upscaled selection."""
    if select_small is None:
        return alpha
    h, w = alpha.shape
    sel = cv2.resize(select_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return alpha * sel
