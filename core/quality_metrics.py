"""Automatic quality check of the final masks.

Works on the masks as they will be exported (network → refinement → selection
→ manual edits), at ¼ resolution for speed. Neighbouring frames are only
compared inside one scene.

Per frame:
  flicker      share of pixels that change by > 0.3 versus BOTH neighbours in
               opposite direction (a one-frame spike = flicker, not motion)
  jump         change of the covered area versus the previous frame (mask breaks)
  edge_jitter  share of contour pixels that moved versus the previous frame
  crumbs       small detached pieces (leftover background)
  holes        enclosed transparent regions inside the character
  semi         share of semi-transparent pixels (fine detail / hair indicator)
  empty        no character at all
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.mask_store import MaskSet

SCALE = 4


@dataclass
class FrameQuality:
    index: int
    coverage: float = 0.0
    flicker: float = 0.0
    jump: float = 0.0
    edge_jitter: float = 0.0
    crumbs: int = 0
    holes: int = 0
    semi: float = 0.0
    empty: bool = False
    problems: list[str] = field(default_factory=list)


@dataclass
class QualityReport:
    frames: list[FrameQuality]
    scenes: list[tuple[int, int]]
    checked: int
    missing: int

    def summary(self) -> dict[str, str]:
        f = [q for q in self.frames]
        if not f:
            return {"Итог": "нет обработанных кадров"}
        n = len(f)

        def pct(cond) -> str:
            k = sum(1 for q in f if cond(q))
            return f"{k} кадров ({100 * k / n:.1f}%)"
        return {
            "Проверено кадров": f"{self.checked} (без маски: {self.missing})",
            "Сцен": str(len(self.scenes)),
            "Мерцание": pct(lambda q: "мерцание" in q.problems),
            "Скачки/разрывы маски": pct(lambda q: "разрыв маски" in q.problems),
            "Дрожание контура": pct(lambda q: "дрожание контура" in q.problems),
            "Остатки фона (крошки)": pct(lambda q: "остатки фона" in q.problems),
            "Дыры внутри персонажа": pct(lambda q: "дыры" in q.problems),
            "Кадры без персонажа": pct(lambda q: q.empty),
            "Средняя доля полупрозрачных пикселей": f"{np.mean([q.semi for q in f]) * 100:.2f}%",
        }

    def problem_frames(self) -> list[FrameQuality]:
        return [q for q in self.frames if q.problems]

    def score(self) -> int:
        """0–100: share of frames without problems."""
        if not self.frames:
            return 0
        return int(round(100 * (1 - len(self.problem_frames()) / len(self.frames))))

    def save_csv(self, path: Path) -> Path:
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["кадр", "покрытие", "мерцание", "скачок", "дрожание", "крошки", "дыры",
                        "полупрозр.", "пусто", "проблемы"])
            for q in self.frames:
                d = asdict(q)
                w.writerow([q.index, f"{q.coverage:.4f}", f"{q.flicker:.4f}", f"{q.jump:.4f}",
                            f"{q.edge_jitter:.4f}", q.crumbs, q.holes, f"{q.semi:.4f}", int(q.empty),
                            ", ".join(d["problems"])])
        return path


# thresholds (fractions of the ¼-resolution frame)
FLICKER_LIMIT = 0.002
JUMP_LIMIT = 0.15          # relative area change between neighbouring frames
JITTER_LIMIT = 0.35
CRUMB_FRAC = 0.002
HOLE_FRAC = 0.0005


def _small(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    return cv2.resize(a, (max(1, w // SCALE), max(1, h // SCALE)), interpolation=cv2.INTER_AREA)


def _static(q: FrameQuality, a: np.ndarray) -> None:
    h, w = a.shape
    solid = (a > 0.5).astype(np.uint8)
    q.coverage = float(solid.mean())
    q.semi = float(((a > 0.05) & (a < 0.95)).mean())
    q.empty = q.coverage < 1e-4
    n, _, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n > 2:
        areas = st[1:, cv2.CC_STAT_AREA]
        big = areas.max()
        q.crumbs = int(sum(1 for x in areas if x < CRUMB_FRAC * h * w and x < 0.05 * big))
    inv = 1 - solid
    n, _, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    q.holes = int(sum(1 for k in range(1, n)
                      if st[k, 0] > 0 and st[k, 1] > 0 and st[k, 0] + st[k, 2] < w and st[k, 1] + st[k, 3] < h
                      and st[k, 4] >= HOLE_FRAC * h * w))


def _contour(a: np.ndarray) -> np.ndarray:
    s = (a > 0.5).astype(np.uint8)
    return cv2.morphologyEx(s, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0


def analyze(masks: MaskSet, scenes: list[tuple[int, int]], start: int = 0, end: int | None = None,
            on_progress: Callable[[int, int], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> QualityReport:
    n_total = masks.frame_count
    end = n_total if end is None else min(end, n_total)
    frames: list[FrameQuality] = []
    missing = 0
    done = 0
    total = end - start
    for a_s, b_s in scenes:
        lo, hi = max(a_s, start), min(b_s, end)
        if lo >= hi:
            continue
        prev = cur = None
        cur_q = None
        prev_idx = None
        for i in range(lo, hi + 1):            # one extra step to finalise the last frame
            if should_stop and should_stop():
                break
            nxt = None
            if i < hi:
                a = masks.display_alpha(i)
                done += 1
                if on_progress and done % 10 == 0:
                    on_progress(done, total)
                if a is None:
                    missing += 1
                else:
                    nxt = _small(a)
            # finalise the current frame (needs prev and next)
            if cur is not None:
                q = cur_q
                if prev is not None and prev_idx == q.index - 1:
                    pc = (prev > 0.5).mean()
                    cc = (cur > 0.5).mean()
                    q.jump = float(abs(cc - pc) / max(pc, cc, 1e-6))
                    c0, c1 = _contour(prev), _contour(cur)
                    q.edge_jitter = float((c0 ^ c1).sum() / max(1, c1.sum() + c0.sum()))
                    if nxt is not None:
                        up = (cur - prev > 0.3) & (cur - nxt > 0.3)
                        down = (prev - cur > 0.3) & (nxt - cur > 0.3)
                        q.flicker = float((up | down).mean())
                if q.flicker > FLICKER_LIMIT:
                    q.problems.append("мерцание")
                if q.jump > JUMP_LIMIT and not q.empty:
                    q.problems.append("разрыв маски")
                if q.edge_jitter > JITTER_LIMIT and q.coverage > 0.01:
                    q.problems.append("дрожание контура")
                if q.crumbs:
                    q.problems.append("остатки фона")
                if q.holes:
                    q.problems.append("дыры")
                frames.append(q)
                prev, prev_idx = cur, q.index
            if i < hi and nxt is not None:
                cur = nxt
                cur_q = FrameQuality(i)
                _static(cur_q, cur)
            else:
                cur, cur_q = None, None
                if i < hi:
                    prev = None          # gap (missing mask) breaks the neighbour chain
    frames.sort(key=lambda q: q.index)
    return QualityReport(frames, scenes, done, missing)
