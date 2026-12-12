"""Temporal consistency: scene cuts and flicker suppression.

* SceneCutDetector — HSV-histogram distance between consecutive frames. Masks
  are never smoothed across a cut.
* stabilize — temporal median of (previous final mask, current mask, next
  mask), where the neighbours are first moved onto the current frame with
  dense optical flow (DIS). A pixel that flickers for one frame is removed;
  a real change that persists (blink, head turn, hair motion) passes, because
  the median follows two agreeing frames. Where the flow is unreliable (fast
  motion, occlusion) the neighbour is not used, so nothing is "invented".
"""
from __future__ import annotations

import cv2
import numpy as np

FLOW_WIDTH = 640           # optical flow is computed on a downscaled copy
RESIDUAL_LIMIT = 18.0      # grey-level error above which the flow is not trusted


class SceneCutDetector:
    def __init__(self, threshold: float = 0.45) -> None:
        self.threshold = threshold
        self._prev = None

    @staticmethod
    def _hist(frame_bgr: np.ndarray) -> np.ndarray:
        thumb = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hist, hist).flatten()

    def reset(self) -> None:
        self._prev = None

    def update(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        """Feed the next frame. Returns (is_cut, distance). The first frame is not a cut."""
        h = self._hist(frame_bgr)
        if self._prev is None:
            self._prev = h
            return False, 0.0
        d = float(cv2.compareHist(self._prev, h, cv2.HISTCMP_BHATTACHARYYA))
        self._prev = h
        return d > self.threshold, d


def small_gray(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    sw = min(FLOW_WIDTH, w)
    sh = max(1, int(round(h * sw / w)))
    return cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


class FlowWarper:
    def __init__(self) -> None:
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        g = self._grids.get((h, w))
        if g is None:                       # coordinate grids are reused for every frame
            xx = np.tile(np.arange(w, dtype=np.float32), (h, 1))
            yy = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
            g = self._grids[(h, w)] = (xx, yy)
        return g

    def warp_to(self, target_gray: np.ndarray, source_gray: np.ndarray, source_mask: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
        """Move source_mask onto the target frame. Returns (warped mask,
        reliability mask) at the mask's full resolution."""
        flow = self._dis.calc(target_gray, source_gray, None)       # target(x) ≈ source(x + flow)
        sh, sw = target_gray.shape
        xx, yy = self._grid(sh, sw)
        warped_gray = cv2.remap(source_gray, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        residual = cv2.GaussianBlur(cv2.absdiff(warped_gray, target_gray).astype(np.float32), (0, 0), 2)
        reliable_small = (residual < RESIDUAL_LIMIT).astype(np.uint8)

        H, W = source_mask.shape
        fx, fy = W / sw, H / sh
        big_flow = cv2.resize(flow, (W, H), interpolation=cv2.INTER_LINEAR)
        XX, YY = self._grid(H, W)
        cv2.multiply(big_flow, (fx, fy, 0, 0), dst=big_flow)
        big_flow[..., 0] += XX
        big_flow[..., 1] += YY
        warped = cv2.remap(source_mask, big_flow, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        reliable = cv2.resize(reliable_small, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        return warped, reliable


def median3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


def stabilize(cur: np.ndarray, prev_w: np.ndarray | None, prev_ok: np.ndarray | None,
              next_w: np.ndarray | None, next_ok: np.ndarray | None) -> np.ndarray:
    """Median with both flow-aligned neighbours where both are reliable;
    elsewhere the current mask is kept as is."""
    if prev_w is None or next_w is None:
        return cur
    med = median3(prev_w, cur, next_w)
    ok = prev_ok & next_ok
    return np.where(ok, med, cur).astype(np.float32)
