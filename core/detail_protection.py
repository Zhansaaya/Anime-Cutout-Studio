"""Protection of interior details: eyes, pupils, mouth, dark lines inside the character.

The network sometimes marks dark details inside a character (eyes, open
mouth, dark clothing lines) as background, leaving holes in the face. Small
holes are already filled by clean_mask, but in a close-up an eye can be far
larger than that limit.

Rule used here: an enclosed hole is part of the character if its colour does
NOT match the real background around the character. A gap between an arm and
the body shows the background, so it matches and stays transparent; an eye or
a mouth has its own colours, so it is filled.
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_HOLE_FRAC = 0.03       # holes bigger than 3% of the frame are never filled automatically
COLOR_DISTANCE = 22.0      # Lab distance above which a hole is "not background"


def _lab(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def fill_interior_details(alpha: np.ndarray, frame_bgr: np.ndarray, max_hole_frac: float = MAX_HOLE_FRAC,
                          color_distance: float = COLOR_DISTANCE) -> np.ndarray:
    h, w = alpha.shape
    solid = (alpha > 0.5).astype(np.uint8)
    holes = 1 - solid
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    if n <= 2:
        return alpha
    total = h * w
    candidates = [k for k in range(1, n)
                  if not (st[k, 0] == 0 or st[k, 1] == 0 or st[k, 0] + st[k, 2] >= w or st[k, 1] + st[k, 3] >= h)
                  and 4 <= st[k, cv2.CC_STAT_AREA] <= max_hole_frac * total]
    if not candidates:                       # nothing enclosed to decide about (most frames)
        return alpha
    # real background: transparent pixels in a ring around the character
    ring = cv2.dilate(solid, np.ones((31, 31), np.uint8)) & (alpha < 0.05)
    outside = np.zeros_like(solid)
    for k in range(1, n):
        x, y, bw, bh, _ = st[k]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:      # touches the frame border → outside
            outside[lab == k] = 1
    ring &= outside
    if ring.sum() < 50:
        return alpha
    lab_img = _lab(frame_bgr)
    bg_samples = lab_img[ring > 0]
    if len(bg_samples) > 20000:
        bg_samples = bg_samples[np.random.default_rng(0).choice(len(bg_samples), 20000, replace=False)]
    # a few representative background colours (backgrounds are rarely a single colour)
    k = int(min(6, max(1, len(bg_samples) // 200)))
    _, _, centers = cv2.kmeans(bg_samples, k, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2,
                               cv2.KMEANS_PP_CENTERS)
    out = alpha.copy()
    for k_ in candidates:
        pix = lab_img[lab == k_]
        # distance of each hole pixel to the closest background colour
        d = np.sqrt(((pix[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        if np.median(d) > color_distance:            # does not look like the background → it is a detail
            out[lab == k_] = 1.0
    return out
