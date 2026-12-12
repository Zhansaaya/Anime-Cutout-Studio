"""Per-frame mask refinement: clean-up and edge alignment.

* clean_mask   — removes small detached "crumbs" of background and fills tiny
                 enclosed holes. Large gaps (e.g. between arm and body) are
                 real background and are kept.
* refine_edges — colour guided filter (He et al., 2010) at full resolution,
                 applied only in a band around the contour. The network works
                 at 1024 px, so its edges are soft after upscaling; the guided
                 filter snaps them to the real line art of the frame without
                 blurring the interior or the background.
* detail_boxes — crop boxes for the "detail" second pass (zoom on characters).
"""
from __future__ import annotations

import cv2
import numpy as np


def clean_mask(alpha: np.ndarray, min_island_frac: float = 0.0015, max_hole_frac: float = 0.0004,
               keep_near_frac: float = 0.01) -> np.ndarray:
    """Remove islands smaller than min_island_frac of the frame that are not
    touching a large region, and fill enclosed holes smaller than max_hole_frac."""
    h, w = alpha.shape
    total = h * w
    out = alpha.copy()
    solid = (alpha > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n > 2:
        areas = st[1:, cv2.CC_STAT_AREA]
        big = np.zeros_like(solid)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] >= min_island_frac * total:
                big[lab == k] = 1
        # small pieces right next to a big region (a hand, a strand of hair) are kept
        near = cv2.dilate(big, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (max(3, int(keep_near_frac * max(h, w))) | 1,) * 2))
        drop = np.zeros_like(solid)
        for k in range(1, n):
            if areas[k - 1] < min_island_frac * total:
                comp = lab == k
                if not near[comp].any():
                    drop[comp] = 1
        if drop.any():
            # remove the soft fringe of the dropped island as well
            drop = cv2.dilate(drop, np.ones((5, 5), np.uint8))
            out[(drop > 0) & (big == 0)] = 0.0

    holes = (alpha <= 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        enclosed = x > 0 and y > 0 and x + bw < w and y + bh < h
        if enclosed and area < max_hole_frac * total:
            out[lab == k] = 1.0
    return out


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter_color(guide: np.ndarray, src: np.ndarray, r: int, eps: float, subsample: int = 1) -> np.ndarray:
    """Colour guided filter. guide: H×W×3 float32 0..1, src: H×W float32."""
    h, w = src.shape
    if subsample > 1:
        sw, sh = max(1, w // subsample), max(1, h // subsample)
        I = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
        p = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
        r = max(1, r // subsample)
    else:
        I, p = guide, src
    mI = _box(I, r)
    mp = _box(p, r)
    cov = _box(I * p[..., None], r) - mI * mp[..., None]
    rr = _box(I[..., 0] * I[..., 0], r) - mI[..., 0] ** 2 + eps
    rg = _box(I[..., 0] * I[..., 1], r) - mI[..., 0] * mI[..., 1]
    rb = _box(I[..., 0] * I[..., 2], r) - mI[..., 0] * mI[..., 2]
    gg = _box(I[..., 1] * I[..., 1], r) - mI[..., 1] ** 2 + eps
    gb = _box(I[..., 1] * I[..., 2], r) - mI[..., 1] * mI[..., 2]
    bb = _box(I[..., 2] * I[..., 2], r) - mI[..., 2] ** 2 + eps
    # inverse of the symmetric 3×3 matrix per pixel (adjugate / determinant)
    i_rr = gg * bb - gb * gb
    i_rg = gb * rb - rg * bb
    i_rb = rg * gb - gg * rb
    i_gg = rr * bb - rb * rb
    i_gb = rb * rg - rr * gb
    i_bb = rr * gg - rg * rg
    det = rr * i_rr + rg * i_rg + rb * i_rb
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    c0, c1, c2 = cov[..., 0], cov[..., 1], cov[..., 2]
    a0 = (i_rr * c0 + i_rg * c1 + i_rb * c2) / det
    a1 = (i_rg * c0 + i_gg * c1 + i_gb * c2) / det
    a2 = (i_rb * c0 + i_gb * c1 + i_bb * c2) / det
    b = mp - a0 * mI[..., 0] - a1 * mI[..., 1] - a2 * mI[..., 2]
    a = np.dstack([_box(a0, r), _box(a1, r), _box(a2, r)])
    b = _box(b, r)
    if subsample > 1:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return (a * guide).sum(axis=2) + b


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def refine_edges(alpha: np.ndarray, frame_bgr: np.ndarray, radius: int | None = None,
                 eps: float = 1e-4, sharpen: bool = True) -> np.ndarray:
    """Align the soft contour of the mask to the frame's line art, then restore
    crisp anime edges. Interior and background (outside a band around the
    contour) are left untouched.

    The sharpening curve is deliberately biased low (0.1 → 0, 0.6 → 1): edges
    get crisp, while 1-px hair strands (which the network returns at ~0.3) are
    strengthened instead of erased. Measured on a synthetic anti-aliased test
    frame: contour error 0.088 → 0.022, 1-px strand alpha 0.26 → 0.48.
    """
    h, w = alpha.shape
    if radius is None:
        radius = max(2, int(round(max(h, w) / 320)))        # 6 px at 1080p
    edge = ((alpha > 0.02) & (alpha < 0.98)).astype(np.uint8)
    solid = (alpha > 0.5).astype(np.uint8)
    edge |= cv2.morphologyEx(solid, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if not edge.any():
        return alpha
    band = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * radius + 1,) * 2))
    ys, xs = np.nonzero(band)
    pad = 3 * radius
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    guide = frame_bgr[y0:y1, x0:x1].astype(np.float32) / 255.0
    src = alpha[y0:y1, x0:x1]
    q = np.clip(guided_filter_color(guide, src, radius, eps, subsample=2 if radius >= 4 else 1), 0.0, 1.0)
    if sharpen:
        q = _smoothstep(q, 0.1, 0.6)
    # blend in smoothly so there is no seam where the band ends
    wgt = cv2.GaussianBlur(band[y0:y1, x0:x1].astype(np.float32), (0, 0), radius)
    out = alpha.copy()
    out[y0:y1, x0:x1] = wgt * q + (1.0 - wgt) * src
    return out


def detail_boxes(alpha: np.ndarray, max_boxes: int = 3, margin_frac: float = 0.08,
                 min_area_frac: float = 0.004, min_gain: float = 1.25) -> list[tuple[int, int, int, int]]:
    """Crop boxes (x0, y0, x1, y1) around detected characters for the zoomed
    second pass. A box is returned only if zooming gives ≥ min_gain more pixels
    along the long side than the full-frame pass."""
    h, w = alpha.shape
    solid = (alpha > 0.3).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    comps = sorted((st[k] for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area_frac * h * w),
                   key=lambda s: -s[cv2.CC_STAT_AREA])[: max_boxes * 2]
    boxes: list[list[int]] = []
    for x, y, bw, bh, _ in comps:
        m = int(max(bw, bh) * margin_frac) + 16
        boxes.append([max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)])
    merged = True                       # merge overlapping boxes
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    long_side = max(h, w)
    out = []
    for x0, y0, x1, y1 in boxes[:max_boxes]:
        if long_side / max(x1 - x0, y1 - y0) >= min_gain:
            out.append((x0, y0, x1, y1))
    return out
