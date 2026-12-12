"""Colour decontamination of semi-transparent edges.

A pixel on the soft edge of the mask is a mix of the character and the old
background:  I = a·F + (1 − a)·B.  If it is exported as is, a thin halo of the
old background stays around the character (green fringe on a new white
background, etc.). Here the local background colour B is estimated from nearby
pixels that are clearly background (normalised convolution), and the
character colour is recovered:  F = (I − (1 − a)·B) / a.
Only the edge band is touched; interior pixels keep their original colour.
"""
from __future__ import annotations

import cv2
import numpy as np

_MIN_A = 0.08     # below this the equation is too unstable; colour is taken from F at a = _MIN_A


def estimate_background(frame: np.ndarray, alpha: np.ndarray, radius: int) -> np.ndarray:
    """Local background colour for every pixel, from pixels with alpha < 0.05."""
    img = frame.astype(np.float32)
    w = (alpha < 0.05).astype(np.float32)
    out = np.zeros_like(img)
    filled = np.zeros(alpha.shape, bool)
    r = radius
    for _ in range(4):                               # widen the window where no background is near
        k = (2 * r + 1, 2 * r + 1)
        den = cv2.boxFilter(w, -1, k, normalize=False, borderType=cv2.BORDER_REFLECT)
        num = cv2.boxFilter(img * w[..., None], -1, k, normalize=False, borderType=cv2.BORDER_REFLECT)
        ok = (den > 0.5) & ~filled
        out[ok] = num[ok] / den[ok][:, None]
        filled |= ok
        if filled.all():
            break
        r *= 3
    if not filled.all():                             # no background anywhere near: keep the pixel
        out[~filled] = img[~filled]
    return out


def decontaminate(frame_bgr: np.ndarray, alpha: np.ndarray, radius: int | None = None) -> np.ndarray:
    """Return a copy of the frame whose edge pixels carry the character's own colour."""
    h, w = alpha.shape
    edge = (alpha > 0.02) & (alpha < 0.98)
    if not edge.any():
        return frame_bgr
    if radius is None:
        radius = max(3, int(round(max(h, w) / 240)))     # 8 px at 1080p
    ys, xs = np.nonzero(edge)
    pad = 4 * radius
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    I = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    a = alpha[y0:y1, x0:x1]
    B = estimate_background(frame_bgr[y0:y1, x0:x1], a, radius)
    ac = np.maximum(a, _MIN_A)[..., None]
    F = np.clip((I - (1.0 - ac) * B) / ac, 0, 255)
    e = edge[y0:y1, x0:x1]
    out = frame_bgr.copy()
    region = out[y0:y1, x0:x1]
    region[e] = (F[e] + 0.5).astype(np.uint8)
    return out


def to_rgba(frame_bgr: np.ndarray, alpha: np.ndarray, decontam: bool = True) -> np.ndarray:
    """Straight (non-premultiplied) RGBA uint8 for export."""
    rgb = decontaminate(frame_bgr, alpha) if decontam else frame_bgr
    a8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGBA)
    rgba[..., 3] = a8
    return rgba
