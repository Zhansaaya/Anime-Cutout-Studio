"""Manual mask corrections (green brush = add to character, red brush = remove).

An edit layer is a float32 H×W map centred on 0.5:
    0.5        no change
    0.5 … 1.0  "add"    — alpha is raised to at least 2·(e − 0.5)
    0.0 … 0.5  "remove" — alpha is multiplied by 1 − 2·(0.5 − e)
It is stored per frame in the "edits" layer of the project and applied last,
after the network, refinement and character selection. Re-processing the
video never touches the user's edits.
"""
from __future__ import annotations

import cv2
import numpy as np

NEUTRAL = 0.5
_EPS = 1.0 / 255.0 + 1e-6        # PNG quantisation of the neutral value


def blank(shape: tuple[int, int]) -> np.ndarray:
    return np.full(shape, NEUTRAL, np.float32)


def is_blank(edit: np.ndarray) -> bool:
    return bool(np.abs(edit - NEUTRAL).max() <= _EPS)


def _dab(shape: tuple[int, int], cx: float, cy: float, radius: float, hardness: float):
    """Soft round brush footprint restricted to its bounding box."""
    h, w = shape
    r = max(1.0, radius)
    x0, x1 = max(0, int(cx - r - 1)), min(w, int(cx + r + 2))
    y0, y1 = max(0, int(cy - r - 1)), min(h, int(cy + r + 2))
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    inner = np.clip(hardness, 0.0, 0.99)
    fall = np.clip((1.0 - d) / (1.0 - inner), 0.0, 1.0)      # 1 inside the hard core, fades to 0 at r
    return (slice(y0, y1), slice(x0, x1)), fall


def paint(edit: np.ndarray, points: list[tuple[float, float]], radius: float, mode: str,
          hardness: float = 0.7, strength: float = 1.0) -> np.ndarray:
    """Paint a stroke (polyline of points, in pixels) onto the edit layer in place.
    mode: "add" or "remove". Returns the same array."""
    if mode not in ("add", "remove"):
        raise ValueError(mode)
    target = NEUTRAL + 0.5 * strength if mode == "add" else NEUTRAL - 0.5 * strength
    pts = list(points)
    if len(pts) > 1:                           # densify so fast mouse moves leave no gaps
        dense = [pts[0]]
        step = max(1.0, radius * 0.3)
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:], strict=True):
            n = int(np.hypot(xb - xa, yb - ya) / step)
            for k in range(1, n + 1):
                dense.append((xa + (xb - xa) * k / (n + 1), ya + (yb - ya) * k / (n + 1)))
            dense.append((xb, yb))
        pts = dense
    for cx, cy in pts:
        dab = _dab(edit.shape, cx, cy, radius, hardness)
        if dab is None:
            continue
        sl, f = dab
        region = edit[sl]
        if mode == "add":
            edit[sl] = np.maximum(region, NEUTRAL + (target - NEUTRAL) * f) * (region >= NEUTRAL) \
                + (region + (target - region) * f) * (region < NEUTRAL)
        else:
            edit[sl] = np.minimum(region, NEUTRAL + (target - NEUTRAL) * f) * (region <= NEUTRAL) \
                + (region + (target - region) * f) * (region > NEUTRAL)
    return edit


def apply_edits(alpha: np.ndarray | None, edit: np.ndarray | None) -> np.ndarray | None:
    if edit is None:
        return alpha
    if alpha is None:
        alpha = np.zeros(edit.shape, np.float32)
    if edit.shape != alpha.shape:
        edit = cv2.resize(edit, (alpha.shape[1], alpha.shape[0]), interpolation=cv2.INTER_LINEAR)
    add = np.clip((edit - NEUTRAL) * 2.0, 0.0, 1.0)
    rem = np.clip((NEUTRAL - edit) * 2.0, 0.0, 1.0)
    add[add <= 2 * _EPS] = 0.0
    rem[rem <= 2 * _EPS] = 0.0
    return np.maximum(alpha * (1.0 - rem), add).astype(np.float32)


def merge(base: np.ndarray | None, extra: np.ndarray) -> np.ndarray:
    """Combine two edit layers (used when copying a correction to other frames):
    per pixel the stronger correction wins."""
    if base is None:
        return extra.copy()
    stronger = np.abs(extra - NEUTRAL) > np.abs(base - NEUTRAL)
    return np.where(stronger, extra, base).astype(np.float32)


def overlay(edit: np.ndarray) -> np.ndarray:
    """BGRA tint for showing corrections in the preview: green = added, red = removed."""
    h, w = edit.shape
    out = np.zeros((h, w, 4), np.uint8)
    add = np.clip((edit - NEUTRAL) * 2.0, 0, 1)
    rem = np.clip((NEUTRAL - edit) * 2.0, 0, 1)
    out[..., 1] = 255
    out[..., 3] = (add * 110).astype(np.uint8)
    red = rem > add
    out[red, 1] = 0
    out[red, 2] = 255
    out[red, 3] = (rem[red] * 110).astype(np.uint8)
    return out
