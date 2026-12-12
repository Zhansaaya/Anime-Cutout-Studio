"""Preview compositing: original / checkerboard / custom background.

Pure numpy, no Qt — so it is unit-testable and reused by the exporter later.
alpha is float32 in [0, 1] (H×W) or None (fully opaque, before a mask exists).
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

MODES = ("original", "checker", "background")


@lru_cache(maxsize=8)
def _checkerboard(h: int, w: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    board = ((yy // cell + xx // cell) % 2).astype(np.uint8)
    img = np.where(board[..., None] == 1, 204, 153).astype(np.uint8)
    img = np.repeat(img, 3, axis=2)
    img.setflags(write=False)
    return img


def checkerboard(h: int, w: int, cell: int = 16) -> np.ndarray:
    return _checkerboard(int(h), int(w), int(cell))


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    if len(c) != 6:
        raise ValueError(f"Цвет должен быть в формате #RRGGBB: {color}")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def composite(frame_bgr: np.ndarray, alpha: np.ndarray | None, mode: str,
              bg_color: str = "#00b140", bg_image: np.ndarray | None = None) -> np.ndarray:
    """Return a BGR uint8 image for display."""
    if mode not in MODES:
        raise ValueError(f"Неизвестный режим предпросмотра: {mode}")
    if mode == "original" or alpha is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if alpha.shape[:2] != (h, w):
        raise ValueError(f"Размер маски {alpha.shape[:2]} не совпадает с кадром {(h, w)}")
    if mode == "checker":
        bg = checkerboard(h, w)
    elif bg_image is not None:
        bg = cv2.resize(bg_image, (w, h), interpolation=cv2.INTER_AREA)
    else:
        bg = np.empty_like(frame_bgr)
        bg[:] = hex_to_bgr(bg_color)
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)[..., None]
    out = frame_bgr.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
