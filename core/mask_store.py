"""On-disk storage of per-frame alpha masks (the intermediate result).

* One lossless 8-bit grayscale PNG per frame: temp/<project-id>/masks/f000123.png
* Every write is atomic (tmp file + os.replace), so a crash or power loss
  never leaves a half-written mask: after restart processing simply continues
  with the frames that have no mask yet.
* meta.json stores a signature of the model/settings; masks produced with a
  different model are detected and not mixed with new ones.
* Paths are read/written via numpy + imencode/imdecode so non-ASCII Windows
  paths work (cv2.imwrite/imread do not support them).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class MaskStore:
    """layer: "masks" (raw network output), "final" (refined), "select" (character selection)."""

    def __init__(self, root: Path, frame_count: int, layer: str = "masks") -> None:
        self.root = Path(root)
        self.layer = layer
        self.dir = self.root / layer
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frame_count = frame_count
        self._lock = threading.Lock()
        self._done: set[int] = set()
        self._scan()

    # -- metadata --------------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.root / ("meta.json" if self.layer == "masks" else f"{self.layer}.meta.json")

    def signature(self) -> dict | None:
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8")).get("signature")
        except (OSError, json.JSONDecodeError):
            return None

    def set_signature(self, sig: dict) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"signature": sig, "frame_count": self.frame_count},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.meta_path)

    def compatible(self, sig: dict) -> bool:
        """True if there are no masks yet or they were made with the same signature."""
        return not self._done or self.signature() == sig

    # -- frames ----------------------------------------------------------------
    def path(self, idx: int) -> Path:
        return self.dir / f"f{idx:06d}.png"

    def _scan(self) -> None:
        done = set()
        for p in self.dir.glob("f*.png"):
            try:
                idx = int(p.stem[1:])
            except ValueError:
                continue
            if 0 <= idx < self.frame_count and p.stat().st_size > 0:
                done.add(idx)
        with self._lock:
            self._done = done

    def has(self, idx: int) -> bool:
        with self._lock:
            return idx in self._done

    def count(self) -> int:
        with self._lock:
            return len(self._done)

    def done_indices(self) -> set[int]:
        with self._lock:
            return set(self._done)

    def ranges(self) -> list[tuple[int, int]]:
        """Processed frames as [start, end) runs — for drawing on the timeline."""
        idx = sorted(self.done_indices())
        runs: list[tuple[int, int]] = []
        for i in idx:
            if runs and runs[-1][1] == i:
                runs[-1] = (runs[-1][0], i + 1)
            else:
                runs.append((i, i + 1))
        return runs

    def missing(self, start: int = 0, end: int | None = None) -> list[int]:
        end = self.frame_count if end is None else min(end, self.frame_count)
        done = self.done_indices()
        return [i for i in range(start, end) if i not in done]

    def remove_range(self, start: int, end: int) -> None:
        for i in range(start, end):
            if self.has(i):
                self.remove(i)

    def save(self, idx: int, alpha: np.ndarray) -> None:
        a8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", a8, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise OSError(f"Не удалось закодировать маску кадра {idx}")
        p = self.path(idx)
        tmp = p.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            fh.write(buf.tobytes())
        os.replace(tmp, p)
        with self._lock:
            self._done.add(idx)

    def load(self, idx: int) -> np.ndarray | None:
        """Alpha as float32 0..1, or None if not processed / unreadable."""
        if not self.has(idx):
            return None
        try:
            data = np.fromfile(self.path(idx), dtype=np.uint8)
        except OSError:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            log.warning("Маска кадра %d повреждена — будет пересчитана", idx)
            with self._lock:
                self._done.discard(idx)
            return None
        if img.ndim == 3:
            img = img[..., 0]
        return img.astype(np.float32) / 255.0

    def remove(self, idx: int) -> None:
        """Forget one frame's mask so it gets recomputed."""
        with self._lock:
            self._done.discard(idx)
        try:
            self.path(idx).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("Не удалось удалить маску кадра %d: %s", idx, exc)

    def clear(self) -> None:
        """Remove all masks of this project (only files this class created)."""
        for p in list(self.dir.glob("f*.png")) + list(self.dir.glob("f*.tmp")):
            try:
                p.unlink()
            except OSError as exc:
                log.warning("Не удалось удалить %s: %s", p, exc)
        try:
            self.meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        self._scan()


class MaskSet:
    """The mask layers of one project and how they combine for display/export:
    alpha = edits( (final if refined else raw) × upscaled character selection )."""

    def __init__(self, root: Path, frame_count: int) -> None:
        self.root = Path(root)
        self.frame_count = frame_count
        self.raw = MaskStore(root, frame_count, "masks")
        self.final = MaskStore(root, frame_count, "final")
        self.select = MaskStore(root, frame_count, "select")
        self.edits = MaskStore(root, frame_count, "edits")

    def base_alpha(self, idx: int) -> np.ndarray | None:
        """Automatic result (network → refinement → selection), without manual edits."""
        a = self.final.load(idx)
        if a is None:
            a = self.raw.load(idx)
        if a is None:
            return None
        sel = self.select.load(idx)
        if sel is not None:
            h, w = a.shape
            a = a * cv2.resize(sel, (w, h), interpolation=cv2.INTER_LINEAR)
        return a

    def display_alpha(self, idx: int) -> np.ndarray | None:
        from core.mask_edits import apply_edits      # local import: mask_edits is optional for tests
        return apply_edits(self.base_alpha(idx), self.edits.load(idx))

    def processed_ranges(self) -> list[tuple[int, int]]:
        """Frames with at least the network mask."""
        return self.raw.ranges()
