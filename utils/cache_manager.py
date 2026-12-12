"""Thread-safe LRU cache for decoded frames with a RAM budget in bytes.

The whole video is never held in memory: only the most recently used frames
fit within ``max_bytes``; older ones are evicted.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Hashable

import numpy as np


class FrameCache:
    def __init__(self, max_bytes: int = 512 * 1024 * 1024) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes должен быть > 0")
        self._max = int(max_bytes)
        self._data: OrderedDict[Hashable, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def max_bytes(self) -> int:
        return self._max

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._data

    def get(self, key: Hashable) -> np.ndarray | None:
        with self._lock:
            arr = self._data.get(key)
            if arr is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return arr

    def put(self, key: Hashable, frame: np.ndarray) -> None:
        size = int(frame.nbytes)
        if size > self._max:  # a single frame larger than the whole budget is not cached
            return
        frame.setflags(write=False)  # cached frames are shared: forbid in-place edits
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._bytes -= old.nbytes
            self._data[key] = frame
            self._bytes += size
            while self._bytes > self._max and self._data:
                _, evicted = self._data.popitem(last=False)
                self._bytes -= evicted.nbytes

    def resize(self, max_bytes: int) -> None:
        with self._lock:
            self._max = max(1, int(max_bytes))
            while self._bytes > self._max and self._data:
                _, evicted = self._data.popitem(last=False)
                self._bytes -= evicted.nbytes

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0
            self.hits = self.misses = 0
