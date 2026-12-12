import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    # Never touch the real user settings during tests.
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def frame_value(i: int) -> int:
    return (i * 7) % 200 + 20


@pytest.fixture
def synthetic_video(tmp_path) -> Path:
    """60 frames, 96×64, 24 fps. Frame i is a flat gray of value frame_value(i),
    so any decoded frame tells us which index it really is."""
    path = tmp_path / "synthetic.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24.0, (96, 64))
    assert w.isOpened()
    for i in range(60):
        w.write(np.full((64, 96, 3), frame_value(i), np.uint8))
    w.release()
    return path
