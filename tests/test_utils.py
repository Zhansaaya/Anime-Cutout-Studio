import json

import numpy as np
import pytest

from config.settings import AppSettings
from core.compositing import checkerboard, composite, hex_to_bgr
from core.video_loader import probe_video
from utils.cache_manager import FrameCache
from utils.ffmpeg_manager import FFmpegManager
from utils.hardware_detection import HardwareInfo, detect_hardware, resolve_device
from utils.project_manager import ProjectError, load_project, new_project, save_project


# --- cache -----------------------------------------------------------------
def test_cache_evicts_lru():
    one = np.zeros((10, 10, 3), np.uint8)  # 300 bytes
    c = FrameCache(max_bytes=900)
    for i in range(3):
        c.put(i, one.copy())
    c.get(0)                 # 0 becomes most recent
    c.put(3, one.copy())     # evicts 1
    assert 1 not in c and 0 in c and 3 in c
    assert c.used_bytes <= 900
    c.resize(300)
    assert len(c) == 1


# --- settings --------------------------------------------------------------
def test_settings_roundtrip_and_validation():
    s = AppSettings.load()
    s.device = "cuda"
    s.add_recent("a.mp4")
    s.save()
    s2 = AppSettings.load()
    assert s2.device == "cuda" and s2.recent_files == ["a.mp4"]
    AppSettings.path().write_text(json.dumps({"device": "tpu", "batch_size": 0, "junk": 1}), "utf-8")
    s3 = AppSettings.load()
    assert s3.device == "auto" and s3.batch_size == 1


def test_settings_corrupt_file():
    AppSettings.path().parent.mkdir(parents=True, exist_ok=True)
    AppSettings.path().write_text("{not json", "utf-8")
    assert AppSettings.load().device == "auto"


# --- compositing -----------------------------------------------------------
def test_composite_modes():
    frame = np.full((4, 4, 3), 200, np.uint8)
    alpha = np.zeros((4, 4), np.float32)
    alpha[:2] = 1.0
    assert composite(frame, None, "checker") is frame
    out = composite(frame, alpha, "background", "#ff0000")
    assert tuple(out[0, 0]) == (200, 200, 200)
    assert tuple(out[3, 3]) == hex_to_bgr("#ff0000") == (0, 0, 255)
    chk = composite(frame, alpha, "checker")
    assert set(np.unique(chk[2:])) <= {153, 204}
    with pytest.raises(ValueError):
        composite(frame, np.zeros((3, 3), np.float32), "checker")
    assert checkerboard(32, 32).shape == (32, 32, 3)


# --- hardware --------------------------------------------------------------
def test_detect_hardware_runs():
    hw = detect_hardware(check_torch=False)
    assert hw.cpu_threads >= 1 and hw.summary_lines()


def test_resolve_device():
    cpu_only = HardwareInfo("x", "3", "cpu", 4, 8, 4, onnx_providers=["CPUExecutionProvider"])
    assert resolve_device("auto", cpu_only)[0] == "cpu"
    assert resolve_device("cuda", cpu_only)[0] == "cpu"
    gpu = HardwareInfo("x", "3", "cpu", 4, 8, 4,
                       onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert resolve_device("auto", gpu)[0] == "gpu"
    dml = HardwareInfo("x", "3", "cpu", 4, 8, 4, onnx_providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    assert resolve_device("cuda", dml) == ("gpu", "видеокарта через DirectML")
    assert resolve_device("cpu", gpu)[0] == "cpu"


# --- ffmpeg ----------------------------------------------------------------
def test_ffmpeg_manager(synthetic_video):
    fm = FFmpegManager()
    if not fm.available:
        pytest.skip("ffmpeg не установлен")
    assert fm.version()
    data = fm.probe(synthetic_video)
    assert any(s["codec_type"] == "video" for s in data["streams"])
    assert "PNG (png)" in fm.alpha_export_support()


# --- project ---------------------------------------------------------------
def test_project_roundtrip(synthetic_video, tmp_path):
    info = probe_video(synthetic_video)
    proj = new_project(info)
    proj.current_frame = 12
    assert proj.toggle_keyframe(30) and proj.toggle_keyframe(5)
    assert not proj.toggle_keyframe(30)
    path = save_project(proj, tmp_path / "p")
    assert path.suffix == ".acsproj"
    loaded = load_project(path)
    assert loaded.current_frame == 12 and loaded.keyframes == [5]
    assert loaded.info == info
    assert not loaded.source_changed()
    with synthetic_video.open("ab") as fh:
        fh.write(b"x")
    assert loaded.source_changed()


def test_project_refuses_overwriting_source(synthetic_video):
    proj = new_project(probe_video(synthetic_video))
    bad = synthetic_video.with_suffix(".acsproj")
    proj.source_path = str(bad)
    with pytest.raises(ProjectError):
        save_project(proj, bad)


def test_project_corrupt(tmp_path):
    p = tmp_path / "x.acsproj"
    p.write_text("{}", "utf-8")
    with pytest.raises(ProjectError):
        load_project(p)
