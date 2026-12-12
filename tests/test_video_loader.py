import os

import pytest

from core.video_loader import VideoLoadError, VideoLoader, format_time, probe_video
from utils.cache_manager import FrameCache
from utils.ffmpeg_manager import FFmpegManager

from .conftest import frame_value


def _which(frame):
    return int(round(float(frame.mean())))


@pytest.fixture
def info(synthetic_video):
    return probe_video(synthetic_video, FFmpegManager())


def test_probe(info):
    assert (info.width, info.height) == (96, 64)
    assert info.frame_count == 60
    assert abs(info.fps - 24.0) < 0.01
    assert not info.has_audio
    assert info.resolution == "96×64"


def test_probe_without_ffprobe(synthetic_video):
    info = probe_video(synthetic_video, None)
    assert info.frame_count == 60 and info.width == 96


def test_probe_errors(tmp_path):
    with pytest.raises(VideoLoadError):
        probe_video(tmp_path / "missing.mp4")
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoLoadError):
        probe_video(empty)
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(os.urandom(4096))
    with pytest.raises(VideoLoadError):
        probe_video(junk)


def test_random_access_is_frame_exact(info):
    with VideoLoader(info) as vl:
        for idx in [0, 17, 3, 59, 58, 30, 31, 0, 45, 1]:
            assert abs(_which(vl.read_frame(idx)) - frame_value(idx)) <= 2, idx


def test_out_of_range(info):
    with VideoLoader(info) as vl:
        with pytest.raises(IndexError):
            vl.read_frame(60)
        with pytest.raises(IndexError):
            vl.read_frame(-1)


def test_cache_used_and_readonly(info):
    cache = FrameCache(10 * 1024 * 1024)
    with VideoLoader(info, cache) as vl:
        a = vl.read_frame(5)
        b = vl.read_frame(5)
        assert a is b and cache.hits == 1
        with pytest.raises(ValueError):
            a[0, 0, 0] = 1


def test_batches_cover_everything(info):
    with VideoLoader(info) as vl:
        seen = []
        for batch in vl.iter_batches(16, start=10, end=50):
            assert len(batch) <= 16
            for idx, fr in batch:
                assert abs(_which(fr) - frame_value(idx)) <= 2
                seen.append(idx)
        assert seen == list(range(10, 50))


def test_source_not_modified(synthetic_video, info):
    before = synthetic_video.read_bytes()
    with VideoLoader(info) as vl:
        for _ in vl.iter_frames():
            pass
    assert synthetic_video.read_bytes() == before


def test_format_time():
    assert format_time(0) == "00:00.000"
    assert format_time(61.5) == "01:01.500"
    assert format_time(3725.25).startswith("1:02:05")


def test_exact_seek_on_long_gop_h264(tmp_path):
    """Real-world case: H.264 with keyframes every 50 frames, then random seeks."""
    import subprocess

    import cv2
    import numpy as np

    fm = FFmpegManager()
    if not fm.available or not fm.has_encoder("libx264"):
        pytest.skip("нет ffmpeg с libx264")
    src = tmp_path / "src.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (128, 96))
    for i in range(240):
        w.write(np.full((96, 128, 3), frame_value(i), np.uint8))
    w.release()
    dst = tmp_path / "long_gop.mp4"
    subprocess.run([fm.ffmpeg, "-v", "error", "-y", "-i", str(src), "-c:v", "libx264",
                    "-g", "50", "-bf", "2", "-pix_fmt", "yuv420p", "-crf", "12", str(dst)], check=True)
    info = probe_video(dst, fm)
    assert info.frame_count == 240 and info.codec == "h264"
    with VideoLoader(info) as vl:
        for idx in [123, 7, 239, 49, 50, 51, 200, 199, 0, 101]:
            assert abs(_which(vl.read_frame(idx)) - frame_value(idx)) <= 3, idx
