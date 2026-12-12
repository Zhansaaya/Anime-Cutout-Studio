"""Video editor module: scenarios from the specification (section 12), checked on real encoded files.

The test source has every frame painted with its own grey level (so any output
frame tells which source frame it is) and a short 1 kHz beep exactly on source
frames 15, 45 and 75. After an edit the output is decoded: the frame order is
checked, and each beep must sound on the same frame as before (audio sync).
"""
import json
import subprocess
import wave

import cv2
import numpy as np
import pytest

from core.edit_render import RenderError, TimelineRenderer, extract_audio, output_size, render_timeline_audio
from core.edit_timeline import EditError, Timeline
from core.mask_store import MaskSet
from core.media_cache import ThumbnailStore, waveform_peaks
from core.video_loader import probe_video
from utils.ffmpeg_manager import FFmpegManager
from utils.project_manager import load_project, new_project, save_project

FPS, N, W, H = 30, 90, 320, 180
BEEPS = (15, 45, 75)
SR = 48000


def code(i):
    """Two grey patches encode the frame index robustly against compression."""
    return 20 + (i % 15) * 14, 20 + (i // 15) * 30


def paint(i, w, h):
    f = np.empty((h, w, 3), np.uint8)
    lo, hi = code(i)
    f[:, : w // 2] = lo
    f[:, w // 2:] = hi
    return f


def read_code(f):
    h, w = f.shape[:2]
    lo = float(f[h // 4: 3 * h // 4, w // 8: 3 * w // 8].mean())
    hi = float(f[h // 4: 3 * h // 4, 5 * w // 8: 7 * w // 8].mean())
    return int(round((lo - 20) / 14)) + 15 * int(round((hi - 20) / 30))


@pytest.fixture(scope="module")
def ff():
    f = FFmpegManager()
    if not f.available or not f.has_encoder("libx264"):
        pytest.skip("нужен ffmpeg с libx264")
    return f


def _make_source(ff, d, name="src.mp4", n=N, fps=FPS, size=(W, H), beeps=BEEPS, audio=True):
    d.mkdir(parents=True, exist_ok=True)
    raw = d / f"_{name}.avi"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        vw.write(paint(i, size[0], size[1]))
    vw.release()
    out = d / name
    cmd = [ff.ffmpeg, "-v", "error", "-y", "-i", str(raw)]
    if audio:
        samples = np.zeros(int(n / fps * SR), np.float32)
        for b in beeps:
            a, z = int(b / fps * SR), int((b + 1) / fps * SR)
            samples[a:z] = 0.8 * np.sin(2 * np.pi * 1000 * np.arange(z - a) / SR)
        wav = d / f"_{name}.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((samples * 32767).astype(np.int16).tobytes())
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "10", "-g", "30", str(out)]
    subprocess.run(cmd, check=True)
    return out


@pytest.fixture(scope="module")
def src(ff, tmp_path_factory):
    return _make_source(ff, tmp_path_factory.mktemp("src"))


def _timeline(ff, path):
    tl = Timeline()
    tl.add_source(probe_video(path, ff))
    return tl


def decode_order(path):
    """Source frame index of every output frame (by its grey patches)."""
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(read_code(f))
    cap.release()
    return out


def beep_times(ff, path):
    r = subprocess.run([ff.ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                        "-f", "s16le", "-"], capture_output=True, check=True)
    s = np.abs(np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768)
    win = SR // 200
    env = np.convolve(s, np.ones(win) / win, mode="same")
    on = env > 0.2
    starts = np.nonzero(on[1:] & ~on[:-1])[0] + 1
    times, last = [], -1.0
    for st in starts:
        t = st / SR
        if t - last > 0.1:
            times.append(t)
            last = t
    return times


def streams(ff, path):
    r = subprocess.run([ff.ffprobe, "-v", "error", "-show_streams", "-of", "json", str(path)],
                       capture_output=True, check=True)
    return json.loads(r.stdout)["streams"]


def render(ff, tl, out, **kw):
    return TimelineRenderer(tl, ff, kw.pop("masks", None)).render(out, **kw)


def assert_sync(ff, out_path, order):
    """Every beep of a kept source frame sounds when that frame is shown (±1 frame)."""
    expected = sorted(order.index(b) / FPS for b in BEEPS if b in order)
    got = beep_times(ff, out_path)
    assert len(got) == len(expected), (got, expected)
    for g, e in zip(got, expected, strict=True):
        assert abs(g - e) <= 1.5 / FPS, (got, expected)


# 1 ─ importing different formats ────────────────────────────────────────────────
@pytest.mark.parametrize("ext,args", [
    (".mp4", []), (".mov", []), (".mkv", []),
    (".avi", ["-c:v", "mjpeg", "-q:v", "3", "-c:a", "pcm_s16le"]),
    (".webm", ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "30", "-c:a", "libopus"]),
])
def test_import_formats(ff, src, tmp_path, ext, args):
    out = tmp_path / f"conv{ext}"
    subprocess.run([ff.ffmpeg, "-v", "error", "-y", "-i", str(src), *args, str(out)], check=True)
    info = probe_video(out, ff)
    assert (info.width, info.height) == (W, H) and abs(info.fps - FPS) < 0.01
    assert abs(info.frame_count - N) <= 1 and info.has_audio and info.file_size > 0
    tl = Timeline()
    tl.add_source(info)
    assert tl.total_frames == info.frame_count and abs(tl.duration - 3.0) < 0.05


# 2 ─ trimming beginning and end ──────────────────────────────────────────────────
def test_trim_start_and_end(ff, src, tmp_path):
    tl = _timeline(ff, src)
    tl.trim_start(10)
    tl.trim_end(60)                      # timeline frame 60 (= source 70) and later removed
    assert tl.total_frames == 60
    out = tmp_path / "trim.mp4"
    res = render(ff, tl, out)
    order = decode_order(res.path)
    assert order == list(range(10, 70))
    assert_sync(ff, res.path, order)


# 3 ─ removing a section from the middle ────────────────────────────────────────────
def test_remove_middle(ff, src, tmp_path):
    tl = _timeline(ff, src)
    tl.delete_range(20, 40)
    order = decode_order(render(ff, tl, tmp_path / "mid.mp4").path)
    assert order == list(range(20)) + list(range(40, 90))
    assert_sync(ff, tmp_path / "mid.mp4", order)


# 4/5 ─ deleting single and consecutive frames ──────────────────────────────────────
def test_delete_frames(ff, src, tmp_path):
    tl = _timeline(ff, src)
    tl.delete_frames([5, 30, 31, 32, 33, 34, 80])
    assert tl.total_frames == N - 7 and len(tl.segments) == 4
    order = decode_order(render(ff, tl, tmp_path / "frames.mp4").path)
    assert order == [i for i in range(N) if i not in (5, 30, 31, 32, 33, 34, 80)]
    assert_sync(ff, tmp_path / "frames.mp4", order)
    assert tl.undo() and tl.total_frames == N              # one undo restores all deleted frames
    assert tl.redo() and tl.total_frames == N - 7


# 6 ─ joining kept segments, like [0:00–0:05] + [0:12–0:20] + [0:25–0:30] ──────────
def test_keep_and_join_segments(ff, src, tmp_path):
    tl = _timeline(ff, src)
    tl.keep_ranges([(0, 15), (36, 60), (75, 90)])
    assert tl.total_frames == 15 + 24 + 15
    order = decode_order(render(ff, tl, tmp_path / "join.mp4").path)
    assert order == list(range(0, 15)) + list(range(36, 60)) + list(range(75, 90))
    assert_sync(ff, tmp_path / "join.mp4", order)           # beeps at 45 and 75 move to 24 and 39


def test_split_move_rearrange_and_undo(ff, src, tmp_path):
    tl = _timeline(ff, src)
    assert tl.split(30) and tl.split(60)
    tl.move_segment(2, 0)                                    # [60..90) first
    order = decode_order(render(ff, tl, tmp_path / "move.mp4").path)
    assert order == list(range(60, 90)) + list(range(0, 60))
    assert_sync(ff, tmp_path / "move.mp4", order)
    tl.undo()
    assert [s.start for s in tl.segments] == [0, 30, 60]
    tl.set_segment_bounds(1, 32, 40)
    assert tl.total_frames == 30 + 8 + 30
    with pytest.raises(EditError):
        tl.delete_range(0, tl.total_frames)                  # never delete everything
    with pytest.raises(EditError):
        tl.set_segment_bounds(0, 10, 10)


def test_mixed_sources_and_fps(ff, src, tmp_path):
    other = _make_source(ff, tmp_path, "b24.mp4", n=48, fps=24, size=(640, 360), beeps=(), audio=False)
    tl = _timeline(ff, src)
    tl.add_source(probe_video(other, ff))
    assert tl.fps == FPS and tl.total_frames == N + 60       # 2 s at 24 fps = 60 timeline frames
    res = render(ff, tl, tmp_path / "mixed.mp4")
    info = probe_video(res.path, ff)
    assert (info.width, info.height) == (W, H) and abs(info.duration - 5.0) < 0.1
    assert len(beep_times(ff, res.path)) == 3                # silence for the source without audio


# 7 ─ audio sync is covered above; audio editing ─────────────────────────────────────
def test_audio_remove_mute_volume_external(ff, src, tmp_path):
    tl = _timeline(ff, src)
    tl.audio.remove = True
    assert not [s for s in streams(ff, render(ff, tl, tmp_path / "noa.mp4").path) if s["codec_type"] == "audio"]
    tl.audio.remove, tl.audio.mute = False, True
    out = render(ff, tl, tmp_path / "mute.mp4").path
    assert [s for s in streams(ff, out) if s["codec_type"] == "audio"] and beep_times(ff, out) == []
    tl.audio.mute = False

    def peak(path):
        r = subprocess.run([ff.ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-f", "s16le", "-"],
                           capture_output=True, check=True)
        return np.abs(np.frombuffer(r.stdout, np.int16)).max() / 32768
    full = peak(render(ff, tl, tmp_path / "full.mp4").path)
    tl.audio.volume = 0.5
    half = peak(render(ff, tl, tmp_path / "half.mp4").path)
    assert full > 0.4 and abs(half / full - 0.5) < 0.05     # volume 50 % = exactly half
    # external audio: a beep at 0.5 s of the external file, placed at 0.7 s → heard at 1.2 s
    ext = tmp_path / "ext.wav"
    s = np.zeros(SR * 3, np.float32)
    s[SR // 2: SR // 2 + 1600] = 0.8 * np.sin(2 * np.pi * 1000 * np.arange(1600) / SR)
    with wave.open(str(ext), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((s * 32767).astype(np.int16).tobytes())
    tl.audio.volume = 1.0
    tl.audio.external_path, tl.audio.external_offset, tl.audio.external_mode = str(ext), 0.7, "replace"
    got = beep_times(ff, render(ff, tl, tmp_path / "rep.mp4").path)
    assert len(got) == 1 and abs(got[0] - 1.2) < 0.05
    tl.audio.external_mode = "mix"
    assert len(beep_times(ff, render(ff, tl, tmp_path / "mix.mp4").path)) == 4
    wav = extract_audio(str(src), tmp_path / "x.wav", ff)
    assert wav.exists() and len(beep_times(ff, wav)) == 3
    tl.audio.external_path = ""
    tl.delete_range(0, 30)
    assert len(beep_times(ff, render_timeline_audio(tl, tmp_path / "tl.wav", ff))) == 2


# 8 ─ saving and reopening projects ───────────────────────────────────────────────
def test_save_and_reopen_project(ff, src, tmp_path):
    tl = _timeline(ff, src)
    tl.delete_frames([3, 4, 50])
    tl.split(20)
    tl.move_segment(0, 2)
    tl.audio.volume = 0.7
    tl.background.enabled, tl.background.mode = True, "color"
    tl.export.format, tl.export.resolution = "webm", "720"
    proj = new_project(probe_video(src, ff))
    proj.edit = tl.to_dict()
    path = save_project(proj, tmp_path / "p.acsproj")
    back = Timeline.from_dict(load_project(path).edit)
    assert [(s.source, s.start, s.end) for s in back.segments] == [(s.source, s.start, s.end) for s in tl.segments]
    assert back.audio.volume == 0.7 and back.background.mode == "color" and back.export.format == "webm"
    assert back.total_frames == tl.total_frames
    with pytest.raises(EditError):
        Timeline.from_dict({"sources": {}, "segments": [{"source": "x", "start": 0, "end": 5}]})


# 9 ─ exporting in different resolutions and formats ─────────────────────────────
def test_export_resolutions_and_formats(ff, tmp_path):
    big = _make_source(ff, tmp_path, "hd.mp4", n=12, size=(1280, 720), beeps=())
    tl = _timeline(ff, big)
    for res, size in (("original", (1280, 720)), ("720", (1280, 720)), ("480", (854, 480))):
        tl.export.resolution = res
        assert output_size(tl, res) == size
        out = render(ff, tl, tmp_path / f"r{res}.mp4").path
        v = [s for s in streams(ff, out) if s["codec_type"] == "video"][0]
        assert (v["width"], v["height"]) == size and v["codec_name"] == "h264"
    tl.export.resolution = "original"
    for fmt, codec in (("mp4_h265", "hevc"), ("mov", "h264"), ("webm", "vp9")):
        if fmt == "mp4_h265" and not ff.has_encoder("libx265"):
            continue
        tl.export.format = fmt
        out = render(ff, tl, tmp_path / f"f_{fmt}").path
        assert [s["codec_name"] for s in streams(ff, out) if s["codec_type"] == "video"] == [codec]
    tl.export.format, tl.export.fps = "mp4_h264", 15
    out = render(ff, tl, tmp_path / "fps15.mp4").path
    v = [s for s in streams(ff, out) if s["codec_type"] == "video"][0]
    assert v["r_frame_rate"] == "15/1"
    with pytest.raises(RenderError):
        render(ff, tl, big)                                  # never overwrite the source


# 10 ─ applying the existing AI background removal in the editor ─────────────────────
def test_background_removal_in_editor(ff, src, tmp_path):
    if not ff.has_encoder("libvpx-vp9"):
        pytest.skip("нет libvpx-vp9")
    ms = MaskSet(tmp_path / "masks", N)
    tl = _timeline(ff, src)
    tl.keep_range(10, 40)
    tl.background.enabled = True
    r = TimelineRenderer(tl, ff, lambda p: ms)
    assert sum(len(v) for v in r.missing_masks().values()) == 30
    with pytest.raises(RenderError):
        r.render(tmp_path / "x.webm")                        # masks required first
    for i in range(10, 40):                                  # masks only for the frames actually used
        a = np.zeros((H, W), np.float32)
        a[40:140, 100:220] = 1.0
        ms.raw.save(i, a)
    assert r.missing_masks() == {}
    tl.export.format = "webm"
    out = r.render(tmp_path / "cut.webm").path
    from core.export_manager import verify_alpha
    img = verify_alpha(out, ff, 5)
    assert img[90, 160, 3] > 250 and img[10, 10, 3] < 5
    assert [s for s in streams(ff, out) if s["codec_type"] == "audio"]
    tl.background.mode, tl.background.color = "color", "#ff0000"
    tl.export.format = "mp4_h264"
    with pytest.raises(RenderError):
        tl.background.mode = "transparent"
        TimelineRenderer(tl, ff, lambda p: ms).render(tmp_path / "no_alpha.mp4")
    tl.background.mode = "color"
    out = TimelineRenderer(tl, ff, lambda p: ms).render(tmp_path / "red.mp4").path
    cap = cv2.VideoCapture(str(out))
    ok, f = cap.read()
    cap.release()
    assert ok and f[10, 10, 2] > 200 and f[10, 10, 1] < 60  # background replaced with red


# 11 ─ large videos: frames are streamed, thumbnails/waveforms are cached ───────────
def test_streaming_and_preview_caches(ff, src, tmp_path):
    tl = _timeline(ff, src)
    gen = TimelineRenderer(tl, ff).iter_frames(W, H)
    first = next(gen)                                        # lazy: nothing decoded ahead
    assert first[0] == 0 and first[1].shape == (H, W, 3)
    gen.close()
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 20
    with pytest.raises(RenderError):
        TimelineRenderer(tl, ff).render(tmp_path / "c.mp4", should_stop=stop)
    assert not (tmp_path / "c.mp4").exists()                 # cancelled export leaves no broken file
    th = ThumbnailStore(probe_video(src, ff), height=48, root=tmp_path / "th")
    t = th.get(45)
    assert t.shape[0] == 48 and read_code(t) == 45
    th.close()
    assert ThumbnailStore(probe_video(src, ff), height=48, root=tmp_path / "th").cached(45) is not None
    peaks = waveform_peaks(str(src), ff, root=tmp_path / "wf")
    assert peaks is not None and abs(len(peaks) - 300) <= 2
    loud = np.nonzero(peaks > 0.4)[0] / 100.0
    assert any(abs(x - 0.5) < 0.05 for x in loud) and any(abs(x - 1.5) < 0.05 for x in loud)
