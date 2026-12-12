"""Stages 4–7: colour decontamination, interior details, manual edits, export, quality report."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from core import mask_edits as me
from core.alpha_matting import decontaminate, to_rgba
from core.detail_protection import fill_interior_details
from core.export_manager import ExportError, Exporter, ExportOptions, verify_alpha
from core.mask_store import MaskSet
from core.quality_metrics import analyze
from core.video_loader import probe_video
from utils.ffmpeg_manager import FFmpegManager


# --- stage 4 ----------------------------------------------------------------------------
def test_decontaminate_removes_background_fringe():
    h, w = 270, 480
    truth = np.zeros((h, w), np.float32)
    cv2.circle(truth, (240, 135), 80, 1.0, -1)
    a = cv2.GaussianBlur(truth, (0, 0), 3)
    F = np.full((h, w, 3), (40, 40, 220), np.float32)
    B = np.full((h, w, 3), (40, 200, 40), np.float32)
    img = (a[..., None] * F + (1 - a[..., None]) * B).astype(np.uint8)
    out = decontaminate(img, a)
    edge = (a > 0.1) & (a < 0.9)
    assert img[edge][:, 1].mean() > 100 and out[edge][:, 1].mean() < 60       # green halo gone
    inner = cv2.erode((truth > 0).astype(np.uint8), np.ones((15, 15))) > 0
    assert np.array_equal(out[inner], img[inner])
    rgba = to_rgba(img, a)
    assert rgba.shape == (h, w, 4) and rgba[135, 240, 3] == 255 and rgba[5, 5, 3] == 0


def test_interior_details_eyes_vs_background_gap():
    h, w = 400, 600
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:] = (200, 170, 120)
    body = np.zeros((h, w), np.uint8)
    cv2.ellipse(body, (300, 220), (200, 160), 0, 0, 360, 1, -1)
    frame[body > 0] = (150, 190, 240)
    a = body.astype(np.float32)
    for cx in (240, 360):                                      # big dark eyes lost by the network
        cv2.ellipse(frame, (cx, 180), (35, 45), 0, 0, 360, (60, 20, 90), -1)
        cv2.ellipse(a, (cx, 180), (35, 45), 0, 0, 360, 0.0, -1)
    frame[290:340, 270:330] = (200, 170, 120)                  # gap showing the real background
    a[290:340, 270:330] = 0
    out = fill_interior_details(a, frame)
    assert out[180, 240] == 1.0 and out[180, 360] == 1.0
    assert out[315, 300] == 0.0
    assert np.array_equal(fill_interior_details(body.astype(np.float32), frame), body.astype(np.float32))


# --- stage 5 ----------------------------------------------------------------------------
def test_mask_edits_paint_apply_merge():
    e = me.blank((200, 300))
    assert me.is_blank(e)
    a = np.zeros((200, 300), np.float32)
    a[50:150, 100:200] = 1
    me.paint(e, [(20, 20), (80, 20)], 10, "add", hardness=0.9)
    me.paint(e, [(150, 100)], 15, "remove", hardness=0.9)
    out = me.apply_edits(a, e)
    assert out[20, 50] == 1.0 and out[100, 150] == 0.0 and out[60, 110] == 1.0 and out[190, 290] == 0.0
    assert me.apply_edits(None, e)[20, 50] == 1.0 and me.apply_edits(a, None) is a
    other = me.blank((200, 300))
    me.paint(other, [(250, 180)], 10, "add")
    m = me.merge(e, other)
    assert me.apply_edits(a, m)[180, 250] == 1.0 and me.apply_edits(a, m)[100, 150] == 0.0
    with pytest.raises(ValueError):
        me.paint(e, [(1, 1)], 5, "erase")
    assert me.overlay(e).shape == (200, 300, 4)


def test_edits_layer_survives_png_and_reprocessing(tmp_path):
    ms = MaskSet(tmp_path / "p", 5)
    a = np.zeros((60, 80), np.float32)
    ms.raw.save(2, a)
    e = me.blank((60, 80))
    me.paint(e, [(40, 30)], 8, "add", hardness=0.9)
    ms.edits.save(2, e)
    assert ms.display_alpha(2)[30, 40] == 1.0 and ms.display_alpha(2)[5, 5] == 0.0
    assert ms.base_alpha(2)[30, 40] == 0.0
    ms.raw.clear()
    ms.final.clear()                                           # re-processing keeps the user's edits
    assert ms.edits.has(2) and ms.display_alpha(2)[30, 40] == 1.0


# --- stage 6 ----------------------------------------------------------------------------
@pytest.fixture
def export_setup(tmp_path):
    ff = FFmpegManager()
    if not ff.available or not (ff.has_encoder("libvpx-vp9") and ff.has_encoder("prores_ks")):
        pytest.skip("нужен ffmpeg с libvpx-vp9 и prores_ks")
    src = tmp_path / "src.mp4"
    subprocess.run([ff.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    info = probe_video(src, ff)
    ms = MaskSet(tmp_path / "w", info.frame_count)
    for i in range(info.frame_count):
        a = np.zeros((180, 320), np.float32)
        cv2.circle(a, (60 + i * 3, 90), 40, 1.0, -1)
        ms.raw.save(i, a)
    return ff, info, ms, tmp_path


def _probe(ff, path):
    r = subprocess.run([ff.ffprobe, "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)],
                       capture_output=True, check=True)
    return json.loads(r.stdout)["streams"]


def test_export_webm_mov_with_alpha_and_audio(export_setup):
    ff, info, ms, tmp = export_setup
    ex = Exporter(info, ms, ff)
    for fmt, name in (("webm", "o.webm"), ("mov", "o.mov")):
        res = ex.run(ExportOptions(fmt, tmp / name))
        assert res.frames == info.frame_count and res.audio
        streams = _probe(ff, tmp / name)
        assert {s["codec_type"] for s in streams} == {"video", "audio"}
        img = verify_alpha(tmp / name, ff, 10)
        assert img is not None and img.shape[2] == 4
        assert img[90, 90, 3] > 250 and img[5, 300, 3] < 5        # character opaque, background transparent
    v = [s for s in _probe(ff, tmp / "o.mov") if s["codec_type"] == "video"][0]
    assert v["codec_name"] == "prores" and v["pix_fmt"].startswith("yuva")


def test_export_png_sequence_mask_fps_and_range(export_setup):
    ff, info, ms, tmp = export_setup
    ex = Exporter(info, ms, ff)
    res = ex.run(ExportOptions("png", tmp / "seq", start=10, end=30, fps=12.5))
    assert res.frames == 10 and (tmp / "seq" / "audio.wav").exists()
    png = cv2.imread(str(tmp / "seq" / "frame_000001.png"), cv2.IMREAD_UNCHANGED)
    assert png.shape == (180, 320, 4) and png[90, 90, 3] == 255 and png[5, 300, 3] == 0
    res = ex.run(ExportOptions("mask_png", tmp / "mask"))
    m = cv2.imread(str(tmp / "mask" / "mask_000001.png"), cv2.IMREAD_UNCHANGED)
    assert res.frames == info.frame_count and m.ndim == 2 and m[90, 60] == 255
    res = ex.run(ExportOptions("mask_mp4", tmp / "m.mp4"))
    assert int(_probe(ff, tmp / "m.mp4")[0]["nb_read_frames"]) == info.frame_count
    with pytest.raises(ExportError):                           # folder already has frames
        ex.run(ExportOptions("png", tmp / "seq"))


def test_export_safety(export_setup):
    ff, info, ms, tmp = export_setup
    ex = Exporter(info, ms, ff)
    with pytest.raises(ExportError):
        ex.run(ExportOptions("webm", info.path))               # never overwrite the source
    ms.raw.remove(5)
    with pytest.raises(ExportError):
        ex.run(ExportOptions("webm", tmp / "x.webm"))          # unprocessed frame
    res = ex.run(ExportOptions("webm", tmp / "x.webm", missing_as_transparent=True))
    assert res.frames == info.frame_count
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 5
    with pytest.raises(ExportError):
        ex.run(ExportOptions("mov", tmp / "stopped.mov"), should_stop=stop)
    assert not (tmp / "stopped.mov").exists()                  # half-written file removed


# --- stage 7 ----------------------------------------------------------------------------
def test_quality_report_flags_problems(tmp_path):
    n = 30
    ms = MaskSet(tmp_path / "q", n)
    for i in range(n):
        a = np.zeros((180, 320), np.float32)
        cv2.circle(a, (100 + i, 90), 50, 1.0, -1)
        if i == 10:
            a[10:40, 250:290] = 1.0          # one-frame flicker blob (also a crumb)
        if i == 20:
            a[80:100, 95:125] = 0.0          # hole
        ms.raw.save(i, a)
    rep = analyze(ms, [(0, n)])
    probs = {q.index: q.problems for q in rep.problem_frames()}
    assert "мерцание" in probs[10] and "дыры" in probs[20]
    assert 0 < rep.score() < 100 and rep.checked == n and rep.missing == 0
    assert "Мерцание" in rep.summary()
    p = rep.save_csv(tmp_path / "r.csv")
    assert p.read_text(encoding="utf-8-sig").count("\n") == n + 1
    clean = MaskSet(tmp_path / "c", n)
    for i in range(n):
        a = np.zeros((180, 320), np.float32)
        cv2.circle(a, (100 + i, 90), 50, 1.0, -1)
        clean.raw.save(i, a)
    assert analyze(clean, [(0, n)]).score() == 100
