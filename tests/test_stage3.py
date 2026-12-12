"""Stage 3: refinement quality, temporal consistency, scene cuts, character tracking."""
import cv2
import numpy as np
import pytest

from core.anime_segmentation import IsnetAnimeSegmenter
from core.character_tracker import (SCALE, CharacterTracker, apply_selection, pick_main, seed_from_points,
                                    track_step)
from core.mask_refinement import clean_mask, detail_boxes, refine_edges
from core.mask_store import MaskStore
from core.temporal_consistency import SceneCutDetector, median3
from core.video_loader import probe_video
from core.video_processor import RefineOptions, RefinePass, SceneIndex

from .onnx_builder import mean_rgb_model


# --- refinement --------------------------------------------------------------
def _anime_frame(h=540, w=960, seed=1):
    """Anti-aliased character with dark line art and thin strands on a noisy background."""
    rng = np.random.default_rng(seed)
    bg = cv2.add(np.full((h, w, 3), (170, 150, 100), np.uint8), rng.integers(0, 40, (h, w, 3), dtype=np.uint8))
    big = np.zeros((h * 2, w * 2), np.uint8)
    cv2.ellipse(big, (w, int(h * 1.1)), (w // 5, int(h * 0.7)), 0, 0, 360, 255, -1)
    cv2.circle(big, (w, int(h * 0.45)), w // 7, 255, -1)
    for k in range(4):
        cv2.line(big, (w - 150 + k * 40, 180), (w - 260 + k * 50, 600), 255, 2)   # 1-px strands
    truth = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    frame = (bg * (1 - truth[..., None]) + np.array([200, 80, 70]) * truth[..., None]).astype(np.uint8)
    solid = (truth > 0.5).astype(np.uint8)
    frame[(solid - cv2.erode(solid, np.ones((3, 3), np.uint8))) > 0] = (25, 25, 25)
    small = cv2.resize(truth, (w // 2, h // 2), interpolation=cv2.INTER_AREA)       # network works at low res
    soft = np.clip(cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), (w, h)), 0, 1)
    return frame, truth, soft


def test_refine_edges_improves_contour_and_keeps_strands():
    frame, truth, soft = _anime_frame()
    out = refine_edges(soft, frame)
    solid = (truth > 0.5).astype(np.uint8)
    band = cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)),
                      np.ones((9, 9), np.uint8)) > 0
    err_soft = np.abs(soft - truth)[band].mean()
    err_out = np.abs(out - truth)[band].mean()
    assert err_out < 0.6 * err_soft
    strands = (truth > 0.3) & (truth < 0.95) & (cv2.erode(solid, np.ones((9, 9), np.uint8)) == 0)
    assert out[strands].mean() >= soft[strands].mean() - 0.02      # thin details not erased
    far_bg = cv2.dilate(solid, np.ones((41, 41), np.uint8)) == 0
    assert out[far_bg].max() == 0.0 and np.array_equal(out[far_bg], soft[far_bg])


def test_clean_mask():
    a = np.zeros((300, 400), np.float32)
    cv2.circle(a, (200, 150), 80, 1.0, -1)
    a[140:146, 195:201] = 0.0          # tiny hole inside → filled
    a[10:14, 10:14] = 1.0              # crumb far away → removed
    a[150:160, 282:290] = 1.0          # small piece touching the body → kept
    c = clean_mask(a)
    assert c[143, 198] == 1.0 and c[12, 12] == 0.0 and c[155, 286] == 1.0
    big_gap = a.copy()
    big_gap[110:190, 160:240] = 0.0    # large enclosed gap (e.g. between arm and body) → kept
    assert clean_mask(big_gap)[150, 200] == 0.0


def test_detail_boxes():
    a = np.zeros((540, 960), np.float32)
    a[100:400, 100:250] = 1
    a[150:450, 650:800] = 1
    boxes = detail_boxes(a)
    assert len(boxes) == 2 and all(b[2] - b[0] < 400 for b in boxes)
    full = np.ones((540, 960), np.float32)
    assert detail_boxes(full) == []                      # no gain from zooming


def test_detailed_prediction(tmp_path):
    seg = IsnetAnimeSegmenter(mean_rgb_model(tmp_path / "m.onnx", size=64), device="cpu", detail=True)
    f = np.zeros((360, 640, 3), np.uint8)
    f[100:260, 400:480] = 255
    a = seg.predict_batch([f])[0]
    assert a.shape == (360, 640) and a[180, 440] > 0.9 and a[50, 100] < 0.05


# --- temporal ----------------------------------------------------------------
def test_median3():
    a, b, c = (np.array([0.0, 1.0, 0.2], np.float32), np.array([1.0, 1.0, 0.9], np.float32),
               np.array([0.0, 0.0, 0.5], np.float32))
    assert np.allclose(median3(a, b, c), [0.0, 1.0, 0.5])


def test_scene_cut_detector():
    det = SceneCutDetector(0.45)
    green = np.full((90, 160, 3), (40, 160, 60), np.uint8)
    pink = np.full((90, 160, 3), (200, 150, 240), np.uint8)
    assert det.update(green) == (False, 0.0)
    assert not det.update(green)[0]
    assert det.update(pink)[0]
    assert not det.update(pink)[0]


@pytest.fixture
def moving_scene_video(tmp_path):
    """40 frames, cut at 25; a disc moves; masks get one-frame flicker every 5th frame."""
    W, H, N = 480, 270, 40
    path = tmp_path / "scene.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (W, H))
    rng = np.random.default_rng(0)
    truth = []
    for i in range(N):
        s2 = i >= 25
        f = cv2.add(np.full((H, W, 3), (200, 180, 240) if s2 else (40, 120, 60), np.uint8),
                    rng.integers(0, 20, (H, W, 3), dtype=np.uint8))
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (380 - (i - 25) * 5 if s2 else 100 + i * 6, 135), 50, 1, -1)
        f[m > 0] = (20, 90, 20) if s2 else (30, 30, 220)
        vw.write(f)
        truth.append(m.astype(np.float32))
    vw.release()
    return path, truth


def test_refine_pass_flicker_and_cut(moving_scene_video, tmp_path):
    path, truth = moving_scene_video
    info = probe_video(path)
    raw, final = MaskStore(tmp_path / "w", 40), MaskStore(tmp_path / "w", 40, "final")
    flicker = []
    for i, t in enumerate(truth):
        a = t.copy()
        if i % 5 == 2 and i not in (24, 25, 26):
            a[20:60, 400:440] = 1.0
            flicker.append(i)
        raw.save(i, a)
    opts = RefineOptions(cleanup=False, temporal=True, edges=False)
    st = RefinePass(info, raw, final, opts).run()
    assert st.done == 40 and final.count() == 40
    assert SceneIndex(tmp_path / "w", 40).cuts == {25}
    for i in flicker:
        assert np.abs(final.load(i) - truth[i]).mean() < 0.002
    # a persistent change (new object from frame 30 on) must survive from its first frame
    for i in range(30, 40):
        a = truth[i].copy()
        a[200:260, 20:80] = 1.0
        raw.save(i, a)
    final.clear()
    RefinePass(info, raw, final, opts).run()
    assert all(final.load(i)[230, 50] > 0.9 for i in range(30, 40))
    assert final.load(29)[230, 50] < 0.1


def test_refine_pass_resume(moving_scene_video, tmp_path):
    path, truth = moving_scene_video
    info = probe_video(path)
    raw, final = MaskStore(tmp_path / "w", 40), MaskStore(tmp_path / "w", 40, "final")
    for i, t in enumerate(truth):
        raw.save(i, t)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 15

    p = RefinePass(info, raw, final, RefineOptions())
    assert p.run(should_stop=stop).cancelled
    partial = final.count()
    assert 0 < partial < 40
    st = RefinePass(info, raw, final, RefineOptions()).run()
    assert final.count() == 40 and st.processed_now == 40 - partial
    assert SceneIndex(tmp_path / "w", 40).complete()


def test_refine_requires_raw(moving_scene_video, tmp_path):
    path, _ = moving_scene_video
    info = probe_video(path)
    with pytest.raises(RuntimeError):
        RefinePass(info, MaskStore(tmp_path / "w", 40), MaskStore(tmp_path / "w", 40, "final"),
                   RefineOptions()).run()


# --- character tracking ------------------------------------------------------------
def _two_chars(i, n=30, h=270, w=480, gap=True):
    a = np.zeros((h, w), np.float32)
    cv2.circle(a, (100 + i * 3, 140), 45, 1.0, -1)            # character A moves right
    cv2.circle(a, (380 - i * 2, 140), 40, 1.0, -1)            # character B moves left
    return a


def test_pick_and_seed():
    a = _two_chars(0)
    small = cv2.resize(a, (120, 68))
    main = pick_main(small)
    assert main[35, 25] == 1 and main[35, 95] == 0             # larger one (A)
    sel = seed_from_points(small, [(95, 35)])
    assert sel[35, 95] == 1 and sel[35, 25] == 0
    near = seed_from_points(small, [(95, 48)])                 # click just outside B → snaps to B
    assert near is not None and near[35, 95] == 1
    assert seed_from_points(small, [(60, 5)]) is None          # far from everything
    moved = cv2.resize(_two_chars(1), (120, 68))
    t = track_step(sel, moved, 0.02)
    assert t[35, 94] == 1 and t[35, 26] == 0


def test_tracker_modes(tmp_path):
    N = 30
    final = MaskStore(tmp_path / "w", N, "final")
    raw = MaskStore(tmp_path / "w", N)
    sel = MaskStore(tmp_path / "w", N, "select")
    for i in range(N):
        a = _two_chars(i)
        if 12 <= i < 15:
            a[:, 300:] = 0                                      # B leaves the frame for 3 frames
        final.save(i, a)
    scenes = SceneIndex(tmp_path / "w", N)
    scenes.scanned = set(range(N))
    tr = CharacterTracker(final, raw, sel, scenes)

    st = tr.run("select", {20: [((380 - 40) + 5, 140)]})       # click B on frame 20
    assert st.frames_written == N and st.scenes_filtered == 1
    for i in (0, 10, 20, 29):
        out = apply_selection(final.load(i), sel.load(i))
        assert out[140, 380 - i * 2] > 0.9, i                   # B kept (also backwards in time)
        assert out[140, 100 + i * 3] < 0.05, i                  # A removed
    assert apply_selection(final.load(13), sel.load(13)).max() < 0.05   # B absent → nothing invented
    assert st.frames_lost == 3
    assert apply_selection(final.load(16), sel.load(16))[140, 380 - 32] > 0.9   # picked up again

    st = tr.run("auto")
    out = apply_selection(final.load(5), sel.load(5))
    assert out[140, 115] > 0.9 and out[140, 370] < 0.05        # main (larger, A) only

    st = tr.run("all")
    assert sel.count() == 0 and apply_selection(final.load(5), sel.load(5))[140, 370] > 0.9
    st = tr.run("select", {})
    assert sel.count() == 0                                     # no clicks → all kept
    with pytest.raises(ValueError):
        tr.run("bad")
    assert SCALE == 4
