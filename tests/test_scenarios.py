"""The 8 quality scenarios from the specification, run through the real pipeline.

Each scenario renders a small synthetic anime-like clip (flat colours, dark
eyes, thin hair strands, textured background), produces "network" masks with
the defects a real network shows (soft edges, one-frame flicker, holes in dark
eyes, dropped hair strands), then runs refinement + tracking and checks the
result against the ground truth and the automatic quality report.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.character_tracker import CharacterTracker
from core.mask_store import MaskSet
from core.quality_metrics import analyze
from core.video_loader import probe_video
from core.video_processor import RefineOptions, RefinePass, SceneIndex

W, H = 640, 360
SKIN, HAIR, CLOTH, EYE = (170, 200, 245), (60, 40, 150), (150, 90, 60), (90, 30, 60)


@dataclass
class Char:
    x: float = 320
    y: float = 170
    head_w: float = 1.0          # 1 = frontal, 0.5 = profile
    eyes: str = "open"           # open | closed | none (back of the head)
    hand: tuple | None = None    # (x, y) of a hand
    strands: list = field(default_factory=list)


def render(c: Char, seed: int):
    rng = np.random.default_rng(seed)
    img = cv2.add(np.full((H, W, 3), (120, 170, 110), np.uint8), rng.integers(0, 35, (H, W, 3), dtype=np.uint8))
    m = np.zeros((H, W), np.uint8)
    eyes = np.zeros((H, W), np.uint8)
    x, y = int(c.x), int(c.y)
    cv2.ellipse(m, (x, y + 120), (70, 90), 0, 0, 360, 1, -1)                         # body
    cv2.ellipse(m, (x, y), (int(55 * c.head_w), 60), 0, 0, 360, 1, -1)             # head
    img[m > 0] = CLOTH
    head = np.zeros_like(m)
    cv2.ellipse(head, (x, y), (int(55 * c.head_w), 60), 0, 0, 360, 1, -1)
    img[head > 0] = SKIN if c.eyes != "none" else HAIR
    for (sx0, sy0, sx1, sy1) in c.strands:                                           # 2-px hair strands
        cv2.line(m, (int(sx0), int(sy0)), (int(sx1), int(sy1)), 1, 2)
        cv2.line(img, (int(sx0), int(sy0)), (int(sx1), int(sy1)), HAIR, 2)
    if c.eyes == "open":
        for dx in (-20, 20):
            ex = x + int(dx * c.head_w)
            cv2.ellipse(eyes, (ex, y - 5), (9, 13), 0, 0, 360, 1, -1)
        img[eyes > 0] = EYE
    elif c.eyes == "closed":
        for dx in (-20, 20):
            cv2.line(img, (x + int(dx * c.head_w) - 9, y - 5), (x + int(dx * c.head_w) + 9, y - 5), EYE, 2)
    if c.hand:
        hand = np.zeros_like(m)
        cv2.ellipse(hand, (int(c.hand[0]), int(c.hand[1])), (28, 22), 0, 0, 360, 1, -1)
        m |= hand
        img[hand > 0] = SKIN
        eyes[hand > 0] = 0
    return img, m.astype(np.float32), eyes


def network_mask(truth, eyes, i, rng, flicker=True, eye_holes=True, drop_strands=None):
    """What a real network returns: soft edges, holes in dark eyes, one-frame glitches."""
    a = truth.copy()
    if eye_holes:
        a[eyes > 0] = 0.0
    if drop_strands is not None:
        a[drop_strands > 0] = 0.15
    small = cv2.resize(a, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    a = np.clip(cv2.resize(cv2.GaussianBlur(small, (0, 0), 0.8), (W, H)), 0, 1)
    if flicker and i % 4 == 2:                         # one-frame glitch: background blob + bitten edge
        a[20:45, 20 + (i * 7) % 400: 45 + (i * 7) % 400] = 1.0
        ys, xs = np.nonzero(truth > 0.5)
        cy, cx = int(ys.mean()), int(xs.max()) - 8
        a[cy - 10:cy + 10, cx - 8:cx + 12] = 0.0
    return a.astype(np.float32)


def run_clip(tmp_path, chars, *, eye_holes=True, flicker=True, strand_drop_every=0, mode="all", clicks=None):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (W, H))
    truths, raws = [], []
    rng = np.random.default_rng(0)
    for i, c in enumerate(chars):
        img, t, eyes = render(c, i)
        vw.write(img)
        drop = None
        if strand_drop_every and i % strand_drop_every == 3 and c.strands:
            drop = np.zeros((H, W), np.uint8)
            for (a0, b0, a1, b1) in c.strands:
                cv2.line(drop, (int(a0), int(b0)), (int(a1), int(b1)), 1, 3)
        truths.append(t)
        raws.append(network_mask(t, eyes, i, rng, flicker, eye_holes, drop))
    vw.release()
    info = probe_video(path)
    ms = MaskSet(tmp_path / "w", info.frame_count)
    for i, a in enumerate(raws):
        ms.raw.save(i, a)
    RefinePass(info, ms.raw, ms.final, RefineOptions()).run()
    scenes = SceneIndex(ms.root, info.frame_count)
    if mode != "all":
        CharacterTracker(ms.final, ms.raw, ms.select, scenes).run(mode, clicks or {})
    report = analyze(ms, scenes.scenes())
    finals = [ms.display_alpha(i) for i in range(info.frame_count)]
    return truths, raws, finals, report


def iou(a, t):
    a, t = a > 0.5, t > 0.5
    return (a & t).sum() / max(1, (a | t).sum())


def interior_ok(final, truth):
    """No holes inside the character (eyes, mouth) — checked away from the contour."""
    inner = cv2.erode((truth > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return final[inner].min() > 0.5


def flicker_frames(report):
    return [q.index for q in report.frames if "мерцание" in q.problems]


# 1 ─ looking straight ──────────────────────────────────────────────────────────
def test_1_looking_straight(tmp_path):
    chars = [Char() for _ in range(24)]
    truths, raws, finals, rep = run_clip(tmp_path, chars)
    assert min(iou(f, t) for f, t in zip(finals, truths, strict=True)) > 0.97
    assert all(interior_ok(f, t) for f, t in zip(finals, truths, strict=True))      # eyes kept
    assert not flicker_frames(rep)
    assert rep.score() >= 90


# 2 ─ head turns (frontal → profile) ─────────────────────────────────────────────
def test_2_head_turn(tmp_path):
    chars = [Char(head_w=1.0 - 0.5 * i / 23) for i in range(24)]
    truths, _, finals, rep = run_clip(tmp_path, chars)
    for f, t in zip(finals, truths, strict=True):
        assert iou(f, t) > 0.95                         # mask follows the changing face area
        assert interior_ok(f, t)
    assert not flicker_frames(rep)


# 3 ─ turns away (face → back of the head) ───────────────────────────────────────
def test_3_turns_away(tmp_path):
    chars = [Char(head_w=1.0 - 0.4 * min(i, 12) / 12, eyes="open" if i < 12 else "none") for i in range(24)]
    truths, _, finals, rep = run_clip(tmp_path, chars)
    assert min(iou(f, t) for f, t in zip(finals, truths, strict=True)) > 0.95
    assert all(interior_ok(f, t) for f, t in zip(finals, truths, strict=True))
    assert not [q for q in rep.frames if "дыры" in q.problems]


# 4 ─ blinking ─────────────────────────────────────────────────────────────────
def test_4_blink(tmp_path):
    chars = [Char(eyes="closed" if i % 8 in (4, 5) else "open") for i in range(24)]
    truths, _, finals, rep = run_clip(tmp_path, chars)
    cov = [float((f > 0.5).mean()) for f in finals]
    assert max(cov) - min(cov) < 0.003                  # silhouette does not change when the eyes close
    assert all(interior_ok(f, t) for f, t in zip(finals, truths, strict=True))
    assert not flicker_frames(rep)


# 5 ─ hair waving ─────────────────────────────────────────────────────────────
def test_5_hair_waving(tmp_path):
    def strands(i):
        sway = 10 * np.sin(i / 3.0)
        return [(300 + k * 12, 115, 285 + k * 14 + sway, 60 - k * 2) for k in range(4)]
    chars = [Char(strands=strands(i)) for i in range(24)]
    truths, raws, finals, _ = run_clip(tmp_path, chars, strand_drop_every=6)
    kept = []
    for i, (f, t) in enumerate(zip(finals, truths, strict=True)):
        on = np.zeros((H, W), np.uint8)
        for (a0, b0, a1, b1) in strands(i):
            cv2.line(on, (int(a0), int(b0)), (int(a1), int(b1 + 20)), 1, 1)   # strand body, away from tips
        on &= (t > 0.5).astype(np.uint8)
        kept.append(float(f[on > 0].mean()))
    assert np.mean(kept) > 0.6                         # thin strands survive refinement
    dropped = [i for i in range(24) if i % 6 == 3]
    raw_on_dropped = np.mean([raws[i][(truths[i] > 0.5) & (cv2.erode(truths[i], np.ones((25, 25))) == 0)
                                       & (np.arange(H)[:, None] < 110)].mean() for i in dropped])
    fin_on_dropped = np.mean([kept[i] for i in dropped])
    assert fin_on_dropped > raw_on_dropped              # strands the network dropped for a frame come back


# 6 ─ moving across the screen ────────────────────────────────────────────────────
def test_6_moves_across_screen(tmp_path):
    chars = [Char(x=120 + i * 16) for i in range(24)]
    truths, _, finals, rep = run_clip(tmp_path, chars, mode="auto")
    assert min(iou(f, t) for f, t in zip(finals, truths, strict=True)) > 0.94
    assert not [q for q in rep.frames if "разрыв маски" in q.problems]
    assert not flicker_frames(rep)


# 7 ─ hand partly covers the face ────────────────────────────────────────────────
def test_7_hand_over_face(tmp_path):
    chars = [Char(hand=(240 + i * 5, 175)) for i in range(24)]
    truths, _, finals, _ = run_clip(tmp_path, chars)
    for f, t in zip(finals, truths, strict=True):
        assert iou(f, t) > 0.95
        assert interior_ok(f, t)                         # no hole where hand and face overlap


# 8 ─ leaves the frame and comes back ───────────────────────────────────────────────
def test_8_leaves_and_returns(tmp_path):
    xs = [320 + i * 40 for i in range(10)] + [900] * 4 + [700 - i * 40 for i in range(10)]
    chars = [Char(x=x) for x in xs]
    truths, _, finals, _ = run_clip(tmp_path, chars, flicker=False, mode="select", clicks={0: [(320, 200)]})
    gone = [i for i, x in enumerate(xs) if x >= 900]
    assert gone and all(finals[i].max() < 0.05 for i in gone)          # nothing invented while away
    back = [i for i, x in enumerate(xs) if i > max(gone) and x < 560]
    assert back and all(iou(finals[i], truths[i]) > 0.9 for i in back)  # picked up again on return
