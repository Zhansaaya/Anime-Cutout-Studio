"""Stage 2: model verification/download, segmentation pipeline, mask store, resume."""
import hashlib

import numpy as np
import pytest

import core.model_manager as mm
from core.anime_segmentation import IsnetAnimeSegmenter, SegmentationError, select_providers
from core.mask_store import MaskStore
from core.video_loader import probe_video
from core.video_processor import VideoProcessor

from .onnx_builder import mean_rgb_model


# --- segmentation ------------------------------------------------------------
@pytest.fixture
def fixed_model(tmp_path):
    return mean_rgb_model(tmp_path / "fixed.onnx", size=64, batch=1)


@pytest.fixture
def dynamic_model(tmp_path):
    return mean_rgb_model(tmp_path / "dyn.onnx", size="S", batch="N")


def _frame_with_box(h=90, w=160):
    """Black 16:9 frame with a white box in the right half."""
    f = np.zeros((h, w, 3), np.uint8)
    f[20:70, 100:150] = 255
    return f


def test_fixed_model_geometry(fixed_model):
    seg = IsnetAnimeSegmenter(fixed_model, device="cpu")
    assert seg.size == 64 and seg.size_fixed and not seg.batch_dynamic
    assert seg.device_name == "CPU"
    frame = _frame_with_box()
    alpha = seg.predict(frame)
    assert alpha.shape == (90, 160) and alpha.dtype == np.float32
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0
    # mask is where the box is, not shifted by the letterbox padding
    assert alpha[45, 125] > 0.9
    assert alpha[45, 30] < 0.05 and alpha[5, 125] < 0.05


def test_dynamic_model_batches(dynamic_model):
    seg = IsnetAnimeSegmenter(dynamic_model, device="auto", input_size=330)
    assert seg.size == 352 and not seg.size_fixed and seg.batch_dynamic   # rounded up to /32
    frames = [_frame_with_box(), np.full((90, 160, 3), 255, np.uint8)]
    a, b = seg.predict_batch(frames)
    assert a[45, 125] > 0.9 and a[45, 30] < 0.05
    assert b.min() > 0.99
    # batch result equals single-frame result
    assert np.allclose(a, seg.predict(frames[0]), atol=1e-5)


def test_portrait_frame(fixed_model):
    seg = IsnetAnimeSegmenter(fixed_model, device="cpu")
    f = np.zeros((160, 90, 3), np.uint8)
    f[100:150, 20:70] = 255
    alpha = seg.predict(f)
    assert alpha.shape == (160, 90) and alpha[125, 45] > 0.9 and alpha[30, 45] < 0.05


def test_bad_model(tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not a model")
    with pytest.raises(SegmentationError):
        IsnetAnimeSegmenter(bad, device="cpu")
    with pytest.raises(SegmentationError):
        IsnetAnimeSegmenter(tmp_path / "missing.onnx")


def test_select_providers():
    avail = ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_providers("auto", avail) == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_providers("cpu", avail) == ["CPUExecutionProvider"]
    both = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_providers("cuda", both)[0] == "CUDAExecutionProvider"
    assert select_providers("auto", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


# --- mask store ----------------------------------------------------------------
def test_mask_store_roundtrip(tmp_path):
    st = MaskStore(tmp_path / "proj", frame_count=10)
    a = np.linspace(0, 1, 50 * 40, dtype=np.float32).reshape(50, 40)
    st.save(3, a)
    st.save(4, a)
    st.save(7, a)
    assert st.count() == 3 and st.ranges() == [(3, 5), (7, 8)]
    assert st.missing(2, 6) == [2, 5]
    back = st.load(3)
    assert np.abs(back - a).max() <= 1 / 255 + 1e-6
    assert st.load(0) is None
    # survives "restart"
    st2 = MaskStore(tmp_path / "proj", frame_count=10)
    assert st2.done_indices() == {3, 4, 7}
    # corrupt file → treated as missing
    st2.path(4).write_bytes(b"garbage")
    assert st2.load(4) is None and not st2.has(4)


def test_mask_store_signature(tmp_path):
    st = MaskStore(tmp_path / "p", 5)
    sig = {"model": "isnet_anime", "sha256": "abc", "size": 1024}
    assert st.compatible(sig)
    st.set_signature(sig)
    st.save(0, np.ones((4, 4), np.float32))
    assert st.compatible(sig) and not st.compatible({**sig, "size": 512})
    st.remove(0)
    assert not st.has(0) and not st.path(0).exists()
    st.clear()
    assert st.count() == 0 and st.signature() is None


def test_mask_store_unicode_path(tmp_path):
    st = MaskStore(tmp_path / "проект аниме", 3)
    st.save(1, np.full((8, 8), 0.5, np.float32))
    assert abs(float(st.load(1).mean()) - 0.5) < 0.01


# --- processor -------------------------------------------------------------------
class CountingSegmenter:
    """Fake model: alpha = frame brightness. Can fail after N frames (simulated crash)."""
    batch_dynamic = True

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def predict_batch(self, frames):
        out = []
        for f in frames:
            if self.fail_after is not None and self.calls >= self.fail_after:
                raise RuntimeError("simulated crash")
            self.calls += 1
            out.append(f.mean(axis=2).astype(np.float32) / 255.0)
        return out


def test_processor_full_and_resume_after_crash(synthetic_video, tmp_path):
    info = probe_video(synthetic_video)
    store = MaskStore(tmp_path / "w", info.frame_count)
    crashing = CountingSegmenter(fail_after=25)
    with pytest.raises(RuntimeError):
        VideoProcessor(info, crashing, store, batch_size=5).run()
    assert store.count() == 25                       # everything before the crash was kept
    seg = CountingSegmenter()
    progress = []
    stats = VideoProcessor(info, seg, store, batch_size=8).run(on_progress=progress.append)
    assert seg.calls == info.frame_count - 25        # only the missing frames were computed
    assert store.count() == info.frame_count and stats.done == stats.total and not stats.cancelled
    assert progress and progress[-1].fraction == 1.0
    # nothing left → no work
    seg2 = CountingSegmenter()
    VideoProcessor(info, seg2, store).run()
    assert seg2.calls == 0


def test_processor_stop_and_range(synthetic_video, tmp_path):
    info = probe_video(synthetic_video)
    store = MaskStore(tmp_path / "w", info.frame_count)
    seg = CountingSegmenter()
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 3

    stats = VideoProcessor(info, seg, store, batch_size=4, start=10, end=50).run(should_stop=stop)
    assert stats.cancelled and store.count() == 12 and min(store.done_indices()) == 10
    VideoProcessor(info, CountingSegmenter(), store, batch_size=4, start=10, end=50).run()
    assert store.done_indices() == set(range(10, 50))


def test_processor_with_onnx_and_preview(synthetic_video, tmp_path, dynamic_model):
    info = probe_video(synthetic_video)
    store = MaskStore(tmp_path / "w", info.frame_count)
    seg = IsnetAnimeSegmenter(dynamic_model, device="cpu", input_size=64)
    previews = []
    VideoProcessor(info, seg, store, batch_size=4).run(on_preview=lambda i, f, a: previews.append(i),
                                                       preview_interval=0.0)
    assert store.count() == 60 and previews
    from .conftest import frame_value
    assert abs(float(store.load(17).mean()) - frame_value(17) / 255) < 0.03


# --- model manager -----------------------------------------------------------------
def _spec(tmp_path, data: bytes, sha=None):
    return mm.ModelSpec(id="t", name="Test", file="t.onnx", source_url=(tmp_path / "src.bin").as_uri(),
                        sha256=sha or hashlib.sha256(data).hexdigest(), size_mb=0, license="MIT",
                        runtime="onnxruntime", stage=2)


def test_download_and_verify(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(mm.ModelSpec, "path", property(lambda s: tmp_path / "models" / s.file))
    data = b"x" * (3 * 1024 * 1024 + 7)
    (tmp_path / "src.bin").write_bytes(data)
    spec = _spec(tmp_path, data)
    seen = []
    p = mm.download_model(spec, progress=lambda d, t: seen.append(d), _check=lambda u: None)
    assert p.read_bytes() == data and seen[-1] == len(data)
    assert mm.verify_model(spec) == p                       # cached path
    p.write_bytes(b"tampered")                               # changed file → re-hash → reject
    with pytest.raises(mm.ModelError):
        mm.verify_model(spec)


def test_download_rejects_wrong_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(mm.ModelSpec, "path", property(lambda s: tmp_path / "models" / s.file))
    (tmp_path / "src.bin").write_bytes(b"evil")
    spec = _spec(tmp_path, b"good")
    with pytest.raises(mm.ModelError):
        mm.download_model(spec, _check=lambda u: None)
    assert not spec.path.exists() and not list((tmp_path / "models").glob("*.part"))


def test_download_policy():
    with pytest.raises(mm.ModelError):
        mm._check_source("http://example.com/model.onnx")
    mm._check_source("https://huggingface.co/x")
    spec = mm.ModelSpec("a", "A", "a.onnx", "https://x/a", None, 0, "?", "", 2)
    with pytest.raises(mm.ModelError):
        mm.download_model(spec)


def test_registry_has_verified_isnet():
    spec = mm.get_spec("isnet_anime")
    assert spec.source_url.startswith("https://huggingface.co/skytnt/anime-seg/")
    assert spec.sha256 == "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99"


def test_user_agent_is_ascii():
    ua = mm.user_agent()
    ua.encode("latin-1")            # http.client would fail otherwise
    assert ua.isascii() and "/" in ua


def test_download_builds_valid_http_request(monkeypatch, tmp_path):
    """Regression: every header must be latin-1 encodable, exactly as http.client requires."""
    captured = {}

    def fake_urlopen(req, timeout=None):
        for k, v in req.header_items():
            k.encode("latin-1")
            v.encode("latin-1")     # this is what failed with "0.2.0 (Этап 2)"
        captured["ok"] = True
        raise OSError("stop here")

    monkeypatch.setattr(mm.ModelSpec, "path", property(lambda s: tmp_path / s.file))
    monkeypatch.setattr(mm.urllib.request, "urlopen", fake_urlopen)
    spec = mm.ModelSpec("t", "T", "t.onnx", "https://huggingface.co/x", "0" * 64, 0, "?", "", 2)
    with pytest.raises(mm.ModelError):
        mm.download_model(spec)
    assert captured.get("ok")
