"""ISNet-Anime (SkyTNT anime-segmentation) inference via ONNX Runtime.

Pre/post-processing follows the reference implementation by the model author:
RGB in [0,1], letterboxed (aspect kept, zero padding) into an S×S square,
NCHW float32; output is a 1-channel mask in [0,1] which is cropped back and
resized to the original frame size.

The model marks *all* anime characters in the frame (semantic mask). Picking
one character and tracking it is SAM 2's job (stage 3).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.mask_refinement import detail_boxes

log = logging.getLogger(__name__)

PROVIDER_NAMES = {
    "CUDAExecutionProvider": "NVIDIA CUDA",
    "DmlExecutionProvider": "DirectML (GPU)",
    "CPUExecutionProvider": "CPU",
}
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")


class SegmentationError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Letterbox:
    h0: int
    w0: int
    h: int
    w: int
    top: int
    left: int


def select_providers(device: str, available: list[str]) -> list[str]:
    """device: 'auto' | 'cuda' (any GPU) | 'cpu'."""
    if device == "cpu":
        return ["CPUExecutionProvider"]
    gpu = [p for p in GPU_PROVIDERS if p in available]
    return gpu[:1] + ["CPUExecutionProvider"]


class IsnetAnimeSegmenter:
    DEFAULT_SIZE = 1024

    def __init__(self, model_path: str | Path, device: str = "auto", input_size: int = DEFAULT_SIZE,
                 detail: bool = False) -> None:
        self.detail = detail
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise SegmentationError(f"ONNX Runtime не установлен или повреждён: {exc}") from exc
        self._ort = ort
        model_path = Path(model_path)
        if not model_path.is_file():
            raise SegmentationError(f"Файл модели не найден: {model_path}")

        available = list(ort.get_available_providers())
        providers = select_providers(device, available)
        if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
            try:  # loads CUDA/cuDNN DLLs from pip packages if present (ORT >= 1.21)
                ort.preload_dlls()
            except Exception as exc:
                log.info("preload_dlls: %s", exc)

        self.session = self._create_session(model_path, providers)
        if self.session is None and providers != ["CPUExecutionProvider"]:
            log.warning("GPU-сессия не создана, переход на CPU")
            providers = ["CPUExecutionProvider"]
            self.session = self._create_session(model_path, providers)
        if self.session is None:
            raise SegmentationError("Не удалось загрузить модель в ONNX Runtime (подробности в логе)")

        self.provider = self.session.get_providers()[0]
        self.device_name = PROVIDER_NAMES.get(self.provider, self.provider)

        inp = self.session.get_inputs()[0]
        shape = list(inp.shape)
        if len(shape) != 4 or shape[1] not in (3, "3"):
            raise SegmentationError(f"Неожиданный вход модели {inp.name}: {shape} (ожидалось N×3×H×W)")
        if "float" not in inp.type:
            raise SegmentationError(f"Неожиданный тип входа модели: {inp.type}")
        self.input_name = inp.name
        self.batch_dynamic = not isinstance(shape[0], int)
        if isinstance(shape[2], int) and isinstance(shape[3], int):
            if shape[2] != shape[3]:
                raise SegmentationError(f"Ожидался квадратный вход, получено {shape}")
            self.size = shape[2]
            self.size_fixed = True
        else:
            s = input_size if input_size > 0 else self.DEFAULT_SIZE
            self.size = max(320, int(np.ceil(s / 32) * 32))
            self.size_fixed = False
        log.info("ISNet-Anime: %s, вход %s (%d px, %s), пакеты %s", self.device_name, inp.name, self.size,
                 "фикс." if self.size_fixed else "задано", "да" if self.batch_dynamic else "нет")

    def _create_session(self, path: Path, providers: list[str]):
        ort = self._ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in providers:
            # Required by the DirectML provider (see ONNX Runtime DirectML docs).
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            return ort.InferenceSession(str(path), sess_options=so, providers=providers)
        except Exception as exc:
            log.error("InferenceSession(%s) не создана: %s", providers, exc)
            return None

    # -- pre / post ------------------------------------------------------------
    def preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, _Letterbox]:
        s = self.size
        h0, w0 = frame_bgr.shape[:2]
        if h0 > w0:
            h, w = s, max(1, int(round(s * w0 / h0)))
        else:
            h, w = max(1, int(round(s * h0 / w0))), s
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if (w < w0 or h < h0) else cv2.INTER_LINEAR
        small = cv2.resize(rgb, (w, h), interpolation=interp).astype(np.float32) / 255.0
        top, left = (s - h) // 2, (s - w) // 2
        canvas = np.zeros((s, s, 3), np.float32)
        canvas[top:top + h, left:left + w] = small
        return canvas.transpose(2, 0, 1), _Letterbox(h0, w0, h, w, top, left)

    @staticmethod
    def postprocess(mask_sq: np.ndarray, lb: _Letterbox) -> np.ndarray:
        m = mask_sq[lb.top:lb.top + lb.h, lb.left:lb.left + lb.w]
        # Bilinear keeps the soft anti-aliased edge the model produced; no extra blur.
        m = cv2.resize(m, (lb.w0, lb.h0), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, 0.0, 1.0).astype(np.float32)

    # -- inference -----------------------------------------------------------
    def _run(self, batch: np.ndarray) -> np.ndarray:
        try:
            out = self.session.run(None, {self.input_name: batch})[0]
        except Exception as exc:
            raise SegmentationError(f"Ошибка инференса ({self.device_name}): {exc}") from exc
        out = np.asarray(out, dtype=np.float32)
        if out.ndim == 4:
            out = out[:, 0]
        if out.ndim != 3 or out.shape[1:] != (self.size, self.size):
            raise SegmentationError(f"Неожиданный выход модели: {out.shape}")
        if out.min() < -0.01 or out.max() > 1.01:  # logits → probabilities
            out = 1.0 / (1.0 + np.exp(-out))
        return out

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return alpha (float32, H×W, 0..1) for one BGR frame."""
        x, lb = self.preprocess(frame_bgr)
        return self.postprocess(self._run(x[None])[0], lb)

    def predict_detailed(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Two-pass: full frame, then each character zoomed to the model's full
        input size. The zoomed pass may only change pixels near what the first
        pass found, so it adds hair/edge detail but cannot invent new objects."""
        a0 = self.predict(frame_bgr)
        boxes = detail_boxes(a0)
        if not boxes:
            return a0
        out = a0.copy()
        for x0, y0, x1, y1 in boxes:
            a1 = self.predict(frame_bgr[y0:y1, x0:x1])
            region = a0[y0:y1, x0:x1]
            k = max(3, int(0.03 * max(x1 - x0, y1 - y0)) | 1)
            near = cv2.dilate((region > 0.1).astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
            near = cv2.GaussianBlur(near, (0, 0), k / 4)
            out[y0:y1, x0:x1] = a1 * near + region * (1.0 - near)
        return out

    def predict_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if self.detail:
            return [self.predict_detailed(f) for f in frames]
        if not self.batch_dynamic or len(frames) == 1:
            return [self.predict(f) for f in frames]
        prepped = [self.preprocess(f) for f in frames]
        out = self._run(np.stack([p[0] for p in prepped]))
        return [self.postprocess(out[i], prepped[i][1]) for i in range(len(frames))]
