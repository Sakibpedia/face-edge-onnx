"""Thin ONNX Runtime wrapper with careful import handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np

def preprocess(image, size=(112, 112)) -> np.ndarray:
    """NHWC uint8 image to NCHW float32 in [-1, 1]."""
    a = np.asarray(image, dtype=np.float32)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("expected an HWC RGB image")
    h, w = size
    y = np.linspace(0, a.shape[0] - 1, h).astype(int)
    x = np.linspace(0, a.shape[1] - 1, w).astype(int)
    resized = a[np.ix_(y, x)]
    return ((resized / 127.5) - 1.0).transpose(2, 0, 1)[None, ...]

def softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

class OnnxFaceModel:
    """Loads a user-supplied ONNX model only when ``__init__`` is called."""

    def __init__(self, model_path: str):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("install onnxruntime to use OnnxFaceModel") from exc
        self.session = ort.InferenceSession(str(Path(model_path)), providers=["CPUExecutionProvider"])

    def embed(self, image) -> np.ndarray:
        name = self.session.get_inputs()[0].name
        return self.session.run(None, {name: preprocess(image)})[0]
