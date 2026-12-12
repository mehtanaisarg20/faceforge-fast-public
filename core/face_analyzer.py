from __future__ import annotations

import contextlib
import io
import os
import warnings

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from typing import Any

import numpy as np

from core.utils import INSIGHTFACE_DIR, get_logger

from insightface.app import FaceAnalysis


warnings.filterwarnings(
    "ignore",
    message="`rcond` parameter will change to the default",
    category=FutureWarning,
)


class FaceAnalyzer:
    _instances: dict[bool, "FaceAnalyzer"] = {}

    def __new__(cls, use_gpu: bool = True) -> "FaceAnalyzer":
        key = bool(use_gpu)
        cached = cls._instances.get(key)
        if cached is not None:
            return cached
        instance = super().__new__(cls)
        cls._instances[key] = instance
        return instance

    def __init__(self, use_gpu: bool = True) -> None:
        if getattr(self, "_initialized", False):
            return
        self.logger = get_logger(self.__class__.__name__)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.app = FaceAnalysis(
                name="buffalo_l",
                root=str(INSIGHTFACE_DIR),
                providers=providers,
            )
            self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=(640, 640))
        self._initialized = True

    def get_faces(self, image_bgr: np.ndarray) -> list[Any]:
        faces = list(self.app.get(image_bgr))
        return sorted(
            faces,
            key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])),
            reverse=True,
        )

    def get_face_by_index(self, image_bgr: np.ndarray, index: int = 0) -> Any | None:
        faces = self.get_faces(image_bgr)
        if not faces:
            return None
        return faces[min(max(index, 0), len(faces) - 1)]
