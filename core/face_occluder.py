from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from insightface.utils import face_align
from core.utils import MODELS_DIR


DEFAULT_XSEG_MODEL = Path(os.environ.get("FACEFORGE_XSEG_MODEL", str(MODELS_DIR / "xseg.onnx")))


class FaceOccluder:
    """Creates a soft original-pixel restore mask with the existing XSeg model."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"XSeg occluder model not found: {model_path}")
        available = set(ort.get_available_providers())
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.lock = threading.Lock()

    def create_restore_mask(self, frame_bgr: np.ndarray, face: Any) -> np.ndarray | None:
        landmarks = getattr(face, "kps", None)
        if landmarks is None or np.asarray(landmarks).shape != (5, 2):
            return None

        crop_bgr, matrix = face_align.norm_crop2(frame_bgr, np.asarray(landmarks, dtype=np.float32), image_size=256)
        model_input = np.expand_dims(crop_bgr.astype(np.float32) / 255.0, axis=0)
        with self.lock:
            output = self.session.run(None, {self.input_name: model_input})[0]
        visible_crop = np.asarray(output[0], dtype=np.float32).squeeze().clip(0.0, 1.0)
        visible_crop = cv2.GaussianBlur(visible_crop, (0, 0), 3.0)

        height, width = frame_bgr.shape[:2]
        visible_frame = cv2.warpAffine(
            visible_crop,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        face_area = self._face_area_mask(face, (height, width))
        if face_area is None:
            return None

        restore_mask = face_area * (1.0 - visible_frame.clip(0.0, 1.0))
        restore_mask = np.where(restore_mask >= 0.18, restore_mask, 0.0).astype(np.float32)
        restore_mask = cv2.GaussianBlur(restore_mask, (0, 0), 2.0).clip(0.0, 1.0)
        return restore_mask if float(restore_mask.max()) > 0.02 else None

    @staticmethod
    def _face_area_mask(face: Any, shape: tuple[int, int]) -> np.ndarray | None:
        height, width = shape
        mask = np.zeros((height, width), dtype=np.uint8)
        landmarks = getattr(face, "landmark_2d_106", None)
        if landmarks is not None:
            points = np.asarray(landmarks, dtype=np.float32)
            center = points.mean(axis=0, keepdims=True)
            hull = cv2.convexHull(np.round(center + (points - center) * 1.04).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
        elif getattr(face, "bbox", None) is not None:
            x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
            cv2.rectangle(mask, (max(0, x1), max(0, y1)), (min(width, x2), min(height, y2)), 255, -1)
        else:
            return None
        return cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0


@lru_cache(maxsize=1)
def get_face_occluder() -> FaceOccluder:
    configured = os.environ.get("FACEFORGE_XSEG_MODEL", "").strip()
    return FaceOccluder(Path(configured) if configured else DEFAULT_XSEG_MODEL)
