from __future__ import annotations

import os

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from typing import Any

import cv2
import numpy as np

from core.face_analyzer import FaceAnalyzer
from core.face_tracker import cosine_similarity
from core.utils import get_logger


class VideoSampler:
    def __init__(self) -> None:
        self.logger = get_logger(self.__class__.__name__)

    def sample_faces(
        self,
        video_path: str,
        analyzer: FaceAnalyzer,
        max_frames_to_scan: int = 30,
        target_face_count: int = 8,
    ) -> list[dict[str, Any]]:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError("Could not open the video for face sampling.")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_numbers = self._frame_numbers(total_frames, max_frames_to_scan)
        collected: list[dict[str, Any]] = []
        try:
            for frame_number in frame_numbers:
                frame_bgr = self.get_frame(video_path, frame_number)
                faces = analyzer.get_faces(frame_bgr)
                for face in faces:
                    embedding = np.asarray(face.embedding, dtype=np.float32)
                    if any(cosine_similarity(embedding, item["embedding"]) > 0.6 for item in collected):
                        continue
                    crop = self._crop_face(frame_bgr, np.asarray(face.bbox, dtype=np.int32))
                    collected.append(
                        {
                            "face_crop": crop,
                            "embedding": embedding,
                            "frame_number": int(frame_number),
                            "bbox": np.asarray(face.bbox, dtype=np.float32).tolist(),
                            "confidence": float(getattr(face, "det_score", 0.0)),
                        }
                    )
                    if len(collected) >= target_face_count:
                        return collected
        finally:
            capture.release()
        return collected

    def get_frame(self, video_path: str, frame_number: int) -> np.ndarray:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError("Could not open the video.")
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                raise ValueError(f"Could not read frame {frame_number} from the video.")
            return frame_bgr
        finally:
            capture.release()

    @staticmethod
    def _frame_numbers(total_frames: int, max_frames_to_scan: int) -> list[int]:
        if total_frames <= 0:
            return list(range(max_frames_to_scan))
        if total_frames <= max_frames_to_scan:
            return list(range(total_frames))
        return sorted({int(round(index * (total_frames - 1) / max(max_frames_to_scan - 1, 1))) for index in range(max_frames_to_scan)})

    @staticmethod
    def _crop_face(frame_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = bbox.astype(np.int32)
        width = x2 - x1
        height = y2 - y1
        pad_x = int(width * 0.2)
        pad_y = int(height * 0.2)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(frame_bgr.shape[1], x2 + pad_x)
        y2 = min(frame_bgr.shape[0], y2 + pad_y)
        return frame_bgr[y1:y2, x1:x2].copy()
