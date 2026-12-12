from __future__ import annotations

import os

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SwapAssignment:
    slot_id: int
    label: str
    reference_embedding: np.ndarray
    reference_face_crop: np.ndarray
    action: str
    face_model_path: str = ""
    face_model_embedding: np.ndarray | None = None
    face_model_texture_bank: np.ndarray | None = None
    neutral_reference_embedding: np.ndarray | None = None
    source_photo_path: str = ""
    source_photo_embedding: np.ndarray | None = None
    similarity_threshold: float = 0.45
    neutral_mode: bool = False
    neutral_strength: float = 1.0
    model_was_neutralized: bool = False

    def active_embedding(self, prefer_neutral: bool = False) -> np.ndarray | None:
        if self.action == "swap_model":
            if prefer_neutral and self.neutral_reference_embedding is not None:
                return self.neutral_reference_embedding
            return self.face_model_embedding
        if self.action == "swap_photo":
            return self.source_photo_embedding
        return None

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "label": self.label,
            "reference_embedding": self.reference_embedding.astype(np.float32),
            "reference_face_crop": self.reference_face_crop.astype(np.uint8),
            "action": self.action,
            "face_model_path": self.face_model_path,
            "face_model_embedding": None if self.face_model_embedding is None else self.face_model_embedding.astype(np.float32),
            "face_model_texture_bank": None if self.face_model_texture_bank is None else self.face_model_texture_bank.astype(np.uint8),
            "neutral_reference_embedding": None if self.neutral_reference_embedding is None else self.neutral_reference_embedding.astype(np.float32),
            "source_photo_path": self.source_photo_path,
            "source_photo_embedding": None if self.source_photo_embedding is None else self.source_photo_embedding.astype(np.float32),
            "similarity_threshold": float(self.similarity_threshold),
            "neutral_mode": bool(self.neutral_mode),
            "neutral_strength": float(self.neutral_strength),
            "model_was_neutralized": bool(self.model_was_neutralized),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "SwapAssignment":
        return cls(
            slot_id=int(data["slot_id"]),
            label=str(data["label"]),
            reference_embedding=np.asarray(data["reference_embedding"], dtype=np.float32),
            reference_face_crop=np.asarray(data["reference_face_crop"], dtype=np.uint8),
            action=str(data["action"]),
            face_model_path=str(data.get("face_model_path", "")),
            face_model_embedding=None
            if data.get("face_model_embedding") is None
            else np.asarray(data["face_model_embedding"], dtype=np.float32),
            face_model_texture_bank=None
            if data.get("face_model_texture_bank") is None
            else np.asarray(data["face_model_texture_bank"], dtype=np.uint8),
            neutral_reference_embedding=None
            if data.get("neutral_reference_embedding") is None
            else np.asarray(data["neutral_reference_embedding"], dtype=np.float32),
            source_photo_path=str(data.get("source_photo_path", "")),
            source_photo_embedding=None
            if data.get("source_photo_embedding") is None
            else np.asarray(data["source_photo_embedding"], dtype=np.float32),
            similarity_threshold=float(data.get("similarity_threshold", 0.45)),
            neutral_mode=bool(data.get("neutral_mode", False)),
            neutral_strength=float(data.get("neutral_strength", 1.0)),
            model_was_neutralized=bool(data.get("model_was_neutralized", False)),
        )
