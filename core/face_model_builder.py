from __future__ import annotations

import os

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy import stats

from core.face_analyzer import FaceAnalyzer
from core.utils import FACE_MODELS_DIR, get_logger, sanitize_name

FACE_CROP_SIZE = (112, 112)
FACE_TEXTURE_SIZE = (256, 256)
MAX_TEXTURE_BANK = 4


def _crop_face(image_bgr: np.ndarray, face: Any, size: tuple[int, int], pad_ratio: float = 0.2) -> np.ndarray:
    """Crop and resize a padded face region for storage in the model file."""
    x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
    w = x2 - x1
    h = y2 - y1
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(image_bgr.shape[1], x2 + pad_x)
    y2 = min(image_bgr.shape[0], y2 + pad_y)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((*size, 3), dtype=np.uint8)
    resized = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _crop_face_112(image_bgr: np.ndarray, face: Any) -> np.ndarray:
    return _crop_face(image_bgr, face, FACE_CROP_SIZE, pad_ratio=0.2)


def _crop_face_texture(image_bgr: np.ndarray, face: Any) -> np.ndarray:
    return _crop_face(image_bgr, face, FACE_TEXTURE_SIZE, pad_ratio=0.3)


def _texture_score(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    contrast = float(gray.std())
    return sharpness + (contrast * 0.5)


def load_face_model(model_path: str) -> dict[str, Any]:
    """
    Load a face model. Returns dict with all fields.
    Handles both old format (embedding only) and new format (v2).
    Old format: returns embedding only, other fields None.
    Never crashes regardless of format version.
    """
    try:
        tensors = load_file(model_path)
        metadata: dict[str, str] = {}
        with safe_open(model_path, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}

        embedding = tensors["embedding"].detach().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm != 0:
            embedding = embedding / norm

        result: dict[str, Any] = {
            "embedding": embedding,
            "embeddings_all": None,
            "face_crop": None,
            "texture_bank": None,
            "texture_count": 0,
            "photo_count": None,
            "blend_method": metadata.get("blend_method", "mean"),
            "neutralized": False,
            "version": metadata.get("version", "1"),
        }
        if "embeddings_all" in tensors:
            result["embeddings_all"] = tensors["embeddings_all"].detach().cpu().numpy()
        if "face_crop" in tensors:
            result["face_crop"] = tensors["face_crop"].detach().cpu().numpy()
        if "texture_bank" in tensors:
            result["texture_bank"] = tensors["texture_bank"].detach().cpu().numpy().astype(np.uint8)
            result["texture_count"] = int(result["texture_bank"].shape[0])
        if "photo_count" in tensors:
            result["photo_count"] = int(tensors["photo_count"].item())
        if "neutralized" in tensors:
            result["neutralized"] = bool(tensors["neutralized"].item() > 0.5)
        return result
    except Exception as e:
        try:
            tensors = load_file(model_path)
            embedding = tensors["embedding"].detach().cpu().numpy().astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm != 0:
                embedding = embedding / norm
            return {
                "embedding": embedding,
                "embeddings_all": None,
                "face_crop": None,
                "texture_bank": None,
                "texture_count": 0,
                "photo_count": None,
                "blend_method": "mean",
                "neutralized": False,
                "version": "1",
            }
        except Exception:
            raise RuntimeError(f"Could not load face model from {model_path}: {e}") from e


class FaceModelBuilder:
    def __init__(self, analyzer: FaceAnalyzer) -> None:
        self.analyzer = analyzer
        self.models_dir = FACE_MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger(self.__class__.__name__)

    def build_from_images(
        self,
        image_paths: list[str],
        model_name: str,
        compute_method: str = "mean",
        face_index: int = 0,
        save: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
        neutralized: bool = False,
    ) -> tuple[np.ndarray, str]:
        embeddings: list[np.ndarray] = []
        best_face_crop: np.ndarray | None = None
        best_area = 0.0
        texture_candidates: list[tuple[float, np.ndarray]] = []
        total = len(image_paths)
        if total == 0:
            raise ValueError("No images provided")

        for index, image_path in enumerate(image_paths):
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                self.logger.warning("Failed to read image: %s", image_path)
                if progress_callback:
                    progress_callback(index + 1, total)
                continue

            faces = self.analyzer.get_faces(image_bgr)
            if not faces:
                self.logger.warning("No face detected in image: %s", image_path)
                if progress_callback:
                    progress_callback(index + 1, total)
                continue

            selected_index = face_index if 0 <= face_index < len(faces) else 0
            face = faces[selected_index]
            emb = np.asarray(face.embedding, dtype=np.float32)
            embeddings.append(emb)
            x1, y1, x2, y2 = face.bbox
            area = float((x2 - x1) * (y2 - y1))
            if area > best_area:
                best_area = area
                best_face_crop = _crop_face_112(image_bgr, face)
            texture_crop = _crop_face_texture(image_bgr, face)
            texture_candidates.append((_texture_score(texture_crop), texture_crop))
            if progress_callback:
                progress_callback(index + 1, total)

        if not embeddings:
            raise ValueError("No faces detected in any image")

        final_embedding = self._blend_embeddings(embeddings, compute_method)
        saved_path = ""
        if save:
            model_filename = f"{sanitize_name(model_name, fallback='face_model')}.safetensors"
            model_path = self.models_dir / model_filename
            embeddings_stack = np.stack(embeddings, axis=0).astype(np.float32)
            face_crop = best_face_crop if best_face_crop is not None else np.zeros((*FACE_CROP_SIZE, 3), dtype=np.uint8)
            best_texture_crops = [
                crop for _, crop in sorted(texture_candidates, key=lambda item: item[0], reverse=True)[:MAX_TEXTURE_BANK]
            ]
            texture_bank = (
                np.stack(best_texture_crops, axis=0).astype(np.uint8)
                if best_texture_crops
                else np.zeros((0, *FACE_TEXTURE_SIZE, 3), dtype=np.uint8)
            )
            tensors = {
                "embedding": torch.tensor(final_embedding),
                "embeddings_all": torch.tensor(embeddings_stack),
                "face_crop": torch.tensor(face_crop),
                "photo_count": torch.tensor([len(embeddings)], dtype=torch.int32),
                "neutralized": torch.tensor([1.0 if neutralized else 0.0], dtype=torch.float32),
            }
            if texture_bank.shape[0] > 0:
                tensors["texture_bank"] = torch.tensor(texture_bank, dtype=torch.uint8)
                tensors["texture_count"] = torch.tensor([texture_bank.shape[0]], dtype=torch.int32)
            metadata = {
                "blend_method": compute_method.lower().strip(),
                "version": "3",
            }
            save_file(tensors, str(model_path), metadata=metadata)
            saved_path = str(model_path)
        return final_embedding, saved_path

    def load_face_model(self, model_path: str) -> dict[str, Any]:
        """Load face model; returns dict with 'embedding' and optional fields."""
        return load_face_model(model_path)

    def read_face_model_info(self, model_path: str | Path) -> dict[str, object]:
        path = str(model_path)
        info: dict[str, object] = {"count": "?"}
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
                if metadata.get("version") in {"2", "3"} and "photo_count" in handle.keys():
                    info["count"] = int(handle.get_tensor("photo_count").item())
                else:
                    info["count"] = metadata.get("count", "?")
                if "texture_count" in handle.keys():
                    info["texture_count"] = int(handle.get_tensor("texture_count").item())
                elif "texture_bank" in handle.keys():
                    info["texture_count"] = int(handle.get_tensor("texture_bank").shape[0])
                else:
                    info["texture_count"] = 0
        except Exception:
            pass
        return info

    def build_blended_from_models(
        self,
        model_paths: list[str],
        output_name: str,
        compute_method: str = "mean",
    ) -> tuple[np.ndarray, str]:
        if not model_paths:
            raise ValueError("No model paths provided")
        loaded = [self.load_face_model(p) for p in model_paths]
        embeddings = [d["embedding"] for d in loaded]
        final_embedding = self._blend_embeddings(embeddings, compute_method)
        output_path = self.models_dir / f"{sanitize_name(output_name, fallback='face_model')}.safetensors"
        embeddings_stack = np.stack(embeddings, axis=0).astype(np.float32)
        face_crop = None
        texture_bank_entries: list[np.ndarray] = []
        for d in loaded:
            if d.get("face_crop") is not None:
                face_crop = d["face_crop"]
            bank = d.get("texture_bank")
            if bank is not None:
                for crop in np.asarray(bank, dtype=np.uint8):
                    texture_bank_entries.append(crop)
        if face_crop is None:
            face_crop = np.zeros((*FACE_CROP_SIZE, 3), dtype=np.uint8)
        texture_bank = (
            np.stack(texture_bank_entries[:MAX_TEXTURE_BANK], axis=0).astype(np.uint8)
            if texture_bank_entries
            else np.zeros((0, *FACE_TEXTURE_SIZE, 3), dtype=np.uint8)
        )
        tensors = {
            "embedding": torch.tensor(final_embedding),
            "embeddings_all": torch.tensor(embeddings_stack),
            "face_crop": torch.tensor(face_crop),
            "photo_count": torch.tensor([len(model_paths)], dtype=torch.int32),
            "neutralized": torch.tensor([0.0], dtype=torch.float32),
        }
        if texture_bank.shape[0] > 0:
            tensors["texture_bank"] = torch.tensor(texture_bank, dtype=torch.uint8)
            tensors["texture_count"] = torch.tensor([texture_bank.shape[0]], dtype=torch.int32)
        metadata = {
            "blend_method": compute_method.lower().strip(),
            "version": "3",
        }
        save_file(tensors, str(output_path), metadata=metadata)
        return final_embedding, str(output_path)

    def list_saved_models(self) -> list[str]:
        return sorted(path.name for path in self.models_dir.glob("*.safetensors") if path.is_file())

    def delete_model(self, model_name: str) -> bool:
        model_path = self.models_dir / model_name
        if model_path.suffix.lower() != ".safetensors":
            model_path = model_path.with_suffix(".safetensors")
        if not model_path.exists():
            return False
        model_path.unlink(missing_ok=True)
        return True

    def get_model_preview(self, image_paths: list[str]) -> list[np.ndarray]:
        """Preview crops from source images (used when building from uploads)."""
        previews: list[np.ndarray] = []
        for image_path in image_paths:
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                continue
            face = self.analyzer.get_face_by_index(image_bgr, 0)
            if face is None:
                continue
            x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
            pad_x = int((x2 - x1) * 0.2)
            pad_y = int((y2 - y1) * 0.2)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(image_bgr.shape[1], x2 + pad_x)
            y2 = min(image_bgr.shape[0], y2 + pad_y)
            previews.append(image_bgr[y1:y2, x1:x2])
        return previews

    def get_model_preview_from_file(self, model_path: str) -> np.ndarray | None:
        """Return the saved face_crop for a model (for UI thumbnail). None if old format."""
        data = load_face_model(model_path)
        return data.get("face_crop")

    def resolve_model_path(self, model_name: str) -> Path:
        model_path = self.models_dir / model_name
        if model_path.suffix.lower() != ".safetensors":
            model_path = model_path.with_suffix(".safetensors")
        if not model_path.exists():
            raise FileNotFoundError(f"Face model not found: {model_path}")
        return model_path

    @staticmethod
    def _blend_embeddings(embeddings: list[np.ndarray], compute_method: str) -> np.ndarray:
        stacked = np.stack(embeddings, axis=0).astype(np.float32)
        method = compute_method.lower().strip()
        if method == "mean":
            final = np.mean(stacked, axis=0)
        elif method == "median":
            final = np.median(stacked, axis=0)
        elif method == "mode":
            final = stats.mode(stacked, axis=0, keepdims=False).mode
        else:
            raise ValueError(f"Unsupported compute method: {compute_method}")
        final = np.asarray(final, dtype=np.float32)
        norm = np.linalg.norm(final)
        return final if norm == 0 else final / norm
