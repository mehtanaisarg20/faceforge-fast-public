from __future__ import annotations

import contextlib
import io
import os

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from core.face_analyzer import FaceAnalyzer
from core.face_occluder import get_face_occluder
from core.face_tracker import FaceTracker
from core.utils import INSIGHTFACE_DIR, RESWAPPER_DIR, blend_images, get_logger, release_cuda

from insightface.model_zoo import get_model
from insightface.model_zoo.inswapper import INSwapper


class FaceSwapper:
    PRE_UPSCALE_ENABLED = True
    PRE_UPSCALE_FACTOR = 2
    CUDA_TEXTURE_TRANSFER_ENABLED = os.environ.get("FACEFORGE_CUDA_TEXTURE_TRANSFER", "0") == "1"
    MODEL_CONFIGS = {
        "inswapper_128": {
            "path": INSIGHTFACE_DIR / "inswapper_128.onnx",
            "input_size": 128,
            "type": "inswapper",
        },
        "inswapper_128_fp16": {
            "path": INSIGHTFACE_DIR / "inswapper_128_fp16.onnx",
            "input_size": 128,
            "type": "inswapper",
        },
        "ghost_1_256": {
            "path": INSIGHTFACE_DIR / "ghost_1_256_arcface_112_v1.onnx",
            "input_size": 256,
            "type": "ghost",
        },
        "ghost_2_256": {
            "path": INSIGHTFACE_DIR / "ghost_2_256_arcface_112_v1.onnx",
            "input_size": 256,
            "type": "ghost",
        },
        "uniface_256": {
            "path": INSIGHTFACE_DIR / "uniface_256.onnx",
            "input_size": 256,
            "type": "uniface",
        },
        "reswapper_256": {
            "path": RESWAPPER_DIR / "reswapper_256.onnx",
            "input_size": 256,
            "type": "reswapper",
        },
    }

    def __init__(self, model_name: str = "inswapper_128", use_gpu: bool = True) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self.providers = ["CUDAExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self.model_name = model_name
        self.session: ort.InferenceSession | None = None
        self.swapper: INSwapper | None = None
        self.current_config: dict[str, Any] = {}
        self.last_swapped_faces: list[Any] = []
        self._load_model(model_name)

    def _load_model(self, model_name: str) -> None:
        config = self.MODEL_CONFIGS.get(model_name)
        if config is None:
            raise ValueError(f"Unsupported swap model: {model_name}")
        model_path = config["path"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Swap model missing: {model_path}. See README.md for model setup."
            )
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.session = ort.InferenceSession(str(model_path), providers=self.providers)
            if config.get("type") == "reswapper":
                self.swapper = INSwapper(model_file=str(model_path), session=self.session)
            else:
                try:
                    self.swapper = get_model(str(model_path), providers=self.providers)
                except Exception:
                    self.swapper = INSwapper(model_file=str(model_path), session=self.session)
        self.model_name = model_name
        self.current_config = config
        self.logger.info("Loaded swap model: %s", model_name)

    def switch_model(self, model_name: str) -> None:
        if model_name == self.model_name and self.session is not None and self.swapper is not None:
            return
        self.unload()
        self._load_model(model_name)

    def swap_face(
        self,
        source_embedding: np.ndarray,
        target_image_bgr: np.ndarray,
        target_face: Any,
        swap_strength: float = 1.0,
        preserve_original_eyes: bool = False,
        static_expression_processor: Any | None = None,
    ) -> np.ndarray:
        model_type = self.current_config.get("type", "inswapper")
        if model_type == "ghost":
            raise RuntimeError(
                "ghost_1_256 / ghost_2_256 are not compatible with the current InsightFace swap backend yet."
            )
        if model_type == "uniface":
            raise RuntimeError(
                "uniface_256 is not compatible with the current InsightFace swap backend yet."
            )
        return self._swap_inswapper(
            source_embedding,
            target_image_bgr,
            target_face,
            swap_strength,
            preserve_original_eyes,
            static_expression_processor,
        )

    def _swap_inswapper(
        self,
        source_embedding: np.ndarray,
        target_image_bgr: np.ndarray,
        target_face: Any,
        swap_strength: float = 1.0,
        preserve_original_eyes: bool = False,
        static_expression_processor: Any | None = None,
    ) -> np.ndarray:
        pre_upscale = self.PRE_UPSCALE_ENABLED
        upscale_factor = self.PRE_UPSCALE_FACTOR if self.PRE_UPSCALE_ENABLED else 1

        def normal_resolution_swap() -> np.ndarray:
            if static_expression_processor is None:
                return self._run_swap(
                    source_embedding,
                    target_image_bgr,
                    target_face,
                    swap_strength,
                    preserve_original_eyes,
                )
            return self._run_swap(
                source_embedding,
                target_image_bgr,
                target_face,
                swap_strength,
                preserve_original_eyes,
                static_expression_processor,
            )

        if not pre_upscale or upscale_factor <= 1:
            return normal_resolution_swap()

        h_orig, w_orig = target_image_bgr.shape[:2]
        bbox = np.asarray(getattr(target_face, "bbox", [0, 0, 0, 0]), dtype=np.int32)
        x1, y1, x2, y2 = [int(v) for v in bbox.tolist()]
        pad_x = int((x2 - x1) * 0.3)
        pad_y = int((y2 - y1) * 0.3)
        x1p = max(0, x1 - pad_x)
        y1p = max(0, y1 - pad_y)
        x2p = min(w_orig, x2 + pad_x)
        y2p = min(h_orig, y2 + pad_y)
        crop_w = x2p - x1p
        crop_h = y2p - y1p
        if crop_w <= 0 or crop_h <= 0:
            return normal_resolution_swap()

        try:
            upscaled_frame = cv2.resize(
                target_image_bgr,
                (w_orig * upscale_factor, h_orig * upscale_factor),
                interpolation=cv2.INTER_LANCZOS4,
            )
            scaled_face = self._scale_face(target_face, float(upscale_factor))
            if static_expression_processor is None:
                swapped_upscaled = self._run_swap(
                    source_embedding,
                    upscaled_frame,
                    scaled_face,
                    swap_strength,
                    preserve_original_eyes,
                )
            else:
                swapped_upscaled = self._run_swap(
                    source_embedding,
                    upscaled_frame,
                    scaled_face,
                    swap_strength,
                    preserve_original_eyes,
                    static_expression_processor,
                )
            if swapped_upscaled is None:
                self.logger.warning("Pre-upscale swap returned no image, falling back to normal resolution")
                return normal_resolution_swap()
            return cv2.resize(
                swapped_upscaled,
                (w_orig, h_orig),
                interpolation=cv2.INTER_AREA,
            )
        except Exception as exc:  # noqa: BLE001
            if "memory" in str(exc).lower() or "cuda" in str(exc).lower():
                self.logger.warning("Pre-upscale OOM, falling back to normal resolution: %s", exc)
            else:
                self.logger.warning("Pre-upscale swap failed, falling back to normal resolution: %s", exc)
            return normal_resolution_swap()

    def swap_video_frame(
        self,
        source_embedding: np.ndarray,
        frame_bgr: np.ndarray,
        analyzer,
        target_face_indexes: list = [0],
        swap_all: bool = False,
        swap_strength: float = 1.0,
        gender_filter: str = "all",
        preserve_original_eyes: bool = False,
        static_expression_processor: Any | None = None,
    ) -> tuple[np.ndarray, int]:
        self.last_swapped_faces = []
        faces = analyzer.get_faces(frame_bgr)
        if not faces:
            return frame_bgr.copy(), 0

        faces_to_swap: list[Any] = []
        if swap_all:
            faces_to_swap = faces
        else:
            for index in target_face_indexes or [0]:
                if isinstance(index, int) and 0 <= index < len(faces):
                    faces_to_swap.append(faces[index])

        if gender_filter != "all":
            faces_to_swap = [face for face in faces_to_swap if self._gender_matches(face, gender_filter)]

        if not faces_to_swap:
            return frame_bgr.copy(), 0

        result = frame_bgr.copy()
        swapped_count = 0
        for face in faces_to_swap:
            try:
                swapped = self.swap_face(
                    source_embedding=source_embedding,
                    target_image_bgr=result,
                    target_face=face,
                    swap_strength=swap_strength,
                    preserve_original_eyes=preserve_original_eyes,
                    static_expression_processor=static_expression_processor,
                )
                if swapped is not None and swapped.shape == result.shape:
                    result = swapped
                    swapped_count += 1
                    self.last_swapped_faces.append(face)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("swap_face failed: %s", exc)

        return result, swapped_count

    def swap_frame_multi(
        self,
        frame_bgr: np.ndarray,
        tracker,
        analyzer,
        swap_strength: float = 1.0,
        preserve_original_eyes: bool = False,
        static_expression_processor: Any | None = None,
    ) -> tuple[np.ndarray, dict]:
        self.last_swapped_faces = []
        stats = {
            "faces_detected": 0,
            "faces_swapped": 0,
            "faces_skipped": 0,
            "faces_unmatched": 0,
            "matches": [],
            "matched_faces": [],
        }

        faces = analyzer.get_faces(frame_bgr)
        stats["faces_detected"] = len(faces)
        if not faces:
            return frame_bgr.copy(), stats

        matched_pairs = tracker.match_frame(frame_bgr, analyzer)
        result = frame_bgr.copy()

        for face_index, (face, assignment) in enumerate(matched_pairs):
            if assignment is None:
                stats["faces_unmatched"] += 1
                continue
            if assignment.action == "skip":
                stats["faces_skipped"] += 1
                continue

            if assignment.action == "swap_model":
                source_embedding = getattr(assignment, "face_model_embedding", None)
            elif assignment.action == "swap_photo":
                source_embedding = getattr(assignment, "source_photo_embedding", None)
            else:
                source_embedding = None

            if source_embedding is None:
                stats["faces_skipped"] += 1
                continue

            try:
                swapped = self.swap_face(
                    source_embedding=source_embedding,
                    target_image_bgr=result,
                    target_face=face,
                    swap_strength=swap_strength,
                    preserve_original_eyes=preserve_original_eyes,
                    static_expression_processor=static_expression_processor,
                )
                if swapped is not None and swapped.shape == result.shape:
                    result = swapped
                    stats["faces_swapped"] += 1
                    stats["matched_faces"].append(face)
                    self.last_swapped_faces.append(face)
                    similarity = tracker.last_similarity_scores.get(face_index, 0.0)
                    stats["matches"].append((assignment.label, float(similarity)))
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("Swap failed for assignment %s: %s", getattr(assignment, "slot_id", "?"), exc)
                stats["faces_skipped"] += 1

        return result, stats

    def apply_texture_bank_to_face(
        self,
        frame_bgr: np.ndarray,
        target_face: Any,
        texture_bank: np.ndarray | None,
        strength: float = 0.35,
    ) -> np.ndarray:
        if texture_bank is None or strength <= 0.0:
            return frame_bgr
        bank = np.asarray(texture_bank, dtype=np.uint8)
        if bank.ndim != 4 or bank.shape[0] == 0:
            return frame_bgr

        bounds = self._face_crop_bounds(target_face, frame_bgr.shape[:2], pad_ratio=0.22)
        if bounds is None:
            return frame_bgr
        x1, y1, x2, y2 = bounds
        face_crop = frame_bgr[y1:y2, x1:x2].copy()
        if face_crop.size == 0:
            return frame_bgr

        texture_ref = self._select_texture_reference(bank, face_crop.shape[1], face_crop.shape[0])
        if texture_ref is None:
            return frame_bgr
        texture_ref = cv2.resize(texture_ref, (face_crop.shape[1], face_crop.shape[0]), interpolation=cv2.INTER_LANCZOS4)

        local_face = self._localize_face(target_face, x1, y1)
        mask = self._build_face_mask(local_face, face_crop.shape[:2])
        if mask.shape[:2] != face_crop.shape[:2]:
            mask = cv2.resize(mask, (face_crop.shape[1], face_crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        # Keep ONNX face analysis/swap inference on CUDA, but avoid sharing the
        # limited VRAM pool with PyTorch's variable-size texture cache.
        if torch.cuda.is_available() and self.CUDA_TEXTURE_TRANSFER_ENABLED:
            blended_crop = self._apply_texture_bank_cuda(face_crop, texture_ref, mask, float(strength))
        else:
            crop_float = face_crop.astype(np.float32)
            ref_float = self._match_reference_statistics(texture_ref.astype(np.float32), crop_float)
            fine_detail = ref_float - cv2.GaussianBlur(ref_float, (0, 0), sigmaX=1.4)
            coarse_detail = ref_float - cv2.GaussianBlur(ref_float, (0, 0), sigmaX=3.2)
            detail = (fine_detail * 0.7) + (coarse_detail * 0.3)
            enhanced = np.clip(crop_float + (detail * float(strength)), 0, 255).astype(np.uint8)
            blended_crop = blend_images(face_crop, enhanced, mask, 1.0)
        result = frame_bgr.copy()
        result[y1:y2, x1:x2] = blended_crop
        return result

    def unload(self) -> None:
        if hasattr(self, "session"):
            del self.session
            self.session = None
        if hasattr(self, "swapper"):
            del self.swapper
            self.swapper = None
        release_cuda()

    @staticmethod
    def _face_crop_bounds(face: Any, image_shape: tuple[int, int], pad_ratio: float = 0.2) -> tuple[int, int, int, int] | None:
        height, width = image_shape
        if getattr(face, "bbox", None) is None:
            return None
        x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
        pad_x = int((x2 - x1) * pad_ratio)
        pad_y = int((y2 - y1) * pad_ratio)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _texture_score(crop_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_32F).var() + (gray.std() * 0.5))

    def _select_texture_reference(self, texture_bank: np.ndarray, target_width: int, target_height: int) -> np.ndarray | None:
        best_score = -1.0
        best_crop: np.ndarray | None = None
        target_ratio = target_width / max(target_height, 1)
        for crop in texture_bank:
            crop_ratio = crop.shape[1] / max(crop.shape[0], 1)
            ratio_penalty = abs(crop_ratio - target_ratio) * 10.0
            score = self._texture_score(crop) - ratio_penalty
            if score > best_score:
                best_score = score
                best_crop = crop
        return None if best_crop is None else np.asarray(best_crop, dtype=np.uint8)

    @staticmethod
    def _match_reference_statistics(reference_bgr: np.ndarray, target_bgr: np.ndarray) -> np.ndarray:
        result = reference_bgr.copy().astype(np.float32)
        for channel in range(3):
            ref = reference_bgr[:, :, channel]
            tgt = target_bgr[:, :, channel]
            ref_mean, ref_std = float(ref.mean()), float(ref.std() + 1e-6)
            tgt_mean, tgt_std = float(tgt.mean()), float(tgt.std() + 1e-6)
            result[:, :, channel] = ((ref - ref_mean) * (tgt_std / ref_std)) + tgt_mean
        return np.clip(result, 0, 255).astype(np.float32)

    @staticmethod
    def _localize_face(face: Any, offset_x: int, offset_y: int) -> Any:
        localized = SimpleNamespace()
        if getattr(face, "bbox", None) is not None:
            bbox = np.asarray(face.bbox, dtype=np.float32).copy()
            bbox[[0, 2]] -= float(offset_x)
            bbox[[1, 3]] -= float(offset_y)
            localized.bbox = bbox
        if getattr(face, "kps", None) is not None:
            kps = np.asarray(face.kps, dtype=np.float32).copy()
            kps[:, 0] -= float(offset_x)
            kps[:, 1] -= float(offset_y)
            localized.kps = kps
        return localized

    @staticmethod
    def restore_frame_occlusions(
        original_bgr: np.ndarray,
        processed_bgr: np.ndarray,
        analyzer: FaceAnalyzer,
        target_face_indexes: list[int] | None = None,
        swap_all: bool = False,
        gender_filter: str = "all",
    ) -> np.ndarray:
        faces = analyzer.get_faces(original_bgr)
        if not faces:
            return processed_bgr
        if swap_all:
            selected_faces = faces
        else:
            selected_faces = []
            for index in target_face_indexes or [0]:
                if 0 <= index < len(faces):
                    selected_faces.append(faces[index])
        result = processed_bgr.copy()
        for face in selected_faces:
            if not FaceSwapper._gender_matches(face, gender_filter):
                continue
            result = FaceSwapper._restore_occlusions(original_bgr, result, face)
        return result

    @staticmethod
    def restore_frame_occlusions_for_faces(
        original_bgr: np.ndarray,
        processed_bgr: np.ndarray,
        faces: list[Any],
    ) -> np.ndarray:
        result = processed_bgr.copy()
        for face in faces:
            result = FaceSwapper._restore_occlusions(original_bgr, result, face)
        return result

    @staticmethod
    def restore_frame_eyes(
        original_bgr: np.ndarray,
        processed_bgr: np.ndarray,
        analyzer: FaceAnalyzer,
        target_face_indexes: list[int] | None = None,
        swap_all: bool = False,
        gender_filter: str = "all",
    ) -> np.ndarray:
        faces = analyzer.get_faces(original_bgr)
        if not faces:
            return processed_bgr
        if swap_all:
            selected_faces = faces
        else:
            selected_faces = []
            for index in target_face_indexes or [0]:
                if 0 <= index < len(faces):
                    selected_faces.append(faces[index])
        result = processed_bgr.copy()
        for face in selected_faces:
            if not FaceSwapper._gender_matches(face, gender_filter):
                continue
            result = FaceSwapper._restore_original_eyes(original_bgr, result, face)
        return result

    @staticmethod
    def restore_frame_eyes_for_faces(
        original_bgr: np.ndarray,
        processed_bgr: np.ndarray,
        faces: list[Any],
    ) -> np.ndarray:
        result = processed_bgr.copy()
        for face in faces:
            result = FaceSwapper._restore_original_eyes(original_bgr, result, face)
        return result

    @staticmethod
    def retarget_eye_motion_frame(
        original_bgr: np.ndarray,
        processed_bgr: np.ndarray,
        analyzer: FaceAnalyzer,
        target_face_indexes: list[int] | None = None,
        swap_all: bool = False,
        gender_filter: str = "all",
        strength: float = 0.85,
    ) -> np.ndarray:
        faces = analyzer.get_faces(original_bgr)
        if not faces:
            return processed_bgr
        if swap_all:
            selected_faces = faces
        else:
            selected_faces = []
            for index in target_face_indexes or [0]:
                if 0 <= index < len(faces):
                    selected_faces.append(faces[index])
        result = processed_bgr.copy()
        for face in selected_faces:
            if not FaceSwapper._gender_matches(face, gender_filter):
                continue
            result = FaceSwapper._retarget_eye_motion(original_bgr, result, face, strength=strength)
        return result

    @staticmethod
    def retarget_eye_motion_for_faces(
        original_bgr: np.ndarray,
        processed_bgr: np.ndarray,
        faces: list[Any],
        strength: float = 0.85,
    ) -> np.ndarray:
        result = processed_bgr.copy()
        for face in faces:
            result = FaceSwapper._retarget_eye_motion(original_bgr, result, face, strength=strength)
        return result

    @staticmethod
    def _embedding_to_face(embedding: np.ndarray) -> Any:
        normed_embedding = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(normed_embedding)
        if norm != 0:
            normed_embedding = normed_embedding / norm
        return SimpleNamespace(embedding=normed_embedding, normed_embedding=normed_embedding)

    def _scale_face(self, face: Any, scale_factor: float) -> Any:
        scaled_data: dict[str, Any] = {}
        for key, value in dict(face).items():
            if isinstance(value, np.ndarray):
                scaled_data[key] = value.copy()
            else:
                scaled_data[key] = value
        scaled = face.__class__(scaled_data)
        if hasattr(face, "bbox") and getattr(face, "bbox", None) is not None:
            scaled.bbox = np.asarray(face.bbox, dtype=np.float32) * scale_factor
        if hasattr(face, "kps") and getattr(face, "kps", None) is not None:
            scaled.kps = np.asarray(face.kps, dtype=np.float32) * scale_factor
        if hasattr(face, "landmark_2d_106") and getattr(face, "landmark_2d_106", None) is not None:
            scaled.landmark_2d_106 = np.asarray(face.landmark_2d_106, dtype=np.float32) * scale_factor
        if hasattr(face, "landmark_3d_68") and getattr(face, "landmark_3d_68", None) is not None:
            landmark_3d = np.asarray(face.landmark_3d_68, dtype=np.float32).copy()
            landmark_3d[:, :2] *= scale_factor
            scaled.landmark_3d_68 = landmark_3d
        return scaled

    def _run_swap(
        self,
        source_embedding: np.ndarray,
        target_image_bgr: np.ndarray,
        target_face: Any,
        swap_strength: float,
        preserve_original_eyes: bool,
        static_expression_processor: Any | None = None,
    ) -> np.ndarray:
        if self.swapper is None:
            raise RuntimeError("Swap model is not loaded.")
        source_face = self._embedding_to_face(source_embedding)
        model_input = target_image_bgr.copy()
        conditioned = None
        if static_expression_processor is not None:
            conditioned = static_expression_processor.condition_aligned_crop(
                model_input,
                target_face,
                image_size=int(self.swapper.input_size[0]),
            )
        if conditioned is not None and conditioned.aligned_crop_bgr is not None:
            swapped_crop = self._infer_aligned_inswapper_crop(
                conditioned.aligned_crop_bgr,
                source_face,
            )
            affine_matrix = conditioned.affine_matrix
        else:
            swapped_crop, affine_matrix = self.swapper.get(
                model_input, target_face, source_face, paste_back=False
            )
        swapped = self._paste_back_inswapper_exact(model_input, swapped_crop, affine_matrix)
        if preserve_original_eyes:
            swapped = self._restore_original_eyes(target_image_bgr, swapped, target_face)
        if swap_strength >= 0.999:
            return swapped
        mask = self._build_face_mask(target_face, target_image_bgr.shape[:2])
        return blend_images(target_image_bgr, swapped, mask, swap_strength)

    def _infer_aligned_inswapper_crop(
        self,
        aligned_crop_bgr: np.ndarray,
        source_face: Any,
    ) -> np.ndarray:
        if self.swapper is None:
            raise RuntimeError("Swap model is not loaded.")
        blob = cv2.dnn.blobFromImage(
            aligned_crop_bgr,
            1.0 / float(self.swapper.input_std),
            tuple(self.swapper.input_size),
            (self.swapper.input_mean,) * 3,
            swapRB=True,
        )
        latent = np.asarray(source_face.normed_embedding, dtype=np.float32).reshape((1, -1))
        latent = np.dot(latent, self.swapper.emap)
        latent_norm = float(np.linalg.norm(latent))
        if latent_norm <= 0.0:
            raise ValueError("Static Expression received an invalid source embedding.")
        latent /= latent_norm
        prediction = self.swapper.session.run(
            self.swapper.output_names,
            {
                self.swapper.input_names[0]: blob,
                self.swapper.input_names[1]: latent,
            },
        )[0]
        image_rgb = prediction.transpose((0, 2, 3, 1))[0]
        return np.clip(255.0 * image_rgb, 0.0, 255.0).astype(np.uint8)[:, :, ::-1]

    @staticmethod
    def _paste_back_inswapper_exact(
        target_bgr: np.ndarray,
        swapped_crop_bgr: np.ndarray,
        affine_matrix: np.ndarray,
    ) -> np.ndarray:
        """Match InsightFace paste-back while limiting mask math to its supported ROI."""
        height, width = target_bgr.shape[:2]
        inverse = cv2.invertAffineTransform(affine_matrix)
        mask_source = np.full(swapped_crop_bgr.shape[:2], 255, dtype=np.float32)
        full_mask = cv2.warpAffine(mask_source, inverse, (width, height), borderValue=0.0)
        full_mask[full_mask > 20] = 255

        core_mask = cv2.compare(full_mask, 255.0, cv2.CMP_EQ)
        _, _, core_width, core_height = cv2.boundingRect(core_mask)
        if core_width <= 0 or core_height <= 0:
            raise ValueError("empty affine core mask")
        mask_size = int(np.sqrt((core_height - 1) * (core_width - 1)))
        nonzero_mask = cv2.compare(full_mask, 0.0, cv2.CMP_NE)
        _, nonzero_y, _, nonzero_height = cv2.boundingRect(nonzero_mask)
        if nonzero_height <= 0:
            raise ValueError("empty affine mask")
        blur_radius = max(mask_size // 20, 5)
        erosion_size = max(mask_size // 10, 10)
        erosion_radius = erosion_size // 2 + 1
        padding = erosion_radius + 2 * blur_radius + 4
        mask_y0 = max(0, nonzero_y - padding)
        mask_y1 = min(height, nonzero_y + nonzero_height + padding)

        mask = full_mask[mask_y0:mask_y1, :]
        erosion_kernel = np.ones((erosion_size, erosion_size), dtype=np.uint8)
        mask = cv2.erode(mask, erosion_kernel, iterations=1)
        blur_size = 2 * blur_radius + 1
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

        x0, local_y0, roi_width, roi_height = cv2.boundingRect((mask > 0).astype(np.uint8))
        x1 = x0 + roi_width
        local_y1 = local_y0 + roi_height
        y0 = mask_y0 + local_y0
        y1 = mask_y0 + local_y1

        warped_face = cv2.warpAffine(
            swapped_crop_bgr,
            inverse,
            (width, height),
            borderValue=0.0,
        )[y0:y1, x0:x1]
        alpha = (mask[local_y0:local_y1, x0:x1] / 255.0).reshape(roi_height, roi_width, 1)
        target_region = target_bgr[y0:y1, x0:x1]
        merged = alpha * warped_face + (1 - alpha) * target_region.astype(np.float32)
        result = target_bgr.copy()
        result[y0:y1, x0:x1] = merged.astype(np.uint8)
        return result

    @staticmethod
    def _gender_matches(face: Any, gender_filter: str) -> bool:
        value = gender_filter.lower().strip()
        if value == "all":
            return True
        gender = getattr(face, "gender", None)
        if gender is None:
            return False
        try:
            if value == "male":
                return int(gender) == 1
            if value == "female":
                return int(gender) == 0
        except (TypeError, ValueError):
            return False
        return True

    @staticmethod
    def _build_face_mask(face: Any, image_shape: tuple[int, int]) -> np.ndarray:
        height, width = image_shape
        mask = np.zeros((height, width), dtype=np.uint8)
        if getattr(face, "kps", None) is not None:
            hull = cv2.convexHull(np.asarray(face.kps, dtype=np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
        else:
            x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        return mask.astype(np.float32) / 255.0

    @staticmethod
    def _restore_original_eyes(original_bgr: np.ndarray, swapped_bgr: np.ndarray, face: Any) -> np.ndarray:
        if getattr(face, "kps", None) is None:
            return swapped_bgr
        kps = np.asarray(face.kps, dtype=np.float32)
        if kps.shape[0] < 2:
            return swapped_bgr

        left_eye = kps[0]
        right_eye = kps[1]
        eye_distance = float(np.linalg.norm(right_eye - left_eye))
        if eye_distance <= 1.0:
            return swapped_bgr

        mask = np.zeros(original_bgr.shape[:2], dtype=np.uint8)
        effective_radius = max(4, int(eye_distance * 0.18))
        landmark_106 = getattr(face, "landmark_2d_106", None)
        if landmark_106 is not None:
            landmarks = np.asarray(landmark_106, dtype=np.float32)
            for eye_center in (left_eye, right_eye):
                eye_points = FaceSwapper._collect_eye_points(landmarks, eye_center, eye_distance)
                if eye_points.shape[0] >= 6:
                    hull = cv2.convexHull(np.round(eye_points).astype(np.int32))
                    scaled_hull = FaceSwapper._scale_polygon(hull.reshape(-1, 2).astype(np.float32), 1.18)
                    effective_radius = max(
                        effective_radius,
                        int(
                            max(
                                scaled_hull[:, 0].max() - scaled_hull[:, 0].min(),
                                scaled_hull[:, 1].max() - scaled_hull[:, 1].min(),
                            )
                            * 0.5
                        ),
                    )
                    cv2.fillConvexPoly(mask, np.round(scaled_hull).astype(np.int32), 255)
                    brow_center = np.mean(scaled_hull, axis=0)
                    brow_lift = max(2, int(eye_distance * 0.10))
                    brow_hull = scaled_hull.copy()
                    brow_hull[:, 1] = np.minimum(brow_hull[:, 1], brow_center[1]) - brow_lift
                    cv2.fillConvexPoly(mask, np.round(FaceSwapper._scale_polygon(brow_hull, 1.05)).astype(np.int32), 255)
                else:
                    eye_radius = max(4, int(eye_distance * 0.28))
                    effective_radius = max(effective_radius, eye_radius)
                    cv2.circle(mask, tuple(np.round(eye_center).astype(np.int32)), eye_radius, 255, -1)
        else:
            eye_radius = max(4, int(eye_distance * 0.28))
            effective_radius = max(effective_radius, eye_radius)
            cv2.circle(mask, tuple(np.round(left_eye).astype(np.int32)), eye_radius, 255, -1)
            cv2.circle(mask, tuple(np.round(right_eye).astype(np.int32)), eye_radius, 255, -1)

        blur_size = max(3, int(effective_radius * 0.22))
        if blur_size % 2 == 0:
            blur_size += 1
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0).astype(np.float32) / 255.0
        x, y, width, height = cv2.boundingRect((mask > 0).astype(np.uint8))
        if width <= 0 or height <= 0:
            return swapped_bgr
        result = swapped_bgr.copy()
        region = np.s_[y : y + height, x : x + width]
        result[region] = blend_images(
            swapped_bgr[region],
            original_bgr[region],
            mask[region],
            1.0,
        )
        return result

    @staticmethod
    def _retarget_eye_motion(original_bgr: np.ndarray, swapped_bgr: np.ndarray, face: Any, strength: float = 0.85) -> np.ndarray:
        if strength <= 0.0 or getattr(face, "kps", None) is None:
            return swapped_bgr
        eye_mask = FaceSwapper._build_eye_mask(face, original_bgr.shape[:2], scale=1.12, include_brow=False)
        if eye_mask is None:
            return swapped_bgr
        mask_u8 = np.clip(eye_mask * 255.0, 0, 255).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask_u8)
        if w <= 2 or h <= 2:
            return swapped_bgr

        orig_crop = original_bgr[y : y + h, x : x + w].copy()
        swap_crop = swapped_bgr[y : y + h, x : x + w].copy()
        local_mask = eye_mask[y : y + h, x : x + w]
        if orig_crop.size == 0 or swap_crop.size == 0:
            return swapped_bgr

        # Retargeting must preserve the destination pixels that contain gaze,
        # eyelid and blink motion. Per-frame crop-statistics matching changed
        # their luminance whenever the detected crop moved by a pixel, and the
        # second pupil composite amplified that instability into visible flicker.
        blend_mask = local_mask * float(np.clip(strength, 0.0, 1.0))
        blend_mask[local_mask >= 0.999] = 1.0
        blended_crop = blend_images(
            swap_crop,
            orig_crop,
            blend_mask,
            1.0,
        )

        result = swapped_bgr.copy()
        result[y : y + h, x : x + w] = blended_crop
        return result

    @staticmethod
    def _apply_texture_bank_cuda(face_crop: np.ndarray, texture_ref: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
        crop_t = FaceSwapper._np_bgr_to_torch(face_crop)
        ref_t = FaceSwapper._np_bgr_to_torch(texture_ref)
        mask_t = FaceSwapper._np_mask_to_torch(mask)
        ref_t = FaceSwapper._torch_match_reference_statistics(ref_t, crop_t)
        fine_detail = ref_t - FaceSwapper._torch_blur(ref_t, kernel_size=5)
        coarse_detail = ref_t - FaceSwapper._torch_blur(ref_t, kernel_size=11)
        detail = (fine_detail * 0.7) + (coarse_detail * 0.3)
        enhanced = torch.clamp(crop_t + (detail * float(strength)), 0.0, 1.0)
        blended = (enhanced * mask_t) + (crop_t * (1.0 - mask_t))
        return FaceSwapper._torch_to_np_bgr(blended)

    @staticmethod
    def _retarget_eye_motion_cuda(
        orig_crop: np.ndarray,
        swap_crop: np.ndarray,
        local_mask: np.ndarray,
        strength: float,
    ) -> np.ndarray:
        orig_t = FaceSwapper._np_bgr_to_torch(orig_crop)
        swap_t = FaceSwapper._np_bgr_to_torch(swap_crop)
        mask_t = FaceSwapper._np_mask_to_torch(local_mask) * float(strength)
        matched = FaceSwapper._torch_match_reference_statistics(orig_t, swap_t)
        blended = (matched * mask_t) + (swap_t * (1.0 - mask_t))
        return FaceSwapper._torch_to_np_bgr(blended)

    @staticmethod
    def _np_bgr_to_torch(image_bgr: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image_bgr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(device="cuda", non_blocking=True)

    @staticmethod
    def _np_mask_to_torch(mask: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        return tensor.to(device="cuda", non_blocking=True)

    @staticmethod
    def _torch_to_np_bgr(tensor: torch.Tensor) -> np.ndarray:
        array = tensor.detach().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).mul(255.0).byte().cpu().numpy()
        return np.ascontiguousarray(array)

    @staticmethod
    def _torch_match_reference_statistics(reference_t: torch.Tensor, target_t: torch.Tensor) -> torch.Tensor:
        ref_mean = reference_t.mean(dim=(2, 3), keepdim=True)
        ref_std = reference_t.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        tgt_mean = target_t.mean(dim=(2, 3), keepdim=True)
        tgt_std = target_t.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        matched = ((reference_t - ref_mean) * (tgt_std / ref_std)) + tgt_mean
        return matched.clamp(0.0, 1.0)

    @staticmethod
    def _torch_blur(tensor: torch.Tensor, kernel_size: int) -> torch.Tensor:
        if kernel_size <= 1:
            return tensor
        pad = kernel_size // 2
        channels = tensor.shape[1]
        weight = torch.ones((channels, 1, kernel_size, kernel_size), device=tensor.device, dtype=tensor.dtype)
        weight = weight / float(kernel_size * kernel_size)
        padded = F.pad(tensor, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(padded, weight, groups=channels)

    @staticmethod
    def _build_eye_mask(face: Any, image_shape: tuple[int, int], scale: float = 1.0, include_brow: bool = False) -> np.ndarray | None:
        height, width = image_shape
        kps = getattr(face, "kps", None)
        if kps is None:
            return None
        kps = np.asarray(kps, dtype=np.float32)
        if kps.shape[0] < 2:
            return None
        left_eye, right_eye = kps[:2]
        eye_distance = float(np.linalg.norm(right_eye - left_eye))
        if eye_distance <= 1.0:
            return None
        mask = np.zeros((height, width), dtype=np.uint8)
        landmark_106 = getattr(face, "landmark_2d_106", None)
        if landmark_106 is not None:
            landmarks = np.asarray(landmark_106, dtype=np.float32)
            for eye_center in (left_eye, right_eye):
                points = FaceSwapper._collect_eye_points(landmarks, eye_center, eye_distance)
                if points.shape[0] >= 6:
                    hull = cv2.convexHull(np.round(points).astype(np.int32))
                    scaled_hull = FaceSwapper._scale_polygon(hull.reshape(-1, 2).astype(np.float32), scale)
                    cv2.fillConvexPoly(mask, np.round(scaled_hull).astype(np.int32), 255)
                    if include_brow:
                        brow_center = np.mean(scaled_hull, axis=0)
                        brow_lift = max(2, int(eye_distance * 0.10))
                        brow_hull = scaled_hull.copy()
                        brow_hull[:, 1] = np.minimum(brow_hull[:, 1], brow_center[1]) - brow_lift
                        cv2.fillConvexPoly(mask, np.round(FaceSwapper._scale_polygon(brow_hull, 1.03)).astype(np.int32), 255)
                else:
                    radius = max(4, int(eye_distance * 0.22 * scale))
                    cv2.circle(mask, tuple(np.round(eye_center).astype(np.int32)), radius, 255, -1)
        else:
            radius = max(4, int(eye_distance * 0.22 * scale))
            cv2.circle(mask, tuple(np.round(left_eye).astype(np.int32)), radius, 255, -1)
            cv2.circle(mask, tuple(np.round(right_eye).astype(np.int32)), radius, 255, -1)

        blur_size = max(3, int(eye_distance * 0.18))
        if blur_size % 2 == 0:
            blur_size += 1
        return cv2.GaussianBlur(mask, (blur_size, blur_size), 0).astype(np.float32) / 255.0

    @staticmethod
    def _build_pupil_mask(face: Any, image_shape: tuple[int, int], scale: float = 0.46) -> np.ndarray | None:
        height, width = image_shape
        kps = getattr(face, "kps", None)
        if kps is None:
            return None
        kps = np.asarray(kps, dtype=np.float32)
        if kps.shape[0] < 2:
            return None

        left_eye, right_eye = kps[:2]
        eye_distance = float(np.linalg.norm(right_eye - left_eye))
        if eye_distance <= 1.0:
            return None

        mask = np.zeros((height, width), dtype=np.uint8)
        landmark_106 = getattr(face, "landmark_2d_106", None)
        if landmark_106 is not None:
            landmarks = np.asarray(landmark_106, dtype=np.float32)
            for eye_center in (left_eye, right_eye):
                points = FaceSwapper._collect_eye_points(landmarks, eye_center, eye_distance)
                if points.shape[0] >= 6:
                    scaled_points = FaceSwapper._scale_polygon(points.astype(np.float32), scale)
                    hull = cv2.convexHull(np.round(scaled_points).astype(np.int32))
                    cv2.fillConvexPoly(mask, hull, 255)
                else:
                    radius = max(2, int(eye_distance * 0.075))
                    cv2.circle(mask, tuple(np.round(eye_center).astype(np.int32)), radius, 255, -1)
        else:
            radius = max(2, int(eye_distance * 0.075))
            cv2.circle(mask, tuple(np.round(left_eye).astype(np.int32)), radius, 255, -1)
            cv2.circle(mask, tuple(np.round(right_eye).astype(np.int32)), radius, 255, -1)

        blur_size = max(3, int(eye_distance * 0.08))
        if blur_size % 2 == 0:
            blur_size += 1
        return cv2.GaussianBlur(mask, (blur_size, blur_size), 0).astype(np.float32) / 255.0

    @staticmethod
    def _match_crop_statistics(source_bgr: np.ndarray, target_bgr: np.ndarray) -> np.ndarray:
        src_lab = cv2.cvtColor(source_bgr.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        tgt_lab = cv2.cvtColor(target_bgr.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        result_lab = src_lab.copy()
        for channel in range(3):
            src = src_lab[:, :, channel]
            tgt = tgt_lab[:, :, channel]
            src_mean, src_std = float(src.mean()), float(src.std() + 1e-6)
            tgt_mean, tgt_std = float(tgt.mean()), float(tgt.std() + 1e-6)
            result_lab[:, :, channel] = ((src - src_mean) * (tgt_std / src_std)) + tgt_mean
        return cv2.cvtColor(np.clip(result_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _restore_occlusions(original_bgr: np.ndarray, processed_bgr: np.ndarray, face: Any) -> np.ndarray:
        try:
            learned_mask = get_face_occluder().create_restore_mask(original_bgr, face)
            if learned_mask is not None:
                return blend_images(processed_bgr, original_bgr, learned_mask, 1.0)
        except Exception as exc:  # noqa: BLE001
            get_logger("FaceOccluder").warning("XSeg occlusion mask failed; using heuristic fallback: %s", exc)

        face_mask = FaceSwapper._build_face_area_mask(face, original_bgr.shape[:2])
        if face_mask is None:
            return processed_bgr
        x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
        face_width = max(1, x2 - x1)
        face_height = max(1, y2 - y1)
        face_area = float(face_width * face_height)
        diff = cv2.absdiff(original_bgr, processed_bgr)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        original_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(original_gray, 60, 140)
        edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
        candidate = np.where((diff_gray > 18) & (edges > 0) & (face_mask > 0), 255, 0).astype(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
        if candidate.max() == 0:
            return processed_bgr
        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return processed_bgr

        filtered = np.zeros_like(candidate)
        min_area = face_area * 0.02
        max_area = face_area * 0.22
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            cx, cy, cw, ch = cv2.boundingRect(contour)
            if cw < face_width * 0.12 or ch < face_height * 0.12:
                continue
            region = diff_gray[cy : cy + ch, cx : cx + cw]
            if region.size == 0 or float(region.mean()) < 20.0:
                continue
            cv2.drawContours(filtered, [contour], -1, 255, -1)

        if filtered.max() == 0:
            return processed_bgr

        total_area = float(np.count_nonzero(filtered))
        if total_area > face_area * 0.25:
            return processed_bgr

        mask = cv2.GaussianBlur(filtered, (15, 15), 0).astype(np.float32) / 255.0
        return blend_images(processed_bgr, original_bgr, mask, 1.0)

    @staticmethod
    def _collect_eye_points(landmarks: np.ndarray, eye_center: np.ndarray, eye_distance: float) -> np.ndarray:
        distances = np.linalg.norm(landmarks - eye_center[None, :], axis=1)
        radius = eye_distance * 0.38
        nearby = landmarks[distances <= radius]
        if nearby.shape[0] < 6:
            closest = np.argsort(distances)[:14]
            nearby = landmarks[closest]
        return nearby

    @staticmethod
    def _build_face_area_mask(face: Any, image_shape: tuple[int, int]) -> np.ndarray | None:
        height, width = image_shape
        mask = np.zeros((height, width), dtype=np.uint8)
        landmark_106 = getattr(face, "landmark_2d_106", None)
        if landmark_106 is not None:
            hull = cv2.convexHull(np.round(np.asarray(landmark_106, dtype=np.float32)).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
            return mask
        if getattr(face, "kps", None) is not None:
            hull = cv2.convexHull(np.round(np.asarray(face.kps, dtype=np.float32)).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
            return mask
        if getattr(face, "bbox", None) is not None:
            x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
            cv2.rectangle(mask, (max(0, x1), max(0, y1)), (min(width, x2), min(height, y2)), 255, -1)
            return mask
        return None

    @staticmethod
    def _scale_polygon(points: np.ndarray, scale: float) -> np.ndarray:
        center = points.mean(axis=0, keepdims=True)
        return center + (points - center) * scale
