from __future__ import annotations

import contextlib
import os

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch

from core.face_analyzer import FaceAnalyzer
from core.utils import BASE_DIR, FACERESTORE_DIR, blend_images, get_logger, image_read_bgr, image_write_bgr, release_cuda

CODEFORMER_VENDOR_DIR = BASE_DIR / "vendor" / "CodeFormer"
GPEN_VENDOR_DIR = BASE_DIR / "vendor" / "GPEN"
GPEN_WEIGHTS_DIR = GPEN_VENDOR_DIR / "weights"

try:
    import torchvision.transforms._functional_tensor as _tv_functional_tensor

    sys.modules.setdefault("torchvision.transforms.functional_tensor", _tv_functional_tensor)
except Exception:
    pass

warnings.filterwarnings(
    "ignore",
    message="You are using `torch.load` with `weights_only=False`",
    category=FutureWarning,
)


@contextlib.contextmanager
def _codeformer_vendor_path() -> Any:
    vendor_path = str(CODEFORMER_VENDOR_DIR)
    inserted = False
    if CODEFORMER_VENDOR_DIR.exists() and vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
        inserted = True
    try:
        yield
    finally:
        if inserted:
            with contextlib.suppress(ValueError):
                sys.path.remove(vendor_path)


def _purge_codeformer_vendor_modules() -> None:
    vendor_root = str(CODEFORMER_VENDOR_DIR).lower()
    for name, module in list(sys.modules.items()):
        if not (
            name == "basicsr"
            or name.startswith("basicsr.")
            or name == "facelib"
            or name.startswith("facelib.")
            or name == "codeformer"
            or name.startswith("codeformer.")
        ):
            continue
        module_file = getattr(module, "__file__", "")
        if module_file and str(module_file).lower().startswith(vendor_root):
            sys.modules.pop(name, None)


def _purge_non_vendor_basicsr_modules() -> None:
    vendor_root = str(CODEFORMER_VENDOR_DIR).lower()
    for name, module in list(sys.modules.items()):
        if not (
            name == "basicsr"
            or name.startswith("basicsr.")
            or name == "facelib"
            or name.startswith("facelib.")
            or name == "codeformer"
            or name.startswith("codeformer.")
        ):
            continue
        module_file = getattr(module, "__file__", "")
        if not module_file:
            continue
        if not str(module_file).lower().startswith(vendor_root):
            sys.modules.pop(name, None)


@contextlib.contextmanager
def _gpen_vendor_path() -> Any:
    vendor_path = str(GPEN_VENDOR_DIR)
    inserted = False
    if GPEN_VENDOR_DIR.exists() and vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
        inserted = True
    try:
        yield
    finally:
        if inserted:
            with contextlib.suppress(ValueError):
                sys.path.remove(vendor_path)


class FaceRestorer:
    def __init__(self, use_gpu: bool = True) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = "cuda" if self.use_gpu else "cpu"
        self.model: Any | None = None
        self.model_name: str | None = None
        self.analyzer: FaceAnalyzer | None = None

    def restore(
        self,
        image_bgr: np.ndarray,
        model_name: str = "codeformer",
        fidelity: float = 0.75,
        visibility: float = 1.0,
        only_on_swapped: bool = True,
        preserve_eye_regions: bool = False,
    ) -> np.ndarray:
        self._ensure_model(model_name)
        restored = self._restore_loaded(image_bgr, fidelity)
        if restored is image_bgr:
            return image_bgr
        if only_on_swapped:
            mask = self._build_face_mask(image_bgr, exclude_eyes=preserve_eye_regions)
        else:
            mask = np.ones(image_bgr.shape[:2], dtype=np.float32)
        return blend_images(image_bgr, restored, mask, visibility)

    def restore_batch(
        self,
        image_paths: list[str],
        output_paths: list[str],
        model_name: str,
        fidelity: float,
        visibility: float,
        preserve_eye_regions: bool = False,
        progress_callback=None,
    ) -> None:
        if len(image_paths) != len(output_paths):
            raise ValueError("image_paths and output_paths must be the same length")
        self._ensure_model(model_name)
        total = len(image_paths)
        for index, (input_path, output_path) in enumerate(zip(image_paths, output_paths)):
            image_bgr = image_read_bgr(input_path)
            restored = self.restore(
                image_bgr,
                model_name=model_name,
                fidelity=fidelity,
                visibility=visibility,
                preserve_eye_regions=preserve_eye_regions,
            )
            if restored is not image_bgr:
                image_write_bgr(output_path, restored)
            if progress_callback:
                progress_callback(index + 1, total)
        self.unload()

    def unload(self) -> None:
        if hasattr(self, "model"):
            self.model = None
        self.model_name = None
        _purge_codeformer_vendor_modules()
        release_cuda()

    def _ensure_model(self, model_name: str) -> None:
        normalized = model_name.lower().strip()
        if self.model is not None and self.model_name == normalized:
            return
        self.unload()
        if normalized == "gfpgan":
            _purge_codeformer_vendor_modules()
            from gfpgan import GFPGANer

            self.model = GFPGANer(
                model_path=str(FACERESTORE_DIR / "GFPGANv1.4.pth"),
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
                device=self.device,
            )
        elif normalized == "codeformer":
            network = self._load_codeformer_network(FACERESTORE_DIR / "codeformer-v0.1.0.pth")
            helper = self._build_restore_helper()
            self.model = {"network": network, "helper": helper}
        elif normalized == "gpen":
            self._ensure_gpen_weights()
            with _gpen_vendor_path():
                from face_enhancement import FaceEnhancement

                args = SimpleNamespace(
                    channel_multiplier=2,
                    narrow=1,
                    key=None,
                    sr_model="realesrnet",
                    sr_scale=2,
                    tile_size=0,
                    alpha=1.0,
                )
                self.model = FaceEnhancement(
                    args,
                    base_dir=str(GPEN_VENDOR_DIR),
                    in_size=512,
                    out_size=512,
                    model="GPEN-BFR-512",
                    use_sr=False,
                    device=self.device,
                )
        else:
            raise ValueError(f"Unsupported restoration model: {model_name}")
        self.model_name = normalized

    def _restore_loaded(self, image_bgr: np.ndarray, fidelity: float) -> np.ndarray:
        if self.model_name == "gfpgan":
            _, _, restored = self.model.enhance(image_bgr, has_aligned=False, only_center_face=False, paste_back=True)
            return restored
        if self.model_name == "codeformer":
            return self._run_codeformer(image_bgr, self.model["network"], self.model["helper"], fidelity)
        if self.model_name == "gpen":
            restored, _, _ = self.model.process(image_bgr, aligned=False)
            return restored
        raise RuntimeError("Restoration model is not loaded")

    def _ensure_gpen_weights(self) -> None:
        GPEN_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        required_files = {
            "RetinaFace-R50.pth": "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/RetinaFace-R50.pth",
            "ParseNet-latest.pth": "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/ParseNet-latest.pth",
            "GPEN-BFR-512.pth": "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/GPEN-BFR-512.pth",
            "realesrnet_x2.pth": "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/realesrnet_x2.pth",
        }
        for filename, url in required_files.items():
            destination = GPEN_WEIGHTS_DIR / filename
            if destination.exists():
                continue
            self.logger.info("Downloading GPEN weight: %s", filename)
            urlretrieve(url, destination)

    def _load_codeformer_network(self, model_path: Path) -> Any:
        network = None
        with _codeformer_vendor_path():
            _purge_non_vendor_basicsr_modules()
            try:
                from codeformer_pytorch import CodeFormer  # type: ignore

                network = CodeFormer()
            except Exception:
                try:
                    from codeformer.archs.codeformer_arch import CodeFormer  # type: ignore
                except Exception:
                    from basicsr.archs.codeformer_arch import CodeFormer  # type: ignore

                network = CodeFormer(
                    dim_embd=512,
                    codebook_size=1024,
                    n_head=8,
                    n_layers=9,
                    connect_list=["32", "64", "128", "256"],
                )
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=self.device)
        params = checkpoint.get("params_ema") or checkpoint.get("params") or checkpoint
        network.load_state_dict(params, strict=False)
        network.eval()
        _purge_codeformer_vendor_modules()
        return network.to(self.device)

    def _build_restore_helper(self) -> Any:
        with _codeformer_vendor_path():
            _purge_non_vendor_basicsr_modules()
            try:
                from facexlib.utils.face_restoration_helper import FaceRestoreHelper
            except Exception:
                from facelib.utils.face_restoration_helper import FaceRestoreHelper  # type: ignore

            return FaceRestoreHelper(
                upscale_factor=1,
                face_size=512,
                crop_ratio=(1, 1),
                det_model="retinaface_resnet50",
                save_ext="png",
                use_parse=True,
                device=self.device,
            )

    def _run_codeformer(self, image_bgr: np.ndarray, network: Any, helper: Any, fidelity: float) -> np.ndarray:
        with _codeformer_vendor_path():
            _purge_non_vendor_basicsr_modules()
            from basicsr.utils import img2tensor, tensor2img
            from torchvision.transforms.functional import normalize

            helper.clean_all()
            helper.read_image(image_bgr)
            num_faces = helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
            if num_faces == 0:
                return image_bgr
            helper.align_warp_face()

            for cropped_face in helper.cropped_faces:
                cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
                normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                cropped_face_t = cropped_face_t.unsqueeze(0).to(self.device)
                with torch.no_grad():
                    output = network(cropped_face_t, w=float(np.clip(fidelity, 0.0, 1.0)), adain=True)[0]
                restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1)).astype("uint8")
                helper.add_restored_face(restored_face)
            helper.get_inverse_affine(None)
            restored_image = helper.paste_faces_to_input_image()
            _purge_codeformer_vendor_modules()
            return restored_image if restored_image is not None else image_bgr

    def _build_face_mask(self, image_bgr: np.ndarray, exclude_eyes: bool = False) -> np.ndarray:
        if self.analyzer is None:
            self.analyzer = FaceAnalyzer(use_gpu=self.use_gpu)
        faces = self.analyzer.get_faces(image_bgr)
        mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        for face in faces:
            x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image_bgr.shape[1], x2)
            y2 = min(image_bgr.shape[0], y2)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            if exclude_eyes:
                self._cut_out_eye_regions(mask, face)
        return cv2.GaussianBlur(mask, (41, 41), 0).astype(np.float32) / 255.0

    @staticmethod
    def _cut_out_eye_regions(mask: np.ndarray, face: Any) -> None:
        landmark_106 = getattr(face, "landmark_2d_106", None)
        kps = getattr(face, "kps", None)
        if landmark_106 is not None and kps is not None:
            landmarks = np.asarray(landmark_106, dtype=np.float32)
            eye_centers = np.asarray(kps, dtype=np.float32)[:2]
            if eye_centers.shape[0] == 2:
                eye_distance = float(np.linalg.norm(eye_centers[1] - eye_centers[0]))
                if eye_distance > 1.0:
                    for eye_center in eye_centers:
                        points = FaceRestorer._collect_eye_points(landmarks, eye_center, eye_distance)
                        if points.shape[0] >= 6:
                            hull = cv2.convexHull(np.round(points).astype(np.int32))
                            scaled = FaceRestorer._scale_polygon(hull.reshape(-1, 2).astype(np.float32), 1.03)
                            cv2.fillConvexPoly(mask, np.round(scaled).astype(np.int32), 0)
                            continue
        if kps is not None:
            kps_arr = np.asarray(kps, dtype=np.float32)
            if kps_arr.shape[0] >= 2:
                eye_distance = float(np.linalg.norm(kps_arr[1] - kps_arr[0]))
                radius = max(4, int(eye_distance * 0.18))
                for eye_center in kps_arr[:2]:
                    cv2.circle(mask, tuple(np.round(eye_center).astype(np.int32)), radius, 0, -1)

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
    def _scale_polygon(points: np.ndarray, scale: float) -> np.ndarray:
        center = points.mean(axis=0, keepdims=True)
        return center + (points - center) * scale

    def restore_boundary_only(
        self,
        swapped_frame: np.ndarray,
        face: Any,
        analyzer: FaceAnalyzer,
        codeformer_fidelity: float = 0.75,
        boundary_width: float = 0.25,
        visibility: float = 1.0,
    ) -> np.ndarray:
        """
        Selective restoration — CodeFormer runs on full face but result
        is only blended in at the boundary region.
        Center of face keeps raw swap pixels (preserves wrinkles/texture).

        boundary_width: 0.1 = very thin border only
                        0.25 = outer 25% of face restored (recommended)
                        0.5 = half the face restored
                        1.0 = full face restored (same as normal restoration)
        """
        _ = analyzer  # kept for API symmetry; face bbox already provided

        try:
            self._ensure_model("codeformer")
            fully_restored = self._restore_loaded(swapped_frame, float(codeformer_fidelity))
        except Exception:
            return swapped_frame

        if fully_restored is None:
            return swapped_frame

        width_value = float(np.clip(boundary_width, 0.0, 1.0))
        if width_value >= 0.99:
            if visibility >= 0.999:
                return fully_restored
            return blend_images(swapped_frame, fully_restored, np.ones(swapped_frame.shape[:2], dtype=np.float32), float(visibility))

        if visibility < 0.999:
            fully_restored = blend_images(
                swapped_frame,
                fully_restored,
                np.ones(swapped_frame.shape[:2], dtype=np.float32),
                float(visibility),
            )

        h, w = swapped_frame.shape[:2]
        bbox = np.asarray(getattr(face, "bbox", [0, 0, 0, 0]), dtype=np.int32)
        x1, y1, x2, y2 = [int(v) for v in bbox.tolist()]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        face_w = x2 - x1
        face_h = y2 - y1
        if face_w <= 0 or face_h <= 0:
            return fully_restored

        mask = np.zeros((h, w), dtype=np.float32)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        outer_a = max(1, face_w // 2)
        outer_b = max(1, face_h // 2)

        inner_scale = max(0.0, 1.0 - width_value)
        inner_a = int(outer_a * inner_scale)
        inner_b = int(outer_b * inner_scale)

        cv2.ellipse(mask, (cx, cy), (outer_a, outer_b), 0, 0, 360, 1.0, -1)
        if inner_a > 0 and inner_b > 0:
            cv2.ellipse(mask, (cx, cy), (inner_a, inner_b), 0, 0, 360, 0.0, -1)

        blur_radius = max(face_w, face_h) // 8
        if blur_radius % 2 == 0:
            blur_radius += 1
        blur_radius = max(blur_radius, 21)
        mask = cv2.GaussianBlur(mask, (blur_radius, blur_radius), blur_radius // 3)
        mask = np.clip(mask, 0.0, 1.0)

        mask_3ch = mask[:, :, None]
        result = (
            fully_restored.astype(np.float32) * mask_3ch
            + swapped_frame.astype(np.float32) * (1.0 - mask_3ch)
        ).astype(np.uint8)
        return result

    def restore_with_texture_preservation(
        self,
        swapped_frame: np.ndarray,
        analyzer: FaceAnalyzer,
        codeformer_fidelity: float = 0.75,
        boundary_width: float = 0.25,
        visibility: float = 1.0,
    ) -> np.ndarray:
        """
        Wrapper that detects faces then calls restore_boundary_only().
        Returns swapped_frame unchanged if no face detected.
        """
        try:
            faces = analyzer.get_faces(swapped_frame)
            if not faces:
                return swapped_frame
            result = swapped_frame.copy()
            for face in faces:
                result = self.restore_boundary_only(
                    result,
                    face,
                    analyzer,
                    codeformer_fidelity=codeformer_fidelity,
                    boundary_width=boundary_width,
                    visibility=visibility,
                )
            return result
        except Exception as e:  # noqa: BLE001
            import logging

            logging.getLogger("faceforge").warning("restore_with_texture_preservation failed: %s", e)
            return swapped_frame

    def blend_with_texture_preservation(
        self,
        swapped_frame: np.ndarray,
        original_frame: np.ndarray,
        face: Any,
        blend_strength: float = 1.0,
    ) -> np.ndarray:
        """
        Blend swapped face onto original frame using MIXED_CLONE.

        MIXED_CLONE preserves whichever image has stronger texture/gradient
        at each pixel. Wrinkles, pores, age spots survive because the
        original frame's skin texture gradients are stronger than the
        smooth swap output in those regions.

        No CodeFormer. No AI. No smoothing. Just Poisson blending.
        """
        h, w = swapped_frame.shape[:2]
        try:
            strength = float(np.clip(blend_strength, 0.0, 1.0))

            # --- Build face mask from InsightFace landmarks ---
            hull_expanded: np.ndarray
            kps = getattr(face, "kps", None)
            if kps is not None:
                kps_arr = np.asarray(kps, dtype=np.int32)
                if kps_arr.ndim == 2 and kps_arr.shape[0] >= 3:
                    hull = cv2.convexHull(kps_arr)
                    center = kps_arr.mean(axis=0)
                    expanded_pts: list[list[int]] = []
                    for pt in hull[:, 0]:
                        direction = pt.astype(np.float32) - center.astype(np.float32)
                        expanded = pt.astype(np.float32) + direction * 0.4
                        expanded_pts.append([int(expanded[0]), int(expanded[1])])
                    hull_expanded = cv2.convexHull(np.asarray(expanded_pts, dtype=np.int32))
                else:
                    hull_expanded = None  # type: ignore[assignment]
            else:
                hull_expanded = None  # type: ignore[assignment]

            if hull_expanded is None:
                bbox = np.asarray(getattr(face, "bbox", [0, 0, 0, 0]), dtype=np.int32)
                x1, y1, x2, y2 = [int(v) for v in bbox.tolist()]
                pad_x = int((x2 - x1) * 0.1)
                pad_y = int((y2 - y1) * 0.1)
                hull_expanded = np.asarray(
                    [
                        [x1 - pad_x, y1 - pad_y],
                        [x2 + pad_x, y1 - pad_y],
                        [x2 + pad_x, y2 + pad_y],
                        [x1 - pad_x, y2 + pad_y],
                    ],
                    dtype=np.int32,
                )

            hull_expanded = np.asarray(hull_expanded, dtype=np.int32).reshape(-1, 2)
            hull_expanded[:, 0] = np.clip(hull_expanded[:, 0], 0, w - 1)
            hull_expanded[:, 1] = np.clip(hull_expanded[:, 1], 0, h - 1)

            # --- Create face mask ---
            face_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(face_mask, cv2.convexHull(hull_expanded), 255)

            face_mask = cv2.GaussianBlur(face_mask, (7, 7), 3)
            _, face_mask = cv2.threshold(face_mask, 127, 255, cv2.THRESH_BINARY)

            # --- Blend strength: mix swapped with original before clone ---
            if strength < 0.999:
                working = cv2.addWeighted(swapped_frame, strength, original_frame, 1.0 - strength, 0)
            else:
                working = swapped_frame.copy()

            # --- Find mask center for seamlessClone ---
            moms = cv2.moments(face_mask)
            if moms.get("m00", 0.0) == 0:
                return swapped_frame

            cx = int(moms["m10"] / moms["m00"])
            cy = int(moms["m01"] / moms["m00"])
            cx = int(np.clip(cx, 1, w - 2))
            cy = int(np.clip(cy, 1, h - 2))

            return cv2.seamlessClone(
                working,
                original_frame,
                face_mask,
                (cx, cy),
                cv2.MIXED_CLONE,
            )

        except Exception as e:  # noqa: BLE001
            import logging

            logging.getLogger("faceforge").warning(
                "blend_with_texture_preservation failed, returning swapped frame: %s",
                e,
            )
            return swapped_frame

    def blend_texture_preserve_multi(
        self,
        swapped_frame: np.ndarray,
        original_frame: np.ndarray,
        analyzer: FaceAnalyzer,
        blend_strength: float = 1.0,
    ) -> np.ndarray:
        """
        Wrapper: detects all faces then calls blend_with_texture_preservation
        for each one. Use this in the video processing loop.
        """
        try:
            faces = analyzer.get_faces(swapped_frame)
            if not faces:
                return swapped_frame

            result = swapped_frame.copy()
            for face in faces:
                result = self.blend_with_texture_preservation(
                    result,
                    original_frame,
                    face,
                    blend_strength=blend_strength,
                )
            return result
        except Exception as e:  # noqa: BLE001
            import logging

            logging.getLogger("faceforge").warning("blend_texture_preserve_multi failed: %s", e)
            return swapped_frame

    def match_histogram(
        self,
        source: np.ndarray,
        target: np.ndarray,
        strength: float = 1.0,
    ) -> np.ndarray:
        if source.shape != target.shape:
            target_resized = cv2.resize(target, (source.shape[1], source.shape[0]))
        else:
            target_resized = target

        src_lab = cv2.cvtColor(source.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        tgt_lab = cv2.cvtColor(target_resized.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)

        result_lab = src_lab.copy()
        blend_strength = float(np.clip(strength, 0.0, 1.0))

        for channel in range(3):
            src_mean = float(src_lab[:, :, channel].mean())
            src_std = float(src_lab[:, :, channel].std()) + 1e-6
            tgt_mean = float(tgt_lab[:, :, channel].mean())
            tgt_std = float(tgt_lab[:, :, channel].std()) + 1e-6
            matched = (src_lab[:, :, channel] - src_mean) * (tgt_std / src_std) + tgt_mean
            result_lab[:, :, channel] = (
                matched * blend_strength + src_lab[:, :, channel] * (1.0 - blend_strength)
            )

        result_lab = np.clip(result_lab, 0, 255).astype(np.uint8)
        return cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)

    def sharpen_texture(
        self,
        image: np.ndarray,
        strength: float = 0.5,
    ) -> np.ndarray:
        if strength < 0.01:
            return image
        blur = cv2.GaussianBlur(image, (0, 0), sigmaX=3)
        sharpened = cv2.addWeighted(image, 1.0 + float(strength), blur, -float(strength), 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def dfl_style_blend(
        self,
        swapped_frame: np.ndarray,
        original_frame: np.ndarray,
        face: Any,
        analyzer,
        colour_match_strength: float = 0.8,
        sharpen_strength: float = 0.3,
        blur_mask_edge: int = 7,
    ) -> np.ndarray:
        _ = analyzer
        h, w = swapped_frame.shape[:2]
        try:
            bbox = np.asarray(face.bbox, dtype=np.int32)
            x1, y1, x2, y2 = [int(v) for v in bbox.tolist()]
            pad_x = int((x2 - x1) * 0.2)
            pad_y = int((y2 - y1) * 0.2)
            x1e = max(0, x1 - pad_x)
            y1e = max(0, y1 - pad_y)
            x2e = min(w, x2 + pad_x)
            y2e = min(h, y2 + pad_y)
            if x2e <= x1e or y2e <= y1e:
                return swapped_frame

            swap_crop = swapped_frame[y1e:y2e, x1e:x2e].copy()
            orig_crop = original_frame[y1e:y2e, x1e:x2e].copy()
            if swap_crop.size == 0 or orig_crop.size == 0:
                return swapped_frame

            colour_matched = self.match_histogram(
                swap_crop,
                orig_crop,
                strength=float(colour_match_strength),
            )
            if sharpen_strength > 0.01:
                colour_matched = self.sharpen_texture(
                    colour_matched,
                    strength=float(sharpen_strength),
                )

            result = swapped_frame.copy()
            result[y1e:y2e, x1e:x2e] = colour_matched

            face_mask = np.zeros((h, w), dtype=np.uint8)
            if hasattr(face, "kps") and face.kps is not None:
                kps = np.asarray(face.kps, dtype=np.int32)
                center = kps.mean(axis=0)
                expanded_kps = []
                for pt in kps:
                    direction = pt - center
                    expanded_kps.append((pt + direction * 0.5).astype(np.int32))
                hull = cv2.convexHull(np.asarray(expanded_kps, dtype=np.int32))
                cv2.fillConvexPoly(face_mask, hull, 255)
            else:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.ellipse(face_mask, (cx, cy), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 255, -1)

            if blur_mask_edge > 0:
                kernel = blur_mask_edge if blur_mask_edge % 2 == 1 else blur_mask_edge + 1
                face_mask = cv2.GaussianBlur(face_mask, (kernel, kernel), kernel // 3)
                _, face_mask = cv2.threshold(face_mask, 127, 255, cv2.THRESH_BINARY)

            if not np.any(face_mask):
                return result

            # Keep the swapped identity inside the face area and only feather
            # back into the already-swapped frame. Blending against the
            # original frame weakens the identity transfer too much.
            mask_float = (face_mask.astype(np.float32) / 255.0)[..., None]
            blended = result.astype(np.float32) * mask_float + swapped_frame.astype(np.float32) * (1.0 - mask_float)
            return np.clip(blended, 0, 255).astype(np.uint8)
        except Exception as e:  # noqa: BLE001
            import logging

            logging.getLogger("faceforge").warning("dfl_style_blend failed: %s", e)
            return swapped_frame

    def dfl_blend_multi(
        self,
        swapped_frame: np.ndarray,
        original_frame: np.ndarray,
        analyzer,
        colour_match_strength: float = 0.8,
        sharpen_strength: float = 0.3,
    ) -> np.ndarray:
        try:
            faces = analyzer.get_faces(swapped_frame)
            if not faces:
                return swapped_frame

            result = swapped_frame.copy()
            for face in faces:
                result = self.dfl_style_blend(
                    result,
                    original_frame,
                    face,
                    analyzer,
                    colour_match_strength=colour_match_strength,
                    sharpen_strength=sharpen_strength,
                )
            return result
        except Exception as e:  # noqa: BLE001
            import logging

            logging.getLogger("faceforge").warning("dfl_blend_multi failed: %s", e)
            return swapped_frame
