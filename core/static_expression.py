from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from insightface.utils import face_align


class StaticExpressionReferenceError(ValueError):
    pass


@dataclass(frozen=True)
class StaticExpressionResult:
    aligned_crop_bgr: np.ndarray | None
    affine_matrix: np.ndarray | None
    fallback_reason: str | None = None
    anchor_rmse: float | None = None
    max_displacement: float | None = None
    conditioning_strength: float = 0.0


class StaticExpressionProcessor:
    """Condition an aligned target crop with reference non-rigid geometry."""

    # Eye corners and the nose are substantially more rigid than eyelids,
    # brows, lips, cheeks, or the jaw contour in the standard 68-point layout.
    _RIGID_ANCHORS = np.asarray(
        [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45],
        dtype=np.int32,
    )
    _BOUNDARY_RATIOS = np.asarray(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [1.0, 0.5],
            [1.0, 1.0],
            [0.5, 1.0],
            [0.0, 1.0],
            [0.0, 0.5],
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        reference_face: Any,
        *,
        reference_image_bgr: np.ndarray | None = None,
        reference_name: str = "reference",
    ) -> None:
        landmarks = self._validated_landmarks(reference_face)
        keypoints = np.asarray(getattr(reference_face, "kps", None), dtype=np.float32)
        if keypoints.shape != (5, 2) or not np.isfinite(keypoints).all():
            raise StaticExpressionReferenceError("The expression reference has invalid alignment keypoints.")

        self.reference_name = str(reference_name)
        self.reference_landmarks_3d = np.ascontiguousarray(landmarks.copy())
        self.reference_keypoints = np.ascontiguousarray(keypoints.copy())
        self.reference_pose = np.asarray(
            getattr(reference_face, "pose", np.zeros(3, dtype=np.float32)),
            dtype=np.float32,
        ).copy()
        self.reference_crop_bgr: np.ndarray | None = None
        self.reference_crop_landmarks: np.ndarray | None = None
        self.reference_triangles: tuple[tuple[int, int, int], ...] = ()
        if reference_image_bgr is not None:
            reference_crop, reference_matrix = face_align.norm_crop2(
                reference_image_bgr,
                self.reference_keypoints,
                128,
            )
            if reference_crop is None or reference_crop.shape != (128, 128, 3):
                raise StaticExpressionReferenceError("The expression reference could not be aligned.")
            self.reference_crop_bgr = np.ascontiguousarray(reference_crop)
            self.reference_crop_landmarks = self._transform_points(
                self.reference_landmarks_3d[:, :2],
                reference_matrix,
            )
            reference_points = np.vstack(
                (self.reference_crop_landmarks, self._boundary_points(128))
            ).astype(np.float32)
            self.reference_triangles = tuple(self._delaunay_triangles(reference_points, 128))
            if len(self.reference_triangles) < 60:
                raise StaticExpressionReferenceError(
                    "The expression reference does not provide stable warp geometry."
                )
        self.frames_attempted = 0
        self.frames_conditioned = 0
        self.frames_pose_blended = 0
        self.fallback_reasons: Counter[str] = Counter()
        self.last_fallback_reason: str | None = None
        self.last_conditioning_strength = 0.0

    @classmethod
    def from_image(
        cls,
        image_bgr: np.ndarray,
        analyzer: Any,
        *,
        face_index: int = 0,
        reference_name: str = "reference",
    ) -> "StaticExpressionProcessor":
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise StaticExpressionReferenceError("The expression reference image could not be read.")
        faces = analyzer.get_faces(image_bgr)
        if not faces:
            raise StaticExpressionReferenceError("No face was found in the expression reference image.")
        if face_index < 0 or face_index >= len(faces):
            raise StaticExpressionReferenceError(
                f"Expression reference face index {face_index} is outside the detected range."
            )
        return cls(
            faces[face_index],
            reference_image_bgr=image_bgr,
            reference_name=reference_name,
        )

    @classmethod
    def from_path(
        cls,
        image_path: str | Path,
        analyzer: Any,
        *,
        face_index: int = 0,
    ) -> "StaticExpressionProcessor":
        path = Path(image_path)
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise StaticExpressionReferenceError(f"Expression reference could not be read: {path}")
        return cls.from_image(
            image_bgr,
            analyzer,
            face_index=face_index,
            reference_name=path.name,
        )

    def condition_aligned_crop(
        self,
        frame_bgr: np.ndarray,
        target_face: Any,
        *,
        image_size: int = 128,
    ) -> StaticExpressionResult:
        self.frames_attempted += 1
        try:
            current_landmarks = self._validated_landmarks(target_face)
            current_keypoints = np.asarray(getattr(target_face, "kps", None), dtype=np.float32)
            if current_keypoints.shape != (5, 2) or not np.isfinite(current_keypoints).all():
                return self._fallback("invalid_target_keypoints")

            pose = np.asarray(getattr(target_face, "pose", np.zeros(3)), dtype=np.float32)
            pose_strength = 1.0
            if pose.size >= 2 and self.reference_pose.size >= 2:
                if not np.isfinite(pose[:2]).all() or not np.isfinite(self.reference_pose[:2]).all():
                    return self._fallback("invalid_pose")
                pose_difference = float(np.max(np.abs(pose[:2] - self.reference_pose[:2])))
                full_strength_limit = 22.0
                fallback_limit = 40.0
                if pose_difference >= fallback_limit:
                    return self._fallback("pose_difference_unsupported")
                if pose_difference > full_strength_limit:
                    pose_strength = (fallback_limit - pose_difference) / (
                        fallback_limit - full_strength_limit
                    )

            aligned_crop, affine_matrix = face_align.norm_crop2(
                frame_bgr,
                current_keypoints,
                int(image_size),
            )
            if aligned_crop is None or aligned_crop.shape[:2] != (image_size, image_size):
                return self._fallback("alignment_failed")

            scale, rotation, translation = self._fit_similarity_3d(
                self.reference_landmarks_3d[self._RIGID_ANCHORS],
                current_landmarks[self._RIGID_ANCHORS],
            )
            desired_landmarks = (
                scale * (rotation @ self.reference_landmarks_3d.T)
            ).T + translation

            fitted_anchors = desired_landmarks[self._RIGID_ANCHORS]
            anchor_error = fitted_anchors[:, :2] - current_landmarks[self._RIGID_ANCHORS, :2]
            anchor_rmse_px = float(np.sqrt(np.mean(np.square(anchor_error))))
            eye_distance = float(np.linalg.norm(current_keypoints[1] - current_keypoints[0]))
            if eye_distance <= 1.0:
                return self._fallback("invalid_target_scale")
            anchor_rmse = anchor_rmse_px / eye_distance
            if not np.isfinite(anchor_rmse) or anchor_rmse > 0.18:
                return self._fallback("rigid_fit_rejected", anchor_rmse=anchor_rmse)

            current_xy = self._transform_points(current_landmarks[:, :2], affine_matrix)
            desired_xy = self._transform_points(desired_landmarks[:, :2], affine_matrix)
            displacement = np.linalg.norm(desired_xy - current_xy, axis=1)
            max_displacement = float(np.max(displacement))
            if not np.isfinite(max_displacement) or max_displacement > image_size * 0.34:
                return self._fallback(
                    "unsafe_landmark_displacement",
                    anchor_rmse=anchor_rmse,
                    max_displacement=max_displacement,
                )

            boundary = self._boundary_points(image_size)
            source_points = np.vstack((current_xy, boundary)).astype(np.float32)
            destination_points = np.vstack((desired_xy, boundary)).astype(np.float32)
            triangles = (
                list(self.reference_triangles)
                if image_size == 128 and self.reference_triangles
                else self._delaunay_triangles(destination_points, image_size)
            )
            if len(triangles) < 60:
                return self._fallback("insufficient_warp_topology", anchor_rmse=anchor_rmse)

            geometry_conditioned = self._remap_piecewise_affine(
                aligned_crop,
                source_points,
                destination_points,
                triangles,
            )
            if self.reference_crop_bgr is not None and self.reference_crop_landmarks is not None:
                reference_scale = float(image_size) / 128.0
                reference_crop = (
                    self.reference_crop_bgr
                    if image_size == 128
                    else cv2.resize(
                        self.reference_crop_bgr,
                        (image_size, image_size),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                )
                reference_source_points = np.vstack(
                    (self.reference_crop_landmarks * reference_scale, boundary)
                ).astype(np.float32)
                reposed_reference = self._remap_piecewise_affine(
                    reference_crop,
                    reference_source_points,
                    destination_points,
                    triangles,
                )
                conditioned = self._blend_reference_face(
                    geometry_conditioned,
                    reposed_reference,
                    desired_xy,
                )
            else:
                conditioned = geometry_conditioned
            if conditioned is None or conditioned.shape != aligned_crop.shape:
                return self._fallback("warp_failed", anchor_rmse=anchor_rmse)
            if pose_strength < 0.999:
                conditioned = cv2.addWeighted(
                    conditioned,
                    pose_strength,
                    aligned_crop,
                    1.0 - pose_strength,
                    0.0,
                )
                self.frames_pose_blended += 1

            self.frames_conditioned += 1
            self.last_fallback_reason = None
            self.last_conditioning_strength = pose_strength
            return StaticExpressionResult(
                aligned_crop_bgr=np.ascontiguousarray(conditioned),
                affine_matrix=np.asarray(affine_matrix, dtype=np.float32),
                anchor_rmse=anchor_rmse,
                max_displacement=max_displacement,
                conditioning_strength=pose_strength,
            )
        except Exception:  # noqa: BLE001 - experimental conditioning must fall back safely
            return self._fallback("conditioning_exception")

    def diagnostics(self) -> dict[str, Any]:
        return {
            "reference": self.reference_name,
            "frames_attempted": self.frames_attempted,
            "frames_conditioned": self.frames_conditioned,
            "frames_pose_blended": self.frames_pose_blended,
            "fallbacks": int(sum(self.fallback_reasons.values())),
            "fallback_reasons": dict(sorted(self.fallback_reasons.items())),
        }

    def _fallback(
        self,
        reason: str,
        *,
        anchor_rmse: float | None = None,
        max_displacement: float | None = None,
    ) -> StaticExpressionResult:
        self.fallback_reasons[reason] += 1
        self.last_fallback_reason = reason
        self.last_conditioning_strength = 0.0
        return StaticExpressionResult(
            aligned_crop_bgr=None,
            affine_matrix=None,
            fallback_reason=reason,
            anchor_rmse=anchor_rmse,
            max_displacement=max_displacement,
            conditioning_strength=0.0,
        )

    @staticmethod
    def _validated_landmarks(face: Any) -> np.ndarray:
        landmarks = np.asarray(getattr(face, "landmark_3d_68", None), dtype=np.float32)
        if landmarks.shape != (68, 3) or not np.isfinite(landmarks).all():
            raise StaticExpressionReferenceError("A complete 68-point 3D landmark set is required.")
        return landmarks

    @staticmethod
    def _fit_similarity_3d(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        source = np.asarray(source, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        source_mean = source.mean(axis=0)
        target_mean = target.mean(axis=0)
        source_centered = source - source_mean
        target_centered = target - target_mean
        covariance = source_centered.T @ target_centered
        u, singular_values, vt = np.linalg.svd(covariance)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0.0:
            vt[-1, :] *= -1.0
            rotation = vt.T @ u.T
        denominator = float(np.sum(np.square(source_centered)))
        if denominator <= 1e-8:
            raise ValueError("Degenerate static-expression reference geometry.")
        scale = float(np.sum(singular_values) / denominator)
        translation = target_mean - scale * (rotation @ source_mean)
        return scale, rotation, translation

    @staticmethod
    def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        homogeneous = np.column_stack((points, np.ones(points.shape[0], dtype=np.float32)))
        return homogeneous @ np.asarray(matrix, dtype=np.float32).T

    @classmethod
    def _boundary_points(cls, image_size: int) -> np.ndarray:
        edge = float(image_size - 1)
        return cls._BOUNDARY_RATIOS * edge

    @staticmethod
    def _delaunay_triangles(points: np.ndarray, image_size: int) -> list[tuple[int, int, int]]:
        clipped = np.clip(np.asarray(points, dtype=np.float32), 0.0, float(image_size - 1))
        subdiv = cv2.Subdiv2D((0, 0, int(image_size), int(image_size)))
        inserted: list[int] = []
        occupied: set[tuple[int, int]] = set()
        for index, point in enumerate(clipped):
            key = (int(round(float(point[0]) * 4.0)), int(round(float(point[1]) * 4.0)))
            if key in occupied:
                continue
            try:
                subdiv.insert((float(point[0]), float(point[1])))
                inserted.append(index)
                occupied.add(key)
            except cv2.error:
                continue

        triangles: set[tuple[int, int, int]] = set()
        for triangle in subdiv.getTriangleList().reshape(-1, 3, 2):
            if np.any(triangle < -0.01) or np.any(triangle > image_size - 0.99):
                continue
            indexes: list[int] = []
            for vertex in triangle:
                squared_distances = np.sum(np.square(clipped - vertex), axis=1)
                index = int(np.argmin(squared_distances))
                if float(squared_distances[index]) > 0.75**2:
                    indexes = []
                    break
                indexes.append(index)
            if len(set(indexes)) != 3:
                continue
            canonical = tuple(sorted(indexes))
            triangles.add(canonical)
        return sorted(triangles)

    @staticmethod
    def _remap_piecewise_affine(
        image_bgr: np.ndarray,
        source_points: np.ndarray,
        destination_points: np.ndarray,
        triangles: list[tuple[int, int, int]],
    ) -> np.ndarray:
        height, width = image_bgr.shape[:2]
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        map_x = grid_x.copy()
        map_y = grid_y.copy()

        for indexes in triangles:
            source_triangle = source_points[list(indexes)].astype(np.float32)
            destination_triangle = destination_points[list(indexes)].astype(np.float32)
            if abs(float(cv2.contourArea(destination_triangle))) < 0.1:
                continue
            x, y, triangle_width, triangle_height = cv2.boundingRect(destination_triangle)
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(width, x + triangle_width)
            y1 = min(height, y + triangle_height)
            if x1 <= x0 or y1 <= y0:
                continue

            inverse = cv2.getAffineTransform(destination_triangle, source_triangle)
            local_x = grid_x[y0:y1, x0:x1]
            local_y = grid_y[y0:y1, x0:x1]
            source_x = inverse[0, 0] * local_x + inverse[0, 1] * local_y + inverse[0, 2]
            source_y = inverse[1, 0] * local_x + inverse[1, 1] * local_y + inverse[1, 2]
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            local_triangle = destination_triangle - np.asarray([x0, y0], dtype=np.float32)
            cv2.fillConvexPoly(mask, np.round(local_triangle).astype(np.int32), 255)
            active = mask.astype(bool)
            map_x[y0:y1, x0:x1][active] = source_x[active]
            map_y[y0:y1, x0:x1][active] = source_y[active]

        return cv2.remap(
            image_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    @staticmethod
    def _blend_reference_face(
        target_crop_bgr: np.ndarray,
        reposed_reference_bgr: np.ndarray,
        desired_landmarks: np.ndarray,
    ) -> np.ndarray:
        height, width = target_crop_bgr.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        # Reference pixels are needed where a warp cannot reveal content that
        # is absent in the current frame (closed eyelids, mouth interior). A
        # full-face reference blend caused lower-face folding under pose, so
        # cheeks and jaw retain the geometry-conditioned current-frame pixels.
        for indexes, scale in (
            (np.r_[17:22, 36:42], 1.22),
            (np.r_[22:27, 42:48], 1.22),
            (np.r_[48:68], 1.16),
        ):
            points = desired_landmarks[indexes]
            center = points.mean(axis=0, keepdims=True)
            points = (points - center) * scale + center
            points = np.clip(points, [0.0, 0.0], [width - 1.0, height - 1.0])
            hull = cv2.convexHull(np.round(points).astype(np.int32))
            if hull.shape[0] >= 3:
                cv2.fillConvexPoly(mask, hull, 255)
        if not np.any(mask):
            return target_crop_bgr
        mask = cv2.GaussianBlur(mask, (7, 7), 0).astype(np.float32) / 255.0
        alpha = mask[..., None]
        blended = (
            reposed_reference_bgr.astype(np.float32) * alpha
            + target_crop_bgr.astype(np.float32) * (1.0 - alpha)
        )
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)
