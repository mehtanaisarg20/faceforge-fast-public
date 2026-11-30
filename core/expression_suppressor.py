from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ExpressionSuppressor:
    """
    Heuristic expression suppressor for the target face before swapping.

    This is intentionally lightweight and local:
    - no extra model downloads
    - no change to the swapper itself
    - mouth and brow geometry are nudged toward neutral
    """

    def neutralize_frame(
        self,
        frame_bgr: np.ndarray,
        face: Any,
        *,
        mouth_strength: float = 0.90,
        brow_strength: float = 0.55,
        mouth_close_strength: float = 0.95,
    ) -> np.ndarray:
        landmarks = getattr(face, "landmark_2d_106", None)
        if landmarks is None:
            return frame_bgr
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.ndim != 2 or landmarks.shape[0] < 20:
            return frame_bgr

        result = frame_bgr.copy()
        result = self._flatten_mouth(
            result,
            face,
            landmarks,
            strength=float(np.clip(mouth_strength, 0.0, 1.0)),
            mouth_close=float(np.clip(mouth_close_strength, 0.0, 1.0)),
        )
        result = self._flatten_brows(
            result,
            face,
            landmarks,
            strength=float(np.clip(brow_strength, 0.0, 1.0)),
        )
        return result

    def _flatten_mouth(
        self,
        image_bgr: np.ndarray,
        face: Any,
        landmarks: np.ndarray,
        *,
        strength: float,
        mouth_close: float,
    ) -> np.ndarray:
        bbox = np.asarray(getattr(face, "bbox", None), dtype=np.float32) if getattr(face, "bbox", None) is not None else None
        kps = np.asarray(getattr(face, "kps", None), dtype=np.float32) if getattr(face, "kps", None) is not None else None
        if bbox is None or kps is None or kps.shape[0] < 3:
            return image_bgr

        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        nose_y = float(kps[2][1])
        face_center_x = float((x1 + x2) * 0.5)

        mouth_points = landmarks[
            (landmarks[:, 1] > nose_y)
            & (landmarks[:, 1] < (y1 + height * 0.92))
            & (np.abs(landmarks[:, 0] - face_center_x) < (width * 0.26))
        ]
        if mouth_points.shape[0] < 10:
            return image_bgr

        hull = cv2.convexHull(np.round(mouth_points).astype(np.int32))
        hull = self._scale_polygon(hull.reshape(-1, 2).astype(np.float32), 1.18)
        hx, hy, hw, hh = cv2.boundingRect(np.round(hull).astype(np.int32))
        if hw <= 4 or hh <= 4:
            return image_bgr

        h_img, w_img = image_bgr.shape[:2]
        hx = max(0, hx)
        hy = max(0, hy)
        hw = min(hw, w_img - hx)
        hh = min(hh, h_img - hy)
        if hw <= 4 or hh <= 4:
            return image_bgr

        roi = image_bgr[hy : hy + hh, hx : hx + hw].copy()
        local_points = mouth_points.copy()
        local_points[:, 0] -= float(hx)
        local_points[:, 1] -= float(hy)
        local_hull = hull.copy()
        local_hull[:, 0] -= float(hx)
        local_hull[:, 1] -= float(hy)

        lip_line_y = float(np.median(local_points[:, 1]))
        mouth_center_x = float(np.mean(local_points[:, 0]))
        vertical_span = max(8.0, float(local_points[:, 1].max() - local_points[:, 1].min()))
        horizontal_span = max(8.0, float(local_points[:, 0].max() - local_points[:, 0].min()))

        grid_x, grid_y = np.meshgrid(np.arange(hw, dtype=np.float32), np.arange(hh, dtype=np.float32))
        dy = grid_y - lip_line_y
        dx = grid_x - mouth_center_x

        vertical_weight = np.exp(-((dy / max(vertical_span * 0.33, 1.0)) ** 2))
        horizontal_weight = np.exp(-((dx / max(horizontal_span * 0.42, 1.0)) ** 2))
        mouth_weight = vertical_weight * horizontal_weight

        move_y = -dy * (0.72 * strength) * mouth_weight
        move_x = -dx * (0.20 * mouth_close) * mouth_weight

        mask = np.zeros((hh, hw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(local_hull).astype(np.int32), 255)
        blur_size = max(5, int(vertical_span * 0.22))
        if blur_size % 2 == 0:
            blur_size += 1
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0).astype(np.float32) / 255.0
        if torch.cuda.is_available():
            warped = self._grid_sample_warp(roi, grid_x + move_x, grid_y + move_y)
            blended = self._blend_cuda(roi, warped, mask)
        else:
            remap_x = np.clip(grid_x + move_x, 0, hw - 1).astype(np.float32)
            remap_y = np.clip(grid_y + move_y, 0, hh - 1).astype(np.float32)
            warped = cv2.remap(roi, remap_x, remap_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            blended = self._blend(roi, warped, mask)
        result = image_bgr.copy()
        result[hy : hy + hh, hx : hx + hw] = blended
        return result

    def _flatten_brows(
        self,
        image_bgr: np.ndarray,
        face: Any,
        landmarks: np.ndarray,
        *,
        strength: float,
    ) -> np.ndarray:
        if strength <= 0.0:
            return image_bgr
        kps = np.asarray(getattr(face, "kps", None), dtype=np.float32) if getattr(face, "kps", None) is not None else None
        bbox = np.asarray(getattr(face, "bbox", None), dtype=np.float32) if getattr(face, "bbox", None) is not None else None
        if kps is None or bbox is None or kps.shape[0] < 2:
            return image_bgr

        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        result = image_bgr.copy()

        for eye_center in (kps[0], kps[1]):
            brow_points = landmarks[
                (np.abs(landmarks[:, 0] - eye_center[0]) < (width * 0.16))
                & (landmarks[:, 1] < eye_center[1])
                & (landmarks[:, 1] > y1)
            ]
            if brow_points.shape[0] < 4:
                continue

            brow_hull = cv2.convexHull(np.round(brow_points).astype(np.int32))
            brow_hull = self._scale_polygon(brow_hull.reshape(-1, 2).astype(np.float32), 1.20)
            bx, by, bw, bh = cv2.boundingRect(np.round(brow_hull).astype(np.int32))
            if bw <= 4 or bh <= 4:
                continue

            h_img, w_img = result.shape[:2]
            bx = max(0, bx)
            by = max(0, by)
            bw = min(bw, w_img - bx)
            bh = min(bh, h_img - by)
            if bw <= 4 or bh <= 4:
                continue

            roi = result[by : by + bh, bx : bx + bw].copy()
            local_hull = brow_hull.copy()
            local_hull[:, 0] -= float(bx)
            local_hull[:, 1] -= float(by)
            brow_center_y = float(np.mean(local_hull[:, 1]))
            desired_y = float((eye_center[1] - by) - max(4.0, width * 0.085))
            delta_y = (desired_y - brow_center_y) * strength
            if abs(delta_y) < 0.5:
                continue

            grid_x, grid_y = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
            center_x = float(np.mean(local_hull[:, 0]))
            x_span = max(8.0, float(local_hull[:, 0].max() - local_hull[:, 0].min()))
            y_span = max(8.0, float(local_hull[:, 1].max() - local_hull[:, 1].min()))
            weight_x = np.exp(-(((grid_x - center_x) / max(x_span * 0.5, 1.0)) ** 2))
            weight_y = np.exp(-(((grid_y - brow_center_y) / max(y_span * 0.55, 1.0)) ** 2))
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.round(local_hull).astype(np.int32), 255)
            blur_size = max(5, int(y_span * 0.35))
            if blur_size % 2 == 0:
                blur_size += 1
            mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0).astype(np.float32) / 255.0
            if torch.cuda.is_available():
                warped = self._grid_sample_warp(roi, grid_x, grid_y - (delta_y * weight_x * weight_y))
                result[by : by + bh, bx : bx + bw] = self._blend_cuda(roi, warped, mask)
            else:
                remap_y = np.clip(grid_y - (delta_y * weight_x * weight_y), 0, bh - 1).astype(np.float32)
                remap_x = grid_x.astype(np.float32)
                warped = cv2.remap(roi, remap_x, remap_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                result[by : by + bh, bx : bx + bw] = self._blend(roi, warped, mask)

        return result

    @staticmethod
    def _scale_polygon(points: np.ndarray, scale: float) -> np.ndarray:
        center = points.mean(axis=0, keepdims=True)
        return ((points - center) * scale) + center

    @staticmethod
    def _blend(base_bgr: np.ndarray, overlay_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        alpha = np.clip(mask.astype(np.float32), 0.0, 1.0)
        if alpha.ndim == 2:
            alpha = alpha[..., None]
        blended = (base_bgr.astype(np.float32) * (1.0 - alpha)) + (overlay_bgr.astype(np.float32) * alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _blend_cuda(base_bgr: np.ndarray, overlay_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        base_t = torch.from_numpy(base_bgr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda", non_blocking=True)
        overlay_t = torch.from_numpy(overlay_bgr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda", non_blocking=True)
        mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to("cuda", non_blocking=True)
        blended = (base_t * (1.0 - mask_t)) + (overlay_t * mask_t)
        return blended.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).mul(255.0).byte().cpu().numpy()

    @staticmethod
    def _grid_sample_warp(roi_bgr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
        h, w = roi_bgr.shape[:2]
        roi_t = torch.from_numpy(roi_bgr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda", non_blocking=True)
        map_x_t = torch.from_numpy(np.clip(map_x, 0, w - 1).astype(np.float32)).to("cuda", non_blocking=True)
        map_y_t = torch.from_numpy(np.clip(map_y, 0, h - 1).astype(np.float32)).to("cuda", non_blocking=True)
        norm_x = (map_x_t / max(w - 1, 1) * 2.0) - 1.0
        norm_y = (map_y_t / max(h - 1, 1) * 2.0) - 1.0
        grid = torch.stack((norm_x, norm_y), dim=-1).unsqueeze(0)
        warped = F.grid_sample(roi_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return warped.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).mul(255.0).byte().cpu().numpy()
