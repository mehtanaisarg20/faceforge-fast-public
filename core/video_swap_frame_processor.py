from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from core.face_restorer import FaceRestorer
from core.face_swapper import FaceSwapper
from core.face_tracker import FaceTracker
from core.static_expression import StaticExpressionProcessor


class VideoFrameCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoSwapFrameSettings:
    advanced_mode: bool
    target_face_indexes: tuple[int, ...] = (0,)
    swap_all: bool = False
    swap_strength: float = 1.0
    gender_filter: str = "all"
    keep_original_eyes: bool = True
    preserve_obstructions: bool = False
    retarget_eye_motion: bool = False
    eye_motion_strength: float = 0.85
    enable_restore: bool = True
    restore_model: str = "codeformer"
    fidelity: float = 0.75
    restore_visibility: float = 1.0
    blend_mode: str = ""
    colour_match_strength: float = 0.8
    sharpen_strength: float = 0.3
    use_texture_bank: bool = False
    texture_transfer_strength: float = 0.35
    low_vram_mode: bool = False
    static_expression_enabled: bool = False
    static_expression_reference: str = ""


@dataclass
class FrameProcessResult:
    frame_bgr: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


class VideoSwapFrameProcessor:
    """Shared swap/restoration sequence for PNG and diskless video backends."""

    def __init__(
        self,
        *,
        analyzer: Any,
        swap_model: str,
        settings: VideoSwapFrameSettings,
        source_data: dict[str, Any] | None = None,
        assignments: list[Any] | None = None,
        use_gpu: bool = True,
        cancel_event: threading.Event | None = None,
        test_hook: Callable[[str, int], None] | None = None,
        diagnostics_limit: int = 256,
    ) -> None:
        self.analyzer = analyzer
        self.settings = settings
        self.source_data = source_data
        self.embedding = None if source_data is None else source_data.get("embedding")
        self.tracker = FaceTracker(assignments or []) if settings.advanced_mode else None
        self.cancel_event = cancel_event
        self.test_hook = test_hook
        self.stage_times_ns: dict[str, int] = {}
        self.frame_diagnostics: deque[dict[str, Any]] = deque(maxlen=max(1, int(diagnostics_limit)))
        self.frames_processed = 0
        self.faces_swapped_total = 0
        self.static_expression_processor: StaticExpressionProcessor | None = None

        if settings.static_expression_enabled:
            if settings.keep_original_eyes or settings.retarget_eye_motion:
                raise ValueError(
                    "Static Expression cannot be combined with Keep Original Eyes or Retarget Eye Motion."
                )
            if not settings.static_expression_reference:
                raise ValueError("Static Expression requires an expression reference image.")
            reference_load_start = time.perf_counter_ns()
            self.static_expression_processor = StaticExpressionProcessor.from_path(
                settings.static_expression_reference,
                analyzer,
            )
            self.static_reference_load_ms = (
                time.perf_counter_ns() - reference_load_start
            ) / 1_000_000.0
        else:
            self.static_reference_load_ms = 0.0

        load_start = time.perf_counter_ns()
        self.swapper = FaceSwapper(swap_model, use_gpu=use_gpu)
        self.swapper.switch_model(swap_model)
        self.restorer: FaceRestorer | None = None
        self.dfl_restorer: FaceRestorer | None = None
        if "DFL" in settings.blend_mode:
            self.dfl_restorer = FaceRestorer(use_gpu=False)
        elif settings.enable_restore and "Raw" not in settings.blend_mode:
            self.restorer = FaceRestorer(use_gpu=use_gpu and not settings.low_vram_mode)
            self.restorer._ensure_model(settings.restore_model)
        self.model_load_ms = (time.perf_counter_ns() - load_start) / 1_000_000.0

    def _check_cancelled(self) -> None:
        if self.cancel_event and self.cancel_event.is_set():
            raise VideoFrameCancelled("cancelled")

    def _hook(self, stage: str, frame_index: int) -> None:
        self._check_cancelled()
        if self.test_hook:
            self.test_hook(stage, frame_index)
        self._check_cancelled()

    def _timed(self, stage: str, operation: Callable[[], Any]) -> Any:
        start = time.perf_counter_ns()
        try:
            return operation()
        finally:
            self.stage_times_ns[stage] = self.stage_times_ns.get(stage, 0) + (time.perf_counter_ns() - start)

    def process(self, frame_bgr: np.ndarray, frame_index: int, timestamp: float | None = None) -> FrameProcessResult:
        self._hook("face_detection", frame_index)
        original_frame = frame_bgr.copy()
        settings = self.settings
        texture_pairs = None
        if settings.advanced_mode and self.tracker is not None and settings.use_texture_bank:
            texture_pairs = self._timed(
                "face_matching",
                lambda: self.tracker.match_frame(frame_bgr, self.analyzer),
            )

        self._hook("face_swap", frame_index)
        if settings.advanced_mode and self.tracker is not None:
            result_bgr, frame_stats = self._timed(
                "face_swap",
                lambda: self.swapper.swap_frame_multi(
                    frame_bgr,
                    self.tracker,
                    self.analyzer,
                    swap_strength=settings.swap_strength,
                    preserve_original_eyes=settings.keep_original_eyes,
                    static_expression_processor=self.static_expression_processor,
                ),
            )
            swapped_count = int(frame_stats.get("faces_swapped", 0))
            matched_faces = frame_stats.get("matched_faces", [])
        else:
            result_bgr, swapped_count = self._timed(
                "face_swap",
                lambda: self.swapper.swap_video_frame(
                    self.embedding,
                    frame_bgr,
                    self.analyzer,
                    target_face_indexes=list(settings.target_face_indexes),
                    swap_all=settings.swap_all,
                    swap_strength=settings.swap_strength,
                    gender_filter=settings.gender_filter,
                    preserve_original_eyes=settings.keep_original_eyes,
                    static_expression_processor=self.static_expression_processor,
                ),
            )
            frame_stats = {"faces_swapped": swapped_count, "matched_faces": list(self.swapper.last_swapped_faces)}
            matched_faces = frame_stats["matched_faces"]

        if settings.use_texture_bank:
            def apply_texture() -> np.ndarray:
                textured = result_bgr
                if settings.advanced_mode and texture_pairs is not None:
                    for matched_face, assignment in texture_pairs:
                        texture_bank = getattr(assignment, "face_model_texture_bank", None) if assignment is not None else None
                        if texture_bank is not None:
                            textured = self.swapper.apply_texture_bank_to_face(
                                textured, matched_face, texture_bank, strength=settings.texture_transfer_strength
                            )
                elif self.source_data is not None and self.source_data.get("texture_bank") is not None:
                    for swapped_face in self.swapper.last_swapped_faces:
                        textured = self.swapper.apply_texture_bank_to_face(
                            textured,
                            swapped_face,
                            self.source_data["texture_bank"],
                            strength=settings.texture_transfer_strength,
                        )
                return textured

            result_bgr = self._timed("texture_transfer", apply_texture)

        self._hook("paste_back", frame_index)
        if "DFL" in settings.blend_mode and self.dfl_restorer is not None:
            final_bgr = self._timed(
                "dfl_blend",
                lambda: self.dfl_restorer.dfl_blend_multi(
                    swapped_frame=result_bgr,
                    original_frame=original_frame,
                    analyzer=self.analyzer,
                    colour_match_strength=settings.colour_match_strength,
                    sharpen_strength=settings.sharpen_strength,
                ),
            )
        else:
            final_bgr = result_bgr

        if settings.keep_original_eyes:
            final_bgr = self._timed(
                "restore_eyes_before_enhance",
                lambda: self._restore_eyes(original_frame, final_bgr, matched_faces),
            )

        if self.restorer is not None:
            self._hook("restoration", frame_index)
            final_bgr = self._timed(
                "restoration",
                lambda: self.restorer.restore(
                    final_bgr,
                    model_name=settings.restore_model,
                    fidelity=settings.fidelity,
                    visibility=settings.restore_visibility,
                    preserve_eye_regions=settings.keep_original_eyes or settings.retarget_eye_motion,
                ),
            )
            if settings.keep_original_eyes:
                final_bgr = self._timed(
                    "restore_eyes_after_enhance",
                    lambda: self._restore_eyes(original_frame, final_bgr, matched_faces),
                )

        if settings.retarget_eye_motion and not settings.keep_original_eyes:
            active_faces = matched_faces if settings.advanced_mode else list(self.swapper.last_swapped_faces)
            final_bgr = self._timed(
                "eye_motion",
                lambda: FaceSwapper.retarget_eye_motion_for_faces(
                    original_frame,
                    final_bgr,
                    active_faces,
                    strength=settings.eye_motion_strength,
                ),
            )

        if settings.preserve_obstructions:
            final_bgr = self._timed(
                "restore_occlusions",
                lambda: self._restore_occlusions(original_frame, final_bgr, matched_faces),
            )

        diagnostics = {
            "frame_index": frame_index,
            "timestamp": timestamp,
            "faces_swapped": swapped_count,
            "matched_faces": len(matched_faces),
            "matches": frame_stats.get("matches", []),
        }
        if self.static_expression_processor is not None:
            diagnostics["static_expression_strength"] = (
                self.static_expression_processor.last_conditioning_strength
            )
            diagnostics["static_expression_fallback"] = (
                self.static_expression_processor.last_fallback_reason
            )
        self.frame_diagnostics.append(diagnostics)
        self.frames_processed += 1
        self.faces_swapped_total += swapped_count
        return FrameProcessResult(final_bgr, diagnostics)

    def _restore_eyes(self, original: np.ndarray, processed: np.ndarray, matched_faces: list[Any]) -> np.ndarray:
        if self.settings.advanced_mode:
            return FaceSwapper.restore_frame_eyes_for_faces(original, processed, matched_faces)
        return FaceSwapper.restore_frame_eyes(
            original,
            processed,
            self.analyzer,
            target_face_indexes=list(self.settings.target_face_indexes),
            swap_all=self.settings.swap_all,
            gender_filter=self.settings.gender_filter,
        )

    def _restore_occlusions(self, original: np.ndarray, processed: np.ndarray, matched_faces: list[Any]) -> np.ndarray:
        if self.settings.advanced_mode:
            return FaceSwapper.restore_frame_occlusions_for_faces(original, processed, matched_faces)
        return FaceSwapper.restore_frame_occlusions(
            original,
            processed,
            self.analyzer,
            target_face_indexes=list(self.settings.target_face_indexes),
            swap_all=self.settings.swap_all,
            gender_filter=self.settings.gender_filter,
        )

    def diagnostics(self) -> dict[str, Any]:
        result = {
            "model_load_ms": self.model_load_ms,
            "static_reference_load_ms": self.static_reference_load_ms,
            "stage_times_ms": {name: value / 1_000_000.0 for name, value in self.stage_times_ns.items()},
            "frames_processed": self.frames_processed,
            "faces_swapped_total": self.faces_swapped_total,
            "retained_frame_diagnostics": len(self.frame_diagnostics),
            "frames": list(self.frame_diagnostics),
        }
        if self.static_expression_processor is not None:
            result["static_expression"] = self.static_expression_processor.diagnostics()
        return result

    def close(self) -> None:
        self.swapper.unload()
        if self.restorer is not None:
            self.restorer.unload()
        if self.dfl_restorer is not None:
            self.dfl_restorer.unload()
