from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class VideoWorkloadCategory(str, Enum):
    FACE_SWAP_ONLY = "face_swap_only"
    FACE_SWAP_RESTORATION = "face_swap_plus_restoration"
    FACE_SWAP_BACKGROUND = "face_swap_plus_background_enhancement"
    RESTORATION_ONLY = "restoration_only"
    BACKGROUND_ONLY = "background_enhancement_only"
    RESTORATION_BACKGROUND = "restoration_plus_background_enhancement"
    NO_OP = "no_op_or_unsupported"


class VideoBackend(str, Enum):
    AUTOMATIC = "Automatic"
    DISKLESS = "Diskless Fast"
    COMPATIBILITY = "PNG Compatibility"


@dataclass(frozen=True)
class VideoWorkloadRequest:
    face_swap: bool = False
    restoration: bool = False
    background_enhancement: bool = False
    restoration_model: str = "codeformer"
    swap_model: str = "inswapper_128"


@dataclass(frozen=True)
class VideoWorkloadPlan:
    category: VideoWorkloadCategory
    enabled_stages: tuple[str, ...]
    required_models: tuple[str, ...]
    required_metadata_support: tuple[str, ...]
    requested_backend: VideoBackend
    selected_backend: VideoBackend
    fallback_reason: str | None
    estimated_temporary_disk_bytes: int
    disk_estimate_formula: str
    expected_output_handling: str
    raw_frame_equivalence_validated: bool
    validation_scope: str
    experimental: bool

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["category"] = self.category.value
        result["requested_backend"] = self.requested_backend.value
        result["selected_backend"] = self.selected_backend.value
        return result


def classify_video_workload(request: VideoWorkloadRequest) -> VideoWorkloadCategory:
    if request.face_swap and request.background_enhancement:
        return VideoWorkloadCategory.FACE_SWAP_BACKGROUND
    if request.face_swap and request.restoration:
        return VideoWorkloadCategory.FACE_SWAP_RESTORATION
    if request.face_swap:
        return VideoWorkloadCategory.FACE_SWAP_ONLY
    if request.restoration and request.background_enhancement:
        return VideoWorkloadCategory.RESTORATION_BACKGROUND
    if request.restoration:
        return VideoWorkloadCategory.RESTORATION_ONLY
    if request.background_enhancement:
        return VideoWorkloadCategory.BACKGROUND_ONLY
    return VideoWorkloadCategory.NO_OP


def _stages(category: VideoWorkloadCategory) -> tuple[str, ...]:
    result = ["decode"]
    if category in {
        VideoWorkloadCategory.FACE_SWAP_ONLY,
        VideoWorkloadCategory.FACE_SWAP_RESTORATION,
        VideoWorkloadCategory.FACE_SWAP_BACKGROUND,
    }:
        result.extend(("face_analysis", "face_matching", "face_swap", "swap_paste_back"))
    if category in {
        VideoWorkloadCategory.RESTORATION_ONLY,
        VideoWorkloadCategory.FACE_SWAP_RESTORATION,
        VideoWorkloadCategory.RESTORATION_BACKGROUND,
    }:
        result.extend(("face_restoration", "restoration_paste_back"))
    if category in {
        VideoWorkloadCategory.BACKGROUND_ONLY,
        VideoWorkloadCategory.FACE_SWAP_BACKGROUND,
        VideoWorkloadCategory.RESTORATION_BACKGROUND,
    }:
        result.append("background_enhancement")
    result.extend(("encode", "audio_mux", "validate", "atomic_replace"))
    return tuple(result)


def _models(request: VideoWorkloadRequest) -> tuple[str, ...]:
    models: list[str] = []
    if request.face_swap:
        models.extend(("buffalo_l_face_analyser", request.swap_model))
    if request.restoration:
        models.append(request.restoration_model)
    if request.background_enhancement:
        models.append("background_upscaler_unconfigured")
    return tuple(models)


def resolve_video_workload(
    request: VideoWorkloadRequest,
    requested_backend: str,
    *,
    diskless_supported: bool,
    diskless_reason: str,
    diskless_disk_estimate: dict[str, int | str],
    compatibility_disk_estimate: dict[str, int | str],
) -> VideoWorkloadPlan:
    category = classify_video_workload(request)
    try:
        requested = VideoBackend(requested_backend or VideoBackend.AUTOMATIC.value)
    except ValueError:
        requested = VideoBackend.AUTOMATIC

    selected = VideoBackend.COMPATIBILITY
    fallback: str | None = None
    experimental = False
    has_background = request.background_enhancement

    if requested is VideoBackend.COMPATIBILITY:
        selected = VideoBackend.COMPATIBILITY
    elif has_background:
        fallback = "Diskless Fast has no validated background-enhancement stage"
    elif category is VideoWorkloadCategory.NO_OP:
        fallback = "configuration has no enabled video-processing stage"
    elif not diskless_supported:
        fallback = diskless_reason or "input metadata is not supported by Diskless Fast"
    elif requested is VideoBackend.DISKLESS:
        selected = VideoBackend.DISKLESS
        experimental = request.face_swap
    elif category in {VideoWorkloadCategory.RESTORATION_ONLY, VideoWorkloadCategory.FACE_SWAP_ONLY}:
        selected = VideoBackend.DISKLESS
    else:
        fallback = "face swap plus restoration remains on PNG Compatibility pending sustained combined-workflow validation"

    estimate = diskless_disk_estimate if selected is VideoBackend.DISKLESS else compatibility_disk_estimate
    raw_validated = category in {
        VideoWorkloadCategory.RESTORATION_ONLY,
        VideoWorkloadCategory.FACE_SWAP_ONLY,
        VideoWorkloadCategory.FACE_SWAP_RESTORATION,
    }
    validation_scope = {
        VideoWorkloadCategory.RESTORATION_ONLY: "100-frame no-face and face-heavy restoration benchmarks plus five-minute no-face run",
        VideoWorkloadCategory.FACE_SWAP_ONLY: (
            "100/100 captured raw frames; 1500/1500 exact decoded frames on a five-minute CFR5 proxy; "
            "1350/1350 exact decoded frames across beginning, middle and end 29.97 FPS segments; "
            "8991-frame continuous five-minute full-rate Diskless run with bounded resources"
        ),
        VideoWorkloadCategory.FACE_SWAP_RESTORATION: "10/10 captured CodeFormer frames",
    }.get(category, "not validated")
    return VideoWorkloadPlan(
        category=category,
        enabled_stages=_stages(category),
        required_models=_models(request),
        required_metadata_support=(
            "constant frame rate",
            "zero video start offset",
            "no rotation metadata",
            "validated yuv420 pixel format",
            "limited-range BT.709 or unspecified colour matrix",
            "stream-copy-compatible audio",
        ),
        requested_backend=requested,
        selected_backend=selected,
        fallback_reason=fallback,
        estimated_temporary_disk_bytes=int(estimate["required_bytes"]),
        disk_estimate_formula=str(estimate["formula"]),
        expected_output_handling=(
            "bounded raw-frame pipeline, validated partial output, atomic replace"
            if selected is VideoBackend.DISKLESS
            else "PNG frame directories, encoded partial output, validated atomic replace"
        ),
        raw_frame_equivalence_validated=raw_validated,
        validation_scope=validation_scope,
        experimental=experimental,
    )
