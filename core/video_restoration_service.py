from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import torch

from core.face_restorer import FaceRestorer
from core.utils import image_read_bgr, image_write_bgr
from core.video_diskless_backend import DisklessVideoBackend, DisklessVideoResult
from core.video_processor import VideoProcessor
from core.video_workload import VideoBackend, VideoWorkloadRequest, VideoWorkloadPlan, resolve_video_workload


class VideoRestorationService:
    """One restoration-only job path with an immutable backend decision."""

    def __init__(self, queue_size: int = 4) -> None:
        self.diskless = DisklessVideoBackend(queue_size=queue_size)
        self.compatibility = VideoProcessor()

    def plan(self, input_path: str | Path, output_path: str | Path, model_name: str, backend: str) -> VideoWorkloadPlan:
        supported, reason, _ = self.diskless.preflight(input_path)
        return resolve_video_workload(
            VideoWorkloadRequest(restoration=True, restoration_model=model_name),
            backend,
            diskless_supported=supported,
            diskless_reason=reason,
            diskless_disk_estimate=self.diskless.estimate_disk_space(input_path, output_path, backend="diskless"),
            compatibility_disk_estimate=self.diskless.estimate_disk_space(input_path, output_path, backend="png"),
        )

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        model_name: str,
        fidelity: float,
        visibility: float,
        backend: str,
        encoder: str,
        quality: int,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> DisklessVideoResult:
        input_path = Path(input_path)
        output_path = Path(output_path)
        resolved_encoder, _ = self.compatibility._encoder_kwargs(encoder, quality)
        workload_plan = self.plan(input_path, output_path, model_name, backend)
        if progress_callback:
            suffix = f" - fallback: {workload_plan.fallback_reason}" if workload_plan.fallback_reason else ""
            progress_callback(f"Video backend: {workload_plan.selected_backend.value}{suffix}")
        if workload_plan.selected_backend is VideoBackend.DISKLESS:
            result = self._process_diskless(
                input_path,
                output_path,
                model_name=model_name,
                fidelity=fidelity,
                visibility=visibility,
                encoder=resolved_encoder,
                quality=quality,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
        else:
            result = self._process_compatibility(
                input_path,
                output_path,
                model_name=model_name,
                fidelity=fidelity,
                visibility=visibility,
                encoder=resolved_encoder,
                quality=quality,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                required_bytes=workload_plan.estimated_temporary_disk_bytes,
            )
        result.fallback_reason = workload_plan.fallback_reason or ""
        result.diagnostics["workload_plan"] = workload_plan.to_dict()
        result.diagnostics["resolved_encoder"] = resolved_encoder
        return result

    def _process_diskless(self, input_path: Path, output_path: Path, **kwargs) -> DisklessVideoResult:
        model_name = kwargs["model_name"]
        restorer = FaceRestorer(use_gpu=torch.cuda.is_available())
        restorer._ensure_model(model_name)
        progress_callback = kwargs.get("progress_callback")
        try:
            return self.diskless.process_video(
                input_path,
                output_path,
                frame_processor=lambda frame, _index, _pts: restorer.restore(
                    frame,
                    model_name=model_name,
                    fidelity=kwargs["fidelity"],
                    visibility=kwargs["visibility"],
                    only_on_swapped=False,
                ),
                encoder=kwargs["encoder"],
                quality=kwargs["quality"],
                cancel_event=kwargs.get("cancel_event"),
                progress_callback=(
                    (lambda current, total: progress_callback(f"Frame {current}/{total} ({current * 100 // max(total, 1)}%)"))
                    if progress_callback
                    else None
                ),
                progress_every=5,
                copy_audio=True,
            )
        finally:
            restorer.unload()

    def _process_compatibility(
        self,
        input_path: Path,
        output_path: Path,
        *,
        model_name: str,
        fidelity: float,
        visibility: float,
        encoder: str,
        quality: int,
        cancel_event: threading.Event | None,
        progress_callback: Callable[[str], None] | None,
        required_bytes: int,
    ) -> DisklessVideoResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(output_path.parent).free
        if free_bytes < required_bytes:
            raise OSError(f"Insufficient disk space: need {required_bytes:,} bytes, have {free_bytes:,} bytes")
        token = uuid.uuid4().hex
        job_key = f"restore_{input_path.stem}_{token}"
        partial = output_path.with_name(f".{output_path.stem}.{token}.partial{output_path.suffix}")
        started = time.perf_counter()
        restorer = FaceRestorer(use_gpu=torch.cuda.is_available())
        restorer._ensure_model(model_name)
        total = 0
        try:
            info = self.compatibility.extract_frames(str(input_path), job_key=job_key)
            total = int(info["total_frames"])
            for index, frame_path in enumerate(info["frame_paths"], start=1):
                if cancel_event and cancel_event.is_set():
                    return DisklessVideoResult(str(output_path), (time.perf_counter() - started) * 1000.0, 0.0, index - 1, [], cancelled=True)
                frame = image_read_bgr(frame_path)
                restored = restorer.restore(
                    frame,
                    model_name=model_name,
                    fidelity=fidelity,
                    visibility=visibility,
                    only_on_swapped=False,
                )
                image_write_bgr(frame_path, restored)
                if progress_callback and (index % 5 == 0 or index == total):
                    progress_callback(f"Frame {index}/{total} ({index * 100 // max(total, 1)}%)")
            self.compatibility.assemble_video(
                info["frames_dir"],
                info["audio_path"],
                str(partial),
                info["fps"],
                encoder=encoder,
                quality=quality,
            )
            self.diskless._validate_output(partial, int(info["width"]), int(info["height"]), total)
            os.replace(partial, output_path)
            elapsed = time.perf_counter() - started
            return DisklessVideoResult(
                str(output_path),
                elapsed * 1000.0,
                total / elapsed if elapsed else 0.0,
                total,
                [],
                diagnostics={"temporary_disk_estimate_bytes": required_bytes, "job_key": job_key},
            )
        finally:
            restorer.unload()
            self.compatibility.cleanup_temp(job_key)
            partial.unlink(missing_ok=True)
