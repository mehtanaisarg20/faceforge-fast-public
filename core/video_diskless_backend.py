from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import cv2

from core.face_restorer import FaceRestorer
from core.utils import BASE_DIR, get_logger

SENTINEL = object()


@dataclass
class FramePacket:
    index: int
    frame_bgr: Any
    pts_seconds: float | None = None
    width: int = 0
    height: int = 0


@dataclass
class QueueStats:
    put_wait_s: float = 0.0
    get_wait_s: float = 0.0
    puts: int = 0
    gets: int = 0
    max_size_seen: int = 0


@dataclass
class StageTimer:
    values_s: deque[float] = field(default_factory=lambda: deque(maxlen=4096))
    count: int = 0
    total_s: float = 0.0

    def add(self, start: float) -> None:
        elapsed = time.perf_counter() - start
        self.count += 1
        self.total_s += elapsed
        self.values_s.append(elapsed)

    def summary(self) -> dict[str, float]:
        if self.count == 0:
            return {"count": 0, "sample_count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
        ordered = sorted(self.values_s)
        p95 = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
        return {
            "count": self.count,
            "sample_count": len(self.values_s),
            "mean_ms": self.total_s / self.count * 1000.0,
            "median_ms": ordered[len(ordered) // 2] * 1000.0,
            "p95_ms": ordered[p95] * 1000.0,
        }


@dataclass
class DisklessTestHooks:
    """Failure injection available only when explicitly passed by a test."""

    fail_stage: str = ""
    fail_frame: int = -1
    malformed_decode_frame: int = -1
    encoder_exit_frame: int = -1
    fail_audio_mux: bool = False
    fail_validation: bool = False

    def trigger(self, stage: str, frame_index: int = -1) -> None:
        if self.fail_stage == stage and (self.fail_frame < 0 or self.fail_frame == frame_index):
            raise RuntimeError(f"injected {stage} failure at frame {frame_index}")


@dataclass
class DisklessVideoResult:
    output_path: str
    elapsed_ms: float
    fps: float
    frame_count: int
    errors: list[str]
    fallback_reason: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)
    cancelled: bool = False


class DisklessVideoBackend:
    SUPPORTED_PIX_FMTS = {"yuv420p", "yuvj420p"}
    SUPPORTED_AUDIO_CODECS = {"aac", "mp3", "ac3", "eac3", "alac"}

    def __init__(self, queue_size: int = 4) -> None:
        self.queue_size = max(1, int(queue_size))
        self.logger = get_logger(self.__class__.__name__)
        self.ffmpeg = BASE_DIR / "ffmpeg" / "bin" / "ffmpeg.exe"
        self.ffprobe = BASE_DIR / "ffmpeg" / "bin" / "ffprobe.exe"

    def available(self) -> tuple[bool, str]:
        if not self.ffmpeg.exists() or not self.ffprobe.exists():
            return False, "FFmpeg or ffprobe is missing."
        return True, ""

    def probe(self, video_path: str | Path) -> dict[str, Any]:
        result = subprocess.run(
            [str(self.ffprobe), "-hide_banner", "-v", "error", "-show_format", "-show_streams", "-print_format", "json", str(video_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    @staticmethod
    def _video_stream(metadata: dict[str, Any]) -> dict[str, Any]:
        stream = next((s for s in metadata.get("streams", []) if s.get("codec_type") == "video"), None)
        if stream is None:
            raise ValueError("Input has no video stream.")
        return stream

    @staticmethod
    def _audio_stream(metadata: dict[str, Any]) -> dict[str, Any] | None:
        return next((s for s in metadata.get("streams", []) if s.get("codec_type") == "audio"), None)

    @staticmethod
    def _parse_rate(value: Any) -> float:
        text = str(value or "0/1")
        if "/" not in text:
            return float(text)
        num, den = text.split("/", 1)
        return float(num) / max(float(den), 1.0)

    def _fps(self, stream: dict[str, Any]) -> float:
        fps = self._parse_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
        if fps <= 0:
            raise ValueError("Input has no usable frame rate.")
        return fps

    def _total_frames(self, stream: dict[str, Any], metadata: dict[str, Any]) -> int:
        frames = int(stream.get("nb_frames") or 0)
        if frames <= 0:
            duration = float(stream.get("duration") or metadata.get("format", {}).get("duration") or 0.0)
            frames = int(round(duration * self._fps(stream)))
        return max(frames, 0)

    @staticmethod
    def _rotation(stream: dict[str, Any]) -> int:
        rotate_tag = stream.get("tags", {}).get("rotate")
        if rotate_tag is not None:
            with contextlib.suppress(ValueError, TypeError):
                return int(rotate_tag) % 360
        for side_data in stream.get("side_data_list", []):
            with contextlib.suppress(ValueError, TypeError):
                return int(side_data.get("rotation", 0)) % 360
        return 0

    def preflight(self, video_path: str | Path) -> tuple[bool, str, dict[str, Any]]:
        ok, reason = self.available()
        if not ok:
            return False, reason, {}
        try:
            metadata = self.probe(video_path)
            stream = self._video_stream(metadata)
        except Exception as exc:  # noqa: BLE001
            return False, f"probe failed: {exc}", {}
        avg = self._parse_rate(stream.get("avg_frame_rate"))
        nominal = self._parse_rate(stream.get("r_frame_rate"))
        if avg <= 0 or nominal <= 0 or abs(avg - nominal) > 0.001:
            return False, "variable-frame-rate input is not yet supported by Diskless Fast", metadata
        fps = self._fps(stream)
        video_start = float(stream.get("start_time") or 0.0)
        if abs(video_start) > (1.0 / fps) + 0.001:
            return False, f"non-zero video start timestamp ({video_start:.6f}s) requires PNG Compatibility", metadata
        rotation = self._rotation(stream)
        if rotation:
            return False, f"rotation metadata ({rotation} degrees) requires PNG Compatibility", metadata
        pix_fmt = str(stream.get("pix_fmt") or "").lower()
        if pix_fmt not in self.SUPPORTED_PIX_FMTS:
            return False, f"pixel format {pix_fmt or 'unknown'} is not validated for Diskless Fast", metadata
        color_range = str(stream.get("color_range") or "").lower()
        if color_range in {"pc", "jpeg", "full"}:
            return False, f"full-range colour ({color_range}) is not validated for Diskless Fast", metadata
        color_space = str(stream.get("color_space") or "").lower()
        if color_space and color_space not in {"bt709"}:
            return False, f"colour matrix {color_space} is not validated for Diskless Fast", metadata
        audio = self._audio_stream(metadata)
        if audio is not None and str(audio.get("codec_name") or "").lower() not in self.SUPPORTED_AUDIO_CODECS:
            return False, f"audio codec {audio.get('codec_name', 'unknown')} cannot be safely stream-copied", metadata
        if audio is not None:
            audio_start = float(audio.get("start_time") or 0.0)
            if abs(audio_start - video_start) > max(0.05, 2.0 / fps):
                return False, f"audio/video start offset ({audio_start - video_start:.6f}s) is not validated", metadata
        return True, "", metadata

    @staticmethod
    def estimate_disk_space(
        input_path: str | Path,
        output_path: str | Path,
        *,
        backend: str,
        png_frame_sets: int = 1,
    ) -> dict[str, int | str]:
        source_size = Path(input_path).stat().st_size
        details: dict[str, int] = {}
        if backend == "png":
            try:
                ffprobe = BASE_DIR / "ffmpeg" / "bin" / "ffprobe.exe"
                completed = subprocess.run(
                    [
                        str(ffprobe), "-hide_banner", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,nb_frames,duration,avg_frame_rate",
                        "-print_format", "json", str(input_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                stream = json.loads(completed.stdout).get("streams", [{}])[0]
                width = int(stream.get("width") or 0)
                height = int(stream.get("height") or 0)
                frames = int(stream.get("nb_frames") or 0)
                if frames <= 0:
                    numerator, denominator = str(stream.get("avg_frame_rate") or "0/1").split("/", 1)
                    fps = float(numerator) / max(float(denominator), 1.0)
                    frames = int(round(float(stream.get("duration") or 0.0) * fps))
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, json.JSONDecodeError):
                width = height = frames = 0
            frame_sets = max(1, int(png_frame_sets))
            if width > 0 and height > 0 and frames > 0:
                raw_frame_bytes = width * height * 3 * frames * frame_sets
                frame_reserve = int(raw_frame_bytes * 1.10)
                encoded_reserve = max(source_size * 2, 512 * 1024**2)
                estimated = max(frame_reserve + encoded_reserve, 2 * 1024**3)
                formula = (
                    f"max(width({width}) * height({height}) * 3 * frames({frames}) * "
                    f"frame_sets({frame_sets}) * 1.10 + encoded_reserve({encoded_reserve}), 2 GiB)"
                )
                details = {
                    "width": width,
                    "height": height,
                    "frames": frames,
                    "png_frame_sets": frame_sets,
                    "raw_frame_reserve_bytes": raw_frame_bytes,
                    "encoded_reserve_bytes": encoded_reserve,
                }
            else:
                estimated = max(source_size * 20, 2 * 1024**3)
                formula = "metadata unavailable: max(source_size * 20, 2 GiB)"
        else:
            estimated = max(source_size * 2, 512 * 1024**2)
            formula = "max(source_size * 2 for video-only plus mux output, 512 MiB)"
        return {
            "source_bytes": source_size,
            "required_bytes": estimated,
            "free_bytes": shutil.disk_usage(str(Path(output_path).parent)).free,
            "formula": formula,
            **details,
        }

    def _check_space(self, output_path: Path, input_path: Path) -> dict[str, int | str]:
        estimate = self.estimate_disk_space(input_path, output_path, backend="diskless")
        if int(estimate["free_bytes"]) < int(estimate["required_bytes"]):
            raise OSError(
                f"Insufficient free space for diskless output. Free={estimate['free_bytes']} required={estimate['required_bytes']}"
            )
        return estimate

    @staticmethod
    def _remove_partial(path: Path) -> None:
        for _ in range(40):
            try:
                path.unlink(missing_ok=True)
                return
            except OSError:
                time.sleep(0.05)
        path.unlink(missing_ok=True)

    @staticmethod
    def _queue_put(q: queue.Queue, item: Any, stats: QueueStats, stop_event: threading.Event, *, force: bool = False) -> bool:
        start = time.perf_counter()
        while force or not stop_event.is_set():
            try:
                q.put(item, timeout=0.1)
                stats.put_wait_s += time.perf_counter() - start
                stats.puts += 1
                stats.max_size_seen = max(stats.max_size_seen, q.qsize())
                return True
            except queue.Full:
                if force and stop_event.is_set():
                    with contextlib.suppress(queue.Empty):
                        q.get_nowait()
                continue
        stats.put_wait_s += time.perf_counter() - start
        return False

    @staticmethod
    def _queue_get(q: queue.Queue, stats: QueueStats, stop_event: threading.Event) -> Any:
        start = time.perf_counter()
        while not stop_event.is_set():
            try:
                item = q.get(timeout=0.1)
                stats.get_wait_s += time.perf_counter() - start
                stats.gets += 1
                stats.max_size_seen = max(stats.max_size_seen, q.qsize())
                return item
            except queue.Empty:
                continue
        stats.get_wait_s += time.perf_counter() - start
        return SENTINEL

    @staticmethod
    def _encoder_args(encoder: str, quality: int) -> list[str]:
        normalized = str(encoder).lower().strip()
        if normalized in {"h264_nvenc", "hevc_nvenc"}:
            return ["-c:v", normalized, "-preset", "p5", "-cq", str(int(quality)), "-rc", "vbr", "-pix_fmt", "yuv420p"]
        return ["-c:v", normalized, "-crf", str(int(quality)), "-pix_fmt", "yuv420p"]

    def _validate_output(self, output_path: Path, width: int, height: int, expected_frames: int) -> dict[str, Any]:
        metadata = self.probe(output_path)
        stream = self._video_stream(metadata)
        if int(stream.get("width", 0)) != width or int(stream.get("height", 0)) != height:
            raise RuntimeError("output validation failed: dimensions changed")
        actual_frames = self._total_frames(stream, metadata)
        if expected_frames > 0 and actual_frames != expected_frames:
            raise RuntimeError(f"output validation failed: expected {expected_frames} frames, found {actual_frames}")
        return metadata

    def process_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        frame_processor: Callable[[Any, int, float | None], Any],
        encoder: str = "h264_nvenc",
        quality: int = 18,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        progress_every: int = 5,
        copy_audio: bool = True,
        test_hooks: DisklessTestHooks | None = None,
        processor_diagnostics: Callable[[], dict[str, Any]] | None = None,
        processed_frame_callback: Callable[[int, Any], None] | None = None,
    ) -> DisklessVideoResult:
        input_path = Path(input_path)
        output_path = Path(output_path)
        if not input_path.exists():
            reason = f"Input video does not exist: {input_path}"
            return DisklessVideoResult(str(output_path), 0.0, 0.0, 0, [reason], fallback_reason=reason)
        supported, reason, metadata = self.preflight(input_path)
        if not supported:
            return DisklessVideoResult(str(output_path), 0.0, 0.0, 0, [reason], fallback_reason=reason)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        partial_output = output_path.with_name(f".{output_path.stem}.{token}.partial{output_path.suffix}")
        video_only = output_path.with_name(f".{output_path.stem}.{token}.video_only{output_path.suffix}")
        disk_estimate = self._check_space(output_path, input_path)
        video_stream = self._video_stream(metadata)
        audio_stream = self._audio_stream(metadata)
        width = int(video_stream["width"])
        height = int(video_stream["height"])
        fps = self._fps(video_stream)
        total_frames = self._total_frames(video_stream, metadata)
        decode_q: queue.Queue = queue.Queue(maxsize=self.queue_size)
        encode_q: queue.Queue = queue.Queue(maxsize=self.queue_size)
        decode_stats, process_stats, encode_stats = QueueStats(), QueueStats(), QueueStats()
        timers = {
            name: StageTimer()
            for name in ("decode", "process", "frame_conversion", "encode_write", "progress", "audio_mux", "validation")
        }
        commands: dict[str, list[str]] = {}
        errors: list[str] = []
        errors_lock = threading.Lock()
        stop_event = threading.Event()
        hooks = test_hooks or DisklessTestHooks()
        start_all = time.perf_counter()
        encoded_count = 0
        child_processes: list[subprocess.Popen] = []
        child_lock = threading.Lock()

        def cancelled() -> bool:
            return bool(stop_event.is_set() or (cancel_event and cancel_event.is_set()))

        def fail(stage: str, exc: BaseException) -> None:
            with errors_lock:
                errors.append(f"{stage}: {exc}")
            stop_event.set()

        def decode_worker() -> None:
            proc: subprocess.Popen | None = None
            try:
                command = [
                    str(self.ffmpeg), "-hide_banner", "-loglevel", "error", "-nostats", "-i", str(input_path),
                    "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                ]
                commands["decoder"] = list(command)
                proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                with child_lock:
                    child_processes.append(proc)
                assert proc.stdout is not None
                frame_bytes = width * height * 3
                index = 0
                while index < total_frames and not cancelled():
                    hooks.trigger("decode", index)
                    start = time.perf_counter()
                    payload = proc.stdout.read(frame_bytes)
                    timers["decode"].add(start)
                    if not payload:
                        break
                    if len(payload) != frame_bytes:
                        raise RuntimeError(f"malformed frame {index}: bytes={len(payload)}, expected={frame_bytes}")
                    frame = np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3)).copy()
                    if hooks.malformed_decode_frame == index:
                        frame = frame[:, :-1]
                    if frame.shape != (height, width, 3):
                        raise RuntimeError(f"malformed frame {index}: shape={frame.shape}, expected={(height, width, 3)}")
                    if not self._queue_put(
                        decode_q,
                        FramePacket(index=index, frame_bgr=frame, pts_seconds=index / fps, width=width, height=height),
                        decode_stats,
                        stop_event,
                    ):
                        break
                    index += 1
                if not cancelled() and index != total_frames:
                    raise RuntimeError(f"decoder ended at frame {index}, expected {total_frames}")
                if proc.stdout:
                    proc.stdout.close()
                if cancelled():
                    with contextlib.suppress(Exception):
                        proc.kill()
                else:
                    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    code = proc.wait(timeout=30)
                    if code != 0:
                        raise RuntimeError(f"ffmpeg exited {code}: {stderr[-1000:]}")
            except Exception as exc:  # noqa: BLE001
                if not cancelled():
                    fail("decode", exc)
            finally:
                if proc is not None and proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.kill()
                self._queue_put(decode_q, SENTINEL, decode_stats, stop_event, force=True)

        def process_worker() -> None:
            try:
                while not cancelled():
                    item = self._queue_get(decode_q, process_stats, stop_event)
                    if item is SENTINEL:
                        break
                    hooks.trigger("process", item.index)
                    start = time.perf_counter()
                    processed = frame_processor(item.frame_bgr, item.index, item.pts_seconds)
                    frame = getattr(processed, "frame_bgr", processed)
                    timers["process"].add(start)
                    if frame.shape != (height, width, 3):
                        raise RuntimeError(f"processor changed frame shape at {item.index}: {frame.shape}")
                    if processed_frame_callback:
                        processed_frame_callback(item.index, frame)
                    if not self._queue_put(
                        encode_q,
                        FramePacket(item.index, frame, item.pts_seconds, width, height),
                        process_stats,
                        stop_event,
                    ):
                        break
            except Exception as exc:  # noqa: BLE001
                if not cancelled():
                    fail("process", exc)
            finally:
                self._queue_put(encode_q, SENTINEL, process_stats, stop_event, force=True)

        def encode_worker() -> None:
            nonlocal encoded_count
            cmd = [
                str(self.ffmpeg), "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-r", f"{fps:.12g}", "-i", "pipe:0", "-map", "0:v:0", "-an",
            ] + self._encoder_args(encoder, quality) + [str(video_only)]
            commands["encoder"] = list(cmd)
            proc: subprocess.Popen | None = None
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                with child_lock:
                    child_processes.append(proc)
                expected = 0
                pending: dict[int, FramePacket] = {}
                assert proc.stdin is not None
                while not cancelled():
                    item = self._queue_get(encode_q, encode_stats, stop_event)
                    if item is SENTINEL:
                        break
                    pending[item.index] = item
                    if len(pending) > self.queue_size:
                        raise RuntimeError(f"reorder buffer exceeded bound: {len(pending)}")
                    while expected in pending:
                        packet = pending.pop(expected)
                        hooks.trigger("encoding", expected)
                        if hooks.encoder_exit_frame == expected:
                            proc.kill()
                        conversion_start = time.perf_counter()
                        frame_rgb = cv2.cvtColor(packet.frame_bgr, cv2.COLOR_BGR2RGB)
                        timers["frame_conversion"].add(conversion_start)
                        start = time.perf_counter()
                        proc.stdin.write(frame_rgb.tobytes())
                        timers["encode_write"].add(start)
                        expected += 1
                        encoded_count = expected
                        if progress_callback and (expected % max(1, progress_every) == 0 or expected == total_frames):
                            pstart = time.perf_counter()
                            progress_callback(expected, total_frames)
                            timers["progress"].add(pstart)
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
                if cancelled():
                    with contextlib.suppress(Exception):
                        proc.kill()
                    return
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                code = proc.wait(timeout=30)
                if code != 0:
                    raise RuntimeError(f"ffmpeg exited {code}: {stderr[-1000:]}")
                if pending or expected != total_frames:
                    raise RuntimeError(f"encoded {expected}/{total_frames}; pending={len(pending)}")
            except Exception as exc:  # noqa: BLE001
                if not cancelled():
                    fail("encode", exc)
                if proc is not None:
                    with contextlib.suppress(Exception):
                        proc.kill()
            finally:
                if proc is not None and proc.stdin and not proc.stdin.closed:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()

        threads = [
            threading.Thread(target=decode_worker, name="diskless-decode", daemon=False),
            threading.Thread(target=process_worker, name="diskless-process", daemon=False),
            threading.Thread(target=encode_worker, name="diskless-encode", daemon=False),
        ]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            if cancel_event and cancel_event.is_set():
                stop_event.set()
                with child_lock:
                    for proc in child_processes:
                        with contextlib.suppress(Exception):
                            proc.kill()
            for thread in threads:
                thread.join(timeout=0.1)
        was_cancelled = bool(cancel_event and cancel_event.is_set())
        if was_cancelled:
            errors.append("cancelled")

        output_metadata: dict[str, Any] = {}
        try:
            if errors:
                raise RuntimeError(errors[0])
            if audio_stream is not None and copy_audio:
                hooks.trigger("audio_mux")
                if hooks.fail_audio_mux:
                    raise RuntimeError("injected audio mux failure")
                mux_cmd = [
                    str(self.ffmpeg), "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                    "-i", str(video_only), "-i", str(input_path),
                    "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "copy", str(partial_output),
                ]
                commands["audio_mux"] = list(mux_cmd)
                mux_start = time.perf_counter()
                mux = subprocess.Popen(mux_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                with child_lock:
                    child_processes.append(mux)
                while mux.poll() is None:
                    if cancel_event and cancel_event.is_set():
                        mux.kill()
                        raise VideoCancelled("cancelled during audio mux")
                    time.sleep(0.05)
                timers["audio_mux"].add(mux_start)
                stderr = mux.stderr.read().decode("utf-8", errors="replace") if mux.stderr else ""
                if mux.returncode != 0:
                    raise RuntimeError(f"audio mux exited {mux.returncode}: {stderr[-1000:]}")
            else:
                os.replace(video_only, partial_output)
            hooks.trigger("validation")
            if hooks.fail_validation:
                raise RuntimeError("injected output validation failure")
            validation_start = time.perf_counter()
            output_metadata = self._validate_output(partial_output, width, height, total_frames)
            timers["validation"].add(validation_start)
            os.replace(partial_output, output_path)
        except VideoCancelled:
            was_cancelled = True
            errors.append("cancelled")
        except Exception as exc:  # noqa: BLE001
            if not errors:
                errors.append(str(exc))
        finally:
            with child_lock:
                for proc in child_processes:
                    if proc.poll() is None:
                        with contextlib.suppress(Exception):
                            proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=5)
            for path in (partial_output, video_only):
                with contextlib.suppress(OSError):
                    self._remove_partial(path)

        elapsed = time.perf_counter() - start_all
        diagnostics = {
            "queue_size": self.queue_size,
            "input_metadata": metadata,
            "output_metadata": output_metadata,
            "queue_stats": {"decode": decode_stats.__dict__, "process": process_stats.__dict__, "encode": encode_stats.__dict__},
            "timers": {name: timer.summary() for name, timer in timers.items()},
            "audio_strategy": "stream_copy_without_truncating_video" if audio_stream is not None and copy_audio else "no_audio",
            "disk_space_estimate": disk_estimate,
            "encoded_frames": encoded_count,
            "partial_paths_removed": not partial_output.exists() and not video_only.exists(),
            "processor": processor_diagnostics() if processor_diagnostics else {},
            "commands": commands,
            "encoder_input_pixel_format": "rgb24",
            "encoder_normalization": "matches PNG Compatibility RGB decode path",
        }
        return DisklessVideoResult(
            output_path=str(output_path),
            elapsed_ms=elapsed * 1000.0,
            fps=(encoded_count / elapsed) if elapsed > 0 else 0.0,
            frame_count=encoded_count,
            errors=errors,
            diagnostics=diagnostics,
            cancelled=was_cancelled,
        )

    def restore_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        model_name: str = "codeformer",
        fidelity: float = 0.75,
        visibility: float = 1.0,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        progress_every: int = 5,
        copy_audio: bool = True,
        requested_backend: str = "Automatic",
    ) -> DisklessVideoResult:
        from core.video_workload import VideoBackend, VideoWorkloadRequest, resolve_video_workload

        input_path = Path(input_path)
        output_path = Path(output_path)
        supported, reason, _ = self.preflight(input_path)
        if input_path.exists():
            diskless_estimate = self.estimate_disk_space(input_path, output_path, backend="diskless")
            compatibility_estimate = self.estimate_disk_space(input_path, output_path, backend="png")
        else:
            diskless_estimate = {"required_bytes": 0, "formula": "input missing"}
            compatibility_estimate = {"required_bytes": 0, "formula": "input missing"}
        plan = resolve_video_workload(
            VideoWorkloadRequest(restoration=True, restoration_model=model_name),
            requested_backend,
            diskless_supported=supported,
            diskless_reason=reason,
            diskless_disk_estimate=diskless_estimate,
            compatibility_disk_estimate=compatibility_estimate,
        )
        if plan.selected_backend is not VideoBackend.DISKLESS:
            message = f"resolved to {plan.selected_backend.value}: {plan.fallback_reason or 'requested policy'}"
            return DisklessVideoResult(
                output_path=str(output_path),
                elapsed_ms=0.0,
                fps=0.0,
                frame_count=0,
                errors=[message],
                fallback_reason=message,
                diagnostics={"workload_plan": plan.to_dict()},
            )
        restorer = FaceRestorer(use_gpu=torch.cuda.is_available())
        restorer._ensure_model(model_name)
        try:
            result = self.process_video(
                input_path,
                output_path,
                frame_processor=lambda frame, _index, _pts: restorer.restore(
                    frame, model_name=model_name, fidelity=fidelity, visibility=visibility, only_on_swapped=False
                ),
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                progress_every=progress_every,
                copy_audio=copy_audio,
            )
            result.diagnostics["workload_plan"] = plan.to_dict()
            return result
        finally:
            restorer.unload()


class VideoCancelled(RuntimeError):
    pass


def compatibility_fallback_reason(exc: Exception | str) -> str:
    return f"Diskless Fast unavailable, falling back to PNG Compatibility: {exc}"
