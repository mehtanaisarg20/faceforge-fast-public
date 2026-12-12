from __future__ import annotations

import os
import subprocess

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

import shutil
from pathlib import Path
from typing import Any

import ffmpeg
import cv2
import torch

from core.utils import BASE_DIR, TEMP_DIR, get_logger, sanitize_name


def get_sample_frame_indexes(total_frames: int, count: int = 5) -> list[int]:
    """
    Return evenly spaced preview sample indexes while avoiding frame 0.

    The distribution always reaches into the first and last ~10% of the video
    so the user gets an early and late quality check before the full run.
    """
    if total_frames <= 1 or count <= 0:
        return [0] if total_frames > 0 else []
    step = max(total_frames // (count + 1), 1)
    indexes = [min(total_frames - 1, step * (i + 1)) for i in range(count)]
    indexes = [max(1, index) for index in indexes]
    if total_frames > 10:
        indexes[0] = max(1, int(total_frames * 0.1))
        indexes[-1] = min(total_frames - 1, max(indexes[0], int(total_frames * 0.9)))
    deduped: list[int] = []
    for index in indexes:
        if index not in deduped:
            deduped.append(index)
    return deduped


class VideoProcessor:
    def __init__(self) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self.ffmpeg_cmd = self._resolve_binary("ffmpeg")
        self.ffprobe_cmd = self._resolve_binary("ffprobe")
        self._encoders_cache: str | None = None

    def extract_frames(self, video_path: str, *, job_key: str | None = None) -> dict[str, Any]:
        info = self.get_video_info(video_path)
        video_name_stem = sanitize_name(job_key or Path(video_path).stem, fallback="video")
        temp_dir = TEMP_DIR / video_name_stem
        frames_dir = temp_dir / "frames"
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

        frame_pattern = str(frames_dir / "frame_%06d.png")
        self._ensure_binaries()
        try:
            if torch.cuda.is_available() and self._has_ffmpeg_hwaccel("cuda"):
                ffmpeg.input(
                    video_path,
                    hwaccel="cuda",
                    hwaccel_output_format="cuda",
                ).output(frame_pattern, start_number=0).overwrite_output().run(
                    quiet=True,
                    cmd=self.ffmpeg_cmd,
                )
            else:
                raise RuntimeError("cuda hwaccel unavailable")
        except Exception:
            ffmpeg.input(video_path).output(frame_pattern, start_number=0).overwrite_output().run(
                quiet=True,
                cmd=self.ffmpeg_cmd,
            )

        audio_path: str | None = None
        if info["has_audio"]:
            audio_path = str(temp_dir / "audio.aac")
            ffmpeg.input(video_path).output(audio_path, acodec="aac", vn=None).overwrite_output().run(
                quiet=True,
                cmd=self.ffmpeg_cmd,
            )

        frame_paths = sorted(str(path) for path in frames_dir.glob("frame_*.png"))
        decoded_width, decoded_height = info["width"], info["height"]
        if frame_paths:
            sample = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
            if sample is not None:
                decoded_height, decoded_width = sample.shape[:2]
        return {
            "frames_dir": str(frames_dir),
            "frame_paths": frame_paths,
            "fps": info["fps"],
            "total_frames": len(frame_paths),
            "width": decoded_width,
            "height": decoded_height,
            "audio_path": audio_path,
            "has_audio": info["has_audio"],
        }

    def extract_frame_range(
        self,
        video_path: str,
        *,
        start_frame: int,
        frame_count: int,
        job_key: str,
    ) -> dict[str, Any]:
        """Decode an exact frame-index range without retaining the rest of the video."""
        if start_frame < 0 or frame_count <= 0:
            raise ValueError("start_frame must be non-negative and frame_count must be positive")
        info = self.get_video_info(video_path)
        temp_dir = TEMP_DIR / sanitize_name(job_key, fallback="video_chunk")
        frames_dir = temp_dir / "frames"
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_pattern = str(frames_dir / "frame_%06d.png")
        end_frame = start_frame + frame_count - 1
        select_filter = f"between(n\\,{start_frame}\\,{end_frame})"
        self._ensure_binaries()
        completed = subprocess.run(
            [
                self.ffmpeg_cmd or "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostats",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"select={select_filter}",
                "-fps_mode",
                "vfr",
                "-start_number",
                "0",
                frame_pattern,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"FFmpeg chunk extraction failed: {completed.stderr[-1200:]}")
        frame_paths = sorted(str(path) for path in frames_dir.glob("frame_*.png"))
        if not frame_paths:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"No frames decoded for range {start_frame}-{end_frame}")
        sample = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
        if sample is None:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"Could not read the first decoded frame for range {start_frame}-{end_frame}")
        decoded_height, decoded_width = sample.shape[:2]
        return {
            "frames_dir": str(frames_dir),
            "frame_paths": frame_paths,
            "fps": info["fps"],
            "total_frames": len(frame_paths),
            "width": decoded_width,
            "height": decoded_height,
            "audio_path": None,
            "has_audio": info["has_audio"],
            "job_key": job_key,
        }

    def concat_video_segments(
        self,
        segment_paths: list[str | Path],
        source_video: str | Path,
        output_path: str | Path,
        *,
        include_audio: bool,
    ) -> str:
        """Losslessly concatenate equally encoded segments and mux source audio once."""
        if not segment_paths:
            raise ValueError("At least one video segment is required")
        self._ensure_binaries()
        output_path = Path(output_path)
        manifest = output_path.with_suffix(output_path.suffix + ".concat.txt")
        lines = []
        for value in segment_paths:
            segment = Path(value).resolve()
            escaped = segment.as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        command = [
            self.ffmpeg_cmd or "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest),
        ]
        if include_audio:
            command.extend(["-i", str(source_video), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac"])
        else:
            command.extend(["-map", "0:v:0", "-c:v", "copy"])
        command.extend(["-movflags", "+faststart", str(output_path)])
        try:
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"FFmpeg segment stitching failed: {completed.stderr[-1200:]}")
        finally:
            manifest.unlink(missing_ok=True)
        return str(output_path)

    def assemble_video(
        self,
        frame_dir: str,
        audio_path: str | None,
        output_path: str,
        fps: float,
        encoder: str = "libx264",
        quality: int = 18,
    ) -> str:
        frame_pattern = str(Path(frame_dir) / "frame_%06d.png")
        self._ensure_binaries()
        video_stream = ffmpeg.input(frame_pattern, framerate=fps)
        resolved_encoder, output_kwargs = self._encoder_kwargs(encoder, quality)
        output_kwargs["r"] = fps
        if audio_path and Path(audio_path).exists():
            audio_stream = ffmpeg.input(audio_path)
            ffmpeg.output(video_stream, audio_stream, output_path, acodec="aac", **output_kwargs).overwrite_output().run(
                quiet=True,
                cmd=self.ffmpeg_cmd,
            )
        else:
            ffmpeg.output(video_stream, output_path, **output_kwargs).overwrite_output().run(
                quiet=True,
                cmd=self.ffmpeg_cmd,
            )
        self.logger.info("Assembled video with encoder: %s", resolved_encoder)
        return output_path

    def get_video_info(self, video_path: str) -> dict[str, Any]:
        self._ensure_binaries()
        probe = ffmpeg.probe(video_path, cmd=self.ffprobe_cmd)
        video_stream = next((stream for stream in probe["streams"] if stream.get("codec_type") == "video"), None)
        if video_stream is None:
            raise ValueError("Input file does not contain a video stream.")
        audio_stream = next((stream for stream in probe["streams"] if stream.get("codec_type") == "audio"), None)
        fps = self._parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1")
        duration = float(video_stream.get("duration") or probe.get("format", {}).get("duration") or 0.0)
        total_frames = int(video_stream.get("nb_frames") or round(duration * fps) or 0)
        return {
            "fps": fps,
            "duration": duration,
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "codec": video_stream.get("codec_name", "unknown"),
            "has_audio": audio_stream is not None,
            "total_frames": total_frames,
        }

    def count_video_frames(self, video_path: str | Path) -> int:
        """Count decoded video frames for chunk boundaries, including VFR inputs."""
        self._ensure_binaries()
        completed = subprocess.run(
            [
                self.ffprobe_cmd or "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"FFprobe frame count failed: {completed.stderr[-1200:]}")
        try:
            count = int(completed.stdout.strip().splitlines()[0])
        except (ValueError, IndexError) as exc:
            raise RuntimeError("FFprobe did not return a decoded frame count") from exc
        if count <= 0:
            raise RuntimeError("Input video has no decodable frames")
        return count

    def cleanup_temp(self, video_name: str) -> None:
        target = TEMP_DIR / sanitize_name(video_name, fallback="video")
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    @staticmethod
    def _parse_fps(rate: str) -> float:
        if "/" not in rate:
            return float(rate)
        num, den = rate.split("/", 1)
        denominator = float(den) if float(den) != 0 else 1.0
        return float(num) / denominator

    @staticmethod
    def _resolve_binary(name: str) -> str | None:
        local_path = BASE_DIR / "ffmpeg" / "bin" / f"{name}.exe"
        if local_path.exists():
            return str(local_path)
        return shutil.which(name)

    def _ensure_binaries(self) -> None:
        if self.ffmpeg_cmd and self.ffprobe_cmd:
            return
        raise FileNotFoundError(
            "FFmpeg is missing. Install ffmpeg and ffprobe on PATH or place them in the app's ffmpeg/bin folder."
        )

    def _encoder_kwargs(self, encoder: str, quality: int) -> tuple[str, dict[str, Any]]:
        normalized = str(encoder).strip().lower()
        preferred = normalized
        if torch.cuda.is_available():
            if normalized == "libx264" and self._has_ffmpeg_encoder("h264_nvenc"):
                preferred = "h264_nvenc"
            elif normalized == "libx265" and self._has_ffmpeg_encoder("hevc_nvenc"):
                preferred = "hevc_nvenc"

        if preferred == "h264_nvenc":
            return preferred, {
                "vcodec": "h264_nvenc",
                "pix_fmt": "yuv420p",
                "preset": "p5",
                "cq": int(quality),
                "rc": "vbr",
            }
        if preferred == "hevc_nvenc":
            return preferred, {
                "vcodec": "hevc_nvenc",
                "pix_fmt": "yuv420p",
                "preset": "p5",
                "cq": int(quality),
                "rc": "vbr",
            }
        return normalized, {"vcodec": normalized, "pix_fmt": "yuv420p", "crf": int(quality)}

    def _has_ffmpeg_encoder(self, encoder_name: str) -> bool:
        try:
            if self._encoders_cache is None:
                self._encoders_cache = subprocess.run(
                    [self.ffmpeg_cmd or "ffmpeg", "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.lower()
            return encoder_name.lower() in self._encoders_cache
        except Exception:
            return False

    def _has_ffmpeg_hwaccel(self, hwaccel_name: str) -> bool:
        try:
            output = subprocess.run(
                [self.ffmpeg_cmd or "ffmpeg", "-hide_banner", "-hwaccels"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.lower()
            return hwaccel_name.lower() in output
        except Exception:
            return False
