from __future__ import annotations

import os
import sys
import re

# === LOCK ALL PATHS TO G:\ DRIVE - must be before any other imports ===
BASE = os.environ.get("FACEFORGE_BASE", "G:/FaceForge_PerformanceLab").replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{BASE}/models/insightface"
os.environ["HF_HOME"] = f"{BASE}/.cache/huggingface"
os.environ["HUGGINGFACE_HUB_CACHE"] = f"{BASE}/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = f"{BASE}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{BASE}/.cache/torch"
os.environ["XDG_CACHE_HOME"] = f"{BASE}/.cache"
os.environ["PIP_CACHE_DIR"] = f"{BASE}/.cache/pip"
os.environ["GRADIO_TEMP_DIR"] = f"{BASE}/temp"
os.environ["TMPDIR"] = f"{BASE}/temp"
os.environ["TEMP"] = f"{BASE}/temp"
os.environ["TMP"] = f"{BASE}/temp"

base_executable = getattr(sys, "_base_executable", "") or sys.executable
if not sys.prefix.lower().startswith("g:") or not str(base_executable).lower().startswith("g:"):
    print(f"WARNING: Not running from G:\\ venv. Current Python: {sys.executable}")
    print(f"WARNING: Base Python runtime: {base_executable}")
    print("Run via run.bat after migrating Python to G: to ensure full isolation.")

for d in [
    f"{BASE}/models/insightface/models",
    f"{BASE}/models/facerestore_models",
    f"{BASE}/models/reactor/faces",
    f"{BASE}/models/reswapper",
    f"{BASE}/inputs",
    f"{BASE}/outputs",
    f"{BASE}/temp",
    f"{BASE}/.cache/huggingface",
    f"{BASE}/.cache/torch",
    f"{BASE}/.cache/pip",
]:
    os.makedirs(d, exist_ok=True)

import json
import inspect
import socket
import shutil
import threading
import time
import uuid
import warnings
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from gradio_client import utils as gradio_client_utils

from core.face_analyzer import FaceAnalyzer
from core.face_model_builder import FaceModelBuilder
from core.face_restorer import FaceRestorer
from core.face_swapper import FaceSwapper
from core.face_tracker import FaceTracker
from core.static_expression import StaticExpressionProcessor, StaticExpressionReferenceError
from core.expression_suppressor import ExpressionSuppressor
from core.swap_assignment import SwapAssignment
from core.utils import (
    BASE_DIR,
    FACE_MODELS_DIR,
    FACERESTORE_DIR,
    INSIGHTFACE_DIR,
    INPUTS_DIR,
    OUTPUTS_DIR,
    TEMP_DIR,
    clear_directory_contents,
    copy_to_workspace,
    device_summary,
    get_logger,
    image_read_bgr,
    image_write_bgr,
    sanitize_name,
)
from core.task_queue import task_queue, TaskStatus
from core.video_processor import VideoProcessor
from core.video_diskless_backend import DisklessVideoBackend
from core.video_restoration_service import VideoRestorationService
from core.video_swap_frame_processor import VideoFrameCancelled, VideoSwapFrameProcessor, VideoSwapFrameSettings
from core.video_workload import VideoBackend, VideoWorkloadRequest, resolve_video_workload
from core.video_sampler import VideoSampler

LOGGER = get_logger("FaceForgeUI")
FIRST_RUN_FILE = BASE_DIR / ".first_run"
LAST_SETTINGS_FILE = BASE_DIR / "last_settings.json"
APP_VERSION = "FaceForge 1.0"
MAX_MULTI_ASSIGNMENTS = 8
_original_gradio_get_type = gradio_client_utils.get_type
_original_json_schema_to_python_type = gradio_client_utils._json_schema_to_python_type


def _safe_gradio_get_type(schema):
    if isinstance(schema, bool):
        return {}
    return _original_gradio_get_type(schema)


def _safe_json_schema_to_python_type(schema, defs):
    if isinstance(schema, bool):
        return "Any"
    return _original_json_schema_to_python_type(schema, defs)


gradio_client_utils.get_type = _safe_gradio_get_type
gradio_client_utils._json_schema_to_python_type = _safe_json_schema_to_python_type
EMPTY_MODEL_MESSAGE = "No face models yet — go to the 🧬 Build Face Model tab first"

warnings.filterwarnings(
    "ignore",
    message="You are using `torch.load` with `weights_only=False`",
    category=FutureWarning,
)


def encode_preview_frame(frame_bgr: np.ndarray, max_width: int = 480) -> str:
    preview = frame_bgr
    height, width = preview.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        preview = cv2.resize(preview, (max_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        raise ValueError("Failed to encode preview frame.")
    import base64

    return base64.b64encode(buffer).decode("utf-8")


def decode_preview_frame(preview_b64: str | None) -> np.ndarray | None:
    if not preview_b64:
        return None
    import base64

    buffer = np.frombuffer(base64.b64decode(preview_b64), dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None:
        return None
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def preview_reader_thread(
    get_latest_path,
    preview_state: dict[str, Any],
    state_lock: threading.Lock,
    stop_event: threading.Event,
    interval_seconds: float = 4.0,
) -> None:
    last_path_shown = ""
    while not stop_event.is_set():
        stop_event.wait(timeout=interval_seconds)
        if stop_event.is_set():
            break
        try:
            path = str(get_latest_path() or "")
            if not path or path == last_path_shown:
                continue
            frame = cv2.imread(path)
            if frame is None:
                continue
            encoded = encode_preview_frame(frame, max_width=480)
            with state_lock:
                preview_state["b64"] = encoded
                preview_state["frame_path"] = path
            last_path_shown = path
        except Exception:
            # Preview failures must never stop the main processing path.
            continue


@dataclass
class SavedSettings:
    swap_model: str = "inswapper_128"
    enable_restore: bool = True
    restore_model: str = "CodeFormer (Best Quality)"
    fidelity: float = 0.75
    restore_visibility: float = 1.0
    crf: int = 18
    encoder: str = "libx264 (best compatibility)"
    swap_strength: float = 1.0
    keep_original_eyes: bool = True
    preserve_obstructions: bool = False
    use_texture_bank: bool = False
    texture_transfer_strength: float = 0.35
    retarget_eye_motion: bool = False
    eye_motion_strength: float = 0.85
    video_backend: str = "Automatic"
    video_mode: str = "Simple Mode (one face only)"
    source_type: str = "Use a Face Model (recommended)"
    face_model_name: str = ""
    swap_all: bool = False
    target_indexes: str = "0"
    gender_filter: str = "All faces"
    blend_mode: str = "CodeFormer — sharpen and enhance (may remove wrinkles)"
    colour_match_strength: float = 0.8
    sharpen_strength: float = 0.3
    low_vram_mode: bool = False
    restoration_backend: str = "Automatic"


def safe_call(default_message: str):
    def decorator(func):
        if inspect.isgeneratorfunction(func):
            def generator_wrapper(*args, **kwargs):
                try:
                    generator = func(*args, **kwargs)
                    while True:
                        try:
                            yield next(generator)
                        except StopIteration:
                            return
                except gr.Error:
                    raise
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("%s failed", func.__name__)
                    raise gr.Error(map_exception_to_message(exc, default_message))

            return generator_wrapper

        def regular_wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except gr.Error:
                raise
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("%s failed", func.__name__)
                raise gr.Error(map_exception_to_message(exc, default_message))

        return regular_wrapper

    return decorator


def map_exception_to_message(exc: Exception, fallback: str) -> str:
    text = str(exc).lower()
    if "no face detected" in text:
        return (
            "We couldn't find a face in this photo or frame. "
            "Try a clearer image where the face is larger, well lit, and facing forward."
        )
    if "cuda out of memory" in text or "out of memory" in text:
        return (
            "Your GPU ran out of memory. Try closing other GPU-heavy apps, "
            "turning on Low VRAM Mode in Settings, or processing a shorter video first."
        )
    if "file not found" in text or "missing" in text:
        if "ffmpeg" in text or "ffprobe" in text:
            return (
                "FFmpeg is missing, so FaceForge cannot read or save videos yet. "
                "Run setup.bat again, or place ffmpeg.exe and ffprobe.exe in G:/FaceForge/ffmpeg/bin/."
            )
        return (
            "A required model file is missing from G:/FaceForge/models/. "
            "Go to Settings and click Re-check All Models."
        )
    if "onnxruntime" in text:
        return (
            "The face swap engine had an error. Try the action again. "
            "If it keeps happening, go to Settings and click Re-check All Models."
        )
    return fallback


def load_settings() -> SavedSettings:
    if not LAST_SETTINGS_FILE.exists():
        return SavedSettings()
    try:
        data = json.loads(LAST_SETTINGS_FILE.read_text(encoding="utf-8"))
        defaults = SavedSettings()
        for field_name in defaults.__dataclass_fields__:
            if field_name in data:
                setattr(defaults, field_name, data[field_name])
        return defaults
    except Exception:  # noqa: BLE001
        LOGGER.exception("Failed to load last settings")
        return SavedSettings()


_settings_lock = threading.Lock()


def save_settings(data: dict[str, Any]) -> None:
    """Merge and atomically persist settings so partial UI snapshots do not erase other controls."""
    with _settings_lock:
        current: dict[str, Any] = {}
        if LAST_SETTINGS_FILE.exists():
            try:
                loaded = json.loads(LAST_SETTINGS_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    current.update(loaded)
            except Exception:  # noqa: BLE001
                LOGGER.exception("Failed to merge existing settings; writing a fresh snapshot")
        current.update(data)
        temp_path = LAST_SETTINGS_FILE.with_name(f".{LAST_SETTINGS_FILE.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
            os.replace(temp_path, LAST_SETTINGS_FILE)
        finally:
            temp_path.unlink(missing_ok=True)


def prepare_queued_media(
    source_path: str | Path,
    requested_output_name: str,
    operation: str,
    detail: str,
    output_suffix: str,
) -> tuple[Path, str]:
    """Stage queue input durably and return a readable collision-proof output stem."""
    source = Path(source_path)
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Queued input is unavailable: {source}")

    source_stem = sanitize_name(source.stem, fallback="video")[:60]
    operation_part = sanitize_name(operation, fallback="processed")[:32]
    detail_part = sanitize_name(detail, fallback="default")[:48]
    requested = sanitize_name(Path(str(requested_output_name or "")).stem, fallback="")[:80]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for _ in range(10):
        token = uuid.uuid4().hex[:8]
        base = requested or f"{source_stem}_{operation_part}_{detail_part}"
        output_stem = sanitize_name(f"{base}_{stamp}_{token}", fallback=f"faceforge_{token}")
        output_path = OUTPUTS_DIR / f"{output_stem}{output_suffix}"
        staged_name = f"{source_stem}_queued_{stamp}_{token}{source.suffix.lower()}"
        staged_path = INPUTS_DIR / staged_name
        if not output_path.exists() and not staged_path.exists():
            return copy_to_workspace(source, INPUTS_DIR, staged_name), output_stem
    raise RuntimeError("Could not allocate a unique queue filename")


def find_open_port(preferred: int = 7860, attempts: int = 20) -> int:
    for port in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise OSError(f"Could not find an open port between {preferred} and {preferred + attempts - 1}.")


class FaceForgeUI:
    def __init__(self) -> None:
        self.video_processor = VideoProcessor()
        self.video_sampler = VideoSampler()
        self.last_settings = load_settings()
        self.cancel_event = threading.Event()
        self._analyzers: dict[bool, FaceAnalyzer] = {}
        self.preview_state_lock = threading.Lock()
        self.preview_state: dict[str, Any] = {
            "b64": None,
            "frame_path": "",
            "before_b64": None,
            "after_b64": None,
            "sample_frame_index": 0,
            "total": 0,
        }
        self.preview_stop_event: threading.Event | None = None
        self.latest_preview_frame_path: str = ""
        self.cached_photo_uploads: list[str] = []
        self.last_presented_video_task_id: str = ""
        self.last_presented_restoration_task_id: str = ""
        self.restoration_job_details: dict[str, dict[str, Any]] = {}

    def use_gpu(self) -> bool:
        return torch.cuda.is_available()

    @staticmethod
    def _restore_model_key(text: str) -> str:
        label = str(text or "").strip()
        if label.startswith("GPEN"):
            return "gpen"
        if label.startswith("GFPGAN"):
            return "gfpgan"
        return "codeformer"

    @staticmethod
    def _normalize_uploaded_paths(files: Any) -> list[str]:
        if not files:
            return []
        if not isinstance(files, list):
            files = [files]
        paths: list[str] = []
        for item in files:
            if item is None:
                continue
            if isinstance(item, str):
                paths.append(item)
                continue
            if isinstance(item, dict):
                maybe_path = item.get("path") or item.get("name")
                if maybe_path:
                    paths.append(str(maybe_path))
                continue
            maybe_name = getattr(item, "name", None)
            if maybe_name:
                paths.append(str(maybe_name))
                continue
            maybe_path = getattr(item, "path", None)
            if maybe_path:
                paths.append(str(maybe_path))
        return [path for path in paths if path]

    @staticmethod
    def _folder_images(folder_path: str) -> list[str]:
        folder = Path((folder_path or "").strip())
        if not folder_path or not folder.exists() or not folder.is_dir():
            return []
        image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        photo_paths: list[str] = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in image_exts:
                continue
            photo_paths.append(str(path))
        return photo_paths

    def sync_uploaded_paths(
        self,
        photo_files: Any,
        model_name: str,
        folder_path: str = "",
    ) -> tuple[list[str], list[str], str, gr.Button]:
        folder_photos = self._folder_images(folder_path)
        normalized_photos = folder_photos or self._normalize_uploaded_paths(photo_files)
        self.cached_photo_uploads = list(normalized_photos)
        gallery, stats = self.preview_uploaded_faces(normalized_photos)
        button_update = self.update_build_button(normalized_photos, model_name)
        return normalized_photos, gallery, stats, button_update

    def _resolve_build_uploads(
        self,
        photo_files: Any,
        photo_state: Any = None,
        folder_path: str = "",
    ) -> list[str]:
        folder_photos = self._folder_images(folder_path)
        normalized_photos = folder_photos or self._normalize_uploaded_paths(photo_files)
        if not normalized_photos:
            normalized_photos = self._normalize_uploaded_paths(photo_state)
        if not normalized_photos:
            normalized_photos = list(self.cached_photo_uploads)
        return normalized_photos

    def get_analyzer(self) -> FaceAnalyzer:
        use_gpu = self.use_gpu()
        if use_gpu not in self._analyzers:
            self._analyzers[use_gpu] = FaceAnalyzer(use_gpu=use_gpu)
        return self._analyzers[use_gpu]

    def get_status_bar(self) -> str:
        now = datetime.now().strftime("%Y-%m-%d %I:%M %p")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            gpu_badge = self._badge(f"{props.name} Ready ({vram_gb:.1f} GB)", "#3fb950")
        else:
            gpu_badge = self._badge("No GPU - CPU Mode (slow)", "#f85149")
        return f"""
        <div class="system-status-bar">
            <div>{gpu_badge}</div>
            <div>{self._badge(APP_VERSION, '#00d084')} {self._badge(now, '#30363d')}</div>
            <div>{self._badge('Need Help? Open the welcome guide below', '#58a6ff')}</div>
        </div>
        """

    def get_top_tab_status(self, tab_name: str) -> str:
        model_count = len(self.list_model_names())
        if tab_name == "build":
            if model_count == 0:
                return self._banner("warning", "No face models yet — build one to get started")
            return self._banner("success", f"You have {model_count} face model(s) ready to use")
        if tab_name == "test":
            return self._banner("info", "Test on one image first. It is the fastest way to confirm your settings.")
        if tab_name == "video":
            return self._banner("info", "Video processing can take several minutes. Testing on a photo first is recommended.")
        return self._banner("info", "Use this page to check what is installed, what is missing, and how to fix common problems.")

    def list_model_names(self) -> list[str]:
        return sorted(path.name for path in FACE_MODELS_DIR.glob("*.safetensors") if path.is_file())

    def dropdown_choices(self) -> list[str]:
        models = self.list_model_names()
        return models if models else [EMPTY_MODEL_MESSAGE]

    def models_table(self) -> pd.DataFrame:
        rows: list[dict[str, str]] = []
        builder = FaceModelBuilder(self.get_analyzer())
        for path in sorted(FACE_MODELS_DIR.glob("*.safetensors")):
            stat = path.stat()
            created = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            info = builder.read_face_model_info(path)
            rows.append(
                {
                    "Model Name": path.stem,
                    "Photos Used": str(info.get("count", "?")),
                    "Texture Bank": "Yes" if int(info.get("texture_count", 0) or 0) > 0 else "No",
                    "Created": created,
                    "File Size": self._human_size(stat.st_size),
                }
            )
        return pd.DataFrame(rows, columns=["Model Name", "Photos Used", "Texture Bank", "Created", "File Size"])

    def refresh_dropdown(self) -> tuple[gr.Dropdown, gr.Dropdown, str, str, pd.DataFrame]:
        models = self.list_model_names()
        build_status = self.get_top_tab_status("build")
        table = self.models_table()
        if models:
            return (
                gr.Dropdown(choices=models, value=models[0], interactive=True),
                gr.Dropdown(choices=models, value=models[0], interactive=True),
                build_status,
                "",
                table,
            )
        placeholder = [EMPTY_MODEL_MESSAGE]
        return (
            gr.Dropdown(choices=placeholder, value=EMPTY_MODEL_MESSAGE, interactive=False),
            gr.Dropdown(choices=placeholder, value=EMPTY_MODEL_MESSAGE, interactive=False),
            build_status,
            "<div class='warning-box'>No face models yet — go to the 🧬 Build Face Model tab first.</div>",
            table,
        )

    def update_build_button(self, files: list[str] | None, model_name: str):
        has_files = bool(self._normalize_uploaded_paths(files))
        has_name = bool((model_name or "").strip())
        text = "🧬 Build Face Model"
        if not has_files:
            text = "🧬 Build Face Model (upload photos first)"
        elif not has_name:
            text = "🧬 Build Face Model (enter a name before clicking)"
        return gr.update(value=text, interactive=True)

    @safe_call("We couldn't prepare the photo preview. Try uploading the photos again.")
    def preview_uploaded_faces(self, files: list[str] | None) -> tuple[list[str], str]:
        normalized_files = self._normalize_uploaded_paths(files)
        if not normalized_files:
            return [], "<p style='color:#888'>Upload photos to see detected faces</p>"
        analyzer = self.get_analyzer()
        builder = FaceModelBuilder(analyzer)
        previews = builder.get_model_preview(normalized_files)
        found = len(previews)
        total = len(normalized_files)
        missed = total - found
        preview_dir = TEMP_DIR / "build_face_previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        clear_directory_contents(preview_dir)
        gallery: list[str] = []
        for index, image in enumerate(previews):
            preview_path = preview_dir / f"preview_{index:02d}.jpg"
            cv2.imwrite(str(preview_path), image)
            gallery.append(str(preview_path))
        if missed == 0:
            stats = f"<span class='good-text'>✓ Found faces in {found}/{total} photos</span>"
        else:
            stats = (
                f"<span class='good-text'>✓ Found faces in {found}/{total} photos</span> · "
                f"<span class='bad-text'>{missed} photo(s) had no face detected</span>"
            )
        return gallery, f"<div class='stats-box'>{stats}</div>"

    @safe_call("We couldn't build the face model. Check your photos and try again.")
    def build_face_model(
        self,
        files: list[str] | None,
        model_name: str,
        blend_method: str,
        face_index: float,
        progress=gr.Progress(),
    ) -> Iterator[tuple[str, str, pd.DataFrame, str, gr.Button, gr.HTML]]:
        files = self._normalize_uploaded_paths(files)
        if not files:
            raise gr.Error("Please upload some photos first.")
        if not model_name.strip():
            raise gr.Error("Please give your face model a name first.")

        yield (
            self._build_status_html("🔍 Preparing your photos..."),
            "Getting ready...",
            self.models_table(),
            self.get_top_tab_status("build"),
            gr.Button(value="🧬 Building Face Model...", interactive=False, variant="primary", size="lg"),
            gr.HTML(value=self._banner("info", "Building your face model now. This usually takes a few seconds.")),
        )

        copied_paths = [
            str(copy_to_workspace(file_path, INPUTS_DIR, f"face_model_source_{index:02d}{Path(file_path).suffix}"))
            for index, file_path in enumerate(files)
        ]
        analyzer = self.get_analyzer()
        builder = FaceModelBuilder(analyzer)
        log_lines: list[str] = []
        total = len(copied_paths)

        def callback(current: int, total_count: int) -> None:
            progress(current / max(total_count, 1), desc=f"Analyzing photo {current} of {total_count}")
            log_lines.append(f"Analyzing photo {current} of {total_count}...")

        method = self._normalize_blend_method(blend_method)
        embedding, saved_path = builder.build_from_images(
            copied_paths,
            model_name=model_name,
            compute_method=method,
            face_index=int(face_index),
            save=True,
            progress_callback=callback,
        )
        used_count = self._read_metadata_count(Path(saved_path))
        skipped = max(total - int(used_count), 0) if str(used_count).isdigit() else "?"
        final_log = "\n".join(log_lines[-min(len(log_lines), 8) :])
        final_status = (
            "✅ Face model built successfully!<br>"
            f"Used <b>{used_count}</b> photo(s) and skipped <b>{skipped}</b>.<br>"
            f"Saved as <code>{Path(saved_path).name}</code>"
        )
        build_html = (
            f"✓ Extracted face from {used_count} photo(s), skipped {skipped}<br>"
            f"🔀 Blending face information using {method.title()}<br>"
            f"💾 Saving to {saved_path}<br>"
            f"✅ Finished. Final face vector size: {embedding.shape[0]}"
        )
        yield (
            self._build_status_html(build_html),
            final_log,
            self.models_table(),
            self.get_top_tab_status("build"),
            gr.Button(value="🧬 Build Face Model", interactive=True, variant="primary", size="lg"),
            gr.HTML(value=self._banner("success", f"Face model '{Path(saved_path).stem}' is ready to use.")),
        )

    @safe_call("We couldn't build the face model. Check your photos and try again.")
    def build_face_model_from_ui(
        self,
        photo_files: Any,
        photo_state: Any,
        folder_path: str,
        model_name: str,
        blend_method: str,
        face_index: float,
        progress=gr.Progress(),
    ) -> Iterator[tuple[str, str, pd.DataFrame, str, gr.Button, gr.HTML]]:
        resolved_files = self._resolve_build_uploads(
            photo_files,
            photo_state,
            folder_path,
        )
        yield from self.build_face_model(
            resolved_files,
            model_name,
            blend_method,
            face_index,
            progress=progress,
        )

    @safe_call("We couldn't delete that face model. Check the name and try again.")
    def delete_face_model(self, model_name: str) -> tuple[pd.DataFrame, str, str]:
        name = sanitize_name((model_name or "").strip(), fallback="")
        if not name:
            return self.models_table(), self.get_top_tab_status("build"), self._banner("info", "Type the exact model name you want to delete, then click Delete.")
        path = FACE_MODELS_DIR / f"{name}.safetensors"
        if not path.exists():
            raise gr.Error("We could not find that model name. Please copy the name exactly from the list above.")
        path.unlink(missing_ok=True)
        return self.models_table(), self.get_top_tab_status("build"), self._banner("success", f"Deleted face model '{name}'.")

    @safe_call("We couldn't test the image swap. Please try another photo.")
    def run_single_image_test(
        self,
        target_image_path: str | None,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_model_text: str,
        swap_strength: float,
        face_index_text: str,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model: str,
        fidelity: float,
        blend_mode_value: str,
        colour_match_strength_value: float,
        sharpen_strength_value: float,
        use_texture_bank: bool,
        texture_transfer_strength: float,
        swap_all: bool = False,
        gender_filter_text: str = "Any gender",
    ) -> tuple[np.ndarray | None, str, gr.Button]:
        if not target_image_path:
            raise gr.Error("Please upload the photo you want to change first.")
        target_index = self._parse_face_indexes(face_index_text)[0]
        gender_filter = self._normalize_gender_filter(gender_filter_text)
        analyzer = self.get_analyzer()
        target_bgr = image_read_bgr(target_image_path)
        target_faces = analyzer.get_faces(target_bgr)
        if not target_faces:
            raise gr.Error(
                "We couldn't find a face in the target photo. Try a clearer photo where the face is larger and facing forward."
            )
        source_data = self._resolve_source_data(
            source_type,
            face_model_name,
            source_image_path,
            analyzer,
        )
        embedding = source_data["embedding"]
        swap_model_key = self._normalize_swap_model(swap_model_text)
        swapper = FaceSwapper(swap_model_key, use_gpu=self.use_gpu())
        swapper.switch_model(swap_model_key)
        retarget_faces: list[Any] = []
        start = time.time()
        try:
            result_bgr, swapped_count = swapper.swap_video_frame(
                embedding,
                target_bgr,
                analyzer,
                target_face_indexes=[target_index],
                swap_all=bool(swap_all),
                swap_strength=swap_strength,
                gender_filter=gender_filter,
                preserve_original_eyes=keep_original_eyes,
            )
            if use_texture_bank and source_data.get("texture_bank") is not None:
                for swapped_face in swapper.last_swapped_faces:
                    result_bgr = swapper.apply_texture_bank_to_face(
                        result_bgr,
                        swapped_face,
                        source_data["texture_bank"],
                        strength=float(texture_transfer_strength),
                    )
            retarget_faces = list(swapper.last_swapped_faces)
        finally:
            swapper.unload()

        enhancement_name = "Off"
        if "Raw" in str(blend_mode_value):
            enhancement_name = "Raw"
        elif "DFL" in str(blend_mode_value):
            enhancement_name = "DFL Style"
            restorer = FaceRestorer(use_gpu=False)
            try:
                result_bgr = restorer.dfl_blend_multi(
                    swapped_frame=result_bgr,
                    original_frame=target_bgr,
                    analyzer=analyzer,
                    colour_match_strength=float(colour_match_strength_value),
                    sharpen_strength=float(sharpen_strength_value),
                )
            finally:
                restorer.unload()
        elif enable_restore:
            restore_model_key = self._restore_model_key(restore_model)
            enhancement_name = {"codeformer": "CodeFormer", "gfpgan": "GFPGAN", "gpen": "GPEN"}.get(
                restore_model_key,
                "CodeFormer",
            )
            restorer = FaceRestorer(use_gpu=self.use_gpu())
            try:
                result_bgr = restorer.restore(
                    result_bgr,
                    model_name=restore_model_key,
                    fidelity=fidelity,
                    visibility=1.0,
                    only_on_swapped=True,
                    preserve_eye_regions=keep_original_eyes or retarget_eye_motion,
                )
            finally:
                restorer.unload()
        if retarget_eye_motion and not keep_original_eyes:
            result_bgr = FaceSwapper.retarget_eye_motion_for_faces(
                target_bgr,
                result_bgr,
                retarget_faces,
                strength=float(eye_motion_strength),
            )
        if preserve_obstructions:
            result_bgr = FaceSwapper.restore_frame_occlusions(
                target_bgr,
                result_bgr,
                analyzer,
                target_face_indexes=[target_index],
                swap_all=bool(swap_all),
                gender_filter=gender_filter,
            )
        if keep_original_eyes:
            result_bgr = FaceSwapper.restore_frame_eyes(
                target_bgr,
                result_bgr,
                analyzer,
                target_face_indexes=[target_index],
                swap_all=bool(swap_all),
                gender_filter=gender_filter,
            )

        elapsed = time.time() - start
        stats = (
            f"<div class='stats-box good-text'>Swapped in {elapsed:.1f} seconds | "
            f"{len(target_faces)} face(s) found | {swapped_count} replaced | "
            f"Enhancement: {enhancement_name} | Original eyes: {'On' if keep_original_eyes else 'Off'} | "
            f"Obstructions: {'On' if preserve_obstructions else 'Off'} | "
            f"Texture bank: {'On' if (use_texture_bank and source_data.get('texture_bank') is not None) else 'Off'} | "
            f"Eye retarget: {'On' if retarget_eye_motion else 'Off'}</div>"
        )
        return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB), stats, gr.Button(value="🔄 Swap Face", interactive=True, variant="primary", size="lg")

    @safe_call("We couldn't add the image swap to the queue. Check the selected images and try again.")
    def add_image_swap_task(
        self,
        target_image_path: str | None,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_model_text: str,
        swap_strength: float,
        face_index_text: str,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model: str,
        fidelity: float,
        blend_mode_value: str,
        colour_match_strength_value: float,
        sharpen_strength_value: float,
        use_texture_bank: bool,
        texture_transfer_strength: float,
    ) -> tuple[str, list[list[Any]], dict[str, Any], dict[str, Any]]:
        if not target_image_path:
            raise gr.Error("Please upload the photo you want to change first.")
        target = Path(target_image_path)
        if not target.is_file():
            raise gr.Error("The target photo is no longer available. Upload it again and retry.")
        model_label = face_model_name if face_model_name and face_model_name != EMPTY_MODEL_MESSAGE else "photo"
        staged_target, output_name = prepare_queued_media(
            target,
            "",
            "image_faceswap",
            Path(str(model_label)).stem,
            ".png",
        )
        staged_source: Path | None = None
        source_for_task = source_image_path
        if source_type.startswith("Use a Source Photo"):
            if not source_image_path:
                staged_target.unlink(missing_ok=True)
                raise gr.Error("Please select a source photo first.")
            source = Path(source_image_path)
            try:
                staged_source = copy_to_workspace(
                    source,
                    INPUTS_DIR,
                    f"{output_name}_source_face{source.suffix.lower()}",
                )
            except Exception:
                staged_target.unlink(missing_ok=True)
                raise
            source_for_task = str(staged_source)

        def run_queued_image_swap(**kwargs) -> str:
            cancel_event = kwargs.pop("cancel_event", None)
            progress_callback = kwargs.pop("progress_callback", None)
            try:
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("cancelled")
                if progress_callback:
                    progress_callback("Swapping image face")
                result_rgb, _stats, _button = self.run_single_image_test(**kwargs)
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("cancelled")
                output_path = OUTPUTS_DIR / f"{output_name}.png"
                output_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
                if not cv2.imwrite(str(output_path), output_bgr):
                    raise RuntimeError(f"Could not save queued image result: {output_path}")
                if progress_callback:
                    progress_callback(f"Saved: {output_path.name}")
                return str(output_path)
            finally:
                staged_target.unlink(missing_ok=True)
                if staged_source is not None:
                    staged_source.unlink(missing_ok=True)

        try:
            task_id = task_queue.add_task(
                label=f"[Image] {target.name} → {output_name}.png",
                fn=run_queued_image_swap,
                target_image_path=str(staged_target),
                source_type=source_type,
                face_model_name=face_model_name,
                source_image_path=source_for_task,
                swap_model_text=swap_model_text,
                swap_strength=swap_strength,
                face_index_text=face_index_text,
                keep_original_eyes=keep_original_eyes,
                preserve_obstructions=preserve_obstructions,
                retarget_eye_motion=retarget_eye_motion,
                eye_motion_strength=eye_motion_strength,
                enable_restore=enable_restore,
                restore_model=restore_model,
                fidelity=fidelity,
                blend_mode_value=blend_mode_value,
                colour_match_strength_value=colour_match_strength_value,
                sharpen_strength_value=sharpen_strength_value,
                use_texture_bank=use_texture_bank,
                texture_transfer_strength=texture_transfer_strength,
            )
        except Exception:
            staged_target.unlink(missing_ok=True)
            if staged_source is not None:
                staged_source.unlink(missing_ok=True)
            raise
        return (
            f"Added to queue: {target.name} (ID: {task_id}).",
            self.refresh_queue_table(),
            gr.update(value=None, visible=False),
            gr.update(value=str(target), visible=True),
        )

    @safe_call("We couldn't batch swap the image folder. Check the folder path and try again.")
    def run_batch_image_swap(
        self,
        folder_path: str,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_model_text: str,
        swap_strength: float,
        face_index_text: str,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model: str,
        fidelity: float,
        blend_mode_value: str,
        colour_match_strength_value: float,
        sharpen_strength_value: float,
        use_texture_bank: bool,
        texture_transfer_strength: float,
        progress=gr.Progress(),
    ) -> tuple[str, gr.Button]:
        source_dir = Path(str(folder_path or "").strip())
        if not source_dir.exists() or not source_dir.is_dir():
            raise gr.Error("Please enter a valid image folder path.")

        image_paths = sorted(
            path for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        )
        if not image_paths:
            raise gr.Error("No supported image files were found in that folder.")

        output_dir = OUTPUTS_DIR / f"batch_image_swap_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir.mkdir(parents=True, exist_ok=True)
        processed = 0
        skipped = 0
        failures: list[str] = []
        total = len(image_paths)

        for index, image_path in enumerate(image_paths, start=1):
            progress(index / total, desc=f"Batch swapping image {index}/{total}")
            try:
                result_rgb, _stats, _button = self.run_single_image_test(
                    str(image_path),
                    source_type,
                    face_model_name,
                    source_image_path,
                    swap_model_text,
                    swap_strength,
                    face_index_text,
                    keep_original_eyes,
                    preserve_obstructions,
                    retarget_eye_motion,
                    eye_motion_strength,
                    enable_restore,
                    restore_model,
                    fidelity,
                    blend_mode_value,
                    colour_match_strength_value,
                    sharpen_strength_value,
                    use_texture_bank,
                    texture_transfer_strength,
                )
                if result_rgb is None:
                    raise RuntimeError("No result returned.")
                result_bgr = cv2.cvtColor(np.asarray(result_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                image_write_bgr(output_dir / sanitize_name(image_path.name), result_bgr)
                processed += 1
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                failures.append(f"{image_path.name}: {exc}")

        summary_parts = [
            f"<div class='stats-box good-text'>Batch complete | {processed} processed | {skipped} skipped</div>",
            f"<div class='panel-card'><b>Output folder:</b> {output_dir}</div>",
        ]
        if failures:
            summary_parts.append(
                f"<div class='warning-box'><b>Skipped files:</b><br>{'<br>'.join(failures[:10])}</div>"
            )
        return "".join(summary_parts), gr.Button(value="Batch Swap Folder", interactive=True, variant="secondary", size="lg")

    def _execute_rolling_png_swap(
        self,
        *,
        copied_video: Path,
        output_path: Path,
        analyzer,
        swap_model_key: str,
        frame_settings: VideoSwapFrameSettings,
        source_data: dict[str, Any] | None,
        confirmed_assignments: list[SwapAssignment],
        encoder_text: str,
        crf: int,
        png_space: dict[str, int | str],
        diskless: DisklessVideoBackend,
        cancel_event: threading.Event | None,
        report: Callable[[str], None],
    ) -> str | None:
        """Run PNG Compatibility in bounded chunks and concatenate encoded segments."""
        metadata = self.video_processor.get_video_info(str(copied_video))
        report("Rolling PNG fallback: counting exact input frames...")
        total_frames = self.video_processor.count_video_frames(copied_video)
        free_bytes = int(shutil.disk_usage(output_path.parent).free)
        estimated_frames = max(1, int(png_space.get("frames") or total_frames))
        raw_reserve = int(png_space.get("raw_frame_reserve_bytes") or 0)
        if raw_reserve <= 0:
            frame_sets = 2 if (frame_settings.preserve_obstructions or frame_settings.keep_original_eyes) else 1
            raw_reserve = int(metadata["width"] * metadata["height"] * 3 * estimated_frames * frame_sets * 1.10)
        encoded_reserve = int(png_space.get("encoded_reserve_bytes") or max(copied_video.stat().st_size * 2, 512 * 1024**2))
        safety_reserve = max(256 * 1024**2, min(1024 * 1024**2, free_bytes // 10))
        usable_for_frames = free_bytes - encoded_reserve - safety_reserve
        bytes_per_frame = max(1, (raw_reserve + estimated_frames - 1) // estimated_frames)
        chunk_frames = min(total_frames, usable_for_frames // bytes_per_frame)
        if chunk_frames < 1:
            minimum = encoded_reserve + safety_reserve + bytes_per_frame
            raise OSError(
                f"Insufficient free space even for one rolling PNG frame. Free={free_bytes} required={minimum}"
            )
        chunk_count = (total_frames + chunk_frames - 1) // chunk_frames
        report(
            f"Rolling PNG fallback: {chunk_count} chunk(s), up to {chunk_frames} frames each; "
            "each chunk is cleared after encoding"
        )

        token = uuid.uuid4().hex
        rolling_root = TEMP_DIR / sanitize_name(f"rolling_{copied_video.stem}_{token}", fallback=f"rolling_{token}")
        segments_dir = rolling_root / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)
        partial_output = output_path.with_name(f".{output_path.stem}.{token}.partial{output_path.suffix}")
        segment_paths: list[Path] = []
        processed_frames = 0
        decoded_width = 0
        decoded_height = 0
        capture_dir_text = os.environ.get("FACEFORGE_TEST_CAPTURE_DIR", "").strip()
        capture_dir = Path(capture_dir_text).resolve() if capture_dir_text else None
        if capture_dir is not None:
            if not str(capture_dir).lower().startswith(str(BASE_DIR.resolve()).lower()):
                raise RuntimeError("FACEFORGE_TEST_CAPTURE_DIR must stay inside the performance lab")
            capture_dir.mkdir(parents=True, exist_ok=True)

        frame_processor: VideoSwapFrameProcessor | None = None
        try:
            frame_processor = VideoSwapFrameProcessor(
                analyzer=analyzer,
                swap_model=swap_model_key,
                settings=frame_settings,
                source_data=source_data,
                assignments=confirmed_assignments,
                use_gpu=self.use_gpu(),
                cancel_event=cancel_event,
            )
            for chunk_index, start_frame in enumerate(range(0, total_frames, chunk_frames), start=1):
                if cancel_event and cancel_event.is_set():
                    return None
                requested_count = min(chunk_frames, total_frames - start_frame)
                job_key = f"rolling_{token}_chunk_{chunk_index:04d}"
                report(
                    f"Chunk {chunk_index}/{chunk_count}: extracting frames "
                    f"{start_frame + 1}-{start_frame + requested_count}"
                )
                info = self.video_processor.extract_frame_range(
                    str(copied_video),
                    start_frame=start_frame,
                    frame_count=requested_count,
                    job_key=job_key,
                )
                try:
                    if len(info["frame_paths"]) != requested_count:
                        raise RuntimeError(
                            f"Chunk {chunk_index} decoded {len(info['frame_paths'])}/{requested_count} frames"
                        )
                    if decoded_width == 0:
                        decoded_width = int(info["width"])
                        decoded_height = int(info["height"])
                    elif (decoded_width, decoded_height) != (int(info["width"]), int(info["height"])):
                        raise RuntimeError("Decoded dimensions changed between rolling PNG chunks")
                    for local_index, frame_path in enumerate(info["frame_paths"]):
                        global_index = start_frame + local_index
                        if cancel_event and cancel_event.is_set():
                            return None
                        frame_bgr = image_read_bgr(frame_path)
                        result = frame_processor.process(
                            frame_bgr,
                            global_index,
                            global_index / max(float(info["fps"]), 0.001),
                        )
                        image_write_bgr(frame_path, result.frame_bgr)
                        if capture_dir is not None:
                            image_write_bgr(capture_dir / f"frame_{global_index:06d}.png", result.frame_bgr)
                        completed = global_index + 1
                        if completed % 5 == 0 or completed == total_frames:
                            report(f"Frame {completed}/{total_frames} ({completed * 100 // total_frames}%)")

                    segment_path = segments_dir / f"segment_{chunk_index:04d}.mp4"
                    report(f"Chunk {chunk_index}/{chunk_count}: encoding segment...")
                    self.video_processor.assemble_video(
                        info["frames_dir"],
                        None,
                        str(segment_path),
                        float(info["fps"]),
                        encoder=self._normalize_encoder(encoder_text),
                        quality=int(crf),
                    )
                    segment_paths.append(segment_path)
                    processed_frames += len(info["frame_paths"])
                finally:
                    self.video_processor.cleanup_temp(job_key)
                report(f"Chunk {chunk_index}/{chunk_count}: encoded; temporary PNGs cleared")

            if processed_frames != total_frames:
                raise RuntimeError(f"Rolling PNG processed {processed_frames}/{total_frames} frames")
            report("Stitching encoded chunks and restoring original audio...")
            self.video_processor.concat_video_segments(
                segment_paths,
                copied_video,
                partial_output,
                include_audio=bool(metadata["has_audio"]),
            )
            diskless._validate_output(
                partial_output,
                decoded_width,
                decoded_height,
                total_frames,
            )
            os.replace(partial_output, output_path)
            report(f"Rolling PNG fallback completed: {total_frames} frames across {chunk_count} chunk(s)")
            return str(output_path)
        except VideoFrameCancelled:
            return None
        finally:
            if frame_processor is not None:
                frame_processor.close()
            partial_output.unlink(missing_ok=True)
            shutil.rmtree(rolling_root, ignore_errors=True)

    def _execute_video_swap(
        self,
        *,
        video_path: str,
        video_mode_text: str,
        confirmed_assignments_state,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_all: bool,
        target_indexes_text: str,
        gender_filter_text: str,
        swap_model_text: str,
        swap_strength: float,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model_text: str,
        fidelity: float,
        restore_visibility: float,
        blend_mode_value: str = "CodeFormer — sharpen and enhance (may remove wrinkles)",
        colour_match_strength_value: float = 0.8,
        sharpen_strength_value: float = 0.3,
        use_texture_bank: bool = False,
        texture_transfer_strength: float = 0.35,
        output_name: str,
        encoder_text: str,
        crf: int,
        video_backend: str = "Automatic",
        low_vram_mode: bool,
        static_expression_enabled: bool = False,
        static_expression_reference: str | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[str], None] | None = None,
        fail_if_no_swaps: bool = False,
    ) -> str | None:
        """
        Synchronous video swap for the task queue.
        Returns output path on success, None if cancelled.
        Checks cancel_event every frame; calls progress_callback for UI updates.
        """
        advanced_mode = video_mode_text.startswith("Advanced")
        if static_expression_enabled:
            if not static_expression_reference:
                raise gr.Error("Select an expression reference image before enabling Static Expression.")
            if keep_original_eyes or retarget_eye_motion:
                raise gr.Error(
                    "Static Expression requires Keep Original Eyes and Retarget Eye Motion to be off."
                )
        confirmed_assignments = [SwapAssignment.from_state_dict(item) for item in (confirmed_assignments_state or [])]
        if advanced_mode and not confirmed_assignments:
            raise gr.Error("Confirm the people assignments first, then start the video swap.")

        analyzer = self.get_analyzer()
        source_data = None if advanced_mode else self._resolve_source_data(
            source_type,
            face_model_name,
            source_image_path,
            analyzer,
        )
        embedding = None if source_data is None else source_data["embedding"]
        source_video = Path(video_path).resolve()
        copied_video = (
            source_video
            if source_video.parent == INPUTS_DIR.resolve()
            else copy_to_workspace(source_video, INPUTS_DIR, source_video.name)
        )

        output_stem = sanitize_name(output_name or Path(video_path).stem, fallback="faceforge_output")
        output_path = OUTPUTS_DIR / f"{output_stem}.mp4"
        target_indexes = self._parse_face_indexes(target_indexes_text)
        if static_expression_enabled and (
            advanced_mode or bool(swap_all) or len(target_indexes) != 1
        ):
            raise gr.Error(
                "Static Expression currently supports one selected target face per video. "
                "Normal multi-face FaceForge remains available when Static Expression is off."
            )
        gender_filter = self._normalize_gender_filter(gender_filter_text)
        swap_model_key = self._normalize_swap_model(swap_model_text)

        def _report(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        frame_settings = VideoSwapFrameSettings(
            advanced_mode=advanced_mode,
            target_face_indexes=tuple(target_indexes),
            swap_all=bool(swap_all),
            swap_strength=float(swap_strength),
            gender_filter=gender_filter,
            keep_original_eyes=bool(keep_original_eyes),
            preserve_obstructions=bool(preserve_obstructions),
            retarget_eye_motion=bool(retarget_eye_motion),
            eye_motion_strength=float(eye_motion_strength),
            enable_restore=bool(enable_restore),
            restore_model=self._restore_model_key(restore_model_text),
            fidelity=float(fidelity),
            restore_visibility=float(restore_visibility),
            blend_mode=str(blend_mode_value or ""),
            colour_match_strength=float(colour_match_strength_value),
            sharpen_strength=float(sharpen_strength_value),
            use_texture_bank=bool(use_texture_bank),
            texture_transfer_strength=float(texture_transfer_strength),
            low_vram_mode=bool(low_vram_mode),
            static_expression_enabled=bool(static_expression_enabled),
            static_expression_reference=str(static_expression_reference or ""),
        )
        backend_label = str(video_backend or "Automatic")
        diskless = DisklessVideoBackend(queue_size=4)
        diskless_supported, diskless_reason, _ = diskless.preflight(copied_video)
        diskless_disk_estimate = diskless.estimate_disk_space(copied_video, output_path, backend="diskless")
        compatibility_disk_estimate = diskless.estimate_disk_space(
            copied_video,
            output_path,
            backend="png",
            png_frame_sets=2 if (preserve_obstructions or keep_original_eyes) else 1,
        )
        workload_plan = resolve_video_workload(
            VideoWorkloadRequest(
                face_swap=True,
                restoration=bool(frame_settings.enable_restore and "Raw" not in frame_settings.blend_mode),
                restoration_model=frame_settings.restore_model,
                swap_model=swap_model_key,
            ),
            backend_label,
            diskless_supported=diskless_supported,
            diskless_reason=diskless_reason,
            diskless_disk_estimate=diskless_disk_estimate,
            compatibility_disk_estimate=compatibility_disk_estimate,
        )
        use_diskless = workload_plan.selected_backend is VideoBackend.DISKLESS
        if workload_plan.fallback_reason:
            _report(
                f"Video backend: {workload_plan.selected_backend.value} - fallback: {workload_plan.fallback_reason}"
            )
        else:
            detail = "full face swap (experimental)" if workload_plan.experimental else workload_plan.category.value
            _report(f"Video backend: {workload_plan.selected_backend.value} - {detail}")

        if use_diskless:
            capture_dir_text = os.environ.get("FACEFORGE_TEST_CAPTURE_DIR", "").strip()
            capture_dir = Path(capture_dir_text) if capture_dir_text else None
            if capture_dir is not None:
                capture_dir = capture_dir.resolve()
                if not str(capture_dir).lower().startswith(str(BASE_DIR.resolve()).lower()):
                    raise RuntimeError("FACEFORGE_TEST_CAPTURE_DIR must stay inside the performance lab")
                capture_dir.mkdir(parents=True, exist_ok=True)
            resolved_encoder, _ = self.video_processor._encoder_kwargs(
                self._normalize_encoder(encoder_text), int(crf)
            )
            frame_processor = VideoSwapFrameProcessor(
                analyzer=analyzer,
                swap_model=swap_model_key,
                settings=frame_settings,
                source_data=source_data,
                assignments=confirmed_assignments,
                use_gpu=self.use_gpu(),
                cancel_event=cancel_event,
            )
            try:
                result = diskless.process_video(
                    copied_video,
                    output_path,
                    frame_processor=frame_processor.process,
                    encoder=resolved_encoder,
                    quality=int(crf),
                    cancel_event=cancel_event,
                    progress_callback=lambda completed, total: _report(
                        f"Frame {completed}/{total} ({int(completed / max(total, 1) * 100)}%)"
                    ),
                    progress_every=5,
                    copy_audio=True,
                    processor_diagnostics=frame_processor.diagnostics,
                    processed_frame_callback=(
                        (lambda index, frame: image_write_bgr(capture_dir / f"frame_{index:06d}.png", frame))
                        if capture_dir is not None
                        else None
                    ),
                )
            finally:
                frame_processor.close()
            if result.cancelled:
                LOGGER.info("Diskless swap cancelled after %s encoded frames", result.frame_count)
                return None
            if result.errors:
                raise RuntimeError(f"Diskless Fast failed without replacing the existing output: {result.errors[0]}")
            result.diagnostics["workload_plan"] = workload_plan.to_dict()
            if static_expression_enabled and frame_processor.static_expression_processor is not None:
                static_diagnostics = frame_processor.static_expression_processor.diagnostics()
                if static_diagnostics["fallbacks"]:
                    reasons = ", ".join(
                        f"{name}: {count}"
                        for name, count in static_diagnostics["fallback_reasons"].items()
                    )
                    _report(
                        f"Static Expression used normal FaceForge fallback on "
                        f"{static_diagnostics['fallbacks']} frame(s) ({reasons})"
                    )
            _report(f"Diskless Fast completed: {result.frame_count} frames at {result.fps:.2f} FPS")
            return str(output_path)

        png_space = compatibility_disk_estimate
        if int(png_space["free_bytes"]) < int(png_space["required_bytes"]):
            _report(
                f"Full PNG workspace needs {int(png_space['required_bytes']) / (1024 ** 3):.1f} GB but "
                f"{int(png_space['free_bytes']) / (1024 ** 3):.1f} GB is free; switching to rolling chunks"
            )
            return self._execute_rolling_png_swap(
                copied_video=copied_video,
                output_path=output_path,
                analyzer=analyzer,
                swap_model_key=swap_model_key,
                frame_settings=frame_settings,
                source_data=source_data,
                confirmed_assignments=confirmed_assignments,
                encoder_text=encoder_text,
                crf=int(crf),
                png_space=png_space,
                diskless=diskless,
                cancel_event=cancel_event,
                report=_report,
            )
        info = self.video_processor.extract_frames(str(copied_video))
        frame_paths = info["frame_paths"]
        total_frames = len(frame_paths)
        if total_frames == 0:
            raise gr.Error("We could not extract any frames from this video. Try a different video file.")

        swapper = FaceSwapper(swap_model_key, use_gpu=self.use_gpu())
        swapper.switch_model(swap_model_key)
        tracker = FaceTracker(confirmed_assignments) if advanced_mode else None
        static_expression_processor = None
        if static_expression_enabled:
            try:
                static_expression_processor = StaticExpressionProcessor.from_path(
                    str(static_expression_reference),
                    analyzer,
                )
            except StaticExpressionReferenceError as exc:
                swapper.unload()
                raise gr.Error(str(exc)) from exc

        original_frame_paths: list[str] = []
        original_frames_dir = Path(info["frames_dir"]).parent / "original_frames"
        if preserve_obstructions or keep_original_eyes:
            original_frames_dir.mkdir(parents=True, exist_ok=True)

        blend_mode_value = str(blend_mode_value or "")
        colour_match_strength_value = float(colour_match_strength_value)
        sharpen_strength_value = float(sharpen_strength_value)
        has_separate_enhancement_pass = bool(
            enable_restore and ("DFL" not in blend_mode_value) and ("Raw" not in blend_mode_value)
        )
        restorer_for_blend: FaceRestorer | None = None
        if "DFL" in blend_mode_value:
            restorer_for_blend = FaceRestorer(use_gpu=False)

        total_faces_swapped = 0
        try:
            for index, frame_path in enumerate(frame_paths, start=1):
                if cancel_event and cancel_event.is_set():
                    self.video_processor.cleanup_temp(Path(video_path).stem)
                    LOGGER.info("Swap loop cancelled at frame %s", index)
                    return None

                frame_bgr = image_read_bgr(frame_path)
                original_frame = frame_bgr.copy()
                texture_pairs = tracker.match_frame(frame_bgr, analyzer) if (advanced_mode and tracker is not None and use_texture_bank) else None
                if preserve_obstructions or keep_original_eyes:
                    original_frame_path = str(original_frames_dir / Path(frame_path).name)
                    image_write_bgr(original_frame_path, frame_bgr)
                    original_frame_paths.append(original_frame_path)
                if advanced_mode and tracker is not None:
                    result_bgr, frame_stats = swapper.swap_frame_multi(
                        frame_bgr,
                        tracker,
                        analyzer,
                        swap_strength=swap_strength,
                        preserve_original_eyes=keep_original_eyes,
                        static_expression_processor=static_expression_processor,
                    )
                    total_faces_swapped += int(frame_stats.get("faces_swapped", 0) or 0)
                else:
                    result_bgr, face_count = swapper.swap_video_frame(
                        embedding,
                        frame_bgr,
                        analyzer,
                        target_face_indexes=target_indexes,
                        swap_all=swap_all,
                        swap_strength=swap_strength,
                        gender_filter=gender_filter,
                        preserve_original_eyes=keep_original_eyes,
                        static_expression_processor=static_expression_processor,
                    )
                    total_faces_swapped += int(face_count or 0)

                if use_texture_bank:
                    if advanced_mode and texture_pairs is not None:
                        for matched_face, assignment in texture_pairs:
                            texture_bank = getattr(assignment, "face_model_texture_bank", None) if assignment is not None else None
                            if texture_bank is None:
                                continue
                            result_bgr = swapper.apply_texture_bank_to_face(
                                result_bgr,
                                matched_face,
                                texture_bank,
                                strength=float(texture_transfer_strength),
                            )
                    elif source_data is not None and source_data.get("texture_bank") is not None:
                        for swapped_face in swapper.last_swapped_faces:
                            result_bgr = swapper.apply_texture_bank_to_face(
                                result_bgr,
                                swapped_face,
                                source_data["texture_bank"],
                                strength=float(texture_transfer_strength),
                            )
                # --- RESTORATION / TEXTURE HANDLING ---
                if "Raw" in blend_mode_value:
                    final_bgr = result_bgr
                elif "DFL" in blend_mode_value and restorer_for_blend is not None:
                    final_bgr = restorer_for_blend.dfl_blend_multi(
                        swapped_frame=result_bgr,
                        original_frame=original_frame,
                        analyzer=analyzer,
                        colour_match_strength=colour_match_strength_value,
                        sharpen_strength=sharpen_strength_value,
                    )
                else:
                    final_bgr = result_bgr

                if retarget_eye_motion and not keep_original_eyes:
                    retarget_faces = frame_stats.get("matched_faces", []) if advanced_mode else list(swapper.last_swapped_faces)
                    final_bgr = FaceSwapper.retarget_eye_motion_for_faces(
                        original_frame,
                        final_bgr,
                        retarget_faces,
                        strength=float(eye_motion_strength),
                    )

                if keep_original_eyes:
                    if advanced_mode and tracker is not None:
                        final_bgr = FaceSwapper.restore_frame_eyes_for_faces(
                            original_frame,
                            final_bgr,
                            frame_stats.get("matched_faces", []) if advanced_mode else [],
                        )
                    else:
                        final_bgr = FaceSwapper.restore_frame_eyes(
                            original_frame,
                            final_bgr,
                            analyzer,
                            target_face_indexes=target_indexes,
                            swap_all=swap_all,
                            gender_filter=gender_filter,
                        )

                image_write_bgr(frame_path, final_bgr)
                capture_dir_text = os.environ.get("FACEFORGE_TEST_CAPTURE_DIR", "").strip()
                if capture_dir_text:
                    capture_dir = Path(capture_dir_text).resolve()
                    if not str(capture_dir).lower().startswith(str(BASE_DIR.resolve()).lower()):
                        raise RuntimeError("FACEFORGE_TEST_CAPTURE_DIR must stay inside the performance lab")
                    capture_dir.mkdir(parents=True, exist_ok=True)
                    image_write_bgr(capture_dir / f"frame_{index - 1:06d}.png", final_bgr)

                if index % 5 == 0 or index == total_frames:
                    if has_separate_enhancement_pass:
                        _report(
                            f"Frame {index}/{total_frames * 2} overall - "
                            f"Swapping {index}/{total_frames} ({index * 50 // total_frames}%)"
                        )
                    else:
                        pct = int(index / total_frames * 100)
                        _report(f"Frame {index}/{total_frames} ({pct}%)")
        finally:
            if static_expression_processor is not None:
                static_diagnostics = static_expression_processor.diagnostics()
                if static_diagnostics["fallbacks"]:
                    reasons = ", ".join(
                        f"{name}: {count}"
                        for name, count in static_diagnostics["fallback_reasons"].items()
                    )
                    _report(
                        f"Static Expression used normal FaceForge fallback on "
                        f"{static_diagnostics['fallbacks']} frame(s) ({reasons})"
                    )
            swapper.unload()
            if restorer_for_blend is not None:
                restorer_for_blend.unload()

        if fail_if_no_swaps and total_faces_swapped == 0:
            self.video_processor.cleanup_temp(Path(video_path).stem)
            raise gr.Error("FaceForge found no matching female faces to swap; no face replacement was applied.")

        if cancel_event and cancel_event.is_set():
            self.video_processor.cleanup_temp(Path(video_path).stem)
            return None

        if enable_restore and ("DFL" not in blend_mode_value) and ("Raw" not in blend_mode_value):
            restorer = FaceRestorer(use_gpu=self.use_gpu() and not low_vram_mode)
            try:
                restorer.restore_batch(
                    info["frame_paths"],
                    info["frame_paths"],
                    model_name=self._restore_model_key(restore_model_text),
                    fidelity=fidelity,
                    visibility=restore_visibility,
                    preserve_eye_regions=keep_original_eyes or retarget_eye_motion,
                    progress_callback=lambda c, t: _report(
                        f"Frame {total_frames + c}/{total_frames * 2} overall - Enhancing {c}/{t} "
                        f"({50 + (c * 50 // max(t, 1))}%)"
                    ) if c % 10 == 0 or c == t else None,
                )
            finally:
                restorer.unload()
            if keep_original_eyes:
                original_sources = original_frame_paths if original_frame_paths else info["frame_paths"]
                for frame_path, original_frame_path in zip(info["frame_paths"], original_sources):
                    original_bgr = image_read_bgr(original_frame_path)
                    processed_bgr = image_read_bgr(frame_path)
                    if advanced_mode and tracker is not None:
                        matched_pairs = tracker.match_frame(original_bgr, analyzer)
                        matched_faces = [face for face, assignment in matched_pairs if assignment is not None and assignment.action != "skip"]
                        processed_bgr = FaceSwapper.restore_frame_eyes_for_faces(original_bgr, processed_bgr, matched_faces)
                    else:
                        processed_bgr = FaceSwapper.restore_frame_eyes(
                            original_bgr,
                            processed_bgr,
                            analyzer,
                            target_face_indexes=target_indexes,
                            swap_all=swap_all,
                            gender_filter=gender_filter,
                        )
                    image_write_bgr(frame_path, processed_bgr)

        if cancel_event and cancel_event.is_set():
            self.video_processor.cleanup_temp(Path(video_path).stem)
            return None

        if preserve_obstructions:
            original_sources = original_frame_paths if original_frame_paths else info["frame_paths"]
            for frame_path, original_frame_path in zip(info["frame_paths"], original_sources):
                original_bgr = image_read_bgr(original_frame_path)
                processed_bgr = image_read_bgr(frame_path)
                if advanced_mode and tracker is not None:
                    matched_pairs = tracker.match_frame(processed_bgr, analyzer)
                    matched_faces = [face for face, assignment in matched_pairs if assignment is not None and assignment.action != "skip"]
                    processed_bgr = FaceSwapper.restore_frame_occlusions_for_faces(original_bgr, processed_bgr, matched_faces)
                else:
                    processed_bgr = FaceSwapper.restore_frame_occlusions(
                        original_bgr,
                        processed_bgr,
                        analyzer,
                        target_face_indexes=target_indexes,
                        swap_all=swap_all,
                        gender_filter=gender_filter,
                    )
                image_write_bgr(frame_path, processed_bgr)

        capture_dir_text = os.environ.get("FACEFORGE_TEST_CAPTURE_DIR", "").strip()
        if capture_dir_text:
            capture_dir = Path(capture_dir_text).resolve()
            if not str(capture_dir).lower().startswith(str(BASE_DIR.resolve()).lower()):
                raise RuntimeError("FACEFORGE_TEST_CAPTURE_DIR must stay inside the performance lab")
            capture_dir.mkdir(parents=True, exist_ok=True)
            for capture_index, frame_path in enumerate(info["frame_paths"]):
                image_write_bgr(capture_dir / f"frame_{capture_index:06d}.png", image_read_bgr(frame_path))

        _report("Assembling output video...")
        partial_output = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.partial{output_path.suffix}")
        try:
            self.video_processor.assemble_video(
                info["frames_dir"],
                info["audio_path"],
                str(partial_output),
                info["fps"],
                encoder=self._normalize_encoder(encoder_text),
                quality=int(crf),
            )
            diskless._validate_output(partial_output, int(info["width"]), int(info["height"]), total_frames)
            os.replace(partial_output, output_path)
        finally:
            partial_output.unlink(missing_ok=True)
            self.video_processor.cleanup_temp(Path(video_path).stem)
        return str(output_path)

    @safe_call("We couldn't start the video swap. Please check your inputs and try again.")
    def run_video_swap(
        self,
        video_path: str | None,
        video_mode_text: str,
        confirmed_assignments_state,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_all: bool,
        target_indexes_text: str,
        gender_filter_text: str,
        swap_model_text: str,
        swap_strength: float,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model_text: str,
        fidelity: float,
        restore_visibility: float,
        blend_mode_value: str,
        colour_match_strength_value: float,
        sharpen_strength_value: float,
        use_texture_bank: bool,
        texture_transfer_strength: float,
        output_name: str,
        encoder_text: str,
        crf: int,
        low_vram_mode: bool,
        app_state,
        progress=gr.Progress(),
    ):
        if not video_path:
            raise gr.Error("Please upload a video first.")
        advanced_mode = video_mode_text.startswith("Advanced")
        confirmed_assignments = [SwapAssignment.from_state_dict(item) for item in (confirmed_assignments_state or [])]
        if advanced_mode and not confirmed_assignments:
            raise gr.Error("Confirm the people assignments first, then start the video swap.")

        self.cancel_event.clear()
        app_state = True
        self._reset_preview_state()
        progress_html = self._progress_panel("Preparing your video...", 0, 1, "Extracting video frames", "waiting", "waiting")
        yield (
            progress_html,
            "Starting video processing...",
            gr.update(visible=True),
            gr.update(value=None, visible=False),
            self.preview_status_html(),
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value="🚀 Starting Face Swap...", interactive=False),
            app_state,
        )

        save_settings(
            {
                "swap_model": self._normalize_swap_model(swap_model_text),
                "enable_restore": enable_restore,
                "restore_model": restore_model_text,
                "fidelity": fidelity,
                "restore_visibility": restore_visibility,
                "crf": int(crf),
                "encoder": encoder_text,
                "swap_strength": swap_strength,
                "keep_original_eyes": keep_original_eyes,
                "preserve_obstructions": preserve_obstructions,
                "use_texture_bank": use_texture_bank,
                "texture_transfer_strength": texture_transfer_strength,
                "retarget_eye_motion": retarget_eye_motion,
                "eye_motion_strength": eye_motion_strength,
            }
        )

        analyzer = self.get_analyzer()
        source_data = None if advanced_mode else self._resolve_source_data(
            source_type,
            face_model_name,
            source_image_path,
            analyzer,
        )
        embedding = None if source_data is None else source_data["embedding"]
        copied_video = copy_to_workspace(video_path, INPUTS_DIR, Path(video_path).name)
        info = self.video_processor.extract_frames(str(copied_video))
        frame_paths = info["frame_paths"]
        actual_frame_count = len(frame_paths)
        if actual_frame_count == 0:
            raise gr.Error("We could not extract any frames from this video. Try a different video file.")
        total_frames = actual_frame_count
        output_stem = sanitize_name(output_name or Path(video_path).stem, fallback="faceforge_output")
        output_path = OUTPUTS_DIR / f"{output_stem}.mp4"
        target_indexes = self._parse_face_indexes(target_indexes_text)
        gender_filter = self._normalize_gender_filter(gender_filter_text)
        swap_model_key = self._normalize_swap_model(swap_model_text)
        swapper = FaceSwapper(swap_model_key, use_gpu=self.use_gpu())
        swapper.switch_model(swap_model_key)
        tracker = FaceTracker(confirmed_assignments) if advanced_mode else None
        start_time = time.time()
        blend_mode_value = str(blend_mode_value or "")
        colour_match_strength_value = float(colour_match_strength_value)
        sharpen_strength_value = float(sharpen_strength_value)
        restorer_for_blend: FaceRestorer | None = None
        if "DFL" in blend_mode_value:
            restorer_for_blend = FaceRestorer(use_gpu=False)

        sample_frame_index = min(total_frames - 1, max(1, total_frames // 10))
        sample_frame_path = frame_paths[sample_frame_index]
        raw_sample_bgr = image_read_bgr(sample_frame_path)
        with self.preview_state_lock:
            self.preview_state["before_b64"] = encode_preview_frame(raw_sample_bgr, max_width=480)
            self.preview_state["sample_frame_index"] = sample_frame_index
            self.preview_state["total"] = total_frames
        raw_preview_rgb = decode_preview_frame(self.preview_state["before_b64"])

        preview_stop_event = threading.Event()
        self.preview_stop_event = preview_stop_event
        preview_thread = threading.Thread(
            target=preview_reader_thread,
            args=(lambda: self.latest_preview_frame_path, self.preview_state, self.preview_state_lock, preview_stop_event, 4.0),
            daemon=True,
        )
        preview_thread.start()

        yield (
            self._progress_panel(Path(video_path).name, 0, total_frames, "Starting full swap pass", "waiting", "waiting"),
            f"Preview frame ready. Processing is starting from frame {sample_frame_index}.",
            gr.update(visible=True),
            gr.update(value=raw_preview_rgb, visible=raw_preview_rgb is not None),
            self.preview_status_html(),
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value="🚀 Working...", interactive=False),
            app_state,
        )

        original_frame_paths: list[str] = []
        original_frames_dir = Path(info["frames_dir"]).parent / "original_frames"
        if preserve_obstructions or keep_original_eyes:
            original_frames_dir.mkdir(parents=True, exist_ok=True)
        skipped_frames = 0
        swapped_frames = 0
        last_ui_update = 0.0
        person_match_counts = {assignment.label: 0 for assignment in confirmed_assignments if assignment.action != "skip"}
        skipped_people = [assignment.label for assignment in confirmed_assignments if assignment.action == "skip"]

        try:
            for index, frame_path in enumerate(frame_paths, start=1):
                if self.cancel_event.is_set():
                    self.video_processor.cleanup_temp(Path(video_path).stem)
                    app_state = False
                    yield (
                        self._banner("warning", "? Processing cancelled. Partial output was not saved."),
                        "Processing cancelled by user.",
                        gr.update(visible=False),
                        gr.update(value=self.current_preview_rgb(), visible=self.current_preview_rgb() is not None),
                        self.preview_status_html(),
                        gr.update(visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value="🚀 Start Face Swap", interactive=True),
                        app_state,
                    )
                    return

                frame_bgr = image_read_bgr(frame_path)
                texture_pairs = tracker.match_frame(frame_bgr, analyzer) if (advanced_mode and tracker is not None and use_texture_bank) else None
                if preserve_obstructions or keep_original_eyes:
                    original_frame_path = str(original_frames_dir / Path(frame_path).name)
                    image_write_bgr(original_frame_path, frame_bgr)
                    original_frame_paths.append(original_frame_path)
                if advanced_mode and tracker is not None:
                    result_bgr, frame_stats = swapper.swap_frame_multi(
                        frame_bgr,
                        tracker,
                        analyzer,
                        swap_strength=swap_strength,
                        preserve_original_eyes=keep_original_eyes,
                    )
                    face_count = int(frame_stats["faces_swapped"])
                    for label, _score in frame_stats.get("matches", []):
                        person_match_counts[label] = person_match_counts.get(label, 0) + 1
                else:
                    result_bgr, face_count = swapper.swap_video_frame(
                        embedding,
                        frame_bgr,
                        analyzer,
                        target_face_indexes=target_indexes,
                        swap_all=swap_all,
                        swap_strength=swap_strength,
                        gender_filter=gender_filter,
                        preserve_original_eyes=keep_original_eyes,
                    )
                if use_texture_bank:
                    if advanced_mode and texture_pairs is not None:
                        for matched_face, assignment in texture_pairs:
                            texture_bank = getattr(assignment, "face_model_texture_bank", None) if assignment is not None else None
                            if texture_bank is None:
                                continue
                            result_bgr = swapper.apply_texture_bank_to_face(
                                result_bgr,
                                matched_face,
                                texture_bank,
                                strength=float(texture_transfer_strength),
                            )
                    elif source_data is not None and source_data.get("texture_bank") is not None:
                        for swapped_face in swapper.last_swapped_faces:
                            result_bgr = swapper.apply_texture_bank_to_face(
                                result_bgr,
                                swapped_face,
                                source_data["texture_bank"],
                                strength=float(texture_transfer_strength),
                            )
                if "Raw" in blend_mode_value:
                    final_bgr = result_bgr
                elif "DFL" in blend_mode_value and restorer_for_blend is not None:
                    final_bgr = restorer_for_blend.dfl_blend_multi(
                        swapped_frame=result_bgr,
                        original_frame=frame_bgr,
                        analyzer=analyzer,
                        colour_match_strength=colour_match_strength_value,
                        sharpen_strength=sharpen_strength_value,
                    )
                else:
                    final_bgr = result_bgr

                if retarget_eye_motion and not keep_original_eyes:
                    retarget_faces = frame_stats.get("matched_faces", []) if advanced_mode else list(swapper.last_swapped_faces)
                    final_bgr = FaceSwapper.retarget_eye_motion_for_faces(
                        frame_bgr,
                        final_bgr,
                        retarget_faces,
                        strength=float(eye_motion_strength),
                    )

                if keep_original_eyes:
                    if advanced_mode and tracker is not None:
                        final_bgr = FaceSwapper.restore_frame_eyes_for_faces(
                            frame_bgr,
                            final_bgr,
                            frame_stats.get("matched_faces", []) if advanced_mode else [],
                        )
                    else:
                        final_bgr = FaceSwapper.restore_frame_eyes(
                            frame_bgr,
                            final_bgr,
                            analyzer,
                            target_face_indexes=target_indexes,
                            swap_all=swap_all,
                            gender_filter=gender_filter,
                        )

                image_write_bgr(frame_path, final_bgr)
                # The swap loop overhead is intentionally reduced to one atomic string assignment.
                self.latest_preview_frame_path = frame_path
                if face_count > 0:
                    swapped_frames += 1
                else:
                    skipped_frames += 1

                now = time.time()
                if now - last_ui_update >= 5.0 or index == total_frames:
                    last_ui_update = now
                    progress(index / total_frames, desc=f"Swapping faces... frame {index}/{total_frames}")
                    remaining = self._estimate_remaining(start_time, index, total_frames)
                    html = self._progress_panel(
                        Path(video_path).name,
                        index,
                        total_frames,
                        f"Swapping faces... frame {index}/{total_frames}",
                        "active",
                        "waiting" if enable_restore else "skipped",
                        remaining,
                    )
                    log = (
                        f"Frames processed: {index}/{total_frames}\n"
                        f"Frames with faces swapped: {swapped_frames}\n"
                        f"Frames skipped (no face found): {skipped_frames}"
                    )
                    if advanced_mode:
                        person_lines = []
                        for label, matched_count in person_match_counts.items():
                            percent = int((matched_count / max(index, 1)) * 100)
                            person_lines.append(f"- {label}: matched in {matched_count}/{index} frames ({percent}%)")
                        for label in skipped_people:
                            person_lines.append(f"- {label}: skipped (as configured)")
                        if person_lines:
                            log = log + "\n" + "\n".join(person_lines)
                    preview_rgb = self.current_preview_rgb()
                    yield (
                        html,
                        log,
                        gr.update(visible=True),
                        gr.update(value=preview_rgb, visible=preview_rgb is not None),
                        self.preview_status_html(),
                        gr.update(visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value="🚀 Working...", interactive=False),
                        app_state,
                    )
        finally:
            preview_stop_event.set()
            preview_thread.join(timeout=5)
            self.preview_stop_event = None
            swapper.unload()
            if restorer_for_blend is not None:
                restorer_for_blend.unload()

        if enable_restore and ("DFL" not in blend_mode_value) and ("Raw" not in blend_mode_value):
            restorer = FaceRestorer(use_gpu=self.use_gpu() and not low_vram_mode)
            last_ui_update = 0.0

            def restore_progress(current: int, total_count: int) -> None:
                nonlocal last_ui_update
                now = time.time()
                if current != total_count and now - last_ui_update < 5.0:
                    return
                last_ui_update = now
                progress(0.7 + 0.2 * (current / max(total_count, 1)), desc=f"Enhancing faces... frame {current}/{total_count}")

            try:
                restorer.restore_batch(
                    info["frame_paths"],
                    info["frame_paths"],
                    model_name=self._restore_model_key(restore_model_text),
                    fidelity=fidelity,
                    visibility=restore_visibility,
                    preserve_eye_regions=keep_original_eyes or retarget_eye_motion,
                    progress_callback=restore_progress,
                )
            finally:
                restorer.unload()
            if keep_original_eyes:
                original_sources = original_frame_paths if original_frame_paths else info["frame_paths"]
                for frame_path, original_frame_path in zip(info["frame_paths"], original_sources):
                    original_bgr = image_read_bgr(original_frame_path)
                    processed_bgr = image_read_bgr(frame_path)
                    if advanced_mode and tracker is not None:
                        matched_pairs = tracker.match_frame(original_bgr, analyzer)
                        matched_faces = [face for face, assignment in matched_pairs if assignment is not None and assignment.action != "skip"]
                        processed_bgr = FaceSwapper.restore_frame_eyes_for_faces(original_bgr, processed_bgr, matched_faces)
                    else:
                        processed_bgr = FaceSwapper.restore_frame_eyes(
                            original_bgr,
                            processed_bgr,
                            analyzer,
                            target_face_indexes=target_indexes,
                            swap_all=swap_all,
                            gender_filter=gender_filter,
                        )
                    image_write_bgr(frame_path, processed_bgr)

        if preserve_obstructions:
            original_sources = original_frame_paths if original_frame_paths else info["frame_paths"]
            for frame_path, original_frame_path in zip(info["frame_paths"], original_sources):
                original_bgr = image_read_bgr(original_frame_path)
                processed_bgr = image_read_bgr(frame_path)
                if advanced_mode and tracker is not None:
                    matched_pairs = tracker.match_frame(processed_bgr, analyzer)
                    matched_faces = [face for face, assignment in matched_pairs if assignment is not None and assignment.action != "skip"]
                    processed_bgr = FaceSwapper.restore_frame_occlusions_for_faces(original_bgr, processed_bgr, matched_faces)
                else:
                    processed_bgr = FaceSwapper.restore_frame_occlusions(
                        original_bgr,
                        processed_bgr,
                        analyzer,
                        target_face_indexes=target_indexes,
                        swap_all=swap_all,
                        gender_filter=gender_filter,
                    )
                image_write_bgr(frame_path, processed_bgr)

        final_after_bgr = image_read_bgr(sample_frame_path)
        with self.preview_state_lock:
            self.preview_state["after_b64"] = encode_preview_frame(final_after_bgr, max_width=480)
        before_rgb, after_rgb = self.current_before_after_rgb()

        progress(0.95, desc="Assembling output video...")
        self.video_processor.assemble_video(
            info["frames_dir"],
            info["audio_path"],
            str(output_path),
            info["fps"],
            encoder=self._normalize_encoder(encoder_text),
            quality=int(crf),
        )
        self.video_processor.cleanup_temp(Path(video_path).stem)
        elapsed = time.time() - start_time
        app_state = False
        summary = (
            f"Done! Processed {total_frames} frames in {self._format_seconds(elapsed)}\n"
            f"{swapped_frames} frames had faces swapped\n"
            f"{skipped_frames} frame(s) were skipped because no face was found\n"
            f"Saved to {output_path} ({self._human_size(output_path.stat().st_size)})"
        )
        yield (
            self._banner("success", summary.replace("\n", "<br>")),
            summary,
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            self.preview_status_html(),
            gr.update(visible=True),
            gr.update(value=before_rgb, visible=before_rgb is not None),
            gr.update(value=after_rgb, visible=after_rgb is not None),
            gr.update(value=str(output_path), visible=True),
            gr.update(value=str(output_path), visible=True),
            self._video_start_button(True, not advanced_mode),
            app_state,
        )

    @safe_call("We couldn't start the expressionless video swap. Please check your inputs and try again.")
    def run_expressionless_video_swap(
        self,
        video_path: str | None,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_all: bool,
        target_indexes_text: str,
        gender_filter_text: str,
        swap_model_text: str,
        swap_strength: float,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model_text: str,
        fidelity: float,
        restore_visibility: float,
        blend_mode_value: str,
        colour_match_strength_value: float,
        sharpen_strength_value: float,
        use_texture_bank: bool,
        texture_transfer_strength: float,
        mouth_strength: float,
        brow_strength: float,
        mouth_close_strength: float,
        output_name: str,
        encoder_text: str,
        crf: int,
        low_vram_mode: bool,
        app_state,
        progress=gr.Progress(),
    ):
        if not video_path:
            raise gr.Error("Please upload a video first.")

        self.cancel_event.clear()
        app_state = True
        self._reset_preview_state()
        yield (
            self._progress_panel("Preparing your video...", 0, 1, "Extracting video frames", "waiting", "waiting"),
            "Starting expressionless video processing...",
            gr.update(visible=True),
            gr.update(value=None, visible=False),
            self.preview_status_html(),
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value="💀 Start Expressionless Swap", interactive=False),
            app_state,
        )

        analyzer = self.get_analyzer()
        source_data = self._resolve_source_data(source_type, face_model_name, source_image_path, analyzer)
        embedding = source_data["embedding"]
        copied_video = copy_to_workspace(video_path, INPUTS_DIR, Path(video_path).name)
        info = self.video_processor.extract_frames(str(copied_video))
        frame_paths = info["frame_paths"]
        total_frames = len(frame_paths)
        if total_frames == 0:
            raise gr.Error("We could not extract any frames from this video. Try a different video file.")

        target_indexes = self._parse_face_indexes(target_indexes_text)
        gender_filter = self._normalize_gender_filter(gender_filter_text)
        output_stem = sanitize_name(output_name or f"{Path(video_path).stem}_expressionless", fallback="faceforge_expressionless")
        output_path = OUTPUTS_DIR / f"{output_stem}.mp4"
        swap_model_key = self._normalize_swap_model(swap_model_text)
        swapper = FaceSwapper(swap_model_key, use_gpu=self.use_gpu())
        swapper.switch_model(swap_model_key)
        suppressor = ExpressionSuppressor()
        start_time = time.time()
        blend_mode_value = str(blend_mode_value or "")
        colour_match_strength_value = float(colour_match_strength_value)
        sharpen_strength_value = float(sharpen_strength_value)
        restorer_for_blend: FaceRestorer | None = None
        if "DFL" in blend_mode_value:
            restorer_for_blend = FaceRestorer(use_gpu=False)

        sample_frame_index = min(total_frames - 1, max(1, total_frames // 10))
        sample_frame_path = frame_paths[sample_frame_index]
        raw_sample_bgr = image_read_bgr(sample_frame_path)
        sample_preprocessed = self._apply_expressionless_preprocess(
            raw_sample_bgr,
            analyzer,
            suppressor,
            target_indexes=target_indexes,
            swap_all=swap_all,
            gender_filter=gender_filter,
            mouth_strength=float(mouth_strength),
            brow_strength=float(brow_strength),
            mouth_close_strength=float(mouth_close_strength),
        )
        with self.preview_state_lock:
            self.preview_state["before_b64"] = encode_preview_frame(sample_preprocessed, max_width=480)
            self.preview_state["sample_frame_index"] = sample_frame_index
            self.preview_state["total"] = total_frames
        raw_preview_rgb = decode_preview_frame(self.preview_state["before_b64"])

        preview_stop_event = threading.Event()
        self.preview_stop_event = preview_stop_event
        preview_thread = threading.Thread(
            target=preview_reader_thread,
            args=(lambda: self.latest_preview_frame_path, self.preview_state, self.preview_state_lock, preview_stop_event, 4.0),
            daemon=True,
        )
        preview_thread.start()

        yield (
            self._progress_panel(Path(video_path).name, 0, total_frames, "Flattening expressions and swapping", "waiting", "waiting"),
            f"Expressionless preview frame ready. Processing is starting from frame {sample_frame_index}.",
            gr.update(visible=True),
            gr.update(value=raw_preview_rgb, visible=raw_preview_rgb is not None),
            self.preview_status_html(),
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value="💀 Working...", interactive=False),
            app_state,
        )

        original_frame_paths: list[str] = []
        original_frames_dir = Path(info["frames_dir"]).parent / "original_frames"
        if preserve_obstructions or keep_original_eyes:
            original_frames_dir.mkdir(parents=True, exist_ok=True)

        swapped_frames = 0
        skipped_frames = 0
        last_ui_update = 0.0

        try:
            for index, frame_path in enumerate(frame_paths, start=1):
                if self.cancel_event.is_set():
                    self.video_processor.cleanup_temp(Path(video_path).stem)
                    app_state = False
                    yield (
                        self._banner("warning", "Processing cancelled. Partial output was not saved."),
                        "Expressionless processing cancelled by user.",
                        gr.update(visible=False),
                        gr.update(value=self.current_preview_rgb(), visible=self.current_preview_rgb() is not None),
                        self.preview_status_html(),
                        gr.update(visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value="💀 Start Expressionless Swap", interactive=True),
                        app_state,
                    )
                    return

                frame_bgr = image_read_bgr(frame_path)
                original_frame = frame_bgr.copy()
                flattened_bgr = self._apply_expressionless_preprocess(
                    frame_bgr,
                    analyzer,
                    suppressor,
                    target_indexes=target_indexes,
                    swap_all=swap_all,
                    gender_filter=gender_filter,
                    mouth_strength=float(mouth_strength),
                    brow_strength=float(brow_strength),
                    mouth_close_strength=float(mouth_close_strength),
                )

                if preserve_obstructions or keep_original_eyes:
                    original_frame_path = str(original_frames_dir / Path(frame_path).name)
                    image_write_bgr(original_frame_path, original_frame)
                    original_frame_paths.append(original_frame_path)

                result_bgr, face_count = swapper.swap_video_frame(
                    embedding,
                    flattened_bgr,
                    analyzer,
                    target_face_indexes=target_indexes,
                    swap_all=swap_all,
                    swap_strength=swap_strength,
                    gender_filter=gender_filter,
                    preserve_original_eyes=keep_original_eyes,
                )
                if use_texture_bank and source_data.get("texture_bank") is not None:
                    for swapped_face in swapper.last_swapped_faces:
                        result_bgr = swapper.apply_texture_bank_to_face(
                            result_bgr,
                            swapped_face,
                            source_data["texture_bank"],
                            strength=float(texture_transfer_strength),
                        )
                if "Raw" in blend_mode_value:
                    final_bgr = result_bgr
                elif "DFL" in blend_mode_value and restorer_for_blend is not None:
                    final_bgr = restorer_for_blend.dfl_blend_multi(
                        swapped_frame=result_bgr,
                        original_frame=flattened_bgr,
                        analyzer=analyzer,
                        colour_match_strength=colour_match_strength_value,
                        sharpen_strength=sharpen_strength_value,
                    )
                else:
                    final_bgr = result_bgr

                if retarget_eye_motion and not keep_original_eyes:
                    final_bgr = FaceSwapper.retarget_eye_motion_for_faces(
                        flattened_bgr,
                        final_bgr,
                        list(swapper.last_swapped_faces),
                        strength=float(eye_motion_strength),
                    )

                if keep_original_eyes:
                    final_bgr = FaceSwapper.restore_frame_eyes(
                        flattened_bgr,
                        final_bgr,
                        analyzer,
                        target_face_indexes=target_indexes,
                        swap_all=swap_all,
                        gender_filter=gender_filter,
                    )

                image_write_bgr(frame_path, final_bgr)
                self.latest_preview_frame_path = frame_path
                if face_count > 0:
                    swapped_frames += 1
                else:
                    skipped_frames += 1

                now = time.time()
                if now - last_ui_update >= 5.0 or index == total_frames:
                    last_ui_update = now
                    progress(index / total_frames, desc=f"Flattening and swapping... frame {index}/{total_frames}")
                    remaining = self._estimate_remaining(start_time, index, total_frames)
                    html = self._progress_panel(
                        Path(video_path).name,
                        index,
                        total_frames,
                        "Flattening expressions and swapping",
                        "active" if enable_restore else "waiting",
                        "waiting",
                        remaining,
                    )
                    log_lines = [
                        f"Frames processed: {index}/{total_frames}",
                        f"Frames with swaps: {swapped_frames}",
                        f"Frames skipped: {skipped_frames}",
                        f"Estimated time left: {remaining}",
                    ]
                    preview_rgb = self.current_preview_rgb()
                    yield (
                        html,
                        "\n".join(log_lines),
                        gr.update(visible=True),
                        gr.update(value=preview_rgb, visible=preview_rgb is not None),
                        self.preview_status_html(),
                        gr.update(visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value=None, visible=False),
                        gr.update(value="💀 Working...", interactive=False),
                        app_state,
                    )
        finally:
            if self.preview_stop_event is not None:
                self.preview_stop_event.set()
                preview_thread.join(timeout=5)
                self.preview_stop_event = None
            swapper.unload()
            if restorer_for_blend is not None:
                restorer_for_blend.unload()

        if enable_restore and ("DFL" not in blend_mode_value) and ("Raw" not in blend_mode_value):
            restorer = FaceRestorer(use_gpu=self.use_gpu() and not low_vram_mode)
            try:
                restorer.restore_batch(
                    info["frame_paths"],
                    info["frame_paths"],
                    model_name=self._restore_model_key(restore_model_text),
                    fidelity=fidelity,
                    visibility=restore_visibility,
                    preserve_eye_regions=keep_original_eyes or retarget_eye_motion,
                    progress_callback=lambda c, t: progress(0.7 + 0.2 * (c / max(t, 1)), desc=f"Enhancing faces... frame {c}/{t}") if c % 10 == 0 else None,
                )
            finally:
                restorer.unload()

        if preserve_obstructions:
            original_sources = original_frame_paths if original_frame_paths else info["frame_paths"]
            for frame_path, original_frame_path in zip(info["frame_paths"], original_sources):
                original_bgr = image_read_bgr(original_frame_path)
                processed_bgr = image_read_bgr(frame_path)
                processed_bgr = FaceSwapper.restore_frame_occlusions(
                    original_bgr,
                    processed_bgr,
                    analyzer,
                    target_face_indexes=target_indexes,
                    swap_all=swap_all,
                    gender_filter=gender_filter,
                )
                image_write_bgr(frame_path, processed_bgr)

        final_after_bgr = image_read_bgr(sample_frame_path)
        with self.preview_state_lock:
            self.preview_state["after_b64"] = encode_preview_frame(final_after_bgr, max_width=480)
        before_rgb, after_rgb = self.current_before_after_rgb()

        progress(0.95, desc="Assembling output video...")
        self.video_processor.assemble_video(
            info["frames_dir"],
            info["audio_path"],
            str(output_path),
            info["fps"],
            encoder=self._normalize_encoder(encoder_text),
            quality=int(crf),
        )
        self.video_processor.cleanup_temp(Path(video_path).stem)
        elapsed = time.time() - start_time
        app_state = False
        summary = (
            f"Done! Processed {total_frames} frames in {self._format_seconds(elapsed)}\n"
            f"{swapped_frames} frames had faces swapped\n"
            f"{skipped_frames} frame(s) were skipped because no face was found\n"
            f"Saved to {output_path} ({self._human_size(output_path.stat().st_size)})"
        )
        yield (
            self._banner("success", summary.replace('\n', '<br>')),
            summary,
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            self.preview_status_html(),
            gr.update(visible=True),
            gr.update(value=before_rgb, visible=before_rgb is not None),
            gr.update(value=after_rgb, visible=after_rgb is not None),
            gr.update(value=str(output_path), visible=True),
            gr.update(value=str(output_path), visible=True),
            gr.update(value="💀 Start Expressionless Swap", interactive=True),
            app_state,
        )

    def cancel_processing(self, app_state):
        self.cancel_event.set()
        task_queue.cancel_current()
        if self.preview_stop_event is not None:
            self.preview_stop_event.set()
        return (
            self._banner("warning", "Stopping after the current frame..."),
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            self.preview_status_html(),
            gr.update(visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            app_state,
        )

    # -------------------------------------------------------------------------
    # Task queue (queue panel)
    # -------------------------------------------------------------------------

    _STATUS_ICONS = {
        "queued": "⏳ Waiting",
        "running": "🔄 Running",
        "done": "✅ Done",
        "failed": "❌ Failed",
        "cancelled": "🚫 Cancelled",
    }

    def refresh_queue_table(self) -> list[list[Any]]:
        """Return rows for the queue Dataframe (last 10 tasks)."""
        tasks = task_queue.get_snapshot()[-10:]
        rows: list[list[Any]] = []
        for t in tasks:
            progress_text = t.progress or ""
            if t.status == TaskStatus.DONE and t.result and Path(str(t.result)).exists():
                progress_text = f"Saved: {Path(str(t.result)).name}"
            rows.append([
                t.task_id,
                (t.label[:40] + "…") if len(t.label) > 40 else t.label,
                self._STATUS_ICONS.get(t.status.value, t.status.value),
                (progress_text[:80] + "…") if len(progress_text) > 80 else progress_text,
                t.duration_str(),
            ])
        return rows

    def refresh_video_queue_ui(self):
        rows = self.refresh_queue_table()
        video_tasks = [
            task for task in task_queue.get_snapshot()
            if not task.label.startswith("[Restore]") and not task.label.startswith("[Image]")
        ]
        if not video_tasks:
            return rows, gr.update(), gr.update()
        latest = video_tasks[-1]
        if (
            latest.status != TaskStatus.DONE
            or not latest.result
            or not Path(str(latest.result)).exists()
        ):
            return (
                rows,
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )
        if latest.task_id == self.last_presented_video_task_id:
            return rows, gr.update(), gr.update()
        self.last_presented_video_task_id = latest.task_id
        return (
            rows,
            gr.update(value=str(latest.result), visible=True),
            gr.update(value=str(latest.result), visible=True),
        )

    def refresh_image_queue_ui(self):
        rows = self.refresh_queue_table()
        image_tasks = [
            task for task in task_queue.get_snapshot()
            if task.label.startswith("[Image]")
        ]
        if not image_tasks:
            return rows, gr.update()
        latest = image_tasks[-1]
        if (
            latest.status != TaskStatus.DONE
            or not latest.result
            or not Path(str(latest.result)).exists()
        ):
            return rows, gr.update()
        if latest.task_id == getattr(self, "last_presented_image_task_id", ""):
            return rows, gr.update()
        self.last_presented_image_task_id = latest.task_id
        return rows, gr.update(value=str(latest.result), visible=True)

    def queue_stop_current(self) -> str:
        task_queue.cancel_current()
        return "⏹ Stop signal sent to current task. It will stop at the next frame check."

    def queue_clear_done(self) -> list[list[Any]]:
        task_queue.clear_completed()
        return self.refresh_queue_table()

    def queue_cancel_all(self) -> str:
        task_queue.cancel_all_queued()
        return "🗑 All waiting tasks cancelled."

    @safe_call("We couldn't add the job to the queue. Check your inputs and try again.")
    def add_video_swap_task(
        self,
        video_path: str | None,
        video_mode_text: str,
        confirmed_assignments_state,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        swap_all: bool,
        target_indexes_text: str,
        gender_filter_text: str,
        swap_model_text: str,
        swap_strength: float,
        keep_original_eyes: bool,
        preserve_obstructions: bool,
        retarget_eye_motion: bool,
        eye_motion_strength: float,
        enable_restore: bool,
        restore_model_text: str,
        fidelity: float,
        restore_visibility: float,
        blend_mode_value: str,
        colour_match_strength_value: float,
        sharpen_strength_value: float,
        use_texture_bank: bool,
        texture_transfer_strength: float,
        output_name: str,
        encoder_text: str,
        crf: int,
        video_backend: str,
        static_expression_enabled: bool,
        static_expression_reference: str | None,
        low_vram_mode: bool,
    ) -> tuple[str, list[list[Any]], dict[str, Any], dict[str, Any]]:
        if not video_path:
            raise gr.Error("Please upload a video first.")
        advanced_mode = video_mode_text.startswith("Advanced")
        if advanced_mode and not (confirmed_assignments_state or []):
            raise gr.Error("Confirm the people assignments first, then start the video swap.")
        if static_expression_enabled:
            if not static_expression_reference:
                raise gr.Error("Select an expression reference image before enabling Static Expression.")
            if keep_original_eyes or retarget_eye_motion:
                raise gr.Error(
                    "Static Expression requires Keep Original Eyes and Retarget Eye Motion to be off."
                )
            if advanced_mode or bool(swap_all) or len(self._parse_face_indexes(target_indexes_text)) != 1:
                raise gr.Error(
                    "Static Expression currently supports one selected target face per video."
                )
        video_name = Path(video_path).name if video_path else "video"
        model_label = face_model_name if face_model_name and face_model_name != EMPTY_MODEL_MESSAGE else "photo"
        output_detail = "multiple_faces" if advanced_mode else Path(str(model_label)).stem
        staged_video, resolved_output_name = prepare_queued_media(
            video_path,
            output_name,
            "faceswap",
            output_detail,
            ".mp4",
        )
        staged_source_image: Path | None = None
        staged_expression_image: Path | None = None
        source_image_for_task = source_image_path
        if source_type.startswith("Use a Source Photo"):
            if not source_image_path:
                staged_video.unlink(missing_ok=True)
                raise gr.Error("Please select a source photo first.")
            source_photo = Path(source_image_path)
            try:
                staged_source_image = copy_to_workspace(
                    source_photo,
                    INPUTS_DIR,
                    f"{resolved_output_name}_source_face{source_photo.suffix.lower()}",
                )
            except Exception:
                staged_video.unlink(missing_ok=True)
                raise
            source_image_for_task = str(staged_source_image)
        expression_image_for_task = static_expression_reference
        if static_expression_enabled:
            expression_photo = Path(str(static_expression_reference))
            try:
                staged_expression_image = copy_to_workspace(
                    expression_photo,
                    INPUTS_DIR,
                    f"{resolved_output_name}_static_expression{expression_photo.suffix.lower()}",
                )
            except Exception:
                staged_video.unlink(missing_ok=True)
                if staged_source_image is not None:
                    staged_source_image.unlink(missing_ok=True)
                raise
            expression_image_for_task = str(staged_expression_image)
        save_settings(
            {
                "video_mode": str(video_mode_text),
                "source_type": str(source_type),
                "face_model_name": str(face_model_name or ""),
                "swap_all": bool(swap_all),
                "target_indexes": str(target_indexes_text),
                "gender_filter": str(gender_filter_text),
                "swap_model": self._normalize_swap_model(swap_model_text),
                "swap_strength": float(swap_strength),
                "keep_original_eyes": bool(keep_original_eyes),
                "preserve_obstructions": bool(preserve_obstructions),
                "retarget_eye_motion": bool(retarget_eye_motion),
                "eye_motion_strength": float(eye_motion_strength),
                "enable_restore": bool(enable_restore),
                "restore_model": str(restore_model_text),
                "fidelity": float(fidelity),
                "restore_visibility": float(restore_visibility),
                "blend_mode": str(blend_mode_value),
                "colour_match_strength": float(colour_match_strength_value),
                "sharpen_strength": float(sharpen_strength_value),
                "use_texture_bank": bool(use_texture_bank),
                "texture_transfer_strength": float(texture_transfer_strength),
                "encoder": str(encoder_text),
                "crf": int(crf),
                "video_backend": str(video_backend or "Automatic"),
                "low_vram_mode": bool(low_vram_mode),
            }
        )
        label = f"{video_name} → {resolved_output_name}.mp4"

        def run_queued_swap(**kwargs):
            try:
                return self._execute_video_swap(**kwargs)
            finally:
                staged_video.unlink(missing_ok=True)
                if staged_source_image is not None:
                    staged_source_image.unlink(missing_ok=True)
                if staged_expression_image is not None:
                    staged_expression_image.unlink(missing_ok=True)

        try:
            task_id = task_queue.add_task(
                label=label,
                fn=run_queued_swap,
                video_path=str(staged_video),
                video_mode_text=video_mode_text,
                confirmed_assignments_state=confirmed_assignments_state,
                source_type=source_type,
                face_model_name=face_model_name,
                source_image_path=source_image_for_task,
                swap_all=swap_all,
                target_indexes_text=target_indexes_text,
                gender_filter_text=gender_filter_text,
                swap_model_text=swap_model_text,
                swap_strength=swap_strength,
                keep_original_eyes=keep_original_eyes,
                preserve_obstructions=preserve_obstructions,
                retarget_eye_motion=bool(retarget_eye_motion),
                eye_motion_strength=float(eye_motion_strength),
                enable_restore=enable_restore,
                restore_model_text=restore_model_text,
                fidelity=fidelity,
                restore_visibility=restore_visibility,
                blend_mode_value=str(blend_mode_value),
                colour_match_strength_value=float(colour_match_strength_value),
                sharpen_strength_value=float(sharpen_strength_value),
                use_texture_bank=bool(use_texture_bank),
                texture_transfer_strength=float(texture_transfer_strength),
                output_name=resolved_output_name,
                encoder_text=encoder_text,
                crf=crf,
                video_backend=str(video_backend or "Automatic"),
                low_vram_mode=low_vram_mode,
                static_expression_enabled=bool(static_expression_enabled),
                static_expression_reference=expression_image_for_task,
            )
        except Exception:
            staged_video.unlink(missing_ok=True)
            if staged_source_image is not None:
                staged_source_image.unlink(missing_ok=True)
            if staged_expression_image is not None:
                staged_expression_image.unlink(missing_ok=True)
            raise
        msg = f"Added to queue: {video_name} (ID: {task_id}). Saves automatically as {resolved_output_name}.mp4"
        # A queued job must not leave the previous job's preview looking like
        # its result. The queue timer will reveal this task's output only after
        # it reaches DONE.
        return (
            msg,
            self.refresh_queue_table(),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
        )

    @safe_call("We couldn't add the restoration job. Check the selected media and settings.")
    def add_restoration_task(
        self,
        media_path: str | None,
        restore_model_text: str,
        fidelity: float,
        visibility: float,
        output_name: str,
        backend: str,
        encoder_text: str,
        crf: int,
    ) -> tuple[str, list[list[Any]]]:
        if not media_path:
            raise gr.Error("Select an image or video first.")
        path = Path(media_path)
        if not path.exists():
            raise gr.Error("The selected media file is no longer available.")
        supported = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov", ".mkv", ".avi", ".webm"}
        if path.suffix.lower() not in supported:
            raise gr.Error("Use a supported image or video file.")
        output_suffix = ".png" if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} else ".mp4"
        model_detail = self._restore_model_key(restore_model_text)
        staged_media, resolved_output_name = prepare_queued_media(
            path,
            output_name,
            "restore",
            model_detail,
            output_suffix,
        )
        save_settings(
            {
                "restore_model": str(restore_model_text),
                "fidelity": float(fidelity),
                "restore_visibility": float(visibility),
                "restoration_backend": str(backend or "Automatic"),
                "encoder": str(encoder_text),
                "crf": int(crf),
            }
        )
        label = f"[Restore] {path.name} → {resolved_output_name}{output_suffix}"

        def run_queued_restoration(**kwargs):
            try:
                return self._execute_restoration_media(**kwargs)
            finally:
                staged_media.unlink(missing_ok=True)

        try:
            task_id = task_queue.add_task(
                label=label,
                fn=run_queued_restoration,
                media_path=str(staged_media),
                restore_model_text=restore_model_text,
                fidelity=float(fidelity),
                visibility=float(visibility),
                output_name=resolved_output_name,
                backend=str(backend or "Automatic"),
                encoder_text=encoder_text,
                crf=int(crf),
            )
        except Exception:
            staged_media.unlink(missing_ok=True)
            raise
        message = f"Added to queue: {path.name} (ID: {task_id}). Saves automatically as {resolved_output_name}{output_suffix}"
        return message, self.refresh_queue_table()

    def _execute_restoration_media(
        self,
        *,
        media_path: str,
        restore_model_text: str,
        fidelity: float,
        visibility: float,
        output_name: str,
        backend: str,
        encoder_text: str,
        crf: int,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> str:
        source = Path(media_path)
        model_name = self._restore_model_key(restore_model_text)
        output_stem = sanitize_name(output_name or f"{source.stem}_restored", fallback="restored_media")
        image_extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        if source.suffix.lower() in image_extensions:
            output_path = OUTPUTS_DIR / f"{output_stem}.png"
            partial = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.partial.png")
            restorer = FaceRestorer(use_gpu=self.use_gpu())
            try:
                if progress_callback:
                    progress_callback("Backend: Optimized PyTorch - restoration-only image")
                frame = image_read_bgr(source)
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("cancelled")
                restored = restorer.restore(
                    frame,
                    model_name=model_name,
                    fidelity=fidelity,
                    visibility=visibility,
                    only_on_swapped=False,
                )
                image_write_bgr(partial, restored)
                validated = image_read_bgr(partial)
                if validated.shape != frame.shape:
                    raise RuntimeError("output validation failed: restored image dimensions changed")
                os.replace(partial, output_path)
                details = {
                    "resolved_backend": "Optimized PyTorch",
                    "fallback_reason": "",
                    "media_type": "image",
                }
            finally:
                restorer.unload()
                partial.unlink(missing_ok=True)
        else:
            output_path = OUTPUTS_DIR / f"{output_stem}.mp4"
            service = VideoRestorationService(queue_size=4)
            result = service.process(
                source,
                output_path,
                model_name=model_name,
                fidelity=fidelity,
                visibility=visibility,
                backend=backend,
                encoder=self._normalize_encoder(encoder_text),
                quality=crf,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
            if result.cancelled:
                raise RuntimeError("cancelled")
            if result.errors:
                raise RuntimeError("; ".join(result.errors))
            plan = result.diagnostics.get("workload_plan", {})
            details = {
                "resolved_backend": plan.get("selected_backend", backend),
                "fallback_reason": plan.get("fallback_reason") or "",
                "media_type": "video",
                "workload_plan": plan,
                "elapsed_ms": result.elapsed_ms,
                "fps": result.fps,
            }
        self.restoration_job_details[str(output_path)] = details
        return str(output_path)

    def refresh_restoration_queue_ui(self):
        rows = self.refresh_queue_table()
        completed = [
            task
            for task in task_queue.get_snapshot()
            if task.status == TaskStatus.DONE
            and task.label.startswith("[Restore]")
            and task.result
            and Path(str(task.result)).exists()
        ]
        if not completed:
            return rows, gr.update(), gr.update(), gr.update(), gr.update()
        latest = completed[-1]
        if latest.task_id == self.last_presented_restoration_task_id:
            return rows, gr.update(), gr.update(), gr.update(), gr.update()
        self.last_presented_restoration_task_id = latest.task_id
        result_path = str(latest.result)
        details = self.restoration_job_details.get(result_path, {})
        backend = details.get("resolved_backend", "Unknown")
        fallback = details.get("fallback_reason", "")
        status = f"Completed with {backend}" + (f" - fallback: {fallback}" if fallback else "")
        is_image = details.get("media_type") == "image"
        return (
            rows,
            gr.update(value=result_path if is_image else None, visible=is_image),
            gr.update(value=result_path if not is_image else None, visible=not is_image),
            gr.update(value=result_path, visible=True),
            self._banner("success", status),
        )

    def video_info(self, video_path: str | None) -> str:
        if not video_path:
            return self._info_card("Upload a video to see its details here")
        try:
            info = self.video_processor.get_video_info(video_path)
            estimate_seconds = int(info["total_frames"] * 0.5)
            return f"""
            <div class="panel-card">
                <div class="good-text">✓ Video loaded</div>
                <div>Duration: {self._format_seconds(info['duration'])}</div>
                <div>Resolution: {info['width']} × {info['height']}</div>
                <div>Frame rate: {info['fps']:.2f} fps</div>
                <div>Total frames: {info['total_frames']}</div>
                <div>Has audio: {'Yes' if info['has_audio'] else 'No'}</div>
                <div>Estimated processing time: ~{self._format_seconds(estimate_seconds)}</div>
            </div>
            """
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Video info failed")
            return self._banner("error", map_exception_to_message(exc, "We couldn't read that video file. Try another video file."))

    @safe_call("We couldn't scan the video for faces. Try another video or a shorter clip.")
    def prepare_video_setup(
        self,
        video_path: str | None,
        mode_text: str,
    ) -> tuple[Any, ...]:
        simple_mode = mode_text.startswith("Simple")
        if not video_path:
            return (
                self._info_card("Upload a video to see its details here"),
                [],
                self._banner("info", "Simple mode is ready. Upload a video to begin.") if simple_mode else self._banner("info", "Upload a video to scan for people."),
                "",
                gr.Button(visible=False),
                self._video_start_button(False, mode_text.startswith("Simple")),
                gr.Group(visible=simple_mode),
                gr.Group(visible=not simple_mode),
                *self._empty_multi_card_updates(),
            )

        info_html = self.video_info(video_path)
        if simple_mode:
            return (
                info_html,
                [],
                "",
                "",
                gr.Button(visible=False),
                self._video_start_button(True, True),
                gr.Group(visible=True),
                gr.Group(visible=False),
                *self._empty_multi_card_updates(),
            )

        analyzer = self.get_analyzer()
        samples = self.video_sampler.sample_faces(video_path, analyzer, max_frames_to_scan=30, target_face_count=MAX_MULTI_ASSIGNMENTS)
        setup_html = self._banner("success", f"Found {len(samples)} unique person(s) in the video.") if samples else self._banner("warning", "No faces were found in the sampled frames yet.")
        warning_html = ""
        if len(samples) > 6:
            warning_html = self._banner(
                "warning",
                "6 people detected. Processing many faces at once will be slower and may stress a 6 GB GPU. Consider skipping background faces.",
            )
        start_button = self._video_start_button(False, False)
        return (
            info_html,
            samples,
            setup_html,
            warning_html,
            gr.Button(visible=bool(samples)),
            start_button,
            gr.Group(visible=False),
            gr.Group(visible=True),
            *self._build_multi_card_updates(samples),
        )

    def set_video_mode(
        self,
        mode_text: str,
        sampled_faces_state,
        confirmed_assignments_state,
    ) -> tuple[gr.Group, gr.Group, str, gr.Button]:
        advanced = mode_text.startswith("Advanced")
        has_confirmed = bool(confirmed_assignments_state)
        setup_status = self._banner("info", "Advanced mode lets you assign each detected person separately.") if advanced else ""
        return (
            gr.Group(visible=not advanced),
            gr.Group(visible=advanced),
            setup_status,
            self._video_start_button((not advanced) or has_confirmed, not advanced),
        )

    def update_assignment_action(self, action_text: str) -> tuple[gr.Dropdown, gr.Image, str]:
        use_model = action_text == "Swap with Face Model"
        use_photo = action_text == "Swap with Photo"
        if use_model:
            models = self.list_model_names()
            dropdown = gr.Dropdown(
                choices=models or [EMPTY_MODEL_MESSAGE],
                value=(models[0] if models else EMPTY_MODEL_MESSAGE),
                interactive=bool(models),
                visible=True,
            )
            return dropdown, gr.Image(visible=False), self._assignment_card_status(action_text)
        if use_photo:
            return gr.Dropdown(visible=False), gr.Image(visible=True), self._assignment_card_status(action_text)
        return gr.Dropdown(visible=False), gr.Image(visible=False), self._assignment_card_status(action_text)

    @safe_call("We couldn't confirm the person assignments. Please check the selections and try again.")
    def confirm_multi_assignments(self, sampled_faces_state, *card_values):
        sampled_faces = list(sampled_faces_state or [])
        if not sampled_faces:
            raise gr.Error("Upload a video first so FaceForge can detect the people in it.")

        analyzer = self.get_analyzer()
        builder = FaceModelBuilder(analyzer)
        assignments: list[SwapAssignment] = []
        summary_lines: list[str] = []
        swap_count = 0

        for index, sample in enumerate(sampled_faces):
            base = index * 5
            label = str(card_values[base]).strip() or f"Person {index + 1}"
            action_text = str(card_values[base + 1])
            model_name = card_values[base + 2]
            source_photo_path = card_values[base + 3]
            threshold = float(card_values[base + 4])

            action = "skip"
            face_model_path = ""
            face_model_embedding = None
            face_model_texture_bank = None
            source_photo_workspace = ""
            source_photo_embedding = None

            if action_text == "Swap with Face Model":
                if not model_name or model_name == EMPTY_MODEL_MESSAGE:
                    raise gr.Error(f"Choose a face model for {label}, or switch that person to Skip.")
                model_path = builder.resolve_model_path(str(model_name))
                face_model_path = str(model_path)
                face_model_data = builder.load_face_model(str(model_path))
                face_model_embedding = face_model_data["embedding"]
                face_model_texture_bank = face_model_data.get("texture_bank")
                action = "swap_model"
                swap_count += 1
                summary_lines.append(f"✓ {label} → face model: {model_path.name}")
            elif action_text == "Swap with Photo":
                if not source_photo_path:
                    raise gr.Error(f"Upload a source photo for {label}, or switch that person to Skip.")
                copied_photo = copy_to_workspace(source_photo_path, INPUTS_DIR, f"multi_source_{index:02d}{Path(source_photo_path).suffix}")
                source_photo_workspace = str(copied_photo)
                source_face = analyzer.get_face_by_index(image_read_bgr(copied_photo), 0)
                if source_face is None:
                    raise gr.Error(f"We couldn't find a face in the source photo for {label}.")
                source_photo_embedding = np.asarray(source_face.embedding, dtype=np.float32)
                action = "swap_photo"
                swap_count += 1
                summary_lines.append(f"✓ {label} → source photo: {Path(copied_photo).name}")
            else:
                summary_lines.append(f"○ {label} → Skip (leave alone)")

            assignment = SwapAssignment(
                slot_id=index,
                label=label,
                reference_embedding=np.asarray(sample["embedding"], dtype=np.float32),
                reference_face_crop=np.asarray(sample["face_crop"], dtype=np.uint8),
                action=action,
                face_model_path=face_model_path,
                face_model_embedding=face_model_embedding,
                face_model_texture_bank=face_model_texture_bank,
                source_photo_path=source_photo_workspace,
                source_photo_embedding=source_photo_embedding,
                similarity_threshold=threshold,
            )
            assignments.append(assignment)

        summary = (
            "Ready to swap:<br>"
            + "<br>".join(summary_lines)
            + f"<br><br>{len(assignments)} people detected · {swap_count} will be swapped · {len(assignments) - swap_count} will be left alone"
        )
        return [assignment.to_state_dict() for assignment in assignments], self._banner("success", summary), self._video_start_button(True, False)

    def refresh_dropdowns_extended(self) -> tuple[Any, ...]:
        models = self.list_model_names()
        build_status = self.get_top_tab_status("build")
        table = self.models_table()
        if models:
            dropdown_update = gr.Dropdown(choices=models, value=models[0], interactive=True)
        else:
            dropdown_update = gr.Dropdown(choices=[EMPTY_MODEL_MESSAGE], value=EMPTY_MODEL_MESSAGE, interactive=False)
        results: list[Any] = [dropdown_update, dropdown_update, build_status, "", table]
        for _ in range(MAX_MULTI_ASSIGNMENTS):
            results.append(dropdown_update)
        return tuple(results)

    def _build_multi_card_updates(self, samples: list[dict[str, Any]]) -> list[Any]:
        updates: list[Any] = []
        models = self.list_model_names()
        model_choices = models or [EMPTY_MODEL_MESSAGE]
        for index in range(MAX_MULTI_ASSIGNMENTS):
            if index < len(samples):
                sample = samples[index]
                crop_rgb = cv2.cvtColor(np.asarray(sample["face_crop"], dtype=np.uint8), cv2.COLOR_BGR2RGB)
                action = "Swap with Face Model"
                updates.extend(
                    [
                        gr.Group(visible=True),
                        crop_rgb,
                        self._assignment_card_status(action, f"Person {index + 1}"),
                        gr.Textbox(value=f"Person {index + 1}"),
                        gr.Radio(value=action),
                        gr.Dropdown(choices=model_choices, value=model_choices[0], interactive=bool(models), visible=True),
                        gr.Image(value=None, visible=False),
                        gr.Slider(value=0.45),
                    ]
                )
            else:
                updates.extend(self._empty_single_card_update())
        return updates

    def _empty_multi_card_updates(self) -> list[Any]:
        updates: list[Any] = []
        for _ in range(MAX_MULTI_ASSIGNMENTS):
            updates.extend(self._empty_single_card_update())
        return updates

    def _empty_single_card_update(self) -> list[Any]:
        return [
            gr.Group(visible=False),
            None,
            "",
            gr.Textbox(value=""),
            gr.Radio(value="Skip this person"),
            gr.Dropdown(choices=[EMPTY_MODEL_MESSAGE], value=EMPTY_MODEL_MESSAGE, interactive=False, visible=False),
            gr.Image(value=None, visible=False),
            gr.Slider(value=0.45),
        ]

    def _video_start_button(self, interactive: bool, simple_mode: bool):
        if simple_mode:
            text = "🚀 Start Face Swap"
        elif interactive:
            text = "🚀 Start Face Swap"
        else:
            text = "🚀 Start Face Swap (confirm assignments first)"
        return gr.update(value=text, interactive=interactive)

    @staticmethod
    def _assignment_card_status(action_text: str, label: str = "") -> str:
        prefix = f"<b>{label}</b><br>" if label else ""
        if action_text == "Skip this person":
            return f"<div class='panel-card' style='border-color:#6e7681'>{prefix}<span style='color:#8b949e'>Skip this person</span></div>"
        return f"<div class='panel-card' style='border-color:#3fb950'>{prefix}<span class='good-text'>{action_text}</span></div>"

    def update_source_visibility(self, source_type: str) -> tuple[gr.Dropdown, gr.Image]:
        use_model = source_type.startswith("Use a Face Model")
        models = self.list_model_names()
        if use_model:
            if models:
                dropdown = gr.Dropdown(choices=models, value=models[0], interactive=True, visible=True)
            else:
                dropdown = gr.Dropdown(choices=[EMPTY_MODEL_MESSAGE], value=EMPTY_MODEL_MESSAGE, interactive=False, visible=True)
            return dropdown, gr.Image(visible=False)
        return gr.Dropdown(visible=False), gr.Image(visible=True)

    def system_info_html(self) -> str:
        disk = shutil.disk_usage(BASE_DIR.drive if BASE_DIR.drive else "G:/")
        used = disk.total - disk.free
        return f"""
        <div class="panel-card">
            <div><b>GPU:</b> {device_summary()}</div>
            <div><b>Python:</b> {os.sys.version.split()[0]}</div>
            <div><b>App location:</b> G:/FaceForge/</div>
            <div><b>Disk space on G:</b> {self._human_size(used)} used / {self._human_size(disk.total)} total</div>
        </div>
        """

    def model_status_html(self) -> str:
        checks = [
            ("inswapper_128.onnx", INSIGHTFACE_DIR / "inswapper_128.onnx"),
            ("codeformer-v0.1.0.pth", FACERESTORE_DIR / "codeformer-v0.1.0.pth"),
            ("GFPGANv1.4.pth", FACERESTORE_DIR / "GFPGANv1.4.pth"),
            ("buffalo_l", INSIGHTFACE_DIR / "models" / "buffalo_l"),
        ]
        rows = []
        for name, path in checks:
            exists = path.exists()
            size = self._folder_size(path) if path.is_dir() else (path.stat().st_size if exists else 0)
            badge = self._badge("✓ OK", "#3fb950") if exists else self._badge("Missing", "#f85149")
            rows.append(f"<tr><td>{name}</td><td>{self._human_size(size) if exists else '-'}</td><td>{badge}</td></tr>")
        return (
            "<div class='panel-card'><table class='status-table'>"
            "<tr><th>Model file</th><th>Size</th><th>Status</th></tr>"
            + "".join(rows)
            + "</table></div>"
        )

    def open_outputs(self) -> str:
        os.startfile(str(OUTPUTS_DIR))
        return self._banner("success", "Opened the output folder.")

    def clear_temp(self) -> str:
        before = self._folder_size(TEMP_DIR)
        clear_directory_contents(TEMP_DIR)
        return self._banner("success", f"✓ Cleared {self._human_size(before)} of temporary files.")

    @safe_call("We couldn't run the swap pipeline debug test.")
    def test_swap_pipeline_debug(self, video_path: str | None, face_model_name: str | None) -> str:
        if not video_path:
            raise gr.Error("Upload a video first in the Video tab, then run this debug test.")
        if not face_model_name or face_model_name == EMPTY_MODEL_MESSAGE:
            raise gr.Error("Choose a saved face model first in the Video tab.")

        analyzer = self.get_analyzer()
        builder = FaceModelBuilder(analyzer)
        model_path = builder.resolve_model_path(face_model_name)
        embedding = builder.load_face_model(str(model_path))["embedding"]

        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        candidate_indexes = [0]
        if frame_count > 1:
            candidate_indexes.extend([max(1, frame_count // 10), max(1, frame_count // 4), max(1, frame_count // 2)])
        frame = None
        used_index = 0
        for index in dict.fromkeys(candidate_indexes):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, candidate = cap.read()
            if not ok or candidate is None:
                continue
            if self.get_analyzer().get_faces(candidate):
                frame = candidate
                used_index = index
                break
            if frame is None:
                frame = candidate
                used_index = index
        cap.release()
        if frame is None:
            raise gr.Error("Could not read a usable frame from that video.")

        swapper = FaceSwapper(self._normalize_swap_model(self.last_settings.swap_model), use_gpu=self.use_gpu())
        try:
            result, swapped_count = swapper.swap_video_frame(
                source_embedding=embedding,
                frame_bgr=frame,
                analyzer=analyzer,
            )
        finally:
            swapper.unload()

        debug_path = BASE_DIR / "debug_swap_test.jpg"
        image_write_bgr(debug_path, result)
        diff = float(np.mean(np.abs(result.astype(np.float32) - frame.astype(np.float32))))
        if diff < 1.0 or swapped_count <= 0:
            return self._banner("warning", f"WARNING: Swap produced little or no visible change on test frame {used_index} (diff={diff:.4f}, swapped={swapped_count}). Check {debug_path}.")
        return self._banner("success", f"Swap working correctly on test frame {used_index} (diff={diff:.4f}, swapped={swapped_count}). Check {debug_path}.")

    def recheck_models(self) -> tuple[str, str]:
        return self.model_status_html(), self._banner("success", "Re-check complete. Missing files will be shown in red above.")

    def close_welcome(self) -> gr.HTML:
        FIRST_RUN_FILE.write_text("seen", encoding="utf-8")
        return gr.HTML(visible=False)

    def welcome_modal_html(self) -> gr.HTML:
        html = """
        <div class="welcome-overlay" id="faceforge-welcome-overlay" style="display:none;">
            <div class="welcome-modal">
                <button class="welcome-close" onclick="this.closest('.welcome-overlay').style.display='none'; try { localStorage.setItem('faceforge_welcome_seen', '1'); } catch (e) {}" aria-label="Close welcome popup">×</button>
                <h1>Welcome to FaceForge!</h1>
                <p>Here's how this app works in 3 steps:</p>
                <div class="welcome-step"><b>🧬 Step 1: Build a Face Model</b><br>Upload 10-20 photos of the person whose face you want to USE as the replacement. The app will learn their face. Takes about 10 seconds.</div>
                <div class="welcome-step"><b>🖼️ Step 2: Test on a Photo First</b><br>Before doing a whole video, test your face model on a single photo. This is fast and lets you check the quality.</div>
                <div class="welcome-step"><b>🎬 Step 3: Swap the Video</b><br>Upload your video, pick your face model, click Start. The app handles everything else.</div>
                <button class="welcome-dismiss" onclick="this.closest('.welcome-overlay').style.display='none'; try { localStorage.setItem('faceforge_welcome_seen', '1'); } catch (e) {}">Got it, let's go!</button>
            </div>
        </div>
        <script>
        (() => {
            const storageKey = "faceforge_welcome_seen";
            const overlayId = "faceforge-welcome-overlay";
            const showIfNeeded = () => {
                const overlay = document.getElementById(overlayId);
                if (!overlay) return;
                let seen = false;
                try { seen = localStorage.getItem(storageKey) === "1"; } catch (e) {}
                overlay.style.display = seen ? "none" : "flex";
            };
            setTimeout(showIfNeeded, 0);
        })();
        </script>
        """
        return gr.HTML(value=html, visible=True)

    def _resolve_source_data(
        self,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        analyzer: FaceAnalyzer,
    ) -> dict[str, Any]:
        builder = FaceModelBuilder(analyzer)
        if source_type.startswith("Use a Face Model"):
            if not face_model_name or face_model_name == EMPTY_MODEL_MESSAGE:
                raise gr.Error("You do not have a saved face model yet. Go to the Build Face Model tab first.")
            path = builder.resolve_model_path(face_model_name)
            loaded = builder.load_face_model(str(path))
            return {
                "embedding": loaded["embedding"],
                "texture_bank": loaded.get("texture_bank"),
                "source_kind": "face_model",
            }
        if not source_image_path:
            raise gr.Error("Please upload a source photo for the replacement face.")
        source_bgr = image_read_bgr(source_image_path)
        face = analyzer.get_face_by_index(source_bgr, 0)
        if face is None:
            raise gr.Error("We couldn't find a face in the source photo. Try a clearer face photo.")
        return {
            "embedding": np.asarray(face.embedding, dtype=np.float32),
            "texture_bank": None,
            "source_kind": "photo",
        }

    def _resolve_source_embedding(
        self,
        source_type: str,
        face_model_name: str | None,
        source_image_path: str | None,
        analyzer: FaceAnalyzer,
    ) -> np.ndarray:
        return np.asarray(
            self._resolve_source_data(
                source_type,
                face_model_name,
                source_image_path,
                analyzer,
            )["embedding"],
            dtype=np.float32,
        )

    def _read_metadata_count(self, path: Path) -> str:
        try:
            builder = FaceModelBuilder(self.get_analyzer())
            return str(builder.read_face_model_info(path).get("count", "?"))
        except Exception:  # noqa: BLE001
            return "?"

    @staticmethod
    def _normalize_blend_method(text: str) -> str:
        if text.lower().startswith("mean"):
            return "mean"
        if text.lower().startswith("median"):
            return "median"
        return "mode"

    @staticmethod
    def _normalize_swap_model(text: str) -> str:
        value = str(text or "").split(" — ")[0].strip()
        if value in FaceSwapper.MODEL_CONFIGS:
            if value in {"ghost_1_256", "ghost_2_256", "uniface_256"}:
                return "inswapper_128"
            return value
        if value.startswith("inswapper_128_fp16"):
            return "inswapper_128_fp16"
        if value.startswith("ghost_1_256"):
            return "inswapper_128"
        if value.startswith("ghost_2_256"):
            return "inswapper_128"
        if value.startswith("uniface_256"):
            return "inswapper_128"
        if value.startswith("reswapper_256"):
            return "reswapper_256"
        return "inswapper_128"

    @staticmethod
    def _swap_model_choices() -> list[str]:
        return [
            "inswapper_128 — Standard (fast)",
            "inswapper_128_fp16 — Standard FP16 (faster)",
            "reswapper_256 — High Fidelity (Experimental, more texture)",
        ]

    @classmethod
    def _swap_model_label(cls, model_key: str) -> str:
        normalized = cls._normalize_swap_model(model_key)
        for choice in cls._swap_model_choices():
            if choice.startswith(normalized):
                return choice
        return cls._swap_model_choices()[0]

    @staticmethod
    def _normalize_encoder(text: str) -> str:
        return "libx265" if "libx265" in text else "libx264"

    @staticmethod
    def _normalize_gender_filter(text: str) -> str:
        lowered = text.lower()
        if "male" in lowered and "female" not in lowered:
            return "male"
        if "female" in lowered:
            return "female"
        return "all"

    @staticmethod
    def _parse_face_indexes(text: str) -> list[int]:
        values: list[int] = []
        for chunk in str(text).split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                values.append(max(0, int(chunk)))
            except ValueError:
                continue
        return values or [0]

    def _select_simple_faces(
        self,
        frame_bgr: np.ndarray,
        analyzer: FaceAnalyzer,
        *,
        target_indexes: list[int],
        swap_all: bool,
        gender_filter: str,
    ) -> list[Any]:
        faces = analyzer.get_faces(frame_bgr)
        if not faces:
            return []
        if swap_all:
            selected_faces = faces
        else:
            selected_faces = []
            for index in target_indexes or [0]:
                if 0 <= index < len(faces):
                    selected_faces.append(faces[index])
        return [face for face in selected_faces if FaceSwapper._gender_matches(face, gender_filter)]

    def _apply_expressionless_preprocess(
        self,
        frame_bgr: np.ndarray,
        analyzer: FaceAnalyzer,
        suppressor: ExpressionSuppressor,
        *,
        target_indexes: list[int],
        swap_all: bool,
        gender_filter: str,
        mouth_strength: float,
        brow_strength: float,
        mouth_close_strength: float,
    ) -> np.ndarray:
        selected_faces = self._select_simple_faces(
            frame_bgr,
            analyzer,
            target_indexes=target_indexes,
            swap_all=swap_all,
            gender_filter=gender_filter,
        )
        if not selected_faces:
            return frame_bgr
        result = frame_bgr.copy()
        for face in selected_faces:
            result = suppressor.neutralize_frame(
                result,
                face,
                mouth_strength=mouth_strength,
                brow_strength=brow_strength,
                mouth_close_strength=mouth_close_strength,
            )
        return result

    @staticmethod
    def _format_seconds(seconds: float) -> str:
        total = int(seconds)
        hours, rem = divmod(total, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours}h {minutes}m {secs}s"
        if minutes:
            return f"{minutes}m {secs}s"
        return f"{secs}s"

    @staticmethod
    def _human_size(size: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        value = float(size)
        for unit in units:
            if value < 1024 or unit == units[-1]:
                return f"{value:.1f} {unit}"
            value /= 1024
        return f"{size} B"

    @staticmethod
    def _folder_size(path: Path) -> int:
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    @staticmethod
    def _estimate_remaining(start_time: float, done: int, total: int) -> str:
        elapsed = max(time.time() - start_time, 0.001)
        rate = done / elapsed
        remaining = (total - done) / max(rate, 0.001)
        return FaceForgeUI._format_seconds(remaining)

    @staticmethod
    def _build_status_html(text: str) -> str:
        return f"<div class='panel-card'>{text}</div>"

    @staticmethod
    def _progress_panel(title: str, current: int, total: int, step_one: str, step_two: str, step_three: str, remaining: str = "") -> str:
        percent = int((current / max(total, 1)) * 100)
        remaining_text = f"Estimated time remaining: ~{remaining}" if remaining else "Estimated time remaining: calculating..."
        return f"""
        <div class="panel-card">
            <div><b>Processing:</b> {title}</div>
            <div class="progress-step">✓ Extracting frames...</div>
            <div class="progress-step">⟳ {step_one}</div>
            <div class="progress-bar-wrap"><div class="progress-bar-fill" style="width:{percent}%"></div></div>
            <div>{percent}%</div>
            <div>{remaining_text}</div>
            <div class="progress-step">{"⟳" if step_two == "active" else "○"} Face enhancement</div>
            <div class="progress-step">{"○" if step_three == "waiting" else "✓"} Assembling output video</div>
        </div>
        """

    @staticmethod
    def _info_card(message: str) -> str:
        return f"<div class='panel-card'><p style='color:#8b949e'>{message}</p></div>"

    @staticmethod
    def _badge(text: str, color: str) -> str:
        return f"<span class='badge' style='background:{color}'>{text}</span>"

    @staticmethod
    def _banner(kind: str, text: str) -> str:
        colors = {"success": "#3fb950", "warning": "#d29922", "error": "#f85149", "info": "#58a6ff"}
        color = colors.get(kind, "#58a6ff")
        return f"<div class='banner' style='border-left:4px solid {color}'>{text}</div>"

    def _reset_preview_state(self) -> None:
        with self.preview_state_lock:
            self.preview_state = {
                "b64": None,
                "frame_path": "",
                "before_b64": None,
                "after_b64": None,
                "sample_frame_index": 0,
                "total": 0,
            }
        self.latest_preview_frame_path = ""

    def current_preview_rgb(self) -> np.ndarray | None:
        with self.preview_state_lock:
            preview_b64 = self.preview_state.get("b64")
        return decode_preview_frame(preview_b64)

    def current_before_after_rgb(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        with self.preview_state_lock:
            before_b64 = self.preview_state.get("before_b64")
            after_b64 = self.preview_state.get("after_b64")
        return decode_preview_frame(before_b64), decode_preview_frame(after_b64)

    def preview_status_html(self) -> str:
        with self.preview_state_lock:
            frame_path = str(self.preview_state.get("frame_path") or "")
            total = int(self.preview_state.get("total", 0))
            sample_frame_index = int(self.preview_state.get("sample_frame_index", 0))
        frame_number = 0
        if frame_path:
            match = re.search(r"frame_(\d+)\.", Path(frame_path).name)
            if match:
                frame_number = int(match.group(1))
        if frame_number > 0 and total > 0:
            pct = int((frame_number / max(total, 1)) * 100)
            return (
                f"<div class='panel-card'><div><b>Live Preview</b> ? Frame {frame_number} of {total} ({pct}%)</div>"
                f"<div style='color:#8b949e; font-size:11px; margin-top:6px;'>Updates every ~4 sec ? Full quality in output file</div></div>"
            )
        if sample_frame_index > 0:
            return (
                f"<div class='panel-card'><div><b>Preview Ready</b> ? Raw frame {sample_frame_index} before swapping</div>"
                f"<div style='color:#8b949e; font-size:11px; margin-top:6px;'>Processing is starting now ? Full quality in output file</div></div>"
            )
        return "<div class='panel-card'><div style='color:#8b949e;'>Preview will appear here while the video is running.</div></div>"


def build_app() -> gr.Blocks:
    ui = FaceForgeUI()
    defaults = ui.last_settings
    video_mode_choices = ["Simple Mode (one face only)", "Advanced Mode (multiple people)"]
    source_type_choices = ["Use a Face Model (recommended)", "Use a Source Photo directly"]
    gender_filter_choices = ["All faces", "Male faces only", "Female faces only"]
    blend_mode_choices = [
        "CodeFormer — sharpen and enhance (may remove wrinkles)",
        "DFL Style — colour match only, preserve all texture",
        "Raw — no post-processing (fastest)",
    ]
    backend_choices = ["Automatic", "Diskless Fast", "PNG Compatibility"]
    selected_video_mode = defaults.video_mode if defaults.video_mode in video_mode_choices else video_mode_choices[0]
    selected_source_type = defaults.source_type if defaults.source_type in source_type_choices else source_type_choices[0]
    selected_gender_filter = defaults.gender_filter if defaults.gender_filter in gender_filter_choices else gender_filter_choices[0]
    selected_blend_mode = defaults.blend_mode if defaults.blend_mode in blend_mode_choices else blend_mode_choices[0]
    selected_video_backend = defaults.video_backend if defaults.video_backend in backend_choices else backend_choices[0]
    selected_restoration_backend = (
        defaults.restoration_backend if defaults.restoration_backend in backend_choices else backend_choices[0]
    )
    face_model_choices = ui.dropdown_choices()
    selected_face_model = defaults.face_model_name if defaults.face_model_name in face_model_choices else face_model_choices[0]
    theme = gr.themes.Base(
        primary_hue="emerald",
        secondary_hue="cyan",
        font=gr.themes.GoogleFont("Inter"),
    )
    css = """
    :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --accent:#00d084; --text:#e6edf3; --warning:#d29922; --error:#f85149; --success:#3fb950; }
    body, .gradio-container { background:var(--bg)!important; color:var(--text)!important; font-family:Inter, system-ui, sans-serif!important; }
    .gradio-container { max-width:1500px!important; }
    .panel-card, .banner, .stats-box, .warning-box { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; color:var(--text); }
    .system-status-bar { display:flex; justify-content:space-between; gap:12px; align-items:center; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px 16px; margin-bottom:12px; flex-wrap:wrap; }
    .badge { display:inline-block; padding:6px 12px; border-radius:999px; color:white; font-size:13px; margin-right:8px; }
    .good-text { color:var(--success); } .bad-text { color:var(--error); } .warning-box { color:var(--warning); }
    .progress-bar-wrap { width:100%; height:16px; border-radius:999px; background:#222933; margin:8px 0; overflow:hidden; border:1px solid var(--border); }
    .progress-bar-fill { height:100%; background:linear-gradient(90deg, var(--accent), #46e0a8); }
    .status-table { width:100%; border-collapse:collapse; } .status-table td, .status-table th { border-bottom:1px solid var(--border); padding:8px; text-align:left; }
    .welcome-overlay { position:fixed; inset:0; background:rgba(0,0,0,0.72); display:flex; align-items:center; justify-content:center; z-index:9999; pointer-events:auto !important; }
    .welcome-overlay * { pointer-events:auto !important; }
    .welcome-modal { position:relative; max-width:720px; width:min(720px, calc(100vw - 32px)); background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:24px; box-shadow:0 20px 60px rgba(0,0,0,0.45); z-index:10000; }
    .welcome-step { background:#0f1520; border:1px solid var(--border); border-radius:8px; padding:12px; margin-top:12px; }
    .welcome-close { position:absolute; top:12px; right:12px; width:36px; height:36px; border:none; border-radius:999px; background:#30363d; color:#e6edf3; font-size:24px; cursor:pointer; }
    .welcome-dismiss { margin-top:18px; width:100%; border:none; border-radius:8px; background:linear-gradient(90deg, var(--accent), #46e0a8); color:#08110d; padding:12px 16px; font-weight:700; cursor:pointer; }
    button, .tabitem, .gradio-container input, .gradio-container textarea, .gradio-container select { border-radius:8px!important; }
    .tab-nav button { font-size:16px!important; padding:14px 18px!important; }
    """

    with gr.Blocks(title="FaceForge — Local Face Swap", theme=theme, css=css) as demo:
        app_state = gr.State(False)
        sampled_faces_state = gr.State([])
        confirmed_assignments_state = gr.State([])
        top_status = gr.HTML(value=ui.get_status_bar())
        top_help = gr.Button("?", size="sm", variant="secondary")
        welcome_modal = ui.welcome_modal_html()
        refresh_timer = gr.Timer(30.0)

        with gr.Tabs():
            with gr.Tab("🧬 Build Face Model"):
                build_tab_status = gr.HTML(value=ui.get_top_tab_status("build"))
                build_notice = gr.HTML(value="" if ui.list_model_names() else "<div class='warning-box'>No face models yet — build one to get started.</div>")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("## Name The Person First")
                        gr.Markdown("Type the name you want to save this person as. Example: `john_smith`, `mum_2024`, or `actor_test_1`.")
                        model_name_input = gr.Textbox(
                            label="Type the saved model name here before you click Build",
                            placeholder="Example: john_smith",
                            info="This is the name of the person/model you are creating. You choose this name yourself."
                        )
                        gr.HTML("<div class='panel-card'><b>Example:</b> if these 10-20 photos are all of John Smith, type <code>john_smith</code> here.</div>")
                        gr.Markdown("---")
                        gr.Markdown("## Step 1: Upload Photos of the Person")
                        gr.Markdown("Upload clear photos of the person whose face will be used in the swap.\n\n**More photos = better results.** Aim for 10-20 photos with different angles, different expressions, and good lighting.")
                        photo_upload = gr.File(label="Click here to upload photos (or drag and drop)", file_count="multiple", file_types=["image"], elem_id="photo_upload")
                        build_folder_path = gr.Textbox(
                            label="Or use a local folder path (recommended fallback if upload misbehaves)",
                            placeholder=r"Example: C:\Users\Example\Downloads",
                            info="If Gradio upload is flaky, paste a folder path here. All image files in that folder will be used.",
                        )
                        photo_upload_state = gr.State([])
                        scan_faces_btn = gr.Button("🔎 Scan Uploaded Faces", size="sm")
                        face_preview_gallery = gr.Gallery(label="✓ Detected faces from your photos (check these look correct!)", columns=5, height=200, elem_id="face_preview")
                        detection_stats = gr.HTML(value="<p style='color:#888'>Upload photos, then click “Scan Uploaded Faces” to preview the detected faces.</p>")
                        gr.Markdown("---")
                        gr.Markdown("## Step 2: Choose Blend Method")
                        blend_method = gr.Radio(["Mean (Recommended)", "Median", "Mode"], value="Mean (Recommended)", label="How to combine multiple photos", info="Mean = average all photos together. Median = ignores odd photos more strongly. Mode = aims for consistency.")
                        face_index_input = gr.Number(value=0, label="Which face to use (if photos have multiple people)", minimum=0, maximum=10, step=1, info="0 means the largest or main face in each photo. Try 1 or 2 if the wrong person is being chosen.")
                        build_button = gr.Button("🧬 Build Face Model", variant="primary", size="lg", interactive=True)
                    with gr.Column():
                        build_status = gr.HTML(value="")
                        build_log = gr.Textbox(label="Build Log", lines=8, interactive=False, elem_id="build_log")
                        gr.Markdown("---")
                        gr.Markdown("## Your Saved Face Models")
                        models_table = gr.Dataframe(headers=["Model Name", "Photos Used", "Texture Bank", "Created", "File Size"], label="", interactive=False, wrap=True, value=ui.models_table())
                        with gr.Row():
                            refresh_models_btn = gr.Button("🔄 Refresh List", size="sm")
                            delete_model_btn = gr.Button("🗑️ Delete Selected", size="sm", variant="stop")
                        delete_model_name = gr.Textbox(label="Model name to delete", placeholder="Type exact model name to delete", info="Type the model name exactly as shown above, then click Delete.")

            with gr.Tab("🖼️ Test On A Single Image"):
                test_tab_status = gr.HTML(value=ui.get_top_tab_status("test"))
                gr.Markdown("## Test your face model before doing a full video")
                gr.Markdown("**Always test here first.** Processing one image is fast. If the result looks wrong here, it will also look wrong in the video.")
                with gr.Row():
                    with gr.Column():
                        test_target_image = gr.Image(label="📷 Upload the photo you want to swap faces in", type="filepath", sources=["upload", "clipboard"])
                        with gr.Group():
                            gr.Markdown("**Where does the replacement face come from?**")
                            test_source_type = gr.Radio(["Use a Face Model (recommended)", "Use a Source Photo directly"], value="Use a Face Model (recommended)", label="", info="A Face Model is the saved result from Tab 1. A Source Photo directly means using one photo without saving it as a model.")
                            test_face_model_dropdown = gr.Dropdown(label="Select Face Model", choices=ui.dropdown_choices(), value=ui.dropdown_choices()[0], interactive=bool(ui.list_model_names()), info="If the list is empty, build a face model first.")
                            test_refresh_btn = gr.Button("🔄 Refresh Models", size="sm")
                            test_source_photo = gr.Image(label="Upload source photo (the replacement face)", type="filepath", visible=False)
                        with gr.Accordion("⚙️ Advanced Settings (leave default for first try)", open=False):
                            test_swap_model = gr.Radio(
                                choices=ui._swap_model_choices(),
                                value=ui._swap_model_label(defaults.swap_model),
                                label="Swap model",
                                info=(
                                    "inswapper_128: fastest, identity-focused, may smooth skin texture slightly. "
                                    "inswapper_128_fp16: same general look with lower memory use on supported GPUs. "
                                    "reswapper_256: experimental 256px swapper that keeps more wrinkles and skin texture, "
                                    "but may preserve identity less strongly than inswapper on some faces."
                                ),
                            )
                            test_swap_strength = gr.Slider(0.0, 1.0, value=defaults.swap_strength, step=0.125, label="Swap Strength", info="1.0 means full face replacement. Lower values mix some of the original face back in.")
                            test_face_index = gr.Textbox(value="0", label="Which face to replace", info="0 means the largest face in the photo. Try 1 or 2 if the wrong face changes.")
                            test_keep_original_eyes = gr.Checkbox(value=defaults.keep_original_eyes, label="Keep Original Eyes", info="Keeps the target person's original eyes and blends the swapped face around them. This often makes eyes look more natural.")
                            test_retarget_eye_motion = gr.Checkbox(value=defaults.retarget_eye_motion, label="Retarget Eye Motion (experimental)", info="Makes the swapped face follow the target person's gaze, blink, wink, and eye-roll more closely without simply pasting the original eyes back in.")
                            test_eye_motion_strength = gr.Slider(0.0, 1.0, value=defaults.eye_motion_strength, step=0.05, label="Eye motion retarget strength", info="0.85 is a good starting point. Higher values follow the target eye motion more strongly.", visible=defaults.retarget_eye_motion)
                            test_retarget_eye_motion.change(fn=lambda enabled: gr.update(visible=bool(enabled)), inputs=[test_retarget_eye_motion], outputs=[test_eye_motion_strength])
                            test_preserve_obstructions = gr.Checkbox(value=defaults.preserve_obstructions, label="Preserve Foreground Obstructions", info="Tries to keep hands or other objects that are in front of the face instead of letting the swap paint over them.")
                            test_enable_restore = gr.Checkbox(value=defaults.enable_restore, label="✨ Enhance face quality after swap (recommended)", info="Sharpens and cleans the swapped face. It takes a little longer but usually looks much better.")
                            test_restore_model = gr.Radio(
                                ["CodeFormer (Best Quality)", "GFPGAN (Faster)", "GPEN (Texture Boost)"],
                                value=defaults.restore_model,
                                label="Enhancement model",
                                info="CodeFormer cleans aggressively. GFPGAN is faster. GPEN boosts facial detail and usually keeps wrinkles/skin texture better.",
                            )
                            test_fidelity = gr.Slider(0.0, 1.0, value=defaults.fidelity, step=0.05, label="CodeFormer Fidelity", info="Lower means more AI cleanup. Higher means staying closer to the swapped face.")
                            with gr.Group():
                                gr.Markdown("#### Texture Bank")
                                test_use_texture_bank = gr.Checkbox(
                                    value=defaults.use_texture_bank,
                                    label="Use stored texture bank from face model",
                                    info="Optional. If the face model was built with stored texture crops, borrow wrinkles, pores, and skin detail from that saved bank after swap.",
                                )
                                test_texture_transfer_strength = gr.Slider(0.0, 1.0, value=defaults.texture_transfer_strength, step=0.05, label="Texture transfer strength", info="0.35 is a good starting point. Higher values push more saved wrinkle/pore detail onto the swapped face.", visible=defaults.use_texture_bank)
                                test_use_texture_bank.change(fn=lambda enabled: gr.update(visible=bool(enabled)), inputs=[test_use_texture_bank], outputs=[test_texture_transfer_strength])
                            gr.Markdown("#### 🎨 Blending Mode")
                            test_texture_mode = gr.Radio(
                                choices=[
                                    "CodeFormer — sharpen and enhance (may remove wrinkles)",
                                    "DFL Style — colour match only, preserve all texture",
                                    "Raw — no post-processing (fastest)",
                                ],
                                value="CodeFormer — sharpen and enhance (may remove wrinkles)",
                                label="Post-swap blending",
                                info=(
                                    "CodeFormer: AI enhancement — best for young/smooth faces. "
                                    "DFL Style: histogram colour matching — best for older faces, "
                                    "preserves wrinkles, pores, and skin texture completely. "
                                    "Raw: raw inswapper output, no blending."
                                ),
                            )
                            with gr.Group(visible=False) as test_dfl_controls:
                                test_colour_match_strength = gr.Slider(
                                    0.0, 1.0, value=0.8, step=0.05,
                                    label="Colour match strength",
                                    info=(
                                        "How strongly to match the target face's skin tone. "
                                        "0.8 is good for most cases. "
                                        "Lower if the colour shift looks too aggressive."
                                    ),
                                )
                                test_sharpen_strength = gr.Slider(
                                    0.0, 1.0, value=0.3, step=0.05,
                                    label="Texture sharpening",
                                    info=(
                                        "Enhance skin detail and texture after colour match. "
                                        "0.3 = subtle. 0.0 = off. "
                                        "Higher values make pores and wrinkles more visible."
                                    ),
                                )
                            test_texture_mode.change(
                                fn=lambda m: gr.update(visible=("DFL" in str(m))),
                                inputs=[test_texture_mode],
                                outputs=[test_dfl_controls],
                            )
                        test_swap_btn = gr.Button("➕ Queue Face Swap", variant="primary", size="lg")
                        with gr.Group():
                            gr.Markdown("**Batch image folder (optional)**")
                            test_batch_folder = gr.Textbox(
                                label="Folder with images to swap",
                                placeholder=r"Example: G:\FaceForge\inputs\batch_images",
                                info="Process every image in this folder using the same settings above.",
                            )
                            test_batch_btn = gr.Button("🗂️ Batch Swap Folder", variant="secondary", size="lg")
                    with gr.Column():
                        test_result_image = gr.Image(label="Result", interactive=False)
                        test_stats_html = gr.HTML(value="")
                        test_queued_preview = gr.Image(label="Queued image preview", interactive=False, visible=False)
                        test_queue_status = gr.HTML(value="")
                        test_image_queue = gr.Dataframe(
                            headers=["ID", "Job", "Status", "Progress", "Duration"],
                            label="Image queue",
                            interactive=False,
                            wrap=True,
                            col_count=(5, "fixed"),
                        )
                        test_queue_timer = gr.Timer(value=3.0)
                        test_batch_status = gr.HTML(value="")
                        test_tips = gr.HTML(value="<div class='panel-card'><p style='font-size:13px'>💡 <b>Tips:</b><br>• If the face looks blurry, keep enhancement turned on<br>• If the wrong face changed, try 1 or 2 in 'Which face to replace'<br>• If skin color looks off, lower Swap Strength to 0.75<br>• If this looks good, you can use the same settings in the Video tab</p></div>")

            with gr.Tab("Restore / Enhance"):
                gr.Markdown("## Restore faces without face swap")
                restore_media = gr.File(
                    label="Select an image or video",
                    file_count="single",
                    file_types=["image", "video"],
                    type="filepath",
                )
                with gr.Row():
                    restore_only_model = gr.Radio(
                        ["CodeFormer (Best Quality)", "GFPGAN (Faster)", "GPEN (Texture Boost)"],
                        value=defaults.restore_model,
                        label="Restoration model",
                    )
                    restore_only_fidelity = gr.Slider(
                        0.0,
                        1.0,
                        value=defaults.fidelity,
                        step=0.05,
                        label="CodeFormer fidelity",
                    )
                    restore_only_visibility = gr.Slider(
                        0.0,
                        1.0,
                        value=defaults.restore_visibility,
                        step=0.1,
                        label="Restoration blend",
                    )
                with gr.Accordion("Video output settings", open=False):
                    restore_only_backend = gr.Radio(
                        backend_choices,
                        value=selected_restoration_backend,
                        label="Video backend",
                        info="Automatic uses Diskless Fast for validated restoration-only videos and reports any compatibility fallback.",
                    )
                    with gr.Row():
                        restore_only_output_name = gr.Textbox(
                            label="Output name prefix (optional)",
                            placeholder="Automatically named from source and restoration model",
                            info="Every queued result receives a unique timestamped filename.",
                        )
                        restore_only_encoder = gr.Radio(
                            ["libx264 (best compatibility)", "libx265 (smaller file)"],
                            value=defaults.encoder,
                            label="Video format",
                        )
                        restore_only_crf = gr.Slider(
                            0,
                            51,
                            value=defaults.crf,
                            step=1,
                            label="Quality (lower = better)",
                        )
                with gr.Row():
                    restore_only_start = gr.Button("Restore / Enhance", variant="primary", size="lg", scale=4)
                    restore_only_cancel = gr.Button("Cancel", variant="stop", size="lg", scale=1)
                restore_only_status = gr.HTML(value="")
                with gr.Row():
                    restore_only_image = gr.Image(label="Restored image", interactive=False, visible=False)
                    restore_only_video = gr.Video(label="Restored video", visible=False)
                restore_only_file = gr.File(label="Output file", visible=False)
                restore_only_queue = gr.Dataframe(
                    headers=["ID", "Job", "Status", "Progress", "Duration"],
                    interactive=False,
                    wrap=True,
                    col_count=(5, "fixed"),
                )
                restore_only_timer = gr.Timer(value=3.0)

            with gr.Tab("🎬 Video Face Swap"):
                video_tab_status = gr.HTML(value=ui.get_top_tab_status("video"))
                gr.Markdown("## Swap faces in a video")
                with gr.Row():
                    video_input = gr.Video(label="📹 Upload your video here", sources=["upload"], elem_id="video_input")
                    video_info_html = gr.HTML(value=ui._info_card("Upload a video to see its details here"))
                video_mode = gr.Radio(
                    video_mode_choices,
                    value=selected_video_mode,
                    label="Video setup mode",
                    info="Simple Mode keeps the current one-face workflow. Advanced Mode lets you assign different people separately.",
                )
                with gr.Group(visible=selected_video_mode.startswith("Simple")) as simple_mode_group:
                    gr.Markdown("### 👤 Whose face are you swapping IN?")
                    gr.Markdown("*(This is the replacement face — the face that will appear in the output video)*")
                    vid_source_type = gr.Radio(source_type_choices, value=selected_source_type, label="Where should the replacement face come from?", info="A Face Model is usually easier and more consistent. A Source Photo directly uses one photo instead.")
                    with gr.Row():
                        vid_face_model_dropdown = gr.Dropdown(label="Select your face model", choices=face_model_choices, value=selected_face_model, interactive=bool(ui.list_model_names()), visible=selected_source_type.startswith("Use a Face Model"), info="Built in the Build Face Model tab. Click Refresh if you do not see yours.", scale=4)
                        vid_refresh_btn = gr.Button("🔄 Refresh", size="sm", scale=1)
                    vid_source_photo = gr.Image(label="Source photo (the replacement face)", type="filepath", visible=selected_source_type.startswith("Use a Source Photo"))
                with gr.Group(visible=selected_video_mode.startswith("Advanced")) as advanced_mode_group:
                    multi_setup_status = gr.HTML(value="")
                    multi_warning_html = gr.HTML(value="")
                    confirm_assignments_summary = gr.HTML(value="")
                    confirm_assignments_btn = gr.Button("✓ Confirm Assignments", variant="primary", visible=False)
                    multi_card_groups = []
                    multi_card_images = []
                    multi_card_status = []
                    multi_card_labels = []
                    multi_card_actions = []
                    multi_card_model_dropdowns = []
                    multi_card_photo_uploads = []
                    multi_card_thresholds = []
                    for index in range(MAX_MULTI_ASSIGNMENTS):
                        with gr.Group(visible=False) as card_group:
                            status_html = gr.HTML(value="")
                            face_image = gr.Image(label=f"Detected person {index + 1}", interactive=False)
                            label_box = gr.Textbox(label="Person name", value=f"Person {index + 1}", info="Give this detected person a name you will recognize later.")
                            action_radio = gr.Radio(
                                ["Swap with Face Model", "Swap with Photo", "Skip this person"],
                                value="Swap with Face Model",
                                label="Assignment",
                                info="Choose a saved face model, use a source photo, or skip this person.",
                            )
                            model_dropdown = gr.Dropdown(
                                label="Face model",
                                choices=ui.dropdown_choices(),
                                value=ui.dropdown_choices()[0],
                                interactive=bool(ui.list_model_names()),
                                visible=True,
                            )
                            photo_upload = gr.Image(label="Source photo", type="filepath", visible=False)
                            threshold_slider = gr.Slider(
                                0.0,
                                1.0,
                                value=0.45,
                                step=0.05,
                                label="Similarity threshold",
                                info="Lower catches more faces but may match the wrong person. Higher is stricter but may miss them in some frames.",
                            )
                        multi_card_groups.append(card_group)
                        multi_card_images.append(face_image)
                        multi_card_status.append(status_html)
                        multi_card_labels.append(label_box)
                        multi_card_actions.append(action_radio)
                        multi_card_model_dropdowns.append(model_dropdown)
                        multi_card_photo_uploads.append(photo_upload)
                        multi_card_thresholds.append(threshold_slider)
                with gr.Group():
                    gr.Markdown("### 🎯 Which face in the video should be replaced?")
                    with gr.Row():
                        vid_swap_all = gr.Checkbox(value=defaults.swap_all, label="Replace ALL faces in every frame", info="Turn this on only if you want every detected face to change.")
                        vid_target_indexes = gr.Textbox(value=defaults.target_indexes, label="Target face number(s)", info="0 means the main face. Use 0,1 to replace the first and second largest faces.")
                        vid_gender_filter = gr.Radio(gender_filter_choices, value=selected_gender_filter, label="Gender filter", info="This can help when there are many people on screen.")
                with gr.Accordion("⚙️ Quality Settings (defaults are good for most videos)", open=False):
                    vid_swap_model = gr.Radio(
                        choices=ui._swap_model_choices(),
                        value=ui._swap_model_label(defaults.swap_model),
                        label="Swap model",
                        info=(
                            "inswapper_128: fastest, identity-focused, may smooth skin texture slightly. "
                            "inswapper_128_fp16: same general look with lower memory use on supported GPUs. "
                            "reswapper_256: experimental 256px swapper that keeps more wrinkles and skin texture, "
                            "but may preserve identity less strongly than inswapper on some faces."
                        ),
                    )
                    vid_swap_strength = gr.Slider(0.0, 1.0, value=defaults.swap_strength, step=0.125, label="Swap Strength", info="1.0 means full face replacement. Try 0.75 if blending looks off.")
                    vid_keep_original_eyes = gr.Checkbox(value=defaults.keep_original_eyes, label="Keep Original Eyes", info="Keeps the target person's original eyes and eyelids. This often reduces glitchy or uncanny eyes in video.")
                    vid_retarget_eye_motion = gr.Checkbox(value=defaults.retarget_eye_motion, label="Retarget Eye Motion (experimental)", info="Makes the swapped face follow the target person's gaze, blink, wink, and eye-roll more closely without simply pasting the original eyes back in.")
                    vid_eye_motion_strength = gr.Slider(0.0, 1.0, value=defaults.eye_motion_strength, step=0.05, label="Eye motion retarget strength", info="0.85 is a good starting point. Higher values follow the target eye motion more strongly.", visible=defaults.retarget_eye_motion)
                    vid_retarget_eye_motion.change(fn=lambda enabled: gr.update(visible=bool(enabled)), inputs=[vid_retarget_eye_motion], outputs=[vid_eye_motion_strength])
                    vid_static_expression = gr.Checkbox(
                        value=False,
                        label="Static Expression (experimental)",
                        info="Locks eyes, brows, and mouth to a selected expression image while the head continues to follow the video.",
                    )
                    with gr.Group(visible=False) as vid_static_expression_group:
                        vid_static_expression_reference = gr.Image(
                            label="Expression Reference",
                            type="filepath",
                            sources=["upload"],
                            height=220,
                        )
                    vid_static_expression.change(
                        fn=lambda enabled: (
                            gr.update(visible=bool(enabled)),
                            gr.update(value=False, interactive=not bool(enabled)),
                            gr.update(value=False, interactive=not bool(enabled)),
                            gr.update(visible=False),
                        ),
                        inputs=[vid_static_expression],
                        outputs=[
                            vid_static_expression_group,
                            vid_keep_original_eyes,
                            vid_retarget_eye_motion,
                            vid_eye_motion_strength,
                        ],
                    )
                    vid_preserve_obstructions = gr.Checkbox(value=defaults.preserve_obstructions, label="Preserve Foreground Obstructions", info="Tries to keep hands or other objects in front of the face instead of letting the swap overwrite them.")
                    vid_enable_restore = gr.Checkbox(value=defaults.enable_restore, label="✨ Enhance face quality after swap (strongly recommended)", info="Sharpens and cleans up the swapped face after replacement is done.")
                    with gr.Row():
                        vid_restore_model = gr.Radio(
                            ["CodeFormer (Best Quality)", "GFPGAN (Faster)", "GPEN (Texture Boost)"],
                            value=defaults.restore_model,
                            label="Enhancement model",
                            info="CodeFormer cleans aggressively. GFPGAN is faster. GPEN boosts facial detail and usually keeps wrinkles/skin texture better.",
                        )
                        vid_fidelity = gr.Slider(0.0, 1.0, value=defaults.fidelity, step=0.05, label="CodeFormer Fidelity", info="Lower values add more AI sharpening. Higher values preserve the swapped face more.")
                        vid_restore_visibility = gr.Slider(0.0, 1.0, value=defaults.restore_visibility, step=0.1, label="Enhancement Blend", info="1.0 means full enhancement. Lower it if the face looks too smooth.")
                    with gr.Group():
                        gr.Markdown("#### Texture Bank")
                        use_texture_bank = gr.Checkbox(value=defaults.use_texture_bank, label="Use stored texture bank from face model", info="Optional. If the selected face model was built with stored texture crops, borrow wrinkles, pores, and skin detail after swap without needing the original training photos.")
                        texture_transfer_strength = gr.Slider(0.0, 1.0, value=defaults.texture_transfer_strength, step=0.05, label="Texture transfer strength", info="0.35 is a good starting point. Higher values push more saved wrinkle/pore detail onto the swapped face.", visible=defaults.use_texture_bank)
                        use_texture_bank.change(fn=lambda enabled: gr.update(visible=bool(enabled)), inputs=[use_texture_bank], outputs=[texture_transfer_strength])
                    gr.Markdown("#### 🎨 Blending Mode")
                    texture_mode = gr.Radio(
                        choices=blend_mode_choices,
                        value=selected_blend_mode,
                        label="Post-swap blending",
                        info=(
                            "CodeFormer: AI enhancement — best for young/smooth faces. "
                            "DFL Style: histogram colour matching — best for older faces, "
                            "preserves wrinkles, pores, and skin texture completely. "
                            "Raw: raw inswapper output, no blending."
                        ),
                    )
                    with gr.Group(visible=("DFL" in selected_blend_mode)) as dfl_controls:
                        texture_colour_match_strength = gr.Slider(
                            0.0, 1.0, value=defaults.colour_match_strength, step=0.05,
                            label="Colour match strength",
                            info=(
                                "How strongly to match the target face's skin tone. "
                                "0.8 is good for most cases. "
                                "Lower if the colour shift looks too aggressive."
                            ),
                        )
                        texture_sharpen_strength = gr.Slider(
                            0.0, 1.0, value=defaults.sharpen_strength, step=0.05,
                            label="Texture sharpening",
                            info=(
                                "Enhance skin detail and texture after colour match. "
                                "0.3 = subtle. 0.0 = off. "
                                "Higher values make pores and wrinkles more visible."
                            ),
                        )
                    texture_mode.change(
                        fn=lambda m: gr.update(visible=("DFL" in str(m))),
                        inputs=[texture_mode],
                        outputs=[dfl_controls],
                    )
                    with gr.Row():
                        vid_output_name = gr.Textbox(label="Output name prefix (optional)", placeholder="Automatically named from source and face model", info="Every queued job receives a unique timestamped filename in G:/FaceForge_PerformanceLab/outputs/.")
                        vid_encoder = gr.Radio(["libx264 (best compatibility)", "libx265 (smaller file)"], value=defaults.encoder, label="Video format", info="Use libx264 for the safest playback. Use libx265 for smaller files.")
                        vid_crf = gr.Slider(0, 51, value=defaults.crf, step=1, label="Quality (lower = better)", info="18 is high quality. 23 is balanced. 28 gives a smaller file.")
                    vid_video_backend = gr.Radio(
                        backend_choices,
                        value=selected_video_backend,
                        label="Video backend",
                        info="Automatic uses Diskless Fast for validated swap-only CFR video and PNG Compatibility for unsupported metadata or swap plus restoration.",
                    )
                with gr.Row():
                    vid_start_btn = gr.Button("🚀 Start Face Swap", variant="primary", size="lg", scale=4)
                    vid_cancel_btn = gr.Button("⏹ Cancel", variant="stop", size="lg", scale=1)
                with gr.Row(visible=False) as processing_row:
                    with gr.Column(scale=3):
                        vid_progress_html = gr.HTML(value="", visible=True)
                        vid_log = gr.Textbox(label="Processing Log", lines=6, interactive=False, visible=True, autoscroll=True)
                    with gr.Column(scale=2):
                        live_preview_image = gr.Image(label="Live Preview (updates every ~4 seconds)", interactive=False, visible=False, height=270, width=480)
                        preview_status = gr.HTML(value=ui.preview_status_html())
                with gr.Row(visible=False) as before_after_row:
                    before_preview_image = gr.Image(label="Before", interactive=False, visible=False, height=270)
                    after_preview_image = gr.Image(label="After", interactive=False, visible=False, height=270)
                vid_output_video = gr.Video(label="✅ Your output video", visible=False)
                vid_output_file = gr.File(label="📥 Download output video", visible=False)
                with gr.Group():
                    gr.Markdown("### 📋 Task Queue")
                    queue_table = gr.Dataframe(
                        headers=["ID", "Job", "Status", "Progress", "Duration"],
                        label="",
                        interactive=False,
                        wrap=True,
                        col_count=(5, "fixed"),
                        elem_id="queue_table",
                    )
                    with gr.Row():
                        btn_stop_current = gr.Button("⏹ Stop Current Task", variant="stop", size="sm")
                        btn_clear_done = gr.Button("🧹 Clear Completed", variant="secondary", size="sm")
                        btn_cancel_all = gr.Button("🗑 Cancel All Queued", variant="stop", size="sm")
                    queue_status_msg = gr.Textbox(
                        label="",
                        interactive=False,
                        lines=1,
                        placeholder="Queue status messages appear here",
                    )
                    queue_timer = gr.Timer(value=3.0)

            with gr.Tab("💀 Expressionless Video Swap"):
                expr_tab_status = gr.HTML(value=ui.get_top_tab_status("video"))
                gr.Markdown("## Expressionless Video Swap (Experimental)")
                gr.Markdown("This tab flattens the target person's mouth and brow expression before the normal swap runs. Use this when you want a deadpan face with closed mouth and no smile/fear while keeping the rest of the swap pipeline intact.")
                with gr.Row():
                    expr_video_input = gr.Video(label="📹 Upload your video here", sources=["upload"])
                    expr_video_info_html = gr.HTML(value=ui._info_card("Upload a video to see its details here"))
                with gr.Group():
                    gr.Markdown("### 👤 Whose face are you swapping IN?")
                    expr_source_type = gr.Radio(["Use a Face Model (recommended)", "Use a Source Photo directly"], value="Use a Face Model (recommended)", label="Where should the replacement face come from?")
                    with gr.Row():
                        expr_face_model_dropdown = gr.Dropdown(label="Select your face model", choices=ui.dropdown_choices(), value=ui.dropdown_choices()[0], interactive=bool(ui.list_model_names()), scale=4)
                        expr_refresh_btn = gr.Button("🔄 Refresh", size="sm", scale=1)
                    expr_source_photo = gr.Image(label="Source photo (the replacement face)", type="filepath", visible=False)
                with gr.Group():
                    gr.Markdown("### 🎯 Which face in the video should be replaced?")
                    with gr.Row():
                        expr_swap_all = gr.Checkbox(value=False, label="Replace ALL faces in every frame")
                        expr_target_indexes = gr.Textbox(value="0", label="Target face number(s)", info="0 means the main face. Use 0,1 to replace the first and second largest faces.")
                        expr_gender_filter = gr.Radio(["All faces", "Male faces only", "Female faces only"], value="All faces", label="Gender filter")
                with gr.Accordion("💀 Expression Flattening", open=True):
                    expr_mouth_strength = gr.Slider(0.0, 1.0, value=0.90, step=0.05, label="Smile / mouth flatten strength", info="Higher values suppress smile, grimace, and general lower-face expression more strongly.")
                    expr_mouth_close_strength = gr.Slider(0.0, 1.0, value=0.95, step=0.05, label="Mouth close strength", info="Higher values pull the lips shut more aggressively. Use this for talking footage.")
                    expr_brow_strength = gr.Slider(0.0, 1.0, value=0.55, step=0.05, label="Brow flatten strength", info="Higher values reduce fear/surprise/raised-brow expression.")
                with gr.Accordion("⚙️ Quality Settings", open=False):
                    expr_swap_model = gr.Radio(choices=ui._swap_model_choices(), value=ui._swap_model_label(defaults.swap_model), label="Swap model")
                    expr_swap_strength = gr.Slider(0.0, 1.0, value=defaults.swap_strength, step=0.125, label="Swap Strength")
                    expr_keep_original_eyes = gr.Checkbox(value=defaults.keep_original_eyes, label="Keep Original Eyes")
                    expr_retarget_eye_motion = gr.Checkbox(value=defaults.retarget_eye_motion, label="Retarget Eye Motion (experimental)")
                    expr_eye_motion_strength = gr.Slider(0.0, 1.0, value=defaults.eye_motion_strength, step=0.05, label="Eye motion retarget strength", visible=defaults.retarget_eye_motion)
                    expr_retarget_eye_motion.change(fn=lambda enabled: gr.update(visible=bool(enabled)), inputs=[expr_retarget_eye_motion], outputs=[expr_eye_motion_strength])
                    expr_preserve_obstructions = gr.Checkbox(value=defaults.preserve_obstructions, label="Preserve Foreground Obstructions")
                    expr_enable_restore = gr.Checkbox(value=defaults.enable_restore, label="✨ Enhance face quality after swap")
                    with gr.Row():
                        expr_restore_model = gr.Radio(["CodeFormer (Best Quality)", "GFPGAN (Faster)", "GPEN (Texture Boost)"], value=defaults.restore_model, label="Enhancement model")
                        expr_fidelity = gr.Slider(0.0, 1.0, value=defaults.fidelity, step=0.05, label="CodeFormer Fidelity")
                        expr_restore_visibility = gr.Slider(0.0, 1.0, value=defaults.restore_visibility, step=0.1, label="Enhancement Blend")
                    with gr.Group():
                        gr.Markdown("#### Texture Bank")
                        expr_use_texture_bank = gr.Checkbox(value=defaults.use_texture_bank, label="Use stored texture bank from face model")
                        expr_texture_transfer_strength = gr.Slider(0.0, 1.0, value=defaults.texture_transfer_strength, step=0.05, label="Texture transfer strength", visible=defaults.use_texture_bank)
                        expr_use_texture_bank.change(fn=lambda enabled: gr.update(visible=bool(enabled)), inputs=[expr_use_texture_bank], outputs=[expr_texture_transfer_strength])
                    gr.Markdown("#### 🎨 Blending Mode")
                    expr_blend_mode = gr.Radio(
                        choices=[
                            "CodeFormer â€” sharpen and enhance (may remove wrinkles)",
                            "DFL Style â€” colour match only, preserve all texture",
                            "Raw â€” no post-processing (fastest)",
                        ],
                        value="CodeFormer â€” sharpen and enhance (may remove wrinkles)",
                        label="Post-swap blending",
                    )
                    with gr.Group(visible=False) as expr_dfl_controls:
                        expr_colour_match_strength = gr.Slider(0.0, 1.0, value=0.8, step=0.05, label="Colour match strength")
                        expr_sharpen_strength = gr.Slider(0.0, 1.0, value=0.3, step=0.05, label="Texture sharpening")
                    expr_blend_mode.change(fn=lambda m: gr.update(visible=("DFL" in str(m))), inputs=[expr_blend_mode], outputs=[expr_dfl_controls])
                    with gr.Row():
                        expr_output_name = gr.Textbox(label="Output filename", placeholder="my_expressionless_swap")
                        expr_encoder = gr.Radio(["libx264 (best compatibility)", "libx265 (smaller file)"], value=defaults.encoder, label="Video format")
                        expr_crf = gr.Slider(0, 51, value=defaults.crf, step=1, label="Quality (lower = better)")
                with gr.Row():
                    expr_start_btn = gr.Button("💀 Start Expressionless Swap", variant="primary", size="lg", scale=4)
                    expr_cancel_btn = gr.Button("⏹ Cancel", variant="stop", size="lg", scale=1)
                with gr.Row(visible=False) as expr_processing_row:
                    with gr.Column(scale=3):
                        expr_progress_html = gr.HTML(value="", visible=True)
                        expr_log = gr.Textbox(label="Processing Log", lines=6, interactive=False, visible=True, autoscroll=True)
                    with gr.Column(scale=2):
                        expr_live_preview_image = gr.Image(label="Live Preview (updates every ~4 seconds)", interactive=False, visible=False, height=270, width=480)
                        expr_preview_status = gr.HTML(value=ui.preview_status_html())
                with gr.Row(visible=False) as expr_before_after_row:
                    expr_before_preview_image = gr.Image(label="Before", interactive=False, visible=False, height=270)
                    expr_after_preview_image = gr.Image(label="After", interactive=False, visible=False, height=270)
                expr_output_video = gr.Video(label="✅ Your output video", visible=False)
                expr_output_file = gr.File(label="📥 Download output video", visible=False)

            with gr.Tab("⚙️ Settings & Info"):
                settings_tab_status = gr.HTML(value=ui.get_top_tab_status("settings"))
                system_info_html = gr.HTML(value=ui.system_info_html())
                model_status_html = gr.HTML(value=ui.model_status_html())
                with gr.Row():
                    open_outputs_btn = gr.Button("📂 Open Output Folder", size="sm")
                    clear_temp_btn = gr.Button("🧹 Clear Temp Files", size="sm")
                    recheck_models_btn = gr.Button("🔍 Re-check All Models", size="sm")
                clear_temp_result = gr.HTML(value="")
                debug_swap_btn = gr.Button("🔧 Test Swap Pipeline (debug)", size="sm")
                debug_swap_result = gr.HTML(value="")
                low_vram_mode = gr.Checkbox(value=defaults.low_vram_mode, label="Low VRAM Mode", info="Turn this on if you get out-of-memory errors. It uses less GPU memory but may be slower.")
                with gr.Accordion("❓ FAQ / Common Problems", open=False):
                    gr.Markdown("**The swap doesn't look right — face looks blurry**\n→ Make sure Face Enhancement is turned ON. Use CodeFormer at Fidelity 0.75.\n\n**The wrong face is being swapped**\n→ Change Target Face Number from 0 to 1 or 2.\n\n**Skin color doesn't match**\n→ Lower Swap Strength to 0.75 or 0.5.\n\n**CUDA out of memory error**\n→ Close other apps using your GPU. Enable Low VRAM Mode below.\n\n**The app runs but very slowly**\n→ Check that CUDA shows as ready in the status bar at the top.\n\n**Processing finished but the output video is black**\n→ Try changing Video format to libx265.\n\n**My face model doesn't appear in the dropdown**\n→ Click Refresh next to the dropdown and make sure the build completed successfully.")

        multi_card_outputs = []
        for index in range(MAX_MULTI_ASSIGNMENTS):
            multi_card_outputs.extend(
                [
                    multi_card_groups[index],
                    multi_card_images[index],
                    multi_card_status[index],
                    multi_card_labels[index],
                    multi_card_actions[index],
                    multi_card_model_dropdowns[index],
                    multi_card_photo_uploads[index],
                    multi_card_thresholds[index],
                ]
            )
        confirm_inputs = []
        for index in range(MAX_MULTI_ASSIGNMENTS):
            confirm_inputs.extend(
                [
                    multi_card_labels[index],
                    multi_card_actions[index],
                    multi_card_model_dropdowns[index],
                    multi_card_photo_uploads[index],
                    multi_card_thresholds[index],
                ]
            )

        def bind_saved_setting(component, key: str, transform: Callable[[Any], Any] | None = None, event: str = "change") -> None:
            converter = transform or (lambda value: value)

            def persist(value):
                save_settings({key: converter(value)})

            getattr(component, event)(
                persist,
                inputs=[component],
                outputs=[],
                queue=False,
                show_progress="hidden",
            )

        bind_saved_setting(video_mode, "video_mode", str)
        bind_saved_setting(vid_source_type, "source_type", str)
        bind_saved_setting(vid_face_model_dropdown, "face_model_name", lambda value: str(value or ""))
        bind_saved_setting(vid_swap_all, "swap_all", bool)
        bind_saved_setting(vid_target_indexes, "target_indexes", str)
        bind_saved_setting(vid_gender_filter, "gender_filter", str)
        bind_saved_setting(vid_swap_model, "swap_model", ui._normalize_swap_model)
        bind_saved_setting(vid_swap_strength, "swap_strength", float, "release")
        bind_saved_setting(vid_keep_original_eyes, "keep_original_eyes", bool)
        bind_saved_setting(vid_retarget_eye_motion, "retarget_eye_motion", bool)
        bind_saved_setting(vid_eye_motion_strength, "eye_motion_strength", float, "release")
        bind_saved_setting(vid_preserve_obstructions, "preserve_obstructions", bool)
        bind_saved_setting(vid_enable_restore, "enable_restore", bool)
        bind_saved_setting(vid_restore_model, "restore_model", str)
        bind_saved_setting(vid_fidelity, "fidelity", float, "release")
        bind_saved_setting(vid_restore_visibility, "restore_visibility", float, "release")
        bind_saved_setting(texture_mode, "blend_mode", str)
        bind_saved_setting(texture_colour_match_strength, "colour_match_strength", float, "release")
        bind_saved_setting(texture_sharpen_strength, "sharpen_strength", float, "release")
        bind_saved_setting(use_texture_bank, "use_texture_bank", bool)
        bind_saved_setting(texture_transfer_strength, "texture_transfer_strength", float, "release")
        bind_saved_setting(vid_encoder, "encoder", str)
        bind_saved_setting(vid_crf, "crf", int, "release")
        bind_saved_setting(vid_video_backend, "video_backend", str)
        bind_saved_setting(low_vram_mode, "low_vram_mode", bool)
        bind_saved_setting(restore_only_model, "restore_model", str)
        bind_saved_setting(restore_only_fidelity, "fidelity", float, "release")
        bind_saved_setting(restore_only_visibility, "restore_visibility", float, "release")
        bind_saved_setting(restore_only_backend, "restoration_backend", str)
        bind_saved_setting(restore_only_encoder, "encoder", str)
        bind_saved_setting(restore_only_crf, "crf", int, "release")

        refresh_timer.tick(ui.get_status_bar, outputs=[top_status])
        top_help.click(None, js="() => { const el = document.getElementById('faceforge-welcome-overlay'); if (el) el.style.display = 'flex'; }")
        photo_upload.upload(
            ui.sync_uploaded_paths,
            inputs=[photo_upload, model_name_input, build_folder_path],
            outputs=[photo_upload_state, face_preview_gallery, detection_stats, build_button],
        )
        photo_upload.change(
            ui.sync_uploaded_paths,
            inputs=[photo_upload, model_name_input, build_folder_path],
            outputs=[photo_upload_state, face_preview_gallery, detection_stats, build_button],
        )
        build_folder_path.change(
            ui.sync_uploaded_paths,
            inputs=[photo_upload, model_name_input, build_folder_path],
            outputs=[photo_upload_state, face_preview_gallery, detection_stats, build_button],
        )
        scan_faces_btn.click(
            ui.sync_uploaded_paths,
            inputs=[photo_upload, model_name_input, build_folder_path],
            outputs=[photo_upload_state, face_preview_gallery, detection_stats, build_button],
        )
        model_name_input.change(ui.update_build_button, inputs=[photo_upload_state, model_name_input], outputs=[build_button])
        build_button.click(
            ui.build_face_model_from_ui,
            inputs=[
                photo_upload,
                photo_upload_state,
                build_folder_path,
                model_name_input,
                blend_method,
                face_index_input,
            ],
            outputs=[build_status, build_log, models_table, build_tab_status, build_button, build_notice],
        )
        refresh_models_btn.click(ui.refresh_dropdowns_extended, outputs=[test_face_model_dropdown, vid_face_model_dropdown, build_tab_status, build_notice, models_table, *multi_card_model_dropdowns])
        delete_model_btn.click(ui.delete_face_model, inputs=[delete_model_name], outputs=[models_table, build_tab_status, build_notice]).then(ui.refresh_dropdowns_extended, outputs=[test_face_model_dropdown, vid_face_model_dropdown, build_tab_status, build_notice, models_table, *multi_card_model_dropdowns])
        test_source_type.change(ui.update_source_visibility, inputs=[test_source_type], outputs=[test_face_model_dropdown, test_source_photo])
        test_refresh_btn.click(ui.refresh_dropdowns_extended, outputs=[test_face_model_dropdown, vid_face_model_dropdown, build_tab_status, build_notice, models_table, *multi_card_model_dropdowns])
        test_swap_btn.click(
            ui.add_image_swap_task,
            inputs=[
                test_target_image,
                test_source_type,
                test_face_model_dropdown,
                test_source_photo,
                test_swap_model,
                test_swap_strength,
                test_face_index,
                test_keep_original_eyes,
                test_preserve_obstructions,
                test_retarget_eye_motion,
                test_eye_motion_strength,
                test_enable_restore,
                test_restore_model,
                test_fidelity,
                test_texture_mode,
                test_colour_match_strength,
                test_sharpen_strength,
                test_use_texture_bank,
                test_texture_transfer_strength,
            ],
            outputs=[test_queue_status, test_image_queue, test_result_image, test_queued_preview],
        )
        test_queue_timer.tick(
            ui.refresh_image_queue_ui,
            outputs=[test_image_queue, test_result_image],
        )
        test_batch_btn.click(
            lambda: gr.Button(value="🗂️ Batch Swapping...", interactive=False, variant="secondary", size="lg"),
            outputs=[test_batch_btn],
        ).then(
            ui.run_batch_image_swap,
            inputs=[
                test_batch_folder,
                test_source_type,
                test_face_model_dropdown,
                test_source_photo,
                test_swap_model,
                test_swap_strength,
                test_face_index,
                test_keep_original_eyes,
                test_preserve_obstructions,
                test_retarget_eye_motion,
                test_eye_motion_strength,
                test_enable_restore,
                test_restore_model,
                test_fidelity,
                test_texture_mode,
                test_colour_match_strength,
                test_sharpen_strength,
                test_use_texture_bank,
                test_texture_transfer_strength,
            ],
            outputs=[test_batch_status, test_batch_btn],
        )
        restore_only_start.click(
            ui.add_restoration_task,
            inputs=[
                restore_media,
                restore_only_model,
                restore_only_fidelity,
                restore_only_visibility,
                restore_only_output_name,
                restore_only_backend,
                restore_only_encoder,
                restore_only_crf,
            ],
            outputs=[restore_only_status, restore_only_queue],
        )
        restore_only_cancel.click(ui.queue_stop_current, outputs=[restore_only_status])
        restore_only_timer.tick(
            ui.refresh_restoration_queue_ui,
            outputs=[
                restore_only_queue,
                restore_only_image,
                restore_only_video,
                restore_only_file,
                restore_only_status,
            ],
        )
        video_input.change(ui.prepare_video_setup, inputs=[video_input, video_mode], outputs=[video_info_html, sampled_faces_state, multi_setup_status, multi_warning_html, confirm_assignments_btn, vid_start_btn, simple_mode_group, advanced_mode_group, *multi_card_outputs])
        vid_source_type.change(ui.update_source_visibility, inputs=[vid_source_type], outputs=[vid_face_model_dropdown, vid_source_photo])
        expr_video_input.change(ui.video_info, inputs=[expr_video_input], outputs=[expr_video_info_html])
        expr_source_type.change(ui.update_source_visibility, inputs=[expr_source_type], outputs=[expr_face_model_dropdown, expr_source_photo])
        vid_refresh_btn.click(ui.refresh_dropdowns_extended, outputs=[test_face_model_dropdown, vid_face_model_dropdown, build_tab_status, build_notice, models_table, *multi_card_model_dropdowns])
        expr_refresh_btn.click(
            lambda: gr.Dropdown(
                choices=ui.dropdown_choices(),
                value=ui.dropdown_choices()[0],
                interactive=bool(ui.list_model_names()),
            ),
            outputs=[expr_face_model_dropdown],
        )
        video_mode.change(ui.prepare_video_setup, inputs=[video_input, video_mode], outputs=[video_info_html, sampled_faces_state, multi_setup_status, multi_warning_html, confirm_assignments_btn, vid_start_btn, simple_mode_group, advanced_mode_group, *multi_card_outputs])
        for index in range(MAX_MULTI_ASSIGNMENTS):
            multi_card_actions[index].change(ui.update_assignment_action, inputs=[multi_card_actions[index]], outputs=[multi_card_model_dropdowns[index], multi_card_photo_uploads[index], multi_card_status[index]])
        confirm_assignments_btn.click(ui.confirm_multi_assignments, inputs=[sampled_faces_state, *confirm_inputs], outputs=[confirmed_assignments_state, confirm_assignments_summary, vid_start_btn])
        vid_start_btn.click(
            ui.add_video_swap_task,
            inputs=[
                video_input,
                video_mode,
                confirmed_assignments_state,
                vid_source_type,
                vid_face_model_dropdown,
                vid_source_photo,
                vid_swap_all,
                vid_target_indexes,
                vid_gender_filter,
                vid_swap_model,
                vid_swap_strength,
                vid_keep_original_eyes,
                vid_preserve_obstructions,
                vid_retarget_eye_motion,
                vid_eye_motion_strength,
                vid_enable_restore,
                vid_restore_model,
                vid_fidelity,
                vid_restore_visibility,
                texture_mode,
                texture_colour_match_strength,
                texture_sharpen_strength,
                use_texture_bank,
                texture_transfer_strength,
                vid_output_name,
                vid_encoder,
                vid_crf,
                vid_video_backend,
                vid_static_expression,
                vid_static_expression_reference,
                low_vram_mode,
            ],
            outputs=[queue_status_msg, queue_table, vid_output_video, vid_output_file],
        )
        vid_cancel_btn.click(ui.cancel_processing, inputs=[app_state], outputs=[vid_progress_html, processing_row, live_preview_image, preview_status, before_after_row, before_preview_image, after_preview_image, app_state])
        expr_start_btn.click(
            lambda: gr.update(value="💀 Working...", interactive=False),
            outputs=[expr_start_btn],
        ).then(
            ui.run_expressionless_video_swap,
            inputs=[
                expr_video_input,
                expr_source_type,
                expr_face_model_dropdown,
                expr_source_photo,
                expr_swap_all,
                expr_target_indexes,
                expr_gender_filter,
                expr_swap_model,
                expr_swap_strength,
                expr_keep_original_eyes,
                expr_preserve_obstructions,
                expr_retarget_eye_motion,
                expr_eye_motion_strength,
                expr_enable_restore,
                expr_restore_model,
                expr_fidelity,
                expr_restore_visibility,
                expr_blend_mode,
                expr_colour_match_strength,
                expr_sharpen_strength,
                expr_use_texture_bank,
                expr_texture_transfer_strength,
                expr_mouth_strength,
                expr_brow_strength,
                expr_mouth_close_strength,
                expr_output_name,
                expr_encoder,
                expr_crf,
                low_vram_mode,
                app_state,
            ],
            outputs=[
                expr_progress_html,
                expr_log,
                expr_processing_row,
                expr_live_preview_image,
                expr_preview_status,
                expr_before_after_row,
                expr_before_preview_image,
                expr_after_preview_image,
                expr_output_video,
                expr_output_file,
                expr_start_btn,
                app_state,
            ],
        )
        expr_cancel_btn.click(ui.cancel_processing, inputs=[app_state], outputs=[expr_progress_html, expr_processing_row, expr_live_preview_image, expr_preview_status, expr_before_after_row, expr_before_preview_image, expr_after_preview_image, app_state])
        btn_stop_current.click(ui.queue_stop_current, outputs=[queue_status_msg])
        btn_clear_done.click(ui.queue_clear_done, outputs=[queue_table])
        btn_cancel_all.click(ui.queue_cancel_all, outputs=[queue_status_msg])
        queue_timer.tick(ui.refresh_video_queue_ui, outputs=[queue_table, vid_output_video, vid_output_file])
        open_outputs_btn.click(ui.open_outputs, outputs=[clear_temp_result])
        clear_temp_btn.click(ui.clear_temp, outputs=[clear_temp_result])
        recheck_models_btn.click(ui.recheck_models, outputs=[model_status_html, clear_temp_result])
        debug_swap_btn.click(ui.test_swap_pipeline_debug, inputs=[video_input, vid_face_model_dropdown], outputs=[debug_swap_result])

    return demo.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    demo = build_app()
    server_port = find_open_port(int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    launch_url = f"http://127.0.0.1:{server_port}"
    try:
        print(f"Launching FaceForge on {launch_url}")
        threading.Timer(1.5, lambda: webbrowser.open(launch_url)).start()
        demo.launch(server_name="127.0.0.1", server_port=server_port, share=False, inbrowser=False, show_api=False)
    except ValueError as exc:
        if "localhost is not accessible" not in str(exc):
            raise
        print("FaceForge is running, but Gradio could not verify localhost automatically.")
        print(f"Open {launch_url} in your browser.")
        while True:
            time.sleep(3600)
