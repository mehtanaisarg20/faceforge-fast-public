from __future__ import annotations

import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

BASE_DIR = Path(os.environ.get("FACEFORGE_BASE", str(Path(__file__).resolve().parent.parent)))
CORE_DIR = BASE_DIR / "core"
MODELS_DIR = Path(os.environ.get("FACEFORGE_MODELS_DIR", str(BASE_DIR / "models"))).expanduser().resolve()
DATA_DIR = Path(os.environ.get("FACEFORGE_DATA_DIR", str(BASE_DIR))).expanduser().resolve()
INSIGHTFACE_DIR = MODELS_DIR / "insightface"
FACERESTORE_DIR = MODELS_DIR / "facerestore_models"
FACE_MODELS_DIR = MODELS_DIR / "reactor" / "faces"
RESWAPPER_DIR = MODELS_DIR / "reswapper"
INPUTS_DIR = DATA_DIR / "inputs"
OUTPUTS_DIR = DATA_DIR / "outputs"
TEMP_DIR = DATA_DIR / "temp"
CACHE_DIR = DATA_DIR / ".cache"
APPDATA_DIR = CACHE_DIR / "appdata"
HF_HOME_DIR = CACHE_DIR / "huggingface"
TORCH_HOME_DIR = CACHE_DIR / "torch"
LOG_FILE = DATA_DIR / "faceforge.log"


def ensure_directories() -> None:
    for path in (
        BASE_DIR,
        CORE_DIR,
        MODELS_DIR,
        INSIGHTFACE_DIR,
        FACERESTORE_DIR,
        FACE_MODELS_DIR,
        RESWAPPER_DIR,
        INPUTS_DIR,
        OUTPUTS_DIR,
        TEMP_DIR,
        CACHE_DIR,
        APPDATA_DIR,
        HF_HOME_DIR,
        TORCH_HOME_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def configure_environment() -> None:
    ensure_directories()
    os.environ.setdefault("INSIGHTFACE_ROOT", str(INSIGHTFACE_DIR).replace("\\", "/"))
    os.environ.setdefault("APPDATA", str(APPDATA_DIR))
    os.environ.setdefault("HF_HOME", str(HF_HOME_DIR).replace("\\", "/"))
    os.environ.setdefault("TORCH_HOME", str(TORCH_HOME_DIR).replace("\\", "/"))
    os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR).replace("\\", "/"))


configure_environment()


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def sanitize_name(name: str, fallback: str = "faceforge_item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def timestamped_name(prefix: str, suffix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{sanitize_name(prefix)}_{stamp}{suffix}"


def copy_to_workspace(source_path: str | Path, target_dir: Path, name: str | None = None) -> Path:
    src = Path(source_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_name = name or src.name
    destination = target_dir / sanitize_name(target_name)
    shutil.copy2(src, destination)
    return destination


def clear_directory_contents(path: Path) -> int:
    if not path.exists():
        return 0
    removed = 0
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
        removed += 1
    return removed


def image_read_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image


def image_write_bgr(path: str | Path, image_bgr: np.ndarray) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image_bgr):
        raise ValueError(f"Failed to write image: {path}")
    return destination


def frame_to_base64(frame_bgr: np.ndarray, max_width: int = 320) -> str:
    """
    Resize to a small preview and encode as JPEG for lightweight UI transport.
    """
    preview = frame_bgr
    height, width = preview.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        preview = cv2.resize(preview, (max_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise ValueError("Failed to encode preview frame.")
    import base64

    return base64.b64encode(buffer).decode("utf-8")


def list_files(directory: Path, suffixes: Iterable[str]) -> list[Path]:
    suffix_set = {suffix.lower() for suffix in suffixes}
    return sorted(
        [path for path in directory.glob("*") if path.is_file() and path.suffix.lower() in suffix_set]
    )


def release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def device_summary() -> str:
    if not torch.cuda.is_available():
        return "CUDA unavailable. Running on CPU."
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    return f"CUDA available: {props.name} | VRAM: {total_gb:.2f} GB"


def blend_images(base_bgr: np.ndarray, overlay_bgr: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
    if base_bgr.shape != overlay_bgr.shape:
        raise ValueError("Base and overlay images must share the same dimensions.")
    alpha = np.clip(mask.astype(np.float32), 0.0, 1.0) * float(np.clip(strength, 0.0, 1.0))
    if alpha.ndim == 2:
        alpha = alpha[..., None]
    blended = overlay_bgr.astype(np.float32) * alpha + base_bgr.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)
