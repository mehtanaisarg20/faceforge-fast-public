import os

_BASE = os.environ.get("FACEFORGE_BASE", "G:/FaceForge_PerformanceLab").replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_BASE}/models/insightface"
os.environ["HF_HOME"] = f"{_BASE}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_BASE}/.cache/torch"

from core.utils import configure_environment

configure_environment()
