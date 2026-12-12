# FaceForge Fast

Local Windows face swap application. This repository contains application source and setup scripts only; model weights, user media, generated outputs, and runtime environments are kept outside Git.

## Install

1. Install Python 3.10 x64 and FFmpeg. Ensure `python` and `ffmpeg` are on `PATH`.
2. Run `install.bat`. It installs the pinned Windows/Python 3.10/CUDA 12.1 dependency set from `requirements-windows-py310-cu121.lock` into an app-local environment; `requirements.txt` remains the compact list of direct dependencies.
3. Place the required model files under `models/` as described below.
4. Run `run.bat`; the app prints its local URL (default port 7863, with fallback if occupied).

## Optional Phone App

The Android client and Wi-Fi bridge are included as the private `components/phone-agent` Git submodule. Clone with `git clone --recurse-submodules` or run `install-phone-agent.bat` after cloning. This initializes the submodule, reuses FaceForge's Python environment for the bridge, and builds the debug APK. The phone build requires JDK 17 and Android SDK 36; set `JAVA_HOME`/`PATH` and `ANDROID_HOME` (or `ANDROID_SDK_ROOT`) first. It uses the default local Android debug signing key and does not include or expose a signing key.

Start the bridge with `components/phone-agent/bridge/run.bat`, connect the phone and laptop to the same trusted Wi-Fi network, then enter the laptop's current LAN IPv4 address and port `8777` in the phone app. AI Upscaler is an optional separate runtime; set `FACEFORGE_UPSCALER_ROOT` on the laptop to enable its phone workflows. The FaceForge desktop app and phone bridge share one Python environment; the Android app has its separate Gradle/SDK toolchain.

## Model files

Model weights are not included in Git. Place your existing files at these paths inside the app folder. To reuse an existing model directory, set `FACEFORGE_MODELS_DIR` to its absolute path before launching; the paths below then start at that directory instead of `models/`.

| File | Purpose |
| --- | --- |
| `models/insightface/inswapper_128.onnx` | Required standard swap model |
| `models/insightface/models/buffalo_l/` | InsightFace analysis model directory; InsightFace can download it on first use |
| `models/facerestore_models/codeformer-v0.1.0.pth` | CodeFormer enhancement |
| `models/facerestore_models/GFPGANv1.4.pth` | GFPGAN enhancement |
| `models/reswapper/reswapper_256.onnx` | Optional experimental swap model |
| `models/xseg.onnx` | Optional obstruction mask; override with `FACEFORGE_XSEG_MODEL` |
| `models/reactor/faces/*.safetensors` | Your private face models, if already built |

The InsightFace model pack and swap models may have separate licensing or usage restrictions. Obtain them from their authorized sources and review their terms. GPEN additionally requires its upstream runtime in `vendor/GPEN`; it is not included in the current package. Do not commit your face models or source media.

## Privacy and storage

Inputs, outputs, model files, caches, settings, and logs are ignored by Git. Keep private identity models and source media local. No API key is needed for the core local workflow.

## Runtime

Python 3.10 is the supported runtime for InsightFace on Windows. Install dependencies in the app-local `venv`; no bundled Python runtime or shared environment is included.

The NVIDIA GPU setup installs CUDA-enabled PyTorch and ONNX Runtime. These packages can occupy several gigabytes even though the Git checkout is small; they provide the GPU runtime used by swap and restoration. The optional restoration stack (CodeFormer, GFPGAN, and GPEN) also uses PyTorch. In the validated Windows environment, the source checkout is under 1 MB and the installed environment is about 5.5 GB, mostly CUDA-enabled PyTorch and ONNX Runtime. Setup automatically clears its app-local pip download cache after successful installation to avoid retaining another copy of large wheels. Model weights and your face data are additional and are not downloaded into Git.

This project keeps the source checkout portable and compact rather than bundling a machine-specific Python runtime or model weights. FaceFusion takes a similar source-plus-installer/model-download approach, while DeepFaceLive offers a prebuilt portable Windows package. For FaceForge, Windows, Python 3.10 x64, and the CUDA 12.1 PyTorch wheel are pinned in the lock file; use the matching NVIDIA driver and install FFmpeg separately. CPU-only or other CUDA/Python combinations need a separately resolved dependency set and are not covered by this lock file.

