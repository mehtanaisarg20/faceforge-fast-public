# FaceForge Fast

Local Windows face swap application. This repository contains application source and setup scripts only; model weights, user media, generated outputs, and runtime environments are kept outside Git.

## Install On Windows

Supported and smoke-tested on 64-bit Windows with Python 3.10. Install Git, Python 3.10 x64 (with the Python launcher), FFmpeg (`ffmpeg` and `ffprobe` on `PATH`), and a current NVIDIA driver for GPU acceleration. The installer creates an isolated `venv` and installs the pinned Windows/Python 3.10/CUDA 12.1 stack; allow about 6 GB for it. The CUDA PyTorch wheels are large, so setup can take time. `requirements.txt` lists direct dependencies; `requirements-windows-py310-cu121.lock` pins the validated Windows environment.

This is a private GitHub repository and the optional phone component is also private. Sign in to GitHub with Git before cloning. From PowerShell:

```powershell
git clone --recurse-submodules https://github.com/mehtanaisarg20/faceforge-fast.git FaceForgeFast
cd FaceForgeFast
.\install.bat
```

Install required model files as described below, then launch with `.\run.bat`. It prints the actual local app URL. You can also clone without submodules to install the desktop app only; the phone component can be fetched later with `install-phone-agent.bat`.

The checked-in installer is Windows-only. Linux is not currently a supported target: the pinned InsightFace wheel is Windows-specific, the validated dependency lock is Windows/CUDA-specific, and video/app helpers still use Windows executable/UI behavior. No Linux installation or runtime has been validated, so do not use the Windows lock on Linux.

## Optional Phone App

The Android client and Wi-Fi bridge are included as the private `components/phone-agent` Git submodule. Clone with `git clone --recurse-submodules` or run `install-phone-agent.bat` after cloning. This initializes the submodule, reuses FaceForge's Python environment for the bridge, and builds the debug APK. The phone build requires JDK 17 and Android SDK 36; set `JAVA_HOME`/`PATH` and `ANDROID_HOME` (or `ANDROID_SDK_ROOT`) first. It uses the default local Android debug signing key and does not include or expose a signing key.

Start the bridge with `components/phone-agent/bridge/run.bat`, connect the phone and laptop to the same trusted Wi-Fi network, then enter the laptop's current LAN IPv4 address and port `8777` in the phone app. AI Upscaler is an optional separate runtime; set `FACEFORGE_UPSCALER_ROOT` on the laptop to enable its phone workflows. The FaceForge desktop app and phone bridge share one Python environment; the Android app has its separate Gradle/SDK toolchain.

## Model files

Model weights are not included in Git. Keep them in a private local folder, outside the clone if preferred. Set `FACEFORGE_MODELS_DIR` to that folder before launching; FaceForge will use the listed relative paths there. If unset, it defaults to the ignored `models/` directory in the checkout. InsightFace downloads its `buffalo_l` pack on first use into the configured models directory. `assets.manifest.json` records acquisition notes; restricted swap/restoration weights are deliberately not bundled or downloaded by setup.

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

Inputs, outputs, caches, settings, and logs are ignored by Git. To keep all user data outside the clone, set `FACEFORGE_DATA_DIR`; it stores `inputs/`, `outputs/`, `temp/`, `.cache/`, settings, and the log. Both data and model roots default to the current app-local directories to preserve existing installs. Example for PowerShell:

```powershell
$env:FACEFORGE_MODELS_DIR = 'D:\FaceForgeData\models'
$env:FACEFORGE_DATA_DIR = 'D:\FaceForgeData\user'
.\run.bat
```

Keep private identity models and source media local. No API key is needed for the core local workflow.

## Runtime

Python 3.10 x64 is the supported runtime for this Windows package. Dependencies install in the app-local `venv`; no bundled Python runtime or shared environment is included.

The NVIDIA GPU setup installs CUDA-enabled PyTorch and ONNX Runtime. These packages can occupy several gigabytes even though the Git checkout is small; they provide the GPU runtime used by swap and restoration. The optional restoration stack (CodeFormer, GFPGAN, and GPEN) also uses PyTorch. In the validated Windows environment, the source checkout is under 1 MB and the installed environment is about 5.5 GB, mostly CUDA-enabled PyTorch and ONNX Runtime. Setup automatically clears its app-local pip download cache after successful installation to avoid retaining another copy of large wheels. Model weights and your face data are additional and are not downloaded into Git.

This project keeps the source checkout portable and compact rather than bundling a machine-specific Python runtime or model weights. FaceFusion takes a similar source-plus-installer/model-download approach, while DeepFaceLive offers a prebuilt portable Windows package. For FaceForge, Windows, Python 3.10 x64, and the CUDA 12.1 PyTorch wheel are pinned in the lock file; use the matching NVIDIA driver and install FFmpeg separately. CPU-only or other CUDA/Python combinations need a separately resolved dependency set and are not covered by this lock file.

