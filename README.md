# FaceForge Fast

Local Windows face swap application. This repository contains application source and setup scripts only; model weights, user media, generated outputs, and runtime environments are kept outside Git.

## Install

1. Install Python 3.10 x64 and FFmpeg. Ensure `python` and `ffmpeg` are on `PATH`.
2. Run `install.bat`.
3. Place the required model files under `models/` as described below.
4. Run `run.bat`; the app prints its local URL (default port 7863, with fallback if occupied).

## Model files

FaceForge uses InsightFace `buffalo_l` analysis assets and an Inswapper model, plus optional restoration weights for CodeFormer, GFPGAN, and GPEN. These are not included. Put user face models (`.safetensors`) in `models/reactor/faces/`. Do not commit model weights or personal media.

On first run, InsightFace may download its public analysis pack into the configured local model/cache folders. Some restoration weights are downloaded by the application when their feature is selected. Check each upstream model's license and terms before use.

## Privacy and storage

Inputs, outputs, model files, caches, settings, and logs are ignored by Git. Keep private identity models and source media local. No API key is needed for the core local workflow.

## Runtime

Python 3.10 is the supported runtime for InsightFace on Windows. Install dependencies in the app-local `venv`; no bundled Python runtime or shared environment is included.

