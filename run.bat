@echo off
setlocal
set "APP_ROOT=%~dp0"
set "VENV=%APP_ROOT%venv"
set "FACEFORGE_BASE=%APP_ROOT%"
if not defined FACEFORGE_MODELS_DIR set "FACEFORGE_MODELS_DIR=%APP_ROOT%models"
if not defined FACEFORGE_DATA_DIR set "FACEFORGE_DATA_DIR=%APP_ROOT%"
set "INSIGHTFACE_ROOT=%FACEFORGE_MODELS_DIR%\insightface"
set "HF_HOME=%FACEFORGE_DATA_DIR%\.cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=%FACEFORGE_DATA_DIR%\.cache\huggingface"
set "TRANSFORMERS_CACHE=%FACEFORGE_DATA_DIR%\.cache\huggingface"
set "TORCH_HOME=%FACEFORGE_DATA_DIR%\.cache\torch"
set "XDG_CACHE_HOME=%FACEFORGE_DATA_DIR%\.cache"
set "PIP_CACHE_DIR=%FACEFORGE_DATA_DIR%\.cache\pip"
set "GRADIO_TEMP_DIR=%FACEFORGE_DATA_DIR%\temp"
set "TEMP=%FACEFORGE_DATA_DIR%\temp"
set "TMP=%FACEFORGE_DATA_DIR%\temp"
set "PYTHONNOUSERSITE=1"
set "GRADIO_SERVER_PORT=7863"

if not exist "%VENV%\Scripts\activate.bat" (
  echo [FAIL] Environment missing. Run install.bat first.
  pause
  exit /b 1
)
call "%VENV%\Scripts\activate.bat"
cd /d "%APP_ROOT%"
python app.py
if errorlevel 1 (
  echo [FAIL] FaceForge stopped with an error.
  pause
  exit /b 1
)
echo [SUCCESS] FaceForge stopped.
pause
exit /b 0

