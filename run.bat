@echo off
setlocal
set "APP_ROOT=%~dp0"
set "VENV=%APP_ROOT%venv"
set "FACEFORGE_BASE=%APP_ROOT%"
set "INSIGHTFACE_ROOT=%APP_ROOT%models\insightface"
set "HF_HOME=%APP_ROOT%.cache\huggingface"
set "TORCH_HOME=%APP_ROOT%.cache\torch"
set "XDG_CACHE_HOME=%APP_ROOT%.cache"
set "GRADIO_TEMP_DIR=%APP_ROOT%temp"
set "TEMP=%APP_ROOT%temp"
set "TMP=%APP_ROOT%temp"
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

