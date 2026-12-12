@echo off
setlocal
set "APP_ROOT=%~dp0"
set "VENV=%APP_ROOT%venv"
set "PYTHON_LAUNCHER=py -3.10"

echo FaceForge Fast Setup
echo ====================
if exist "%VENV%\Scripts\python.exe" goto environment_ready
%PYTHON_LAUNCHER% -c "import struct,sys; sys.exit(0 if sys.version_info[:2] == (3,10) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 (
  set "PYTHON_LAUNCHER=python"
  python -c "import struct,sys; sys.exit(0 if sys.version_info[:2] == (3,10) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
  if errorlevel 1 (
    echo [FAIL] Python 3.10 x64 was not found. Install it from python.org or use the Python launcher.
    pause
    exit /b 1
  )
)
%PYTHON_LAUNCHER% -m venv "%VENV%"
:check_venv
if errorlevel 1 (
  echo [FAIL] Could not create the app environment.
  pause
  exit /b 1
)
:environment_ready
"%VENV%\Scripts\python.exe" -c "import struct,sys; sys.exit(0 if sys.version_info[:2] == (3,10) and struct.calcsize('P') == 8 else 1)"
if errorlevel 1 (
  echo [FAIL] Existing environment must use Python 3.10 x64.
  pause
  exit /b 1
)

call "%VENV%\Scripts\activate.bat"
set "PIP_CACHE_DIR=%APP_ROOT%.cache\pip"
set "TEMP=%APP_ROOT%temp"
set "TMP=%APP_ROOT%temp"
if not exist "%TEMP%" mkdir "%TEMP%"
python -m pip install pip==25.3
if errorlevel 1 (
  echo [FAIL] pip upgrade failed.
  pause
  exit /b 1
)
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
  echo [FAIL] PyTorch installation failed.
  pause
  exit /b 1
)
python -m pip install wheel==0.45.1 Cython==3.2.4 numpy==1.26.4
if errorlevel 1 (
  echo [FAIL] Build prerequisites installation failed.
  pause
  exit /b 1
)
python -m pip install --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cu121 -r "%APP_ROOT%requirements-windows-py310-cu121.lock"
if errorlevel 1 (
  echo [FAIL] Dependency installation failed.
  pause
  exit /b 1
)
python -m pip cache purge >nul 2>&1
if errorlevel 1 echo [WARN] Could not clear the app-local pip download cache.

echo [SUCCESS] Setup complete.
pause
exit /b 0

