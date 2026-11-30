@echo off
setlocal
set "APP_ROOT=%~dp0"
set "VENV=%APP_ROOT%venv"

echo FaceForge Fast Setup
echo ====================
where python >nul 2>&1
if errorlevel 1 (
  echo [FAIL] Python 3.10 was not found on PATH.
  pause
  exit /b 1
)

if exist "%VENV%\Scripts\activate.bat" (
  echo [OK] Existing app environment found.
) else (
  python -m venv "%VENV%"
  if errorlevel 1 (
    echo [FAIL] Could not create the app environment.
    pause
    exit /b 1
  )
)

call "%VENV%\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 (
  echo [FAIL] pip bootstrap failed.
  pause
  exit /b 1
)
python -m pip install -r "%APP_ROOT%requirements.txt"
if errorlevel 1 (
  echo [FAIL] Dependency installation failed.
  pause
  exit /b 1
)

echo [SUCCESS] Setup complete.
pause
exit /b 0

