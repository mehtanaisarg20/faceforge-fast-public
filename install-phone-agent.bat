@echo off
setlocal
set "APP_ROOT=%~dp0"
set "PHONE_COMPONENT=%APP_ROOT%components\phone-agent"

where git >nul 2>&1
if errorlevel 1 (
  echo [FAIL] Git is required to download the private phone-agent component.
  exit /b 1
)

pushd "%APP_ROOT%"
git submodule update --init --recursive components/phone-agent
set "SUBMODULE_RESULT=%ERRORLEVEL%"
popd
if not "%SUBMODULE_RESULT%"=="0" (
  echo [FAIL] Could not fetch components/phone-agent. Confirm GitHub access to ForgeUpscaleCombined.
  exit /b %SUBMODULE_RESULT%
)

if not exist "%PHONE_COMPONENT%\bridge\install.bat" (
  echo [FAIL] Phone-agent bridge source is missing after submodule initialization.
  exit /b 1
)

call "%PHONE_COMPONENT%\bridge\install.bat" /nopause
if errorlevel 1 exit /b 1

if not defined ANDROID_HOME if defined ANDROID_SDK_ROOT set "ANDROID_HOME=%ANDROID_SDK_ROOT%"
if not defined ANDROID_HOME (
  echo [FAIL] Set ANDROID_HOME to an installed Android SDK 36 folder to build the phone app.
  echo The bridge is installed. Install the SDK, then rerun this script.
  exit /b 1
)
if not defined ANDROID_SDK_ROOT set "ANDROID_SDK_ROOT=%ANDROID_HOME%"
if defined JAVA_HOME (
  set "JAVA_EXE=%JAVA_HOME%\bin\java.exe"
  if not exist "%JAVA_HOME%\bin\java.exe" (
    echo [FAIL] JAVA_HOME does not contain a JDK.
    exit /b 1
  )
) else (
  where java >nul 2>&1
  if errorlevel 1 (
    echo [FAIL] Set JAVA_HOME to JDK 17 or add java to PATH.
    exit /b 1
  )
  set "JAVA_EXE=java"
)
"%JAVA_EXE%" -version 2>&1 | findstr /C:"17." >nul
if errorlevel 1 (
  echo [FAIL] JDK 17 is required. The java executable on PATH is not version 17.
  exit /b 1
)

if not defined FACEFORGE_DATA_DIR set "FACEFORGE_DATA_DIR=%APP_ROOT%"
set "GRADLE_USER_HOME=%FACEFORGE_DATA_DIR%\.gradle"
pushd "%PHONE_COMPONENT%\mobile"
call gradlew.bat --no-daemon assembleDebug
set "BUILD_RESULT=%ERRORLEVEL%"
popd
if not "%BUILD_RESULT%"=="0" (
  echo [FAIL] Android build failed. Check the JDK 17 and Android SDK 36 setup.
  exit /b %BUILD_RESULT%
)

echo [SUCCESS] Phone app APK:
echo %PHONE_COMPONENT%\mobile\app\build\outputs\apk\debug\app-debug.apk
exit /b 0
