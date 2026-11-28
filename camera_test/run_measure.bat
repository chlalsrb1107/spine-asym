@echo off
chcp 65001 >nul
REM ============================================================
REM  Runs Downloads\measure_noise.py (Gemini 335L noise test)
REM  1st run: creates a Python environment and installs packages
REM  Close Orbbec Viewer before running.
REM ============================================================

set "PYFILE=%USERPROFILE%\Downloads\measure_noise.py"
set "ENV=%USERPROFILE%\Downloads\orbbec_env"

if not exist "%PYFILE%" (
  echo [ERROR] File not found: %PYFILE%
  echo Put measure_noise.py in the Downloads folder with exactly this name.
  pause
  exit /b 1
)

where py >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not installed.
  echo Install Python 3.12 64-bit from https://www.python.org/downloads/
  echo and check "Add python.exe to PATH" during install.
  pause
  exit /b 1
)

if not exist "%ENV%\Scripts\python.exe" (
  echo Creating Python environment, first run only...
  py -3.12 -m venv "%ENV%" 2>nul || py -3 -m venv "%ENV%"
)

REM Check packages every run; install any that are missing
"%ENV%\Scripts\python" -c "import cv2, numpy, pyorbbecsdk" 2>nul
if errorlevel 1 (
  echo Installing packages: opencv-python, numpy, pyorbbecsdk2 ...
  "%ENV%\Scripts\python" -m pip install --upgrade pip
  "%ENV%\Scripts\python" -m pip install opencv-python numpy pyorbbecsdk2
  "%ENV%\Scripts\python" -c "import cv2, numpy, pyorbbecsdk"
  if errorlevel 1 (
    echo [ERROR] Package install failed. Send the message above.
    pause
    exit /b 1
  )
)

echo.
set /p LABEL=Label (e.g. 50cm, 75cm, 100cm, warmup):
if "%LABEL%"=="" set "LABEL=test"

cd /d "%USERPROFILE%\Downloads"
if /i "%LABEL%"=="warmup" (
  "%ENV%\Scripts\python" "%PYFILE%" --label warmup --warmup 30
) else (
  "%ENV%\Scripts\python" "%PYFILE%" --label %LABEL%
)

echo.
echo Results: %USERPROFILE%\Downloads\results\results.csv
pause
