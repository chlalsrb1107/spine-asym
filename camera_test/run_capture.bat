@echo off
chcp 65001 >nul
REM ============================================================
REM  Runs capture.py in this folder (depth mean + RGB + IMU)
REM  First run: creates Downloads\orbbec_env and installs packages
REM  Close Orbbec Viewer before running.
REM ============================================================
set "HERE=%~dp0"
set "ENV=%USERPROFILE%\Downloads\orbbec_env"

where py >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not installed. Install Python 3.12 64-bit and check "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist "%ENV%\Scripts\python.exe" (
  echo Creating Python environment, first run only...
  py -3.12 -m venv "%ENV%" 2>nul || py -3 -m venv "%ENV%"
)
"%ENV%\Scripts\python" -c "import cv2, numpy, pyorbbecsdk" 2>nul
if errorlevel 1 (
  echo Installing packages: opencv-python, numpy, pyorbbecsdk2 ...
  "%ENV%\Scripts\python" -m pip install --upgrade pip
  "%ENV%\Scripts\python" -m pip install opencv-python numpy pyorbbecsdk2
)

echo.
set /p LABEL=Label (e.g. step_box1, curve_A, stand_minkyu, bend_minkyu):
if "%LABEL%"=="" set "LABEL=test"
set /p NOTE=Note (optional, e.g. box2 6.1mm):

cd /d "%HERE%"
"%ENV%\Scripts\python" capture.py --label %LABEL% --note "%NOTE%"
echo.
echo Saved to: %HERE%data\%LABEL%
pause
