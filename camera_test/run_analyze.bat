@echo off
chcp 65001 >nul
REM ============================================================
REM  Runs analyze.py. Examples:
REM    step data\step_box1\set1 --true 6.1
REM    profile data\curve_A\set1 --ref plane
REM    profile data\bend_minkyu\set1 --ref bend
REM    profile data\stand_minkyu\set1 --ref stand
REM    average data\bend_minkyu\set1
REM    summary
REM ============================================================
set "HERE=%~dp0"
set "ENV=%USERPROFILE%\Downloads\orbbec_env"
if not exist "%ENV%\Scripts\python.exe" (
  echo [ERROR] Run run_capture.bat once first to create the environment.
  pause
  exit /b 1
)
cd /d "%HERE%"
:again
echo.
set "ARGS="
set /p ARGS=Command (e.g. profile data\bend_minkyu\set1 --ref bend), Enter to quit:
if "%ARGS%"=="" exit /b 0
"%ENV%\Scripts\python" analyze.py %ARGS%
goto again
