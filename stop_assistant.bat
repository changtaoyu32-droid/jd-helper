@echo off
setlocal

cd /d "%~dp0"

echo Stopping realtime transcription assistant...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_assistant.ps1" %*

if errorlevel 1 (
    echo.
    echo Stop failed. Please check log files under the logs directory.
    pause
)
