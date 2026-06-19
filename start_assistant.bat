@echo off
setlocal

cd /d "%~dp0"

echo Starting realtime transcription assistant...
start "Interview Assistant" powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_full_assistant.ps1" %*

if errorlevel 1 (
    echo.
    echo Start failed. Please check log files under the logs directory.
    pause
)
