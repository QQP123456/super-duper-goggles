@echo off
chcp 65001 >nul
set /p "MPS_RESUME_FROM=Paste the previous run directory: "
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_mps43_prepared.ps1" -ResumeFrom "%MPS_RESUME_FROM%"
pause
