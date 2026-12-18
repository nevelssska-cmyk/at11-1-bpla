@echo off
chcp 65001 >nul
title EMERGENCY LAND
cd /d "%~dp0"
echo.
echo  ==========================================================
echo   EMERGENCY LAND: drone at 10.42.0.1:20556
echo   Command: .venv312\Scripts\python.exe emergency_land.py
echo.
echo   Press any key to SEND LAND and stop the flight loop
echo   (the on-board watchdog will land in place if needed).
echo  ==========================================================
echo.
pause
".venv312\Scripts\python.exe" emergency_land.py
echo.
echo  Press any key to close this window.
pause >nul
