@echo off
chcp 65001 >nul
title АВАРИЙНАЯ ПОСАДКА ДРОНА
cd /d "%~dp0"
echo.
echo  ==========================================================
echo   АВАРИЙНАЯ ПОСАДКА ДРОНА  (Wi-Fi должен быть на нужном борту)
echo   Команда: .venv312\Scripts\python.exe emergency_land.py
echo.
echo   Нажмите любую клавишу — будет отправлен LAND и остановлен
echo   полётный цикл (бортовой сторож посадит дрон на месте).
echo  ==========================================================
echo.
pause
".venv312\Scripts\python.exe" emergency_land.py
echo.
echo  Нажмите любую клавишу, чтобы закрыть окно.
pause >nul
