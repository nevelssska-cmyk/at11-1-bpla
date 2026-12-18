"""Аварийная посадка текущего борта (10.42.0.1:20556, Wi-Fi на нужный дрон).

Запускать из корня проекта в .venv312:
    .\.venv312\Scripts\python.exe emergency_land.py

1. Пытается подключиться к SDK и отправить LAND (без DISARM и без close()).
2. Останавливает локальный полётный процесс run_real.py, чтобы бортовой
   сторож по потере heartbeat посадил дрон на месте (~2 с).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TCP = "10.42.0.1:20556"


def stop_local_flight() -> None:
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { "
        "$_.CommandLine -like '*run_real.py*' -and $_.Name -eq 'python.exe' "
        "} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force "
        "-ErrorAction SilentlyContinue }"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            timeout=10,
            creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
            check=False,
        )
    except Exception as exc:
        print("не удалось остановить полётный процесс:", exc)


def main() -> int:
    print("=" * 56)
    print(" АВАРИЙНАЯ ПОСАДКА ДРОНА:", TCP)
    print("=" * 56)
    try:
        from real import board
        try:
            board.install("pioneer_mini2")
        except Exception as exc:
            print("board_config:", exc)
        from real.backends import make_backend
        backend = make_backend("pioneer", tcp=TCP, camera=False, logger=print)
        backend.connect()
        ok = backend.land()
        print("SDK LAND отправлен:", ok)
        time.sleep(0.8)
        # Намеренно не вызываем backend.close(): в воздухе close() может
        # отправить DISARM, если телеметрия ещё не успела обновиться.
    except Exception as exc:
        print("SDK LAND не прошёл:", exc)

    print("Останавливаю локальный полётный цикл (бортовой сторож посадит на месте)...")
    stop_local_flight()
    print("ГОТОВО. Проверьте дрон глазами и уберите руки от винтов.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
