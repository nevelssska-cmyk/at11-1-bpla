"""One-way live telemetry bridge for the Ursina mission visualizer.

The flight loop must never wait for, or fail because of, the visualizer: this
module only sends non-blocking UDP datagrams to localhost and swallows every
error.  No acknowledgements, no state, no back-pressure.

State packets (JSON, one datagram each)::

    {"type": "start", "kind": "recon"|"exec", "role": ..., "profile": ...,
     "payload": {...}}
    {"type": "state", "kind": ..., "role": ..., "x": .., "y": .., "alt": ..,
     "yaw": .., "t": .., "flying": bool, "stale": bool, "link_alive": bool,
     "led": bool, "led_mission": bool, "phase": ..., "label": ...,
     "current_target": ..., "confirmed": int, "frames": int,
     "expected_frames": int, "aborted": bool, "error": ...,
     "final": bool}
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_VIZ_PORT = 20560
MAX_STATE_HZ = 30.0
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = PROJECT_ROOT / "state" / "viz_window.json"
LOG_PATH = PROJECT_ROOT / "logs" / "viz_window.log"
VIZ_SCRIPT = PROJECT_ROOT / "sim" / "final_live_viz.py"


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def build_start(kind: str, role: str | None, profile: str | None,
                payload: dict | None = None) -> dict:
    return {"type": "start", "kind": str(kind), "role": role,
            "profile": profile, "payload": _jsonable(payload or {})}


def build_state(run, drone, label: str, *, final: bool = False) -> dict:
    """Snapshot of the live flight, safe to call even on partial stubs."""
    get = lambda name, default=None: getattr(run, name, default)  # noqa: E731
    target = get("current_target")
    target_id = target.get("target_id") if isinstance(target, dict) else None
    frames = int(getattr(run, "capture_count", 0) or 0)
    expected = int(getattr(run, "expected_frames", getattr(run, "expected_captures", 0)) or 0)
    return {
        "type": "state",
        "kind": "exec" if label == "exec" else "recon",
        "role": getattr(drone, "role", None),
        "label": label,
        "x": round(float(getattr(drone, "x", 0.0)), 4),
        "y": round(float(getattr(drone, "y", 0.0)), 4),
        "alt": round(float(getattr(drone, "alt", 0.0)), 4),
        "yaw": round(float(getattr(drone, "yaw", 0.0)), 2),
        "t": round(float(get("t", 0.0) or 0.0), 2),
        "phase": get("phase"),
        "flying": bool(getattr(drone, "flying", False)),
        "stale": bool(getattr(drone, "stale", False)),
        "link_alive": bool(getattr(drone, "link_alive", True)),
        "led": bool(getattr(drone, "led_on", False)),
        "led_mission": bool(getattr(drone, "led_mission", False)),
        "current_target": target_id,
        "confirmed": sum(1 for a in (get("actions") or [])
                         if isinstance(a, dict) and a.get("status") == "confirmed"),
        "frames": frames,
        "expected_frames": expected,
        "aborted": bool(get("aborted", False)),
        "abort_reason": get("abort_reason"),
        "error": get("error"),
        "done": bool(get("done", False)) or bool(final),
        "final": bool(final),
        "wall": round(time.time(), 3),
    }


class VizBridge:
    """Best-effort UDP sender; a missing/broken window changes nothing."""

    def __init__(self, port: int = DEFAULT_VIZ_PORT, host: str = "127.0.0.1"):
        self.host = host
        self.port = int(port)
        self.sent = 0
        self._sock: socket.socket | None = None
        self._last_state = 0.0
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            self._sock = sock
        except OSError:
            self._sock = None

    def send(self, packet: dict) -> bool:
        if self._sock is None:
            return False
        try:
            data = json.dumps(packet, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._sock.sendto(data, (self.host, self.port))
            self.sent += 1
            return True
        except Exception:
            return False

    def start(self, kind: str, role: str | None, profile: str | None,
              payload: dict | None = None) -> bool:
        self._last_state = 0.0
        return self.send(build_start(kind, role, profile, payload))

    def state(self, run, drone, label: str, *, final: bool = False) -> bool:
        now = time.monotonic()
        if not final and now - self._last_state < 1.0 / MAX_STATE_HZ:
            return False
        self._last_state = now
        return self.send(build_state(run, drone, label, final=final))

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def open_bridge(args) -> VizBridge | None:
    """Return a bridge when visualization is enabled, else None."""
    if not getattr(args, "viz", False):
        return None
    return VizBridge(port=int(getattr(args, "viz_port", DEFAULT_VIZ_PORT)))


# --------------------------------------------------------------------------- #
# Auto-launch of the Ursina window alongside a real flight
# --------------------------------------------------------------------------- #
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return int(code.value) == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_lock(path: Path = LOCK_PATH) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_lock(pid: int, port: int, path: Path = LOCK_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "pid": int(pid), "port": int(port),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }), encoding="utf-8")
    except OSError:
        pass


def _clear_lock(path: Path = LOCK_PATH) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def viz_python(args=None) -> str | None:
    """Interpreter that can import ursina (flight .venv312 does not have it)."""
    candidates = []
    override = getattr(args, "viz_python", None) if args is not None else None
    for value in (override, os.environ.get("BPLA_VIZ_PYTHON")):
        if value:
            candidates.append(value)
    if os.name == "nt":
        candidates.append(str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"))
    else:
        candidates.append(str(PROJECT_ROOT / ".venv" / "bin" / "python"))
    candidates.append(sys.executable)
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        path = Path(candidate)
        if path.is_file():
            return str(path)
    return None


def ensure_viz_window(args=None, *, lock_path: Path = LOCK_PATH,
                      log_path: Path = LOG_PATH, script: Path = VIZ_SCRIPT,
                      popen=None, port: int | None = None) -> dict:
    """Reuse a live visualizer window or spawn it detached, in parallel.

    Never raises and never waits for the window: the flight must go on even
    if ursina/display is unavailable.  Returns ``{"status": ...}``.
    """
    port = int(port if port is not None else getattr(args, "viz_port", DEFAULT_VIZ_PORT))
    try:
        existing = _read_lock(lock_path)
        if existing and _pid_alive(int(existing.get("pid", 0))):
            ex_port = int(existing.get("port", port))
            if args is not None:
                try:
                    args.viz_port = ex_port
                except Exception:
                    pass
            return {"status": "reused", "pid": int(existing.get("pid", 0)),
                    "port": ex_port}
        _clear_lock(lock_path)

        python = viz_python(args)
        if not python or not Path(script).is_file():
            return {"status": "failed", "error": "нет Python с ursina или скрипта окна"}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "ab")
        cmd = [python, str(script), "--port", str(port)]
        kwargs: dict[str, Any] = {"cwd": str(PROJECT_ROOT), "stdin": subprocess.DEVNULL,
                                  "stdout": log, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            flags = 0
            for name in ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP"):
                flags |= int(getattr(subprocess, name, 0))
            kwargs["creationflags"] = flags
        else:
            kwargs["start_new_session"] = True
        spawn = popen or subprocess.Popen
        proc = spawn(cmd, **kwargs)
        try:
            log.close()
        except OSError:
            pass
        _write_lock(int(proc.pid), port, lock_path)
        return {"status": "started", "pid": int(proc.pid), "port": port,
                "python": python, "log": str(log_path)}
    except Exception as exc:  # visualization must never block a flight
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def launch_for_flight(args, logger=print) -> dict | None:
    """Called by flight commands; prints one short status line, never raises."""
    if not getattr(args, "viz", False):
        return None
    try:
        result = ensure_viz_window(args)
        status = result.get("status")
        if status == "started":
            logger(f"[viz] окно визуализации запущено (pid {result.get('pid')}, "
                   f"UDP {result.get('port')}, лог {result.get('log')})")
        elif status == "reused":
            logger(f"[viz] окно визуализации уже открыто (pid {result.get('pid')}, "
                   f"UDP {result.get('port')})")
        else:
            logger(f"[viz] окно не запущено ({result.get('error')}) — "
                   "полёт продолжается без визуализации")
        return result
    except Exception as exc:
        try:
            logger(f"[viz] окно не запущено ({type(exc).__name__}: {exc}) — "
                   "полёт продолжается без визуализации")
        except Exception:
            pass
        return {"status": "failed", "error": str(exc)}
