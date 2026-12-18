"""Geoscan Pioneer backend (``pioneer_sdk2``).

The SDK is imported lazily so the rest of the project keeps working on a
machine where it is not installed.  Two background threads do all SDK reads:

* telemetry at 20 Hz, so the mission loop never blocks on a network read and
  the age of the navigation fix is explicit;
* camera frames at the stream rate, so a capture is a buffer read instead of a
  network round trip in the middle of a mission step.

``rtl()`` is deliberately not wrapped: the safety policy never returns home
blindly, and an unused method is an invitation.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from real.types import BackendError, Pose, Snapshot

LINK_TIMEOUT_S = 2.5
TELEMETRY_HZ = 20.0
RC_HZ = 30.0
CAMERA_PORT = 8554
CAMERA_PROC = Path(__file__).resolve().parent.parent / "camera_proc.py"
FRAME_HEADER = struct.Struct("<IIQ")
AIRBORNE_Z_M = 0.12          # local z above which the drone counts as airborne

_FLY_STATE = {"on_land": "land", "armed": "armed", "in_sky": "sky"}
_NAV_STATE = {"no_data": "no_data", "cannot": "cannot", "low": "low", "ok": "ok"}

# Pioneer (pioneer_sdk2 0.15.1) UavMonitor.mode values used by the SDK itself.
_MODE_ARM = 10
_MODE_TAKEOFF = 12
_MODE_LAND = 23
_MODE_DISARM = 2


def camera_address(tcp: str, camera_ip: str | None = None) -> str:
    """Return the RTSP ``host:port`` that belongs to the autopilot at ``tcp``.

    Over Wi-Fi and over the USB link the drone has two different addresses
    (``10.42.0.1`` and ``10.42.1.1``), while the stream always sits on port
    8554 of the same host.  Deriving it from ``--tcp`` keeps the camera on the
    same transport the operator selected; ``camera_ip`` is an escape hatch.
    """
    if camera_ip:
        return str(camera_ip)
    host = str(tcp).rsplit(":", 1)[0] if ":" in str(tcp) else str(tcp)
    return f"{host}:{CAMERA_PORT}"


def _enum_name(value) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name.lower()
    text = str(value).strip().lower()
    return text.rsplit(".", 1)[-1] if text else "unknown"


class PioneerBackend:
    name = "pioneer"

    def __init__(self, tcp: str = "10.42.0.1:20556", camera: bool = True,
                 camera_ip: str | None = None,
                 logger=print, gimbal_hook=None, **_: object):
        self.tcp = tcp
        self.camera_ip = camera_address(tcp, camera_ip)
        self.want_camera = bool(camera)
        self.logger = logger
        self._gimbal_hook = gimbal_hook
        self._sdk = None
        self._camera = None
        self._cam_proc: subprocess.Popen | None = None
        self._cam_dir: Path | None = None
        self._camera_fps = 0.0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_gen = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._cam_error: str | None = None
        self._telemetry: threading.Thread | None = None
        self._camera_thread: threading.Thread | None = None
        self._rc_thread: threading.Thread | None = None
        self._rc_stop = threading.Event()
        self._rc_ok = 0
        self._snap = Snapshot(None, "unknown", "unknown", 0.0, False, "не подключено")
        self._last_ok = 0.0
        self._last_pose: Pose | None = None
        self._battery: dict | None = None
        self._gimbal_ok: bool | None = None
        self._last_gimbal_deg: float | None = None
        self._gimbal_apply_lock = threading.Lock()
        self._gimbal_event = threading.Event()
        self._gimbal_thread: threading.Thread | None = None
        self._last_rc_servo = None
        self._was_sky = False
        self._flight_params_dirty = False
        self._saw_airborne = False
        self._diag = deque(maxlen=300)
        self._diag_stats = {
            "ticks": 0, "errors": 0, "pos_none": 0, "yaw_none": 0,
            "nav_none": 0, "nav_unknown": 0, "nav_bad": 0,
            "max_tick_ms": 0.0, "max_lock_wait_ms": 0.0,
            "max_pose_age_ms": 0.0, "max_gap_ms": 0.0,
        }
        self._diag_prev: float | None = None

    # ------------------------------------------------------------------ #
    def connect(self) -> None:
        if self._sdk is not None:
            return
        try:
            from pioneer_sdk2 import Pioneer
        except ImportError as exc:  # pragma: no cover - hardware only
            raise BackendError(
                "не установлен pioneer_sdk2. На ноутбуке: "
                "pip install pioneer-sdk2 (Python 3.12), на борту он уже есть."
            ) from exc
        try:
            # wait_callback=False: the SDK's arm() would loop forever on its
            # own callback event in that mode, and takeoff()/land() wait for
            # events WITHOUT a timeout in wait_callback=True mode (a missed
            # event hangs the whole process).  We send the same UavMonitor
            # mode values ourselves and verify every state change by polling
            # telemetry with our own deadlines (see _write_mode, arm/takeoff/
            # land below, and RealDrone/runner timeouts).
            self._sdk = Pioneer(tcp=self.tcp, wait_callback=False,
                                safety_command=False, logger=False)
        except Exception as exc:  # pragma: no cover - hardware only
            raise BackendError(f"не удалось подключиться к {self.tcp}: {exc}") from exc

        self._last_ok = time.monotonic()
        self._telemetry = threading.Thread(target=self._telemetry_loop,
                                           name="pioneer-telemetry", daemon=True)
        self._telemetry.start()
        self._gimbal_thread = threading.Thread(target=self._gimbal_worker,
                                               name="pioneer-gimbal", daemon=True)
        self._gimbal_thread.start()

        if self.want_camera:
            try:
                # Decode RTSP in a child process: get_cv_frame() sometimes holds
                # the GIL for 200-300 ms, which in-process delayed telemetry
                # past the 300 ms freshness bound and caused false landings.
                self._cam_dir = Path(tempfile.mkdtemp(prefix="at11_cam_"))
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._cam_proc = subprocess.Popen(
                    [sys.executable, "-I", "-u", str(CAMERA_PROC),
                     self.camera_ip, str(self._cam_dir)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, creationflags=flags)
                self._camera = True
                self._camera_thread = threading.Thread(
                    target=self._camera_loop, name="pioneer-camera", daemon=True)
                self._camera_thread.start()
            except Exception as exc:  # pragma: no cover - hardware only
                if self._cam_dir is not None:
                    shutil.rmtree(self._cam_dir, ignore_errors=True)
                    self._cam_dir = None
                self._camera = None
                self._cam_error = f"камера недоступна: {exc}"
                self.logger(f"[pioneer] {self._cam_error}")

    def close(self) -> None:
        # Safety: never abandon an airborne aircraft when the session closes.
        try:
            if self._sdk is not None and self._flight_params_dirty:
                snap = self.snapshot()
                z = None if snap.pose is None else snap.pose.alt_m
                if snap.fly_state == "sky" or (z is not None and z > AIRBORNE_Z_M):
                    self._write_mode(_MODE_LAND)
                    deadline = time.monotonic() + 20.0
                    while time.monotonic() < deadline:
                        time.sleep(0.2)
                        snap = self.snapshot()
                        z = None if snap.pose is None else snap.pose.alt_m
                        if z is not None and z < AIRBORNE_Z_M * 0.7:
                            break
                    self._write_mode(_MODE_DISARM)
        except Exception:
            pass
        self._stop.set()
        self._gimbal_event.set()
        for thread in (self._telemetry, self._camera_thread, self._gimbal_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        self._stop_rc_stream()
        if self._sdk is not None:
            snap = self._snap
            z = None if snap.pose is None else snap.pose.alt_m
            if z is None or z < AIRBORNE_Z_M:
                self._write_mode(_MODE_DISARM)      # stop idle motors on ground
        self._restore_flight_params()
        if self._camera is not None:
            proc = self._cam_proc
            self._cam_proc = None
            if proc is not None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            if self._cam_dir is not None:
                shutil.rmtree(self._cam_dir, ignore_errors=True)
        if self._sdk is not None:
            try:
                self._sdk.close_connection()
            except Exception:
                pass
        self._sdk = None
        self._camera = None
        self._cam_dir = None
        self._snap = Snapshot(None, "unknown", "unknown", 0.0, False, "закрыто")

    def describe(self) -> dict:
        info = {
            "backend": "pioneer",
            "tcp": self.tcp,
            "camera_ip": self.camera_ip,
            "camera": self._camera is not None,
            "camera_fps": round(float(self._camera_fps), 1),
            "camera_error": self._cam_error,
            "gimbal_ok": self._gimbal_ok,
            "battery": self.battery(),
            "telemetry_diag": {
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in self._diag_stats.items()},
                "samples": list(self._diag),
            },
        }
        try:  # pragma: no cover - hardware only
            import pioneer_sdk2
            info["sdk_version"] = getattr(pioneer_sdk2, "__version__", "unknown")
        except Exception:
            info["sdk_version"] = "unknown"
        return info

    # -- flight -----------------------------------------------------------
    # Why the virtual RC stream exists (verified on the Pioneer Mini 2):
    # `arm` (mode 10) can start the engines with Copter_flyWithoutRc=1, but a
    # takeoff request (mode 12) is then acknowledged in UavMonitor.mode and
    # ignored: the motors stay at idle and the aircraft never climbs.  The
    # autopilot only executes takeoff/flight in MISSION mode, which it takes
    # from the RC input.  The SDK-documented virtual transmitter is
    # SensorMux_rc=2 + a continuous send_rc_channels() stream with the
    # PROGRAMM switch pair (channel_5=0.0, channel_7=1.0 -> rcMode=0,
    # rcSubMode=2) while Copter_flyWithoutRc stays at its factory 0.  Then
    # mode 10, mode 12, go_to_local_point and mode 23 all work.
    def _write_mode(self, value: int) -> bool:
        """Send one UavMonitor.mode command (same field the SDK writes).

        Never waits for an SDK callback event: those waits have no timeout
        for takeoff/land and hang forever if an event is missed.  Callers
        poll ``snapshot()`` with their own deadlines.
        """
        if self._sdk is None:
            return False
        for _ in range(3):
            try:
                with self._lock:
                    self._sdk.messenger.hub["UavMonitor"]["mode"].write(int(value))
                return True
            except Exception as exc:  # pragma: no cover - hardware only
                last = exc
                time.sleep(0.1)
        self.logger(f"[pioneer] mode {value}: {last}")
        return False

    def _safe_field(self, comp: str, name: str):
        try:
            value = self._sdk.messenger.hub[comp][name].read()
            return None if value is None else value[0]
        except Exception:
            return None

    def _safe_rpm(self):
        try:
            return self._sdk.get_motors_rpm()
        except Exception:
            return None

    def _set_param(self, name: str, value: float) -> bool:
        for _ in range(3):
            try:
                with self._lock:
                    self._sdk.messenger.hub.setParam(name=name, value=float(value))
                return True
            except Exception:
                time.sleep(0.1)
        self.logger(f"[pioneer] параметр {name}={value} не установлен")
        return False

    def _rc_loop(self) -> None:  # pragma: no cover - hardware only
        while not self._rc_stop.is_set():
            try:
                with self._lock:
                    ok = self._sdk.send_rc_channels(
                        0.0, 0.0, 0.0, 0.0, channel_5=0.0, channel_6=0.0,
                        channel_7=1.0, channel_8=0.0)
                if ok:
                    self._rc_ok += 1
            except Exception:
                pass
            self._rc_stop.wait(1.0 / RC_HZ)

    def _start_rc_stream(self) -> None:
        if self._rc_thread is not None and self._rc_thread.is_alive():
            return
        self._rc_stop.clear()
        self._rc_ok = 0
        self._rc_thread = threading.Thread(target=self._rc_loop,
                                           name="pioneer-rc", daemon=True)
        self._rc_thread.start()

    def _stop_rc_stream(self) -> None:
        self._rc_stop.set()
        thread = self._rc_thread
        if (thread is not None and thread.is_alive()
                and thread is not threading.current_thread()):
            thread.join(timeout=1.5)
        self._rc_thread = None

    def _begin_flight_params(self) -> bool:
        ok = True
        for name, value in (("Copter_flyWithoutRc", 0.0),
                            ("SensorMux_rc", 2.0),
                            ("Copter_man_rcMode0", 1.0),
                            ("Copter_man_rcMode1", 2.0),
                            ("Copter_man_rcMode2", 4.0)):
            ok = self._set_param(name, value) and ok
        self._flight_params_dirty = True
        self._start_rc_stream()
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and self._rc_ok < 8:
            time.sleep(0.03)
        time.sleep(0.3)              # let the autopilot latch mux + switches
        return ok and self._rc_ok >= 1

    def _restore_flight_params(self, *, join_rc: bool = False) -> None:
        self._rc_stop.set()
        if join_rc:
            self._stop_rc_stream()
        if not self._flight_params_dirty or self._sdk is None:
            return
        try:
            with self._lock:
                hub = self._sdk.messenger.hub
                hub.setParam(name="SensorMux_rc", value=0.0)
                hub.setParam(name="Copter_flyWithoutRc", value=0.0)
            self._flight_params_dirty = False
            self.logger("[pioneer] полётные параметры возвращены (SensorMux_rc=0, Copter_flyWithoutRc=0)")
        except Exception as exc:  # pragma: no cover - hardware only
            self.logger(f"[pioneer] вернуть полётные параметры: {exc}")

    def _request_gimbal_reapply(self) -> None:
        if self._last_gimbal_deg is not None:
            self._gimbal_event.set()

    def _gimbal_worker(self) -> None:  # pragma: no cover - hardware only
        while not self._stop.is_set():
            self._gimbal_event.wait(0.2)
            if self._stop.is_set():
                break
            if not self._gimbal_event.is_set():
                continue
            self._gimbal_event.clear()
            time.sleep(0.12)           # let the autopilot's RC field settle
            angle = self._last_gimbal_deg
            if angle is None or self._sdk is None:
                continue
            try:
                self.set_gimbal(angle)
            except Exception:
                pass

    def arm(self) -> bool:
        """Start the engines and confirm that the autopilot is ARMED."""
        if self._sdk is None:
            return False
        ori = self.orientation()
        if isinstance(ori, dict) and ori.get("roll") is not None:
            if abs(float(ori.get("roll", 0.0))) > 55.0 or abs(float(ori.get("pitch", 0.0))) > 55.0:
                self.logger(
                    f"[pioneer] arm отклонён: борт перевёрнут/на боку "
                    f"(roll={float(ori.get('roll', 0)):+.1f}°, pitch={float(ori.get('pitch', 0)):+.1f}°)")
                return False
        self._saw_airborne = False
        self._was_sky = False
        if not self._begin_flight_params():
            self.logger("[pioneer] RC-поток не запустился — arm отменён")
            self._restore_flight_params(join_rc=True)
            return False
        if not self._write_mode(_MODE_ARM):
            self._restore_flight_params(join_rc=True)
            return False
        deadline = time.monotonic() + 5.0
        armed = False
        while time.monotonic() < deadline:
            with self._lock:
                mode = self._safe_field("UavMonitor", "mode")
                rpm = self._safe_rpm()
            if (mode == _MODE_ARM and isinstance(rpm, (list, tuple))
                    and any(isinstance(x, (int, float)) and x > 500 for x in rpm)):
                armed = True
                break
            time.sleep(0.05)
        if not armed:
            self.logger("[pioneer] arm не подтверждён автопилотом")
            return False
        # The on-board servo-rc-trigger service moves the camera whenever the
        # virtual RC link changes SmartBoard.rcServo (it forces 0 / -80 deg,
        # overriding the +30 survey tilt).  Re-apply the angle the preflight
        # asked for now that the RC stream is up and the trigger has fired;
        # the channel is constant for the rest of the flight, so it stays.
        if self._last_gimbal_deg is not None:
            self.set_gimbal(self._last_gimbal_deg)
        return True

    def takeoff(self) -> bool:
        if self._sdk is None:
            return False
        time.sleep(0.3)             # let the armed engines settle
        ok = self._write_mode(_MODE_TAKEOFF)
        if ok:
            # takeoff is the other moment the autopilot may change rcServo;
            # the worker re-applies the survey tilt a moment after this.
            self._request_gimbal_reapply()
        return ok

    def land(self) -> bool:
        return self._write_mode(_MODE_LAND)

    def fly_to(self, x: float, y: float, z: float, speed: float,
               yaw: float | None = None, time_s: int | None = None) -> None:
        if self._sdk is None:
            return
        try:
            with self._lock:
                self._sdk.go_to_local_point(
                    x=float(x), y=float(y), z=float(z), yaw=yaw,
                    time=int(time_s) if time_s is not None else 0)
        except Exception as exc:  # pragma: no cover - hardware only
            # A lost Wi-Fi link must not crash the mission loop: the on-board
            # watchdog is the layer that still has a connection.
            self.logger(f"[pioneer] go_to_local_point: {exc}")

    def stop(self) -> None:
        # The SDK2 has no "stop" primitive; a zero-length move to the current
        # point is the documented way to hold position.
        snap = self._snap
        if snap.pose is not None:
            self.fly_to(snap.pose.x, snap.pose.y, snap.pose.alt_m, 0.05, time_s=1)

    def hold(self, z: float) -> None:
        snap = self._snap
        if snap.pose is not None:
            self.fly_to(snap.pose.x, snap.pose.y, z, 0.05, time_s=1)

    def _write_led(self, r: float, g: float, b: float) -> None:
        # ``led_control`` takes 0..1 floats; 255 addresses every LED.
        if self._sdk is None:
            return
        try:
            with self._lock:
                self._sdk.led_control(255, r, g, b)
        except Exception as exc:  # pragma: no cover - hardware only
            self.logger(f"[pioneer] LED: {exc}")

    def set_led(self, on: bool) -> None:
        """System/status LED (preflight and standby) — colours unchanged."""
        self._write_led(*((1.0, 0.75, 0.08) if on else (0.15, 0.02, 0.02)))

    def set_mission_led(self, on: bool) -> None:
        """Mission execution LED: pure red for the operation, then system off."""
        self._write_led(*((1.0, 0.0, 0.0) if on else (0.15, 0.02, 0.02)))

    def set_gimbal(self, pitch_deg: float) -> bool:
        with self._gimbal_apply_lock:
            return self._apply_gimbal(pitch_deg)

    def _apply_gimbal(self, pitch_deg: float) -> bool:
        """Move the camera servo.

        The servo daemon listens on a unix socket on the board only, so a
        laptop reaches it through ``gimbal_hook`` (SSH, see ``real.remote``).
        The SDK attributes are tried first for boards that expose one.
        """
        if self._sdk is not None:
            candidates = ("set_gimbal_angle", "set_camera_angle",
                          "set_servo_angle", "set_servo_camera_angle")
            for attr in candidates:
                fn = getattr(self._sdk, attr, None)
                if callable(fn):
                    try:
                        with self._lock:
                            fn(float(pitch_deg))
                        self._gimbal_ok = True
                        self._last_gimbal_deg = float(pitch_deg)
                        return True
                    except Exception:
                        continue
        if callable(self._gimbal_hook):
            try:
                ok = bool(self._gimbal_hook(float(pitch_deg)))
                self._gimbal_ok = ok
                if ok:
                    self._last_gimbal_deg = float(pitch_deg)
                return ok
            except Exception as exc:  # pragma: no cover - hardware only
                self.logger(f"[pioneer] сервокамера: {exc}")
        self._gimbal_ok = False
        return False

    # -- sensing ----------------------------------------------------------
    def boot_count(self) -> int | None:
        """Autopilot boot counter (changes on every power cycle)."""
        if self._sdk is None:
            return None
        try:
            with self._lock:
                value = self._sdk.messenger.hub["UavMonitor"]["bootCount"].read()
            return int(value[0]) if value else None
        except Exception:
            return None

    def battery(self) -> dict | None:
        """Latest cached battery voltage and temperature (SDK units)."""
        batt = self._battery
        if not batt or batt.get("voltage_v") is None:
            return None
        out = dict(batt)
        out["age_s"] = round(max(0.0, time.monotonic() - float(batt.get("t", 0.0))), 2)
        out.pop("t", None)
        return out

    def orientation(self) -> dict | None:
        """Autopilot attitude estimate in degrees (for diagnostics)."""
        if self._sdk is None:
            return None
        try:
            with self._lock:
                ori = self._sdk.get_orientation()
            if ori is None:
                return None
            return {"roll": round(float(ori[0]), 2),
                    "pitch": round(float(ori[1]), 2),
                    "yaw": round(float(ori[2]), 2)}
        except Exception:
            return None

    def snapshot(self) -> Snapshot:
        snap = self._snap
        now = time.monotonic()
        link_age = now - self._last_ok
        pose_age = now - snap.pose.t if snap.pose is not None else link_age
        return Snapshot(pose=snap.pose, fly_state=snap.fly_state,
                        nav_status=snap.nav_status,
                        age_s=max(0.0, pose_age),
                        ok=link_age <= LINK_TIMEOUT_S, error=snap.error)

    def grab_frame(self, timeout: float = 2.0) -> np.ndarray | None:
        if self._cam_dir is None:
            return None
        latest = self._cam_dir / "latest.bin"
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            try:
                age = time.time() - latest.stat().st_mtime
                if age <= max(1.0, float(timeout)):
                    raw = latest.read_bytes()
                    if len(raw) > FRAME_HEADER.size:
                        w, h, _seq = FRAME_HEADER.unpack_from(raw, 0)
                        need = int(w) * int(h) * 3
                        if w > 0 and h > 0 and len(raw) == FRAME_HEADER.size + need:
                            frame = np.frombuffer(
                                raw, dtype=np.uint8, offset=FRAME_HEADER.size,
                                count=need).reshape(int(h), int(w), 3).copy()
                            with self._frame_lock:
                                self._frame = frame
                                self._frame_gen += 1
                            return frame
            except OSError:
                pass
            if self._cam_proc is not None and self._cam_proc.poll() is not None:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        return None

    # ------------------------------------------------------------------ #
    def _telemetry_loop(self) -> None:  # pragma: no cover - hardware only
        period = 1.0 / TELEMETRY_HZ
        error = None
        while not self._stop.is_set():
            started = time.monotonic()
            lock_wait = 0.0
            sample = {"t": round(time.time(), 3), "ok": True}
            try:
                lock_at = time.monotonic()
                read_battery = (self._diag_stats["ticks"] % 10 == 0)
                battery_raw = None
                with self._lock:
                    lock_wait = time.monotonic() - lock_at
                    t0 = time.monotonic()
                    pos = self._sdk.get_local_position_lps()
                    pos_ms = (time.monotonic() - t0) * 1000.0
                    t0 = time.monotonic()
                    yaw = self._sdk.get_local_yaw_lps()
                    yaw_ms = (time.monotonic() - t0) * 1000.0
                    t0 = time.monotonic()
                    state = self._sdk.get_fly_state()
                    state_ms = (time.monotonic() - t0) * 1000.0
                    t0 = time.monotonic()
                    nav = self._sdk.get_nav_status_lps()
                    nav_ms = (time.monotonic() - t0) * 1000.0
                    t0 = time.monotonic()
                    rc_servo = self._safe_field("SmartBoard", "rcServo")
                    rc_ms = (time.monotonic() - t0) * 1000.0
                    if read_battery:
                        try:
                            battery_raw = self._sdk.get_battery_status()
                        except Exception:
                            battery_raw = None
                if rc_servo != self._last_rc_servo:
                    self._last_rc_servo = rc_servo
                    if self._flight_params_dirty:
                        # servo-rc-trigger.service moves the servo on every
                        # rcServo change (its own two angles); take the camera
                        # back to the survey tilt the preflight requested.
                        self._request_gimbal_reapply()
                now = time.monotonic()
                if battery_raw is not None:
                    try:
                        self._battery = {
                            "voltage_v": (None if battery_raw[0] is None
                                          else float(battery_raw[0])),
                            "temperature_c": (None if len(battery_raw) < 2
                                              or battery_raw[1] is None
                                              else float(battery_raw[1])),
                            "t": now,
                        }
                    except Exception:
                        pass
                fly = _FLY_STATE.get(_enum_name(state), "unknown")
                nav_raw = _enum_name(nav)
                nav_status = _NAV_STATE.get(nav_raw, "unknown")
                if nav_status == "unknown" and self._snap.nav_status in {"ok", "low"}:
                    # One failed/empty field read during a transport stall is
                    # not a navigation failure; keep the last valid status.
                    nav_status = self._snap.nav_status
                z = float(pos[2]) if pos is not None else None
                stats = self._diag_stats
                stats["ticks"] += 1
                if pos is None:
                    stats["pos_none"] += 1
                if yaw is None:
                    stats["yaw_none"] += 1
                if nav is None:
                    stats["nav_none"] += 1
                if nav_status == "unknown":
                    stats["nav_unknown"] += 1
                if nav_status in {"cannot", "no_data", "unknown"}:
                    stats["nav_bad"] += 1
                if self._diag_prev is not None:
                    gap = now - self._diag_prev
                    if gap > stats["max_gap_ms"] / 1000.0:
                        stats["max_gap_ms"] = gap * 1000.0
                self._diag_prev = now
                if lock_wait * 1000.0 > stats["max_lock_wait_ms"]:
                    stats["max_lock_wait_ms"] = lock_wait * 1000.0
                # The SDK's fly state is event-driven and can stay stale if a
                # callback event is missed; the local z is the same coordinate
                # the SDK's go_to_local_point flies to, so it is the honest
                # altitude and a cross-check for "airborne".  Never call the
                # blocking get_altitude() fallback here: a missing local pose
                # must be detected as stale, not stall telemetry for 2 s.
                alt = z if z is not None else (
                    self._last_pose.alt_m if self._last_pose is not None else 0.0)
                if z is not None:
                    if fly in {"land", "armed"} and z > AIRBORNE_Z_M:
                        fly = "sky"
                    elif fly == "sky" and z < AIRBORNE_Z_M * 0.7:
                        fly = "land"
                if z is not None and z > AIRBORNE_Z_M:
                    self._saw_airborne = True
                if fly == "sky":
                    if not self._was_sky and self._flight_params_dirty:
                        self._was_sky = True
                        self._request_gimbal_reapply()
                pose = None
                if pos is not None and yaw is not None:
                    pose = Pose(float(pos[0]), float(pos[1]), float(yaw), float(alt), now)
                    self._last_pose = pose
                elif self._last_pose is not None:
                    pose = self._last_pose
                self._last_ok = now
                error = None
                self._snap = Snapshot(pose, fly, nav_status, 0.0, True, None)
                sample.update({
                    "fly": fly, "nav": nav_status, "nav_raw": nav_raw,
                    "alt": None if z is None else round(z, 3),
                    "x": None if pos is None else round(float(pos[0]), 3),
                    "y": None if pos is None else round(float(pos[1]), 3),
                    "yaw": None if yaw is None else round(float(yaw), 1),
                    "age_ms": round((now - (pose.t if pose is not None else now)) * 1000.0, 1),
                    "lock_wait_ms": round(lock_wait * 1000.0, 1),
                    "tick_ms": round((now - started) * 1000.0, 1),
                    "pos_ms": round(pos_ms, 1), "yaw_ms": round(yaw_ms, 1),
                    "state_ms": round(state_ms, 1), "nav_ms": round(nav_ms, 1),
                    "rc_ms": round(rc_ms, 1),
                })
                # After a real flight, on touchdown: disarm (mode 23 on the
                # ground keeps idle motors spinning), stop the RC stream and
                # restore SensorMux_rc=0 / Copter_flyWithoutRc=0.  Doing this
                # while airborne would cut the virtual transmitter link.
                if (self._flight_params_dirty and self._saw_airborne
                        and fly == "land"
                        and (z is None or z < AIRBORNE_Z_M * 0.7)):
                    self._write_mode(_MODE_DISARM)
                    self._restore_flight_params()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self._diag_stats["errors"] += 1
                self._snap = Snapshot(self._last_pose, self._snap.fly_state,
                                      self._snap.nav_status,
                                      time.monotonic() - (self._last_pose.t if self._last_pose else started),
                                      False, error)
                sample.update({"ok": False, "error": error})
            tick = time.monotonic()
            sample["loop_ms"] = round((tick - started) * 1000.0, 1)
            if sample["loop_ms"] > self._diag_stats["max_tick_ms"]:
                self._diag_stats["max_tick_ms"] = sample["loop_ms"]
            if self._last_pose is not None:
                age_ms = (tick - self._last_pose.t) * 1000.0
                if age_ms > self._diag_stats["max_pose_age_ms"]:
                    self._diag_stats["max_pose_age_ms"] = age_ms
            self._diag.append(sample)
            time.sleep(max(0.0, period - (time.monotonic() - started)))

    def _camera_loop(self) -> None:  # pragma: no cover - hardware only
        # The child process owns RTSP decoding; this thread only watches its
        # status file so describe() can report fps and camera errors.
        while not self._stop.is_set():
            if self._cam_dir is not None:
                try:
                    data = json.loads((self._cam_dir / "status.json").read_text(
                        encoding="utf-8"))
                    self._camera_fps = float(data.get("fps") or 0.0)
                    if data.get("error"):
                        self._cam_error = str(data["error"])
                    elif data.get("ok"):
                        self._cam_error = None
                except (OSError, ValueError):
                    pass
            proc = self._cam_proc
            if proc is not None and proc.poll() is not None:
                rc = proc.returncode
                if not self._cam_error:
                    self._cam_error = f"процесс камеры завершился (код {rc})"
                self._camera_fps = 0.0
                break
            self._stop.wait(0.2)
