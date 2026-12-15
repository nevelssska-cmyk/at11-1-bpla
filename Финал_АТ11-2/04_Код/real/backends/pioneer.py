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

import threading
import time
from collections import deque

import numpy as np

from real.types import BackendError, Pose, Snapshot

LINK_TIMEOUT_S = 1.0
TELEMETRY_HZ = 20.0
CAMERA_PORT = 8554

_FLY_STATE = {"on_land": "land", "armed": "armed", "in_sky": "sky"}
_NAV_STATE = {"no_data": "no_data", "cannot": "cannot", "low": "low", "ok": "ok"}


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
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_gen = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._cam_error: str | None = None
        self._telemetry: threading.Thread | None = None
        self._camera_thread: threading.Thread | None = None
        self._snap = Snapshot(None, "unknown", "unknown", 0.0, False, "не подключено")
        self._last_ok = 0.0
        self._last_pose: Pose | None = None
        self._gimbal_ok: bool | None = None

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
            self._sdk = Pioneer(tcp=self.tcp, wait_callback=True,
                                safety_command=True, logger=False)
        except Exception as exc:  # pragma: no cover - hardware only
            raise BackendError(f"не удалось подключиться к {self.tcp}: {exc}") from exc

        self._last_ok = time.monotonic()
        self._telemetry = threading.Thread(target=self._telemetry_loop,
                                           name="pioneer-telemetry", daemon=True)
        self._telemetry.start()

        if self.want_camera:
            try:
                from pioneer_sdk2 import Camera
                self._camera = Camera(camera_ip=self.camera_ip)
                self._camera_thread = threading.Thread(
                    target=self._camera_loop, name="pioneer-camera", daemon=True)
                self._camera_thread.start()
            except Exception as exc:  # pragma: no cover - hardware only
                self._camera = None
                self._cam_error = f"камера недоступна: {exc}"
                self.logger(f"[pioneer] {self._cam_error}")

    def close(self) -> None:
        self._stop.set()
        for thread in (self._telemetry, self._camera_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                pass
        if self._sdk is not None:
            try:
                self._sdk.close_connection()
            except Exception:
                pass
        self._sdk = None
        self._camera = None
        self._snap = Snapshot(None, "unknown", "unknown", 0.0, False, "закрыто")

    def describe(self) -> dict:
        fps = 0.0
        with self._frame_lock:
            times = list(self._frame_times)
        if len(times) >= 2:
            span = times[-1] - times[0]
            fps = (len(times) - 1) / span if span > 0 else 0.0
        info = {
            "backend": "pioneer",
            "tcp": self.tcp,
            "camera_ip": self.camera_ip,
            "camera": self._camera is not None,
            "camera_fps": round(fps, 1),
            "camera_error": self._cam_error,
            "gimbal_ok": self._gimbal_ok,
        }
        try:  # pragma: no cover - hardware only
            import pioneer_sdk2
            info["sdk_version"] = getattr(pioneer_sdk2, "__version__", "unknown")
        except Exception:
            info["sdk_version"] = "unknown"
        return info

    # -- flight -----------------------------------------------------------
    def arm(self) -> bool:
        return bool(self._call("arm"))

    def takeoff(self) -> bool:
        return bool(self._call("takeoff"))

    def land(self) -> bool:
        return bool(self._call("land"))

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

    def set_led(self, on: bool) -> None:
        # ``led_control`` takes 0..1 floats; 255 addresses every LED.
        r, g, b = (1.0, 0.75, 0.08) if on else (0.15, 0.02, 0.02)
        if self._sdk is None:
            return
        try:
            with self._lock:
                self._sdk.led_control(255, r, g, b)
        except Exception as exc:  # pragma: no cover - hardware only
            self.logger(f"[pioneer] LED: {exc}")

    def set_gimbal(self, pitch_deg: float) -> bool:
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
                        return True
                    except Exception:
                        continue
        if callable(self._gimbal_hook):
            try:
                ok = bool(self._gimbal_hook(float(pitch_deg)))
                self._gimbal_ok = ok
                return ok
            except Exception as exc:  # pragma: no cover - hardware only
                self.logger(f"[pioneer] сервокамера: {exc}")
        self._gimbal_ok = False
        return False

    # -- sensing ----------------------------------------------------------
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
        if self._camera is None:
            return None
        with self._frame_lock:
            start = self._frame_gen
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._frame_lock:
                if self._frame_gen > start and self._frame is not None:
                    return self._frame.copy()
            time.sleep(0.01)
        with self._frame_lock:
            return None if self._frame is None else self._frame.copy()

    # ------------------------------------------------------------------ #
    def _call(self, name: str) -> bool:
        if self._sdk is None:
            return False
        try:
            with self._lock:
                return bool(getattr(self._sdk, name)())
        except Exception as exc:  # pragma: no cover - hardware only
            self.logger(f"[pioneer] {name}: {exc}")
            return False

    def _telemetry_loop(self) -> None:  # pragma: no cover - hardware only
        period = 1.0 / TELEMETRY_HZ
        error = None
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                with self._lock:
                    pos = self._sdk.get_local_position_lps()
                    yaw = self._sdk.get_local_yaw_lps()
                    alt = self._sdk.get_altitude()
                    state = self._sdk.get_fly_state()
                    nav = self._sdk.get_nav_status_lps()
                now = time.monotonic()
                fly = _FLY_STATE.get(_enum_name(state), "unknown")
                nav_status = _NAV_STATE.get(_enum_name(nav), "unknown")
                pose = None
                if pos is not None and yaw is not None:
                    pose = Pose(float(pos[0]), float(pos[1]), float(yaw),
                                float(alt if alt is not None else pos[2]), now)
                    self._last_pose = pose
                elif self._last_pose is not None:
                    pose = self._last_pose
                self._last_ok = now
                error = None
                self._snap = Snapshot(pose, fly, nav_status, 0.0, True, None)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self._snap = Snapshot(self._last_pose, self._snap.fly_state,
                                      self._snap.nav_status,
                                      time.monotonic() - (self._last_pose.t if self._last_pose else started),
                                      False, error)
            time.sleep(max(0.0, period - (time.monotonic() - started)))

    def _camera_loop(self) -> None:  # pragma: no cover - hardware only
        while not self._stop.is_set():
            try:
                frame = self._camera.get_cv_frame(timeout=1.0)
                if frame is None:
                    continue
                now = time.monotonic()
                with self._frame_lock:
                    self._frame = frame
                    self._frame_gen += 1
                    self._frame_times.append(now)
                self._cam_error = None
            except Exception as exc:
                self._cam_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.2)
