"""On-board helper actions over SSH (camera relay, watchdog, camera servo).

The Pioneer Mini 2 has no RTSP publisher for its cameras out of the box, its
servo daemon lives behind a local unix socket and the heartbeat watchdog must
run on the board.  All three are set up from the laptop over SSH with the key
``~/.ssh/at11_drone`` (installed once via the code-server terminal at
``http://10.42.0.1:9999`` -> terminal -> append the public key to
``~/.ssh/authorized_keys``).

Two airframes answer on the same addresses (``10.42.0.1``), but they have
different SSH host keys, so every role keeps its own ``known_hosts`` file
(``~/.ssh/at11_known_hosts_<role>``).  Every function degrades gracefully:
when SSH is not available the caller gets ``False`` and the operator can
still start the piece by hand.
"""
from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ONBOARD_DIR = PROJECT_ROOT / "onboard"
DEFAULT_KEY = Path.home() / ".ssh" / "at11_drone"
DEFAULT_KNOWN_HOSTS = Path.home() / ".ssh" / "at11_known_hosts"
DEFAULT_USER = "pioneermini"
DEFAULT_HOST = "10.42.0.1"
REMOTE_DIR = "/home/pioneermini"


def _resolve(path: str | Path | None, default: Path) -> Path:
    if path is None:
        return default
    return Path(path).expanduser()


def _ssh_opts(key: str | Path | None, known_hosts: str | Path | None) -> list[str]:
    key_path = _resolve(key, DEFAULT_KEY)
    kh = _resolve(known_hosts, DEFAULT_KNOWN_HOSTS)
    return ["-i", str(key_path), "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={kh}", "-o", "ConnectTimeout=6"]


def run(host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
        key: str | Path | None = None, command: str = "",
        timeout: float = 25.0, known_hosts: str | Path | None = None
        ) -> tuple[int, str, str]:
    """Run one command on the drone; returns (returncode, stdout, stderr)."""
    try:
        cp = subprocess.run(["ssh", *_ssh_opts(key, known_hosts), f"{user}@{host}", command],
                            capture_output=True, text=True, timeout=timeout)
        return cp.returncode, cp.stdout or "", cp.stderr or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 255, "", str(exc)


def copy(host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
         key: str | Path | None = None, local: str | Path = "",
         remote: str = "", timeout: float = 25.0,
         known_hosts: str | Path | None = None) -> bool:
    try:
        cp = subprocess.run(
            ["scp", *_ssh_opts(key, known_hosts), str(local), f"{user}@{host}:{remote}"],
            capture_output=True, text=True, timeout=timeout)
        return cp.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def ssh_ready(host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
              key: str | Path | None = None, known_hosts: str | Path | None = None
              ) -> bool:
    rc, out, _err = run(host, user, key, "echo AT11_SSH_OK", timeout=10,
                        known_hosts=known_hosts)
    return rc == 0 and "AT11_SSH_OK" in out


def rtsp_ready(host: str = DEFAULT_HOST, port: int = 8554,
               stream: str = "maincamera", timeout: float = 3.0) -> bool:
    """True when mediamtx answers DESCRIBE 200 for ``stream``."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as s:
            s.settimeout(timeout)
            request = (f"DESCRIBE rtsp://{host}:{port}/{stream} RTSP/1.0\r\n"
                       f"CSeq: 1\r\nAccept: application/sdp\r\n\r\n")
            s.sendall(request.encode("ascii"))
            head = s.recv(256).decode(errors="replace").splitlines()
            return bool(head) and "200" in head[0]
    except OSError:
        return False


def ensure_stream(host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
                  key: str | Path | None = None, stream: str = "maincamera",
                  bitrate: int = 4_000_000, logger=print,
                  known_hosts: str | Path | None = None) -> bool:
    """Make the onboard camera available as ``rtsp://host:8554/<stream>``."""
    if rtsp_ready(host, stream=stream):
        logger(f"[onboard] поток {stream} уже идёт")
        return True
    if not ssh_ready(host, user, key, known_hosts=known_hosts):
        logger(f"[onboard] SSH {user}@{host} недоступен — поток {stream} "
               "запустите на борту вручную (onboard/start_stream.sh)")
        return False
    local = ONBOARD_DIR / "start_stream.sh"
    remote = f"{REMOTE_DIR}/start_stream.sh"
    if not copy(host, user, key, local, remote, known_hosts=known_hosts):
        logger("[onboard] не удалось скопировать start_stream.sh")
        return False
    camera = "opt" if stream.startswith("opt") else "main"
    rc, out, err = run(host, user, key,
                       f"bash {remote} {camera} {int(bitrate)}", timeout=45,
                       known_hosts=known_hosts)
    logger(f"[onboard] start_stream: {out.strip() or err.strip()}")
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if rtsp_ready(host, stream=stream):
            logger(f"[onboard] поток {stream} поднят")
            return True
        time.sleep(0.5)
    logger(f"[onboard] поток {stream} не появился (rc={rc})")
    return False


def ensure_watchdog(host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
                    key: str | Path | None = None, port: int = 9999,
                    timeout: float = 10.0, logger=print,
                    known_hosts: str | Path | None = None) -> bool:
    """Start ``watchdog.py`` on the board if it is not running."""
    if not ssh_ready(host, user, key, known_hosts=known_hosts):
        logger(f"[onboard] SSH {user}@{host} недоступен — сторож не запущен")
        return False
    local = ONBOARD_DIR / "watchdog.py"
    remote = f"{REMOTE_DIR}/at11_watchdog.py"
    if not copy(host, user, key, local, remote, known_hosts=known_hosts):
        logger("[onboard] не удалось скопировать watchdog.py")
        return False
    launcher_local = ONBOARD_DIR / "start_watchdog.py"
    launcher_remote = f"{REMOTE_DIR}/start_watchdog.py"
    if not copy(host, user, key, launcher_local, launcher_remote,
                known_hosts=known_hosts):
        logger("[onboard] не удалось скопировать start_watchdog.py")
        return False
    # Always restart so the board runs the current watchdog and a previous
    # flight's landed=True latch is cleared.
    rc, out, err = run(
        host, user, key,
        f"python3 {launcher_remote} --port {int(port)} --timeout {float(timeout)}",
        timeout=12, known_hosts=known_hosts)
    if "AT11_WD_UP" in out:
        logger("[onboard] сторож запущен")
        return True
    logger(f"[onboard] сторож не поднялся: {out.strip()} {err.strip()}")
    return False


def set_gimbal(host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
               key: str | Path | None = None, angle: float = -80.0,
               logger=print, known_hosts: str | Path | None = None) -> bool:
    """Move the camera servo to ``angle`` (integer degrees, daemon protocol)."""
    local = ONBOARD_DIR / "set_gimbal.py"
    remote = f"{REMOTE_DIR}/set_gimbal.py"
    if not ssh_ready(host, user, key, known_hosts=known_hosts):
        return False
    if not copy(host, user, key, local, remote, known_hosts=known_hosts):
        return False
    rc, out, err = run(host, user, key,
                       f"python3 {remote} {int(round(angle))} high", timeout=15,
                       known_hosts=known_hosts)
    ok = rc == 0
    logger(f"[onboard] сервокамера {angle:+.0f}°: {(out or err).strip()}")
    return ok


__all__ = ["run", "copy", "ssh_ready", "rtsp_ready", "ensure_stream",
           "ensure_watchdog", "set_gimbal", "DEFAULT_KEY", "DEFAULT_HOST",
           "DEFAULT_USER", "DEFAULT_KNOWN_HOSTS"]
