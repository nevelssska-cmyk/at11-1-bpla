"""Wi-Fi link control for the one-laptop, two-airframe demo.

Both airframes expose their own access point.  With one Wi-Fi adapter the
laptop can be associated with only one of them at a time, so the runner
switches the association between phases by SSID (``netsh wlan connect``) and
checks the BSSID: a wrong access point (the other drone) is refused before
arming, and a BSSID change during a flight counts as a lost link.
"""
from __future__ import annotations

import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WifiStatus:
    state: str = "unknown"
    ssid: str = ""
    bssid: str = ""
    signal: str = ""

    @property
    def connected(self) -> bool:
        return self.state in {"connected", "подключено"} and bool(self.ssid)


def _decode(raw: bytes) -> str:
    for enc in ("utf-8", "cp866", "cp1251", "mbcs"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def parse_interfaces(text: str) -> WifiStatus:
    """Parse ``netsh wlan show interfaces`` output (Russian or English UI)."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if not key or not value:
            continue
        if key in ("state", "состояние"):
            state = value.lower()
            if state.startswith("подключ"):
                state = "connected"
            elif state.startswith("отключ"):
                state = "disconnected"
            fields.setdefault("state", state)
        elif key == "ssid":
            fields.setdefault("ssid", value)
        elif key in ("ap bssid", "bssid", "ид bssid"):
            fields.setdefault("bssid", value.lower())
        elif key in ("signal", "сигнал"):
            fields.setdefault("signal", value)
    return WifiStatus(state=fields.get("state", "unknown"),
                      ssid=fields.get("ssid", ""),
                      bssid=fields.get("bssid", ""),
                      signal=fields.get("signal", ""))


def wifi_status() -> WifiStatus:
    try:
        cp = subprocess.run(["netsh", "wlan", "show", "interfaces"],
                            capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return WifiStatus()
    return parse_interfaces(_decode(cp.stdout or b""))


def tcp_open(host: str, port: int = 20556, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def disconnect() -> None:
    try:
        subprocess.run(["netsh", "wlan", "disconnect"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _profile_xml(ssid: str, password: str) -> str:
    from xml.sax.saxutils import escape

    name = escape(ssid)
    key = escape(password)
    hex_ssid = ssid.encode("utf-8").hex()
    return f"""<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
  <name>{name}</name>
  <SSIDConfig><SSID><name>{name}</name><hex>{hex_ssid}</hex></SSID></SSIDConfig>
  <connectionType>ESS</connectionType>
  <connectionMode>manual</connectionMode>
  <MSM><security>
    <authEncryption><authentication>WPA2PSK</authentication><encryption>AES</encryption><useOneX>false</useOneX></authEncryption>
    <sharedKey><keyType>passPhrase</keyType><protected>false</protected><keyMaterial>{key}</keyMaterial></sharedKey>
  </security></MSM>
</WLANProfile>
"""


def add_profile(ssid: str, password: str) -> bool:
    tmp = Path.home() / ".ssh" / f"at11_wlan_{re.sub(r'[^A-Za-z0-9_.-]', '_', ssid)}.xml"
    try:
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(_profile_xml(ssid, password), encoding="utf-8")
        cp = subprocess.run(["netsh", "wlan", "add", "profile",
                             f"filename={tmp}", "user=current"],
                            capture_output=True, timeout=10)
        return cp.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _matches(status: WifiStatus, ssid: str) -> bool:
    """Identity is the SSID only.

    The access point BSSID of a Pioneer Mini 2 changes across reboots (seen:
    the same airframe came back with a different BSSID while its SSH host key
    stayed the same), so comparing BSSID with the registry would reject the
    right drone.  The two airframes have different SSIDs (``mini2-7`` /
    ``mini-5``), which is stable.  BSSID is shown for information only.
    """
    return status.connected and status.ssid == ssid


def connect(ssid: str, bssid: str = "", password: str = "geoscan123",
            timeout: float = 25.0, logger=print) -> dict:
    """Associate with ``ssid``; ``bssid`` is informational (observed value)."""
    status = wifi_status()
    if _matches(status, ssid):
        if bssid and status.bssid and status.bssid.lower() != bssid.lower():
            logger(f"[link] BSSID «{status.bssid}» (в реестре {bssid}) — "
                   "не блокирую: BSSID меняется после перезагрузки борта")
        return {"ok": True, "status": status, "changed": False}
    logger(f"[link] переключаю Wi-Fi на «{ssid}» ...")
    disconnect()
    time.sleep(0.8)
    for attempt in range(2):
        try:
            subprocess.run(["netsh", "wlan", "connect", f"name={ssid}", f"ssid={ssid}"],
                           capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
        deadline = time.monotonic() + (timeout if attempt else 6.0)
        while time.monotonic() < deadline:
            status = wifi_status()
            if _matches(status, ssid):
                logger(f"[link] подключено: {status.ssid} / {status.bssid}")
                if bssid and status.bssid and status.bssid.lower() != bssid.lower():
                    logger(f"[link] BSSID «{status.bssid}» отличается от "
                           f"записанного {bssid} — нормально после перезагрузки")
                return {"ok": True, "status": status, "changed": True}
            time.sleep(0.5)
        if attempt == 0:
            logger(f"[link] профиль «{ssid}» не сработал, добавляю профиль заново")
            add_profile(ssid, password)
    status = wifi_status()
    return {"ok": False, "status": status, "changed": True,
            "error": f"не удалось подключиться к «{ssid}» (сейчас: "
                     f"{status.state} «{status.ssid}»)"}


def ensure(spec: dict, *, host: str | None = None, port: int = 20556,
           timeout: float = 25.0, logger=print) -> dict:
    """Make sure the laptop is associated with the role's access point."""
    ssid = str(spec.get("ssid") or "").strip()
    if not ssid:
        return {"ok": True, "skipped": True, "status": wifi_status()}
    result = connect(ssid, bssid=str(spec.get("bssid") or ""),
                     password=str(spec.get("password") or "geoscan123"),
                     timeout=timeout, logger=logger)
    # BSSID is informational only: see _matches()
    if not result.get("ok"):
        return result
    host = host or str(spec.get("tcp") or "10.42.0.1:20556").split(":")[0]
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if tcp_open(host, port):
            result["tcp"] = True
            return result
        time.sleep(0.4)
    result["ok"] = False
    result["error"] = f"Wi-Fi есть, но {host}:{port} не отвечает"
    return result


class LinkMonitor(threading.Thread):
    """Watch the SSID during a flight; a change means a lost link.

    The access point BSSID is baselined on the first sample of this flight,
    not taken from the registry: it changes between power cycles.  A change
    of BSSID within the same SSID during the flight means the laptop hopped
    to another access point (the other drone) and is treated as a lost link.
    """

    def __init__(self, ssid: str, bssid: str = "", interval: float = 2.0):
        super().__init__(name="at11-link-monitor", daemon=True)
        self.ssid = ssid
        self.bssid = bssid
        self.baseline_bssid = ""
        self.interval = max(0.5, float(interval))
        self._stop = threading.Event()
        self.ok = True
        self.reason: str | None = None
        self.last = WifiStatus()

    def _update(self, status: WifiStatus) -> None:
        self.last = status
        if not self.ssid:
            self.ok, self.reason = True, None
        elif not status.connected:
            self.ok, self.reason = False, "wifi_disconnected"
        elif status.ssid != self.ssid:
            self.ok = False
            self.reason = f"wifi_other_network:{status.ssid}"
        else:
            if not self.baseline_bssid and status.bssid:
                self.baseline_bssid = status.bssid.lower()
            if (self.baseline_bssid and status.bssid
                    and status.bssid.lower() != self.baseline_bssid):
                self.ok = False
                self.reason = f"wifi_ap_changed:{status.bssid}"
            else:
                self.ok, self.reason = True, None

    def run(self) -> None:
        while not self._stop.is_set():
            self._update(wifi_status())
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


__all__ = ["WifiStatus", "parse_interfaces", "wifi_status", "tcp_open",
           "disconnect", "add_profile", "connect", "ensure", "LinkMonitor"]
