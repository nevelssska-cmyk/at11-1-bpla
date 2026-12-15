"""Two-airframe fleet registry: roles -> airframe parameters and artefact paths.

One laptop flies two airframes one after another: the recon drone surveys the
field, then the laptop reconnects to the executor drone which flies the same
mission.  The field frame F and the mission file are shared; the L -> F
alignment, camera intrinsics and action registry belong to one airframe.

``state/drones.json`` (machine-local, gitignored)::

    {
      "roles": {
        "recon": {
          "label": "A", "model": "Pioneer Mini 2",
          "ssid": "mini2-7", "bssid": "88:00:33:77:dc:92",
          "tcp": "10.42.0.1:20556", "watchdog": "10.42.0.1",
          "profile": "final_3x3", "gimbal": 30,
          "start": [0.475, 1.275], "heading": 0,
          "ssh": {"user": "pioneermini", "host": "10.42.0.1",
                  "key": "~/.ssh/at11_drone"}
        },
        "executor": {"label": "B", "ssid": "", ...}
      }
    }

Missing keys fall back to :data:`DEFAULTS`.  Without a registry the legacy
single-drone file names in ``state/`` are used.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "state"
REAL_STATE = STATE_DIR / "real"
REGISTRY_PATH = STATE_DIR / "drones.json"
ROLES = ("recon", "executor")

DEFAULTS: dict = {
    "label": "",
    "model": "",
    "ssid": "",
    "bssid": "",
    "password": "geoscan123",
    "tcp": "10.42.0.1:20556",
    "camera_ip": None,
    "camera_stream": "maincamera",
    "watchdog": "10.42.0.1",
    "watchdog_port": 9999,
    "profile": None,
    "gimbal": None,
    "start": None,
    "heading": 0.0,
    "ssh": {},
}


def load(path: str | Path | None = None) -> dict:
    src = Path(path) if path else REGISTRY_PATH
    if not src.exists():
        return {"roles": {}}
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"roles": {}}
    if isinstance(data.get("roles"), dict):
        return data
    # allow the flat form {"recon": {...}, "executor": {...}}
    roles = {k: v for k, v in data.items() if k in ROLES and isinstance(v, dict)}
    return {"roles": roles}


def spec(role: str | None, path: str | Path | None = None) -> dict:
    """Merged parameters for one role; empty defaults when role is unknown."""
    out = dict(DEFAULTS)
    if not role:
        return out
    entry = load(path).get("roles", {}).get(role)
    if isinstance(entry, dict):
        out.update({k: v for k, v in entry.items() if v is not None})
    out.setdefault("role", role)
    out["role"] = role
    return out


def has(role: str | None, path: str | Path | None = None) -> bool:
    return bool(role) and role in load(path).get("roles", {})


def exists(path: str | Path | None = None) -> bool:
    return bool(load(path).get("roles"))


def write_template(path: str | Path | None = None, roles: dict | None = None) -> Path:
    target = Path(path) if path else REGISTRY_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    data = {"roles": roles or {
        "recon": {k: v for k, v in DEFAULTS.items() if k not in ("ssh",)},
        "executor": {k: v for k, v in DEFAULTS.items() if k not in ("ssh",)},
    }}
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def _artefact(role: str | None, role_file: str, legacy: Path) -> Path:
    if role:
        return STATE_DIR / role_file.format(role=role)
    return legacy


def align_path(role: str | None) -> Path:
    return _artefact(role, "real_align_{role}.json", STATE_DIR / "real_align.json")


def intrinsics_path(role: str | None) -> Path:
    return _artefact(role, "camera_intrinsics_{role}.json", STATE_DIR / "camera_intrinsics.json")


def action_registry_path(role: str | None) -> Path:
    return _artefact(role, "real/action_registry_{role}.json",
                     REAL_STATE / "action_registry.json")


def preflight_path(role: str | None, backend_name: str) -> Path:
    if role:
        return REAL_STATE / f"preflight_{role}_{backend_name}.json"
    return STATE_DIR / f"preflight_{backend_name}.json"


__all__ = ["ROLES", "DEFAULTS", "REGISTRY_PATH", "load", "spec", "has", "exists",
           "write_template", "align_path", "intrinsics_path",
           "action_registry_path", "preflight_path"]
