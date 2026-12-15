"""Install the right ``board_config.json`` into the installed ``pioneer_sdk2``.

The pip wheel ships the PizeroSwarm profile (RTSP camera without servo).  A
real Pioneer Mini 2 needs its own profile: battery from SensorMonitor/Battery,
servo -80..30, ranger/grab, and RTSP camera names for the laptop-side client.

Files in ``real/board_configs``:

* ``pioneer_mini2.drone.json`` - verbatim copy from the drone
  (``/usr/local/lib/python3.12/dist-packages/pioneer_sdk2/board_config.json``);
* ``pioneer_mini2.json``       - laptop variant: same board, cameras driven by
  the RTSP client instead of GStreamer (``gi`` is not available on Windows);
* ``pizero_swarm.json``        - the wheel's original default;
* ``servo.py``                 - the ``pioneer_sdk2.modules.servo`` module that
  the wheel omits but the Mini 2 profile imports.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "board_configs"


def sdk_package_dir() -> Path:
    spec = importlib.util.find_spec("pioneer_sdk2")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("pioneer_sdk2 is not installed in this interpreter")
    return Path(list(spec.submodule_search_locations)[0])


def available() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.json")
                  if not p.stem.endswith(".drone"))


def install(name: str) -> Path:
    """Write ``<name>.json`` as the package's active board config."""
    src = CONFIG_DIR / f"{name}.json"
    if not src.exists():
        raise FileNotFoundError(
            f"no board config {name!r} in {CONFIG_DIR} (available: {available()})")
    pkg = sdk_package_dir()
    cfg = json.loads(src.read_text(encoding="utf-8"))
    target = pkg / "board_config.json"
    target.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    if cfg.get("servo") is not None:
        mod = pkg / "modules"
        mod.mkdir(exist_ok=True)
        init = mod / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
        shutil.copy2(CONFIG_DIR / "servo.py", mod / "servo.py")
    return target


__all__ = ["CONFIG_DIR", "sdk_package_dir", "available", "install"]
