"""Field profiles: the base simulator field and the printed 3x3 m field.

The base profile (C) is the 6x4 m simulator field from ``shared.world`` and is
the default everywhere, so every existing number and test stays valid.

The printed profile (F) is the real 3x3 m field from ``поле итог.pdf``; its
geometry lives in ``data/real_field/final_3x3.json`` (measured from the PDF at
2 px/mm, see ``docs/15_final_field_3x3.md``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping

from shared import world as _w

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINAL_FIELD_JSON = PROJECT_ROOT / "data" / "real_field" / "final_3x3.json"


@dataclass(frozen=True)
class FieldProfile:
    name: str
    field_w: float
    field_h: float
    no_fly: tuple[tuple[float, float], ...]
    calib_markers: Mapping[str, tuple[float, float, tuple[int, int, int]]]
    check_markers: Mapping[str, tuple[float, float, tuple[int, int, int]]]
    marker_kind: str = "colour"          # "colour" (sim cards) | "fiducial" (printed squares)
    plot_size: float = _w.PLOT_SIZE
    marker_size: float = _w.MARKER_SIZE
    alt_nominal: float = _w.ALT_NOMINAL
    tilt_deg: float = 90.0               # optical axis below horizon; 90 = nadir
    gimbal_deg: float | None = None      # servo command that gives that tilt
    lanes_y: tuple[float, ...] = ()
    columns_x: tuple[float, ...] = ()
    scan_path: tuple[tuple[float, float], ...] = ()
    scan_yaws: tuple[float, ...] = ()     # field-frame yaw per scan point, if any
    calib_point: tuple[float, float] = (0.8, 0.8)
    calib_alt: float | None = None
    starts: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    plots: tuple[dict, ...] = ()
    mark_classes: Mapping[str, tuple[int, int, int]] = field(default_factory=dict)
    mark_kind: str = "flat"              # "plot_pattern" on the printed field: fixed plot classes
    mark_size_m: float = 0.0
    plot_classes: Mapping[str, str] = field(default_factory=dict)  # plot_id -> "A"/"B"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "field": {"width_m": self.field_w, "height_m": self.field_h},
            "no_fly": [{"x": x, "y": y} for x, y in self.no_fly],
            "marker_kind": self.marker_kind,
            "markers": {k: {"x": v[0], "y": v[1]} for k, v in self.calib_markers.items()},
            "check_points": {k: {"x": v[0], "y": v[1]} for k, v in self.check_markers.items()},
            "tilt_deg": self.tilt_deg,
            "alt_nominal": self.alt_nominal,
        }


BASE_PROFILE = FieldProfile(
    name="base",
    field_w=_w.FIELD_W,
    field_h=_w.FIELD_H,
    no_fly=tuple(_w.NO_FLY),
    calib_markers=dict(_w.CALIB_MARKERS),
    check_markers=dict(_w.CHECK_MARKERS),
    marker_kind="colour",
    plot_size=_w.PLOT_SIZE,
    marker_size=_w.MARKER_SIZE,
    alt_nominal=_w.ALT_NOMINAL,
    tilt_deg=90.0,
    lanes_y=(1.05, 2.20, 3.20),
    columns_x=tuple(round(0.9 + 0.6 * i, 4) for i in range(9)),
    scan_path=(),
    calib_point=(0.8, 0.8),
    starts={"recon": (0.95, 1.70), "executor": (3.00, 2.00)},
)

# Legacy colour-mark API used by the simulator profile only.  The printed
# field class comes from the printed plot pattern (plot_classes), not cubes.
DEFAULT_MARK_CLASSES: dict[str, tuple[int, int, int]] = {}


def load_final_3x3(path: str | Path | None = None) -> FieldProfile:
    """Build the printed 3x3 m profile from the measured field JSON."""
    import json

    src = Path(path) if path else FINAL_FIELD_JSON
    data = json.loads(src.read_text(encoding="utf-8"))
    markers = data.get("markers", {})
    calib = {name: (float(m["x"]), float(m["y"]), (0, 0, 0))
             for name, m in markers.items() if str(m.get("role", "")).startswith("углов")}
    check = {name: (float(m["x"]), float(m["y"]), (0, 0, 0))
             for name, m in markers.items() if name not in calib}
    starts_raw = data.get("starts", {})
    starts = {role: (float(v["x"]), float(v["y"]))
              for role, v in starts_raw.items()
              if isinstance(v, dict) and "x" in v and "y" in v}
    scan = data.get("scan", {})
    raw_path = list(scan.get("path", []))
    path_pts = tuple((float(p[0]), float(p[1])) for p in raw_path)
    scan_yaws = (tuple(float(p[2]) for p in raw_path)
                 if raw_path and all(len(p) >= 3 for p in raw_path) else ())
    calib_point = tuple(scan.get("calib_point", [1.5, 0.5]))
    alt_m = float(scan.get("alt_m", _w.ALT_NOMINAL))
    mark = data.get("mark_classes") or DEFAULT_MARK_CLASSES
    marks = {str(k): tuple(int(c) for c in v) for k, v in dict(mark).items()}
    no_fly = tuple((float(p["x"]), float(p["y"])) for p in data.get("no_fly", []))
    size = data.get("field", {})
    return FieldProfile(
        name=str(data.get("name", "final_3x3")),
        field_w=float(size.get("width_m", 3.0)),
        field_h=float(size.get("height_m", 3.0)),
        no_fly=no_fly,
        calib_markers=calib,
        check_markers=check,
        marker_kind="fiducial",
        plot_size=float(scan.get("plot_size", 0.567)),
        marker_size=float(next(iter(markers.values()), {}).get("size_m", 0.12)),
        alt_nominal=alt_m,
        tilt_deg=float(scan.get("tilt_deg", data.get("tilt_deg", 90.0))),
        gimbal_deg=(float(scan["gimbal_deg"]) if scan.get("gimbal_deg") is not None
                    else None),
        lanes_y=tuple(float(v) for v in scan.get("lanes_y", [])),
        columns_x=tuple(float(v) for v in scan.get("columns_x", [])),
        scan_path=path_pts,
        scan_yaws=scan_yaws,
        calib_point=(float(calib_point[0]), float(calib_point[1])),
        calib_alt=(float(scan["calib_alt_m"]) if scan.get("calib_alt_m") is not None else None),
        starts=starts,
        plots=tuple(data.get("plots", [])),
        mark_classes=marks,
        mark_kind=str(data.get("mark_kind", "flat")),
        mark_size_m=float(data.get("mark_size_m", 0.0) or 0.0),
        plot_classes={str(k): str(v) for k, v in dict(data.get("plot_classes") or {}).items()},
    )


FINAL_3X3 = load_final_3x3()

PROFILES: dict[str, FieldProfile] = {
    "base": BASE_PROFILE,
    "final_3x3": FINAL_3X3,
}


def get_profile(name: str | FieldProfile | None) -> FieldProfile:
    """Resolve a profile name (``base`` / ``final_3x3``) or return the object."""
    if isinstance(name, FieldProfile):
        return name
    if not name:
        return BASE_PROFILE
    key = str(name).strip().lower()
    if key not in PROFILES:
        raise KeyError(f"unknown field profile: {name!r} (known: {', '.join(PROFILES)})")
    return PROFILES[key]


def with_overrides(profile: FieldProfile, **changes) -> FieldProfile:
    return replace(profile, **changes)


__all__ = ["FieldProfile", "BASE_PROFILE", "FINAL_3X3", "PROFILES",
           "DEFAULT_MARK_CLASSES", "get_profile", "load_final_3x3", "with_overrides"]
