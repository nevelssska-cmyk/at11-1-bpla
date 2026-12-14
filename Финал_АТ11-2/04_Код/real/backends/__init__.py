"""Concrete platform backends and the factory used by the runner."""
from __future__ import annotations

from real.backend import DroneBackend


def make_backend(kind: str = "pioneer", **options) -> DroneBackend:
    """Build a backend by name.

    ``fake`` exists so the whole runner, the safety supervisor and the watchdog
    handshake can be exercised on a laptop with no hardware attached.
    """
    kind = (kind or "pioneer").lower()
    if kind == "fake":
        from real.backends.fake import FakeBackend
        return FakeBackend(**options)
    if kind == "pioneer":
        from real.backends.pioneer import PioneerBackend
        return PioneerBackend(**options)
    raise ValueError(f"unknown backend: {kind!r} (expected 'pioneer' or 'fake')")
