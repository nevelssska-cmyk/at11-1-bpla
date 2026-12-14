#!/usr/bin/env python3
"""Entry point for a real flight.  See ``REAL_DEMO.md``.

    python run_real.py preflight
    python run_real.py align --point 0.95 1.70 --heading 0
    python run_real.py demo --watchdog 10.42.0.1
"""
from __future__ import annotations

import sys

from real.runner import main

if __name__ == "__main__":
    sys.exit(main())
