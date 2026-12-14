"""Real-drone adapter layer.

The mission code (``sim/recon.py``, ``sim/executor.py``, ``cv/``) is unchanged:
it still talks to an object that looks like ``sim.drone.Drone`` and to a frame
grabber.  This package supplies those two objects for a physical quadcopter.

Nothing here is imported by the simulator or by ``app.py``, so a broken or
missing drone SDK cannot affect the offline demo.
"""
