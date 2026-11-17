"""OPTIONAL BOOST: read sensor data embedded in some video files. Step 6.2.

Nothing in the core pipeline may require this file to succeed.
"""

from __future__ import annotations


def read_telemetry(path: str) -> dict | None:
    """Return IMU and GPS samples, or None when the file has none.

    Pseudocode:
        look for a GPMF metadata stream in the file
        if there is none: return None
        extract accelerometer, gyroscope and GPS samples with timestamps
        align the samples with video time
        return them
    """
    raise NotImplementedError("Step 6.2")
