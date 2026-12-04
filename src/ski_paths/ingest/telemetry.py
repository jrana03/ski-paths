"""OPTIONAL BOOST: read sensor data embedded in GoPro video files. Step 7.2.

Nothing in the core pipeline may require this file to succeed: every
function returns None when the data is missing or unreadable.

How the data is stored:
- An MP4 file is a tree of "boxes" (also called atoms): 4 bytes of size,
  4 bytes of type (like b"moov"), then the contents, which may be more boxes.
- GoPro adds a metadata track whose sample description is b"gpmd". Each
  sample of that track (about one per second) is a GPMF payload.
- GPMF (GoPro Metadata Format) is KLV: Key-Length-Value. Each entry has a
  4-character key (b"ACCL" = accelerometer), a 1-character type (b"s" =
  16-bit integers, 0 = nested entries), a struct size, a repeat count, then
  the data padded to a multiple of 4 bytes. SCAL entries give the divisor
  that turns the stored integers into real units.

None of the current clips have this track, so this code is tested only on
synthetic bytes. The axis order of ACCL differs between camera models (ORIN
on HERO8 and later); check the result against GeoCalib on a real clip
before trusting it.
"""

from __future__ import annotations

import struct

import numpy as np

from ..schemas import GravityEstimate

# GPMF type character -> (numpy dtype, bytes per value). Big-endian, as GPMF stores them.
GPMF_TYPES = {
    b"b": (">i1", 1), b"B": (">u1", 1), b"s": (">i2", 2), b"S": (">u2", 2),
    b"l": (">i4", 4), b"L": (">u4", 4), b"f": (">f4", 4), b"d": (">f8", 8),
    b"j": (">i8", 8), b"J": (">u8", 8),
}
SENSORS = (b"ACCL", b"GYRO", b"GPS5")
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


# ----- MP4 boxes ----------------------------------------------------------------------


def iter_boxes(data: bytes, start: int = 0, end: int | None = None):
    """Yield (type, content start, content end) for each box between start and end."""
    end = len(data) if end is None else end
    position = start
    while position + 8 <= end:
        size, kind = struct.unpack(">I4s", data[position:position + 8])
        header = 8
        if size == 1:  # A 64-bit size follows the type
            size = struct.unpack(">Q", data[position + 8:position + 16])[0]
            header = 16
        elif size == 0:  # The box runs to the end
            size = end - position
        if size < header:
            return  # Corrupt; stop rather than loop forever
        yield kind, position + header, min(position + size, end)
        position += size


def find_box(data: bytes, start: int, end: int, kind: bytes):
    """(content start, content end) of the first child box of this type, or None."""
    for found, s, e in iter_boxes(data, start, end):
        if found == kind:
            return s, e
    return None


def gpmd_samples(data: bytes) -> list:
    """Return [(time_s, payload bytes)] for every sample of the GoPro metadata track."""
    moov = find_box(data, 0, len(data), b"moov")
    if moov is None:
        return []
    for kind, start, end in iter_boxes(data, *moov):
        if kind != b"trak":
            continue
        # Path to the sample tables: trak -> mdia -> minf -> stbl.
        mdia = find_box(data, start, end, b"mdia")
        minf = mdia and find_box(data, *mdia, b"minf")
        stbl = minf and find_box(data, *minf, b"stbl")
        stsd = stbl and find_box(data, *stbl, b"stsd")
        # stsd: 4 bytes version/flags, 4 bytes entry count, then entries of (size, type, ...).
        if not stsd or data[stsd[0] + 12:stsd[0] + 16] != b"gpmd":
            continue
        # mdhd holds the track's clock rate (ticks per second); version 1 uses 8-byte dates.
        mdhd = find_box(data, *mdia, b"mdhd")
        at = mdhd[0] + (20 if data[mdhd[0]] == 1 else 12)
        timescale = struct.unpack(">I", data[at:at + 4])[0]
        return _read_samples(data, stbl, timescale)
    return []


def _read_samples(data: bytes, stbl: tuple, timescale: int) -> list:
    """Locate each sample's bytes and start time from the sample tables."""
    def table(kind, fmt):
        box = find_box(data, *stbl, kind)
        if box is None:
            return None
        count = struct.unpack(">I", data[box[0] + 4:box[0] + 8])[0]
        width = struct.calcsize(fmt)
        return [struct.unpack(fmt, data[box[0] + 8 + i * width:][:width]) for i in range(count)]

    sizes_box = find_box(data, *stbl, b"stsz")
    fixed, count = struct.unpack(">II", data[sizes_box[0] + 4:sizes_box[0] + 12])
    sizes = [fixed] * count if fixed else [
        struct.unpack(">I", data[sizes_box[0] + 12 + 4 * i:][:4])[0] for i in range(count)]
    offsets = [o[0] for o in (table(b"stco", ">I") or table(b"co64", ">Q"))]
    chunks = table(b"stsc", ">III")  # (first chunk, samples per chunk, description index)
    durations = table(b"stts", ">II")  # (sample count, duration)

    # Samples are stored in chunks; consecutive samples in a chunk are back to back.
    starts = []
    for c, chunk_offset in enumerate(offsets, start=1):
        per_chunk = [n for first, n, _ in chunks if first <= c][-1]
        position = chunk_offset
        for _ in range(per_chunk):
            if len(starts) == len(sizes):
                break
            starts.append(position)
            position += sizes[len(starts) - 1]
    times, clock = [], 0
    for repeat, duration in durations:
        for _ in range(repeat):
            times.append(clock / timescale)
            clock += duration
    return [(t, data[s:s + n]) for t, s, n in zip(times, starts, sizes)]


# ----- GPMF KLV -----------------------------------------------------------------------


def parse_gpmf(payload: bytes, start: int = 0, end: int | None = None) -> list:
    """Return [(key, type, values)] for one level of KLV; nested entries hold a child list."""
    end = len(payload) if end is None else end
    entries, position = [], start
    while position + 8 <= end:
        key = payload[position:position + 4]
        kind = payload[position + 4:position + 5]
        struct_size = payload[position + 5]
        repeat = struct.unpack(">H", payload[position + 6:position + 8])[0]
        length = struct_size * repeat
        body = position + 8
        if kind == b"\x00":
            values = parse_gpmf(payload, body, body + length)
        elif kind in GPMF_TYPES:
            dtype, width = GPMF_TYPES[kind]
            values = np.frombuffer(payload[body:body + length], dtype=dtype).astype(np.float64)
            if struct_size > width:  # Several values per sample, e.g. x, y, z
                values = values.reshape(repeat, struct_size // width)
        else:
            values = payload[body:body + length]  # Text and other types are kept as bytes
        entries.append((key, kind, values))
        position = body + (length + 3) // 4 * 4  # Data is padded to 4 bytes
    return entries


def sensor_readings(payload: bytes) -> dict:
    """{sensor key: (samples N x channels in real units, ORIN text or None)} from one payload."""
    found = {}

    def walk(entries):
        scale, orientation = None, None
        for key, kind, values in entries:
            if kind == b"\x00":
                walk(values)  # DEVC -> STRM -> sensor
            elif key == b"SCAL":
                scale = np.asarray(values, dtype=np.float64)
            elif key == b"ORIN":
                orientation = bytes(values).decode("ascii", "ignore")
            elif key in SENSORS:
                samples = np.atleast_2d(np.asarray(values, dtype=np.float64))
                if scale is not None:
                    samples = samples / (scale if scale.size in (1, samples.shape[1]) else scale[0])
                found[key.decode()] = (samples, orientation)

    walk(parse_gpmf(payload))
    return found


def read_telemetry(path: str) -> dict | None:
    """Return {"ACCL": (times N, samples N x 3), "GYRO": ..., "GPS5": ...}, or None when the file has none.

    Samples inside one payload are spread evenly across that payload's time
    span (GPMF does not timestamp each sample), which aligns them with video
    time to within a few milliseconds.
    """
    try:
        with open(path, "rb") as file:
            data = file.read()
        samples = gpmd_samples(data)
    except Exception:
        return None  # An optional boost must never break the run
    if not samples:
        return None
    streams: dict = {}
    for k, (start, payload) in enumerate(samples):
        stop = samples[k + 1][0] if k + 1 < len(samples) else start + 1.0
        for key, (values, orientation) in sensor_readings(payload).items():
            times = start + (stop - start) * np.arange(len(values)) / len(values)
            streams.setdefault(key, []).append((times, values, orientation))
    result = {key: (np.concatenate([t for t, _, _ in parts]), np.concatenate([v for _, v, _ in parts]))
              for key, parts in streams.items()}
    orientation = next((o for parts in streams.values() for _, _, o in parts if o), None)
    if orientation:
        result["ORIN"] = orientation
    return result or None


def gravity_for_frames(telemetry: dict | None, frame_times_s, axis_map=None) -> list | None:
    """Per-frame GravityEstimate from the accelerometer, or None without one.

    A still accelerometer measures the reaction to gravity, which points up,
    so gravity (down) is minus the average reading. Averaging over 0.25 s
    around each frame hides the bumps of skiing; the steadier the reading,
    the higher the confidence.

    axis_map: three (stored channel, sign) pairs giving camera x (right),
    y (down) and z (forward). It differs between GoPro models, so it must be
    checked on a real clip; the default is a guess and the confidence is
    capped at 0.8 until it has been.
    """
    if not telemetry or "ACCL" not in telemetry:
        return None
    times, samples = telemetry["ACCL"]
    axis_map = axis_map or [(1, -1.0), (0, 1.0), (2, 1.0)]
    camera = np.stack([sign * samples[:, channel] for channel, sign in axis_map], axis=1)
    estimates = []
    for t in frame_times_s:
        window = camera[np.abs(times - t) <= 0.125]
        if len(window) == 0:
            return None  # Telemetry does not cover the whole shot: do not mix sources
        mean = window.mean(axis=0)
        down = -mean / max(np.linalg.norm(mean), 1e-9)
        # 9.81 m/s^2 of steady reading = only gravity; extra shaking lowers the confidence.
        wobble = float(np.linalg.norm(window.std(axis=0)))
        estimates.append(GravityEstimate(direction_camera=down, confidence=float(min(0.8, 1.0 / (1.0 + wobble)))))
    return estimates
