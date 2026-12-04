"""Optional telemetry boost (step 7.2), on hand-built bytes: no GoPro footage needed."""

import struct

import numpy as np

from ski_paths.ingest.telemetry import gravity_for_frames, parse_gpmf, read_telemetry, sensor_readings


def klv(key: bytes, kind: bytes, struct_size: int, data: bytes) -> bytes:
    """One GPMF entry: key, type, struct size, repeat count, data padded to 4 bytes."""
    repeat = len(data) // struct_size
    return key + kind + bytes([struct_size]) + struct.pack(">H", repeat) + data + b"\0" * (-len(data) % 4)


def payload(accel_xyz) -> bytes:
    """A DEVC -> STRM -> (SCAL, ACCL) payload, with ACCL stored as 16-bit ints scaled by 100."""
    values = np.round(np.asarray(accel_xyz) * 100).astype(">i2").tobytes()
    stream = klv(b"SCAL", b"s", 2, struct.pack(">h", 100)) + klv(b"ACCL", b"s", 6, values)
    return klv(b"DEVC", b"\0", 1, klv(b"STRM", b"\0", 1, stream))


def box(kind: bytes, content: bytes) -> bytes:
    return struct.pack(">I", 8 + len(content)) + kind + content


def gopro_like_mp4(payloads: list) -> bytes:
    """A minimal MP4 with one gpmd track holding the given payloads, one per second."""
    mdat_content = b"".join(payloads)
    sizes = [len(p) for p in payloads]
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(b"gpmd", b"\0" * 8))
    stts = box(b"stts", struct.pack(">II", 0, 1) + struct.pack(">II", len(payloads), 1000))
    stsc = box(b"stsc", struct.pack(">II", 0, 1) + struct.pack(">III", 1, len(payloads), 1))
    stsz = box(b"stsz", struct.pack(">III", 0, 0, len(payloads)) + b"".join(struct.pack(">I", s) for s in sizes))

    def build(mdat_offset):
        stco = box(b"stco", struct.pack(">II", 0, 1) + struct.pack(">I", mdat_offset))
        mdhd = box(b"mdhd", struct.pack(">IIIII", 0, 0, 0, 1000, 1000 * len(payloads)) + b"\0" * 4)
        stbl = box(b"stbl", stsd + stts + stsc + stsz + stco)
        trak = box(b"trak", box(b"mdia", mdhd + box(b"minf", stbl)))
        return box(b"ftyp", b"isom" + b"\0" * 4) + box(b"moov", trak)

    head = build(0)
    head = build(len(head) + 8)  # Now the chunk offset points just past the mdat header
    return head + box(b"mdat", mdat_content)


def test_gpmf_entries_and_scaling():
    readings = sensor_readings(payload([[0.0, 9.81, 0.0], [0.1, 9.8, 0.0]]))
    samples, _ = readings["ACCL"]
    assert samples.shape == (2, 3)
    assert np.allclose(samples[0], [0.0, 9.81, 0.0])
    assert parse_gpmf(payload([[0, 1, 0]]))[0][0] == b"DEVC"


def test_read_telemetry_from_a_gopro_like_file(tmp_path):
    path = tmp_path / "gopro.mp4"
    second = [[0.0, 9.81, 0.0]] * 200  # 200 samples per second
    path.write_bytes(gopro_like_mp4([payload(second), payload(second)]))
    telemetry = read_telemetry(str(path))
    times, samples = telemetry["ACCL"]
    assert len(samples) == 400 and np.isclose(times[200], 1.0)

    # Identity axis map: stored channels are already camera x, y, z. A reading of +9.81
    # on y (down in the camera frame) is the reaction to gravity, so gravity points -y.
    gravity = gravity_for_frames(telemetry, [0.5, 1.5], [(0, 1.0), (1, 1.0), (2, 1.0)])
    assert np.allclose(gravity[0].direction_camera, [0.0, -1.0, 0.0])
    assert gravity[0].confidence > 0.5


def test_no_telemetry_changes_nothing(tmp_path, make_video):
    from ski_paths.pipeline import load_boosts

    video = make_video([(200, 200, 200)] * 5)
    assert read_telemetry(video) is None
    assert gravity_for_frames(None, [0.0]) is None
    assert load_boosts(video, {"boosts": {"use_imu_telemetry": True}}) == {}
    assert read_telemetry(str(tmp_path / "missing.mp4")) is None
