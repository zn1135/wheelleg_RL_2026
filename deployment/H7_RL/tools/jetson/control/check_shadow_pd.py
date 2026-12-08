"""Compare new H7 and Jetson PD traces on the H7 millisecond clock."""

import argparse
import bisect
import collections
import math
from pathlib import Path
import struct
import zlib


def records(path):
    with path.open("rb") as source:
        while len(header := source.read(16)) == 16:
            kind, size, time = struct.unpack("<IIQ", header)
            data = source.read(size)
            if len(data) != size:
                break
            yield kind, time, data


def read_traces(path):
    pending, actual, shadow, gyro = {}, {}, [], []
    rx = bytearray()
    for kind, _, data in records(path):
        if kind == 16 and len(data) in (108, 116):
            seq, epoch, action, timestamp = struct.unpack_from("<IIIQ", data)
            shadow.append((timestamp // 1000, seq, epoch, action, struct.unpack_from("<22f", data, 20)))
            if len(data) == 116:
                gyro.append((seq, epoch, *struct.unpack_from("<2f", data, 108)))
        if kind != 1:
            continue
        rx.extend(data)
        while len(rx) >= 8:
            start = rx.find(b"JRL2")
            if start < 0:
                del rx[:-3]
                break
            del rx[:start]
            if len(rx) < 8:
                break
            size = 36 + int.from_bytes(rx[6:8], "little")
            if rx[4] != 2 or size > 384:
                del rx[0]
                continue
            if len(rx) < size:
                break
            frame = bytes(rx[:size])
            if zlib.crc32(frame[:-4]) != int.from_bytes(frame[-4:], "little"):
                del rx[0]
                continue
            del rx[:size]
            key = frame[16:32]
            if frame[5] == 5 and size == 276:
                flags, fault = struct.unpack_from("<II", frame, 32)
                if flags & 0x398 == 0x398 and not fault:
                    target, position, velocity = [
                        struct.unpack_from("<6f", frame, offset) for offset in (152, 176, 200)
                    ]
                    pending[key] = (target, position[:4], velocity)
            elif frame[5] == 24 and size == 68 and key in pending:
                tick, adopted = struct.unpack_from("<II", frame, 32)
                target, position, velocity = pending.pop(key)
                actual[tick] = (adopted, struct.unpack_from("<6f", frame, 40) + position + velocity + target)
    return actual, shadow, gyro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    actual, shadow, gyro = read_traces(args.recording)
    print(f"h7_pd={len(actual)} shadow_pd={len(shadow)}")
    if not actual or not shadow:
        return 1
    times = sorted(actual)
    gaps = collections.Counter()
    groups = ((0, 6, "action"), (6, 10, "hip_position"), (10, 16, "velocity"), (16, 22, "target"))
    for match in ("same_ms", "nearby_ms"):
        errors = collections.defaultdict(list)
        for tick, seq, epoch, action, values in shadow:
            i = bisect.bisect_left(times, tick)
            closest = min(times[max(0, i - 1):min(len(times), i + 1)], key=lambda t: abs(t - tick))
            delta = closest - tick
            if match == "nearby_ms":
                gaps[delta] += 1
            if (match == "same_ms" and delta != 0) or (match == "nearby_ms" and abs(delta) > 2):
                continue
            _, reference = actual[closest]
            for a, b, name in groups:
                errors[name].append(max(abs(x - y) for x, y in zip(values[a:b], reference[a:b])))
        for name, values in errors.items():
            values.sort()
            print(match, name, len(values), f"P99={values[math.ceil(len(values)*.99)-1]:.6g}",
                  f"max={values[-1]:.6g}")
    print("h7_minus_shadow_ms", dict(sorted(gaps.items())))
    if gyro:
        alpha = 1.0 - math.exp(-2 * math.pi * 8 * 0.005)
        residuals = [
            abs(filtered - (old_filtered + alpha * (raw - old_filtered)))
            for (old_seq, old_epoch, _, old_filtered), (seq, epoch, raw, filtered)
            in zip(gyro, gyro[1:]) if seq == old_seq + 1 and epoch == old_epoch
        ]
        print("shadow_gyro_frames", len(gyro), "contiguous_pairs", len(residuals),
              "filter_residual_max_rad_s", max(residuals, default=None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
