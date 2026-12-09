"""Export matched H7 samples for jetson_rl_pd_check."""

import argparse
import bisect
import collections
import csv
from pathlib import Path
import struct
import sys
import zlib


def indexed_actions(path):
    streams = {1: bytearray(), 2: bytearray()}
    requests, replies, adopted = {}, {}, {}
    with path.open("rb") as source:
        while header := source.read(16):
            direction, size, _ = struct.unpack("<IIQ", header)
            chunk = source.read(size)
            if len(chunk) != size:
                raise ValueError("truncated log record")
            if direction not in streams:
                continue
            buffer = streams[direction]
            buffer.extend(chunk)
            while len(buffer) >= 8:
                offset = buffer.find(b"JRL2")
                if offset < 0:
                    del buffer[:-3]
                    break
                del buffer[:offset]
                if len(buffer) < 8:
                    break
                length = 36 + int.from_bytes(buffer[6:8], "little")
                if buffer[4] != 2 or length > 384:
                    del buffer[0]
                    continue
                if len(buffer) < length:
                    break
                frame = bytes(buffer[:length])
                if zlib.crc32(frame[:-4]) != int.from_bytes(frame[-4:], "little"):
                    del buffer[0]
                    continue
                del buffer[:length]
                _, reset, _, timestamp = key = struct.unpack_from("<QIIQ", frame, 8)
                kind = frame[5]
                if direction == 1 and kind in (6, 7):
                    requests[key] = requests.get(key, 0) | (1 << (kind - 6))
                if direction == 2 and kind == 8 and length == 68:
                    replies[key] = struct.unpack_from("<6f", frame, 36)
                if direction == 1 and kind == 11 and length == 52:
                    adopted[key] = timestamp + struct.unpack_from("<I", frame, 40)[0]
    groups = collections.defaultdict(list)
    for key, timestamp in adopted.items():
        if requests.get(key) == 3 and key in replies:
            groups[key[1]].append((timestamp, replies[key]))
    for group in groups.values():
        group.sort()
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("pd_csv", type=Path)
    args = parser.parse_args()
    groups = indexed_actions(args.records)
    times = {reset: [tick for tick, _ in group] for reset, group in groups.items()}
    motors = ("lf", "lr", "rf", "rr", "lw", "rw")
    compared = unmatched = 0
    with args.pd_csv.open(newline="") as data:
        for row in csv.DictReader(data):
            if any(row[name] != "1" for name in ("pd_valid", "drive_permit", "dm_submitted", "wheel_submitted")):
                continue
            timestamp = int(row["h7_us"])
            reset = int(row["reset_count"])
            index = bisect.bisect_right(times.get(reset, []), timestamp) - 1
            if index < 0:
                unmatched += 1
                continue
            position = [row["current_" + motor] for motor in motors[:4]]
            velocity = [row["velocity_rad_s_" + motor] for motor in motors]
            target = [row["target_" + motor] for motor in motors]
            torque = [row["request_firmware_nm_" + motor] for motor in motors]
            print(timestamp, *position, *velocity, *groups[reset][index][1], *target, *torque)
            compared += 1
    print(f"exported={compared} unmatched={unmatched}", file=sys.stderr)
    return 0 if compared else 1


if __name__ == "__main__":
    raise SystemExit(main())
