"""Check recorded policy histories against observations and adopted actions."""

import argparse
import bisect
import collections
from pathlib import Path
import struct

# Use the established JRL2 CRC-checked log reader.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "RL_Jetson_Nona" /
                       "rl-ynzz_33" / "shadow-policy4000PD200"))
from analyze_shadow import frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    inputs = {}
    consumed = {}
    for frame in frames(args.records):
        key = struct.unpack_from("<QIIQ", frame, 8)
        if frame[5] in (6, 7):
            inputs.setdefault(key, {})[frame[5]] = struct.unpack_from("<75f", frame, 36)
        if frame[5] == 11 and len(frame) == 52:
            consumed[key] = key[3] + struct.unpack_from("<I", frame, 40)[0]
    actions = {}
    with args.records.open("rb") as source:
        while header := source.read(16):
            direction, size, _ = struct.unpack("<IIQ", header)
            frame = source.read(size)
            if len(frame) != size:
                raise ValueError("truncated record")
            # Current logger writes complete action frames as direction 2.
            if direction == 2 and len(frame) == 68 and frame[:6] == b"JRL2\x02\x08":
                import zlib
                if zlib.crc32(frame[:-4]) != int.from_bytes(frame[-4:], "little"):
                    raise ValueError("action CRC mismatch")
                actions[struct.unpack_from("<QIIQ", frame, 8)] = struct.unpack_from("<6f", frame, 36)
    timelines = collections.defaultdict(list)
    for key, time in consumed.items():
        if key in actions:
            timelines[key[:2]].append((time, actions[key]))
    for timeline in timelines.values():
        timeline.sort()
    times = {key: [row[0] for row in values] for key, values in timelines.items()}
    previous = {}
    counts = collections.Counter()
    for key, halves in sorted(inputs.items(), key=lambda item: item[0][3]):
        if len(halves) != 2:
            counts["incomplete_input"] += 1
            continue
        values = halves[6] + halves[7]
        observation, history = values[:25], values[25:]
        group = key[:2]
        counts["inputs"] += 1
        counts["latest_observation_errors"] += history[-25:] != observation
        if group not in previous:
            counts["seed_errors"] += history != observation * 5
        elif previous[group][0] + 1 == key[2]:
            counts["shift_compared"] += 1
            counts["shift_errors"] += history[:-25] != previous[group][1][25:]
        previous[group] = key[2], history
        index = bisect.bisect_right(times.get(group, []), key[3]) - 1
        if index >= 0:
            expected = tuple(min(100, max(-100, value)) for value in timelines[group][index][1])
            counts["last_action_compared"] += 1
            counts["last_action_errors"] += observation[19:25] != expected
        else:
            counts["last_action_unmatched"] += 1
    print(dict(counts))
    return int(not counts["inputs"] or any(
        value for name, value in counts.items() if name.endswith("_errors") or name == "incomplete_input"))


if __name__ == "__main__":
    raise SystemExit(main())
