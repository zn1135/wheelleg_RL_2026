"""Compare live and shadow walking-policy inputs recorded in one run."""

import argparse
import bisect
import math
import struct
from pathlib import Path

from check_shadow_pd import records


def compare(path):
    live, shadow = [], []
    for kind, _, payload in records(path):
        if kind == 15 and len(payload) == 656:
            _, _, model, _, timestamp = struct.unpack_from("<4IQ", payload)
            if model == 6838:
                live.append((timestamp, struct.unpack_from("<156f", payload, 24)))
        elif kind == 17 and len(payload) == 648:
            _, _, _, accepted, timestamp = struct.unpack_from("<4IQ", payload)
            if accepted:
                shadow.append((timestamp, struct.unpack_from("<156f", payload, 24)))
    live.sort()
    times = [row[0] for row in live]
    gaps, errors = [], [[] for _ in range(156)]
    for timestamp, values in shadow:
        index = bisect.bisect_left(times, timestamp)
        nearby = live[max(0, index - 1):index + 1]
        if not nearby:
            continue
        ref_time, reference = min(nearby, key=lambda row: abs(row[0] - timestamp))
        if abs(ref_time - timestamp) > 5000:
            continue
        gaps.append(abs(ref_time - timestamp))
        for channel, (a, b) in enumerate(zip(values, reference)):
            errors[channel].append(abs(a - b))
    print(f"walk_records={len(live)} accepted_shadow_records={len(shadow)} matched={len(gaps)}")
    if not gaps:
        return 1
    print(f"nearest_board_time_gap_us_max={max(gaps)}")
    for name, start, end in (("observation", 0, 25), ("history", 25, 150), ("action", 150, 156)):
        ranked = []
        for channel in range(start, end):
            values = sorted(errors[channel])
            ranked.append((values[math.ceil(.99 * len(values)) - 1], values[-1], channel - start))
        print(name, "top_channels(index,P99,max)",
              [(channel, p99, maximum) for p99, maximum, channel in sorted(ranked, reverse=True)[:8]])
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    raise SystemExit(compare(parser.parse_args().recording))
