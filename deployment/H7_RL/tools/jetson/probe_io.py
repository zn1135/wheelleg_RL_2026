"""Measure CDC round trips with simulated feedback and CAN payload sizes."""

import argparse
import collections
import math
import os
import secrets
import select
import struct
import time
import tty
import zlib


HEADER = struct.Struct("<4sBBHQIIQ")
CRC = struct.Struct("<I")
FEEDBACK_BYTES = 188
COMMAND_BYTES = 40
FRAME_OVERHEAD = HEADER.size + CRC.size


def request(session, sequence, feedback=False):
    frame = HEADER.pack(b"JRL2", 2, 17 if feedback else 15, COMMAND_BYTES, session, 0, sequence, 0)
    frame += bytes(COMMAND_BYTES)
    return frame + CRC.pack(zlib.crc32(frame))


def frames(buffer, session):
    while len(buffer) >= HEADER.size:
        if buffer[:4] != b"JRL2":
            del buffer[0]
            continue
        _, version, kind, size, peer, _, sequence, _ = HEADER.unpack_from(buffer)
        if version != 2 or size > 348:
            del buffer[0]
            continue
        end = HEADER.size + size
        if len(buffer) < end + CRC.size:
            break
        if zlib.crc32(buffer[:end]) != CRC.unpack_from(buffer, end)[0]:
            del buffer[0]
            continue
        frame = bytes(buffer[:end + CRC.size]) if peer == session else None
        del buffer[:end + CRC.size]
        if frame is not None:
            yield kind, sequence, frame


def replies(buffer, session, feedback=False):
    for kind, sequence, frame in frames(buffer, session):
        if kind == (18 if feedback else 16) and len(frame) == FEEDBACK_BYTES + FRAME_OVERHEAD:
            yield sequence, frame[HEADER.size:-CRC.size]


class SensorState:
    """Track online state from valid new samples and Jetson's monotonic clock."""

    layout = struct.Struct("<B5h2B13fI")

    def __init__(self):
        self.rc = self.imu = None
        self.rc_received = self.imu_received = None

    def online(self, now):
        return (self.rc_received is not None and now - self.rc_received <= 0.050,
                self.imu_received is not None and now - self.imu_received <= 0.100)

    def update(self, payload, now):
        mask, *values = self.layout.unpack(payload)
        rc, imu = tuple(values[:7]), tuple(values[7:])
        if mask & 1 and all(-660 <= channel <= 660 for channel in rc[:5]) and all(
                switch in (1, 2, 3) for switch in rc[5:]):
            self.rc = rc
            self.rc_received = now
        if mask & 2 and all(map(math.isfinite, imu[:-1])):
            was_online = self.online(now)[1]
            if not was_online or imu[-1] != self.imu[-1]:
                self.imu = imu
                self.imu_received = now


def capture_raw(fd, seconds, output):
    session = secrets.randbits(64)
    counts = collections.Counter()
    prefix = struct.Struct("<BBHII")
    buffer = bytearray()
    end = time.monotonic() + seconds
    renew = 0.0
    previous = 0
    missing = 0
    drops = 0
    sensors = SensorState()
    sensor_frames = 0
    with open(output, "xb") as capture:
        while (now := time.monotonic()) < end:
            if now >= renew:
                frame = HEADER.pack(b"JRL2", 2, 19, 0, session, 0, 0, 0)
                subscription = frame + CRC.pack(zlib.crc32(frame))
                if os.write(fd, subscription) != len(subscription):
                    raise RuntimeError("Partial CDC subscription write")
                renew = now + 0.1
            if not select.select([fd], [], [], max(0.0, min(renew, end) - time.monotonic()))[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("CDC disconnected")
            buffer.extend(chunk)
            for kind, sequence, frame in frames(buffer, session):
                if kind == 21 and len(frame) == FRAME_OVERHEAD + sensors.layout.size:
                    sensors.update(frame[HEADER.size:-CRC.size], time.monotonic())
                    sensor_frames += 1
                    capture.write(frame)
                    continue
                if kind != 20 or len(frame) < FRAME_OVERHEAD + prefix.size:
                    continue
                source, channel, size, _, reported_drops = prefix.unpack_from(frame, HEADER.size)
                if len(frame) != FRAME_OVERHEAD + prefix.size + size:
                    continue
                missing += (sequence - previous - 1) & 0xFFFFFFFF
                previous = sequence
                drops = reported_drops
                counts[source, channel] += 1
                capture.write(frame)
    print(f"raw_frames_by_source_channel={dict(counts)} missing={missing} h7_drops={drops}")
    rc_online, imu_online = sensors.online(time.monotonic())
    print(f"sensor_frames={sensor_frames} rc_online={rc_online} imu_online={imu_online}")
    return bool(counts or sensor_frames)


def measure(fd, hz, seconds, feedback=False):
    period = 1_000_000_000 // hz
    start = time.monotonic_ns()
    slots = hz * seconds
    send_end = start + slots * period
    session = secrets.randbits(64)
    buffer = bytearray()
    sent = {}
    latencies = []
    submitted = 0
    received_in_window = 0
    sequence = 0
    valid_feedback = 0
    finite_feedback = 0
    latest_hip_age_us = ()
    while True:
        now = time.monotonic_ns()
        if now >= send_end + 250_000_000:
            break
        if sequence < slots and now >= start + sequence * period:
            # Skip missed host slots instead of sending a burst of stale frames.
            sequence = min(slots, (now - start) // period)
            if sequence < slots:
                frame = request(session, sequence, feedback)
                try:
                    length = os.write(fd, frame)
                except BlockingIOError:
                    length = 0
                if length == len(frame):
                    sent[sequence] = now
                    submitted += 1
                elif length:
                    raise RuntimeError("Partial CDC write")
                sequence += 1
        timeout = ((start + sequence * period - time.monotonic_ns()) / 1e9
                   if sequence < slots else 0.01)
        if select.select([fd], [], [], max(0, timeout))[0]:
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("CDC disconnected")
            received = time.monotonic_ns()
            buffer.extend(chunk)
            for reply, payload in replies(buffer, session, feedback):
                timestamp = sent.pop(reply, None)
                if timestamp is not None:
                    latencies.append((received - timestamp) / 1000)
                    received_in_window += received < send_end
                    if feedback:
                        values = struct.unpack_from("<39f", payload)
                        flags, *latest_hip_age_us = struct.unpack_from("<5I", payload, 156)
                        finite = all(map(math.isfinite, values))
                        finite_feedback += finite
                        valid_feedback += finite and flags & 0x3FF == 0x3FF
    latencies.sort()
    print(f"slots={slots} sent={submitted} host_skips={slots - submitted} "
          f"received={len(latencies)} missing={len(sent)}")
    feedback_kB_s = received_in_window * (FEEDBACK_BYTES + FRAME_OVERHEAD) / seconds / 1000
    confirmed_command_kB_s = received_in_window * (COMMAND_BYTES + FRAME_OVERHEAD) / seconds / 1000
    print(f"window_confirmed_round_trips={received_in_window} "
          f"feedback_kB_s={feedback_kB_s:.2f} "
          f"confirmed_command_kB_s={confirmed_command_kB_s:.2f} "
          f"confirmed_total_kB_s={feedback_kB_s + confirmed_command_kB_s:.2f}")
    if latencies:
        for label, fraction in (("p50", .5), ("p99", .99), ("p999", .999), ("max", 1)):
            index = min(len(latencies) - 1, int(len(latencies) * fraction))
            print(f"{label}_us={latencies[index]:.1f}")
        print(f"round_trips_at_or_over_period={sum(us >= period / 1000 for us in latencies)}")
    if feedback:
        print(f"finite_feedback={finite_feedback} all_devices_valid={valid_feedback} "
              f"latest_hip_age_us={latest_hip_age_us}")
    return bool(latencies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("--hz", type=int, choices=(200, 1000, 2000))
    parser.add_argument("--seconds", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true",
                      help="read real H7 snapshots with no actuator output (defaults to 200 Hz)")
    mode.add_argument("--raw-output", help="record original H7 CAN and UART bytes to a new file")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    fd = os.open(args.device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        tty.setraw(fd)
        if args.raw_output:
            return 0 if capture_raw(fd, args.seconds, args.raw_output) else 1
        hz = args.hz or (200 if args.feedback else 1000)
        return 0 if measure(fd, hz, args.seconds, args.feedback) else 1
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
