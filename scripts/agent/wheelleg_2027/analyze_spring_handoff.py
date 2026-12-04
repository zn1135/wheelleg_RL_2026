"""Inspect the 6117 handoff CSVs without fitting or changing training physics."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

UPPER_LINK_M = .21
LOWER_LINK_M = .25


def analyze(data, side, target, speed_limit, window_end_ms=None):
    col = lambda name: data[name]
    front, rear = ("lf", "lr") if side == "left" else ("rf", "rr")
    qf, qb = col(front + "_angle_rad") + np.pi, col(rear + "_angle_rad")
    a_pos = UPPER_LINK_M * np.column_stack((np.cos(qf), np.sin(qf)))
    b_pos = UPPER_LINK_M * np.column_stack((np.cos(qb), np.sin(qb)))
    delta = b_pos - a_pos
    distance = np.linalg.norm(delta, axis=1)
    height2 = LOWER_LINK_M ** 2 - distance ** 2 / 4
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (a_pos + b_pos) / 2 + np.sqrt(height2)[:, None] * delta[:, ::-1] * [-1, 1] / distance[:, None]
        length = np.linalg.norm(p, axis=1)
        theta = np.arctan2(p[:, 1], p[:, 0])
        pa = np.arctan2(*(p - a_pos)[:, ::-1].T)
        pb = np.arctan2(*(p - b_pos)[:, ::-1].T)
        s = np.sin(pa - pb)
        sf, sb = np.sin(qf - pa), np.sin(qb - pb)
        a = -UPPER_LINK_M * np.sin(theta - pb) * sf / s
        b = UPPER_LINK_M * np.cos(theta - pb) * sf / (length * s)
        c = UPPER_LINK_M * np.sin(theta - pa) * sb / s
        d = -UPPER_LINK_M * np.cos(theta - pa) * sb / (length * s)
        det = a * d - b * c
        tf, tb = col(front + "_feedback_torque_Nm"), col(rear + "_feedback_torque_Nm")
        force = (d * tf - b * tb) / det
        moment = (a * tb - c * tf) / det
    phi = (np.pi / 2 - theta + np.pi) % (2 * np.pi) - np.pi
    geometry = (distance > 1e-8) & (height2 > 0) & (abs(s) > 1e-6) & (abs(det) > 1e-8)
    geometry &= np.isfinite(force) & np.isfinite(moment)
    phase = (col("strategy") == 5) & (col("phase") == 3)
    # Each trial's actual phase end defines the preliminary last-two-second window.
    end = col("elapsed_ms")[phase].max() if window_end_ms is None else window_end_ms
    window = phase & (col("elapsed_ms") >= end - 2000) & (col("elapsed_ms") <= end)
    valid_bits = 7 if side == "left" else 11
    valid = (col("valid_mask").astype(int) & valid_bits) == valid_bits
    for motor in (front, rear):
        valid &= (col(motor + "_feedback_age_us") >= 0) & (col(motor + "_feedback_age_us") <= 5000)
    bad = (col("fault_mask") != 0) | ((col("online_can_state_mask").astype(int) & 12) != 0)
    bad |= col("sequence_gap_before") != 0
    # Exclude 20 ms around faults, recovery and gaps, using recorded time.
    times = col("elapsed_ms")
    bad_times = times[bad]
    if len(bad_times):
        lo = np.searchsorted(bad_times, times - 20)
        hi = np.searchsorted(bad_times, times + 20, side="right")
        valid &= lo == hi
    speed = np.maximum(abs(col(front + "_speed_rad_s")), abs(col(rear + "_speed_rad_s")))
    saturated = np.maximum(abs(col(front + "_requested_torque_Nm")), abs(col(rear + "_requested_torque_Nm"))) >= 53.9
    selected = window & valid & geometry & ~saturated & (speed <= speed_limit)
    selected &= (col("layout") == 6117) & (col("reason") == 0) & ((col("state_mask").astype(int) & 3) == 3)
    result = dict(side=side, target_m=target, rows=len(data), window_rows=int(window.sum()),
                  selected_rows=int(selected.sum()), window_end_ms=float(end),
                  recovery_fraction=float(np.mean((col("online_can_state_mask").astype(int) & 12) != 0)),
                  gap_fraction=float(col("sequence_gap_before").sum() / (len(data) + col("sequence_gap_before").sum())),
                  window_speed_p95=float(np.quantile(speed[window], .95)))
    values = dict(length_m=length, phi_rad=phi, axial_N=force, swing_Nm=moment,
                  error_mm=col(side + "_error_mm"), front_angle_rad=col(front + "_angle_rad"),
                  rear_angle_rad=col(rear + "_angle_rad"),
                  front_torque_Nm=col(front + "_feedback_torque_Nm"),
                  rear_torque_Nm=col(rear + "_feedback_torque_Nm"))
    for name, value in values.items():
        if selected.any():
            result.update({name + "_mean": float(value[selected].mean()),
                           name + "_p05": float(np.quantile(value[selected], .05)),
                           name + "_p95": float(np.quantile(value[selected], .95))})
    # Repeated payload values are reported, without treating this count as independent samples.
    feedback = np.column_stack([col(m + suffix)[selected] for m in (front, rear)
                                for suffix in ("_angle_rad", "_speed_rad_s", "_feedback_torque_Nm")])
    result["distinct_feedback_tuples"] = len(np.unique(feedback, axis=0))
    for name, value in (("length_m", length), ("axial_N", force), ("swing_Nm", moment)):
        result[name + "_recompute_max_error"] = float(np.max(abs(value[geometry] - col(side + "_" + name)[geometry])))
    angle_error = (phi - col(side + "_swing_rad") + np.pi) % (2 * np.pi) - np.pi
    result["phi_recompute_max_error"] = float(np.max(abs(angle_error[geometry])))
    return result, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed-limit", type=float, default=.05)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results, previous, previous_target = [], None, None
    with zipfile.ZipFile(args.archive) as archive:
        manifest_name = next(n for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        root = manifest_name.rsplit("/", 1)[0]
        entries = list(csv.DictReader(io.StringIO(archive.read(manifest_name).decode("utf-8-sig"))))
        for entry in sorted(entries, key=lambda e: (float(e["target_m"]), e["side"])):
            raw = archive.read(root + "/" + entry["relative_csv"])
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("CSV hash mismatch: " + entry["relative_csv"])
            data = np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True)
            if len(data) != int(entry["rows"]):
                raise ValueError("CSV row count mismatch")
            target = float(entry["target_m"])
            raw_columns = np.column_stack([data[n] for n in data.dtype.names[:40]])
            if previous_target == target and not np.array_equal(previous, raw_columns):
                raise ValueError("Paired raw channels differ")
            previous, previous_target = raw_columns, target
            result, mask = analyze(data, entry["side"], target, args.speed_limit)
            result["source_csv"] = entry["relative_csv"]
            result["source_sha256"] = entry["sha256"]
            results.append(result)
            np.save(args.output / (entry["side"] + f"_{target:.2f}_mask.npy"), mask)
    with args.archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(archive=str(args.archive.resolve()), archive_sha256=archive_hash,
                  scope="preliminary static motor-load statistics, no spring identification or physics acceptance",
                  machine_parameters=dict(source="handoff 训练端数据交接.md sections 2 and 5",
                                          upper_link_m=UPPER_LINK_M, lower_link_m=LOWER_LINK_M,
                                          front_angle_offset_rad=float(np.pi), rear_angle_offset_rad=0.,
                                          swing_bias_rad=0., torque_source="decoded feedback torque in Nm",
                                          additional_torque_gain=1.,
                                          angle_source="decoded continuous angle with logged zero offset"),
                  speed_limit_rad_s=args.speed_limit, exclusion_radius_ms=20, window_seconds=2,
                  csv_hashes_verified=True, paired_first_40_columns_equal=True, points=results)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "summary.csv").open("w") as stream:
        fields = list(dict.fromkeys(key for result in results for key in result))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for side in ("left", "right"):
        rows = [r for r in results if r["side"] == side and r["selected_rows"]]
        x = np.array([r["length_m_mean"] for r in rows]) * 1000
        for axis, field, label in zip(axes, ("axial_N", "phi_rad", "swing_Nm"),
                                      ("Motor-equivalent axial load (N)", "Swing angle (rad)", "Motor-equivalent swing moment (Nm)")):
            y = np.array([r[field + "_mean"] for r in rows])
            axis.plot(x, y, "o-", label=side)
            axis.fill_between(x, [r[field + "_p05"] for r in rows], [r[field + "_p95"] for r in rows], alpha=.15)
            axis.set(xlabel="Actual leg length (mm)", ylabel=label)
            axis.grid(alpha=.3)
            axis.legend()
    fig.tight_layout()
    fig.savefig(args.output / "static_load.png", dpi=160)
    print(json.dumps(dict(csv_files=len(results), minimum_selected_rows=min(r["selected_rows"] for r in results),
                          maximum_axial_recompute_error=max(r["axial_N_recompute_max_error"] for r in results))))


if __name__ == "__main__":
    main()
