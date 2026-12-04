"""Replay the newer 6118/6120 gas-spring captures with the adopted training load."""
import argparse
import csv
import hashlib
import importlib
import io
import json
from pathlib import Path
import shutil
import zipfile
import zlib

import numpy as np

from scripts.agent.wheelleg_2027.closed_loop_hold import leg_terms
from scripts.agent.wheelleg_2027.compare_spring_resistance import (
    ARTIFACTS, FRICTION, LABELS, make_fixture, plot, replay, report_metrics, split_table,
)
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.replay_no_spring import digest

DURATION_MS = 800
HIPS = ("lf", "lr", "rf", "rr")
SIDES = ("left", "right")
GAINS = (20000., 40000., 75.)
MAP_SOURCE = ARTIFACTS / "20261127-holding-profile-validation/inputs/controller-inputs.npz"


def read_csv(archive, prefix, item):
    path = prefix + "/" + item["relative_csv"].replace("\\", "/")
    raw = archive.read(path)
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError(f"CSV checksum mismatch: {path}")
    data = np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), names=True, delimiter=",")
    if len(data) != int(item["rows"]):
        raise ValueError(f"CSV row count mismatch: {path}")
    return data


def verify_crc(data, ids):
    columns = data.dtype.names[:40]
    raw = np.column_stack([data[col][ids] for col in columns]).astype("<f4")
    for frame in raw:
        expected = int(frame[36]) | (int(frame[37]) << 16)
        b = frame.tobytes()
        if zlib.crc32(b[:144] + bytes(8) + b[152:]) != expected:
            raise ValueError(f"Frame CRC mismatch at sequence {frame[3]:g}")


def prepare(output, archive_path, direction, model, solver):
    source = output / ("retract" if direction == "收腿" else "extend")
    source.mkdir()
    (source / "current_knee_limits").mkdir()
    (source / "current_knee_limits/fixed.mjb").hardlink_to(output / "fixed.mjb")
    cases, skipped = [], []
    index = {}
    with np.load(MAP_SOURCE) as z:
        index.update({k: z[k] for k in ("geometry_length_m", "geometry_motor_map")})
    nq_addresses = [int(solver.model.joint(model.joint(j).name).qposadr[0]) for j in range(model.njnt)]
    with zipfile.ZipFile(archive_path) as archive:
        name = "正式建表清单_40份.csv" if direction == "收腿" else "正式清单_40份.csv"
        manifest = next(n for n in archive.namelist() if n.endswith("/" + name))
        prefix = manifest.rsplit("/", 1)[0]
        listed = list(csv.DictReader(io.StringIO(archive.read(manifest).decode("utf-8-sig"))))
        for target in range(150, 311, 10):
            pair = [next(item for item in listed if item["side"] == side and round(float(item["target_m"]) * 1000) == target)
                    for side in SIDES]
            if not all(item["approved"] == "True" for item in pair):
                raise ValueError(f"Target {target} mm is not approved for use")
            left, right = [read_csv(archive, prefix, item) for item in pair]
            for column in left.dtype.names[:40]:
                np.testing.assert_array_equal(left[column], right[column])
            flags = left["valid_mask"].astype(np.int64)
            ages = np.column_stack([left[f"{hip}_feedback_age_us"] for hip in HIPS])
            phases = ((left["strategy"] == 5) & (left["phase"] == 3) & (left["reason"] == 0)
                      & ((flags & 0x6F) == 0x2F) & ((ages >= 0) & (ages <= 5000)).all(1))
            expected_layout = 6118 if direction == "收腿" else 6120
            if not np.all(left["layout"] == expected_layout) or not np.all(((flags[phases] >> 7) & 1) == (direction == "伸腿")):
                raise ValueError(f"Layout or direction mismatch at {target} mm")
            ms = left["board_ms"].astype(np.int64)
            if (np.diff(ms) <= 0).any() or not phases.any():
                raise ValueError(f"Invalid timeline at {target} mm")
            qualified = ms[phases]
            # 只按观测覆盖定窗。缺失拍单列，保留能覆盖至少90%的末段窗口。
            for stop in qualified[qualified >= qualified[-1] - 100][::-1]:
                ticks = np.arange(stop - DURATION_MS, stop + 1)
                pos = np.searchsorted(ms, ticks)
                observed = (ms[pos] == ticks) & phases[pos]
                gaps = np.diff(qualified[(qualified >= ticks[0]) & (qualified <= stop)])
                if (observed.mean() >= .9 and observed[0] and pos[0] >= 2
                        and np.array_equal(ms[pos[0]-2:pos[0]], ticks[0] + np.array([-2, -1]))
                        and gaps.max(initial=0) <= 12):
                    break
            else:
                skipped.append(dict(target_mm=target, observed_fraction=float(observed.mean()),
                                    max_qualified_gap_ms=int(gaps.max(initial=0))))
                continue
            prior = int(pos[0] - 1)
            rows = pos[observed]
            verify_crc(left, np.unique(np.r_[prior-1, prior, rows]))
            # 缺少整毫秒记录时只保留之前的目标，误差统计再排除非实测采样。
            held = np.searchsorted(ms, ticks, side="right") - 1
            ref, history, initial_i, rms, gains = [], [], [], [], []
            initial = solver.baseline.copy()
            shape_ok = True
            for side, prefix_id, hip_pair, table in zip(SIDES, ("lf", "rf"), (HIPS[:2], HIPS[2:]), (left, right)):
                length, length_speed, axial, jac, request = leg_terms(left, side)
                phi = table[f"{side}_swing_rad"]
                logged_angles = np.column_stack([left[f"{hip}_angle_rad"] for hip in hip_pair])
                logged_speed = np.column_stack([left[f"{hip}_speed_rad_s"] for hip in hip_pair])
                np.testing.assert_allclose(length[rows], table[f"{side}_length_m"][rows], atol=1e-7, rtol=0.)
                err = left[f"{side}_target_m"] - length
                e_phi = -phi
                speed_error = np.clip(22.5 * e_phi + 7.5 * (e_phi - np.roll(e_phi, 1)), -10, 10)
                speed_error -= (jac[:, :, 1] * logged_speed).sum(1)
                swing = np.clip(2.5 * speed_error + 2.5 * (speed_error - np.roll(speed_error, 1)), -50, 50)
                kp, ki, kd = GAINS
                pd = kp * err - kd * length_speed
                integral_name = f"{side}_integral_force_N"
                integral = left[integral_name] if integral_name in left.dtype.names else axial - pd
                contiguous = rows[(ms[rows] - ms[rows - 1] == 1) & (ms[rows - 1] - ms[rows - 2] == 1)]
                check_force = pd[contiguous] + integral[contiguous-1] + ki * err[contiguous] * .001
                rebuilt = jac[contiguous, :, 0] * check_force[:, None] + jac[contiguous, :, 1] * swing[contiguous, None]
                error_rms = float(np.sqrt(np.mean((rebuilt - request[contiguous])**2)))
                rms.append(error_rms)
                if error_rms > .06:
                    raise ValueError(f"Controller audit failed {direction} {target} {side}: {error_rms:.4f} Nm")
                solved = solver.solve(side, logged_angles[pos[0]])
                shape_ok &= not solved["limits"]
                for suffix in ("0", "00", "1", "01", "02", "03"):
                    j = int(solver.model.joint(prefix_id + suffix).qposadr[0])
                    initial[j] = solver.data.qpos[j]
                for suffix in ("spring1_joint", "spring2_joint"):
                    j = int(solver.model.joint(side + "_" + suffix).qposadr[0])
                    initial[j] = solver.data.qpos[j]
                ref.append(np.column_stack((length[held[::20]], phi[held[::20]])))
                history.append([e_phi[prior], speed_error[prior]])
                initial_i.append(integral[prior])
                gains.append(GAINS)
            if not shape_ok:
                skipped.append(dict(target_mm=target, reason="initial reference exceeds CAD limits"))
                continue
            cases.append(dict(target_mm=target, log_window_s=[float(left["elapsed_ms"][pos[0]]/1000), float(left["elapsed_ms"][pos[-1]]/1000)],
                              csv_sha256=[item["sha256"] for item in pair], observed_fraction=float(observed.mean()), reconstruction_rmse_Nm=rms))
            fields = dict(initial_qpos=initial[nq_addresses], initial_integral_N=initial_i, gains=gains,
                          swing_history=history, initial_log_angles=np.array([left[f"{hip}_angle_rad"][pos[0]] for hip in HIPS]).reshape(2, 2),
                          reference_pose=np.stack(ref, axis=1), score_mask=observed[::20],
                          target_m=np.column_stack([left[f"{side}_target_m"][held] for side in SIDES]),
                          feedback_age_us=ages[held],
                          feedback_valid=((flags[held] & 15) == 15) & (ages[held].max(1) <= 5000))
            for label in ("request", "feedback"):
                fields[f"real_torque_{label}"] = np.column_stack([left[f"{hip}_{'requested' if label == 'request' else 'feedback'}_torque_Nm"][held] for hip in HIPS])
            index.update({f"c{len(cases)-1}_{k}": np.asarray(v) for k, v in fields.items()})
    np.savez_compressed(source / "controller-inputs.npz", **index)
    description = dict(cases=cases, skipped=skipped, direction=direction, swing_cascade=True,
                       duration_s=DURATION_MS/1000, position_resolution_rad=2*3.14159/65535,
                       controller_gain=dict(kp=GAINS[0], ki=GAINS[1], kd=GAINS[2]),
                       archive=str(archive_path), archive_sha256=digest(archive_path))
    (source / "controller.json").write_text(json.dumps(description, ensure_ascii=False, indent=2) + "\n")
    return source, description


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retract", type=Path, required=True)
    p.add_argument("--extend", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    import warp as wp
    wp.init()
    robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    runtime = importlib.import_module("ct_mjlab.envs.2027_wheelleg.hip_resistance")
    model = make_fixture(output, robot, 2)
    solver = StaticGeometry()
    fit = json.loads(FRICTION.read_text())
    split = split_table(spring, fit)
    if digest(runtime.RESISTANCE_PATH) != runtime.parameter_record()["sha256"]:
        raise ValueError("Runtime profile changed")
    shutil.copyfile(runtime.RESISTANCE_PATH, output / runtime.RESISTANCE_PATH.name)
    report = dict(spring_model=spring.parameter_record(), left_hip_resistance=runtime.parameter_record(),
                  reference="20261127 6118/6120 with-spring captures, withheld from resistance and 20261126 radial table",
                  training_updates=0, physics_dt_s=.0005, control_dt_s=.001,
                  measured_torque_feedforward=False, windows={})
    for name, value, path in (("retract", "收腿", args.retract), ("extend", "伸腿", args.extend)):
        source, meta = prepare(output, path, value, model, solver)
        keep = {c["target_mm"] for c in meta["cases"]}
        print(name, len(keep), "physical targets", meta["skipped"], flush=True)
        if not keep:
            raise ValueError(f"No eligible {name} validation windows")
        cases, data, errors, checks = replay(model, source, keep, spring, fit, split, 2)
        metrics = report_metrics(cases, data, errors, labels=LABELS[:2])
        plot(output, name, cases, data, metrics, labels=LABELS[:2])
        np.savez_compressed(output / f"{name}_trace.npz", **data)
        report["windows"][name] = dict(metrics, log=meta, checks=checks)
        print(json.dumps(dict(name=name, aggregate=metrics["aggregate"], checks=checks), ensure_ascii=False, indent=2), flush=True)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
