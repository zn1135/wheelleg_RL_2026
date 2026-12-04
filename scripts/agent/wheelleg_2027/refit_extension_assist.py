"""Fit a left spring extension branch on selected lengths, then compare on Warp."""
import argparse
import csv
import importlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import mujoco
import numpy as np

from scripts.agent.wheelleg_2027.analyze_no_spring import local_slope
from scripts.agent.wheelleg_2027.compare_spring_resistance import (
    ARTIFACTS, FRICTION, plot, replay, report_metrics, split_table,
)
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_no_spring import digest
from scripts.agent.wheelleg_2027.validate_adopted_spring_resistance import read_csv

PRIOR = ARTIFACTS / "20261128-left-resistance-heldout-02"
SOURCE = PRIOR / "extend"
HELD_TARGETS_MM = (170, 200, 220, 260, 290)
BRANCHES = ("原助力表＋左髋阻力", "重拟伸腿助力＋同一阻力")


def approach_directions(meta):
    path = Path(meta["archive"])
    if digest(path) != meta["archive_sha256"]:
        raise ValueError("Extension archive identity changed")
    rows = []
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("/正式清单_40份.csv"))
        prefix = name.rsplit("/", 1)[0]
        manifest = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
        for case in meta["cases"]:
            target = case["target_mm"]
            item = next(r for r in manifest if r["side"] == "left" and round(float(r["target_m"]) * 1000) == target)
            if item["sha256"] != case["csv_sha256"][0]:
                raise ValueError(f"Previously scored log changed at {target} mm")
            data = read_csv(archive, prefix, item)
            move = (data["strategy"] == 5) & np.isin(data["phase"], [7, 9])
            command = data["left_target_m"][move]
            delta = command[-1] - command[0]
            if abs(delta) < .002 or not np.all(np.diff(command) * np.sign(delta) >= -1e-6):
                raise ValueError(f"Approach direction ambiguous for {target} mm")
            rows.append(dict(target_mm=target, command_start_mm=float(command[0] * 1000),
                             command_end_mm=float(command[-1] * 1000), extension=bool(delta > 0),
                             phase_ids=np.unique(data["phase"][move]).astype(int).tolist()))
    return rows


def apparent_force(length, swing, feedback, time, solver, friction, *, side="left"):
    angles = np.array([angles_at(l, p) for l, p in zip(length, swing)])
    hip_speed = local_slope(time, angles, .12)
    length_speed = local_slope(time, length, .12)
    # 沿用训练阻力查表和零速换向规则，速度由实测位置斜率估算。
    extending = True
    estimated_torque = np.zeros_like(hip_speed)
    if friction is not None:
        deadband = friction["length_rate_deadband_m_s"]
        for i, (l, rate) in enumerate(zip(length, length_speed)):
            if abs(rate) > deadband:
                extending = rate > 0
            table = friction["directions"]["extend" if extending else "retract"]
            amplitude = [np.interp(l, friction["length_m"], table[hip + "_coulomb_Nm"])
                         for hip in ("front", "rear")]
            v = hip_speed[i]
            estimated_torque[i] = (-np.asarray(amplitude) * np.tanh(v / friction["velocity_smoothing_rad_s"])
                                   - np.asarray(friction["viscous_Nms_rad"]) * v)

    eps = 5e-6
    l, p = float(length.mean()), float(swing.mean())
    pose = solver.solve(side, angles_at(l, p))["q"]
    com_minus = solver.solve(side, angles_at(l - eps, p), pose)["com"]
    com_plus = solver.solve(side, angles_at(l + eps, p), pose)["com"]
    gravity = 9.81 * np.dot(solver.model.body_mass, com_plus[:, 2] - com_minus[:, 2]) / (2 * eps)
    plus = np.array([angles_at(x + eps, p) for x in length])
    minus = np.array([angles_at(x - eps, p) for x in length])
    # 固定摆角时用虚功把髋矩换算为每米腿长对应的径向力。
    dq_dlength = (plus - minus) / (2 * eps)
    motor_axial = (dq_dlength * feedback).sum(1)
    friction_axial = (dq_dlength * estimated_torque).sum(1)
    apparent = gravity - motor_axial - friction_axial
    return dict(length_m=l, swing_rad=p, gravity_holding_N=float(gravity),
                mean_feedback_axial_N=float(motor_axial.mean()), mean_friction_axial_N=float(friction_axial.mean()),
                estimated_assist_N=float(apparent.mean()), temporal_std_assist_N=float(apparent.std()),
                scored_samples=len(time))


def fit_table(rows):
    grid = np.arange(150, 311, 10) / 1000.
    train = [row for row in rows if row["split"] == "fit"]
    x = np.array([r["length_m"] for r in train])
    y = np.array([r["estimated_assist_N"] for r in train])
    design = np.column_stack([np.interp(x, grid, basis) for basis in np.eye(len(grid))])
    second = np.diff(np.eye(len(grid)), n=2, axis=0)

    def solve(mask, smoothing):
        return np.linalg.lstsq(
            np.vstack((design[mask], np.sqrt(smoothing) * second)),
            np.r_[y[mask], np.zeros(len(second))], rcond=None)[0]

    # 平滑强度只由拟合组留一点评估，端点不进入内插复验。
    all_rows = np.ones(len(train), dtype=bool)
    cv = []
    for smoothing in (.05, .2, 1., 5., 25.):
        errors = []
        for i in range(1, len(train)-1):
            weight = all_rows.copy()
            weight[i] = False
            errors.append(float(design[i] @ solve(weight, smoothing) - y[i]))
        cv.append(dict(smoothing=smoothing, leave_one_fit_point_rmse_N=float(np.sqrt(np.mean(np.square(errors))))))
    best = min(cv, key=lambda item: item["leave_one_fit_point_rmse_N"])
    assist = solve(all_rows, best["smoothing"])
    if not np.isfinite(assist).all() or (assist <= 0).any():
        raise ValueError("Spring must provide positive equivalent extension assist")
    return np.column_stack((grid, assist)), best, cv


def summary_plot(output, old, table, rows, *, side_label="左腿"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    ax.plot(old[:, 0] * 1000, old[:, 1], color="#777777", label="原助力表")
    ax.plot(table[:, 0] * 1000, table[:, 1], color="#377eb8", label="重拟伸腿助力表")
    for split, label, marker, color in (("fit", "实机反算 · 拟合点", "o", "#377eb8"),
                                         ("held_lengths", "实机反算 · 留出点", "D", "#d97628")):
        entries = [row for row in rows if row["split"] == split]
        ax.scatter([row["length_m"] * 1000 for row in entries],
                   [row["estimated_assist_N"] for row in entries], marker=marker, color=color, s=30, label=label)
    ax.set(xlabel="实际腿长 / mm", ylabel="等效伸腿助力 / N", xlim=(145, 315), title=f"带弹簧{side_label} · 伸腿后近静止保持")
    ax.grid(alpha=.22)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "extension_assist.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)

    import warp as wp
    wp.init()
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    runtime = importlib.import_module("ct_mjlab.envs.2027_wheelleg.hip_resistance")
    prior_report = json.loads((PRIOR / "report.json").read_text())
    meta = json.loads((SOURCE / "controller.json").read_text())
    approach = approach_directions(meta)
    actual_extension = {row["target_mm"] for row in approach if row["extension"]}
    frozen_resistance = runtime.parameter_record()
    frozen_spring = spring.parameter_record()
    if (frozen_resistance != prior_report["left_hip_resistance"] or frozen_spring != prior_report["spring_model"]
            or meta["direction"] != "伸腿"):
        raise ValueError("Prior replay used a different spring or resistance identity")
    friction = json.loads(runtime.RESISTANCE_PATH.read_text())
    old = np.array(json.loads(spring.TABLE_PATH.read_text())["sides"]["left"]["rows"])
    solver = StaticGeometry()
    rows = []
    trace_path = PRIOR / "extend_trace.npz"
    with np.load(trace_path) as z:
        observed, feedback, mask, time = (z[k] for k in ("observed_pose", "logged_feedback_Nm", "score_mask", "time_s"))
    for i, case in enumerate(meta["cases"]):
        valid = mask[:, i]
        target = case["target_mm"]
        if target not in actual_extension:
            continue
        row = apparent_force(*observed[valid, i, 0].T, feedback[valid, i, :2], time[valid], solver, friction)
        rows.append(dict(target_mm=target, split="held_lengths" if target in HELD_TARGETS_MM else "fit", **row))
    if len(rows) != len(actual_extension) or not set(HELD_TARGETS_MM).issubset(actual_extension):
        raise ValueError("Unexpected validation target list")

    table, selected, cv = fit_table(rows)
    profile = dict(left_extension_assist=table.tolist(), side="left", direction="extend",
                   columns=["leg_length_m", "equivalent_radial_assist_N"],
                   fit="second-difference regularization over 10 mm knots, piecewise linear evaluation, endpoint clamp",
                   selected_cv=selected, cv=cv, observations=rows, frozen_resistance=frozen_resistance,
                   source_trace_sha256=digest(trace_path), source_archive_sha256=meta["archive_sha256"],
                   held_lengths_mm=list(HELD_TARGETS_MM), approach_directions=approach,
                   excluded_nonextension_targets_mm=[r["target_mm"] for r in approach if not r["extension"]],
                   purpose="isolated spring-hold comparison")
    (output / "candidate_extension_assist.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n")
    summary_plot(output, old, table, rows)

    model = mujoco.MjModel.from_binary_path(str(SOURCE / "current_knee_limits/fixed.mjb"))
    if not np.isclose(model.opt.timestep, .0005, rtol=0., atol=1e-12):
        raise ValueError("Reference physics timestep changed")
    split = split_table(spring, json.loads(FRICTION.read_text()))
    cases, data, errors, checks = replay(model, SOURCE, {r["target_mm"] for r in rows}, spring,
                                         json.loads(FRICTION.read_text()), split, 2, extension_assist=table)
    metrics = report_metrics(cases, data, errors, labels=BRANCHES)
    held = np.array([case["target_mm"] in HELD_TARGETS_MM for case in cases])
    subsets = {}
    for name, which in (("fit", ~held), ("held_lengths", held)):
        by_target = np.sqrt(np.nanmean(errors[:, which]**2, axis=0))
        summary = np.sqrt(np.mean(by_target**2, axis=0))
        subsets[name] = dict(
            target_mm=[case["target_mm"] for case, take in zip(cases, which) if take],
            aggregate={label: dict(zip(("length_mm", "swing_deg", "front_request_Nm", "rear_request_Nm"), arr.tolist()))
                       for label, arr in zip(BRANCHES, summary)},
            pose_pass_counts=((by_target[..., 0] <= 1) & (by_target[..., 1] <= .5)).sum(0).tolist())
    np.savez_compressed(output / "extend_trace.npz", **data)
    plot(output, "extend", cases, data, metrics, labels=BRANCHES)
    shutil.copyfile(runtime.RESISTANCE_PATH, output / runtime.RESISTANCE_PATH.name)
    np.testing.assert_array_equal(data["poses"][0, :, 0], data["poses"][0, :, 1])
    np.testing.assert_array_equal(data["friction_cad_Nm"][0, :, 0], data["friction_cad_Nm"][0, :, 1])
    if runtime.parameter_record() != frozen_resistance or spring.parameter_record() != frozen_spring:
        raise ValueError("Production physics identity changed during diagnostic replay")
    result = dict(groups=subsets, metrics=metrics, checks=checks, frozen_resistance=frozen_resistance,
                  original_spring=frozen_spring, candidate_sha256=digest(output / "candidate_extension_assist.json"),
                  source_controller=meta["controller_gain"], source_controller_sha256=digest(SOURCE / "controller.json"),
                  source_inputs_sha256=digest(SOURCE / "controller-inputs.npz"), torch_physics="MuJoCo Warp CUDA",
                  physics_dt_s=.0005, control_dt_s=.001, training_updates=0,
                  uncertainty="Length holdout within the same already inspected 6120 capture; independent hardware repeat pending.")
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(groups=subsets, checks=checks), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
