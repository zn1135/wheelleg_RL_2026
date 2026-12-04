"""Fit the right spring from right-leg feedback and compare both extension tables on Warp."""
import argparse
import importlib
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.agent.wheelleg_2027.compare_spring_resistance import ARTIFACTS, FRICTION, replay, split_table
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.refit_extension_assist import (
    HELD_TARGETS_MM, PRIOR, SOURCE, apparent_force, fit_table, summary_plot,
)
from scripts.agent.wheelleg_2027.replay_no_spring import digest

LEFT_SOURCE = ARTIFACTS / "20261128-extension-assist-refit-02/candidate_extension_assist.json"
METRICS = ("length_mm", "swing_deg", "front_request_Nm", "rear_request_Nm")
LABELS = ("原助力表", "双腿伸腿分表")


def branch_metrics(data, cases):
    error = data["pose"] - data["observed_pose"][:, :, None]
    error[..., 1] = (error[..., 1] + np.pi) % (2 * np.pi) - np.pi
    error *= [1000, 180 / np.pi]
    torque = data["request_Nm"] - data["logged_request_Nm"][:, :, None]
    all_errors = np.concatenate((error, torque.reshape(*error.shape[:4], 2)), axis=-1)
    all_errors[~data["score_mask"]] = np.nan
    by_target = np.sqrt(np.nanmean(all_errors**2, axis=0))
    held = np.array([c["target_mm"] in HELD_TARGETS_MM for c in cases])
    return {
        group: {
            side: {
                label: dict(zip(METRICS, np.sqrt(np.mean(by_target[mask, b, i]**2, axis=0)).tolist()))
                for b, label in enumerate(LABELS)
            }
            for i, side in enumerate(("left", "right"))
        }
        for group, mask in (("all", np.ones_like(held)), ("held_lengths", held))
    }, by_target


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
    baseline = json.loads((PRIOR / "report.json").read_text())
    meta = json.loads((SOURCE / "controller.json").read_text())
    left = json.loads(LEFT_SOURCE.read_text())
    if (left["frozen_resistance"] != runtime.parameter_record()
            or baseline["spring_model"] != spring.parameter_record()
            or left["source_archive_sha256"] != meta["archive_sha256"]):
        raise ValueError("Source profile or data identity changed")
    keep = {row["target_mm"] for row in left["approach_directions"] if row["extension"]}
    solver = StaticGeometry()
    rows = []
    trace_path = PRIOR / "extend_trace.npz"
    with np.load(trace_path) as z:
        observed, feedback, mask, time = (z[k] for k in ("observed_pose", "logged_feedback_Nm", "score_mask", "time_s"))
    for i, case in enumerate(meta["cases"]):
        target = case["target_mm"]
        if target not in keep:
            continue
        valid = mask[:, i]
        force = apparent_force(*observed[valid, i, 1].T, feedback[valid, i, 2:4],
                               time[valid], solver, None, side="right")
        rows.append(dict(target_mm=target, split="held_lengths" if target in HELD_TARGETS_MM else "fit", **force))
    right, best, cv = fit_table(rows)
    profile = dict(side="right", direction="extend", columns=left["columns"],
                   right_extension_assist=right.tolist(), observations=rows, selected_cv=best, cv=cv,
                   held_lengths_mm=list(HELD_TARGETS_MM), source_archive_sha256=meta["archive_sha256"],
                   source_trace_sha256=digest(trace_path), left_extension_sha256=digest(LEFT_SOURCE),
                   right_resistance="original CAD right hip values; no separate bare-leg resistance fitted")
    (output / "candidate_right_extension_assist.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n")

    old = np.array(json.loads(spring.TABLE_PATH.read_text())["sides"]["right"]["rows"])
    summary_plot(output, old, right, rows, side_label="右腿")
    model = mujoco.MjModel.from_binary_path(str(SOURCE / "current_knee_limits/fixed.mjb"))
    fit = json.loads(FRICTION.read_text())
    cases, data, _, checks = replay(model, SOURCE, keep, spring, fit, split_table(spring, fit), 2,
                                    extension_assist=np.array(left["left_extension_assist"]), right_extension_assist=right)
    metrics, by_target = branch_metrics(data, cases)
    np.savez_compressed(output / "trace.npz", **data)
    report = dict(metrics=metrics, targets_mm=[c["target_mm"] for c in cases], held_lengths_mm=list(HELD_TARGETS_MM),
                  per_target_rmse=by_target.tolist(), metric_order=list(METRICS), branch_order=list(LABELS),
                  side_order=["left", "right"], checks=checks, source_controller=meta["controller_gain"],
                  left_extension_sha256=digest(LEFT_SOURCE), right_extension_sha256=digest(output / "candidate_right_extension_assist.json"),
                  source_inputs_sha256=digest(SOURCE / "controller-inputs.npz"), left_hip_resistance=runtime.parameter_record(),
                  scope="with-spring fixed-body held-length comparison in 6120 logs; no RL optimization")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(held_lengths=metrics["held_lengths"], checks=checks), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
