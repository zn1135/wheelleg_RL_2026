"""CAD kinematic/static comparison of 6117 holding loads, without time stepping."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares

from ct_mjlab.envs.chuanliantui.model import _SIDES

robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")


def foot_position(angles):
    front, rear = angles + np.array([np.pi, 0.])
    a = .21 * np.array([np.cos(front), np.sin(front)])
    b = .21 * np.array([np.cos(rear), np.sin(rear)])
    delta = b - a
    n = np.linalg.norm(delta)
    return (a + b) / 2 + np.sqrt(.25 ** 2 - n ** 2 / 4) * np.array([-delta[1], delta[0]]) / n


class StaticGeometry:
    def __init__(self):
        self.model = robot.load_model()
        self.data = mujoco.MjData(self.model)
        pose = robot.standing_pose()
        for name, value in pose.items():
            self.data.qpos[self.model.joint(name).qposadr[0]] = value
        self.baseline = self.data.qpos.copy()

    def solve(self, side, angles, initial=None, active=None):
        model, data = self.model, self.data
        data.qpos[:] = self.baseline
        _, hip, knee, passive, pairs, _ = next(row for row in _SIDES if row[0] == side)
        names = [hip, passive[0], knee, *passive[1:]]
        addresses = [int(model.joint(n).qposadr[0]) for n in names]
        if initial is not None:
            data.qpos[addresses] = initial
        target = foot_position(angles)
        hip_origin = model.body(hip).pos.copy()
        prefix = hip[:2]

        def residual(values):
            data.qpos[solve_addresses] = values
            mujoco.mj_kinematics(model, data)
            closure = np.concatenate([(data.site(a).xpos - data.site(b).xpos)[[0, 2]] for a, b in pairs])
            if active is not None:
                return closure
            foot = data.body(prefix + "wheel").xpos - hip_origin
            return np.r_[closure, foot[[0, 2]] - target * [1, -1]]

        solve_addresses = addresses
        if active is not None:
            data.qpos[addresses[:2]] = active
            solve_addresses = addresses[2:]
        # Diagnostic solves may exceed asset limits, which are reported explicitly.
        result = least_squares(residual, data.qpos[solve_addresses],
                               xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=500)
        error = float(np.max(abs(residual(result.x))))
        if not result.success or error > 1e-8:
            raise ValueError(f"{side} closure/foot solve failed: {error}")
        robot.solve_springs(model, data)
        mujoco.mj_comPos(model, data)
        gap = robot.closed_chain_residual(model, data)
        if gap > 1e-8:
            raise ValueError(f"{side} full closure failed: {gap}")
        # Potential energy derivatives give holding torque for a fixed chassis.
        com = data.xipos.copy()
        spring = float(data.qpos[model.joint(side + "_spring2_joint").qposadr[0]])
        limits = []
        for name in names:
            joint = model.joint(name)
            value = float(data.qpos[joint.qposadr[0]])
            if joint.limited and not joint.range[0] <= value <= joint.range[1]:
                limits.append(dict(joint=name, value=value, range=joint.range.tolist()))
        return dict(q=data.qpos[addresses].copy(), spring=spring, com=com,
                    closure_m=gap, limits=limits, knee=float(data.qpos[addresses[2]]),
                    foot=data.body(prefix + "wheel").xpos[[0, 2]].copy() - hip_origin[[0, 2]])

    def derivatives(self, side, angles, pose, epsilon):
        sign = 1 if side == "left" else -1
        spring_derivatives, gravity_derivatives = [], []
        for axis in range(2):
            perturbation = np.eye(2)[axis] * epsilon
            minus = self.solve(side, angles, pose["q"], pose["q"][:2] - sign * perturbation)
            plus = self.solve(side, angles, pose["q"], pose["q"][:2] + sign * perturbation)
            spring_derivatives.append((plus["spring"] - minus["spring"]) / (2 * epsilon))
            # Pitch sensitivity uses a rotated gravity direction in the chassis frame.
            dz = (plus["com"] - minus["com"]) / (2 * epsilon)
            gravity_derivatives.append([float(np.sum(self.model.body_mass *
                (dz[:, 2] * np.cos(pitch) - dz[:, 0] * np.sin(pitch))) * 9.81)
                for pitch in np.deg2rad([-10., 0., 10.])])
        return np.array(spring_derivatives), np.array(gravity_derivatives).T


def fit_models(rows):
    length = np.array([r["spring_coordinate_m"] for r in rows])
    force = np.array([r["inferred_force_N"] for r in rows])
    reference = float(length.mean())
    output = {}
    for name, columns in (("constant", 1), ("linear_compression", 2)):
        x = np.column_stack([np.ones(len(rows)), reference - length])[:, :columns]
        coefficients = np.linalg.lstsq(x, force, rcond=None)[0]
        loo_force = np.array([x[i] @ np.linalg.lstsq(np.delete(x, i, 0), np.delete(force, i), rcond=None)[0]
                              for i in range(len(rows))])
        measured = np.array([r["measured_h7_torque_Nm"] for r in rows])
        gravity = np.array([r["gravity_holding_Nm"] for r in rows])
        jacobian = np.array([r["spring_derivative_m_per_rad"] for r in rows])
        prediction = gravity - jacobian * loo_force[:, None]
        output[name] = dict(reference_slide_m=reference, coefficients=coefficients.tolist(),
                            leave_one_trial_out_torque_rmse_Nm=float(np.sqrt(np.mean((prediction - measured) ** 2))),
                            force_rmse_N=float(np.sqrt(np.mean((loo_force - force) ** 2))))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = json.loads(args.statistics.read_text())
    solver = StaticGeometry()
    matched_poses = []
    for point in source["points"]:
        side = point["side"]
        sign = 1 if side == "left" else -1
        angles = np.array([point["front_angle_rad_mean"], point["rear_angle_rad_mean"]])
        pose = solver.solve(side, angles)
        matched_poses.append(dict(point=point, pose=pose, angles=angles,
                                  offset=pose["q"][:2] - sign * angles))
    # These data-derived offsets diagnose whether a constant encoder map suffices.
    # Endpoint-matching IK alone cannot establish the real motor coordinates.
    offsets = {side: np.mean([r["offset"] for r in matched_poses if r["point"]["side"] == side], axis=0)
               for side in ("left", "right")}
    rows = []
    derivative_jac_error = 0.
    derivative_gravity_error = 0.
    for matched in matched_poses:
        point, endpoint_pose, angles = matched["point"], matched["pose"], matched["angles"]
        side = point["side"]
        sign = 1 if side == "left" else -1
        active = sign * angles + offsets[side]
        pose = solver.solve(side, angles, endpoint_pose["q"], active)
        jac, gravity = solver.derivatives(side, angles, pose, 1e-5)
        check_jac, check_gravity = solver.derivatives(side, angles, pose, 5e-6)
        derivative_jac_error = max(derivative_jac_error, float(np.max(abs(jac - check_jac))))
        derivative_gravity_error = max(derivative_gravity_error, float(np.max(abs(gravity - check_gravity))))
        if np.max(abs(jac - check_jac)) > 1e-6 or np.max(abs(gravity - check_gravity)) > 1e-4:
            raise ValueError("Static derivative did not converge")
        measured = np.array([point["front_torque_Nm_mean"], point["rear_torque_Nm_mean"]])
        inferred = (gravity - measured) @ jac / (jac @ jac)
        residual = gravity[1] - jac * inferred[1] - measured
        rows.append(dict(side=side, target_m=point["target_m"],
                         cad_motor_q_rad=pose["q"][:2].tolist(),
                         endpoint_ik_offset_rad=matched["offset"].tolist(),
                         endpoint_ik_limit_violations=endpoint_pose["limits"],
                         constant_mapping_foot_error_mm=((pose["foot"] - foot_position(angles) * [1, -1]) * 1000).tolist(),
                         knee_rad=pose["knee"], limit_violations=pose["limits"],
                         closure_m=pose["closure_m"], spring_coordinate_m=pose["spring"],
                         spring_derivative_m_per_rad=jac.tolist(), gravity_holding_Nm=gravity[1].tolist(),
                         measured_h7_torque_Nm=measured.tolist(), inferred_force_N=float(inferred[1]),
                         inferred_force_pitch_minus10_zero_plus10_N=inferred.tolist(),
                         joint_residual_Nm=residual.tolist(),
                         nominal400_residual_Nm=(gravity[1] - jac * 400 - measured).tolist()))
    models = {side: fit_models([r for r in rows if r["side"] == side]) for side in ("left", "right")}
    mapping = {side: dict(offset_rad=offsets[side].tolist(),
                         endpoint_ik_offset_span_rad=np.ptp([r["offset"] for r in matched_poses
                                                            if r["point"]["side"] == side], axis=0).tolist(),
                         max_foot_error_mm=max(np.linalg.norm(r["constant_mapping_foot_error_mm"])
                                               for r in rows if r["side"] == side))
               for side in ("left", "right")}
    report = dict(scope="CAD static identification candidate, zero integration/learning, hardware mapping unconfirmed",
                  assumptions=["fixed chassis at zero roll/pitch for nominal gravity", "current CAD mass and COM",
                               "H7 planar geometry and CAD share +X forward and downward planar Y",
                               "constant signed angle map fitted to endpoint IK across all 20 lengths",
                               "torque polarity follows virtual work with that assumed constant map",
                               "static friction and motor torque bias absorbed in equivalent force/residual"],
                  input_report_sha256=hashlib.sha256(args.statistics.read_bytes()).hexdigest(),
                  model_xml_sha256=hashlib.sha256(robot.MODEL_XML.read_bytes()).hexdigest(),
                  mapping=mapping, mapping_hardware_verified=False,
                  training_ready=False,
                  derivative_check=dict(epsilon_rad=[1e-5, 5e-6],
                                        max_jacobian_difference_m_per_rad=derivative_jac_error,
                                        max_gravity_torque_difference_Nm=derivative_gravity_error),
                  validation_scope="Curve leave-one-trial-out conditional on the map estimated using all lengths",
                  points=rows, fitted_models=models)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for side in ("left", "right"):
        selected = [r for r in rows if r["side"] == side]
        x = [r["target_m"] * 1000 for r in selected]
        axes[0].plot(x, [r["inferred_force_N"] for r in selected], "o-", label=side)
        axes[1].plot(x, [np.linalg.norm(r["joint_residual_Nm"]) for r in selected], "o-", label=side)
        axes[2].plot(x, [np.linalg.norm(r["constant_mapping_foot_error_mm"]) for r in selected], "o-", label=side)
    axes[0].axhline(400, color="gray", linestyle="--", label="current 400 N")
    axes[0].set(ylabel="CAD-equivalent thrust (N)")
    axes[1].set(ylabel="Two-hip residual norm (Nm)")
    axes[2].set(ylabel="CAD vs H7 foot-position difference (mm)")
    fig.suptitle("Diagnostic candidate with a data-estimated constant motor map and level chassis")
    for axis in axes:
        axis.set(xlabel="Target leg length (mm)")
        axis.grid(alpha=.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(args.output / "static_fit.png", dpi=160)
    print(json.dumps(models, indent=2))


if __name__ == "__main__":
    main()
