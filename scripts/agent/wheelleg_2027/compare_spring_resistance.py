"""Paired Warp SYSID replays after separating a hypothesized bare-leg resistance."""
import argparse
import importlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.closed_loop_hold import measured_geometry, physical_state
from scripts.agent.wheelleg_2027.release_static_hold import measure
from scripts.agent.wheelleg_2027.replay_no_spring import digest

ARTIFACTS = Path("artifacts/2027_wheelleg")
VALIDATION = ARTIFACTS / "20261127-holding-profile-validation"
WINDOWS = {
    "early_hold": VALIDATION / "inputs",
    "late_hold": ARTIFACTS / "20261127-closed-loop-hold/final",
}
FRICTION = ARTIFACTS / "20261127-no-spring-directional-free/directional-friction-fit.json"
LABELS = ("原滑杆查表", "原表＋左腿阻力", "半扣除＋左腿阻力", "全扣除＋左腿阻力")
FRACTIONS = (0., 0., .5, 1.)
DT = .001
SAMPLE = 20


def interp(knots, values, x):
    x = x.contiguous().clamp(knots[0], knots[-1])
    high = torch.searchsorted(knots, x).clamp(1, len(knots) - 1)
    low = high - 1
    weight = (x - knots[low]) / (knots[high] - knots[low])
    while weight.ndim < values[low].ndim:
        weight = weight.unsqueeze(-1)
    return torch.lerp(values[low], values[high], weight)


def make_fixture(output, robot, substeps):
    # 与悬挂采集一致，固定水平机身并移除碰撞。源 XML 的限位、惯量和电机上限保留。
    tree = ET.parse(robot.MODEL_XML)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str((robot.MODEL_XML.parent / "../meshes").resolve()))
    base = root.find("worldbody/body")
    base.remove(base.find("freejoint"))
    base.set("pos", "0 0 .8")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(DT / substeps), integrator="implicitfast", solver="Newton",
                         iterations="100", tolerance="1e-10", jacobian="dense", cone="elliptic", impratio="10")
    path = output / "fixed.xml"
    tree.write(path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(path))
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    mujoco.mj_saveModel(model, str(output / "fixed.mjb"))
    return model


def split_table(spring, fit):
    left = np.array(json.loads(spring.TABLE_PATH.read_text())["sides"]["left"]["rows"])
    length = left[:, 0]
    retract = fit["directions"]["retract"]
    cf, cr = [np.interp(length, fit["length_m"], retract[f"{hip}_coulomb_Nm"])
              for hip in ("front", "rear")]
    ratio = (.21**2 + length**2 - .25**2) / (.42 * length)
    derivative = -(1 - (.21**2 - .25**2) / length**2) / (.42 * np.sqrt(1 - ratio**2))
    # 收腿时前髋正转、后髋反转。阻力虚功投影到伸腿方向为正。
    radial_resistance = -(cf + cr) * derivative
    corrected = left[:, 1] - radial_resistance
    if np.any(radial_resistance <= 0) or np.any(corrected <= 0):
        raise ValueError("Inconsistent radial resistance sign or spring amplitude")
    return np.column_stack((length, left[:, 1], radial_resistance, corrected))


def replay(model, source, keep, spring, fit, split, substeps, *, extension_assist=None, right_extension_assist=None):
    import warp as wp
    import mujoco_warp as mw

    controller = json.loads((source / "controller.json").read_text())
    adopted = controller.get("swing_cascade", False)
    if extension_assist is not None and (not adopted or controller["direction"] != "伸腿"):
        raise ValueError("Extension assist requires a recorded with-spring extension controller")
    if right_extension_assist is not None and extension_assist is None:
        raise ValueError("Bilateral comparison requires the left extension branch as well")
    fractions_to_test = (0., 0.) if adopted else FRACTIONS
    indexed = [(i, c) for i, c in enumerate(controller["cases"]) if c["target_mm"] in keep]
    count = len(indexed)
    ns = len(fractions_to_test)
    worlds = count * ns
    with np.load(source / "controller-inputs.npz") as archive:
        inputs = {key: archive[key] for key in archive.files}
    take = lambda key: [inputs[f"c{i}_{key}"] for i, _ in indexed]
    repeat = lambda key: np.repeat(take(key), ns, axis=0).astype(np.float32)
    series = lambda key: np.repeat(np.stack(take(key), axis=1), ns, axis=1)
    initial = repeat("initial_qpos")
    steps = len(take("target_m")[0]) - 1
    base = mujoco.MjModel.from_binary_path(str(source / "current_knee_limits/fixed.mjb"))
    if [model.joint(i).name for i in range(model.njnt)] != [base.joint(i).name for i in range(base.njnt)]:
        raise ValueError("Fixed fixture joint order changed")
    if steps % SAMPLE or initial.shape[1] != model.nq:
        raise ValueError("Unexpected source sample grid or model dimensions")
    hips = ("lf0", "lf00", "rf0", "rf00")
    active = [int(model.joint(name).dofadr[0]) for name in hips]
    motors = [model.actuator(name + "_motor").id for name in hips]
    spring_ids = [model.actuator(side + "_gas_spring_motor").id for side in ("left", "right")]
    hip_q = [int(model.joint(name).qposadr[0]) for name in hips[::2]]
    hip_v = active[::2]
    knee_v = [int(model.joint(name).dofadr[0]) for name in ("lf1", "rf1")]
    knee_pos = [int(model.joint(name).qposadr[0]) for name in ("lf1", "rf1")]
    knee_limit = [model.joint(name).range.copy() for name in ("lf1", "rf1")]
    if model.dof_frictionloss[active].any() or model.dof_damping[active].any():
        raise ValueError("Source hip resistance changed since calibration")
    if not np.array_equal(model.actuator_forcerange[motors], np.tile([-40., 40.], (4, 1))):
        raise ValueError("Training hip effort bounds changed")
    with wp.ScopedDevice("cuda:0"):
        gm = mw.put_model(model)
        gd = mw.put_data(model, mujoco.MjData(model), nworld=worlds, nconmax=16, njmax=128)
        q, v, ctrl = map(wp.to_torch, (gd.qpos, gd.qvel, gd.ctrl))
        external = wp.to_torch(gd.qfrc_applied)
        device = q.device
        lookup = spring.GasSpringLookup(model, device, prefix="")
        as_gpu = lambda data, dtype=torch.float32: torch.as_tensor(data, dtype=dtype, device=device)
        kp, ki, kd = as_gpu(repeat("gains")).unbind(2)
        integral = as_gpu(repeat("initial_integral_N"))
        origin = as_gpu(repeat("initial_log_angles"))
        target = as_gpu(series("target_m"))
        ages = as_gpu(series("feedback_age_us")).reshape(-1, worlds, 2, 2)
        valid = as_gpu(series("feedback_valid"), torch.bool)
        fractions = as_gpu(np.tile(fractions_to_test, count))
        enabled = as_gpu(np.tile([extension_assist is not None] + [True] * (ns - 1), count), torch.bool)
        if extension_assist is not None:
            assist_length = as_gpu(extension_assist[:, 0])
            assist_force = as_gpu(extension_assist[:, 1])
        if right_extension_assist is not None:
            right_assist_length = as_gpu(right_extension_assist[:, 0])
            right_assist_force = as_gpu(right_extension_assist[:, 1])
        friction_length = as_gpu(fit["length_m"])
        friction_table = [as_gpu(np.column_stack([fit["directions"][direction][f"{hip}_coulomb_Nm"]
                                                   for hip in ("front", "rear")])) for direction in ("retract", "extend")]
        viscous = as_gpu(fit["viscous_Nms_rad"])
        split_x, split_r = as_gpu(split[:, 0]), as_gpu(split[:, 2])
        map_x, map_table = as_gpu(inputs["geometry_length_m"]), as_gpu(inputs["geometry_motor_map"])
        direction = torch.zeros(worlds, dtype=torch.bool, device=device)
        if adopted:
            runtime = importlib.import_module("ct_mjlab.envs.2027_wheelleg.hip_resistance")
            left_resistance = runtime.LeftHipResistance(model, device, worlds, prefix="")
            left_resistance.extending.fill_(controller["direction"] == "伸腿")
            angle_error, speed_error = as_gpu(repeat("swing_history")).unbind(1)
        wi = torch.arange(worlds, device=device)[:, None, None]
        si = torch.arange(2, device=device)[None, :, None]
        ji = torch.arange(2, device=device)[None, None, :]
        last_request = torch.zeros((worlds, 2, 2), device=device)
        q_frames, torque_frames, slider_frames, resistance_frames, integral_frames = [], [], [], [], []
        clamp_count = torch.zeros((worlds, 4), dtype=torch.int32, device=device)
        max_torque_error = torch.zeros((), device=device)
        max_slider_error = torch.zeros((), device=device)
        power_max = torch.zeros((), device=device)
        baseline_slider_delta = torch.zeros((), device=device)
        right_delta = torch.zeros((), device=device)

        gd.qpos.assign(initial)
        mw.forward(gm, gd)
        with wp.ScopedCapture() as capture:
            mw.step(gm, gd)
        gd.qpos.assign(initial)
        gd.qvel.zero_()
        gd.time.zero_()
        gd.qacc_warmstart.zero_()
        mw.forward(gm, gd)
        seed = physical_state(q, v, lookup, hip_q, hip_v, knee_v)
        history_q = seed[3].repeat(6, 1, 1, 1)
        history_v = seed[4].repeat(6, 1, 1, 1)

        for step in range(steps + 1):
            length, rate, _, angles, omega = physical_state(q, v, lookup, hip_q, hip_v, knee_v)
            slot = step % 6
            history_q[slot] = angles
            history_v[slot] = omega
            delay = torch.round(ages[step] / 1000).long().clamp(0, 5)
            slots = (slot - delay) % 6
            delayed_q = history_q[slots, wi, si, ji]
            delayed_v = history_v[slots, wi, si, ji]
            angle_resolution = controller.get("position_resolution_rad", 25 / 65535)
            sensed_q = origin + torch.round((delayed_q - origin) / angle_resolution) * angle_resolution
            sensed_v = torch.floor((delayed_v + 45) / 90 * 4095).clamp(0, 4095) / 4095 * 90 - 45
            sensed_length, sensed_rate, af, ar = measured_geometry(sensed_q, sensed_v)
            error = target[step] - sensed_length
            radial_arm = torch.stack((af, ar), dim=-1)
            pd = kp * error - kd * sensed_rate
            if adopted:
                e = (sensed_q.sum(-1) * .5 + np.pi) % (2 * np.pi) - np.pi
                e_v = (22.5 * e + 7.5 * (e - angle_error)).clamp(-10, 10) + sensed_v.sum(-1) * .5
                swing = (2.5 * e_v + 2.5 * (e_v - speed_error)).clamp(-50, 50)
                angle_error = torch.where(valid[step, :, None], e, angle_error)
                speed_error = torch.where(valid[step, :, None], e_v, speed_error)
                delta = ki * error * DT
                trial = radial_arm * (pd + integral + delta)[:, :, None] - .5 * swing[:, :, None]
                accept = ~((trial.abs() > 50) & (trial * radial_arm * delta[:, :, None] > 0)).any(-1)
                integral = torch.where(valid[step, :, None] & accept, integral + delta, integral)
                request = (radial_arm * (pd + integral)[:, :, None] - .5 * swing[:, :, None]).clamp(-50, 50)
            else:
                if step:
                    integral = torch.where(valid[step, :, None], integral + ki * error * DT, integral)
                request = (radial_arm * (pd + integral)[:, :, None]).clamp(-54, 54)
            request = torch.where(valid[step, :, None, None], request, last_request)
            last_request = request

            motor_map = torch.stack([interp(map_x, map_table[:, side], length[:, side])
                                     for side in range(2)], dim=1)
            cad = (motor_map @ request[:, :, :, None]).squeeze(-1).reshape(worlds, 4)
            if adopted:
                cad_speed = v[:, active[:2]]
                friction_cad = left_resistance.force(length[:, 0], rate[:, 0], cad_speed) * enabled[:, None]
                power = (friction_cad * cad_speed).sum(1)
            else:
                direction = torch.where(rate[:, 0] > 1e-4, True, torch.where(rate[:, 0] < -1e-4, False, direction))
                amplitude = torch.where(direction[:, None], interp(friction_length, friction_table[1], length[:, 0]),
                                        interp(friction_length, friction_table[0], length[:, 0]))
                left_speed = omega[:, 0]
                # 阻力始终反向于实际仿真髋速度。右腿沿用原查表和阻力。
                friction = (-amplitude * torch.tanh(left_speed / .005) - viscous * left_speed) * enabled[:, None]
                friction_cad = (motor_map[:, 0] @ friction[:, :, None]).squeeze(-1)
                power = (friction * left_speed).sum(1)
            power_max = torch.maximum(power_max, power.max())

            slider = lookup.force(q[:, lookup.knee_addresses])
            # 原滑杆查表通路保留。扣除项沿同一虚功关系映射到左侧滑杆。
            _, dlength, dslide = lookup.geometry(q[:, lookup.knee_addresses])
            radial = lookup.radial_force(length)
            removed = fractions * interp(split_x, split_r, length[:, 0])
            left_radial = radial[:, 0] - removed
            if extension_assist is not None:
                # 两支路都保留已采用的摩擦，只有第二支路更换左滑杆助力。
                left_radial[1::ns] = interp(assist_length, assist_force, length[1::ns, 0])
            adjusted_left = (left_radial * dlength[:, 0] /
                             dslide[:, 0].clamp_min(1e-6)).clamp(0, spring.FORCE_LIMIT_N)
            baseline_slider_delta = torch.maximum(baseline_slider_delta, (slider[::ns, 0] - adjusted_left[::ns]).abs().max())
            slider[:, 0] = adjusted_left
            if right_extension_assist is not None:
                right_radial = interp(right_assist_length, right_assist_force, length[1::ns, 1])
                slider[1::ns, 1] = (right_radial * dlength[1::ns, 1] /
                                     dslide[1::ns, 1].clamp_min(1e-6)).clamp(0, spring.FORCE_LIMIT_N)
            right = slider[:, 1].reshape(count, ns)
            right_delta = torch.maximum(right_delta, (right - right[:, :1]).abs().max())

            if step % SAMPLE == 0:
                q_frames.append(q.cpu().numpy().copy())
                torque_frames.append(request.reshape(worlds, 4).cpu().numpy())
                slider_frames.append(slider.cpu().numpy().copy())
                resistance_frames.append((friction_cad if adopted else friction).cpu().numpy().copy())
                integral_frames.append(integral.cpu().numpy())
            if step == steps:
                break
            ctrl[:, motors] = cad
            ctrl[:, spring_ids] = slider
            external[:, active[:2]] = friction_cad
            # 固定控制周期，复核时一个控制周期内保持同一输入并加密积分。
            for _ in range(substeps):
                wp.capture_launch(capture.graph)
            actuator = wp.to_torch(gd.actuator_force)
            max_torque_error = torch.maximum(max_torque_error, (actuator[:, motors] - cad.clamp(-40, 40)).abs().max())
            max_slider_error = torch.maximum(max_slider_error, (actuator[:, spring_ids] - slider).abs().max())
            clamp_count += cad.abs() > 40

        checks = dict(maximum_hip_torque_application_error_Nm=float(max_torque_error.cpu()),
                      maximum_slider_force_application_error_N=float(max_slider_error.cpu()),
                      max_baseline_slider_identity_error_N=float(baseline_slider_delta.cpu()),
                      maximum_left_friction_power_W=float(power_max.cpu()),
                      maximum_right_slider_branch_difference_N=float(right_delta.cpu()))
        if max(checks[k] for k in ("maximum_hip_torque_application_error_Nm", "max_baseline_slider_identity_error_N",
                                    "maximum_slider_force_application_error_N")) > .001 or checks["maximum_left_friction_power_W"] > 1e-6:
            raise ValueError(f"GPU force application failed: {checks}")

    frames = len(q_frames)
    poses = np.array(q_frames).reshape(frames, count, ns, model.nq)
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite simulation")
    simulated = measure(model, poses.reshape(-1, model.nq)).reshape(frames, count, ns, 2, 2)
    if adopted:
        observed = np.stack(take("reference_pose"), axis=1)
        observed_q = np.empty((0, model.nq))
    else:
        observed_q = np.stack(take("reference_qpos"), axis=1)
        observed = measure(model, observed_q.reshape(-1, model.nq)).reshape(frames, count, 2, 2)
    predicted = np.array(torque_frames).reshape(frames, count, ns, 4)
    log_request = np.stack(take("real_torque_request"), axis=1)[::SAMPLE]
    log_feedback = np.stack(take("real_torque_feedback"), axis=1)[::SAMPLE]
    q_errors = simulated[:, :, :, 0] - observed[:, :, None, 0]
    q_errors[..., 1] = (q_errors[..., 1] + np.pi) % (2*np.pi) - np.pi
    q_errors *= [1000, 180/np.pi]
    torque_errors = predicted[..., :2] - log_request[:, :, None, :2]
    knee = poses[..., knee_pos[0]]
    knee_near_stop = ((knee < knee_limit[0][0] + .002) | (knee > knee_limit[0][1] - .002)).sum(axis=0)
    data = dict(time_s=np.arange(frames) * SAMPLE * DT, poses=poses, reference_qpos=observed_q,
                pose=simulated, observed_pose=observed, request_Nm=predicted, logged_request_Nm=log_request,
                logged_feedback_Nm=log_feedback, slider_force_N=np.array(slider_frames).reshape(frames, count, ns, 2),
                **{("friction_cad_Nm" if adopted else "friction_log_coords_Nm"):
                   np.array(resistance_frames).reshape(frames, count, ns, 2)},
                integral_N=np.array(integral_frames).reshape(frames, count, ns, 2),
                hip_clip_counts=clamp_count.cpu().numpy().reshape(count, ns, 4),
                left_knee_near_stop_sample_counts=knee_near_stop)
    checks["maximum_right_pose_branch_difference_m_rad"] = abs(simulated[..., 1, :] - simulated[:, :, :1, 1, :]).max(axis=(0, 1, 2)).tolist()
    checks["maximum_right_request_branch_difference_Nm"] = float(abs(predicted[..., 2:] - predicted[:, :, :1, 2:]).max())
    common_metrics = np.concatenate((q_errors, torque_errors), axis=-1)
    if adopted:
        data["score_mask"] = np.stack(take("score_mask"), axis=1)
        common_metrics[np.logical_not(data["score_mask"])] = np.nan
    return [case for _, case in indexed], data, common_metrics, checks


def report_metrics(cases, data, errors, labels=LABELS):
    fields = ("length_mm", "swing_deg", "front_request_Nm", "rear_request_Nm")
    timing = [case["log_window_s"] for case in cases]
    rmse = np.sqrt(np.nanmean(errors**2, axis=0))
    combined = np.sqrt(np.mean(rmse**2, axis=0))
    reference = data["logged_request_Nm"][..., :2]
    feedback = data["logged_feedback_Nm"][..., :2]
    residual = reference - feedback
    if "score_mask" in data:
        residual = residual[data["score_mask"]]
    return dict(
        source_windows_s=timing,
        fit_domain_targets_mm=[c["target_mm"] for c in cases],
        aggregate={label: dict(zip(fields, row.tolist())) for label, row in zip(labels, combined)},
        controller_requests_vs_feedback_rmse_Nm=np.sqrt(np.mean(residual**2, axis=tuple(range(residual.ndim - 1)))).tolist(),
        left_cad_torque_clip_ticks_by_hip=data["hip_clip_counts"][..., :2].sum(0).tolist(),
        left_knee_near_stop_50Hz_samples=data["left_knee_near_stop_sample_counts"].sum(0).tolist(),
        per_target=[dict(target_mm=case["target_mm"],
                         metrics={label: dict(zip(fields, row.tolist())) for label, row in zip(labels, rms)},
                         passes_pose_threshold=[bool(r[0] <= 1 and r[1] <= .5) for r in rms])
                    for case, rms in zip(cases, rmse)],
    )


def plot(output, name, cases, data, metrics, labels=LABELS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False})
    unit = ("腿长 / mm", "摆角 / °", "左前髋请求 / N·m", "左后髋请求 / N·m")
    scale = np.array([1000, 180 / np.pi, 1, 1])
    colors = ("#777777", "#417ab3", "#4e9c72", "#dd7830")
    indices = list(dict.fromkeys(min(range(len(cases)), key=lambda i: abs(cases[i]["target_mm"] - k))
                                for k in (190, 220, 280)))
    fig, axes = plt.subplots(4, len(indices), figsize=(14, 10), sharex="col", squeeze=False)
    t = data["time_s"]
    for col, case_id in enumerate(indices):
        axes[0, col].set_title(f"目标腿长 {cases[case_id]['target_mm']} mm")
        obs = np.column_stack((data["observed_pose"][:, case_id, 0], data["logged_request_Nm"][:, case_id, :2]))
        sim = np.concatenate((data["pose"][:, case_id, :, 0], data["request_Nm"][:, case_id, :, :2]), axis=2)
        for j in range(4):
            ax = axes[j, col]
            ax.plot(t, obs[:, j] * scale[j], label="实机", color="#222222", lw=1.2)
            for b, label in enumerate(labels):
                ax.plot(t, sim[:, b, j] * scale[j], label=label, color=colors[b], lw=1)
            if col == 0:
                ax.set_ylabel(unit[j])
            ax.grid(alpha=.18)
        axes[-1, col].set_xlabel("窗口内时间 / s")
    axes[0, 0].legend(fontsize=7)
    window = {"early_hold": "早段保持", "late_hold": "末段保持", "retract": "收腿后保持", "extend": "伸腿后保持"}[name]
    fig.suptitle(window + " · 带弹簧左腿 GPU 对照")
    fig.tight_layout()
    fig.savefig(output / f"{name}_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    lengths = np.array([c["target_mm"] for c in cases])
    order = lengths.argsort()
    for j, key in enumerate(("length_mm", "swing_deg", "front_request_Nm", "rear_request_Nm")):
        ax = axes.flat[j]
        for b, label in enumerate(labels):
            values = np.array([c["metrics"][label][key] for c in metrics["per_target"]])
            ax.plot(lengths[order], values[order], "o-", ms=3, color=colors[b], label=label)
        ax.set(xlabel="目标腿长 / mm", ylabel=unit[j] + " RMSE")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / f"{name}_rmse.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--substeps", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    import warp as wp
    wp.init()
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")
    fit = json.loads(FRICTION.read_text())
    split = split_table(spring, fit)
    np.savetxt(output / "spring_split_left.csv", split, delimiter=",", comments="",
               header="length_m,original_radial_assist_N,projected_retract_resistance_N,radial_after_full_subtraction_N")
    validation = json.loads((VALIDATION / "validation-set.json").read_text())
    keep = {case["target_mm"] for case in validation["cases"] if not case["model_knee_limit_conflict"]}
    model = make_fixture(output, robot, args.substeps)
    result = dict(
        scope="fixed level chassis left leg with spring installed, no ground contact, original H7 hold targets",
        controller="same frozen spring-hold PID, logged initial integral, same approximate delayed/quantized sensing and zero swing request",
        torque_comparison="H7-coordinate reconstructed commands against logged commands before model actuator clamp",
        subtraction="F_new = F_old - fraction * -(Cf_retract + Cr_retract) * d_alpha/dL; projection at fixed swing",
        subtraction_status="hypothesis bracket, not identified static friction at the source holds",
        modes=[dict(label=label, deduction_fraction=fraction, explicit_left_friction=i > 0)
               for i, (label, fraction) in enumerate(zip(LABELS, FRACTIONS))],
        friction="frozen directional magnitude, tanh(omega/0.005), switch by simulated length rate",
        limits="static source poses differ from bare scan angles; runtime matched-swing friction, stretch and contact were not identified",
        learning_updates=0,
        no_measured_torque_input=True,
        physics_dt_s=DT / args.substeps,
        controller_dt_s=DT,
        excluded_early_knee_conflict_targets_mm=sorted(set(range(140, 331, 10)) - keep),
        source_hashes={str(path): digest(path) for path in [FRICTION, spring.TABLE_PATH, robot.MODEL_XML]
                       + [p / "controller-inputs.npz" for p in WINDOWS.values()]},
        windows={},
    )
    for name, source in WINDOWS.items():
        print(f"Running {name} on {len(keep)*len(LABELS)} GPU worlds", flush=True)
        cases, data, errors, checks = replay(model, source, keep, spring, fit, split, args.substeps)
        np.savez_compressed(output / f"{name}.npz", **data)
        metrics = report_metrics(cases, data, errors)
        result["windows"][name] = dict(metrics, checks=checks)
        print(json.dumps(dict(window=name, aggregate=metrics["aggregate"], checks=checks), ensure_ascii=False, indent=2), flush=True)
        plot(output, name, cases, data, metrics)
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
