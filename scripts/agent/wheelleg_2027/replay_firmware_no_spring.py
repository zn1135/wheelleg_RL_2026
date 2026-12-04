"""Replay the 6121 bare-left SYSID controller against the original scan commands."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.analyze_no_spring import SETS
from scripts.agent.wheelleg_2027.replay_no_spring import LiveGeometry, PRIOR, digest

SOURCE = Path("artifacts/2027_wheelleg/20261127-no-spring-directional-free")
MODES = ("ideal", "encoder_age")
CONTROL_DT = .001
PHYSICS_DT = .0005
HIP_LIMIT = 50.


def swing_control(phi, phi_rate, last_error, last_speed_error):
    # 摆角目标为零。固件D项是相邻拍误差差，不除以周期。
    error = (-phi + np.pi) % (2 * np.pi) - np.pi
    speed_target = (22.5 * error + 7.5 * (error - last_error)).clip(-10, 10)
    speed_error = speed_target - phi_rate
    swing = (2.5 * speed_error + 2.5 * (speed_error - last_speed_error)).clip(-50, 50)
    return swing, error, speed_error


def rmse(errors):
    return np.sqrt(np.mean(np.square(errors), axis=0))


def prepare():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    for name, sha in manifest["frozen_sources"].items():
        if digest(SOURCE / name) != sha:
            raise ValueError(f"Input identity mismatch for {name}")
    with np.load(SOURCE / "inputs.npz") as archive:
        inputs = {name: archive[name] for name in archive.files}
    segments = json.loads((PRIOR / "analysis-report.json").read_text())["segments"]
    cases = []
    audit = {}
    for dataset, _, kp, kd in SETS:
        with np.load(PRIOR / f"{dataset}.npz") as archive:
            data = {k: archive[k] for k in (
                "raw40", "epoch", "jacobian", "length_m", "swing_rad", "length_velocity_m_s",
            )}
        raw = data["raw40"]
        jac = data["jacobian"]
        phi = data["swing_rad"]
        length = data["length_m"]
        length_error = raw[:, 28] - length
        phi_rate = (jac[:, :, 1] * raw[:, [5, 9]]).sum(1)
        angle_error = -phi
        outer = (22.5 * angle_error + 7.5 * (angle_error - np.roll(angle_error, 1))).clip(-10, 10)
        speed_error = outer - phi_rate
        swing, _, _ = swing_control(phi, phi_rate, np.roll(angle_error, 1), np.roll(speed_error, 1))
        force_pd = kp * length_error + kd * (raw[:, 27] - data["length_velocity_m_s"])
        integral_step = 2. * length_error
        old_integral = np.roll(raw[:, 34], 1)
        proposed = (force_pd + old_integral + integral_step)[:, None] * jac[:, :, 0] + swing[:, None] * jac[:, :, 1]
        accept = ~((abs(proposed) > HIP_LIMIT) & (proposed * jac[:, :, 0] * integral_step[:, None] > 0)).any(1)
        reconstructed_integral = old_integral + np.where(accept, integral_step, 0.)
        request = ((force_pd + reconstructed_integral)[:, None] * jac[:, :, 0] + swing[:, None] * jac[:, :, 1]).clip(-HIP_LIMIT, HIP_LIMIT)
        good = (raw[:, 31] == 3) & ((raw[:, 25].astype(int) & 7) == 7) & (raw[:, 20:22].max(1) <= 5000)
        adjacent = (np.diff(raw[:, 30], prepend=-100) == 1) & (np.diff(raw[:, 3], prepend=-100) == 1)
        valid = good & np.roll(good, 1) & np.roll(good, 2) & adjacent & np.roll(adjacent, 1)
        torque_error = request[valid] - raw[valid][:, [7, 11]]
        audit[dataset] = dict(rows=int(valid.sum()), length_pid=[kp, 2000., kd],
                              request_rmse_Nm=rmse(torque_error).tolist(),
                              request_peak_Nm=abs(torque_error).max(0).tolist(),
                              integral_rmse_N=float(rmse(reconstructed_integral[valid] - raw[valid, 34])))
        for case in (c for c in manifest["cases"] if c["dataset"] == dataset):
            index = case["index"]
            segment = next(s for s in segments if s["dataset"] == dataset and s["round"] == case["round"]
                           and s["direction"] == case["direction"])
            start, end = np.rint(np.array(case["source_window_s"]) * 1000).astype(int)
            window = (data["epoch"] == segment["epoch"]) & (raw[:, 33] == segment["trial"]) & (raw[:, 26] == segment["half"])
            rows = np.flatnonzero(window & good & (raw[:, 30] >= start - 2) & (raw[:, 30] <= end))
            times = raw[rows, 30].astype(int) - start
            if not np.array_equal(times[:3], [-2, -1, 0]):
                raise ValueError(f"Case {index} lacks preceding controller state")
            ticks = np.arange(end - start + 1)
            held = rows[np.searchsorted(times, ticks, side="right") - 1]
            target = np.column_stack((np.interp(ticks, times, raw[rows, 28]), raw[held, 27]))
            keep = (times >= 0)
            observed = rows[keep]
            cases.append(dict(case, ticks=ticks, target=target, observation_ticks=times[keep],
                              ages=np.rint(raw[held, 20:22] / 1000).astype(int).clip(0, 5),
                              observation=np.column_stack((length[observed], phi[observed], raw[observed][:, [7, 11, 6, 10]])),
                              initial_qpos=inputs[f"c{index}_initial_qpos"], initial_qvel=inputs[f"c{index}_initial_qvel"],
                              controller_state=[raw[rows[1], 34], angle_error[rows[1]], speed_error[rows[1]]],
                              gains=[kp, kd]))
    cases.sort(key=lambda c: c["index"])
    if max(max(a["request_rmse_Nm"]) for a in audit.values()) > .03:
        raise ValueError(f"Logged-state controller audit failed: {audit}")
    return cases, audit


def simulate(cases):
    import warp as wp
    import mujoco_warp as mw

    model = mujoco.MjModel.from_binary_path(str(SOURCE / "fixed.mjb"))
    model.opt.timestep = PHYSICS_DT
    motors = [model.actuator(name + "_motor").id for name in ("lf0", "lf00")]
    active = [int(model.joint(name).dofadr[0]) for name in ("lf0", "lf00")]
    count = len(cases)
    worlds = count * len(MODES)
    ticks = max(len(c["ticks"]) for c in cases)
    fit = json.loads((SOURCE / "directional-friction-fit.json").read_text())
    q0 = np.repeat([c["initial_qpos"] for c in cases], len(MODES), axis=0).astype(np.float32)
    v0 = np.repeat([c["initial_qvel"] for c in cases], len(MODES), axis=0).astype(np.float32)
    selection = np.arange(ticks)
    target = np.stack([c["target"][selection.clip(0, len(c["ticks"]) - 1)] for c in cases], axis=1)
    ages = np.stack([c["ages"][selection.clip(0, len(c["ticks"]) - 1)] for c in cases], axis=1)
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        gm = mw.put_model(model)
        gd = mw.put_data(model, mujoco.MjData(model), nworld=worlds, nconmax=16, njmax=96)
        gd.qpos.assign(q0)
        gd.qvel.assign(v0)
        mw.forward(gm, gd)
        live = LiveGeometry(model, gd)
        device = live.device

        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(value, dtype=dtype, device=device)

        target = tensor(target).repeat_interleave(len(MODES), dim=1)
        ages = tensor(ages, torch.long).repeat_interleave(len(MODES), dim=1)
        gains = tensor([c["gains"] for c in cases]).repeat_interleave(len(MODES), dim=0)
        integral, last_error, last_speed_error = tensor([c["controller_state"] for c in cases]).repeat_interleave(len(MODES), dim=0).T
        direction = tensor(np.repeat([int(c["direction"] == "伸腿") for c in cases], len(MODES)), torch.long)
        world_ids = torch.arange(worlds, device=device)
        encoder = world_ids % len(MODES) == 1
        hip_ids = torch.arange(2, device=device)
        knots = tensor(fit["length_m"])
        table = tensor([np.column_stack((fit["directions"][s]["front_coulomb_Nm"],
                                         fit["directions"][s]["rear_coulomb_Nm"])) for s in ("retract", "extend")])
        gravity = tensor(fit["effective_gravity_coefficients"])
        viscous = tensor(fit["viscous_Nms_rad"])
        ctrl, external = wp.to_torch(gd.ctrl), wp.to_torch(gd.qfrc_applied)
        qpos = wp.to_torch(gd.qpos)
        knee = int(model.joint("lf1").qposadr[0])
        pos_history = torch.empty((6, worlds, 2), device=device)
        vel_history = torch.empty_like(pos_history)
        measured = torch.empty((ticks, worlds, 2), device=device)
        requests = torch.empty_like(measured)
        applied_motor = torch.empty_like(requests)
        integrals = torch.empty((ticks, worlds), device=device)
        knees = torch.empty_like(integrals)
        maximum_applied_error = torch.zeros((), device=device)
        maximum_closure = torch.zeros(worlds, device=device)

        with wp.ScopedCapture() as graph:
            mw.step(gm, gd)
            mw.kinematics(gm, gd)
        gd.qpos.assign(q0)
        gd.qvel.assign(v0)
        gd.time.zero_()
        gd.qacc_warmstart.zero_()
        mw.forward(gm, gd)

        for step in range(2 * ticks - 1):
            length, phi, transform, joint_rate, gravity_cad, basis, ratio = live.evaluate()
            alpha = torch.acos(ratio.clip(-.999999, .999999))
            alpha_rate = -(1 - (.21**2 - .25**2) / length.square()) / (.42 * torch.sin(alpha))
            length_rate = (joint_rate[:, 0] - joint_rate[:, 1]) / (2 * alpha_rate)
            direction = torch.where(length_rate > .0001, 1, torch.where(length_rate < -.0001, 0, direction))
            if step % 2 == 0:
                tick = step // 2
                measured[tick, :, 0] = length
                measured[tick, :, 1] = phi
                knees[tick] = qpos[:, knee]
                # 编码器诊断支路使用仿真自己的历史状态，日志仅提供采样年龄。
                angle = torch.stack((-np.pi / 2 - phi + alpha, np.pi / 2 - phi - alpha), dim=1)
                if tick == 0:
                    origin = angle.clone()
                    pos_history[:] = angle
                    vel_history[:] = joint_rate
                pos_history[tick % 6] = angle
                vel_history[tick % 6] = joint_rate
                slots = (tick - ages[tick]) % 6
                old_angle = pos_history[slots, world_ids[:, None], hip_ids]
                old_rate = vel_history[slots, world_ids[:, None], hip_ids]
                quant_angle = origin + torch.round((old_angle - origin) * (65535 / (2 * np.pi))) * (2 * np.pi / 65535)
                quant_rate = torch.floor((old_rate + 45) * (4095 / 90)).clip(0, 4095) * (90 / 4095) - 45
                sensed_angle = torch.where(encoder[:, None], quant_angle, angle)
                sensed_rate = torch.where(encoder[:, None], quant_rate, joint_rate)
                sensed_phi = -.5 * sensed_angle.sum(1)
                sensed_alpha = (sensed_angle[:, 0] - sensed_angle[:, 1] + np.pi) * .5
                along = .21 * torch.cos(sensed_alpha)
                triangle = torch.sqrt((.25**2 - (.21 * torch.sin(sensed_alpha)).square()).clip(min=1e-10))
                sensed_length = along + triangle
                half_arm = -.105 * torch.sin(sensed_alpha) * (1 + along / triangle)
                radial = torch.stack((half_arm, -half_arm), dim=1)
                sensed_length_rate = (radial * sensed_rate).sum(1)
                swing, last_error, last_speed_error = swing_control(
                    sensed_phi, -.5 * sensed_rate.sum(1), last_error, last_speed_error)
                error = target[tick, :, 0] - sensed_length
                force_pd = gains[:, 0] * error + gains[:, 1] * (target[tick, :, 1] - sensed_length_rate)
                delta_i = 2. * error
                proposed = radial * (force_pd + integral + delta_i)[:, None] - .5 * swing[:, None]
                accept = ~((proposed.abs() > HIP_LIMIT) & (proposed * radial * delta_i[:, None] > 0)).any(1)
                integral = integral + torch.where(accept, delta_i, 0.)
                request = (radial * (force_pd + integral)[:, None] - .5 * swing[:, None]).clip(-HIP_LIMIT, HIP_LIMIT)
                encoded = torch.floor((request + 54) * (4095 / 108)) * (108 / 4095) - 54
                # MIT编码后的目标作为理想电机出力，记录在请求力矩的独立通道。
                torque = torch.where(encoder[:, None], encoded, request)
                requests[tick] = request
                applied_motor[tick] = torque
                integrals[tick] = integral
                if tick % 5000 == 0:
                    print(f"GPU control tick {tick}/{ticks - 1}", flush=True)
            if step == 2 * ticks - 2:
                break
            high = torch.searchsorted(knots, length.contiguous()).clip(1, len(knots) - 1)
            low = high - 1
            weight = ((length - knots[low]) / (knots[high] - knots[low])).clip(0, 1)
            resistance = torch.lerp(table[direction, low], table[direction, high], weight[:, None])
            friction = resistance * torch.tanh(joint_rate / .005) + viscous * joint_rate
            external[:, active] = gravity_cad - (transform @ (basis @ gravity + friction)[:, :, None]).squeeze(2)
            mapped = (transform @ torque[:, :, None]).squeeze(2)
            ctrl[:, motors] = mapped
            wp.capture_launch(graph.graph)
            maximum_applied_error = torch.maximum(maximum_applied_error, (wp.to_torch(gd.qfrc_actuator)[:, active] - mapped).abs().max())
            pins = live.sites[:, live.site_ids]
            gap = torch.linalg.vector_norm(pins[:, ::2] - pins[:, 1::2], dim=2).amax(1)
            maximum_closure = torch.maximum(maximum_closure, gap)

        values = [v.cpu().numpy().reshape((ticks, count, len(MODES)) + tuple(v.shape[2:]))
                  for v in (measured, requests, applied_motor, integrals, knees)]
        if not all(np.isfinite(v).all() for v in values) or float(maximum_applied_error.cpu()) > 1e-6:
            raise ValueError("Nonfinite trajectory or applied-torque mismatch")
        return values, dict(maximum_applied_torque_error_Nm=float(maximum_applied_error.cpu()),
                            maximum_closure_gap_m=float(maximum_closure.max().cpu()),
                            knee_range_rad=model.joint("lf1").range.tolist())


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    cases, audit = prepare()
    print(json.dumps(audit, indent=2), flush=True)
    values, checks = simulate(cases)
    names = ("pose", "request_Nm", "applied_motor_Nm", "integral_N", "knee_rad")
    arrays = dict(zip(names, values))
    case_info = []
    for case in cases:
        index = case["index"]
        arrays[f"observed_{index}"] = case["observation"]
        arrays[f"ticks_{index}"] = case["observation_ticks"]
        arrays[f"target_{index}"] = case["target"]
        arrays[f"controller_initial_{index}"] = case["controller_state"]
        case_info.append({k: case[k] for k in ("index", "dataset", "speed_mm_s", "direction", "round", "role",
                              "duration_s", "source_window_s", "source_phase3_complete", "gains")})
    np.savez_compressed(output / "trace.npz", **arrays)
    report = dict(cases=case_info, controller_audit=audit, checks=checks, modes=list(MODES),
                  physics_dt_s=PHYSICS_DT, control_dt_s=CONTROL_DT, device="MuJoCo Warp cuda:0",
                  worlds=len(cases) * len(MODES), elapsed_s=time.monotonic() - started,
                  hashes={name: digest(SOURCE / name) for name in ("fixed.mjb", "inputs.npz", "directional-friction-fit.json")},
                  script_sha256=digest(Path(__file__)), measured_torque_feedforward=False, extra_pose_compensation=False,
                  start="Logged state at window start and preceding PID history only",
                  scope="fixed-base left leg, phase 3, 16–31 cm reference windows",
                  target="H7 logged leg length and length speed, zero commanded swing",
                  controller="H7 SYSID length PID with independent integral and anti-windup plus cascade swing PD",
                  limitations=["Reconstructed SYSID math rather than complete board firmware execution",
                               "Encoder branch models quantization and rounded reported age using simulated history",
                               "Motor torque dynamics are ideal; motor feedback torque is not independently modeled"])
    (output / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def summarize(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False})
    result = json.loads((output / "run.json").read_text())
    cases = result["cases"]
    metrics = ("length_mm", "swing_deg", "front_request_Nm", "rear_request_Nm")
    rows = []
    with np.load(output / "trace.npz") as trace:
        pose = trace["pose"]
        request = trace["request_Nm"]
        motor = trace["applied_motor_Nm"]
        knees = trace["knee_rad"]
        for case in cases:
            i = case["index"]
            ticks = trace[f"ticks_{i}"]
            log = trace[f"observed_{i}"]
            knee_min, knee_max = result["checks"]["knee_range_rad"]
            for branch, mode in enumerate(MODES):
                position_error = pose[ticks, i, branch] - log[:, :2]
                position_error[:, 1] = (position_error[:, 1] + np.pi) % (2 * np.pi) - np.pi
                position_error *= [1000, 180 / np.pi]
                torque_error = request[ticks, i, branch] - log[:, 2:4]
                errors = np.column_stack((position_error, torque_error))
                weighted = dict(zip(metrics, rmse(errors).tolist()))
                knee = knees[:ticks[-1]+1, i, branch]
                rows.append(dict(case, mode=mode, observations=len(ticks), rmse=weighted,
                                 bias=dict(zip(metrics, errors.mean(0).tolist())),
                                 peak=dict(zip(metrics, abs(errors).max(0).tolist())),
                                 pose_pass=weighted["length_mm"] <= 1 and weighted["swing_deg"] <= .5,
                                 knee_within_2mrad_limit_ticks=int(((knee < knee_min + .002) | (knee > knee_max - .002)).sum()),
                                 saturated_ticks=int((abs(request[:ticks[-1]+1, i, branch]) >= 50).any(1).sum()),
                                 real_request_vs_feedback_rmse_Nm=rmse(log[:, 2:4] - log[:, 4:6]).tolist(),
                                 simulated_ideal_actuator_vs_real_feedback_rmse_Nm=rmse(motor[ticks, i, branch] - log[:, 4:6]).tolist()))

        for direction, key in (("收腿", "retract"), ("伸腿", "extend")):
            fig, axes = plt.subplots(4, 3, figsize=(15, 10), sharex="col")
            fig.suptitle(f"{direction} · 原 SYSID 闭环 GPU 回放 · 三档速度第 1 轮", fontsize=16)
            for column, case in enumerate(c for c in cases if c["direction"] == direction and c["round"] == 1):
                i = case["index"]
                ticks = trace[f"ticks_{i}"]
                log = trace[f"observed_{i}"]
                take = np.arange(0, len(ticks), 5)
                ticks, log = ticks[take], log[take]
                t = ticks * CONTROL_DT
                axes[0, column].set_title(f"{case['speed_mm_s']:g} mm/s")
                baseline = trace[f"target_{i}"][ticks, 0] * 1000
                axes[0, column].plot(t, baseline, color="#999999", ls="--", lw=1, label="原腿长目标")
                for row, label in enumerate(("腿长 / mm", "摆角 / °", "前髋请求 / N·m", "后髋请求 / N·m")):
                    ax = axes[row, column]
                    factor = (1000, 180 / np.pi, 1, 1)[row]
                    modeled = pose[ticks, i] if row < 2 else request[ticks, i]
                    if row >= 2:
                        ax.plot(t, log[:, row + 2], color="#6698b7", lw=.7, alpha=.45, label="实机反馈")
                    ax.plot(t, log[:, row] * factor, color="#222222", lw=.9, label="实机请求" if row >= 2 else "实机日志")
                    ax.plot(t, modeled[:, 1, row % 2] * factor, color="#db7527", lw=.9, label="仿真请求" if row >= 2 else "仿真闭环")
                    if column == 0:
                        ax.set_ylabel(label)
                    ax.grid(alpha=.22)
                axes[-1, column].set_xlabel("时间 / s")
            axes[0, 0].legend(loc="best", fontsize=8)
            axes[1, 0].legend(loc="best", fontsize=8)
            axes[2, 0].legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(output / f"{key}.png", dpi=155)
            plt.close(fig)

    groups = []
    for mode in MODES:
        for direction in ("收腿", "伸腿"):
            for speed in (None, 5, 7.5, 10):
                selected = [r for r in rows if r["mode"] == mode and r["direction"] == direction
                            and (speed is None or r["speed_mm_s"] == speed)]
                errors = [list(r["rmse"].values()) for r in selected]
                groups.append(dict(mode=mode, direction=direction, speed_mm_s=speed, segments=len(selected),
                                   pose_pass=sum(r["pose_pass"] for r in selected),
                                   rmse=dict(zip(metrics, rmse(errors).tolist())),
                                   request_vs_feedback_real_Nm=rmse([r["real_request_vs_feedback_rmse_Nm"] for r in selected]).tolist(),
                                   simulated_actuator_vs_real_feedback_Nm=rmse([r["simulated_ideal_actuator_vs_real_feedback_rmse_Nm"] for r in selected]).tolist()))
    result.update(segment_metrics=rows, direction_metrics=groups, plotted_mode="encoder_age",
                  scoring="Exact board-ms matches on logged rows, each segment equally weighted. Pose limits 1 mm / 0.5 deg RMS.",
                  torque_scoring="Simulated torque request against logged request. Log feedback retained separately as a motor reference.")
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    (summarize if args.report else run)(args.output)
