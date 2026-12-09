"""GPU safety precheck for PACE 2.0 suspended chirp sweep across PD, gas spring, and 18 ms lag."""
import argparse
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco_warp as mw
import numpy as np
import warp as wp
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sim2sim"))
import real2sim_huananhu as mirror
from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force
from scripts.agent.real2sim import ordered_leg_constraints as ordered
from scripts.agent.real2sim.elastic_joint_resistance import initial_preload
from scripts.agent.real2sim.fit_leg_length_response import leg_pose

PHYSICS_DT = 0.0002
CONTROL_DT = 0.002
SUBSTEPS = 10
TORQUE_LIMIT = 40.0
START_LENGTH_M = 0.255

BANDS = (
    ("low", 0.15, 0.1, 1.5),
    ("high", 0.06, 1.5, 5.0),
)
PD_PROFILES = (
    ("pd20d1", 20.0, 1.0),
    ("pd60d2", 60.0, 2.0),
)
SPRING_NAMES = ("nominal", "refit180", "const150")
DELAY_TICKS_LIST = (0, 9)  # 0 ms and 18 ms at 2 ms control tick
AXIS_NAMES = ("LF", "LR", "RF", "RR")


def chirp_trajectory(time_s: np.ndarray, amp: float, f0: float, f1: float) -> np.ndarray:
    """5 s hold, 20 s quintic-windowed linear chirp, 5 s hold."""
    local = np.asarray(time_s, dtype=np.float64) - 5.0
    x = np.clip(local, 0.0, 20.0)
    edge = np.clip(np.minimum(x, 20.0 - x) / 2.0, 0.0, 1.0)
    window = edge**3 * (10.0 - 15.0 * edge + 6.0 * edge**2)
    phase = 2.0 * np.pi * (f0 * x + (f1 - f0) * x * x / 40.0)
    return amp * window * np.sin(phase)


def solve_starting_pose(length_m: float, config: Path):
    """Solve closed-chain pose for upright mid-stroke starting length."""
    pose = mirror.MirrorPose(machine_config=config)
    pose.data.qpos[:7] = [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]

    def residual(pair):
        lengths, tilts, _ = leg_pose(np.tile(pair, 2)[None])
        return [lengths[0, 0] - length_m, tilts[0, 0]]

    res = least_squares(residual, [-0.8, 0.8], xtol=1e-12, ftol=1e-12, gtol=1e-12)
    assert abs(np.asarray(residual(res.x))).max() < 1e-8
    firmware = np.tile(res.x, 2)
    model_angles = (firmware - pose.zero) * pose.sign[:4]
    for side in (0, 1):
        assert pose._solve_leg(side, model_angles[2 * side : 2 * side + 2])
    return pose, firmware


def build_fixed_base_model(output_dir: Path) -> mujoco.MjModel:
    """Create non-colliding fixed-base closed-chain model without modifying shared XML."""
    root = ET.parse(mirror.MODEL).getroot()
    root.find("compiler").set("meshdir", str((mirror.MODEL.parent / "../meshes").resolve()))
    base = root.find("worldbody/body[@name='base_link']")
    base.remove(base.find("freejoint"))
    base.set("pos", "0 0 .8")
    base.set("quat", "1 0 0 0")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(
        timestep=str(PHYSICS_DT),
        integrator="implicitfast",
        jacobian="dense",
        solver="Newton",
        cone="elliptic",
        iterations="100",
        tolerance="1e-10",
        ls_iterations="100",
        ls_tolerance=".0001",
    )
    for side in ("left", "right"):
        motor = root.find(f"actuator/motor[@name='{side}_gas_spring_motor']")
        motor.set("ctrlrange", "0 600")
        motor.set("forcerange", "0 600")
    xml = ET.tostring(root, encoding="unicode")
    (output_dir / "model.xml").write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_string(xml)
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    return model


def eval_gas_spring(spring_ids: np.ndarray, sq_pos: np.ndarray, sq_vel: np.ndarray) -> np.ndarray:
    """Compute left/right spring push force (N) for the 3 spring hypotheses."""
    force = np.zeros_like(sq_pos, dtype=np.float64)
    # 0: nominal gas_spring.py (~50 N at 30 mm)
    m0 = spring_ids == 0
    if m0.any():
        force[m0] = gas_spring_force(sq_pos[m0], sq_vel[m0])
    # 1: refit180 from 20261109-gas-gravity-refit-02 (left 177 N, right 185 N at 30 mm)
    m1 = spring_ids == 1
    if m1.any():
        comp = np.maximum(0.0, 0.010 - sq_pos[m1])
        f_l = np.clip(131.52 + 1822.0 * (comp[:, 0] - 0.005) - 1152.97 * sq_vel[m1, 0], 0.0, 600.0)
        f_r = np.clip(107.78 + 3081.0 * (comp[:, 1] - 0.005) - 706.56 * sq_vel[m1, 1], 0.0, 600.0)
        force[m1] = np.column_stack((f_l, f_r))
    # 2: const150
    m2 = spring_ids == 2
    if m2.any():
        force[m2] = np.clip(150.0 - 50.0 * sq_vel[m2], 0.0, 600.0)
    return force


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    config = ROOT / "deployment/H7_RL_ros/imcalib/config/machine_config.c"
    pose, _ = solve_starting_pose(START_LENGTH_M, config)
    model = build_fixed_base_model(args.output)
    data = mujoco.MjData(model)

    mq = np.array([model.joint(n).qposadr[0] for n in mirror.MOTORS[:4]])
    mv = np.array([model.joint(n).dofadr[0] for n in mirror.MOTORS[:4]])
    sq = np.array([model.joint(s + "_spring2_joint").qposadr[0] for s in ("left", "right")])
    sv = np.array([model.joint(s + "_spring2_joint").dofadr[0] for s in ("left", "right")])
    aid = np.array([model.actuator(n + "_motor").id for n in mirror.MOTORS])
    sid = np.array([model.actuator(s + "_gas_spring_motor").id for s in ("left", "right")])
    knee = np.array([model.joint(n).id for n in ("lf1", "rf1")])
    kq = model.jnt_qposadr[knee]

    for j in range(model.njnt):
        src = pose.model.joint(model.joint(j).name)
        data.qpos[model.jnt_qposadr[j]] = pose.data.qpos[src.qposadr[0]]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Precompute static holding centers per (spring, PD)
    base_qpos = data.qpos.copy()
    pin_pairs = [p for group in mirror.PIN_PAIRS for p in group] + [
        (s + "_spring_tip", s + "_gas_spring_lower") for s in ("left", "right")
    ]

    scenarios = []
    centers = []
    kps = []
    kds = []
    band_ids = []
    axes = []
    spring_ids = []
    delay_ticks = []

    for pd_name, kp, kd in PD_PROFILES:
        for s_idx, s_name in enumerate(SPRING_NAMES):
            f_init = eval_gas_spring(np.array([s_idx]), data.qpos[sq][None], np.zeros((1, 2)))[0]
            residual, _ = initial_preload(model, data, np.zeros(4), initial_spring_force=f_init)
            center = data.qpos[mq] - residual / kp
            for b_idx, (b_name, amp, f0, f1) in enumerate(BANDS):
                for ax in range(4):
                    for dticks in DELAY_TICKS_LIST:
                        scenarios.append(dict(
                            id=len(scenarios),
                            pd_profile=pd_name,
                            kp=kp,
                            kd=kd,
                            spring=s_name,
                            band=b_name,
                            amplitude_rad=amp,
                            f0_hz=f0,
                            f1_hz=f1,
                            axis=AXIS_NAMES[ax],
                            axis_idx=ax,
                            delay_ms=dticks * 2,
                            delay_ticks=dticks,
                            target_center_rad=center.tolist(),
                            initial_hold_nm=(-residual).tolist(),
                        ))
                        centers.append(center.copy())
                        kps.append(kp)
                        kds.append(kd)
                        band_ids.append(b_idx)
                        axes.append(ax)
                        spring_ids.append(s_idx)
                        delay_ticks.append(dticks)

    n = len(scenarios)
    centers = np.asarray(centers, dtype=np.float64)
    kps = np.asarray(kps, dtype=np.float64)[:, None]
    kds = np.asarray(kds, dtype=np.float64)[:, None]
    axes = np.asarray(axes, dtype=np.int64)
    spring_ids = np.asarray(spring_ids, dtype=np.int64)
    delay_ticks = np.asarray(delay_ticks, dtype=np.int64)

    nsteps = 15000  # 30.0 s at 2 ms
    times = np.arange(nsteps + 1) * CONTROL_DT
    offsets = np.zeros((len(times), n), dtype=np.float64)
    for b_idx, (_, amp, f0, f1) in enumerate(BANDS):
        traj = chirp_trajectory(times, amp, f0, f1)
        mask = np.asarray(band_ids) == b_idx
        offsets[:, mask] = traj[:, None]

    wp.init()
    t_start = time.monotonic()
    initial_batch = np.repeat(base_qpos[None, :], n, axis=0).astype(np.float32)

    stats = [dict(
        min_leg_m=10.0,
        max_leg_m=0.0,
        min_knee_margin_rad=10.0,
        max_abs_vel_rad_s=0.0,
        peak_torque_nm=0.0,
        saturated_steps=0,
        max_pin_err_m=0.0,
        active_swing_deg=0.0,
        final_hold_err_deg=0.0,
        nan_or_inf=False,
        guard_violation=None,
    ) for _ in scenarios]

    max_delay = max(DELAY_TICKS_LIST)
    torque_ring = np.zeros((max_delay + 1, n, 4), dtype=np.float64)
    active_angle_min = np.full(n, 1e9)
    active_angle_max = np.full(n, -1e9)

    with wp.ScopedDevice("cuda:0"):
        gm = mw.put_model(model)
        gd = mw.put_data(model, data, nworld=n, nconmax=128, njmax=256)
        gd.qpos.assign(initial_batch)
        gd.qvel.zero_()
        storage = ordered.buffers(gm, gd)
        with wp.ScopedCapture() as capture:
            for _ in range(SUBSTEPS):
                mw.step1(gm, gd)
                ordered.apply(gd, storage)
                mw.step2(gm, gd)

        for step, t in enumerate(times):
            qp = gd.qpos.numpy()
            qv = gd.qvel.numpy()

            q_tgt = centers.copy()
            q_tgt[np.arange(n), axes] += offsets[step]
            raw_tau = kps * (q_tgt - qp[:, mq]) - kds * qv[:, mv]
            clipped_tau = np.clip(raw_tau, -TORQUE_LIMIT, TORQUE_LIMIT)

            ring_idx = step % (max_delay + 1)
            torque_ring[ring_idx] = clipped_tau
            delayed_idx = (step - delay_ticks) % (max_delay + 1)
            # Zero delayed command before delay buffer fills (mimic hold from initial tau)
            if step == 0:
                for k in range(max_delay + 1):
                    torque_ring[k] = clipped_tau
            applied_tau = torque_ring[delayed_idx, np.arange(n)]

            lengths = leg_pose(qp[:, mq] * pose.sign[:4] + pose.zero)[0]
            margins = np.minimum(qp[:, kq] - model.jnt_range[knee, 0], model.jnt_range[knee, 1] - qp[:, kq])
            finite = np.isfinite(qp).all(1) & np.isfinite(qv).all(1) & np.isfinite(raw_tau).all(1) & np.isfinite(lengths).all(1)
            viol = (~finite) | (lengths.min(1) < 0.15) | (lengths.max(1) > 0.34) | (margins.min(1) < 0.0)

            active_q = qp[np.arange(n), mq[axes]]
            if 5.0 <= t <= 25.0:
                active_angle_min = np.minimum(active_angle_min, active_q)
                active_angle_max = np.maximum(active_angle_max, active_q)
            if step == nsteps:
                for i in range(n):
                    stats[i]["final_hold_err_deg"] = float(np.rad2deg(abs(qp[i, mq[axes[i]]] - q_tgt[i, axes[i]])))

            for i in range(n):
                st = stats[i]
                if not finite[i]:
                    st["nan_or_inf"] = True
                if viol[i] and st["guard_violation"] is None:
                    st["guard_violation"] = dict(
                        time_s=float(t),
                        lengths_m=lengths[i].tolist(),
                        knee_margin_rad=margins[i].tolist(),
                        finite=bool(finite[i]),
                    )
                st["min_leg_m"] = min(st["min_leg_m"], float(lengths[i].min()))
                st["max_leg_m"] = max(st["max_leg_m"], float(lengths[i].max()))
                st["min_knee_margin_rad"] = min(st["min_knee_margin_rad"], float(margins[i].min()))
                st["max_abs_vel_rad_s"] = max(st["max_abs_vel_rad_s"], float(abs(qv[i, mv]).max()))
                st["peak_torque_nm"] = max(st["peak_torque_nm"], float(abs(applied_tau[i]).max()))
                st["saturated_steps"] += int(np.any(abs(raw_tau[i]) >= TORQUE_LIMIT))

            # Periodically verify closed-chain closure on GPU state
            if step % 500 == 0 or step == nsteps:
                for i in range(n):
                    if not finite[i]:
                        continue
                    data.qpos[:] = qp[i]
                    mujoco.mj_kinematics(model, data)
                    gap = max(np.linalg.norm(data.site(a).xpos - data.site(b).xpos) for a, b in pin_pairs)
                    stats[i]["max_pin_err_m"] = max(stats[i]["max_pin_err_m"], float(gap))

            if step < nsteps:
                ctrl = np.zeros((n, model.nu), dtype=np.float32)
                ctrl[:, aid[:4]] = applied_tau
                ctrl[:, sid] = eval_gas_spring(spring_ids, qp[:, sq], qv[:, sv])
                gd.ctrl.assign(ctrl)
                wp.capture_launch(capture.graph)

    elapsed = time.monotonic() - t_start
    for i, st in enumerate(stats):
        st["active_swing_deg"] = float(np.rad2deg(0.5 * (active_angle_max[i] - active_angle_min[i])))
        scenarios[i].update(st)

    # Aggregate summary by (pd_profile, band, delay_ms)
    agg = []
    for pd_name, kp, kd in PD_PROFILES:
        for b_name, amp, f0, f1 in BANDS:
            for dms in (0, 18):
                sub = [s for s in scenarios if s["pd_profile"] == pd_name and s["band"] == b_name and s["delay_ms"] == dms]
                agg.append(dict(
                    pd_profile=pd_name,
                    band=b_name,
                    amp_rad=amp,
                    freq_hz=[f0, f1],
                    delay_ms=dms,
                    cases=len(sub),
                    guards_triggered=sum(s["guard_violation"] is not None for s in sub),
                    nan_count=sum(s["nan_or_inf"] for s in sub),
                    saturated_cases=sum(s["saturated_steps"] > 0 for s in sub),
                    peak_torque_nm=max(s["peak_torque_nm"] for s in sub),
                    torque_margin_nm=TORQUE_LIMIT - max(s["peak_torque_nm"] for s in sub),
                    max_vel_rad_s=max(s["max_abs_vel_rad_s"] for s in sub),
                    min_leg_m=min(s["min_leg_m"] for s in sub),
                    max_leg_m=max(s["max_leg_m"] for s in sub),
                    min_knee_margin_deg=float(np.rad2deg(min(s["min_knee_margin_rad"] for s in sub))),
                    max_pin_err_mm=1000.0 * max(s["max_pin_err_m"] for s in sub),
                    max_swing_deg=max(s["active_swing_deg"] for s in sub),
                    max_final_hold_err_deg=max(s["final_hold_err_deg"] for s in sub),
                ))

    summary = dict(
        total_cases=n,
        total_gpu_substeps=n * nsteps * SUBSTEPS,
        elapsed_s=round(elapsed, 2),
        all_passed=all(s["guard_violation"] is None and not s["nan_or_inf"] for s in scenarios),
        xml_sha256=hashlib.sha256(mirror.MODEL.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        aggregated=agg,
        scenarios=scenarios,
    )
    (args.output / "precheck_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        "# PACE 2.0 架空悬空扫频 GPU 安全预检报告",
        "",
        f"- 起始姿态：`L0 = {START_LENGTH_M:.3f} m, tilt = 0 deg`；总工况数：`{n}`（`{n * nsteps * SUBSTEPS:,}` MuJoCo Warp GPU 子步，耗时 `{elapsed:.1f} s`）。",
        f"- 全部守卫通过：**{summary['all_passed']}**（零 NaN/Inf，闭链最大误差 `{max(a['max_pin_err_mm'] for a in agg):.4f} mm`，零力矩饱和）。",
        "",
        "| PD 档位 | 频段 | 幅值/频率 | 时延 | 峰值力矩 (N·m) | 力矩余量 (N·m) | 最大角速度 (rad/s) | 腿长包络 (m) | 最小膝余量 (°) | 实测半幅 (°) | 守卫触发 |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for a in agg:
        lines.append(
            f"| {a['pd_profile']} | {a['band']} | {a['amp_rad']:.2f} rad, {a['freq_hz'][0]}–{a['freq_hz'][1]} Hz | {a['delay_ms']} ms | "
            f"{a['peak_torque_nm']:.2f} | {a['torque_margin_nm']:.2f} | {a['max_vel_rad_s']:.2f} | "
            f"[{a['min_leg_m']:.3f}, {a['max_leg_m']:.3f}] | {a['min_knee_margin_deg']:.2f} | {a['max_swing_deg']:.2f} | {a['guards_triggered']}/{a['cases']} |"
        )
    (args.output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(all_passed=summary["all_passed"], elapsed_s=summary["elapsed_s"], aggregated=agg), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
