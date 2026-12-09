"""Decouple body mass/CoM, IMU bias, and left/right gas springs from 4-height static standing logs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
from ct_mjlab.envs.chuanliantui.gas_spring import SPRING_INITIAL_COMPRESSION, gas_spring_force
from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    SIGN,
    fields,
    nearest,
    read_csv,
    sha,
    unpack_checked,
    write_json,
)
from scripts.agent.real2sim.id_walk6838_pace_1_precheck import Geometry, WHEELS


def load_handoff_tables(input_path: Path, out_dir: Path):
    """Load H7 feedback & control CSVs from a handoff zip or extracted directory."""
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        raw, verified = unpack_checked(input_path, out_dir)
    elif input_path.is_dir():
        raw = input_path
        verified = None
    else:
        raise FileNotFoundError(f"Unsupported input path: {input_path}")

    fb_path = raw / "数据/H7反馈.csv"
    ctrl_path = raw / "数据/H7控制.csv"
    if not fb_path.exists() or not ctrl_path.exists():
        # Support flat layout if CSVs sit directly inside raw
        fb_path = next(raw.rglob("H7反馈.csv"))
        ctrl_path = next(raw.rglob("H7控制.csv"))
    return read_csv(fb_path), read_csv(ctrl_path), verified


def find_contiguous_runs(mask: np.ndarray, time_s: np.ndarray, min_dur_s: float, trim_s: float = 0.4):
    """Extract contiguous boolean True intervals longer than min_dur_s, trimming edges."""
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    stops = np.flatnonzero(padded[:-1] & ~padded[1:])
    runs = []
    for a, b in zip(starts, stops):
        dur = float(time_s[b - 1] - time_s[a])
        if dur >= min_dur_s:
            t0 = float(time_s[a]) + trim_s
            t1 = float(time_s[b - 1]) - trim_s
            if t1 > t0:
                ia = int(np.searchsorted(time_s, t0, side="left"))
                ib = int(np.searchsorted(time_s, t1, side="right"))
                if ib - ia >= 10:
                    runs.append((ia, ib, dur))
    return runs


def cluster_height_windows(fb, ctrl, f_at_c, time_s, min_hold_s: float, cluster_tol_m: float):
    """Detect strict >= min_hold_s static plateaus or fall back to clustered calm standing windows."""
    valid_ctrl = ((ctrl["flags"].astype(int) & 4) != 0) & ((ctrl["flags"].astype(int) & 64) == 0) & (ctrl["fault"] == 0)
    cmd_vx = fb["cmd_vx_m_s"][f_at_c]
    cmd_wz = fb["cmd_yaw_rad_s"][f_at_c]
    wheel_v = fields(fb, "wheel_vel_rad_s", 2)[f_at_c]
    hip_v = fields(ctrl, "velocity", 4)
    leg_l = fb["left_leg_0"][f_at_c]
    leg_r = fb["right_leg_0"][f_at_c]
    leg_mean = 0.5 * (leg_l + leg_r)

    strict_mask = (
        valid_ctrl
        & (np.abs(cmd_vx) < 0.05)
        & (np.abs(cmd_wz) < 0.05)
        & (np.max(np.abs(wheel_v), axis=1) < 1.0)
        & (np.max(np.abs(hip_v), axis=1) < 0.25)
    )
    runs = find_contiguous_runs(strict_mask, time_s, min_hold_s, trim_s=min(0.5, 0.1 * min_hold_s))
    mode = "strict_static_plateaus"

    # Also ensure leg std < 4 mm within each strict run
    kept = []
    for ia, ib, dur in runs:
        if np.std(leg_l[ia:ib]) < 0.004 and np.std(leg_r[ia:ib]) < 0.004:
            kept.append((ia, ib, dur))

    if not kept:
        mode = "fallback_calm_windows"
        calm_mask = (
            valid_ctrl
            & (np.abs(cmd_vx) < 0.05)
            & (np.abs(cmd_wz) < 0.05)
            & (np.max(np.abs(wheel_v), axis=1) < 1.5)
            & (np.max(np.abs(hip_v), axis=1) < 0.4)
        )
        kept = find_contiguous_runs(calm_mask, time_s, min_dur_s=0.8, trim_s=0.15)
        if not kept:
            # Last resort: lowest-wheel-speed calm windows
            speed_ok = valid_ctrl & (np.max(np.abs(wheel_v), axis=1) < 2.5)
            kept = find_contiguous_runs(speed_ok, time_s, min_dur_s=0.4, trim_s=0.05)

    # Group runs by mean leg length (within cluster_tol_m) so same-height segments merge cleanly
    clusters = []
    for ia, ib, dur in kept:
        h = float(np.mean(leg_mean[ia:ib]))
        placed = False
        for c in clusters:
            if abs(h - c["anchor_m"]) <= cluster_tol_m:
                c["indices"].append(np.arange(ia, ib))
                c["spans"].append([float(time_s[ia]), float(time_s[ib - 1])])
                c["anchor_m"] = float(np.mean([np.mean(leg_mean[ix]) for ix in c["indices"]]))
                placed = True
                break
        if not placed:
            clusters.append(dict(
                anchor_m=h,
                indices=[np.arange(ia, ib)],
                spans=[[float(time_s[ia]), float(time_s[ib - 1])]],
            ))
    clusters.sort(key=lambda c: c["anchor_m"])
    return mode, clusters


def compute_plateau_mechanics(geom: Geometry, hips, quat, measured_total_mass_kg=None, left_wheel_frac=None):
    """Evaluate closed-chain kinematics, spring compression, Jacobians, and static equilibrium."""
    geom.pose(hips, quat)
    model, data = geom.model, geom.data
    tangent = geom.tangent()

    base_id = model.body("base_link").id
    wheel_ids = [model.body(name).id for name in WHEELS]
    wheel_pos = data.xpos[wheel_ids]
    xml_mass = float(model.body_mass.sum())
    mass = float(measured_total_mass_kg) if measured_total_mass_kg is not None else xml_mass
    mass_scale = mass / xml_mass
    g_mag = float(-model.opt.gravity[2])
    weight = mass * g_mag

    com = data.subtree_com[base_id].copy()
    if left_wheel_frac is None:
        left_wheel_frac = float(np.clip((com[1] - wheel_pos[1, 1]) / (wheel_pos[0, 1] - wheel_pos[1, 1]), 0.0, 1.0))
    normal = weight * np.array([left_wheel_frac, 1.0 - left_wheel_frac])

    external = np.zeros(model.nv)
    for idx, fz in zip(wheel_ids, normal):
        mujoco.mj_applyFT(model, data, np.array([0.0, 0.0, fz]), np.zeros(3), data.xpos[idx], idx, external)

    q_slide = data.qpos[geom.spring_positions].copy()
    compression = np.maximum(0.0, SPRING_INITIAL_COMPRESSION - q_slide)
    nom_spring = gas_spring_force(q_slide, np.zeros(2))

    # Scale gravity bias roughly by total mass ratio when scale measurement exists
    tau_no_spring = (data.qfrc_bias * mass_scale - external) @ tangent
    spring_jac = tangent[geom.springs]  # shape (2, 4): row 0 -> left, row 1 -> right
    pitch_support_x = float(normal @ wheel_pos[:, 0] / weight)  # CoM X in world frame implied by wheel support
    return dict(
        q_slide_m=q_slide.tolist(),
        compression_mm=(compression * 1000.0).tolist(),
        nominal_spring_n=nom_spring.tolist(),
        tau_no_spring_nm=tau_no_spring.tolist(),
        spring_jac=spring_jac,
        wheel_x_m=wheel_pos[:, 0].tolist(),
        wheel_y_m=wheel_pos[:, 1].tolist(),
        com_world_nominal_m=com.tolist(),
        base_pos_world_m=data.xpos[base_id].copy(),
        base_rot_world=data.xmat[base_id].reshape(3, 3).copy(),
        pitch_support_x_m=pitch_support_x,
        xml_mass_kg=xml_mass,
        used_mass_kg=mass,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Handoff zip or extracted folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, default=None, help="Optional manual JSON (mass, scales, level)")
    parser.add_argument("--min-hold-s", type=float, default=5.0)
    parser.add_argument("--height-cluster-tol-m", type=float, default=0.015)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    meas = json.loads(args.measurements.read_text(encoding="utf-8")) if args.measurements else {}
    total_mass_kg = meas.get("total_mass_kg")
    left_kg = meas.get("left_wheel_kg")
    right_kg = meas.get("right_wheel_kg")
    if total_mass_kg is None and left_kg is not None and right_kg is not None:
        total_mass_kg = float(left_kg) + float(right_kg)
    left_frac = (float(left_kg) / (float(left_kg) + float(right_kg))) if (left_kg is not None and right_kg is not None) else None

    fb, ctrl, verified_files = load_handoff_tables(args.input, args.output)
    f_us, c_us = fb["board_us"], ctrl["board_us"]
    f_at_c = nearest(f_us, c_us)
    time_s = (c_us - c_us[0]) * 1e-6

    mode, clusters = cluster_height_windows(fb, ctrl, f_at_c, time_s, args.min_hold_s, args.height_cluster_tol_m)
    if not clusters:
        raise RuntimeError("No calm or static standing intervals found in log.")

    geom = Geometry()
    hips_all = fields(ctrl, "current", 4)
    pd_all = fields(ctrl, "pd_Nm", 4)
    req_all = fields(ctrl, "request_Nm", 4) * SIGN[:4]  # map motor/H7 frame back to model frame
    hip_fb_all = fields(fb, "hip_feedback_Nm", 4)[f_at_c] * SIGN[:4]
    quat_all = fields(fb, "quat", 4)[f_at_c]
    euler_deg_all = np.rad2deg(fields(fb, "euler_rad", 3)[f_at_c])
    leg_l_all = fields(fb, "left_leg", 4)[f_at_c]
    leg_r_all = fields(fb, "right_leg", 4)[f_at_c]
    cmd_leg_all = fb["cmd_leg_m"][f_at_c]

    plateaus = []
    spring_samples = {0: [], 1: []}  # (compression_mm, inferred_force_n)
    support_residuals = []

    for cid, cl in enumerate(clusters):
        ix = np.concatenate(cl["indices"])
        # Align quaternion signs before averaging
        qs = quat_all[ix].copy()
        for k in range(1, len(qs)):
            if qs[k] @ qs[k - 1] < 0:
                qs[k] *= -1
        q_mean = qs.mean(axis=0)
        q_mean /= np.linalg.norm(q_mean)
        hips_mean = hips_all[ix].mean(axis=0)
        pd_mean = pd_all[ix].mean(axis=0)
        fb_tau_mean = hip_fb_all[ix].mean(axis=0)
        req_mean = req_all[ix].mean(axis=0)

        mech = compute_plateau_mechanics(geom, hips_mean, q_mean, total_mass_kg, left_frac)
        jac = mech["spring_jac"]
        tau_ns = np.asarray(mech["tau_no_spring_nm"])

        # Decouple left/right spring force from request_Nm (model frame) vs gravity-no-spring:
        # tau_pd ≈ tau_no_spring - spring_force * jac -> spring_force * (-jac) ≈ tau_pd - tau_no_spring
        delta_req = pd_mean - tau_ns
        delta_fb = fb_tau_mean - tau_ns
        inferred_spring_req = []
        inferred_spring_fb = []
        tau_res_after_nom_spring = []
        nom_s = np.asarray(mech["nominal_spring_n"])
        tau_nom_total = tau_ns - nom_s @ jac

        for side in (0, 1):
            sl = slice(2 * side, 2 * side + 2)
            j_vec = -jac[side, sl]
            denom = float(j_vec @ j_vec)
            f_req = float((delta_req[sl] @ j_vec) / denom) if denom > 1e-9 else 0.0
            f_fb = float((delta_fb[sl] @ j_vec) / denom) if denom > 1e-9 else 0.0
            inferred_spring_req.append(f_req)
            inferred_spring_fb.append(f_fb)
            spring_samples[side].append((mech["compression_mm"][side], f_req, f_fb))
            tau_res_after_nom_spring.extend((pd_mean[sl] - tau_nom_total[sl]).tolist())

        # Store data for body_com_x_m offset estimation:
        # shift in base CoM world X = R[:, 0] * delta_com_x = support_x - nominal_com_world_x
        support_residuals.append((
            float(mech["pitch_support_x_m"] - mech["com_world_nominal_m"][0]),
            float(mech["base_rot_world"][0, 0]),
        ))

        plateaus.append(dict(
            cluster_id=cid,
            samples=int(len(ix)),
            duration_s=round(float(len(ix) * 0.005), 2),
            time_spans_s=cl["spans"],
            cmd_leg_m_mean=round(float(cmd_leg_all[ix].mean()), 4),
            left_leg_m_mean=round(float(leg_l_all[ix, 0].mean()), 5),
            left_leg_m_std=round(float(leg_l_all[ix, 0].std()), 5),
            right_leg_m_mean=round(float(leg_r_all[ix, 0].mean()), 5),
            right_leg_m_std=round(float(leg_r_all[ix, 0].std()), 5),
            leg_diff_lr_mm=round(float((leg_l_all[ix, 0].mean() - leg_r_all[ix, 0].mean()) * 1000.0), 2),
            left_tilt_rad_mean=round(float(leg_l_all[ix, 1].mean()), 4),
            right_tilt_rad_mean=round(float(leg_r_all[ix, 1].mean()), 4),
            euler_deg_mean=[round(float(x), 3) for x in euler_deg_all[ix].mean(axis=0)],
            euler_deg_std=[round(float(x), 3) for x in euler_deg_all[ix].std(axis=0)],
            hips_model_rad_mean=[round(float(x), 4) for x in hips_mean],
            pd_nm_mean=[round(float(x), 3) for x in pd_mean],
            hip_feedback_nm_mean=[round(float(x), 3) for x in fb_fb_mean] if False else [round(float(x), 3) for x in fb_tau_mean],
            compression_mm=[round(float(x), 2) for x in mech["compression_mm"]],
            nominal_spring_n=[round(float(x), 1) for x in nom_s],
            inferred_spring_from_req_n=[round(float(x), 1) for x in inferred_spring_req],
            inferred_spring_from_fb_n=[round(float(x), 1) for x in inferred_spring_fb],
            torque_residual_vs_nominal_nm=[round(float(x), 3) for x in tau_res_after_nom_spring],
        ))

    # Fit linear spring F(x_mm) = F0 + k * x_mm per side if >=2 heights span >= 5 mm
    spring_fit = {}
    for side, name in ((0, "left"), (1, "right")):
        pts = np.asarray(spring_samples[side], dtype=np.float64)
        xs, fs_req, fs_fb = pts[:, 0], pts[:, 1], pts[:, 2]
        span = float(xs.max() - xs.min())
        if len(xs) >= 2 and span >= 5.0:
            slope_req, intercept_req = np.polyfit(xs, fs_req, 1)
            slope_fb, intercept_fb = np.polyfit(xs, fs_fb, 1)
            spring_fit[name] = dict(
                compression_span_mm=[round(float(xs.min()), 2), round(float(xs.max()), 2)],
                k_req_n_per_mm=round(float(slope_req), 3),
                f0_req_n=round(float(intercept_req), 2),
                f30mm_req_n=round(float(intercept_req + slope_req * 30.0), 1),
                k_fb_n_per_mm=round(float(slope_fb), 3),
                f0_fb_n=round(float(intercept_fb), 2),
                f30mm_fb_n=round(float(intercept_fb + slope_fb * 30.0), 1),
            )
        else:
            spring_fit[name] = dict(
                status="insufficient_height_span",
                compression_span_mm=[round(float(xs.min()), 2), round(float(xs.max()), 2)],
                mean_req_n=round(float(fs_req.mean()), 1),
                mean_fb_n=round(float(fs_fb.mean()), 1),
            )

    # Decouple IMU bias, lateral CoM, and longitudinal CoM
    roll_means = [p["euler_deg_mean"][0] for p in plateaus]
    pitch_means = [p["euler_deg_mean"][1] for p in plateaus]
    imu_roll_mean = float(np.mean(roll_means))
    imu_pitch_mean = float(np.mean(pitch_means))

    dx_vals = np.array([r[0] for r in support_residuals])
    r00_vals = np.array([r[1] for r in support_residuals])
    valid_r = np.abs(r00_vals) > 0.5
    delta_com_x_m = float(np.mean(dx_vals[valid_r] / r00_vals[valid_r])) if valid_r.any() else None

    y_wheels = mech["wheel_y_m"]
    decoupled = dict(
        imu_euler_roll_mean_deg=round(imu_roll_mean, 3),
        imu_euler_pitch_mean_deg=round(imu_pitch_mean, 3),
        imu_roll_bias_deg=(round(imu_roll_mean - float(meas["level_roll_deg"]), 3) if "level_roll_deg" in meas else "pending_level_measurement"),
        imu_pitch_bias_deg=(round(imu_pitch_mean - float(meas["level_pitch_deg"]), 3) if "level_pitch_deg" in meas else "pending_level_measurement"),
        xml_total_mass_kg=round(float(geom.model.body_mass.sum()), 4),
        measured_total_mass_kg=(round(float(total_mass_kg), 3) if total_mass_kg is not None else "pending_scale_measurement"),
        body_com_y_offset_m=(round(float(left_frac * y_wheels[0] + (1.0 - left_frac) * y_wheels[1] - float(geom.model.body_ipos[geom.model.body("base_link").id, 1])), 5) if left_frac is not None else "pending_left_right_scale"),
        apparent_delta_com_x_m_assuming_true_imu_zero=(round(delta_com_x_m, 4) if delta_com_x_m is not None else None),
        gas_spring_fit=spring_fit,
    )

    summary = dict(
        input_path=str(args.input),
        verified_files=verified_files,
        detection_mode=mode,
        distinct_height_clusters=len(plateaus),
        ready_for_4height_decouple=(mode == "strict_static_plateaus" and len(plateaus) >= 4),
        decoupled_parameters=decoupled,
        plateaus=plateaus,
    )
    write_json(args.output / "static_4height_summary.json", summary)

    md = [
        "# 四高度落地静置物理参数解耦报告",
        "",
        f"- 输入：`{args.input.name}` | 识别模式：`{mode}` | 高度档位数：**{len(plateaus)}** | 达标（>=4 档严格静置）：**{summary['ready_for_4height_decouple']}**",
        f"- IMU 平均姿态：roll `{imu_roll_mean:+.3f}°`，pitch `{imu_pitch_mean:+.3f}°`（水平仪零偏：`{decoupled['imu_roll_bias_deg']}` / `{decoupled['imu_pitch_bias_deg']}`）",
        f"- 实测质量：`{decoupled['measured_total_mass_kg']}` kg（XML 名义 `{decoupled['xml_total_mass_kg']}` kg）；按当前 IMU 零位推算等效 Δcom_x：`{decoupled['apparent_delta_com_x_m_assuming_true_imu_zero']}` m",
        "",
        "| 档位 | 时长(s) | 指令高度(m) | 左/右实测腿长(m) | 左右差(mm) | Pitch/Roll(°) | 滑杆压缩 L/R(mm) | 名义弹簧 L/R(N) | 实测反推弹簧(请求) L/R(N) | 实测反推弹簧(反馈) L/R(N) |",
        "|---:|---:|---:|---|---:|---|---|---|---|---|",
    ]
    for p in plateaus:
        md.append(
            f"| {p['cluster_id']} | {p['duration_s']:.1f} | {p['cmd_leg_m_mean']:.3f} | "
            f"{p['left_leg_m_mean']:.4f} / {p['right_leg_m_mean']:.4f} | {p['leg_diff_lr_mm']:+.2f} | "
            f"{p['euler_deg_mean'][1]:+.2f} / {p['euler_deg_mean'][0]:+.2f} | "
            f"{p['compression_mm'][0]:.1f} / {p['compression_mm'][1]:.1f} | "
            f"{p['nominal_spring_n'][0]:.0f} / {p['nominal_spring_n'][1]:.0f} | "
            f"{p['inferred_spring_from_req_n'][0]:.1f} / {p['inferred_spring_from_req_n'][1]:.1f} | "
            f"{p['inferred_spring_from_fb_n'][0]:.1f} / {p['inferred_spring_from_fb_n'][1]:.1f} |"
        )
    md.extend(["", "## 气弹簧线性拟合", "```json", json.dumps(spring_fit, ensure_ascii=False, indent=2), "```"])
    (args.output / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(dict(
        detection_mode=mode,
        distinct_height_clusters=len(plateaus),
        ready_for_4height_decouple=summary["ready_for_4height_decouple"],
        decoupled_parameters=decoupled,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
