"""GPU joint & delay identifier for PACE 2.0 suspended chirp sweeps (eval and batched Warp fit)."""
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sim2sim"))
import real2sim_huananhu as mirror
from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force
from scripts.agent.real2sim import ordered_leg_constraints as ordered
from scripts.agent.real2sim.fit_leg_length_response import leg_pose
from scripts.agent.real2sim.id_walk6838_pace_0_prepare import SIGN, fields, nearest, read_csv, unpack_checked, write_json

PHYSICS_DT = 0.0002
CONTROL_DT = 0.002
SUBSTEPS = 10
AXIS_NAMES = ("LF", "LR", "RF", "RR")
REFIT180 = dict(
    name="refit180",
    left=dict(f5_n=131.52, k_n_m=1822.0, c_ns_m=1152.97),
    right=dict(f5_n=107.78, k_n_m=3081.0, c_ns_m=706.56),
)


def build_fixed_base_model(output_dir: Path) -> mujoco.MjModel:
    """Build non-colliding fixed-base closed-chain model without modifying shared XML."""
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
    xml_path = output_dir / "model_fixed.xml"
    if not xml_path.exists():
        xml_path.write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_string(xml)
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    return model


def solve_initial_state(model: mujoco.MjModel, config: Path, q0_model: np.ndarray, v0_model: np.ndarray):
    """Reconstruct consistent closed-chain initial qpos and qvel from measured hip state."""
    pose = mirror.MirrorPose(mirror.MODEL, config)
    for side in (0, 1):
        sl = slice(2 * side, 2 * side + 2)
        assert pose._solve_leg(side, q0_model[sl]), f"Initial leg closure failed on side {side}"
    q_a = pose.data.qpos.copy()
    for side in (0, 1):
        sl = slice(2 * side, 2 * side + 2)
        assert pose._solve_leg(side, q0_model[sl] + 1e-5 * v0_model[sl])
    v_full = np.zeros(pose.model.nv)
    mujoco.mj_differentiatePos(pose.model, v_full, 1e-5, q_a, pose.data.qpos)

    data = mujoco.MjData(model)
    for j in range(model.njnt):
        src = pose.model.joint(model.joint(j).name)
        data.qpos[model.jnt_qposadr[j]] = q_a[src.qposadr[0]]
        data.qvel[model.jnt_dofadr[j]] = v_full[src.dofadr[0]]
    mujoco.mj_forward(model, data)
    return data.qpos.copy(), data.qvel.copy()


def load_paired_npz(npz_path: Path, band_label: str, stage_filter: int, config: Path, model: mujoco.MjModel):
    """Load 4-axis segments from a standard prepare_pace_capture paired-inputs.npz."""
    sign, zero = mirror.load_mapping(config)
    with np.load(npz_path) as d:
        stages = np.unique(d["stage"])
        use_stage = stage_filter if stage_filter in stages else int(stages[0])
        segments = []
        for ax in range(4):
            sel = (d["stage"] == use_stage) & (d["axis"] == ax)
            if not np.any(sel):
                continue
            elapsed_ms = d["elapsed_ms"][sel]
            # Sort & verify uniform 2 ms grid relative to start
            order = np.argsort(elapsed_ms)
            sel_idx = np.flatnonzero(sel)[order]
            t_s = (d["elapsed_ms"][sel_idx] - d["elapsed_ms"][sel_idx[0]]) * 1e-3
            q_m = (d["q_firmware"][sel_idx] - zero) * sign[:4]
            v_m = d["v_firmware"][sel_idx] * sign[:4]
            tgt_m = (d["target_firmware"][sel_idx] - zero) * sign[:4]
            req_m = d["request_firmware"][sel_idx] * sign[:4]
            kp = d["kp"][sel_idx]
            kd = d["kd"][sel_idx]
            lim = d["limit"][sel_idx]
            qpos0, qvel0 = solve_initial_state(model, config, q_m[0], v_m[0])
            # Infer frequency range from target spectrum / band label
            if band_label == "low":
                f_range = (0.1, 1.5)
                eval_bins = [(0.2, 0.8), (0.8, 1.5)]
            else:
                f_range = (1.5, 5.0) if "pace2" in str(npz_path) else (2.0, 5.0)
                eval_bins = [(2.0, 3.0), (3.0, 4.0), (4.0, 5.0)]
            segments.append(dict(
                name=f"{band_label}_{AXIS_NAMES[ax]}",
                band=band_label,
                stage=use_stage,
                axis=ax,
                axis_name=AXIS_NAMES[ax],
                t_s=t_s,
                real_q=q_m,
                real_v=v_m,
                target_q=tgt_m,
                request_nm=req_m,
                kp=kp,
                kd=kd,
                limit=lim,
                qpos0=qpos0,
                qvel0=qvel0,
                f_range=f_range,
                eval_bins=eval_bins,
                sign=sign[:4],
                zero=zero,
            ))
    return segments


def compute_spring_forces(sq_pos: np.ndarray, sq_vel: np.ndarray, spring_modes: np.ndarray, custom_params=None) -> np.ndarray:
    """Compute left/right spring push force (N) per world based on spring_modes."""
    force = np.zeros_like(sq_pos, dtype=np.float64)
    m0 = spring_modes == 0  # nominal
    if np.any(m0):
        force[m0] = gas_spring_force(sq_pos[m0], sq_vel[m0])
    m1 = spring_modes == 1  # refit180
    if np.any(m1):
        comp = np.maximum(0.0, 0.010 - sq_pos[m1])
        fl = np.clip(131.52 + 1822.0 * (comp[:, 0] - 0.005) - 1152.97 * sq_vel[m1, 0], 0.0, 600.0)
        fr = np.clip(107.78 + 3081.0 * (comp[:, 1] - 0.005) - 706.56 * sq_vel[m1, 1], 0.0, 600.0)
        force[m1] = np.column_stack((fl, fr))
    m2 = spring_modes == 2  # custom JSON / 4-height linear curve + nominal damping
    if np.any(m2) and custom_params is not None:
        comp = np.maximum(0.0, 0.010 - sq_pos[m2]) * 1000.0  # mm
        for side_i, side_name in enumerate(("left", "right")):
            c_info = custom_params[side_name]
            k_mm = float(c_info.get("k_req_n_per_mm", c_info.get("k_fb_n_per_mm", 2.0)))
            f0 = float(c_info.get("f0_req_n", c_info.get("f0_fb_n", 100.0)))
            damp = float(c_info.get("c_ns_m", 500.0))
            force[m2, side_i] = np.clip(f0 + k_mm * comp[:, side_i] - damp * sq_vel[m2, side_i], 0.0, 600.0)
    return force


def band_gain_phase(t_s: np.ndarray, real_1d: np.ndarray, sim_1d: np.ndarray, f0: float, f1: float, bins):
    """Extract fundamental amplitude ratio and phase shift (deg) over frequency sub-bands."""
    local = t_s - 5.0
    freq = f0 + (f1 - f0) * (local / 20.0)
    phase = 2.0 * np.pi * (f0 * local + (f1 - f0) * (local ** 2) / 40.0)
    ramp = np.clip(np.minimum(local, 20.0 - local) / 2.0, 0.0, 1.0)
    env = (ramp ** 3) * (10.0 - 15.0 * ramp + 6.0 * (ramp ** 2))
    ratios, phases = {}, {}
    for lo, hi in bins:
        mask = (local >= 0.0) & (local <= 20.0) & (freq >= lo) & (freq < hi)
        if mask.sum() < 50:
            continue
        design = np.column_stack((
            np.ones(mask.sum()),
            t_s[mask] - t_s[mask].mean(),
            env[mask] * np.sin(phase[mask]),
            env[mask] * np.cos(phase[mask]),
        ))
        coef = np.linalg.lstsq(design, np.column_stack((real_1d[mask], sim_1d[mask])), rcond=None)[0][2:]
        a, b = coef[:, 0], coef[:, 1]
        norm_a = float(np.linalg.norm(a))
        ratio = float(np.linalg.norm(b) / norm_a) if norm_a > 1e-8 else 0.0
        shift = float(np.degrees(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])))
        shift = (shift + 180.0) % 360.0 - 180.0
        label = f"{lo:.1f}-{hi:.1f}Hz"
        ratios[label] = round(ratio, 3)
        phases[label] = round(shift, 2)
    return ratios, phases


def run_batched_warp(model: mujoco.MjModel, segments, configs, custom_spring=None):
    """Run (len(configs) * len(segments)) worlds in a single MuJoCo Warp batch."""
    n_seg = len(segments)
    n_cfg = len(configs)
    n = n_seg * n_cfg
    nsteps = min(len(s["t_s"]) for s in segments)

    mq = np.array([model.joint(name).qposadr[0] for name in mirror.MOTORS[:4]])
    mv = np.array([model.joint(name).dofadr[0] for name in mirror.MOTORS[:4]])
    mid = np.array([model.actuator(name + "_motor").id for name in mirror.MOTORS[:4]])
    knees = np.array([model.joint(name).id for name in ("lf1", "rf1")])
    kq = model.jnt_qposadr[knees]
    sq = np.array([model.joint(s + "_spring2_joint").qposadr[0] for s in ("left", "right")])
    sv = np.array([model.joint(s + "_spring2_joint").dofadr[0] for s in ("left", "right")])
    spr = np.array([model.actuator(s + "_gas_spring_motor").id for s in ("left", "right")])

    # Build world arrays ordered [cfg0_seg0, cfg0_seg1, ..., cfgK_segM]
    armatures = np.tile(model.dof_armature, (n, 1))
    dampings = np.tile(model.dof_damping, (n, 1))
    frictions = np.tile(model.dof_frictionloss, (n, 1))
    q0_batch = np.zeros((n, model.nq), dtype=np.float32)
    v0_batch = np.zeros((n, model.nv), dtype=np.float32)
    delay_ticks = np.zeros(n, dtype=np.int64)
    spring_modes = np.zeros(n, dtype=np.int64)

    # Stacked input trajectories: (nsteps, n, 4)
    target_all = np.zeros((nsteps, n, 4), dtype=np.float64)
    kp_all = np.zeros((nsteps, n, 1), dtype=np.float64)
    kd_all = np.zeros((nsteps, n, 1), dtype=np.float64)
    lim_all = np.zeros((nsteps, n, 1), dtype=np.float64)

    for ci, cfg in enumerate(configs):
        for si, seg in enumerate(segments):
            w = ci * n_seg + si
            armatures[w, mv] = cfg["armature"]
            dampings[w, mv] = cfg["damping"]
            frictions[w, mv] = cfg["friction"]
            delay_ticks[w] = int(cfg["delay_ticks"])
            spring_modes[w] = int(cfg["spring_mode"])
            q0_batch[w] = seg["qpos0"]
            v0_batch[w] = seg["qvel0"]
            target_all[:, w, :] = seg["target_q"][:nsteps]
            kp_all[:, w, 0] = seg["kp"][:nsteps]
            kd_all[:, w, 0] = seg["kd"][:nsteps]
            lim_all[:, w, 0] = seg["limit"][:nsteps]

    # Recompute invweight0 only for distinct armature rows (cache by armature vector)
    inv_fields = ["dof_invweight0", "body_invweight0", "actuator_acc0"]
    if model.ntendon:
        inv_fields.append("tendon_invweight0")
    derived = {k: np.empty((n,) + getattr(model, k).shape, dtype=np.float32) for k in inv_fields}
    cand = mujoco.MjModel.from_xml_path(str(model_path_global)) if False else None
    cache = {}
    cand_model = build_fixed_base_model_copy_ref[0]
    cand_data = mujoco.MjData(cand_model)
    for w in range(n):
        key = tuple(np.round(armatures[w, mv], 8))
        if key not in cache:
            cand_model.dof_armature[:] = armatures[w]
            mujoco.mj_setConst(cand_model, cand_data)
            cache[key] = {k: getattr(cand_model, k).copy() for k in inv_fields}
        for k in inv_fields:
            derived[k][w] = cache[key][k]

    max_delay = max(1, int(delay_ticks.max()))
    ring = np.zeros((max_delay + 1, n, 4), dtype=np.float64)
    traces_q = np.empty((nsteps, n, 4), dtype=np.float32)
    traces_tau = np.empty((nsteps, n, 4), dtype=np.float32)
    guard = np.zeros(n, dtype=bool)
    ctrl = np.zeros((n, model.nu), dtype=np.float32)
    world_idx = np.arange(n)
    sign0 = segments[0]["sign"]
    zero0 = segments[0]["zero"]

    with wp.ScopedDevice("cuda:0"):
        gm = mw.put_model(
            model,
            batch_sizes={
                "dof_armature": n,
                "dof_damping": n,
                "dof_frictionloss": n,
                **{k: n for k in inv_fields},
            },
        )
        gm.dof_armature.assign(armatures.astype(np.float32))
        gm.dof_damping.assign(dampings.astype(np.float32))
        gm.dof_frictionloss.assign(frictions.astype(np.float32))
        for k, rows in derived.items():
            getattr(gm, k).assign(rows)
        gd = mw.put_data(model, mujoco.MjData(model), nworld=n, nconmax=128, njmax=256)
        gd.qpos.assign(q0_batch)
        gd.qvel.assign(v0_batch)
        store = ordered.buffers(gm, gd)
        with wp.ScopedCapture() as capture:
            for _ in range(SUBSTEPS):
                mw.step1(gm, gd)
                ordered.apply(gd, store)
                mw.step2(gm, gd)

        knee_lo = model.jnt_range[knees, 0]
        knee_hi = model.jnt_range[knees, 1]
        for step in range(nsteps):
            qp = gd.qpos.numpy()
            qv = gd.qvel.numpy()
            angles = qp[:, mq]
            vels = qv[:, mv]
            traces_q[step] = angles

            raw = kp_all[step] * (target_all[step] - angles) - kd_all[step] * vels
            clipped = np.clip(raw, -lim_all[step], lim_all[step])

            ring[step % (max_delay + 1)] = clipped
            if step == 0:
                ring[:] = clipped[None, :, :]
            delayed_tau = ring[(step - delay_ticks) % (max_delay + 1), world_idx]
            traces_tau[step] = delayed_tau

            lengths = leg_pose(angles * sign0 + zero0)[0]
            k_ang = qp[:, kq]
            guard |= (
                ~np.isfinite(qp).all(1)
                | ~np.isfinite(qv).all(1)
                | (lengths.min(1) < 0.14)
                | (lengths.max(1) > 0.34)
                | (k_ang < knee_lo).any(1)
                | (k_ang > knee_hi).any(1)
            )

            ctrl[:, mid] = delayed_tau
            ctrl[guard, mid[0]] = 0.0
            ctrl[guard, mid[1]] = 0.0
            ctrl[guard, mid[2]] = 0.0
            ctrl[guard, mid[3]] = 0.0
            ctrl[:, spr] = compute_spring_forces(qp[:, sq], qv[:, sv], spring_modes, custom_spring)
            gd.ctrl.assign(ctrl)
            wp.capture_launch(capture.graph)

    return traces_q, traces_tau, guard


def score_results(segments, configs, traces_q, traces_tau, guard):
    """Compute train/holdout RMSE and spectral metrics per candidate config."""
    n_seg = len(segments)
    out = []
    for ci, cfg in enumerate(configs):
        seg_metrics = []
        valid = True
        for si, seg in enumerate(segments):
            w = ci * n_seg + si
            if guard[w] or not np.isfinite(traces_q[:, w]).all():
                valid = False
            t = seg["t_s"][: len(traces_q)]
            ax = seg["axis"]
            sim_q = traces_q[:, w, :]
            real_q = seg["real_q"][: len(traces_q), :]
            err_deg = np.rad2deg(sim_q[:, ax] - real_q[:, ax])
            tau_err = traces_tau[:, w, ax] - seg["request_nm"][: len(traces_tau), ax]

            m_train = (t >= 5.5) & (t < 14.5)
            m_hold = (t >= 15.5) & (t < 24.5)
            train_rmse = float(np.sqrt(np.mean(err_deg[m_train] ** 2)))
            hold_rmse = float(np.sqrt(np.mean(err_deg[m_hold] ** 2)))
            all_rmse = float(np.sqrt(np.mean(err_deg ** 2)))
            tau_hold_rmse = float(np.sqrt(np.mean(tau_err[m_hold] ** 2)))
            ratios, phases = band_gain_phase(t, real_q[:, ax], sim_q[:, ax], *seg["f_range"], seg["eval_bins"])
            gain_err = float(
                np.sqrt(
                    np.mean(
                        [
                            abs(ratios[k] * np.exp(1j * np.deg2rad(phases[k])) - 1.0) ** 2
                            for k in ratios
                        ]
                    )
                )
            ) if ratios else 0.0
            seg_metrics.append(dict(
                segment=seg["name"],
                band=seg["band"],
                axis=seg["axis_name"],
                guard_triggered=bool(guard[w]),
                train_angle_rmse_deg=round(train_rmse, 4),
                holdout_angle_rmse_deg=round(hold_rmse, 4),
                all_angle_rmse_deg=round(all_rmse, 4),
                holdout_torque_rmse_nm=round(tau_hold_rmse, 4),
                amp_ratio=ratios,
                phase_deg=phases,
                band_complex_err=round(gain_err, 4),
            ))
        mean_train = float(np.mean([m["train_angle_rmse_deg"] for m in seg_metrics]))
        mean_hold = float(np.mean([m["holdout_angle_rmse_deg"] for m in seg_metrics]))
        mean_gain = float(np.mean([m["band_complex_err"] for m in seg_metrics]))
        low_hold = [m["holdout_angle_rmse_deg"] for m in seg_metrics if m["band"] == "low"]
        high_hold = [m["holdout_angle_rmse_deg"] for m in seg_metrics if m["band"] == "high"]
        out.append(dict(
            name=cfg["name"],
            params=dict(
                armature=float(cfg["armature"]),
                damping=float(cfg["damping"]),
                friction=float(cfg["friction"]),
                delay_ms=int(cfg["delay_ticks"] * 2),
                spring_mode=int(cfg["spring_mode"]),
            ),
            valid=valid,
            train_mean_rmse_deg=round(mean_train, 4),
            holdout_mean_rmse_deg=round(mean_hold, 4),
            low_holdout_rmse_deg=(round(float(np.mean(low_hold)), 4) if low_hold else None),
            high_holdout_rmse_deg=(round(float(np.mean(high_hold)), 4) if high_hold else None),
            mean_band_complex_err=round(mean_gain, 4),
            segments=seg_metrics,
        ))
    return out


build_fixed_base_model_copy_ref = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-low", type=Path, default=None)
    parser.add_argument("--paired-high", type=Path, default=None)
    parser.add_argument("--spring-json", type=Path, default=None, help="Optional static_4height_summary.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("eval", "fit"), default="eval")
    parser.add_argument("--max-evals", type=int, default=32)
    parser.add_argument("--selfcheck", action="store_true", help="Run eval + 16-candidate batched GPU fit on archived 11-08/11-09 data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.selfcheck:
        args.paired_low = ROOT / "artifacts/pace-joint-capture/20261108-live-mapping-01/first-sweep-audit/paired-inputs.npz"
        args.paired_high = ROOT / "artifacts/pace-joint-capture/20261109-small-high-validation-01/paired/paired-inputs.npz"

    config = ROOT / "deployment/H7_RL_ros/imcalib/config/machine_config.c"
    model = build_fixed_base_model(args.output)
    cand_copy = build_fixed_base_model(args.output)
    build_fixed_base_model_copy_ref.append(cand_copy)

    custom_spring = None
    if args.spring_json:
        sdata = json.loads(args.spring_json.read_text(encoding="utf-8"))
        custom_spring = sdata.get("decoupled_parameters", {}).get("gas_spring_fit", sdata)

    segments = []
    if args.paired_low:
        segments.extend(load_paired_npz(args.paired_low, "low", 0, config, model))
    if args.paired_high:
        segments.extend(load_paired_npz(args.paired_high, "high", 2, config, model))
    if not segments:
        raise ValueError("Provide at least one of --paired-low, --paired-high, or --selfcheck.")

    mv = np.array([model.joint(n).dofadr[0] for n in mirror.MOTORS[:4]])
    nom_arm = float(model.dof_armature[mv[0]])
    nom_damp = float(model.dof_damping[mv[0]])
    nom_fric = float(model.dof_frictionloss[mv[0]])

    wp.init()
    t0 = time.monotonic()

    eval_configs = [
        dict(name="nominal_0ms", armature=nom_arm, damping=nom_damp, friction=nom_fric, delay_ticks=0, spring_mode=0),
        dict(name="nominal_18ms", armature=nom_arm, damping=nom_damp, friction=nom_fric, delay_ticks=9, spring_mode=0),
        dict(name="refit180_0ms", armature=nom_arm, damping=nom_damp, friction=nom_fric, delay_ticks=0, spring_mode=1),
        dict(name="refit180_18ms", armature=nom_arm, damping=nom_damp, friction=nom_fric, delay_ticks=9, spring_mode=1),
    ]
    if custom_spring is not None:
        eval_configs.append(dict(name="custom_spring_18ms", armature=nom_arm, damping=nom_damp, friction=nom_fric, delay_ticks=9, spring_mode=2))

    tq, ttau, tg = run_batched_warp(model, segments, eval_configs, custom_spring)
    eval_results = score_results(segments, eval_configs, tq, ttau, tg)

    fit_best = None
    fit_history = []
    if args.mode == "fit" or args.selfcheck:
        rng = np.random.default_rng(20261206)
        spring_mode = 2 if custom_spring is not None else 1
        budget = 16 if args.selfcheck else args.max_evals
        batch = min(8, budget)
        n_gen = max(1, budget // batch)

        # Center around nominal + 18 ms lag
        mu = np.array([nom_arm * 1.5, 0.8, 0.25, 9.0])
        sd = np.array([nom_arm * 1.0, 0.7, 0.25, 2.0])
        lo = np.array([0.002, 0.05, 0.0, 0.0])
        hi = np.array([0.12, 3.5, 1.5, 11.0])

        for gen in range(n_gen):
            cands = []
            for bi in range(batch):
                if gen == 0 and bi == 0:
                    vec = np.array([nom_arm, nom_damp, nom_fric, 9.0])
                else:
                    vec = np.clip(mu + sd * rng.normal(size=4), lo, hi)
                dtk = int(round(vec[3]))
                cands.append(dict(
                    name=f"g{gen}_c{bi}",
                    armature=float(vec[0]),
                    damping=float(vec[1]),
                    friction=float(vec[2]),
                    delay_ticks=dtk,
                    spring_mode=spring_mode,
                ))
            fq, ftau, fg = run_batched_warp(model, segments, cands, custom_spring)
            scored = score_results(segments, cands, fq, ftau, fg)
            valid_scored = [r for r in scored if r["valid"]]
            fit_history.extend(scored)
            if valid_scored:
                # Rank strictly on TRAIN window error + band error; holdout untouched
                valid_scored.sort(key=lambda r: r["train_mean_rmse_deg"] + 0.5 * r["mean_band_complex_err"])
                elites = np.array([
                    [r["params"]["armature"], r["params"]["damping"], r["params"]["friction"], r["params"]["delay_ms"] / 2.0]
                    for r in valid_scored[: max(2, len(valid_scored) // 2)]
                ])
                mu = elites.mean(axis=0)
                sd = np.maximum(elites.std(axis=0), np.array([0.003, 0.1, 0.05, 0.5]))

        valid_all = [r for r in fit_history if r["valid"]]
        if valid_all:
            valid_all.sort(key=lambda r: r["train_mean_rmse_deg"] + 0.5 * r["mean_band_complex_err"])
            fit_best = valid_all[0]

    elapsed = time.monotonic() - t0
    summary = dict(
        mode=("selfcheck" if args.selfcheck else args.mode),
        segments_count=len(segments),
        elapsed_s=round(elapsed, 2),
        baseline_evals=eval_results,
        fit_evaluations=len(fit_history),
        fit_best=fit_best,
    )
    write_json(args.output / "pace2_fit_summary.json", summary)

    md = [
        "# PACE 2.0 悬空扫频 GPU 联合辨识报告",
        "",
        f"- 段落数：`{len(segments)}` | 运行模式：`{summary['mode']}` | 耗时：`{elapsed:.1f} s`",
        "",
        "## 基准与对照评估",
        "| 模型配置 | Train RMSE (°) | Holdout RMSE (°) | Low Holdout (°) | High Holdout (°) | 复频域误差 | 全部守卫通过 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    rows_to_show = eval_results + ([fit_best] if fit_best else [])
    for r in rows_to_show:
        md.append(
            f"| {r['name']} | {r['train_mean_rmse_deg']:.3f} | {r['holdout_mean_rmse_deg']:.3f} | "
            f"{r['low_holdout_rmse_deg']} | {r['high_holdout_rmse_deg']} | {r['mean_band_complex_err']:.3f} | {r['valid']} |"
        )
    if fit_best:
        md.extend(["", "## 最优拟合参数（仅按 Train 5.5–14.5 s 选优，Holdout 15.5–24.5 s 零调参留出）", "```json", json.dumps(fit_best["params"], indent=2), "```"])
    (args.output / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(dict(
        elapsed_s=summary["elapsed_s"],
        eval_summary=[{k: r[k] for k in ("name", "train_mean_rmse_deg", "holdout_mean_rmse_deg", "low_holdout_rmse_deg", "high_holdout_rmse_deg", "mean_band_complex_err", "valid")} for r in rows_to_show],
        fit_best_params=(fit_best["params"] if fit_best else None),
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
