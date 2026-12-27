"""Frozen Warp GPU Sim2Real comparison for Jump v8 6500 vs v6 5500 at output_scale=0.9 (36 Nm) and 1.0 (40 Nm).

Run from repo root:
PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \
    scripts/agent/fudan_ppo_jump/sim2real_20261219_v36.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import nominal_sysid
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from scripts.agent.fudan_ppo_jump import diagnose_20261217_handoff as d17
from scripts.agent.fudan_ppo_step.eval_handoff import policy_inputs, weights_sha
from scripts.agent.fudan_ppo_step.evaluate_sysid import identified_springs
from scripts.agent.real2sim.fit_leg_length_response import leg_pose

OUT = Path("artifacts/fudan_ppo_jump/20261219-v8-6500-v36-diag")
PT_WALK = d17.PT["walk"]
PT_V6 = d17.PT["jump"]
PT_V8 = Path("logs/mjlab/fudan_ppo_jump/20261217_v8_short_delay_resume5500_to6500_l40/model_final.pt")
SEED = d17.SEED


def leg_metrics_one(t_ms: np.ndarray, left_mm: np.ndarray, right_mm: np.ndarray,
                    air_ms: float, land_ms: float) -> dict[str, float] | None:
    ix = np.flatnonzero((t_ms >= air_ms - 0.01) & (t_ms <= land_ms - 50.0 + 0.01))
    if len(ix) == 0:
        return None
    both = np.maximum(left_mm, right_mm)
    k = ix[np.argmin(both[ix])]
    ib = np.flatnonzero(t_ms <= air_ms + 10.0)
    avg = 0.5 * (left_mm + right_mm)
    ext = ib[np.argmax(avg[ib])]
    preland_idx = int(np.argmin(np.abs(t_ms - (land_ms - 50.0))))

    def longest(limit: float) -> float:
        r = np.flatnonzero(np.diff(np.r_[False, both[ix] <= limit, False].astype(int))).reshape(-1, 2)
        return float(max([0] + [5 * (b - a) for a, b in r]))

    return {
        "extension_mm": float(avg[ext]),
        "both_mm": float(both[k]),
        "gap_mm": float(abs(left_mm[k] - right_mm[k])),
        "longest180_ms": longest(180.0),
        "both170_ms": float(5 * np.sum(both[ix] <= 170.0)),
        "both160_ms": float(5 * np.sum(both[ix] <= 160.0)),
        "preland_avg_mm": float(avg[preland_idx]),
        "air_ms": float(air_ms),
        "land_ms": float(land_ms),
        "air_to_land_ms": float(land_ms - air_ms),
    }


def run_one(walk, jump, label: str, output_scale: float, delay_shift_ms: float = 0.0) -> dict:
    start, ticks = 150, 370
    cases = [c for c in d17.jump_cases() if c["real_id"] or c["group"] == "stand_176"]
    # Keep only unique nominal cases (avoid duplicating lag variants; run shift globally)
    cases = [c for c in cases if c["hip_delay_delta_ms"] == 0.0]
    n = len(cases)
    torch.manual_seed(SEED)
    cfg = nominal_sysid(jump_config(peak_additive=True, real_plant_training=True))
    cfg.env.reset_velocity_range = [0.0, 0.0]
    env = JumpEnv(n, SEED, "cuda:0", True, cfg=cfg, record_flat=True)
    try:
        with identified_springs(True) as plant:
            a, sim = env.action, env.env.sim
            ten = env.commands.new_tensor
            if plant:
                sim.model.dof_frictionloss[:, a._motor_v_adr[a._leg_action_ids]] = ten(plant["hip_friction_nm"])
            env.reset_idx(torch.arange(n, device=env.device))
            sim.data.qvel[:, 0] = ten([c["root_vx0"] for c in cases])
            sim.forward()
            env.env.scene.update(dt=0.001)
            if delay_shift_ms != 0.0:
                a.hip_torque_delays_ms += delay_shift_ms
                a._hip_torque_ticks.copy_(a.hip_torque_delays_ms.long())
                a._hip_torque_fraction.copy_(a.hip_torque_delays_ms - a._hip_torque_ticks)
                a._hip_torque_fifo = torch.cat((a._hip_torque_fifo, a._hip_torque_fifo[:2].clone()))

            # Post-clip scaling hook matching Jetson output_scale (per-env active mask!)
            scale_state = {"vec": torch.ones((n, 1), device=env.device)}
            orig_apply = a.apply_actions

            def scaled_apply():
                orig_apply()
                if output_scale != 1.0:
                    legs, wheels = a._leg_action_ids, a._wheel_action_ids
                    sv = scale_state["vec"]
                    a._entity.set_joint_effort_target(
                        a._motor_response_torque[:, legs] * sv, joint_ids=a._physical_joint_ids[legs]
                    )
                    a._entity.set_joint_effort_target(
                        a._motor_response_torque[:, wheels] * sv, joint_ids=a._physical_joint_ids[wheels]
                    )

            a.apply_actions = scaled_apply

            orig_frame = env.trace_frame
            env.trace_frame = lambda: torch.cat((orig_frame(), env.env.scene["jump_wheel"].data.force[:, :, 2].abs()), 1)
            cmds = ten(d17.jump_schedule(cases, ticks, start))
            env.commands.copy_(cmds[0, :, :3])
            obs, _, _, done, _, _ = env.step(torch.zeros_like(a.raw_action), auto_reset=False, resample=False)
            assert not done.any()
            probe = d17.PdProbe(env)
            sw = torch.full((n,), -1, dtype=torch.long, device=env.device)
            low, high, air, land = (torch.zeros_like(sw) for _ in range(4))
            rows = []
            profiles = []
            wh = jh = None
            bias = ten([c["roll_offset_deg"] for c in cases]).deg2rad()
            shift_bias = bias.ne(0)

            for k in range(ticks):
                walking = (sw > 0) & (sw <= k)
                active = (k >= start) & ~walking
                scale_state["vec"] = torch.where(active, output_scale, 1.0)[:, None]
                cmd = cmds[k, :, :3].clone()
                if k >= start:
                    since = (k - sw).clamp(0, ticks - start - 1)
                    cmd[walking] = cmds[start + since[walking], env.action._env_ids[walking], :3]
                    cmd[active, 0:2] = cmds[k, active, 3:]
                env_cmd = cmd.clone()
                env_cmd[active, 2] = 0.26
                obs = update_evaluation_commands(env, env_cmd, obs)
                jo = obs.clone()
                jo[:, 6:8] = torch.where((active | (k < start))[:, None], cmds[k, :, 3:], cmd[:, :2]) * ten([3.0, 0.25])
                jo[:, 8] = 1.3
                wo = obs.clone()
                wo[:, 6:9] = cmd * ten([2.0, 0.25, 5.0])
                for frame in (jo, wo):
                    x, y, z = frame[:, 3:6].unbind(-1)
                    c, s = np.cos(np.deg2rad(2)), np.sin(np.deg2rad(2))
                    rx, rz = c * x + s * z, -s * x + c * z
                    ry = y * bias.cos() - rz * bias.sin()
                    rz = y * bias.sin() + rz * bias.cos()
                    frame[shift_bias, 3:6] = torch.stack([c * rx - s * rz, ry, s * rx + c * rz], 1)[shift_bias]
                jh = jo.repeat(1, 5) if jh is None else torch.cat((jh[:, 25:], jo), 1)
                wh = wo.repeat(1, 5) if wh is None else torch.cat((wh[:, 25:], wo), 1)
                out = torch.where(active[:, None], jump.act_inference(jo, jh)[0], walk.act_inference(wo, wh)[0])
                profiles.append(active.cpu().numpy())
                env.substeps.clear()
                obs, _, _, done, _, _ = env.step(out, auto_reset=False, resample=False)
                tr = torch.stack(env.substeps)
                rows.append(tr)
                if k >= start:
                    load = tr[4, :, -2:].mean(1)
                    low = torch.where(active & (load < 35.0), low + 1, 0)
                    air = torch.where((air == 0) & (low >= 4), k - start + 1, air)
                    high = torch.where(active & (air > 0) & (load > 35.0), high + 1, 0)
                    land = torch.where((land == 0) & (high >= 6), k - start + 1, land)
                    sw = torch.where(active & (land > 0) & (k - start + 1 >= land + 20), k + 1, sw)

            arr = probe.arrays()
            ms = torch.cat(rows, 0).cpu().numpy()
            assert np.isfinite(ms).all()
            legs_all = leg_pose(arr["hips"])[0] * 1000.0  # [T_pd, n, 2]
            req_all = arr["req"] * output_scale  # scaled effective request for Jump phase
            angles_all = arr["angles"]  # [T_pd, n, 2] roll, pitch deg
            body_force = ms[:, :, 10]  # [T_ms, n]
            # Roll/pitch from trace frame cols (let's use gravity vector cols if needed or check d17)
            prof_arr = np.stack(profiles, 0)  # [ticks, n]
            air_np = air.cpu().numpy()
            land_np = land.cpu().numpy()
            sw_np = sw.cpu().numpy()

            per_case = []
            body_contacts = 0
            limit_nm = 40.0 * output_scale
            for i in range(n):
                if air_np[i] == 0 or land_np[i] == 0 or sw_np[i] < 0:
                    continue
                pd_start = start * 2
                pd_end = int(sw_np[i]) * 2
                t_ms = np.arange(pd_end - pd_start) * 5.0
                l_mm = legs_all[pd_start:pd_end, i, 0]
                r_mm = legs_all[pd_start:pd_end, i, 1]
                met = leg_metrics_one(t_ms, l_mm, r_mm, float(air_np[i] * 10.0), float(land_np[i] * 10.0))
                if met is None:
                    continue
                req_seg = req_all[pd_start:pd_end, i, :4]
                sat_pct = float(100.0 * (np.abs(req_seg) >= limit_nm - 0.001).mean())
                b_cnt = float(np.max(body_force[start * 10 : int(sw_np[i]) * 10, i]))
                if b_cnt > 1.0:
                    body_contacts += 1
                met["sat_pct"] = sat_pct
                met["body_force_max"] = b_cnt
                met["case"] = cases[i]["real_id"] or cases[i]["group"]
                per_case.append(met)

            def med(k):
                return float(np.median([x[k] for x in per_case]))

            return {
                "label": label,
                "output_scale": output_scale,
                "hip_limit_nm": limit_nm,
                "delay_shift_ms": delay_shift_ms,
                "total_cases": n,
                "switched_cases": len(per_case),
                "body_contacts": body_contacts,
                "medians": {k: med(k) for k in ("extension_mm", "both_mm", "gap_mm", "longest180_ms", "both170_ms", "both160_ms", "preland_avg_mm", "air_to_land_ms", "sat_pct")},
                "cases": per_case,
            }
    finally:
        env.close()


def main() -> None:
    assert os.environ.get("MUJOCO_GL") == "egl" and torch.cuda.is_available()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), patch("torch.optim.Adam.step", side_effect=AssertionError("Frozen only")), patch(
        "torch.optim.AdamW.step", side_effect=AssertionError("Frozen only")
    ):
        (walk, _), = policy_inputs([PT_WALK])
        v6, _ = load_jump_policy(PT_V6, "cuda:0")
        v6.eval().requires_grad_(False)
        v8, _ = load_jump_policy(PT_V8, "cuda:0")
        v8.eval().requires_grad_(False)

        configs = [
            ("v6_5500_scale1.0_nom", v6, 1.0, 0.0),
            ("v6_5500_scale0.9_nom", v6, 0.9, 0.0),
            ("v8_6500_scale1.0_nom", v8, 1.0, 0.0),
            ("v8_6500_scale0.9_nom", v8, 0.9, 0.0),
            ("v8_6500_scale0.9_lag-4ms", v8, 0.9, -4.0),
            ("v6_5500_scale0.9_lag-4ms", v6, 0.9, -4.0),
        ]
        results = {}
        for label, net, scale, shift in configs:
            res = run_one(walk, net, label, scale, shift)
            results[label] = res
            m = res["medians"]
            print(
                f"{label:26s} | sw={res['switched_cases']}/{res['total_cases']} bc={res['body_contacts']} | "
                f"ext={m['extension_mm']:.1f} both={m['both_mm']:.1f} gap={m['gap_mm']:.1f} "
                f"<=180={m['longest180_ms']:.0f} <=170={m['both170_ms']:.0f} pre={m['preland_avg_mm']:.1f} "
                f"a2l={m['air_to_land_ms']:.0f} sat={m['sat_pct']:.2f}%",
                flush=True,
            )

        (OUT / "stage3_sim2real_09.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
