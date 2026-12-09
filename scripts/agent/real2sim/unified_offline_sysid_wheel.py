"""Unified offline dual-wheel identification (G=1.0, high-speed rolloff, lag).

Fits ONLY on 2026-10-21 suspended wheel bench `fit-complete`, then freezes and
blind-evaluates on:
  1. 2026-10-21 `validation-complete` (1 ms vs 0.5 ms convergence & MuJoCo check)
  2. 2026-12-05 post-rewiring `Jump10` airborne wheel segments
No hardware connection, no RL training, no modification to default assets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
DATA_OCT21 = ROOT / 'artifacts/real2sim/fixed-h7-fixed300-data-20261021'
JUMP10_ZIP = Path('/home/zn/.gemini/antigravity/brain/666bc8a1-21b3-47e0-a639-c8259949c967/'
                  '.user_uploaded/media_1796402739634_6e1c631b.zip')
XML_PATH = ROOT / 'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'
WHEEL_MECH_JSON = ROOT / 'resources/robots/chuanliantui_new_1/mjlab/wheel_mechanical.json'
OUT_DEFAULT = ROOT / 'artifacts/real2sim/20261205-unified-offline-sysid-01'
BENCH_CONFIG = ROOT / ('artifacts/real2sim/real2sim-wheel-response-h7-20261021/source/'
                       'deployment/H7_RL_ros/imcalib/config/machine_config.c')

I_WHEEL_BODY = 0.000620367874493  # kg*m^2 from chuanliantui.xml lfwheel/rfwheel Iyy


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_oct21_pulses(module, split: str, dt: float = 0.001) -> list[dict]:
    session = module.d.Session
    # The historical loader names today's H7 config. Its original bytes are archived.
    with patch.object(module.d, 'Session', lambda source, **_: session(source, config=BENCH_CONFIG)):
        _, pulses = module.load(split, dt=dt)
    return [dict(split=split, number=p.info['number'], side=p.side,
                 side_name=p.info['side'], command_nm=p.info['command_nm'],
                 dt=p.dt, on_s=p.on, off_s=p.off, time_s=p.time,
                 actual_v=p.actual_v, v0=float(p.v0[p.side]), grid=p.grid,
                 u_grid=p.u[:, p.side], acc=p.acc, dec=p.dec) for p in pulses]


def load_jump10_airborne_segments() -> list[dict]:
    if not JUMP10_ZIP.exists():
        raise FileNotFoundError(f'Missing Jump10 zip: {JUMP10_ZIP}')
    segments = []
    with zipfile.ZipFile(JUMP10_ZIP) as zf:
        names = zf.namelist()
        trials = sorted(set(
            n.split('/')[2] for n in names if '/01_试次数据/' in n and len(n.split('/')) >= 4
        ))

        def read_csv(member: str) -> dict[str, np.ndarray]:
            text = zf.read(member).decode('utf-8-sig')
            rows = list(csv.reader(io.StringIO(text)))
            return dict(zip(rows[0], np.array(rows[1:], dtype=np.float64).T))

        for tr in trials:
            ct_m = [n for n in names if f'/{tr}/H7控制.csv' in n]
            md_m = [n for n in names if f'/{tr}/模型输入动作.csv' in n]
            if not (ct_m and md_m):
                continue
            ct = read_csv(ct_m[0])
            md = read_csv(md_m[0])
            t_ct = ct['board_us'] * 1e-6
            t_md = md['board_us'] * 1e-6
            idx_md = np.clip(np.searchsorted(t_md, t_ct), 0, len(t_md) - 1)
            idx_md = np.where(
                (idx_md > 0) & (np.abs(t_md[idx_md - 1] - t_ct) < np.abs(t_md[idx_md] - t_ct)),
                idx_md - 1,
                idx_md,
            )
            sup = md['support_N'][idx_md]
            air = (sup < 5.0) & (np.abs(t_ct - t_md[idx_md]) < 0.015)
            padded = np.r_[False, air, False]
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:])
            gaps = np.flatnonzero(np.diff(t_ct) > .015) + 1
            runs = [(a, b) for lo, hi in zip(starts, ends)
                    for edges in [[lo, *gaps[(gaps > lo) & (gaps < hi)], hi]]
                    for a, b in zip(edges[:-1], edges[1:])]
            for seg_idx, (lo, hi) in enumerate(runs):
                # Subtract four complete 5 ms control frames at either edge.
                s, e = lo + 4, hi - 4
                if e - s < 15:
                    continue
                t_seg = t_ct[s:e] - t_ct[s]
                for side, ci, side_name in ((0, 4, 'left'), (1, 5, 'right')):
                    # Include up to 20ms history before s if available for causal delay warmup
                    pre = min(s, 4)
                    t_full = t_ct[s - pre:e] - t_ct[s]
                    u_full = ct[f'pd_Nm_{ci}'][s - pre:e]
                    v_seg = ct[f'current_{ci}'][s:e]
                    segments.append(dict(
                        trial=tr,
                        segment_id=seg_idx,
                        side=side,
                        side_name=side_name,
                        time_s=t_seg,
                        actual_v=v_seg,
                        v0=float(v_seg[0]),
                        u_time_s=t_full,
                        u_raw=u_full,
                    ))
    return segments


def rollout_wheel_ode(
    u_grid: np.ndarray,
    dt: float,
    v0: float,
    armature: float,
    damping: float,
    frictionloss: float,
    omega_knee: float | None,
    omega_noload: float | None,
    delay_ms: float,
    history: np.ndarray | None = None,
) -> np.ndarray:
    """Causal ODE integration matching G=1.0 unit-gain mechanical wheel + positive-power rolloff."""
    n = len(u_grid)
    j_tot = I_WHEEL_BODY + armature
    delay_steps = delay_ms * 1e-3 / dt
    k0 = int(np.floor(delay_steps))
    frac = delay_steps - k0

    command = u_grid if history is None else np.r_[history, u_grid]
    indices = np.arange(len(command) - n, len(command))
    idx0 = np.maximum(indices - k0, 0)
    idx1 = np.maximum(indices - k0 - 1, 0)
    u_del = (1.0 - frac) * command[idx0] + frac * command[idx1]

    v = np.empty(n + 1, dtype=np.float64)
    v[0] = v0
    has_rolloff = (omega_knee is not None) and (omega_noload is not None)
    span = max((omega_noload - omega_knee), 1e-6) if has_rolloff else 1.0

    # Semi-implicit Euler step with smooth/coulomb friction clamping at zero-crossing
    w = float(v0)
    for i in range(n):
        tau = float(u_del[i])
        if has_rolloff and (tau * w > 0.0):
            factor = min(1.0, max(0.0, (omega_noload - abs(w)) / span))
            tau *= factor
        # Passive losses
        if abs(w) < 1e-4 and abs(tau) <= frictionloss:
            w = 0.0
        else:
            drag = damping * w + frictionloss * np.tanh(w / 0.1)
            w_next = w + (tau - drag) / j_tot * dt
            # Prevent friction chatter overshooting zero when unpowered
            if abs(tau) < 1e-6 and (w * w_next < 0.0):
                w_next = 0.0
            w = w_next
        v[i + 1] = w
    return v


def rollout_wheel_mujoco(
    u_grid: np.ndarray,
    dt: float,
    v0: float,
    armature: float,
    damping: float,
    frictionloss: float,
    omega_knee: float | None,
    omega_noload: float | None,
    delay_ms: float,
    side: int,
) -> np.ndarray:
    """Verify rollout inside MuJoCo's actual implicitfast integrator (single hinge wheel)."""
    source = ET.parse(XML_PATH).getroot()
    name = ('lfwheel', 'rfwheel')[side]
    body = source.find(f'.//body[@name="{name}"]')
    joint = body.find('joint')
    inertial = body.find('inertial')
    root = ET.Element('mujoco')
    ET.SubElement(
        root, 'option', timestep=str(dt), gravity='0 0 0',
        integrator='implicitfast', solver='Newton', iterations='100', tolerance='1e-10',
    )
    b = ET.SubElement(ET.SubElement(root, 'worldbody'), 'body', name=name)
    ET.SubElement(
        b, 'joint', name=name, type='hinge', axis='0 1 0', limited='false',
        armature=str(armature), damping=str(damping), frictionloss=str(frictionloss),
    )
    ET.SubElement(b, 'inertial', mass=inertial.attrib['mass'], pos=inertial.attrib['pos'],
                  fullinertia=inertial.attrib['fullinertia'])
    ET.SubElement(root, 'actuator')
    ET.SubElement(root.find('actuator'), 'general', name=name + '_motor', joint=name,
                  gear='1', ctrlrange='-3.9 3.9', gaintype='fixed', gainprm='1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    data.qvel[0] = v0

    n = len(u_grid)
    delay_steps = delay_ms * 1e-3 / dt
    k0 = int(np.floor(delay_steps))
    frac = delay_steps - k0
    idx0 = np.clip(np.arange(n) - k0, 0, n - 1)
    idx1 = np.clip(np.arange(n) - k0 - 1, 0, n - 1)
    u_del = (1.0 - frac) * u_grid[idx0] + frac * u_grid[idx1]
    u_del = np.where(np.arange(n) < k0, u_grid[0], u_del)

    v = np.empty(n + 1, dtype=np.float64)
    v[0] = v0
    has_rolloff = (omega_knee is not None) and (omega_noload is not None)
    span = max((omega_noload - omega_knee), 1e-6) if has_rolloff else 1.0
    for i in range(n):
        tau = float(np.clip(u_del[i], -3.9, 3.9))
        w = float(data.qvel[0])
        if has_rolloff and (tau * w > 0.0):
            tau *= min(1.0, max(0.0, (omega_noload - abs(w)) / span))
        data.ctrl[0] = tau
        mujoco.mj_step(model, data)
        v[i + 1] = float(data.qvel[0])
    return v


def eval_oct21(pulses: list[dict], params_by_side: dict[int, dict], use_mujoco: bool = False) -> dict:
    errors_all = []
    per_pulse = []
    for p in pulses:
        prm = params_by_side[p['side']]
        fn = rollout_wheel_mujoco if use_mujoco else rollout_wheel_ode
        kwargs = dict(
            u_grid=p['u_grid'], dt=p['dt'], v0=p['v0'],
            armature=prm['armature'], damping=prm['damping'], frictionloss=prm['frictionloss'],
            omega_knee=prm.get('omega_knee'), omega_noload=prm.get('omega_noload'),
            delay_ms=prm.get('delay_ms', 0.0),
        )
        if use_mujoco:
            kwargs['side'] = p['side']
        v_grid = fn(**kwargs)
        pred = np.interp(p['time_s'], p['grid'], v_grid)
        mask = p['acc'] | p['dec']
        err = pred[mask] - p['actual_v'][mask]
        err_acc = pred[p['acc']] - p['actual_v'][p['acc']]
        err_dec = pred[p['dec']] - p['actual_v'][p['dec']]
        errors_all.append(err)
        per_pulse.append(dict(
            pulse=p['number'], side=p['side_name'], command_nm=p['command_nm'],
            rmse_rad_s=float(np.sqrt(np.mean(err ** 2))),
            acc_rmse_rad_s=float(np.sqrt(np.mean(err_acc ** 2))),
            dec_rmse_rad_s=float(np.sqrt(np.mean(err_dec ** 2))),
            mae_rad_s=float(np.mean(np.abs(err))),
            samples=int(mask.sum()),
            pred=pred,
        ))
    all_err = np.concatenate(errors_all)
    side_rmse = {}
    for s_name in ('left', 'right'):
        se = [np.sqrt(np.mean(e ** 2)) for p, e in zip(pulses, errors_all) if p['side_name'] == s_name]
        # sample-weighted
        se_cat = np.concatenate([e for p, e in zip(pulses, errors_all) if p['side_name'] == s_name])
        side_rmse[s_name] = float(np.sqrt(np.mean(se_cat ** 2)))
    return dict(
        overall_rmse_rad_s=float(np.sqrt(np.mean(all_err ** 2))),
        overall_mae_rad_s=float(np.mean(np.abs(all_err))),
        side_rmse_rad_s=side_rmse,
        samples=int(len(all_err)),
        per_pulse=[{k: v for k, v in r.items() if k != 'pred'} for r in per_pulse],
        _curves=per_pulse,
    )


def eval_jump10_airborne(segments: list[dict], params_by_side: dict[int, dict], dt: float = 0.001) -> dict:
    errors_all = []
    peak_errors = []
    by_side = {'left': [], 'right': []}
    curves = []
    for seg in segments:
        prm = params_by_side[seg['side']]
        t_end = float(seg['time_s'][-1])
        grid = np.arange(int(np.ceil(t_end / dt)) + 1) * dt
        # Zero-order hold on 5ms control steps relative to segment start
        history_grid = np.arange(-int(np.ceil(prm.get('delay_ms', 0.) * .001 / dt)), 0) * dt
        idx = np.searchsorted(seg['u_time_s'], np.r_[history_grid, grid[:-1]] + 1e-9, side='right') - 1
        idx = np.clip(idx, 0, len(seg['u_raw']) - 1)
        u_grid = seg['u_raw'][idx]
        v_grid = rollout_wheel_ode(
            u_grid=u_grid[len(history_grid):], dt=dt, v0=seg['v0'],
            armature=prm['armature'], damping=prm['damping'], frictionloss=prm['frictionloss'],
            omega_knee=prm.get('omega_knee'), omega_noload=prm.get('omega_noload'),
            delay_ms=prm.get('delay_ms', 0.0), history=u_grid[:len(history_grid)],
        )
        pred = np.interp(seg['time_s'], grid, v_grid)
        err = pred - seg['actual_v']
        errors_all.append(err)
        by_side[seg['side_name']].append(err)
        peak_errors.append(float(np.max(np.abs(pred)) - np.max(np.abs(seg['actual_v']))))
        curves.append(dict(
            trial=seg['trial'], side_name=seg['side_name'],
            time_s=seg['time_s'], actual_v=seg['actual_v'], pred_v=pred,
            rmse_rad_s=float(np.sqrt(np.mean(err ** 2))),
        ))
    all_err = np.concatenate(errors_all)
    return dict(
        segments=len(segments),
        samples=int(len(all_err)),
        overall_rmse_rad_s=float(np.sqrt(np.mean(all_err ** 2))),
        overall_mae_rad_s=float(np.mean(np.abs(all_err))),
        side_rmse_rad_s={k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in by_side.items()},
        mean_abs_peak_err_rad_s=float(np.mean(np.abs(peak_errors))),
        max_abs_peak_err_rad_s=float(np.max(np.abs(peak_errors))),
        signed_mean_peak_err_rad_s=float(np.mean(peak_errors)),
        _curves=curves,
        physical_segments=len(segments) // 2,
    )


def fit_oct21_train(train_pulses: list[dict]) -> dict:
    # Parameterization: [armature, damping, frictionloss, omega_knee, noload_margin, delay_ms]
    # so omega_noload = omega_knee + noload_margin >= omega_knee + 2.0
    lower = np.array([0.001, 0.0, 0.0, 20.0, 2.0, 0.0])
    upper = np.array([0.025, 0.05, 1.0, 62.0, 40.0, 20.0])
    scale = np.array([0.005, 0.005, 0.2, 10.0, 10.0, 5.0])
    starts = [
        np.array([0.0046, 0.002, 0.15, 50.0, 15.0, 6.0]),
        np.array([0.0060, 0.005, 0.25, 45.0, 20.0, 3.0]),
    ]

    def unpack(x: np.ndarray) -> dict:
        return dict(
            armature=float(x[0]),
            damping=float(x[1]),
            frictionloss=float(x[2]),
            omega_knee=float(x[3]),
            omega_noload=float(x[3] + x[4]),
            delay_ms=float(x[5]),
        )

    def fit_subset(pulses: list[dict], label: str) -> dict:
        best_x, best_cost = None, np.inf
        for x0 in starts:
            def residual(x: np.ndarray) -> np.ndarray:
                prm = unpack(x)
                chunks = []
                for p in pulses:
                    v_grid = rollout_wheel_ode(
                        p['u_grid'], p['dt'], p['v0'],
                        prm['armature'], prm['damping'], prm['frictionloss'],
                        prm['omega_knee'], prm['omega_noload'], prm['delay_ms'],
                    )
                    pred = np.interp(p['time_s'], p['grid'], v_grid)
                    err = pred - p['actual_v']
                    chunks.append(err[p['acc']] / np.sqrt(p['acc'].sum()))
                    chunks.append(err[p['dec']] / np.sqrt(p['dec'].sum()))
                return np.concatenate(chunks)

            res = least_squares(
                residual, np.clip(x0, lower + 1e-6, upper - 1e-6),
                bounds=(lower, upper), x_scale=scale,
                ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=250,
            )
            if res.cost < best_cost:
                best_cost = float(res.cost)
                best_x = res.x.copy()
        out = unpack(best_x)
        out['fit_cost'] = best_cost
        print(f'[fit {label}] cost={best_cost:.4f} params={out}', flush=True)
        return out

    per_side = {
        0: fit_subset([p for p in train_pulses if p['side'] == 0], 'left'),
        1: fit_subset([p for p in train_pulses if p['side'] == 1], 'right'),
    }
    sym = fit_subset(train_pulses, 'symmetric')
    return dict(per_side=per_side, symmetric={0: sym, 1: sym})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    sys.path.insert(0, str(ROOT / 'sim2sim'))
    from sim2sim.probe_h7_drive_response import load_data_module

    data_module = load_data_module()
    train_1ms = load_oct21_pulses(data_module, 'fit-complete')
    fitted = fit_oct21_train(train_1ms)
    val_1ms = load_oct21_pulses(data_module, 'validation-complete')
    val_05ms = load_oct21_pulses(data_module, 'validation-complete', dt=0.0005)
    jump_issue = None
    try:
        jump_segs = load_jump10_airborne_segments()
        if not jump_segs:
            jump_issue = 'No airborne segment met the strict mask.'
    except OSError as exc:
        jump_segs = []
        jump_issue = str(exc)

    # Baselines
    mech = json.loads(WHEEL_MECH_JSON.read_text())
    baseline_mech = {
        0: dict(armature=mech['armature'][0], damping=mech['damping'][0], frictionloss=mech['frictionloss'][0],
                omega_knee=None, omega_noload=None, delay_ms=0.0),
        1: dict(armature=mech['armature'][1], damping=mech['damping'][1], frictionloss=mech['frictionloss'][1],
                omega_knee=None, omega_noload=None, delay_ms=0.0),
    }
    baseline_xml = {
        0: dict(armature=0.008059703462667173, damping=0.0008386909038627643, frictionloss=0.25014413785584316,
                omega_knee=None, omega_noload=None, delay_ms=0.0),
        1: dict(armature=0.007556706598910691, damping=0.0045030235315654775, frictionloss=0.14246196042515477,
                omega_knee=None, omega_noload=None, delay_ms=0.0),
    }

    models = {
        'baseline_wheel_mechanical_json': baseline_mech,
        'baseline_chuanliantui_xml': baseline_xml,
        'fitted_g1_per_side': fitted['per_side'],
        'fitted_g1_symmetric': fitted['symmetric'],
    }

    # Causal integrity check: future actual_v unused
    p0 = val_1ms[0]
    ref_v = rollout_wheel_ode(
        p0['u_grid'], p0['dt'], p0['v0'],
        fitted['per_side'][p0['side']]['armature'],
        fitted['per_side'][p0['side']]['damping'],
        fitted['per_side'][p0['side']]['frictionloss'],
        fitted['per_side'][p0['side']]['omega_knee'],
        fitted['per_side'][p0['side']]['omega_noload'],
        fitted['per_side'][p0['side']]['delay_ms'],
    )
    saved_actual = p0['actual_v'].copy()
    p0['actual_v'][1:] = 1e8
    chk_v = rollout_wheel_ode(
        p0['u_grid'], p0['dt'], p0['v0'],
        fitted['per_side'][p0['side']]['armature'],
        fitted['per_side'][p0['side']]['damping'],
        fitted['per_side'][p0['side']]['frictionloss'],
        fitted['per_side'][p0['side']]['omega_knee'],
        fitted['per_side'][p0['side']]['omega_noload'],
        fitted['per_side'][p0['side']]['delay_ms'],
    )
    p0['actual_v'][:] = saved_actual
    assert np.array_equal(ref_v, chk_v)

    results = {}
    val_curves = {}
    jump_curves = {}
    for name, m in models.items():
        r_fit = eval_oct21(train_1ms, m, use_mujoco=False)
        r_val_1 = eval_oct21(val_1ms, m, use_mujoco=False)
        r_val_05 = eval_oct21(val_05ms, m, use_mujoco=False)
        r_val_mj = eval_oct21(val_1ms, m, use_mujoco=True)
        r_jump = eval_jump10_airborne(jump_segs, m, dt=0.001) if jump_segs else None
        rel_step_diff = abs(r_val_05['overall_rmse_rad_s'] - r_val_1['overall_rmse_rad_s']) / max(r_val_1['overall_rmse_rad_s'], 1e-9)
        mj_ode_diff = abs(r_val_mj['overall_rmse_rad_s'] - r_val_1['overall_rmse_rad_s'])
        val_curves[name] = r_val_mj.pop('_curves')
        if r_jump:
            jump_curves[name] = r_jump.pop('_curves')
        r_fit.pop('_curves'); r_val_1.pop('_curves'); r_val_05.pop('_curves')
        results[name] = dict(
            parameters={'left': m[0], 'right': m[1]},
            oct21_fit_1ms=r_fit,
            oct21_validation_1ms_ode=r_val_1,
            oct21_validation_0p5ms_ode=r_val_05,
            oct21_validation_1ms_mujoco=r_val_mj,
            oct21_step_convergence_rel_diff=float(rel_step_diff),
            oct21_mujoco_vs_ode_rmse_diff=float(mj_ode_diff),
            jump10_airborne_blind=r_jump,
        )
        print(
            f'[{name}] val_1ms_mj={r_val_mj["overall_rmse_rad_s"]:.3f} (0.5ms diff={rel_step_diff*100:.2f}%), '
            + (f'jump10_airborne={r_jump["overall_rmse_rad_s"]:.3f} rad/s, '
               f'jump10_peak_err={r_jump["mean_abs_peak_err_rad_s"]:.2f} rad/s' if r_jump else str(jump_issue)),
            flush=True,
        )

    payload = dict(
        scope='Unit-gain (G=1.0) mechanical wheel fit on 2026-10-21 fit-complete ONLY; blind holdout on validation-complete + 2026-12-05 Jump10 airborne segments',
        i_wheel_body_kg_m2=I_WHEEL_BODY,
        gain=1.0,
        jump10_issue=jump_issue,
        future_measured_speed_unused=True,
        inputs_sha256={
            'oct21_fit_outputs_csv': sha256_file(DATA_OCT21 / 'fit-complete-analysis/outputs.csv'),
            'oct21_val_outputs_csv': sha256_file(DATA_OCT21 / 'validation-complete-analysis/outputs.csv'),
            'wheel_mechanical_json': sha256_file(WHEEL_MECH_JSON),
            'chuanliantui_xml': sha256_file(XML_PATH),
            'jump10_zip': sha256_file(JUMP10_ZIP) if jump_segs else None,
            **{str(p.relative_to(ROOT)): sha256_file(p) for p in [BENCH_CONFIG, DATA_OCT21 / 'fit_capture.py',
                ROOT / 'sim2sim/probe_h7_drive_response.py',
                *(DATA_OCT21 / f'{split}{suffix}' for split in ('fit-complete', 'validation-complete')
                  for suffix in ('/meta.json', '/stream.jsonl', '-analysis/summary.json'))]},
        },
        models=results,
    )
    (args.output / 'wheel_sysid.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')

    # Plot validation comparison
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for col in range(4):
        ax = axes[0, col]
        p = val_1ms[col]
        t = p['time_s'] - p['on_s']
        ax.plot(t, p['actual_v'], 'k-', lw=1.6, label='Real')
        for mname, lbl, sty in [
            ('baseline_wheel_mechanical_json', 'Current wheel_mech', '--'),
            ('fitted_g1_per_side', 'Fitted G=1 per-side', '-'),
            ('fitted_g1_symmetric', 'Fitted G=1 sym', ':'),
        ]:
            ax.plot(t, val_curves[mname][col]['pred'], sty, lw=1.3, label=lbl)
        ax.set_title(f'Oct21 Val P{p["number"]} ({p["side_name"]}, {p["command_nm"]:+.0f} Nm)')
        ax.set_xlabel('Time from pulse on (s)')
        if col == 0:
            ax.set_ylabel('Wheel speed (rad/s)')
            ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    # Bottom row: 4 representative Jump10 airborne segments (pick largest duration / speed range)
    for ax in axes[1]:
        ax.set_axis_off()
    if jump_issue:
        axes[1, 0].text(0, .5, jump_issue, wrap=True)
    ranked = sorted(range(len(jump_segs)), key=lambda i: len(jump_segs[i]['time_s']) * np.ptp(jump_segs[i]['actual_v']), reverse=True)
    chosen_idxs = []
    seen_keys = set()
    for i in ranked:
        key = (jump_segs[i]['trial'], jump_segs[i]['side_name'])
        if key not in seen_keys:
            seen_keys.add(key)
            chosen_idxs.append(i)
        if len(chosen_idxs) == 4:
            break
    for col, idx in enumerate(chosen_idxs):
        ax = axes[1, col]
        ax.set_axis_on()
        seg = jump_segs[idx]
        ax.plot(seg['time_s'], seg['actual_v'], 'k-', lw=1.6, label='Real')
        for mname, lbl, sty in [
            ('baseline_wheel_mechanical_json', 'Current wheel_mech', '--'),
            ('fitted_g1_per_side', 'Fitted G=1 per-side', '-'),
            ('fitted_g1_symmetric', 'Fitted G=1 sym', ':'),
        ]:
            c = jump_curves[mname][idx]
            ax.plot(c['time_s'], c['pred_v'], sty, lw=1.3, label=lbl)
        ax.set_title(f'Jump10 {seg["trial"][:2]} {seg["side_name"]}')
        ax.set_xlabel('Airborne time (s)')
        if col == 0:
            ax.set_ylabel('Wheel speed (rad/s)')
            ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(args.output / 'wheel_validation.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
