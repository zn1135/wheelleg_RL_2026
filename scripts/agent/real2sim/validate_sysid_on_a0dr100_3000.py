"""Zero-parameter-change cross-policy GPU validation on the 100.3s A0DR100-3000 real log."""
from __future__ import annotations

import copy
from functools import lru_cache
import json
from pathlib import Path
import time
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import (
    FITTED_G1_SYMMETRIC,
    record as wheel_record,
)
from ct_mjlab.envs.chuanliantui.gas_spring import (
    SPRING_DAMPING,
    SPRING_FORCE_LIMIT,
    SPRING_FORCE_MAX_REFERENCE,
    SPRING_INITIAL_COMPRESSION,
    SPRING_REFERENCE_STROKE,
)
from ct_mjlab.envs.chuanliantui.model import closed_chain_residual
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import mesh_vertices
from ct_mjlab.fudan_ppo_walk.policy import load_policy

from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    ALPHA,
    CENTER,
    LIMIT,
    NET_ORDER,
    SIGN,
    error,
    fields,
    gravity,
    nearest,
    pd_torque,
    previous,
    read_csv,
    rotate_gravity,
    sha,
    unpack_checked,
    write_json,
)
from scripts.agent.real2sim.id_walk6838_pace_1_precheck import Geometry, WHEELS
from scripts.agent.real2sim.id_walk6838_pace_2_baseline import (
    ACTION_TRANSPORT_S,
    H7_ORDER,
    PARAMETERS_P1,
    PARAMETERS_P2,
    PASSIVE_FIELDS,
    PAST,
    PD_PERIOD,
    Replay,
    TRACE,
    addresses,
    check_state,
    make_model,
    summarize,
    write_controls,
)

ROOT = Path(__file__).resolve().parents[3]
ZIP_A0 = Path('/home/zn/桌面/交接包/旧车A0DR100_3000轮行走实测交接包_20261205.zip')
OUT_A0 = ROOT / 'artifacts/real2sim/20261206-a0dr100-3000-sysid-val-01'
RUN_A0 = ROOT / 'logs/mjlab/fudan_ppo_walk/20261205_a0_dr100_resume1000_to3000_01'
MODEL_A0 = RUN_A0 / 'model_final.pt'
SHA_A0 = 'b96304ec2ee8e7f24cb85af3d75d42f3e021a9bc95c782f74cab75246b327bb6'
FROZEN_CANDIDATES = ROOT / 'artifacts/real2sim/20261205-walk6838-pace-sysid-01/candidates_frozen.json'
ORIGIN_US_A0 = 1076244123

WINDOWS_A0 = [
    dict(id='w1_cruise', part='val', start_s=3.0, stop_s=6.5, desc='低位起步巡航'),
    dict(id='w2_turn', part='val', start_s=12.0, stop_s=15.5, desc='低位转向/加减速'),
    dict(id='w3_height_up', part='val', start_s=23.0, stop_s=27.0, desc='升腿至 0.30m 高位'),
    dict(id='w4_height_down', part='val', start_s=30.5, stop_s=34.5, desc='高位回落与快走'),
    dict(id='w5_fast_sat1', part='val', start_s=42.0, stop_s=46.0, desc='±3 m/s 急加减速与轮饱和'),
    dict(id='w6_fast_sat2', part='val', start_s=52.0, stop_s=56.0, desc='高频变向与轮饱和'),
    dict(id='w7_calm', part='val', start_s=63.0, stop_s=67.0, desc='低位平稳前走'),
    dict(id='w8_late_drive', part='val', start_s=92.0, stop_s=96.0, desc='末段高速行驶'),
]

CANDIDATE_NAMES = (
    'nominal',
    'A0_wheel',
    'P1_command',
    'P1_torque',
    'P2',
    'A0_plus_P2_body',
)


def load_frozen_a0(device='cpu'):
    assert sha(MODEL_A0.read_bytes()) == SHA_A0
    policy, checkpoint = load_policy(MODEL_A0, device)
    control = checkpoint['control']
    assert checkpoint['control_timing'] == dict(physics_dt=0.001, pd_dt=0.005, policy_dt=0.01)
    assert [control[k] for k in ('pd_decimation', 'decimation', 'leg_stiffness',
                                 'leg_damping', 'wheel_stiffness')] == [5, 10, 20.0, 1.0, 0.1]
    policy.requires_grad_(False)
    return policy, control, {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}


def audit_frozen_a0(policy, before, guard):
    assert sha(MODEL_A0.read_bytes()) == SHA_A0
    assert guard.call_count == 0
    assert all(torch.equal(v.detach().cpu(), before[k]) for k, v in policy.state_dict().items())
    return dict(checkpoint_sha256=SHA_A0, weight_tensors_unchanged=True, adam_step_calls=0)


def prepare_a0(zip_path: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'prepared_dataset.npz').exists() and (out / 'stage0_audit.json').exists():
        audit = json.loads((out / 'stage0_audit.json').read_text(encoding='utf-8'))
        if audit.get('model_audit', {}).get('checkpoint_sha256') == SHA_A0:
            return np.load(out / 'prepared_dataset.npz'), audit

    raw, verified = unpack_checked(zip_path, out)
    meta = dict(l.split('=', 1) for l in (raw / '原始日志/engine.meta').read_text().splitlines())
    assert meta['checkpoint_sha256'] == SHA_A0
    model, control, feedback = [
        read_csv(raw / '数据' / name) for name in ('模型输入动作.csv', 'H7控制.csv', 'H7反馈.csv')
    ]
    m_us, c_us, f_us = [t['board_us'] for t in (model, control, feedback)]
    assert (len(m_us), len(c_us), len(f_us)) == (10030, 20062, 20062)
    assert c_us[0] == ORIGIN_US_A0 and c_us[-1] == 1176549130
    assert np.all(model['phase'] == 0)
    assert np.all(model['reset_count'] == 2) and np.all(control['reset_count'] == 2)
    for t in (control, feedback):
        assert np.all(t['fault'] == 0) and np.ptp(t['drops']) == 0

    warmup = (control['flags'].astype(int) & 64) != 0
    active = (control['flags'].astype(int) & 4) != 0
    valid = active & ~warmup
    assert valid.sum() == 20058 and np.all(valid[4:])

    f_at_c = nearest(f_us, c_us)
    f_before_m = previous(f_us, m_us)
    assert f_before_m.min() >= 0 and np.max(np.abs(f_us[f_at_c] - c_us)) <= 10

    lat_raw = json.loads((raw / '核验/时延与动作请求对应.json').read_text())
    latency = dict(zip(lat_raw['columns'], np.array(lat_raw['rows'], dtype=np.int64).T, strict=True))
    assert len(latency['input_board_us']) == 10029
    assert np.array_equal(latency['input_board_us'], m_us[:-1])
    assert np.array_equal(latency['request_sequence'], model['sequence'][:-1])
    adopt_us = np.r_[
        m_us[:-1] + latency['input_to_first_pd_us'],
        m_us[-1] + int(np.median(latency['input_to_first_pd_us'])),
    ]
    m_at_c = previous(adopt_us, c_us)
    safe_idx = m_at_c.clip(min=0)

    obs = fields(model, 'obs', 25)
    history = fields(model, 'history', 125)
    actions = fields(model, 'action', 6)
    target, current, vel, torque, request = [
        fields(control, k, 6) for k in ('target', 'current', 'velocity', 'pd_Nm', 'request_Nm')
    ]
    recomputed = pd_torque(target.astype('f'), current.astype('f'), vel.astype('f'))
    pd_err = error(recomputed[valid] - torque[valid])
    assert pd_err['max_abs'] < 1e-5, pd_err
    assert np.max(np.abs(torque[valid] * SIGN - request[valid])) < 1e-5

    torch.set_num_threads(1)
    policy, cfg, before = load_frozen_a0('cpu')
    with torch.inference_mode(), patch('torch.optim.Adam.step', side_effect=AssertionError('Frozen policy')) as guard:
        predicted, _ = policy.act_inference(
            torch.tensor(obs, dtype=torch.float32),
            torch.tensor(history, dtype=torch.float32),
        )
        inference_err = error(predicted.numpy() - actions)
        model_audit = audit_frozen_a0(policy, before, guard)
    assert inference_err['max_abs'] < 1e-4, inference_err

    from_action = np.concatenate((
        np.clip(
            np.array(cfg['nominal_leg_positions']) + 0.5 * actions[:, [0, 1, 3, 4]].clip(-100, 100),
            CENTER - 3.14,
            CENTER + 3.14,
        ),
        (10.0 * actions[:, [2, 5]].clip(-100, 100)).clip(-150, 150),
    ), axis=1)
    target_err = error(target[valid] - from_action[safe_idx[valid]])
    assert np.all(m_at_c[valid] >= 0) and target_err['max_abs'] < 2e-5, target_err

    quat = fields(feedback, 'quat', 4)
    gyro = fields(feedback, 'gyro_rad_s', 3)
    filt = gyro.copy()
    for i in range(1, len(filt)):
        filt[i, 0] = filt[i - 1, 0] + ALPHA * (gyro[i, 0] - filt[i - 1, 0])
    g = gravity(quat[f_before_m])
    settled = m_us > m_us[0] + 500_000
    gyro_err = error((0.25 * filt[f_before_m] - obs[:, :3])[settled])
    grav_err = error((rotate_gravity(g, -2.0) - obs[:, 3:6])[settled])
    assert gyro_err['max_abs'] < 1e-5 and grav_err['max_abs'] < 1e-5, (gyro_err, grav_err)

    dataset = dict(
        control_us=c_us,
        feedback_us=f_us,
        model_us=m_us,
        feedback_at_control=f_at_c,
        model_at_control=m_at_c,
        control_s=(c_us - ORIGIN_US_A0) * 1e-6,
        valid=valid,
        wheel_sat_l=np.abs(request[:, 4]) >= 3.9 - 1e-6,
        wheel_sat_r=np.abs(request[:, 5]) >= 3.9 - 1e-6,
        obs=obs,
        history=history,
        action=actions,
        target=target,
        current=current,
        velocity=vel,
        pd=torque,
        request=request,
        quat=quat,
        gyro=gyro,
        filtered_gyro_x=filt[:, 0],
        hip_feedback=fields(feedback, 'hip_feedback_Nm', 4),
        leg=np.stack((fields(feedback, 'left_leg', 4), fields(feedback, 'right_leg', 4)), axis=1),
        hip_to_wheel=feedback['hip_to_wheel_m'],
    )
    np.savez_compressed(out / 'prepared_dataset.npz', **dataset)
    audit = dict(
        verified_files=verified,
        model_audit=model_audit,
        inference_error=inference_err,
        pd_recompute_error=pd_err,
        target_from_action_error=target_err,
        gyro_8hz_lpf_error=gyro_err,
        gravity_minus2deg_error=grav_err,
        valid_control_rows=int(valid.sum()),
        total_control_rows=int(len(valid)),
    )
    write_json(out / 'stage0_audit.json', audit)
    return dataset, audit


class A0Windows:
    def __init__(self, dataset, windows):
        self.raw = dataset
        self.geometry = Geometry()
        self.windows = windows
        self.assemble()

    def assemble(self):
        d = self.raw
        c, m = d['control_us'], d['model_us']
        self.first = [int(np.searchsorted(c, ORIGIN_US_A0 + round(w['start_s'] * 1e6))) for w in self.windows]
        self.t0 = c[self.first]
        self.length = np.asarray([
            len(np.arange(t, ORIGIN_US_A0 + round(w['stop_s'] * 1e6), 5000))
            for t, w in zip(self.t0, self.windows)
        ])
        self.count = int(self.length.max())
        ticks = self.t0[None, :] + np.arange(-PAST, self.count)[:, None] * 5000
        idx = nearest(c, ticks)
        self.time_s = (ticks[PAST:] - ORIGIN_US_A0) * 1e-6
        self.valid = np.arange(self.count)[:, None] < self.length
        assert np.abs(c[idx[PAST:]][self.valid] - ticks[PAST:][self.valid]).max() <= 100
        assert d['valid'][idx[PAST:]][self.valid].all()
        source_row = np.minimum(np.arange(self.count)[:, None], self.length[None, :] - 1)
        ctrl = idx[PAST:][source_row, np.arange(len(self.windows))]
        self.targets = np.concatenate((d['target'][idx[:PAST]], d['target'][ctrl]))
        self.prior_pd = d['pd'][idx[:PAST]]
        mi = previous(m, ticks[PAST:] + 1000).clip(min=0)
        self.commands = d['obs'][mi[source_row, np.arange(len(self.windows))], 6:9]
        expected_request = self.t0 + 1000
        first_tick_policy = np.abs(m[nearest(m, expected_request)] - expected_request) < 500
        self.policy_phase = (~first_tick_policy).astype(np.int64)
        phase_delta = expected_request + self.policy_phase * 5000
        assert np.abs(m[nearest(m, phase_delta)] - phase_delta).max() < 500
        seeds = previous(m, self.t0)
        self.history = d['history'][seeds].reshape(-1, 5, 25)
        self.last_action = d['action'][seeds]
        fb = d['feedback_at_control'][ctrl]
        q = d['quat'][fb]
        roll_pitch = Rotation.from_quat(q.reshape(-1, 4), scalar_first=True).as_euler('xyz')[:, :2].reshape(self.count, -1, 2)
        self.real = dict(
            hip=d['current'][ctrl, :4],
            velocity=d['velocity'][ctrl],
            target=d['target'][ctrl],
            pd=d['pd'][ctrl],
            leg=d['leg'][fb, :, 0],
            hip_to_wheel=d['hip_to_wheel'][fb, None],
            roll_pitch=roll_pitch,
            gyro=d['gyro'][fb],
            gyro_filtered_x=d['filtered_gyro_x'][fb, None],
        )
        self.wheel_sat = np.stack((d['wheel_sat_l'][ctrl], d['wheel_sat_r'][ctrl]), axis=-1)

    @lru_cache(maxsize=512)
    def initial(self, index, bias, rolling_start=True):
        d, g = self.raw, self.geometry
        i = self.first[index]
        f = d['feedback_at_control'][i]
        qpos, gap = g.pose(d['current'][i, :4] + np.asarray(bias), d['quat'][f])
        v = d['velocity'][i]
        qvel = g.tangent() @ v[:4]
        qvel[addresses(g.model, WHEELS, 'dofadr')] = v[4:]
        yaw = Rotation.from_quat(qpos[3:7], scalar_first=True).as_euler('xyz')[2]
        speed = (0.0525 * 0.5 * v[4:].sum()) if rolling_start else 0.0
        qvel[:3] = speed * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        qvel[3:6] = d['gyro'][f]
        wheels = [g.model.body(name).id for name in WHEELS]
        bottoms = np.array([
            min(float(mesh_vertices(g.model, g.data, j)[:, 2].min()) for j in g.solver.collision if g.model.geom_bodyid[j] == wheel)
            for wheel in wheels
        ])
        qpos[2] = -bottoms.min()
        g.data.qpos[:] = qpos
        mujoco.mj_kinematics(g.model, g.data)
        assert closed_chain_residual(g.model, g.data) < 1e-8
        float_pose = qpos.astype(np.float32)
        g.data.qpos[:] = float_pose
        mujoco.mj_kinematics(g.model, g.data)
        float_gap = closed_chain_residual(g.model, g.data)
        assert float_gap < 3e-7
        return qpos, qvel, dict(
            closure_m=gap,
            float32_closure_m=float_gap,
            vx_body_m_s=float(speed),
            wheel_clearance_m=(bottoms - bottoms.min()).tolist(),
            source_control_board_us=int(d['control_us'][i]),
        )


class A0ValidationReplay(Replay):
    def configure(self, candidates):
        bias = super().configure(candidates)
        model = self.model
        values = {field: np.repeat(getattr(model, field).copy()[None], self.population, axis=0) for field in PASSIVE_FIELDS}
        # Re-apply hip values from super().configure (stored in self.model_fields) and override wheels per candidate.
        for field in PASSIVE_FIELDS:
            cur = self.model_fields[field].cpu().numpy().reshape(self.population, self.windows, -1)[:, 0, :]
            values[field] = cur.copy()
        for k, c in enumerate(candidates):
            w = c.get('wheel')
            if w is not None:
                values['dof_armature'][k, self.jv[4:6]] = w['armature']
                values['dof_damping'][k, self.jv[4:6]] = w['damping']
                values['dof_frictionloss'][k, self.jv[4:6]] = w['frictionloss']
        for field, value in values.items():
            self.model_fields[field].copy_(self.tensor(np.repeat(value, self.windows, axis=0)))
        self.mw.set_const(self.gm, self.gd, restore=False)
        return bias

    def capture_substep(self):
        wp.launch(write_controls, self.worlds, [
            *self.launch_controls, 0,
            SPRING_INITIAL_COMPRESSION, SPRING_FORCE_MAX_REFERENCE / SPRING_REFERENCE_STROKE,
            SPRING_DAMPING, SPRING_FORCE_LIMIT,
        ], stream=self.warp_stream)
        self.mw.step(self.gm, self.gd)
        wp.launch(check_state, self.worlds, self.launch_checks, stream=self.warp_stream)
        self.stream.synchronize()
        with wp.ScopedCapture(stream=self.warp_stream) as capture:
            wp.launch(write_controls, self.worlds, [
                *self.launch_controls, 0,
                SPRING_INITIAL_COMPRESSION, SPRING_FORCE_MAX_REFERENCE / SPRING_REFERENCE_STROKE,
                SPRING_DAMPING, SPRING_FORCE_LIMIT,
            ], stream=self.warp_stream)
            self.mw.step(self.gm, self.gd)
            wp.launch(check_state, self.worlds, self.launch_checks, stream=self.warp_stream)
        self.graph = capture.graph

    def rollout(self, candidates, mode, initial):
        bias = self.configure(candidates)
        if self.graph is None:
            self.q.copy_(self.tensor(np.stack([q for q, _, _ in initial])))
            self.v.zero_()
            self.mw.forward(self.gm, self.gd)
            self.capture_substep()
        self.mw.reset_data(self.gm, self.gd)
        self.q.copy_(self.tensor(np.stack([q for q, _, _ in initial])))
        self.v.copy_(self.tensor(np.stack([v for _, v, _ in initial])))
        self.mw.kinematics(self.gm, self.gd)
        self.worst_gap.zero_()
        self.worst_knee.zero_()
        self.status.zero_()

        modes = [c['delay_mode'] for c in candidates]
        command_steps = self.tensor(np.repeat([round(c['delay_ms'] / 5.0) if m == 'command' else 0
                                               for c, m in zip(candidates, modes)], self.windows), torch.long)
        torque_steps = self.tensor(np.repeat([round(c['delay_ms'] * 0.001 / self.dt) if m == 'torque' else 0
                                              for c, m in zip(candidates, modes)], self.windows), torch.long)
        ring_targets = [self.targets[i].repeat(self.population, 1) for i in range(PAST)]
        ring_torques = [self.repeat(sample) for sample in self.inputs.prior_pd]

        # Wheel delay + positive-power rolloff state (matching wheel_motor.py)
        w_delay_ticks = [((c['wheel']['request_delay_ms'] if c.get('wheel') else 0.0) / (1000.0 * self.dt)) for c in candidates]
        w_taps = self.tensor(np.repeat([int(np.floor(t)) for t in w_delay_ticks], self.windows), torch.long)
        w_frac = self.tensor(np.repeat([t - np.floor(t) for t in w_delay_ticks], self.windows), torch.float32)[:, None]
        w_has_rolloff = self.tensor(np.repeat([bool(c.get('wheel') and c['wheel'].get('rolloff')) for c in candidates], self.windows), torch.bool)[:, None]
        w_knee = self.tensor(np.repeat([c['wheel']['rolloff'][0] if (c.get('wheel') and c['wheel'].get('rolloff')) else 1.0 for c in candidates], self.windows), torch.float32)[:, None]
        w_noload = self.tensor(np.repeat([c['wheel']['rolloff'][1] if (c.get('wheel') and c['wheel'].get('rolloff')) else 2.0 for c in candidates], self.windows), torch.float32)[:, None]
        w_buf_len = int(w_taps.max().item()) + 2
        w_buf = self.repeat(self.inputs.prior_pd[-1, :, 4:])[None].repeat(w_buf_len, 1, 1)
        w_head = 0

        history = self.repeat(self.inputs.history)
        last_action = self.repeat(self.inputs.last_action).clamp(-100, 100)
        gx = self.repeat(self.inputs.raw['filtered_gyro_x'][self.inputs.raw['feedback_at_control'][self.inputs.first]])
        traces = self.tensor(np.zeros((self.inputs.count, self.worlds, 40), dtype=np.float32))
        pd_check_t = torch.zeros((), device=self.device)
        co, si = np.cos(np.deg2rad(-2.0)), np.sin(np.deg2rad(-2.0))
        assert int(np.ceil(ACTION_TRANSPORT_S / PD_PERIOD)) == 1
        deploy_target = torch.where(self.policy_phase[:, None] == 1,
                                    self.targets_from_action(last_action), ring_targets[-1])
        torque_select = ((self.substep - torque_steps[None, :]) // self.substeps) + PAST

        for tick in range(self.inputs.count):
            angle = self.q[:, self.jq[:4]] - bias
            velocity = self.v[:, self.jv]
            if tick:
                gx = gx + ALPHA * (self.v[:, 3] - gx)
            if mode == 'A':
                ring_targets.append(self.targets[tick + PAST].repeat(self.population, 1))
            else:
                ring_targets.append(deploy_target)
                update = self.policy_worlds[tick % 2]
                if update.numel():
                    w, x, y, z = self.q[:, 3:7].T
                    grav_x, grav_y, grav_z = 2*(w*y - x*z), -2*(w*x + y*z), 2*(x*x + y*y) - 1
                    gyro = torch.stack((gx, self.v[:, 4], self.v[:, 5]), dim=-1)
                    gravity_b = torch.stack((co*grav_x + si*grav_z, grav_y, co*grav_z - si*grav_x), dim=-1)
                    obs = torch.cat((
                        0.25 * gyro,
                        gravity_b,
                        self.commands[tick].repeat(self.population, 1),
                        angle - self.nominal,
                        0.05 * velocity[:, NET_ORDER],
                        last_action,
                    ), dim=1)
                    obs = obs[update].clamp(-100, 100)
                    history[update] = torch.cat((history[update, 1:], obs[:, None]), dim=1)
                    action, _ = self.policy.act_inference(obs, history[update].flatten(1))
                    last_action[update] = action.clamp(-100, 100)
                    new_target = deploy_target.clone()
                    new_target[update] = self.targets_from_action(last_action[update])
                    deploy_target = new_target
            targets = torch.stack(ring_targets)
            delayed = targets[PAST - command_steps, self.world]
            target = torch.cat((delayed[:, :4], ring_targets[-1][:, 4:]), dim=1)
            ring_targets.pop(0)
            hip_tau = (20.0 * (target[:, :4] - angle) - velocity[:, :4]).clamp(-40.0, 40.0)
            wheel_tau = (0.1 * (target[:, 4:] - velocity[:, 4:])).clamp(-3.9, 3.9)
            tau = torch.cat((hip_tau, wheel_tau), dim=1)
            independent = (
                (target.double() - torch.cat((angle, velocity[:, 4:]), dim=1).double())
                * self.tensor([20.0, 20.0, 20.0, 20.0, 0.1, 0.1], torch.float64)
            )
            independent[:, :4] -= velocity[:, :4]
            pd_check_t = torch.maximum(pd_check_t, (tau - independent.clamp(-self.limit, self.limit)).abs().max())
            ring_torques.append(tau)
            delayed_hip = torch.stack(ring_torques)[torque_select, self.world][:, :, :4]
            ring_torques.pop(0)

            traces[tick] = self.sample(angle, velocity, target, tau, gx)
            first_applied_wheel = None
            for s in range(self.substeps):
                w_buf[w_head].copy_(tau[:, 4:])
                tap = (w_head - w_taps) % w_buf_len
                older = (w_head - w_taps - 1) % w_buf_len
                w_delayed = torch.lerp(w_buf[tap, self.world], w_buf[older, self.world], w_frac)
                w_head = (w_head + 1) % w_buf_len

                w_vel = self.v[:, self.jv[4:]]
                frac = ((w_noload - w_vel.abs()) / (w_noload - w_knee)).clamp(0.0, 1.0)
                w_shaped = w_delayed * torch.where(w_delayed * w_vel > 0.0, frac, 1.0)
                w_applied = torch.where(w_has_rolloff, w_shaped, w_delayed)
                if s == 0:
                    first_applied_wheel = w_applied
                self.torque_in[0].copy_(torch.cat((delayed_hip[s], w_applied), dim=1))
                wp.capture_launch(self.graph, stream=self.warp_stream)
            traces[tick, :, 22:26] = delayed_hip[0]
            traces[tick, :, 26:28] = first_applied_wheel
            self.mw.kinematics(self.gm, self.gd)
            wp.launch(check_state, self.worlds, self.launch_checks, stream=self.warp_stream)
            traces[tick, :, TRACE['closure']] = self.worst_gap[:, None]
            traces[tick, :, TRACE['knee']] = self.worst_knee[:, None]

        status = self.status.cpu().numpy()
        if (status & 1).any():
            raise RuntimeError('MuJoCo Warp contact or constraint buffer overflow')
        pd_error = float(pd_check_t)
        assert pd_error < 2e-5
        trace = traces.cpu().numpy().reshape(self.inputs.count, self.population, self.windows, -1)
        assert not (status & 2).any() and np.isfinite(trace).all(), 'Nonfinite GPU state'
        indep = pd_torque(
            trace[..., TRACE['target']],
            np.concatenate((trace[..., TRACE['hip']], trace[..., 8:10]), axis=-1),
            trace[..., TRACE['velocity']],
        )
        assert np.abs(indep - trace[..., TRACE['pd']]).max() < 2e-5
        return trace, dict(pd_max_recompute_error_Nm=pd_error, no_warp_overflow=True,
                           no_nonfinite_state=True, worlds=self.worlds)


def build_candidates():
    frozen = json.loads(FROZEN_CANDIDATES.read_text(encoding='utf-8'))
    a0_rec = wheel_record(FITTED_G1_SYMMETRIC)
    a0_wheel_cfg = dict(
        armature=a0_rec['armature'],
        damping=a0_rec['damping'],
        frictionloss=a0_rec['frictionloss'],
        rolloff=a0_rec['positive_power_rolloff_rad_s'],
        request_delay_ms=a0_rec['request_delay_ms'],
    )
    nominal = copy.deepcopy(frozen['nominal'])
    a0_wheel = copy.deepcopy(nominal)
    a0_wheel['wheel'] = a0_wheel_cfg

    p1_cmd = copy.deepcopy(frozen['P1_command'])
    p1_trq = copy.deepcopy(frozen['P1_torque'])
    p2 = copy.deepcopy(frozen['P2'])

    a0_plus_p2_body = copy.deepcopy(nominal)
    a0_plus_p2_body['wheel'] = a0_wheel_cfg
    for key in ('body_mass_scale', 'body_com_x_m', 'body_com_z_m', 'body_Ixx_scale'):
        a0_plus_p2_body['extra'][key] = p2['extra'][key]

    return [
        ('nominal', nominal),
        ('A0_wheel', a0_wheel),
        ('P1_command', p1_cmd),
        ('P1_torque', p1_trq),
        ('P2', p2),
        ('A0_plus_P2_body', a0_plus_p2_body),
    ]


def pool_metrics(rows, nom_rows):
    n_vec = np.array([r['samples'] for r in rows], dtype=np.float64)
    total_n = n_vec.sum()

    def pool_scalar(key):
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        noms = np.array([nr[key] for nr in nom_rows], dtype=np.float64)
        pooled = float(np.sqrt(np.sum((vals ** 2) * n_vec) / total_n))
        win = int(np.sum(vals < noms))
        lose = int(np.sum(vals > noms))
        return pooled, win, lose

    def pool_vec(key, idx=None):
        arr = np.array([r[key] if idx is None else r[key][idx] for r in rows], dtype=np.float64)
        nom_arr = np.array([nr[key] if idx is None else nr[key][idx] for nr in nom_rows], dtype=np.float64)
        pooled = np.sqrt(np.sum((arr ** 2) * (n_vec[:, None] if arr.ndim == 2 else n_vec), axis=0) / total_n)
        if arr.ndim == 1:
            return float(pooled), int(np.sum(arr < nom_arr)), int(np.sum(arr > nom_arr))
        wins = [int(np.sum(arr[:, j] < nom_arr[:, j])) for j in range(arr.shape[1])]
        loses = [int(np.sum(arr[:, j] > nom_arr[:, j])) for j in range(arr.shape[1])]
        return pooled.tolist(), wins, loses

    def pool_wheel(sub):
        out = {}
        for side_i, side in enumerate(('L', 'R')):
            vals, w_cnt, l_cnt, ws = [], 0, 0, []
            for r, nr in zip(rows, nom_rows):
                rv = r['wheel_speed_rmse_rad_s'][sub][side_i]
                nv = nr['wheel_speed_rmse_rad_s'][sub][side_i]
                if rv is not None and nv is not None:
                    vals.append(rv)
                    ws.append(r['samples'])
                    w_cnt += int(rv < nv)
                    l_cnt += int(rv > nv)
            if vals:
                va, wa = np.array(vals), np.array(ws)
                out[side] = (float(np.sqrt(np.sum((va ** 2) * wa) / wa.sum())), w_cnt, l_cnt)
            else:
                out[side] = (None, 0, 0)
        return out

    return dict(
        hip_angle_pooled_deg=pool_scalar('hip_angle_pooled_rmse_deg'),
        hip_angle_deg=pool_vec('hip_angle_rmse_deg'),
        hip_pd_Nm=pool_vec('hip_torque_rmse_Nm'),
        leg_length_mm=pool_vec('leg_length_rmse_mm'),
        roll_pitch_deg=pool_vec('roll_pitch_rmse_deg'),
        gyro_rad_s=pool_vec('gyro_rmse_rad_s'),
        wheel_unsat_rad_s=pool_wheel('unsaturated'),
        wheel_sat_rad_s=pool_wheel('saturated'),
        diverged_windows=int(sum(1 for r in rows if r['diverged'])),
        closure_max_mm=float(max(r['closure_max_m'] for r in rows) * 1000.0),
    )


def format_report(summary):
    lines = [
        '# 跨策略独立实机验证：A0/DR100 3000轮 100.3s 实录',
        '',
        '## 核验与边界',
        f'- 交接包文件校验通过（{summary["audit"]["verified_files"]} 个文件 SHA-256 一致），模型 `model_final.pt` SHA-256 = `{SHA_A0}`，前后权重张量逐值一致，Adam 更新 0 次。',
        f'- 10,030 帧 FP32 推理最大误差 `{summary["audit"]["inference_error"]["max_abs"]:.2e}`（RMSE `{summary["audit"]["inference_error"]["rmse"]:.2e}`）；PD 重算最大误差 `{summary["audit"]["pd_recompute_error"]["max_abs"]:.2e} N·m`；8 Hz gyroX 低通误差 `{summary["audit"]["gyro_8hz_lpf_error"]["max_abs"]:.2e}`；−2° 重力投影误差 `{summary["audit"]["gravity_minus2deg_error"]["max_abs"]:.2e}`。',
        '- 8 个独立验证窗（每窗 3.5–4.0 s，共 31.0 s 有效行走，覆盖低位巡航、转向、升降腿、±3 m/s 急加减速与轮饱和），均通过双步长（1.0 ms / 0.5 ms）× 双模式（Mode A 同目标 200 Hz PD / Mode B 完整 `A0/DR100 3000轮` 策略闭环）复核。',
        '',
        '## 核心对照总表（8 窗合并 RMSE，括号为相对 Nominal 的 优/退 窗数）',
    ]
    for dt_label in ('1.0ms', '0.5ms'):
        for mode in ('A', 'B'):
            lines.append(f'\n### {dt_label} · Mode {mode} ({"同目标 200Hz PD" if mode == "A" else "完整 A0DR100-3000 策略闭环"})')
            lines.append('| 候选 | 四髋角 ° | 髋PD矩 N·m (LF/LR/RF/RR) | 腿长 mm (L/R) | Roll/Pitch ° | 未限幅轮速 rad/s (L/R) | 限幅轮速 rad/s (L/R) | 倾倒窗 |')
            lines.append('|---|---|---|---|---|---|---|---|')
            block = summary['results'][dt_label][mode]
            for name in CANDIDATE_NAMES:
                m = block[name]['pooled']
                ha, hw, hl = m['hip_angle_pooled_deg']
                ha_s = f'{ha:.2f}' if name == 'nominal' else f'{ha:.2f} ({hw}优{hl}退)'
                pd_v = '/'.join(f'{v:.2f}' for v in m['hip_pd_Nm'][0])
                lg_v = '/'.join(f'{v:.1f}' for v in m['leg_length_mm'][0])
                rp_v = '/'.join(f'{v:.2f}' for v in m['roll_pitch_deg'][0])
                wu = m['wheel_unsat_rad_s']
                ws = m['wheel_sat_rad_s']
                def fmt_w(d):
                    lv, lw, ll = d['L']
                    rv, rw, rl = d['R']
                    ls = '-' if lv is None else (f'{lv:.2f}' if name == 'nominal' else f'{lv:.2f}({lw}/{ll})')
                    rs = '-' if rv is None else (f'{rv:.2f}' if name == 'nominal' else f'{rv:.2f}({rw}/{rl})')
                    return f'{ls} / {rs}'
                lines.append(f'| {name} | {ha_s} | {pd_v} | {lg_v} | {rp_v} | {fmt_w(wu)} | {fmt_w(ws)} | {m["diverged_windows"]}/8 |')
    return '\n'.join(lines) + '\n'


def main():
    dataset, audit = prepare_a0(ZIP_A0, OUT_A0)
    inputs = A0Windows(dataset, WINDOWS_A0)
    candidates = build_candidates()
    cand_names = [n for n, _ in candidates]
    cand_cfgs = [c for _, c in candidates]

    policy, control, before = load_frozen_a0('cuda:0')
    results = {}
    with torch.inference_mode(), patch('torch.optim.Adam.step', side_effect=AssertionError('Frozen policy')) as guard:
        for dt in (0.001, 0.0005):
            dt_key = f'{dt * 1000:.1f}ms'
            results[dt_key] = {}
            replay = A0ValidationReplay(inputs, len(candidates), dt, policy, control)
            for mode in ('A', 'B'):
                trace, rejected, inv = replay.simulate(cand_cfgs, mode, rolling_start=True)
                per_cand = {}
                nom_rows = summarize(inputs, trace[:, 0], rejected[0])
                for ci, cname in enumerate(cand_names):
                    rows = nom_rows if ci == 0 else summarize(inputs, trace[:, ci], rejected[ci])
                    per_cand[cname] = dict(
                        windows=rows,
                        pooled=pool_metrics(rows, nom_rows),
                        invariants=inv,
                    )
                results[dt_key][mode] = per_cand
                print(json.dumps(dict(dt=dt_key, mode=mode, elapsed_s=round(inv['elapsed_s'], 2),
                                      pd_err=inv['pd_max_recompute_error_Nm'])), flush=True)
        model_check = audit_frozen_a0(policy, before, guard)

    summary = dict(
        zip_path=str(ZIP_A0),
        checkpoint_sha256=SHA_A0,
        windows=WINDOWS_A0,
        audit=audit,
        model_check=model_check,
        results=results,
    )
    write_json(OUT_A0 / 'validation_summary.json', summary)
    (OUT_A0 / 'RESULTS.md').write_text(format_report(summary), encoding='utf-8')
    print(format_report(summary))


if __name__ == '__main__':
    main()
