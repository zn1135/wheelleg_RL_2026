"""Fixed playback commands, trajectory recording and offline scoring."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ct_mjlab.fudan_ppo_walk.measurement import arrays, gpu_row
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import update_vx_ramp
from .plant import sha

WINDOW = 'fixed-window-v1'
SHORT_CASES = ('demo', 'short_stop', 'brake')


def velocity_ramp(limit, dt, count):
    # 独立于物理环境的目标缓存，手动、脚本和离线核对共用训练中的逐拍限幅。
    return SimpleNamespace(vx_accel_limit=limit, dt=dt, commands=torch.zeros((count,3), dtype=torch.float32),
                           target_vx=torch.zeros(count, dtype=torch.float32))


def ramp_command(ramp, requested):
    ramp.target_vx.copy_(requested[:,0])
    ramp.commands[:,1:].copy_(requested[:,1:])
    update_vx_ramp(ramp)
    return ramp.commands


def targets(cases, tick, dt):
    t = tick * dt
    return [next(s['command'] for s in reversed(case['segments']) if s['start'] <= t + 1e-9)
            for case in cases]


def steps(cases, dt):
    return round(max(c['duration'] for c in cases) / dt)


def advance(run, commands):
    run.command(commands)
    done = run.advance()
    if run.physics.sim.wp_data.overflow.numpy().any():
        raise RuntimeError('GPU contact or constraint capacity exceeded')
    return done


def scripted_steps(run, cases):
    for tick in range(steps(cases, run.dt)):
        done = advance(run, targets(cases, tick, run.dt))
        yield done
        if len(cases) == 1 and bool(done[0]):
            break


def pose(run):
    q = run.physics.sim.data.qpos.clone()
    q[:, :3] -= run.physics.scene.env_origins
    return q.cpu().numpy()


@torch.inference_mode()
def record(run, cases, directory, stream):
    physics = run.physics
    dt = physics.physics_dt
    decimation = round(run.dt / dt)
    count = steps(cases, run.dt)
    run.save_initial(directory)
    run.env.action.record_substeps = True
    rows = [gpu_row(physics).cpu().numpy()]
    poses = [pose(run)]
    ended = [np.zeros(len(cases), dtype=bool)]
    delivered, requested, policy_vx, brake_info = [], [], [], []
    for tick, done in enumerate(stream):
        if len(run.substeps) != decimation:
            raise RuntimeError('Incomplete physical substep recording')
        rows.extend(torch.stack(run.substeps).cpu().numpy())
        poses.append(pose(run))
        ended.extend([done.cpu().numpy()] * decimation)
        delivered.append(run.delivered)
        if getattr(run, 'vx_accel_limit', None) is not None:
            requested.append(run.requested)
        if getattr(run.policy, 'control', None) is not None:
            policy_vx.append(run.policy.control.state[:, 4]/run.cfg.normalization.command[0])
        elif getattr(run, 'course', False) and run.policy.direct:
            # 直连策略的 125 维历史之后第一列为内部前向速度参考，单位 m/s。
            policy_vx.append(run.policy.memory[:, 125].clone())
            if run.policy.stop_decel == 'auto':
                brake_info.append(run.policy.brake_info)
        if tick % 250 == 0:
            print(f'{run.task}: {tick}/{count}', flush=True)
    if not delivered:
        raise RuntimeError('Window closed before the first policy step')
    rows, poses, ended = map(np.asarray, (rows, poses, ended))
    commands = torch.stack(delivered).cpu().numpy()
    if requested:
        requests = torch.stack(requested).cpu().numpy()
    traces = directory / 'traces'
    traces.mkdir()
    for i, case in enumerate(cases):
        n = round(case['duration'] / run.dt)
        stop = n * decimation + 1
        data = arrays(rows[:stop, i], poses[:n+1, i], terminated=ended[:stop, i],
                      physics_dt=dt, policy_dt=run.dt)
        if requested:
            data['requested_commands'] = requests[:n, i]
        if policy_vx:
            data['internal_vx'] = torch.stack(policy_vx[:n])[:, i].cpu().numpy()
        if brake_info:
            info = torch.stack(brake_info[:n])[:, i].cpu().numpy()
            data.update(brake_height_m=info[:,0], brake_rolling_m_s=info[:,1],
                        brake_limit_m_s2=info[:,2], brake_target_m_s=info[:,3])
        np.savez_compressed(traces / (case['id'] + '.npz'), **data, commands=commands[:n, i])


def command_check(case, trace, dt):
    n = round(case['duration'] / dt)
    if 'commands' not in trace or trace['commands'].shape != (n, 3):
        return False
    limit = case.get('vx_accel_limit')
    commands = trace['commands']
    if limit is not None:
        requested = trace.get('requested_commands')
        if (requested is None or requested.shape != commands.shape or not 0. < limit < np.inf
                or np.any(np.abs(np.diff(commands[:,0].astype(float), prepend=0.)) > limit*dt)):
            return False
    else:
        requested = commands
    cursor = 0
    for seg in case['segments']:
        lo = round(seg['start'] / dt)
        hi = lo + round(seg['duration'] / dt)
        if (lo != cursor or hi <= lo or hi > n or
                not np.allclose(requested[lo:hi], seg['command'], atol=1e-6, rtol=0)):
            return False
        cursor = hi
    if cursor != n:
        return False
    if limit is not None:
        ramp = velocity_ramp(limit, dt, 1)
        expected = torch.empty((n,3), dtype=torch.float32)
        for i, target in enumerate(torch.as_tensor(requested, dtype=torch.float32)):
            expected[i] = ramp_command(ramp, target[None])[0]
        return np.allclose(commands, expected.numpy(), atol=1e-6, rtol=0)
    return True


def demo_metrics(case, trace, dt):
    # 短动作不够“响应 2 秒再测 5 秒”，不计入稳定工况的通过率。
    t = trace['time']
    result = dict(complete=False, phases=[])
    if (not command_check(case, trace, dt) or len(t) < 2 or not np.isclose(t[-1], case['duration'])
            or not all(np.isfinite(v).all() for v in trace.values())):
        return result
    result['complete'] = not bool(trace['terminated'].any() or trace['numerical_failure'].any())
    for seg in case['segments']:
        stop = seg['start'] + seg['duration']
        mask = (t >= seg['start'] - 1e-9) & (t < stop - 1e-9)
        tail = mask & (t >= stop - min(1., seg['duration']) - 1e-9)
        result['phases'].append(dict(**seg, vx_tail_m_s=float(trace['linear_body'][tail, 0].mean()),
            yaw_tail_rad_s=float(trace['angular_body'][tail, 2].mean()),
            height_tail_m=float(trace['position'][tail, 2].mean()),
            pitch_peak_deg=float(np.abs(trace['roll_pitch_deg'][mask, 1]).max()),
            speed_tail_peak_m_s=float(np.linalg.norm(trace['linear_world'][tail, :2], axis=1).max())))
    return result


def score(directory, protocol):
    from scripts.agent.motion.acceptance import canonical_sample, envelope

    rows, coverage, demo = [], set(), None
    for item in protocol['samples']:
        path = directory / 'traces' / (item['id'] + '.npz')
        case = item['case']
        if case.get('vx_accel_limit') != protocol['actual'].get('vx_accel_limit'):
            raise ValueError('Case and runtime Walk acceleration limits differ')
        if not path.is_file():
            raise ValueError(f'Missing window trajectory: {path}')
        with np.load(path, allow_pickle=False) as raw:
            trace = dict(raw)
        is_demo = case['id'] in SHORT_CASES
        row = canonical_sample(item, trace, tracking_tail_s=1. if is_demo else None)
        if is_demo and row['complete']:
            demo = demo_metrics(case, trace, protocol['policy_dt'])
            demo['base_peak_s'] = float(trace['time'][row['body_contact']['raw_peak_tick']])
            for seg, phase, tracking, load in zip(demo['phases'], row.get('motion_phases', ()),
                                                   row.get('segments', ()), row.get('load_windows', ())):
                failed = list(phase['failed_checks'])
                for axis, check in [('height','height'),('velocity','tracked_vx'),('yaw','tracked_yaw')]:
                    if not tracking[axis]['passed'] and check not in failed:
                        failed.append(check)
                if not load['passed']:
                    failed.append('wheel_support')
                seg.update(passed=not failed, failed_checks=failed, metrics=phase['metrics'])
        if 'commands' in trace and not np.isfinite(trace['commands']).all():
            row['passed'] = False
            row['failure_reasons'].append('nonfinite_command')
        if ('qpos' not in trace or 'qpos_time' not in trace or
                trace['qpos'].shape[0] != round(case['duration']/protocol['policy_dt'])+1 or
                not np.isfinite(trace['qpos']).all() or
                not np.array_equal(trace['qpos_time'], np.arange(len(trace['qpos'])) * protocol['policy_dt'])):
            row['passed'] = False
            row['failure_reasons'].append('invalid_pose_trace')
        if not command_check(case, trace, protocol['policy_dt']):
            row['passed'] = False
            row['failure_reasons'].append('command_not_delivered')
        elif 'vx_accel_limit' in case:
            row['max_vx_command_step_m_s'] = float(np.abs(np.diff(trace['commands'][:,0], prepend=0.)).max())
        row.update(case=case, randomized=False, trajectory_sha256=sha(path),
                   elapsed_s=float(trace['time'][-1]) if len(trace['time']) else 0.)
        rows.append(row)
        for seg in case['segments']:
            vx, yaw, _ = seg['command']
            if vx:
                coverage.add('forward' if vx > 0 else 'backward')
            if yaw:
                coverage.add('turn')
        if case['category'].startswith('stop_') or is_demo:
            coverage.add('parking')
    return envelope(protocol['task'], directory, rows, coverage, True,
                    rise=dict(status='not_measured'), details=dict(demo=demo))


def save_initial(run, directory):
    """Freeze the actual reset and observations, including action/observation delays."""
    sim, action = run.physics.sim, run.env.action
    fields = dict(qpos=sim.data.qpos, qvel=sim.data.qvel, history=run.env.history, obs=run.obs,
                  qacc=sim.data.qacc, warmstart=sim.data.qacc_warmstart, ctrl=sim.data.ctrl,
                  previous=run.env.previous, previous_velocity=run.env.previous_vel,
                  previous_position=run.env.previous_position, strength=action.motor_strength,
                  last_sample=action.last_sample_q, sample_velocity=action.sample_velocity,
                  motor_response=action._motor_response_torque, torque=action._torques,
                  wheel_history=action.wheel_motor.history, wheel_state=action.wheel_motor.state,
                  sensors=action.disturbances.sensors, delayed_actions=action.disturbances.actions,
                  action_history=action._action_history,
                  action_delay=action.disturbances.action_steps, sensor_delay=getattr(action.disturbances,'ages',action.disturbances.sensor_steps),
                  kp=action.kp_scale, kd=action.kd_scale, nominal=action.nominal_positions)
    if action.hip_torque_response_enabled:
        fields['hip_fifo'] = action._hip_torque_fifo
    for name in ('body_mass','body_inertia','body_ipos','geom_friction','geom_solref','dof_frictionloss'):
        fields[name] = getattr(sim.model, name)
    np.savez_compressed(directory/'initial.npz', **{k:v.cpu().numpy() for k,v in fields.items()})


def cohort(directory, protocol):
    keys = ('task','mode','samples','assets','actual','seed','policy_dt','physics_dt')
    h = hashlib.sha256(json.dumps({k:protocol[k] for k in keys},sort_keys=True).encode())
    with np.load(Path(directory)/'initial.npz', allow_pickle=False) as data:
        for k in sorted(data.files):
            a = data[k]
            h.update(str((k, a.shape, a.dtype)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


@torch.inference_mode()
def record_episode(run, cases, directory, stream):
    """Event-driven tasks finish on the first success/failure, just as in the viewer."""
    case, = cases
    run.save_initial(directory)
    data = run.physics.sim.data
    rows = []
    for done in stream:
        rows.append({k:v[0].detach().cpu().numpy().copy() for k,v in
            dict(**run.events, done=done, qpos=data.qpos, qvel=data.qvel, commands=run.delivered).items()})
    if not rows:
        raise RuntimeError('Window closed before the first policy step')
    traces = directory/'traces'
    traces.mkdir()
    np.savez_compressed(traces/(case['id']+'.npz'), time=(np.arange(len(rows))+1)*run.dt,
                        **{key:np.stack([row[key] for row in rows]) for key in rows[0]})


def episode(directory, protocol):
    item, = protocol['samples']
    case = item['case']
    path = directory/'traces'/(case['id']+'.npz')
    with np.load(path, allow_pickle=False) as saved:
        trace = dict(saved)
    n = len(trace['time'])
    dt = protocol['policy_dt']
    if (not 0 < n <= steps([case], dt) or not np.array_equal(trace['time'], (np.arange(n)+1)*dt)
            or any(len(a) != n or not np.isfinite(a).all() for a in trace.values())
            or trace['commands'].shape != (n, 3) or trace['done'][:-1].any()):
        raise ValueError('Invalid or inconsistent event trajectory')
    row = dict(sample_id=case['id'], case=case, trajectory_sha256=sha(path),
               elapsed_s=n*dt, failure_reasons=[], randomized=False)
    return case, trace, row


def movement(trace, selected, *, complete, parking, target):
    """Resolve body forward speed and pitch from the recorded free joint."""
    from scripts.agent.motion.assess import phase_verdict
    w, x, y, z = trace['qpos'][:, 3:7].T
    front = np.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), axis=-1)
    velocity = trace['qvel'][:, :3]
    return phase_verdict(vx=(front*velocity).sum(-1), yaw=trace['qvel'][:, 5],
        horizontal_speed=np.linalg.norm(velocity[:, :2], axis=-1),
        pitch_deg=np.degrees(np.arcsin((-front[:, 2]).clip(-1., 1.))),
        vx_target=target[..., 0], yaw_target=target[..., 1], command_vx=trace['commands'][:, 0],
        command_yaw=trace['commands'][:, 1], selected=selected, valid=np.ones_like(selected),
        complete=complete, parking=parking)
