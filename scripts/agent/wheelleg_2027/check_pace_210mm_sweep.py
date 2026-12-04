"""Compile the handoff SYSID sources and drive the C controller with a Warp fixture."""
import argparse
import ctypes as ct
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.closed_loop_hold import physical_state
from scripts.agent.wheelleg_2027.compare_spring_resistance import interp, make_fixture
from scripts.agent.wheelleg_2027.fit_pace_40nm import (
    JOINTS, LENGTH_BOUND_M, SIDES, geometry, sha, write_json,
)
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at


ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / 'deployment/H7_RL/imcalib'
PRIOR = ROOT / 'artifacts/2027_wheelleg/20261127-left-no-spring-analysis/handoff/01_5mms/冻结源码'
HOST = Path(__file__).with_name('pace_sweep_host.c')
TAIL = b'\x00\x00\x80\x7f'
PROFILES = ((1., .2, 1., 10000), (2., .2, 2., 20000), (1.5, 2., .3, 20000))


class Firmware:
    def __init__(self, source, build, name, profile=None):
        base = REFERENCE / 'common'
        flags = [] if profile is None else ['-DSYSID_TEST_MODE=SYSID_GAS_SWEEP', f'-DSYSID_GAS_SWEEP_PROFILE={profile}']
        library = build / (name + '.so')
        cc = shlex.split(os.environ.get('CC', 'cc'))
        subprocess.run([*cc, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                        '-fvisibility=hidden', *flags, '-I', str(source), '-I', str(build / 'headers'),
                        '-I', str(base), '-I', str(base / 'inc'), '-I', str(REFERENCE / 'Algorithm/lqr/inc'),
                        str(HOST), '-lm', '-o', str(library)], check=True)
        # 每个共享库保有一份真实 C 的 PID 及状态机全局状态。
        self.library = ct.CDLL(str(library.resolve()))
        self.call = self.library.Pace_Tick
        pointer = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        self.call.argtypes = [ct.c_uint32, pointer, ct.c_uint32, ct.c_uint8, ct.c_uint32, pointer, pointer]
        self.call.restype = ct.c_uint8
        self.frame = np.zeros(42, dtype=np.float32)
        self.output = np.zeros(6, dtype=np.float32)

    def tick(self, tick, feedback, age=2000, enable=True, fault=0):
        count = self.call(tick, feedback, age, enable, fault, self.frame, self.output)
        assert count in (40, 42)
        return count


def synthetic_feedback(left=.22, right=.22, left_phi=0., right_phi=0.):
    return np.asarray([*angles_at(left, left_phi), *angles_at(right, right_phi), 0, 0, 0, 0], dtype=np.float32)


def make_headers(build):
    headers = build / 'headers'
    headers.mkdir(parents=True)
    for name in ('robot_state', 'robot_control', 'mono_ns', 'can_bus', 'dm', 'fallen_process', 'vofa_debug', 'Vofa_send'):
        (headers / (name + '.h')).touch()
    shutil.copyfile(PRIOR / 'imcalib/task/control/system_identification/inc/joint_sysid.h', headers / 'joint_sysid.h')


def decoder_at(source):
    spec = importlib.util.spec_from_file_location('sweep_decoder', source / 'decode_continuous.py')
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    return decoder


def wire_check(source, before, build, decoder):
    old, new = [Firmware(directory, build, name) for directory, name in ((before, 'old-gas'), (source, 'new-gas'))]
    feedback = synthetic_feedback()
    first_frame = None
    gas_points = set()
    for tick in range(30000):
        for run in (old, new):
            assert run.tick(tick, feedback, enable=tick != 0) == 40
        assert old.frame[:40].tobytes() == new.frame[:40].tobytes()
        assert old.output.tobytes() == new.output.tobytes()
        first_frame = old.frame[:40].tobytes() + TAIL if first_frame is None else first_frame
        if new.frame[31] == 3:
            gas_points.add(int(new.frame[26]))
        if new.frame[31] in (2, 3, 7, 8, 9):
            feedback = synthetic_feedback(*new.frame[28:30])
    assert gas_points == set(range(10))
    assert len(list(decoder.frames(first_frame, 6120))) == 1
    assert not list(decoder.frames(first_frame, 6122))
    stats = []
    for profile, (amp, f0, f1, duration) in enumerate(PROFILES):
        run = Firmware(source, build, f'test-{profile}', profile)
        feedback = synthetic_feedback()
        frames = []
        for tick in range(40000):
            assert run.tick(tick, feedback, enable=tick != 0) == 42
            frames.append(run.frame.copy())
            if run.frame[31] in (2, 5, 7, 9, 12, 13, 14, 15):
                feedback = synthetic_feedback(*run.frame[28:30], *run.frame[40:42])
            if run.frame[31] == 5:
                break
        frames = np.array(frames)
        sweep = frames[frames[:, 31] == 14]
        assert len(sweep) == duration and (sweep[:, 26] == profile).all()
        assert ((sweep[:, 25].astype(int) & 128) != 0).all()
        assert (sweep[:, 40] == 0).all() and (sweep[:, 28:30] == np.float32(.21)).all()
        assert np.count_nonzero(frames[:, 31] == 13) == np.count_nonzero(frames[:, 31] == 15) == 5000
        t = np.arange(duration) / 1000
        edge = np.minimum(1., np.minimum(t, duration / 1000 - t) / 2.)
        expected = np.deg2rad(amp) * (.5 - .5 * np.cos(np.pi * edge)) * np.sin(
            2 * np.pi * t * (f0 + .5 * (f1 - f0) * t / (duration / 1000)))
        np.testing.assert_allclose(sweep[:, 41], expected, atol=1.5e-6, rtol=0.)
        aligned = b''.join(f.tobytes() + TAIL for f in frames)
        np.testing.assert_array_equal(np.array(list(decoder.frames(aligned, 6122)), dtype=np.float32), frames)
        corrupted = bytearray(sweep[len(sweep) // 2].tobytes() + TAIL)
        corrupted[41*4] ^= 1
        assert not list(decoder.frames(corrupted, 6122))
        assert not list(decoder.frames(aligned[:172], 6120))
        matched = run.library.Pace_Target_Matches
        matched.argtypes = [ct.c_uint32]
        matched.restype = ct.c_uint8
        assert matched(tick) == 1 and matched(tick-1) == matched(tick+1) == 0
        stats.append(dict(profile=profile, swept_frames=duration, frames=len(frames),
                          target_formula_max_error_rad=float(abs(sweep[:, 41] - expected).max())))
        assert run.tick(tick + 1, feedback, fault=8) == 42
        assert run.frame[31] == 6 and (run.output == 0).all()
        run.tick(tick + 2, feedback)
        assert run.frame[31] == 6 and (run.output == 0).all()
        run.tick(tick + 3, feedback, enable=False)
        assert run.frame[31] == 0 and (run.output == 0).all()
    return dict(old_6120_identical_frames=30000, tested_6120_points=sorted(gas_points), profiles=stats,
                stale_feedback_guard=stale_check(source, build), crc_covers_both_targets=True, fault_exit_checked=True)


def stale_check(source, build):
    run = Firmware(source, build, 'stale', 0)
    feedback = synthetic_feedback()
    run.tick(0, feedback, enable=False)
    for tick in range(1, 15002):
        run.tick(tick, feedback)
        if run.frame[31] in (2, 5, 7, 9, 12, 13, 14, 15):
            feedback = synthetic_feedback(*run.frame[28:30], *run.frame[40:42])
        if run.frame[31] == 14 and abs(run.frame[41]) > .004:
            break
    else:
        raise ValueError('Synthetic controller never reached the sweep')
    old = run.output.copy()
    target = run.frame[40:42].copy()
    run.tick(tick + 1, feedback, age=6000)
    np.testing.assert_array_equal(run.output, old)
    np.testing.assert_array_equal(run.frame[40:42], target)
    assert not (int(run.frame[25]) & 32)
    run.tick(tick + 2, feedback, age=101000)
    assert run.frame[31] == 6 and (run.output == 0).all()
    return True


def simulate(source, build, output, candidate, *, hold_retract_branch=False):
    import mujoco_warp as mw
    import warp as wp

    robot = importlib.import_module('ct_mjlab.envs.2027_wheelleg.model')
    spring = importlib.import_module('ct_mjlab.envs.2027_wheelleg.gas_spring')
    hip = importlib.import_module('ct_mjlab.envs.2027_wheelleg.hip_resistance')
    if (candidate['identity']['xml_sha256'] != sha(robot.MODEL_XML.read_bytes())
            or candidate['identity']['spring'] != spring.parameter_record()
            or candidate['identity']['extensions'] != spring.extension_parameter_record()
            or candidate['identity']['resistance'] != hip.parameter_record()):
        raise ValueError('Frozen assist candidate does not match current baseline assets')
    profiles = [(index, name) for index in range(3) for name in ('baseline', 'candidate')]
    firmware = [Firmware(source, build, f'gpu-{index}-{name}', index) for index, name in profiles]
    count = len(firmware)
    substeps = 4
    model = make_fixture(output, robot, substeps)
    # 从控制器首次出力开始积分，前录部分使用同一悬挂初态。
    initial = synthetic_feedback(.225, .225)
    setup = dict(angle=np.repeat(initial[None, None, :4], count, axis=0), velocity=np.zeros((count, 1, 4)))
    cases, excluded, grid, maps = geometry(model, [dict(direction='retract') for _ in profiles], setup)
    assert len(cases) == count and not excluded
    used, actuated, sample = [], [], []
    with wp.ScopedDevice('cuda:0'):
        gm = mw.put_model(model)
        gd = mw.put_data(model, mujoco.MjData(model), nworld=count, nconmax=16, njmax=128)
        q, v, ctrl, external = [wp.to_torch(x) for x in (gd.qpos, gd.qvel, gd.ctrl, gd.qfrc_applied)]
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=q.device)
        lookup = spring.GasSpringLookup(model, q.device, prefix='', with_extensions=True)
        resistance = hip.LeftHipResistance(model, q.device, count, prefix='')
        active = [int(model.joint(name).dofadr[0]) for name in JOINTS]
        hip_q = [int(model.joint(name).qposadr[0]) for name in JOINTS[::2]]
        knee_v = [int(model.joint(name).dofadr[0]) for name in ('lf1', 'rf1')]
        knee_limits = tensor(np.stack([model.joint(name).range for name in ('lf1', 'rf1')]))
        motor_ids = [model.actuator(name + '_motor').id for name in JOINTS]
        spring_ids = [model.actuator(side + '_gas_spring_motor').id for side in SIDES]
        wheel_ids = [model.actuator(name + 'wheel_motor').id for name in ('lf', 'rf')]
        sites = [model.site(f'{side}_{name}').id for side in SIDES for name in
                 ('rear_pin1', 'front_pin1', 'rear_pin2', 'front_pin2', 'spring_tip', 'gas_spring_lower')]
        site_xpos = wp.to_torch(gd.site_xpos)
        apply_force = wp.to_torch(gd.actuator_force)
        grid, maps = tensor(grid), tensor(maps)
        correction = tensor([candidate['delta_assist_N'] if name == 'candidate' else np.zeros((2, 2, 2)).tolist()
                             for _, name in profiles])
        index = torch.arange(count, device=q.device)[:, None]
        side = torch.arange(2, device=q.device)[None, :]
        right = torch.zeros(count, dtype=torch.bool, device=q.device)
        q.copy_(tensor(setup['qpos']))
        mw.forward(gm, gd)
        with wp.ScopedCapture() as capture:
            mw.step(gm, gd)
        q.copy_(tensor(setup['qpos']))
        v.zero_()
        gd.time.zero_()
        gd.qacc_warmstart.zero_()
        mw.forward(gm, gd)
        initial_feedback = np.repeat(initial[None], count, axis=0)
        history = [initial_feedback.copy() for _ in range(3)]
        maximum_gap = tensor(np.zeros(count))
        maximum_knee_error = tensor(np.zeros(count))
        maximum_actuation_error = tensor(np.zeros(3))
        for tick in range(45001):
            length, rate, phi, angle, velocity = physical_state(q, v, lookup, hip_q, active[::2], knee_v)
            if tick >= 500:
                feedback = torch.cat((angle.reshape(count, 4), velocity.reshape(count, 4)), dim=1).cpu().numpy()
                # 模拟编码分辨率和固定两毫秒反馈年龄，位置量化以初态标定相位为参考。
                scale = 2*np.pi/65535
                feedback[:, :4] = initial[:4] + np.round((feedback[:, :4] - initial[:4]) / scale) * scale
                feedback[:, 4:] = np.floor((feedback[:, 4:] + 45) * (4095/90)).clip(0, 4095) * (90/4095) - 45
                history[tick % 3] = feedback
            for i, run in enumerate(firmware):
                run.tick(tick, history[(tick-2) % 3][i], enable=tick != 0)
            frame = np.stack([run.frame for run in firmware])
            torque = np.stack([run.output for run in firmware])
            used.append(frame)
            actuated.append(torque)
            if tick < 500:
                continue
            coords = site_xpos[:, sites]
            maximum_gap = torch.maximum(maximum_gap, torch.linalg.vector_norm(coords[:, ::2] - coords[:, 1::2], dim=2).amax(1))
            knees = q[:, lookup.knee_addresses]
            knee_error = torch.maximum(knee_limits[:, 0] - knees, knees - knee_limits[:, 1]).clamp_min(0.)
            maximum_knee_error = torch.maximum(maximum_knee_error, knee_error.amax(1))
            sample.append(torch.cat((length, phi, rate, angle.reshape(count, 4), velocity.reshape(count, 4)), dim=1))
            if ((frame[:, 31] == 5) | (frame[:, 31] == 6)).all() or tick == 45000:
                break
            friction = resistance.force(length[:, 0], rate[:, 0], v[:, active[:2]])
            right = (rate[:, 1] > resistance.deadband) | ((rate[:, 1] >= -resistance.deadband) & right)
            extending = torch.stack((resistance.extending, right), dim=1)
            if hold_retract_branch:
                # 诊断对照：保留收腿表幅值，只隔离摆动时查表反复换向。
                extending = torch.zeros_like(extending)
            delta_end = correction[index, extending.long(), side]
            w = ((length - LENGTH_BOUND_M[0]) / (LENGTH_BOUND_M[1] - LENGTH_BOUND_M[0])).clamp(0, 1)
            radial = lookup.radial_force(length, extending) + torch.lerp(delta_end[..., 0], delta_end[..., 1], w)
            _, dl, ds = lookup.geometry(q[:, lookup.knee_addresses])
            force = ((radial.clamp_min(0.) * dl) / ds.clamp_min(1e-6)).clamp(0, spring.FORCE_LIMIT_N)
            motor = tensor(torque[:, :4]).reshape(count, 2, 2)
            motor = torch.floor((motor + 40) * (4095 / 80)).clamp(0, 4095) * (80 / 4095) - 40
            mapping = torch.stack([interp(grid, maps[:, i], length[:, i]) for i in range(2)], dim=1)
            cad = (mapping @ motor.unsqueeze(-1)).squeeze(-1).reshape(count, 4)
            ctrl[:, motor_ids] = cad
            ctrl[:, spring_ids] = force
            external[:, active[:2]] = friction
            for _ in range(substeps):
                wp.capture_launch(capture.graph)
            difference = torch.stack(((apply_force[:, motor_ids] - cad.clamp(-40, 40)).abs().max(),
                                      (apply_force[:, spring_ids] - force).abs().max(), apply_force[:, wheel_ids].abs().max()))
            maximum_actuation_error = torch.maximum(maximum_actuation_error, difference)
            if tick % 5000 == 0:
                print('GPU board tick', tick, 'phases', frame[:, 31].astype(int).tolist(), flush=True)

        pose = torch.stack(sample).cpu().numpy()
        gap = (maximum_gap * 1000).cpu().numpy()
        knee_error = torch.rad2deg(maximum_knee_error).cpu().numpy()
        transfer = maximum_actuation_error.cpu().tolist()
    return profiles, np.array(used), np.array(actuated), pose, gap, knee_error, transfer, (tick-500)*count*substeps


def summarize(profiles, frames, torque, pose, gap, knee, transfer, steps):
    results = []
    for i, (profile, model) in enumerate(profiles):
        f, p = frames[500:, i], pose[:, i]
        phase = f[:, 31].astype(int)
        active = phase == 14
        saturation = (f[:, 25].astype(int) & 64) != 0
        data = dict(profile=profile, model=model, completed=bool(phase[-1] == 5),
                    phase_counts={str(k): int(v) for k, v in zip(*np.unique(phase, return_counts=True))},
                    right_target_peak_deg=float(np.rad2deg(abs(f[:, 41]).max())),
                    active_ticks=int(active.sum()), duration_with_right_target_nonzero_ms=int((f[:, 41] != 0).sum()),
                    max_request_Nm=float(abs(torque[:, i, :4]).max()), saturated_ticks=int(saturation.sum()),
                    sweep_saturated_ticks=int((saturation & active).sum()), wheel_request_peak_Nm=float(abs(torque[:, i, 4:]).max()),
                    closure_peak_mm=float(gap[i]), knee_limit_excess_peak_deg=float(knee[i]),
                    finite=bool(np.isfinite(p).all()), length_min_max_mm=(1000*np.stack((p[:, :2].min(0), p[:, :2].max(0)))).tolist(),
                    peak_hip_speed_rad_s=float(abs(p[:, -4:]).max()))
        if active.any():
            errors = np.c_[1000 * (p[active, :2] - f[active, 28:30]), np.rad2deg(p[active, 2:4] - f[active, 40:42])]
            data['sweep_rmse_length_mm_and_angle_deg'] = np.sqrt(np.mean(errors**2, axis=0)).tolist()
            data['sweep_right_angle_range_deg'] = np.rad2deg([p[active, 3].min(), p[active, 3].max()]).tolist()
        data['precheck_ok'] = bool(data['completed'] and data['finite'] and data['active_ticks'] == PROFILES[profile][3]
                                   and data['saturated_ticks'] == 0 and data['wheel_request_peak_Nm'] == 0
                                   and gap[i] < .1 and knee[i] == 0.)
        results.append(data)
    return dict(cases=results, gpu_world_physics_steps=steps, control_dt_ms=1, physics_dt_ms=.25,
                axis_actuation_errors=transfer, training_updates=0)


def readiness(frames):
    report = []
    for i in range(frames.shape[1]):
        f = frames[:, i]
        result = {}
        for phase in (12, 13):
            f_hold = f[f[:, 31] == phase]
            if len(f_hold) == 0:
                continue
            q = f_hold[:, 4:20:4].reshape(-1, 2, 2)
            v = f_hold[:, 5:20:4].reshape(-1, 2, 2)
            alpha = .5 * (q[..., 0] - q[..., 1] + np.pi)
            along, normal = .21 * np.cos(alpha), .21 * np.sin(alpha)
            triangle = np.sqrt(.25**2 - normal**2)
            arm = -.5 * normal * (1. + along / triangle)
            length_err = abs(along + triangle - f_hold[:, 28:30])
            length_rate = abs(arm * (v[..., 0] - v[..., 1]))
            swing_rate = abs(.5 * v.sum(axis=2))
            result[str(phase)] = dict(
                samples=len(f_hold), longest_stable_ms=int(f_hold[:, 27].max()),
                failed_length_error_samples=(length_err > .001).sum(0).tolist(),
                failed_length_rate_samples=(length_rate > .005).sum(0).tolist(),
                failed_swing_rate_samples=(swing_rate > .03).sum(0).tolist(),
                percentiles_95=dict(length_error_mm=(1000*np.quantile(length_err, .95, axis=0)).tolist(),
                                    length_speed_mm_s=(1000*np.quantile(length_rate, .95, axis=0)).tolist(),
                                    swing_speed_rad_s=np.quantile(swing_rate, .95, axis=0).tolist()))
        report.append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hold-retract-branch', action='store_true', help='Diagnostic only: lock the spring tables to retract')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    build = args.output / 'host-build'
    make_headers(build)
    decoder = decoder_at(args.source)
    wire = wire_check(args.source, args.before, build, decoder)
    write_json(args.output / 'host-check.json', wire)
    print('C schedule, original 6120 regression, 6122 CRC and fault checks passed', flush=True)
    config = json.loads(args.candidate.read_text())
    result = simulate(args.source, build, args.output, config, hold_retract_branch=args.hold_retract_branch)
    profiles, frames, torque, pose = result[:4]
    summary = summarize(*result)
    for i, (profile, name) in enumerate(profiles):
        path = args.output / f'{profile}-{name}.bin'
        path.write_bytes(b''.join(frame.astype('<f4').tobytes() + TAIL for frame in frames[:, i]))
        decoded = np.array(list(decoder.frames(path.read_bytes(), 6122)), dtype=np.float32)
        np.testing.assert_array_equal(decoded, frames[:, i])
        assert (np.diff(decoded[:, 3]) == 1).all() and (np.diff(decoded[:, 39]) == 1).all()
        valid = (decoded[:, 25].astype(int) & 128) != 0
        assert valid[decoded[:, 31] == 14].all()
        np.testing.assert_array_equal(decoded[valid, 7:20:4], torque[valid, i, :4])
    np.savez_compressed(args.output / 'trace.npz', telemetry=frames, hip_wheel_torque_Nm=torque, physical=pose, physical_start_board_ms=500)
    summary.update(host=wire, elapsed_s=time.monotonic()-started, fixed_retract_spring_branch=args.hold_retract_branch,
                   readiness=readiness(frames),
                   source_sha256={p.name: sha(p.read_bytes()) for p in sorted(args.source.iterdir()) if p.is_file()},
                   candidate_sha256=sha(args.candidate.read_bytes()))
    write_json(args.output / 'report.json', summary)
    print(json.dumps(summary['cases'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
