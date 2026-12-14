"""imitation / student analysis. Run with python -m scripts.agent imitation <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def assess_lqr_delay_compensation():
    """Audit exact 500Hz FIFO/PD algebra, preview error and paired balance outcomes."""

    import numpy as np


    from scripts.agent.shared.files import sha256 as digest


    def assess(args):
        report = json.loads((args.run/'result.json').read_text())
        with np.load(args.run/'substeps.npz') as trace:
            arrays = {key: trace[key] for key in trace.files}
        with np.load(args.run/'trace.npz') as trace:
            features = trace['features'].copy()
            initial = trace['initial_qpos'].copy()
            current_requests = trace['requested_torque'].copy()
        q, dq, target = arrays['q'], arrays['dq'], arrays['target']
        legs, wheels = [0, 1, 3, 4], [2, 5]
        reconstructed = np.zeros_like(dq)
        reconstructed[:, :, legs] = 60*(target[:, :, legs]-q[:, :, legs])-2*dq[:, :, legs]
        reconstructed[:, :, wheels] = .1*(target[:, :, wheels]-dq[:, :, wheels])
        limit = np.asarray([40, 40, 3.9, 40, 40, 3.9])
        reconstructed = np.clip(reconstructed, -limit, limit)
        reconstructed[arrays['hold']] = 0
        error = float(np.abs(reconstructed-arrays['actual']).max())
        assert error < 1e-4, error
        groups = []
        for leg_delay, wheel_delay in report['delay_pairs_s']:
            rows = [row for row in report['rows'] if row['leg_delay_s'] == leg_delay and row['wheel_delay_s'] == wheel_delay]
            ids = [row['env'] for row in rows]
            late = arrays['time'] >= 15.
            source = arrays['requested'][late][:, ids][:, :, wheels]
            age_error = .1*(arrays['predicted_dq'][late][:, ids][:, :, wheels]-dq[late][:, ids][:, :, wheels])
            actual = arrays['actual'][late][:, ids][:, :, wheels]
            identity_error = float(np.abs(np.clip(source+age_error, -3.9, 3.9)-actual).max())
            assert identity_error < 1e-4
            ticks = np.arange(len(dq))[:, None]-arrays['generation_tick'][:, ids, 1]
            first_application = (ticks == round(wheel_delay/.002)) & ~arrays['hold'][:, ids]
            pred_error = (arrays['predicted_dq'][:, ids][:, :, wheels]-dq[:, ids][:, :, wheels])[first_application]
            policy_tick = np.minimum(np.arange(len(dq))//5, len(current_requests)-1)
            settled_first = first_application & (arrays['time'][:, None] >= 2.)
            request_error = (arrays['requested'][:, ids][:, :, wheels]-current_requests[policy_tick][:, ids][:, :, wheels])[settled_first]
            gyro = np.linalg.norm(features[-100:, ids, 7:9], axis=-1)
            group = dict(leg_delay_s=leg_delay, wheel_delay_s=wheel_delay,
                balanced=sum(row['final_balance_v31'] for row in rows), count=len(rows),
                source_age_range_ms=[int(ticks[late].min())*2, int(ticks[late].max())*2],
                delayed_wheel_request_rms_nm=float(np.sqrt(np.square(source).mean())),
                speed_age_torque_term_rms_nm=float(np.sqrt(np.square(age_error).mean())),
                pd_algebra_error_nm=identity_error,
                first_application_wheel_velocity_prediction_rms_rad_s=float(np.sqrt(np.square(pred_error).mean())),
                first_application_request_vs_current_lqr_rms_nm=float(np.sqrt(np.square(request_error).mean())),
                last1s_gyro_xy_max_rad_s=float(gyro.max()),
                last5s_leg_speed_rms_range_rad_s=[min(row['last5s_leg_velocity_rms_rad_s'] for row in rows), max(row['last5s_leg_velocity_rms_rad_s'] for row in rows)],
                last5s_mean_speed_range_m_s=[min(row['last5s_mean_speed_m_s'] for row in rows), max(row['last5s_mean_speed_m_s'] for row in rows)])
            groups.append(group)
        output = dict(compensation=report.get('compensation', 'none'), groups=groups,
            optimizer_updates=0, pd_reconstruction_max_error_nm=error,
            substeps_sha256=digest(args.run/'substeps.npz'), trace_sha256=digest(args.run/'trace.npz'),
            balanced=sum(row['final_balance_v31'] for row in report['rows']), count=len(report['rows']),
            source_sha256=digest(__file__),
            scope='Exact nominal PD command decomposition; actuator_force separately stores physical motor force. Algebra alone is not proof of the sole oscillation cause. Prediction errors compare causal predictions with subsequently observed states, never feed future observations into the controller.')
        if args.baseline is not None:
            old = json.loads((args.baseline/'result.json').read_text())
            with np.load(args.baseline/'trace.npz') as trace:
                np.testing.assert_allclose(initial[:, 2:], trace['initial_qpos'][:, 2:], atol=1e-7)
            assert old['xml_sha256'] == report['xml_sha256']
            assert old['dataset_fingerprint'] == report['dataset_fingerprint']
            assert old['delay_pairs_s'] == report['delay_pairs_s']
            regressions = []
            for before, after in zip(old['rows'], report['rows'], strict=True):
                assert before['episode_id'] == after['episode_id']
                if before['final_balance_v31'] and not after['final_balance_v31']:
                    regressions.append(after['env'])
            output['regressed_envs'] = regressions
            output['paired_balance_accepted'] = not regressions and output['balanced'] == output['count']
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2)+'\n')
        print(json.dumps(output, indent=2))

    parser = argparse.ArgumentParser(description=assess_lqr_delay_compensation.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    assess(parser.parse_args())


def assess_lqr_ppo_benchmark():
    """Independent contact/trajectory metrics for cached-pose LQR and PPO runs."""
    import argparse, hashlib, json, math
    import numpy as np
    import torch


    from scripts.agent.shared.files import sha256 as digest


    def assess(directory, cached):
        r = json.loads((directory/'result.json').read_text())
        assert r['completed'] and r['optimizer_updates'] == 0
        assert r['trace_sha256'] == digest(directory/'trace.npz')
        with np.load(directory/'trace.npz') as archive: d = {k: archive[k] for k in archive.files}
        count = r['num_envs']; dt = r['physical_dt']; f = d['physical']
        if r['kind'] != 'native':
            assert 'terminated' in d and 'time_out' in d, 'Need physical failure separate from normal time limit'
        np.testing.assert_array_equal(d['initial_qpos'][:, 2:], cached['qpos'].numpy()[:count, 2:])
        np.testing.assert_array_equal(d['initial_qvel'], cached['qvel'].numpy()[:count])
        assert f.shape == (round(20/dt), count, 12) and np.isfinite(f).all()
        w = r['weight_n']; tilt = np.maximum(np.abs(f[:, :, 3]), np.abs(f[:, :, 4]))
        balanced = ((f[:, :, :2] >= max(.1*w, 5.)).all(-1) & (f[:, :, :2].sum(-1) >= .8*w)
            & (f[:, :, :2].sum(-1) <= 1.2*w) & (f[:, :, 2] <= 1.)
            & (tilt <= math.radians(35)) & (f[:, :, 5] <= .5) & (f[:, :, 7] > .5))
        strict = balanced & (tilt <= math.radians(15)) & (np.abs(f[:, :, 6]-.33648) <= .03)
        run = np.zeros(count, dtype=int); peak = run.copy(); hold = run.copy()
        for j in range(len(f)):
            run = np.where(strict[j], run+1, 0); peak = np.maximum(peak, run)
            hold = np.where(balanced[j], hold+1, 0)
        for row in r['rows']:
            i = row['env']; n = int(d['alive'][:, i].sum()); late = slice(1500, n)
            if r['kind'] != 'native':
                assert bool(d['terminated'][:, i].any()) == row['terminated']
            full = n == 2000
            assert bool(peak[i] >= round(.5/dt)) == row['strict_rise']
            assert bool(full and not row['terminated'] and hold[i] >= round(1./dt)) == row['final_balance_v31']
            if n > 1500:
                metrics = dict(last5s_leg_velocity_rms_rad_s=float(np.sqrt(np.square(d['motor_dq'][late, i][:, [0, 1, 3, 4]]).mean())),
                    last5s_mean_speed_m_s=float(np.linalg.norm(d['features'][late, i, 4:6], axis=-1).mean()),
                    last5s_xy_excursion_m=float(np.linalg.norm(d['qpos'][late, i, :2]-d['qpos'][1500, i, :2], axis=-1).max()),
                    last5s_mean_abs_yaw_rate_rad_s=float(np.abs(d['features'][late, i, 9]).mean()))
                for name, value in metrics.items(): assert abs(value-row[name]) < 1e-9
            if full:
                physical_leg = float(np.sqrt(np.square(f[round(15/dt):, i, 8:12]).mean()))
                assert abs(physical_leg-row['last5s_physical_leg_velocity_rms_rad_s']) < 1e-6
            values = (row['last5s_leg_velocity_rms_rad_s'], row['last5s_mean_speed_m_s'],
                      row['last5s_xy_excursion_m'], row['last5s_mean_abs_yaw_rate_rad_s'])
            qualified = bool(full and row['strict_rise'] and row['final_balance_v31'] and row['finite']
                             and all(v is not None and v <= limit for v, limit in zip(values, (.02, .01, .02, .02))))
            assert qualified == row['qualified']
        stats = {key: float(np.mean([row[key] for row in r['rows'] if row[key] is not None]))
            for key in ('last5s_leg_velocity_rms_rad_s', 'last5s_mean_speed_m_s', 'last5s_xy_excursion_m',
                        'last5s_physical_leg_velocity_rms_rad_s') if any(row[key] is not None for row in r['rows'])}
        return dict(kind=r['kind'], strict_rise=r['strict_rise'], final_balance=r['final_balance'],
                    qualified=r['qualified'], count=count, means=stats, trace_sha256=r['trace_sha256'])

    p = argparse.ArgumentParser(description=assess_lqr_ppo_benchmark.__doc__)
    p.add_argument('--run', type=Path, action='append', required=True)
    p.add_argument('--source', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); cached = torch.load(args.source/'nominal_mean/initial-state.pt', map_location='cpu', weights_only=False)
    result = dict(passed=True, optimizer_updates=0, groups={str(run): assess(run, cached) for run in args.run},
        scope='Recomputed all physical-step v3.1 support and strict-rise durations,100Hz motion and full-rate leg RMS; identical cached poses, native1ms/0s hold versus student2ms/0.2s hold explicitly differ.')
    args.output.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result, indent=2))


def assess_lqr_student_motion():
    """Compare saved student-PD motions with matched LQR demonstrations; no simulation."""

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np


    from scripts.agent.shared.files import sha256 as digest


    def motion(root, motor_q, motor_dq, times):
        late = times > 15.
        legs = [0, 1, 3, 4]
        angles = motor_q[late][:, legs]
        centered = angles - angles.mean(0)
        power = np.abs(np.fft.rfft(centered*np.hanning(len(angles))[:, None], axis=0))**2
        frequencies = np.fft.rfftfreq(len(angles), .01)
        return dict(
            last5s_leg_velocity_rms_rad_s=float(np.sqrt(np.square(motor_dq[late][:, legs]).mean())),
            last5s_mean_speed_m_s=float(np.linalg.norm(root[late, 7:9], axis=-1).mean()),
            last5s_xy_excursion_m=float(np.linalg.norm(root[late, :2]-root[late, :2][0], axis=-1).max()),
            last5s_leg_angle_peak_frequency_hz=frequencies[np.argmax(power[1:], axis=0)+1].tolist(),
            last5s_leg_angle_power_fraction_ge10hz=float(power[frequencies >= 10].sum()/max(power.sum(), 1e-30)))


    def main():
        parser = argparse.ArgumentParser(description=assess_lqr_student_motion.__doc__)
        parser.add_argument('--run', type=Path, required=True)
        parser.add_argument('--dataset', type=Path, required=True)
        args = parser.parse_args()
        report = json.loads((args.run/'result.json').read_text())
        manifest = json.loads(args.dataset.read_text())
        assert report['compensation'] == 'none'
        if report['training_delay_grid']:
            assert report['delay_pairs_s'] == [[.002, .002], [.002, .004], [.004, .002], [.004, .004]]
        else:
            assert report['stress_delay_ms'] == 10
            assert report['delay_pairs_s'] == [[.002, .010], [.004, .010], [.010, .002], [.010, .004], [.010, .010]]
        assert digest(args.run/'trace.npz') == report['trace_sha256']
        with np.load(args.run/'substeps.npz') as high_rate:
            for key in ('q', 'dq', 'target', 'actual', 'actuator_force', 'post_dq'):
                assert np.isfinite(high_rate[key]).all(), key
            hold = high_rate['hold']
            np.testing.assert_array_equal(hold, np.broadcast_to(
                (high_rate['time'] < .2)[:, None], hold.shape))
            assert not high_rate['actual'][hold].any()
            assert not high_rate['actuator_force'][hold].any()
        episodes = {row['episode_id']: row for row in manifest['episodes']}
        rows, teachers, source_hashes = [], {}, {}
        with np.load(args.run/'trace.npz') as trace:
            for key in ('root', 'qpos', 'qvel', 'motor_q', 'motor_dq', 'torque', 'action'):
                assert np.isfinite(trace[key]).all(), key
            for row in report['rows']:
                assert row['full_20s'], 'Incomplete episodes require a separate failed-motion assessment'
                episode_id, index = row['episode_id'], row['env']
                if episode_id not in teachers:
                    episode = episodes[episode_id]
                    path = args.dataset.parent/episode['path']
                    assert digest(path) == episode['sha256']
                    source_hashes[episode_id] = digest(path)
                    with np.load(path) as source:
                        teachers[episode_id] = {key: source[key].copy() for key in
                            ('time', 'root', 'motor_q', 'motor_dq', 'initial_qpos', 'initial_qvel')}
                teacher = teachers[episode_id]
                np.testing.assert_allclose(trace['time'], teacher['time'], atol=1e-6)
                np.testing.assert_allclose(trace['initial_qpos'][index, 2:], teacher['initial_qpos'][2:], atol=1e-6)
                np.testing.assert_allclose(trace['initial_qvel'][index], teacher['initial_qvel'], atol=1e-6)
                metrics = motion(trace['root'][:, index], trace['motor_q'][:, index], trace['motor_dq'][:, index], trace['time'])
                reference = motion(teacher['root'], teacher['motor_q'], teacher['motor_dq'], teacher['time'])
                rows.append(dict(env=index, episode_id=episode_id, leg_delay_s=row['leg_delay_s'],
                    wheel_delay_s=row['wheel_delay_s'], strict_rise=row['strict_rise'],
                    final_balance_v31=row['final_balance_v31'], student=metrics, teacher=reference,
                    leg_velocity_rms_ratio_to_teacher=metrics['last5s_leg_velocity_rms_rad_s']/reference['last5s_leg_velocity_rms_rad_s']))
            worst = max(rows, key=lambda row: row['student']['last5s_leg_velocity_rms_rad_s'])
            teacher = teachers[worst['episode_id']]
            late = trace['time'] > 15.
            figure, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout='constrained')
            cases = [('Original LQR', teacher['root'], teacher['motor_dq'])]
            for pair in report['delay_pairs_s']:
                row = next(row for row in rows if row['episode_id'] == worst['episode_id']
                           and [row['leg_delay_s'], row['wheel_delay_s']] == pair)
                cases.append((f'PD {pair[0]*1000:.0f}/{pair[1]*1000:.0f} ms', trace['root'][:, row['env']], trace['motor_dq'][:, row['env']]))
            for label, root, dq in cases:
                axes[0].plot(trace['time'][late], dq[late, 0], label=label, linewidth=1)
                axes[1].plot(trace['time'][late], np.linalg.norm(root[late, 7:9], axis=-1), linewidth=1)
                axes[2].plot(trace['time'][late], np.linalg.norm(root[late, :2]-root[late, :2][0], axis=-1), linewidth=1)
            axes[0].set_ylabel('Leg lf0 velocity (rad/s)'); axes[0].legend(ncol=3)
            axes[1].set_ylabel('XY speed (m/s)'); axes[2].set_ylabel('XY excursion (m)')
            axes[2].set_xlabel('Time (s)')
            figure.suptitle(f'Matched initial pose: largest late leg-speed RMS in the {len(rows)}-case grid')
            figure.savefig(args.run/'motion-comparison.png', dpi=150)
            plt.close(figure)
        result = dict(rows=rows, count=len(rows), balanced=sum(row['final_balance_v31'] for row in rows),
            strict_rise=sum(row['strict_rise'] for row in rows), worst_leg_rms_env=worst['env'],
            trace_sha256=report['trace_sha256'], teacher_trace_sha256=source_hashes,
            substeps_sha256=digest(args.run/'substeps.npz'), hold020_motor_force_zero=True,
            assessor_sha256=digest(__file__), optimizer_updates=0,
            scope='Four existing initial poses, nominal physics, 20 seconds. Matched 100Hz late-motion metrics; >=10Hz angle power is diagnostic, not a smoothness pass threshold. Final balance does not certify parking or all-pose generalization.')
        (args.run/'motion-assessment.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({key: value for key, value in result.items() if key not in ('rows', 'teacher_trace_sha256')}, indent=2))

    main()


def assess_lqr_vmc():
    """Finite teacher behavior assessment; no training, policy or automatic resets."""
    import tempfile
    from types import SimpleNamespace

    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    from ct_mjlab.teacher.env import make_teacher_env_cfg
    from ct_mjlab.teacher.mechanics import DT
    from ct_mjlab.scripts.teacher import Recorder, ROOT, run


    def sequence_check(args):
        rows = json.loads((ROOT / 'mjlab_training/configs/teacher_motion.json').read_text())
        for i, row in enumerate(rows):
            row['time'] = i * .01
        with tempfile.TemporaryDirectory(prefix='teacher-sequence-') as tmp:
            path = Path(tmp) / 'sequence.json'
            path.write_text(json.dumps(rows))
            run(SimpleNamespace(num_envs=2, device=args.device, seed=args.seed, seconds=.07,
                                headless=True, viewer='auto', initial='standing', vx=0., yaw=0.,
                                leg_length=.15, sequence=path, output=args.output,
                                velocity_integral=args.velocity_integral))
        with np.load(args.output / 'trace.npz') as trace:
            expected = np.asarray([[r[k] for k in ('vx','yaw','leg_length')] for r in rows])
            np.testing.assert_allclose(trace['command'], np.repeat(expected[:,None],2,axis=1), atol=1e-7)
            assert trace['qpos'].shape[0:2] == (7, 2)
        result_path = args.output / 'result.json'
        result = json.loads(result_path.read_text())
        result['sequence_dispatch_checked'] = True
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')


    def main():
        parser = argparse.ArgumentParser(description=assess_lqr_vmc.__doc__)
        parser.add_argument('--case', choices=('motion', 'ground', 'standing', 'reset', 'sequence'), required=True)
        parser.add_argument('--device', default='cuda:0')
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--leg-length', type=float, help='Override the diagnostic grid leg-length command')
        parser.add_argument('--velocity-integral', action='store_true')
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        if args.case == 'sequence':
            sequence_check(args)
            return
        args.initial = 'ground' if args.case == 'ground' else 'standing'
        commands = [[0., 0., .15]]
        args.seconds = 20.
        if args.case == 'motion':
            args.seconds = 12.
            commands = [[0.,0.,.15], [.5,0.,.15], [-.5,0.,.15],
                        [0.,.5,.15], [0.,-.5,.15], [0.,0.,.22], [0.,0.,.30],
                        [.5,0.,.22], [-.5,0.,.22], [0.,.5,.22], [0.,-.5,.22]]
        elif args.case == 'ground':
            commands *= 20
        elif args.case == 'reset':
            args.seconds = .05
            commands *= 20
        if args.leg_length is not None:
            if not .13 <= args.leg_length <= .34:
                raise ValueError('leg-length must be within0.13~0.34m')
            commands = [[vx,yaw,args.leg_length] for vx,yaw,_ in commands]
            if args.case == 'motion':
                commands = [list(row) for row in dict.fromkeys(map(tuple,commands))]
        args.num_envs = len(commands)
        args.output.mkdir(parents=True, exist_ok=False)
        configure_torch_backends()
        cfg = make_teacher_env_cfg(initial=args.initial, num_envs=args.num_envs, seed=args.seed,
                                   velocity_integral=args.velocity_integral)
        env = ManagerBasedRlEnv(cfg, device=args.device)
        recorder, complete = None, False
        reset_checked = False
        inverted_checked = False
        try:
            env.reset(seed=args.seed)
            command = torch.tensor(commands, device=args.device)
            recorder = Recorder(env, args.output, args, [{'time': 0., 'commands_per_env': commands}])
            with torch.inference_mode():
                for tick in range(round(args.seconds/DT)):
                    env.step(command)
                    recorder.count += 1
                    recorder.sample(command)
                    if args.case == 'reset' and tick == 24:
                        term = env.action_manager.get_term('teacher')
                        untouched = torch.tensor([i for i in range(20) if i not in (2,7)], device=args.device)
                        before = env.sim.data.qpos[untouched].clone()
                        states = {k: v[untouched].clone() for k,v in vars(term.controller).items()
                                  if isinstance(v, torch.Tensor)}
                        env.reset(env_ids=torch.tensor([2,7], device=args.device))
                        torch.testing.assert_close(env.sim.data.qpos[untouched], before, atol=0, rtol=0)
                        for k,v in states.items():
                            torch.testing.assert_close(getattr(term.controller,k)[untouched], v, atol=0, rtol=0)
                        assert not term.controller.pos[[2,7]].any()
                        assert not term.controller.velocity.ready[[2,7]].any()
                        assert not term.controller.length_pd.ready[[2,7]].any()
                        assert not term.controller.standup.elapsed[[2,7]].any()
                        reset_checked = True
                    if args.case == 'reset' and tick == 34:
                        robot = env.scene['robot']
                        ids = torch.tensor([3], device=args.device)
                        root = robot.data.default_root_state[ids].clone()
                        root[:, :3] = env.scene.env_origins[ids]
                        root[:, 2] += 1.
                        root[:, 3:7] = root.new_tensor([0.,1.,0.,0.])
                        root[:, 7:] = 0
                        robot.write_root_state_to_sim(root, env_ids=ids)
                        env.sim.forward()
                    if args.case == 'reset' and tick >= 36:
                        term = env.action_manager.get_term('teacher')
                        assert term.controller.standup.fault[3] == 2
                        assert not term.torques[3].any()
                        assert not env.sim.data.actuator_force[3, term.motor_actuators].any()
                        inverted_checked = True
            complete = True
        except Exception as exc:
            if recorder is not None:
                recorder.run_error = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            if recorder is not None:
                recorder.save(complete)
                result_path = args.output / 'result.json'
                result = json.loads(result_path.read_text())
                result['commands_per_env'] = commands
                result['partial_reset_checked'] = reset_checked
                result['inverted_motor_zero_checked'] = inverted_checked
                result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
            env.close()

    main()


def compare_lqr_policy_motion():
    """Compare late-episode leg motion and parking from recorded teacher/student traces."""

    import numpy as np


    from scripts.agent.shared.files import sha256 as digest


    def measure(time, joint_q, joint_dq, root):
        # 起立和调整位置不混入末段停车统计；两条轨迹均取15～20秒。
        mask = (time > 15.) & (time <= 20.)
        assert mask.sum() == 500 and np.allclose(np.diff(time), .01)
        q = joint_q[mask][:, [0, 1, 3, 4]]
        dq = joint_dq[mask][:, [0, 1, 3, 4]]
        xy = root[mask, :2]
        assert np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(root).all()
        # 加窗抑制截断边缘影响，只描述100Hz存档能分辨的振动频率。
        spectrum = np.abs(np.fft.rfft((q-q.mean(0))*np.hanning(len(q))[:, None], axis=0))
        frequencies = np.fft.rfftfreq(len(q), .01)
        dominant = frequencies[spectrum[1:].argmax(0)+1]
        speed = np.linalg.norm(root[mask, 7:9], axis=1)
        return dict(window_s=[15., 20.], samples=int(mask.sum()),
            leg_velocity_rms_rad_s=float(np.sqrt(np.square(dq).mean())),
            leg_velocity_rms_per_joint_rad_s=np.sqrt(np.square(dq).mean(0)).tolist(),
            dominant_leg_frequency_hz=dominant.tolist(),
            mean_horizontal_speed_m_s=float(speed.mean()),
            final_1s_mean_horizontal_speed_m_s=float(np.linalg.norm(root[time > 19., 7:9], axis=1).mean()),
            horizontal_displacement_m=float(np.linalg.norm(xy[-1]-xy[0])),
            max_horizontal_excursion_m=float(np.linalg.norm(xy-xy[0], axis=1).max()),
            horizontal_path_length_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))

    parser = argparse.ArgumentParser(description=compare_lqr_policy_motion.__doc__)
    parser.add_argument('--teacher-dataset', type=Path, required=True)
    parser.add_argument('--policy-source', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--env', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dataset = json.loads(args.teacher_dataset.read_text())
    episode = next(row for row in dataset['episodes'] if row['seed'] == args.seed and row['env'] == args.env)
    teacher_path = args.teacher_dataset.parent/episode['path']
    source = json.loads((args.policy_source/'source-check.json').read_text())
    policy_path = args.policy_source/f'policy-{args.seed}.npz'
    assert source['completed'] and digest(teacher_path) == episode['sha256']
    assert digest(policy_path) == source['seeds'][str(args.seed)]['source_trace_sha256']
    with np.load(teacher_path) as teacher, np.load(policy_path) as policy:
        metadata = json.loads(str(teacher['metadata']))
        assert metadata['xml_sha256'] == source['xml_sha256']
        teacher_result = measure(teacher['time'], teacher['motor_q'], teacher['motor_dq'], teacher['root'])
        policy_result = measure(policy['time'], policy['motor_q'][:, args.env],
                                policy['motor_dq'][:, args.env], policy['root'][:, args.env])
    result = dict(teacher=teacher_result, policy=policy_result,
        teacher_source=str(teacher_path), teacher_source_sha256=digest(teacher_path),
        policy_source=str(policy_path), policy_source_sha256=digest(policy_path),
        policy_checkpoint_sha256=source['checkpoint_sha256'], xml_sha256=source['xml_sha256'],
        seed=args.seed, env=args.env, source_sha256=digest(Path(__file__)), optimizer_updates=0,
        scope='Two saved zero-command episodes under the same XML; different initial poses and control interfaces. Descriptive comparison, not paired causal attribution, full-policy acceptance or a new frequency threshold. Recorded at 100Hz; no claims above 50Hz.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


def render_lqr_delay_compensation():
    """Render original teacher and paired before/after 10ms-delay states; no simulation."""

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML


    from scripts.agent.shared.files import sha256 as digest

    parser = argparse.ArgumentParser(description=render_lqr_delay_compensation.__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--last5-closeup', action='store_true')
    args = parser.parse_args()
    baseline = json.loads((args.baseline/'result.json').read_text())
    candidate = json.loads((args.candidate/'result.json').read_text())
    assert baseline['xml_sha256'] == candidate['xml_sha256'] == digest(MODEL_XML)
    row = next(row for row in baseline['rows'] if row['leg_delay_s'] == .006 and row['wheel_delay_s'] == .010)
    improved = next(item for item in candidate['rows'] if item['env'] == row['env'])
    assert improved['episode_id'] == row['episode_id']
    manifest = json.loads(args.dataset.read_text())
    episode = next(item for item in manifest['episodes'] if item['episode_id'] == row['episode_id'])
    teacher_path = args.dataset.parent/episode['path']
    assert digest(teacher_path) == episode['sha256']
    for directory, report in ((args.baseline, baseline), (args.candidate, candidate)):
        assert digest(directory/'trace.npz') == report['trace_sha256']
    with np.load(teacher_path) as teacher, np.load(args.baseline/'trace.npz') as old, np.load(args.candidate/'trace.npz') as new:
        time = teacher['time'].copy()
        np.testing.assert_allclose(time, old['time'], atol=1e-6)
        np.testing.assert_allclose(time, new['time'], atol=1e-6)
        i = row['env']
        poses = np.stack((teacher['qpos'], old['qpos'][:, i], new['qpos'][:, i]), 1)
        velocity = np.stack((teacher['qvel'], old['qvel'][:, i], new['qvel'][:, i]), 1)
        motor_dq = np.stack((teacher['motor_dq'], old['motor_dq'][:, i], new['motor_dq'][:, i]), 1)
        initial = np.stack((teacher['initial_qpos'], old['initial_qpos'][i], new['initial_qpos'][i]))
    np.testing.assert_allclose(initial[:, 2:], np.repeat(initial[:1, 2:], 3, axis=0), atol=1e-6)
    origin = initial[:, :2].copy()
    poses[:, :, :2] -= origin[None]
    initial[:, :2] -= origin
    titles = ['原LQR | 1ms直接力矩', '补偿前 | 学生PD | 腿/轮6/10ms', 'LQR预览补偿 | 学生PD | 腿/轮6/10ms']
    passed = [episode['quality']['final_balance_v31'], row['final_balance_v31'], improved['final_balance_v31']]
    env, _ = task_registry.make_env('smp', play=True, num_envs=1)
    renderer = None
    try:
        width, height, header, fps = 640, 448, 112, 60
        model = env.unwrapped.sim.mj_model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height-header)
        renderer = mujoco.Renderer(model, width=width, height=height-header)
        data, camera = mujoco.MjData(model), mujoco.MjvCamera()
        camera.lookat[:] = [(poses[:, :, 0].min()+poses[:, :, 0].max())/2, 0., .2]
        camera.distance, camera.azimuth, camera.elevation = 2.6, 100., -18.
        option = mujoco.MjvOption()
        option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 17)
        start = 15. if args.last5_closeup else 0.
        frames = round((float(time[-1])-start)*fps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(args.output, fps=fps, codec='libx264', quality=8,
                                macro_block_size=1, ffmpeg_params=['-movflags', '+faststart']) as writer:
            for frame in range(frames):
                t = start+frame/fps
                index = -1 if frame == 0 and start == 0. else min(len(time)-1, max(0, round(t/.01)-1))
                canvas = Image.new('RGB', (3*width, height), '#18212b')
                draw = ImageDraw.Draw(canvas)
                for case in range(3):
                    if args.last5_closeup:
                        camera.lookat[:] = poses[time > 15., case, :3].mean(0)
                        camera.lookat[2], camera.distance = .2, 1.2
                    data.qpos[:] = initial[case] if index < 0 else poses[index, case]
                    data.qvel[:] = 0. if index < 0 else velocity[index, case]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    for x in np.arange(np.floor(poses[:, :, 0].min()*10)/10-.2, .31, .1):
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX,
                            np.array([.0007, .36, .0005]), np.array([x, 0., .0008]),
                            np.eye(3).ravel(), np.array([.6, .6, .6, .7]))
                        renderer.scene.ngeom += 1
                    canvas.paste(Image.fromarray(renderer.render().copy()), (case*width, header))
                    left = case*width+10
                    status = '末段平衡通过' if passed[case] else '末段平衡未通过'
                    draw.text((left, 3), titles[case], font=font, fill='white')
                    draw.text((left, 29), f'{t:.2f}s | 原速 | {status}', font=font, fill='#a5e6aa' if passed[case] else '#ffb18a')
                    if index >= 0:
                        dq = motor_dq[max(0, index-49):index+1, case][:, [0, 1, 3, 4]]
                        rms = float(np.sqrt(np.square(dq).mean()))
                        speed = float(np.linalg.norm(velocity[index, case, :2]))
                        draw.text((left, 55), f'速度 {speed:.4f}m/s | 近0.5秒腿速RMS {rms:.4f}rad/s', font=font, fill='#a8cfff')
                    draw.text((left, 81), '同初态 | 前0.2s零主动出力 | 固定相机 | 地面10cm刻度', font=font, fill='white')
                if frame in (0, frames-1):
                    canvas.save(args.output.with_name(f'{args.output.stem}-{frame:04d}.png'))
                writer.append_data(np.asarray(canvas))
                if frame and frame % 300 == 0:
                    print(f'{frame}/{frames} frames', flush=True)
        with imageio.get_reader(args.output) as reader:
            assert reader.count_frames() == frames
            reader.get_data(0)
            reader.get_data(frames-1)
        sidecar = dict(video_sha256=digest(args.output), fps=fps, frames=frames, source_time_range_s=[start, float(time[-1])],
            baseline_trace_sha256=baseline['trace_sha256'], candidate_trace_sha256=candidate['trace_sha256'],
            teacher_sha256=digest(teacher_path), episode_id=row['episode_id'], env=row['env'],
            renderer_sha256=digest(__file__), scope='Recorded states only; no re-simulation or training; fixed camera; same initial state except world XY translation.')
        args.output.with_suffix('.json').write_text(json.dumps(sidecar, indent=2)+'\n')
        print(f'Saved and decoded: {args.output}', flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        env.close()


def render_lqr_ppo_benchmark():
    """Uncut20s native-LQR / frozen-BC / trained-PPO recorded-state video."""
    import argparse, hashlib, json
    import imageio.v2 as imageio
    import mujoco, numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from ct_mjlab.envs import task_registry


    from scripts.agent.shared.files import sha256 as digest


    def render(args):
        paths = (args.native, args.bc, args.ppo)
        reports = [json.loads((p/'result.json').read_text()) for p in paths]
        ids = (args.case % 10, args.case, args.case); clips = []
        for path, report, env in zip(paths, reports, ids):
            assert digest(path/'trace.npz') == report['trace_sha256']
            with np.load(path/'trace.npz') as d:
                q = d['qpos'][:, env].copy(); v = d['qvel'][:, env].copy()
                initial = d['initial_qpos'][env].copy(); alive = d['alive'][:, env].copy()
            q[:, :2] -= initial[:2]; initial[:2] = 0
            clips.append((q, v, initial, alive))
        for clip in clips: np.testing.assert_array_equal(clip[2], clips[0][2])
        args.output.mkdir(parents=True, exist_ok=False)
        cfg, train = task_registry.get_cfgs('smp', play=True)
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=1)
        renderer = None
        try:
            model = env.unwrapped.sim.mj_model; model.vis.global_.offwidth = 640; model.vis.global_.offheight = 360
            renderer = mujoco.Renderer(model, width=640, height=360); data = mujoco.MjData(model)
            camera = mujoco.MjvCamera(); camera.azimuth = 100; camera.elevation = -18; camera.distance = 1.35
            option = mujoco.MjvOption(); option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 17)
            titles = ['原生LQR＋VMC · 1ms力矩控制', '训练前BC · 2ms PD', args.label+' · 2ms PD']
            movie = args.output/'comparison.mp4'
            with imageio.get_writer(movie, fps=60, codec='libx264', quality=8, macro_block_size=1,
                                    ffmpeg_params=['-movflags', '+faststart']) as writer:
                for frame in range(1200):
                    t = frame/60; tick = max(0, round(t/.01)-1)
                    canvas = Image.new('RGB', (1920, 460), '#18212b'); draw = ImageDraw.Draw(canvas)
                    for i, (q, v, initial, alive) in enumerate(clips):
                        ended = not alive[min(tick, len(alive)-1)]
                        at = min(tick, max(0, int(alive.sum())-1)) if ended else tick
                        data.qpos[:] = initial if frame == 0 else q[at]
                        data.qvel[:] = 0 if frame == 0 or ended else v[at]
                        camera.lookat[:] = [data.qpos[0], data.qpos[1], .2]
                        mujoco.mj_forward(model, data); renderer.update_scene(data, camera=camera, scene_option=option)
                        # 跟随相机下仍保留世界地面10cm刻度，避免把滚动看成原地静止。
                        for x in np.arange(-2., 2.01, .1):
                            geom = renderer.scene.geoms[renderer.scene.ngeom]
                            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.array([.0007, .36, .0005]),
                                np.array([x, 0., .0008]), np.eye(3).ravel(), np.array([.6, .6, .6, .7]))
                            renderer.scene.ngeom += 1
                        canvas.paste(Image.fromarray(renderer.render()), (640*i, 100))
                        row = reports[i]['rows'][ids[i]]
                        draw.text((640*i+10, 7), titles[i], font=font, fill='white')
                        draw.text((640*i+10, 36), f't={t:.2f}s · 位移{np.linalg.norm(data.qpos[:2]):.3f}m · case{args.case}', font=font, fill='white')
                        status = '已终止，定格' if ended else f'起立{int(row["strict_rise"])} 平衡{int(row["final_balance_v31"])} 停车{int(row["qualified"])} · 地面10cm刻度'
                        draw.text((640*i+10, 65), status, font=font, fill='#ffaaaa' if ended else '#c7e4f3')
                    writer.append_data(np.asarray(canvas))
            reader = imageio.get_reader(movie); assert reader.count_frames() == 1200
            imageio.imwrite(args.output/'poster.png', reader.get_data(600)); reader.close()
            (args.output/'video.json').write_text(json.dumps(dict(frames=1200, seconds=20, fps=60, case=args.case,
                video_sha256=digest(movie), trace_sha256=[r['trace_sha256'] for r in reports],
                source_sha256=digest(__file__), label=args.label,
                scope='Actual fixed-pose recorded states; native0s hold/1ms versus BC,PPO0.2s hold/2ms. Same XML; no resimulation or learning.'), indent=2)+'\n')
        finally:
            if renderer is not None: renderer.close()
            env.close()

    p = argparse.ArgumentParser(description=render_lqr_ppo_benchmark.__doc__)
    for name in ('native', 'bc', 'ppo', 'output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--case', type=int, default=0); p.add_argument('--label', default='PPO微调100轮')
    render(p.parse_args())


def render_lqr_vmc_demo():
    """Render one accepted LQR+VMC demonstration from recorded states, without simulation."""

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends

    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from ct_mjlab.teacher.env import make_teacher_env_cfg
    from ct_mjlab.teacher.standup import PHASE_NAMES


    from scripts.agent.shared.files import sha256 as digest

    parser = argparse.ArgumentParser(description=render_lqr_vmc_demo.__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--episode', type=int, default=0)
    parser.add_argument('--rejected', action='store_true', help='Render the indexed rejected episode from report.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.dataset.read_text())
    records = (json.loads((args.dataset.parent/'report.json').read_text())['rejected_episodes']
               if args.rejected else manifest['episodes'])
    episode = records[args.episode]
    source = args.dataset.parent/episode['path']
    assert digest(source) == episode['sha256']
    with np.load(source) as trace:
        metadata = json.loads(str(trace['metadata']))
        qpos, qvel = trace['qpos'].copy(), trace['qvel'].copy()
        initial, initial_velocity = trace['initial_qpos'].copy(), trace['initial_qvel'].copy()
        times, phases = trace['time'].copy(), trace['phase'].copy()
        active = (trace['control_active'].copy() if 'control_active' in trace else
                  times > metadata['ground_start_hold_s']+1e-8)
    assert metadata['episode_id'] == episode['episode_id']
    student = metadata.get('source_controller') == 'live_lqr_vmc_through_student_pd'
    controller = 'LQR→学生PD教师' if student else 'LQR+VMC 教师'
    timing = ('10ms目标/2ms PD | 腿/轮等待'
              f'{metadata["leg_delay_s"]*1000:.0f}/{metadata["wheel_delay_s"]*1000:.0f}ms'
              if student else '1ms控制/物理')
    balanced = episode['quality']['final_balance_v31']
    status = '末段平衡通过' if balanced else '末段平衡未通过'
    if student:
        status += ' | 筛选接收' if episode['accepted'] else ' | 筛选拒收'
    assert digest(MODEL_XML) == metadata['xml_sha256']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 只统一显示原点；保存的位移、关节和姿态全部保留。
    origin = initial[:2].copy()
    qpos[:, :2] -= origin
    initial[:2] -= origin
    configure_torch_backends()
    cfg = make_teacher_env_cfg(initial=metadata['initial'], seed=metadata['seed'],
        velocity_integral=metadata['velocity_integral'], ground_start_hold_s=metadata['ground_start_hold_s'])
    env = ManagerBasedRlEnv(cfg, device='cuda:0')
    renderer = None
    try:
        model = env.sim.mj_model
        assert model.nq == qpos.shape[1]
        width, height, header, fps = 960, 640, 112, 60 if student else 30
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height-header)
        renderer = mujoco.Renderer(model, width=width, height=height-header)
        data, camera = mujoco.MjData(model), mujoco.MjvCamera()
        camera.lookat[:] = [(qpos[:, 0].min()+qpos[:, 0].max())/2, 0., .20]
        camera.distance, camera.azimuth, camera.elevation = 2.6, 100., -18.
        option = mujoco.MjvOption()
        option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 21)
        frames = round(float(times[-1])*fps)
        indices = []
        with imageio.get_writer(args.output, fps=fps, codec='libx264', quality=8,
                                macro_block_size=1, ffmpeg_params=['-movflags', '+faststart']) as writer:
            for frame in range(frames):
                t = frame/fps
                index = -1 if frame == 0 else min(len(times)-1, max(0, round(t/.01)-1))
                indices.append(index)
                data.qpos[:] = initial if index < 0 else qpos[index]
                data.qvel[:] = initial_velocity if index < 0 else qvel[index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=option)
                for x in np.arange(np.floor(qpos[:, 0].min()*10)/10-.2, .31, .1):
                    reference = abs(x) < 1e-7
                    geom = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX,
                        np.array([.0015 if reference else .0007, .36, .0005]),
                        np.array([x, 0., .0008]), np.eye(3).ravel(),
                        np.array([.9, .1, .1, 1.] if reference else [.6, .6, .6, .7]))
                    renderer.scene.ngeom += 1
                canvas = Image.new('RGB', (width, height), '#18212b')
                canvas.paste(Image.fromarray(renderer.render().copy()), (0, header))
                draw = ImageDraw.Draw(canvas)
                phase = '等待0.2秒' if index < 0 or not active[index] else PHASE_NAMES[int(phases[index])]
                draw.text((12, 3), f'{controller} | seed {metadata["seed"]} env {metadata["env"]} | {t:.2f}s | 原速1倍', font=font, fill='white')
                draw.text((12, 30), f'腿长0.30m | {timing} | 阶段：{phase}', font=font, fill='#a8cfff')
                draw.text((12, 57), f'相对初态位移 {np.linalg.norm(data.qpos[:2]):.3f}m | {status}', font=font, fill='#ffcc8a')
                draw.text((12, 84), '固定相机 | 地面刻度10cm | 红线为初始位置 | 真实示范状态回放，没有重新模拟', font=font, fill='white')
                if frame in (0, 18, frames-1):
                    canvas.save(args.output.with_name(f'{args.output.stem}-{frame:04d}.png'))
                writer.append_data(np.asarray(canvas))
                if frame and frame % 150 == 0:
                    print(f'{frame}/{frames} frames', flush=True)
        with imageio.get_reader(args.output) as reader:
            assert reader.count_frames() == frames
            reader.get_data(0)
            reader.get_data(frames-1)
        report = dict(video=str(args.output), video_sha256=digest(args.output),
            source=str(source), source_sha256=digest(source), xml_sha256=metadata['xml_sha256'],
            renderer_sha256=digest(Path(__file__)), episode=episode, fps=fps, frames=frames,
            duration_s=frames/fps, frame_source_indices=indices, optimizer_updates=0,
            scope='Recorded teacher qpos/qvel rendering only; no policy or physics integration; fixed camera, translated XY origin.')
        args.output.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(f'Saved and decoded: {args.output}', flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        env.close()
