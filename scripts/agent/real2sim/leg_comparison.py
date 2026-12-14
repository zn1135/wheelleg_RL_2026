"""real2sim / leg comparison. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def compare_calibrated_leg_replays():
    """Compare old/calibrated knee ranges with identical GPU inputs and training springs."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser = argparse.ArgumentParser(compare_calibrated_leg_replays.__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads((path / 'report.json').read_text()) for path in (args.before, args.after)]
    states = [np.load(path / 'replay.npz') for path in (args.before, args.after)]
    for key in ('stream_sha256', 'config_sha256', 'dt_s', 'duration_s', 'physics_backend',
                'worlds', 'steps_per_world', 'constraint_check', 'solver_options', 'spring_model',
                'spring_damping_ns_m', 'training_spring_source_sha256'):
        assert reports[0][key] == reports[1][key], key
    assert reports[0]['spring_model'] == 'linear_0_150N_90mm_CAD10mm_damping50'
    assert reports[1]['calibrated_joint_range_changes'] and not reports[0]['calibrated_joint_range_changes']
    for key in ('time_s', 'real_geometry', 'real_motor_state', 'initial_qpos', 'initial_qvel'):
        assert np.array_equal(states[0][key], states[1][key]), key
    for key in ('qpos', 'qvel'):
        assert np.array_equal(states[0][key][0], states[1][key][0]), 'Initial ' + key
    assert np.array_equal(states[0]['submitted_model_torque'][:, 0], states[1]['submitted_model_torque'][:, 0])

    trees = [ET.parse(p / 'fixed-base-model.xml').getroot() for p in (args.before, args.after)]
    mesh_digests = []
    for tree in trees:
        meshdir = Path(tree.find('compiler').get('meshdir'))
        mesh_digests.append({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in meshdir.iterdir() if p.is_file()})
    assert mesh_digests[0] == mesh_digests[1], 'Mesh geometry differs'
    trees[1].find('compiler').set('meshdir', trees[0].find('compiler').get('meshdir'))
    changes = {}
    for name in ('lf1', 'rf1'):
        old, new = [tree.find(f".//joint[@name='{name}']") for tree in trees]
        changes[name] = dict(before=old.get('range'), after=new.get('range'))
        new.set('range', old.get('range'))
    assert ET.tostring(trees[0]) == ET.tostring(trees[1]), 'Unexpected model change'

    model = mujoco.MjModel.from_xml_path(str(args.after / 'fixed-base-model.xml'))
    qids = [model.joint(name).qposadr[0] for name in replay.mirror.MOTORS[:4]]
    sq = [model.joint(side + '_spring2_joint').qposadr[0] for side in ('left', 'right')]
    sv = [model.joint(side + '_spring2_joint').dofadr[0] for side in ('left', 'right')]
    spring_errors = []
    for state in states:
        expected = replay.training_spring.gas_spring_force(state['qpos'][:-1,:,sq].astype(np.float32),
                                                          state['qvel'][:-1,:,sv].astype(np.float32))
        error = float(np.max(np.abs(expected - state['spring_force_n'])))
        assert error < 2e-5, error
        spring_errors.append(error)
    assert hashlib.sha256(Path(replay.training_spring.__file__).read_bytes()).hexdigest() == reports[1]['training_spring_source_sha256']
    config = Path(reports[1]['session']) / 'meta.json'
    config_path = Path(json.loads(config.read_text())['machine_config']['path'])
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == reports[1]['config_sha256']
    sign, zero = replay.mirror.load_mapping(config_path)
    time = states[0]['time_s']
    absolute_time = time + reports[1]['window_start_board_s']
    measured = states[0]['real_motor_state']
    real_q = np.column_stack([np.interp(absolute_time, measured[:,0], measured[:,1 + i]) for i in range(4)])
    simulated = [np.take(s['qpos'], qids, axis=2) * sign[:4] + zero for s in states]
    metrics = {}
    for branch, name in enumerate(('recorded_torque', 'recorded_target_feedback')):
        metrics[name] = {}
        for label, report, sim in zip(('before', 'after'), reports, simulated):
            rmse = np.sqrt(np.mean((sim[:,branch] - real_q) ** 2, axis=0))
            assert np.allclose(rmse, report['metrics'][name]['motor_position_rmse_rad'], atol=1e-10)
            metrics[name][label] = dict(motor_rmse_deg=np.degrees(rmse).tolist(),
                combined_motor_rmse_deg=float(np.degrees(np.sqrt(np.mean(rmse ** 2)))),
                leg_length_rmse_mm=(1000 * np.array(report['metrics'][name]['encoder_solved_leg_length_rmse_m'])).tolist(),
                knee_limits=report['metrics'][name]['knee_limits'])
        metrics[name]['improved_motor_count'] = int(np.count_nonzero(np.array(metrics[name]['after']['motor_rmse_deg']) < metrics[name]['before']['motor_rmse_deg']))
    result = dict(verified_only_knee_range_change=True, verified_same_inputs_and_initial_states=True,
                  spring_model=reports[1]['spring_model'], spring_force_recompute_error_n=spring_errors,
                  knee_range_changes=changes, before_initial_limit_excess_rad=reports[0]['initial_joint_limit_excess_rad'],
                  after_initial_limit_excess_rad=reports[1]['initial_joint_limit_excess_rad'], metrics=metrics,
                  before_feedback_blocked=reports[0]['feedback_branch_blocked'], after_feedback_blocked=reports[1]['feedback_branch_blocked'],
                  new_environment_steps=sum(r['new_environment_steps'] for r in reports), postprocess_steps=0,
                  policy_forwards=0, optimizer_updates=0)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot_time = absolute_time - reports[1]['first_dial_board_s']
    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True)
    for i, motor in enumerate(replay.mirror.MOTORS[:4]):
        for branch in range(2):
            ax = axes[i,branch]
            ax.plot(plot_time,np.degrees(real_q[:,i]),color='black',label='Recorded robot')
            for label, sim in zip(('Old limits', 'Measured limits'), simulated):
                ax.plot(plot_time,np.degrees(sim[:,branch,i]),label=label,alpha=.85)
            ax.set_ylabel(motor+' (deg)');ax.grid(alpha=.25)
    axes[0,0].set_title('Same recorded torque');axes[0,1].set_title('Same recorded length targets + feedback')
    axes[0,0].legend();axes[0,1].legend()
    for ax in axes[-1]:ax.set_xlabel('Time from first dial input (s)')
    fig.tight_layout();fig.savefig(args.output/'motor-comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for branch,ax in enumerate(axes):
        for label,state in zip(('Old','Measured'),states):
            for side,style in enumerate(('-', '--')):
                ax.plot(plot_time[:-1],state['knee_limit_force_nm'][:,branch,side],style,label=label+' '+('lf1','rf1')[side])
        ax.set_ylabel(('Torque replay' if branch==0 else 'Target feedback')+'\nlimit reaction (Nm)');ax.grid(alpha=.25);ax.legend()
    axes[-1].set_xlabel('Time from first dial input (s)');fig.tight_layout()
    fig.savefig(args.output/'knee-limit-reactions.png',dpi=150);plt.close(fig)
    for source in (Path(__file__),Path(replay.__file__),Path(replay.training_spring.__file__)):
        dest=args.output/'source'/source.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    print(json.dumps(result,indent=2),flush=True)


def compare_leg_direction_pairs():
    """Compare opposite-direction loads at nearby measured poses; no integration."""

    import numpy as np
    from scipy.spatial import cKDTree

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse

    parser = argparse.ArgumentParser(compare_leg_direction_pairs.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    datasets = [inverse.load('wide', root/'inverse-preload-hypothesis'),
                inverse.load('original', Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original')),
                inverse.load('slow', root/'inverse-near-slow'), inverse.load('fast', root/'inverse-near-fast')]
    rows = []; summaries = []
    for dataset_index, data in enumerate(datasets):
        for side in (0, 1):
            section = slice(2*side, 2*side+2)
            q = data['qpos'][:, inverse.MOTOR_INDEX[section]]
            v = data['velocity'][:, section]
            slide_v = data['qvel'][:, inverse.SLIDE_INDEX[side]]
            valid = np.ones(len(q), dtype=bool); valid[:10] = valid[-10:] = False
            positive = np.flatnonzero(valid & (slide_v > .001) & (np.linalg.norm(v, axis=1) > .03))
            negative = np.flatnonzero(valid & (slide_v < -.001) & (np.linalg.norm(v, axis=1) > .03))
            pairs = []
            if len(positive) and len(negative):
                tree = cKDTree(q[negative])
                for i in positive:
                    candidates = tree.query_ball_point(q[i], np.deg2rad(.5)*np.sqrt(2))
                    eligible = []
                    for local in candidates:
                        j = negative[local]
                        if np.max(abs(q[i]-q[j])) > np.deg2rad(.5) or abs(data['time_s'][i]-data['time_s'][j]) < .5:
                            continue
                        speed_ratio = np.linalg.norm(v[i])/np.linalg.norm(v[j])
                        opposition = -np.dot(v[i], v[j])/(np.linalg.norm(v[i])*np.linalg.norm(v[j]))
                        if .5 <= speed_ratio <= 2. and opposition >= .9:
                            eligible.append((np.linalg.norm(q[i]-q[j]), j))
                    if eligible:
                        _, j = min(eligible); pairs.append((i, j))
            # 一次反向样本只计一次，避免长时间缓慢采样重复加权。
            used = set(); unique = []
            for i, j in sorted(pairs, key=lambda pair: np.linalg.norm(q[pair[0]]-q[pair[1]])):
                if j not in used: used.add(j); unique.append((i, j))
            force = []; orthogonal = []; separation = []; halfgap = []
            for i, j in unique:
                basis = .5*(data['spring_basis_nm_per_n'][i, section, side]+data['spring_basis_nm_per_n'][j, section, side])
                middle = .5*(data['target'][i, section]+data['target'][j, section])
                # 只有正反向阻力对称时，中点投影才等于弹簧力；不把它写成实测推力。
                projected = np.dot(basis, middle)/np.dot(basis, basis)
                transverse = middle-basis*projected
                gap = .5*(data['target'][i, section]-data['target'][j, section])
                compression = .5*(data['compression'][i, side]+data['compression'][j, side])
                force.append(projected); orthogonal.append(transverse); halfgap.append(gap)
                separation.append(np.rad2deg(np.max(abs(q[i]-q[j]))))
                rows.append([dataset_index, side, i, j, compression, projected, *transverse, *gap])
            entry = dict(dataset=data['name'], side=['lf', 'rf'][side], pairs=len(unique),
                         positive_samples=len(positive), negative_samples=len(negative))
            if unique:
                entry.update(position_separation_max_deg=float(max(separation)),
                             conditional_midpoint_force_percentiles_n=np.percentile(force, [5, 50, 95]).tolist(),
                             non_spring_midpoint_rms_nm=np.sqrt(np.mean(np.asarray(orthogonal)**2, axis=0)).tolist(),
                             direction_halfgap_rms_nm=np.sqrt(np.mean(np.asarray(halfgap)**2, axis=0)).tolist())
            summaries.append(entry)
    np.savez_compressed(args.output/'pairs.npz', rows=np.asarray(rows),
                        columns=np.array(['dataset_index', 'side', 'positive_index', 'negative_index', 'compression_m',
                                          'conditional_force_n', 'transverse_front_nm', 'transverse_rear_nm', 'gap_front_nm', 'gap_rear_nm']))
    report = dict(scope='Measured-pose inverse-load diagnostic only; no GPU replay acceptance', environment_steps=0,
                  pose_tolerance_each_axis_deg=.5, minimum_velocity_opposition=.9, speed_ratio_range=[.5, 2.],
                  summaries=summaries, sources=[dict(name=d['name'], inverse_source=d['source'], recording_sha256=d['stream_sha256'],
                                                   inverse_sha256=hashlib.sha256((Path(d['source'])/'inverse-loads.npz').read_bytes()).hexdigest()) for d in datasets],
                  limitations=['Midpoint spring estimate assumes symmetric direction-dependent resistance, approximately matched speeds, nominal mass and the existing rigid-body model.',
                               'Nearby configurations are not identical; sparse pairs do not identify a spring curve.',
                               'Drive request torque is not independent shaft-torque measurement.'])
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(summaries, indent=2))


def compare_leg_extension_support():
    """Audit an isolated extension-stop change using complete GPU replays; zero new integration."""
    import copy

    import numpy as np

    from scripts.agent.real2sim import report_leg_response_joint as report

    parser = argparse.ArgumentParser(compare_leg_extension_support.__doc__)
    parser.add_argument('--experiment', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    results = []; parameters = []; configs = []; initials = []
    for name in ('before', 'after'):
        directory = (args.experiment/('stop-only-'+name)).resolve()
        row, profile, config, plot = report.audit_run(directory, None)
        times, measured, predicted = plot; window = times <= .8
        error = predicted-measured[:, None, :]
        row['first_0_8s_rmse_deg'] = np.sqrt(np.mean(error[window]**2, axis=0)).tolist()
        row['first_0_8s_peak_deg'] = np.max(abs(error[window]), axis=0).tolist()
        row['first_0_8s_measured_span_deg'] = np.ptp(measured[window], axis=0).tolist()
        row['first_0_8s_model_span_deg'] = np.ptp(predicted[window], axis=0).tolist()
        with np.load(directory/'trials.npz') as data:
            initials.append((data['qpos'][0].copy(), data['qvel'][0].copy()))
        report.plot_run(args.output/(name+'.png'), plot)
        results.append(row); parameters.append(profile); configs.append(config)
    first, second = map(copy.deepcopy, parameters)
    changed = [first.pop('spring_extension_stop_m'), second.pop('spring_extension_stop_m')]
    report.require(first == second, 'Isolation experiment changed more than the extension-stop coordinate')
    for key in ('reference', 'recording_sha256', 'config_sha256', 'rc_inputs_sha256'):
        report.require(results[0][key] == results[1][key], 'Isolation input source differs: '+key)
    for a, b in zip(initials[0], initials[1]): report.require(np.array_equal(a, b), 'Initial states differ')
    protected = report.protected_sources(args.experiment, configs)
    completed = report.completed_gpu_reports(args.experiment)
    result = dict(scope='Isolated diagnostic geometry comparison; not an accepted spring-stroke calibration',
                  integrity_passed=True, only_parameter_changed='spring_extension_stop_m', stop_values_m=changed,
                  objective_gates_unchanged=True, full_response_thresholds_passed=all(r['response_thresholds_passed'] for r in results),
                  results=results, protected_source_checks=protected, completed_gpu_batches=completed,
                  total_completed_gpu_environment_steps=sum(x['environment_steps'] for x in completed),
                  new_environment_steps_in_this_report=0, training_model_adopted=False,
                  limitations=['Static equilibrium and initial-hold improvement do not prove full trajectory alignment',
                               'No independent measurement of the gas-spring stroke endpoint is available'])
    (args.output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(integrity_passed=True, full_response_thresholds_passed=result['full_response_thresholds_passed'],
        first_0_8s_rmse_deg=[r['first_0_8s_rmse_deg'] for r in results]), indent=2))


def compare_leg_loop_replays():
    """Compare saved leg-loop GPU diagnostics; no integration or hardware access."""
    import xml.etree.ElementTree as ET

    import numpy as np
    import mujoco

    parser = argparse.ArgumentParser(compare_leg_loop_replays.__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = [args.baseline, *args.candidate]
    reports = [json.loads((p / 'report.json').read_text()) for p in paths]
    states = [np.load(p / 'replay.npz') for p in paths]
    residuals = [np.load(p / 'constraint-residuals.npz') for p in paths]
    baseline_xml = ET.parse(paths[0] / 'fixed-base-model.xml').getroot()
    baseline = reports[0]
    changes = []
    for path, report, state in zip(paths, reports, states):
        if report.get('spring_model','constant_150N')!=baseline.get('spring_model','constant_150N'):
            raise ValueError(f'{path}: different spring model; this comparison isolates loop constraints')
        for key in ('stream_sha256', 'source_model_sha256', 'config_sha256',
                    'dt_s', 'duration_s', 'physics_backend', 'worlds', 'steps_per_world',
                    'extended_joint_limits_rad', 'disabled_joint_limits'):
            if report[key] != baseline[key]:
                raise ValueError(f'{path}: different {key}')
        for key in ('time_s', 'real_geometry', 'real_motor_state'):
            if not np.array_equal(state[key], states[0][key]):
                raise ValueError(f'{path}: different input {key}')
        for key in ('qpos', 'qvel'):
            if not np.array_equal(state[key][0], states[0][key][0]):
                raise ValueError(f'{path}: different initial {key}')
        # 反馈分支力矩随模拟状态变化；只有直接力矩分支必须逐拍相同。
        if not np.array_equal(state['submitted_model_torque'][:, 0],
                              states[0]['submitted_model_torque'][:, 0]):
            raise ValueError(f'{path}: different replayed torque')
        xml = ET.parse(path / 'fixed-base-model.xml').getroot()
        delta = {}
        option = xml.find('option')
        old_option = baseline_xml.find('option')
        if option is not None and old_option is None:
            if set(option.attrib) != {'iterations', 'tolerance', 'ls_iterations', 'ls_tolerance'}:
                raise ValueError('Unexpected solver option changes')
            delta['solver_options'] = dict(option.attrib)
            xml.remove(option)
        for connection in xml.find('equality').findall('connect'):
            old = baseline_xml.find(f"equality/connect[@name='{connection.get('name')}']")
            for key in ('solref', 'solimp'):
                if connection.get(key) != old.get(key):
                    delta[f"{connection.get('name')}.{key}"] = connection.get(key)
                    connection.set(key, old.get(key))
        if ET.tostring(xml) != ET.tostring(baseline_xml):
            raise ValueError(f'{path}: changes beyond solver/loop compliance')
        changes.append(delta)
    summary = {}
    for path, report in zip(paths, reports):
        summary[path.name] = {}
        for name, metrics in report['metrics'].items():
            summary[path.name][name] = dict(
                leg_length_rmse_mm=(np.asarray(metrics['encoder_solved_leg_length_rmse_m']) * 1000).tolist(),
                motor_angle_rmse_deg=np.degrees(metrics['motor_position_rmse_rad']).tolist(),
                max_pin_residual_mm=(np.asarray(metrics['max_loop_pin_residual_m']) * 1000).tolist(),
                max_spring_residual_mm=(np.asarray(metrics['max_spring_loop_residual_m']) * 1000).tolist(),
                solver_iterations=metrics.get('solver_iterations'))
    result = dict(metrics=summary, verified_same_inputs_and_initial_states=True,
                  model_attribute_changes=changes,
                  new_gpu_environment_steps=sum(r['new_environment_steps'] for r in reports),
                  postprocess_environment_steps=0, network_forwards=0, optimizer_updates=0)
    result['solver_only_state_arrays_identical'] = {
        path.name: all(np.array_equal(state[key], states[0][key]) for key in
                       ('qpos', 'qvel', 'submitted_model_torque'))
        for path, report, state in zip(paths, reports, states)
        if report.get('constraint_check') == 'solver'}
    # 仅计算锚点位置，核对约束连接点；不推进物理步。
    model = mujoco.MjModel.from_xml_path(str(paths[0] / 'fixed-base-model.xml'))
    pose = mujoco.MjData(model)
    pose.qpos[:] = states[0]['qpos'][0, 0]
    mujoco.mj_kinematics(model, pose)
    result['initial_equality_anchor_gap_m'] = {}
    for index in range(model.neq):
        first, second = model.eq_obj1id[index], model.eq_obj2id[index]
        if model.eq_objtype[index] == mujoco.mjtObj.mjOBJ_BODY:
            one = pose.xpos[first] + pose.xmat[first].reshape(3, 3) @ model.eq_data[index, :3]
            two = pose.xpos[second] + pose.xmat[second].reshape(3, 3) @ model.eq_data[index, 3:6]
        elif model.eq_objtype[index] == mujoco.mjtObj.mjOBJ_SITE:
            one, two = pose.site_xpos[first], pose.site_xpos[second]
        else:
            raise ValueError('Unexpected loop anchor object type')
        result['initial_equality_anchor_gap_m'][model.equality(index).name] = float(np.linalg.norm(one - two))
    root = Path(__file__).resolve().parents[3]
    sources = [Path(__file__).resolve(), root / 'scripts/agent/real2sim/replay_leg_test_gpu.py',
               root / 'sim2sim/real2sim_huananhu.py', root / 'sim2sim/wheel_response.py',
               root / 'deployment/H7_RL_ros/imcalib/config/machine_config.c',
               Path(baseline['source_model'])]
    result['source_sha256'] = {}
    for source in sources:
        relative = source.relative_to(root)
        result['source_sha256'][str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
        destination = args.output / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    if result['source_sha256'][str(sources[-1].relative_to(root))] != baseline['source_model_sha256']:
        raise ValueError('Source model changed since replay')
    if result['source_sha256']['deployment/H7_RL_ros/imcalib/config/machine_config.c'] != baseline['config_sha256']:
        raise ValueError('Source mapping changed since replay')
    (args.output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for branch, ax in enumerate(axes):
        for report, residual in zip(reports, residuals):
            label = report.get('constraint_check') or 'baseline'
            ax.plot(residual['time_s'], np.max(residual['pin_residual_m'][:, branch], axis=1) * 1000,
                    label=label)
        ax.set_ylabel(('Torque replay' if branch == 0 else 'Target feedback') + '\npin gap (mm)')
        ax.grid(alpha=.3)
        ax.legend()
    axes[-1].set_xlabel('Time from replay start (s)')
    fig.tight_layout()
    fig.savefig(args.output / 'loop-residual-comparison.png', dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))


def diagnose_leg_solver_repeatability():
    """Isolate numerical solver paths with identical copied leg trajectories on GPU."""
    import copy

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit
    from scripts.agent.real2sim import report_leg_loop_failure as loops


    def compare(directory, count):
        report = json.loads((directory/'report.json').read_text()); model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
        mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
        with np.load(directory/'trials.npz') as data: q = data['qpos'].copy(); v = data['qvel'].copy(); times = data['time_s'].copy()
        assert np.array_equal(q[0], np.broadcast_to(q[0, 0], q[0].shape))
        assert np.array_equal(v[0], np.broadcast_to(v[0, 0], v[0].shape))
        differences = []; max_gap = 0.; max_excess = 0.; branch_stable = True
        for branch in (0, 1):
            states = q[:, branch*count:(branch+1)*count, :][:, :, mq]
            differences.append(np.max(abs(np.degrees(states-states[:, :1])), axis=(0, 1)).tolist())
            # 全部复制量比较；代表轨迹另核销点和已标定限位，不能用软化闭链掩盖分叉。
            representative = q[:, branch*count]
            gaps = loops.all_gaps(model, representative)
            physical = loops.audit.metrics(model, times, representative, representative)[0]
            max_gap = max(max_gap, float(gaps.max()*1000))
            max_excess = max(max_excess, physical['max_limit_excess_deg'])
            branch_stable &= physical['first_triangle_area_sign_change_s'] == [None, None]
        return dict(max_identical_clone_difference_deg=differences, max_six_pin_gap_mm=max_gap,
                    max_limit_excess_deg=max_excess, original_branch_preserved=branch_stable,
                    copied_trajectory_consistent=bool(np.max(differences)<.01),
                    constraints_passed=bool(max_gap<.1 and max_excess<.1 and branch_stable),
                    gpu_environment_steps=report['new_gpu_environment_steps'])


    def main():
        parser = argparse.ArgumentParser(diagnose_leg_solver_repeatability.__doc__); parser.add_argument('--experiment', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--profiles', nargs='+', choices=['incremental', 'rebuild', 'cg', 'fixed', 'ordered', 'split'], default=['rebuild', 'cg'])
        parser.add_argument('--session', choices=list(fit.REFERENCES), default='original')
        parser.add_argument('--copies', type=int, default=24)
        parser.add_argument('--friction-model', choices=['speed_weakening', 'constant_static', 'constant_kinetic'], default='speed_weakening')
        parser.add_argument('--regularizations', nargs='+', choices=['original', 'friction', 'loop', 'both'], default=['original'])
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False); fit.wp.init()
        profile = json.loads((args.experiment/'selected-parameters.json').read_text()); inputs = fit.input_data(args.session)
        profile = copy.deepcopy(profile)
        if args.friction_model != 'speed_weakening':
            capacity = profile['friction_nm'] if args.friction_model == 'constant_static' else (
                (np.asarray(profile['motor_dynamic_positive_nm'])+profile['motor_dynamic_negative_nm'])/2).tolist()
            profile['friction_nm'] = list(capacity)
            profile['motor_dynamic_positive_nm'] = list(capacity); profile['motor_dynamic_negative_nm'] = list(capacity)
        fit.search.write_json(args.output/'parameters.json', profile)
        results = {}; total = 0
        for solver in args.profiles:
            for regularization in args.regularizations:
                label = solver if regularization == 'original' else solver+'-'+regularization
                directory = args.output/label
                fit.run([profile]*args.copies, inputs, directory, solver_profile=solver, regularization=regularization)
                results[label] = compare(directory, args.copies); total += results[label]['gpu_environment_steps']
                fit.search.write_json(args.output/'progress.json', results)
                print(json.dumps(dict(solver=label, **results[label])), flush=True)
        fit.search.write_json(args.output/'report.json', dict(results=results, new_gpu_environment_steps=total,
            physical_parameters_changed=args.friction_model!='speed_weakening',
            geometry_mass_mapping_or_limits_changed=False, friction_parameters_changed=args.friction_model!='speed_weakening',
            friction_model=args.friction_model, future_measured_position_feedback=False,
            protected_sources=fit.audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'), [])))
        shutil.copy2(__file__, args.output/'diagnose_leg_solver_repeatability.py')

    main()
