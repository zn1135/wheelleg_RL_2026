"""real2sim / leg reports. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def report_leg_length_response():
    """Recompute length errors and firmware geometry agreement, with zero dynamics steps."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_length_response as length_fit
    from scripts.agent.real2sim import fit_leg_repaired_loop as fit

    parser = argparse.ArgumentParser(report_leg_length_response.__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent = json.loads((args.experiment/'report.json').read_text())
    results = {}; before = {}; geometry_error = {}; parity = {}
    for name in fit.REFERENCES:
        inputs = fit.input_data(name); directory = args.experiment/('final-'+name)
        rows, trace = length_fit.metrics(directory, inputs)
        assert rows[0] == parent['length_results'][name]
        with np.load(directory/'leg-length.npz') as saved:
            for key, value in trace.items(): fit.audit.close(saved[key], value, 'Saved length '+key, 0.)
        g = inputs['saved']['real_geometry']; raw = inputs['saved']['real_motor_state']
        measured_angles = np.column_stack([np.interp(g[:, 0], raw[:, 0], raw[:, j+1]) for j in range(4)])
        geometry_error[name] = (abs(length_fit.lengths(measured_angles)-g[:, 2:4]).max(0)*1000).tolist()
        assert max(geometry_error[name]) < .01
        model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
        mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
        with np.load(directory/'physics.npz') as saved:
            time = np.r_[saved['time_s'], trace['time_s'][-1]]
            q = np.concatenate((saved['qpos'][:, :, mq], saved['final_qpos'][:, mq][None]))
        angles = q*inputs['sign'][:4]+inputs['zero']
        absolute = time+inputs['report']['window_start_board_s']
        measured_angles = np.column_stack([np.interp(absolute, raw[:, 0], raw[:, j+1]) for j in range(4)])
        error = (length_fit.lengths(angles)-length_fit.lengths(measured_angles)[:, None])*1000
        results[name] = {}
        for index, branch in enumerate(('recorded_torque', 'recorded_target')):
            e = error[:, index]
            results[name][branch] = dict(rmse_mm=np.sqrt(np.mean(e*e, axis=0)).tolist(),
                peak_mm=abs(e).max(0).tolist(), terminal_mm=abs(e[-1]).tolist())
        before[name] = parent['previous_angle_fit_length_results'][name]
        if name in ('original', 'wide'):
            batches = sorted(args.experiment.glob('generation-*/'+name))
            batches += [Path(p).parent for p in parent['source_pool_report_hashes'] if Path(p).parent.name == name]
            parity[name] = []
            for side in (0, 1):
                def matches_side(profile):
                    for key, wanted in parent['selected_parameters'].items():
                        section = slice(side, side+1) if len(wanted) == 2 else slice(2*side, 2*side+2)
                        if not np.allclose(profile[key][section], wanted[section], rtol=0., atol=1e-10): return False
                    return True
                for batch in batches:
                    batch_report = json.loads((batch/'report.json').read_text())
                    matches = [i for i, r in enumerate(batch_report['results']) if matches_side(r['parameters'])]
                    if not matches: continue
                    index = matches[0]; count = len(batch_report['results']); joints = mq[2*side:2*side+2]
                    with np.load(batch/'trials.npz') as a, np.load(directory/'trials.npz') as b:
                        stride = int(round(batch_report['saved_dt_s']/.001))
                        assert np.allclose(a['time_s'], b['time_s'][::stride], atol=1e-12)
                        difference = np.degrees(a['qpos'][:, [index, count+index]][:, :, joints]-b['qpos'][::stride, :, :][:, :, joints])
                    parity[name].append(dict(side=side, source=str(batch), max_joint_difference_deg=float(abs(difference).max()),
                                             positions_bitwise_identical=bool(np.all(difference == 0))))
                    break
            assert len(parity[name]) == 2
    def combined(data, names):
        return float(np.sqrt(np.mean([v*v for n in names for v in data[n]['recorded_torque']['rmse_mm']])))
    result = dict(integrity_passed=True, new_physics_steps=0, source_report_sha256=fit.audit.digest(args.experiment/'report.json'),
        length_definition='H7 five-bar motor-angle geometry; same formula for measured and simulated angles',
        actual_board_geometry_max_difference_mm=geometry_error, full_physics_sample_dt_s=.0002,
        full_physics_sample_results=results, previous_1ms_results=before,
        combined_fit_rms_mm=combined(results, ['original', 'wide']),
        previous_fit_rms_mm=combined(before, ['original', 'wide']),
        combined_regression_rms_mm=combined(results, ['slow', 'fast']),
        previous_regression_rms_mm=combined(before, ['slow', 'fast']),
        selection_batch_vs_single_motor_parity=parity,
        shared_model_modified=False, hardware_access=False, accepted_as_full_joint_identification=False)
    fit.search.write_json(args.output/'verification.json', result)
    print(json.dumps(result), flush=True)


def report_leg_no_spring():
    """Independent archive, mass and input checks for equal-torque GPU diagnostics; zero integration."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import diagnose_leg_no_spring_gpu as run
    from scripts.agent.real2sim import report_leg_response_joint as joint_report


    def require(condition, message):
        if not condition: raise ValueError(message)

    parser = argparse.ArgumentParser(report_leg_no_spring.__doc__); parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    report = json.loads((args.experiment/'report.json').read_text()); args.output.mkdir(parents=True, exist_ok=False)
    source = Path(report['source_model']); require(run.sha(source) == report['source_model_sha256'], 'Source XML changed')
    source_model = mujoco.MjModel.from_xml_path(str(source)); results = []; plotted = {}
    for variant in report['variants']:
        directory = args.experiment/variant['name']
        require(run.sha(directory/'model.xml') == variant['model_xml_sha256'], 'Diagnostic template changed')
        model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
        model.geom_contype[:] = model.geom_conaffinity[:] = 0
        if not variant['nominal_passive_resistance']: model.dof_frictionloss[:] = 0.; model.dof_damping[:] = 0.
        if not variant['gravity']: model.opt.gravity[:] = 0.
        for side in ('left', 'right'):
            if not variant['spring_assembly_removed']: model.dof_damping[model.joint(side+'_spring2_joint').dofadr[0]] = 0.
        for body in range(1, model.nbody):
            original = source_model.body(model.body(body).name).id
            for field in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat'):
                require(np.allclose(getattr(model, field)[body], getattr(source_model, field)[original], rtol=1e-12, atol=1e-12),
                        'Body inertial property changed: '+model.body(body).name+'/'+field)
        for name in run.NAMES:
            actual = model.joint(name); original = source_model.joint(name)
            require(np.array_equal(model.jnt_axis[actual.id], source_model.jnt_axis[original.id])
                    and np.array_equal(model.qpos0[actual.qposadr], source_model.qpos0[original.qposadr]), 'Motor axis or zero changed')
            require(np.array_equal(model.dof_armature[actual.dofadr], source_model.dof_armature[original.dofadr]), 'Motor armature changed')
        motors = [model.actuator(n+'_motor').id for n in run.NAMES]
        spring = [i for i in range(model.nu) if 'gas_spring' in model.actuator(i).name]
        if spring:
            require(np.all(model.actuator_gaintype[spring] == mujoco.mjtGain.mjGAIN_FIXED)
                    and np.all(model.actuator_biastype[spring] == mujoco.mjtBias.mjBIAS_NONE)
                    and np.all(model.actuator_dyntype[spring] == mujoco.mjtDyn.mjDYN_NONE), 'Gas actuator has an unaccounted force source')
        data = mujoco.MjData(model); maximum_kkt_error = 0.; minimum_mass_eigenvalue = np.inf
        with np.load(directory/'trajectories.npz') as saved:
            q = saved['qpos']; v = saved['qvel']; labels = saved['labels'].tolist(); controls = saved['controls']
            require(np.isfinite(q).all() and np.isfinite(v).all() and not np.any(v[0]), 'Invalid initial state')
            require(not spring or not np.any(controls[:, spring]), 'Gas force was not turned off')
            require(q.shape[:2] == (121, 18) and variant['new_environment_steps'] == 2160, 'Incomplete finite pulse run')
            for i, (pose, pattern) in enumerate(labels):
                require(np.array_equal(controls[i, motors], run.PATTERNS[pattern]), 'Equal-torque pulse changed')
                require(np.max(abs(saved['initial_qfrc_actuator'][i, saved['motor_v_indices']]-controls[i, motors])) < 1e-5,
                        'Applied initial motor torques differ')
                zero = labels.index([pose, 'zero']); baseline = q[40, zero, saved['motor_q_indices']]-q[0, zero, saved['motor_q_indices']]
                delta = np.degrees((q[40, i, saved['motor_q_indices']]-q[0, i, saved['motor_q_indices']]-baseline)*run.SIGN)
                row = next(r for r in variant['measurements'] if r['pose'] == pose and r['pattern'] == pattern)
                require(np.allclose(delta, row['net_40ms_motor_displacement_deg'], atol=1e-6), 'Reported pulse angles differ')
            for analytic in variant['analytics']:
                zero = labels.index([analytic['pose'], 'zero']); data.qpos[:] = q[0, zero]; data.qvel[:] = 0.
                mujoco.mj_forward(model, data)
                mass = np.empty((model.nv, model.nv)); mujoco.mj_fullM(model, data, mass)
                minimum_mass_eigenvalue = min(minimum_mass_eigenvalue, float(np.linalg.eigvalsh(mass).min()))
                equality = data.efc_type[:data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
                jac = data.efc_J.reshape(data.nefc, model.nv)[equality]
                rank = int(np.linalg.matrix_rank(jac, tol=1e-8)) if len(jac) else 0
                require(rank == analytic['equality_rank'] and model.nv-rank == analytic['independent_dofs'], 'Closed-loop mobility differs')
                torque = np.zeros(model.nv); torque[saved['motor_v_indices']] = run.PATTERNS['retract']
                free = np.linalg.solve(mass, torque)
                # 用完整约束方程解加速度，独立于采集程序的降维惯量计算。
                if len(jac):
                    inv_jt = np.linalg.solve(mass, jac.T)
                    multiplier = np.linalg.lstsq(jac@inv_jt, jac@free, rcond=1e-10)[0]
                    constrained = free-inv_jt@multiplier
                else: constrained = free
                difference = float(np.max(abs(constrained[saved['motor_v_indices']]-analytic['analytic_retract_acceleration_rad_s2'])))
                maximum_kkt_error = max(maximum_kkt_error, difference)
                require(difference < .001, 'Independent constrained-inertia calculation differs')
            require(minimum_mass_eigenvalue > 0., 'Nonpositive mechanism inertia')
            middle = labels.index(['middle', 'retract']); zero = labels.index(['middle', 'zero'])
            require(not saved['joint_limit_touched'][:41, middle].any() and not saved['joint_limit_touched'][:41, zero].any(),
                    'Middle-pose comparison touched a joint limit')
            delta = np.degrees(((q[:41, middle]-q[0, middle])-(q[:41, zero]-q[0, zero]))[:, saved['motor_q_indices']]*run.SIGN)
            plotted[variant['name']] = dict(time_ms=saved['time_s'][:41]*1000, delta_deg=delta,
                pin_error_mm=float(saved['closure_error_m'][:41, middle].max()*1000))
            results.append(dict(variant=variant['name'], gas_force_disabled=True, source_body_inertia_preserved=True,
                source_motor_axes_zeros_armatures_preserved=True, independent_kkt_max_error_rad_s2=maximum_kkt_error,
                minimum_mass_eigenvalue=minimum_mass_eigenvalue, middle_retract_40ms_delta_deg=delta[-1].tolist(),
                front_to_rear_absolute_angle_ratio=float(abs(delta[-1, 0]/delta[-1, 1])),
                middle_retract_first40ms_max_pin_error_mm=plotted[variant['name']]['pin_error_mm']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    names = [('closed_stiff_ideal', 'Closed loop, stiff constraints'), ('closed_soft_ideal', 'Closed loop, source constraints'),
             ('spring_assembly_removed', 'Closed loop, entire spring assembly removed'), ('open_ideal', 'Artificial open-loop mechanism')]
    for axis, (name, title) in zip(axes.flat, names):
        d = plotted[name]; axis.plot(d['time_ms'], abs(d['delta_deg'][:, 0]), label='Front motor')
        axis.plot(d['time_ms'], abs(d['delta_deg'][:, 1]), label='Rear motor')
        axis.set_title(title); axis.grid(alpha=.25); axis.set_ylabel('Absolute angle change (deg)'); axis.set_xlabel('Time (ms)')
        axis.text(.04, .76, f"40 ms: {abs(d['delta_deg'][-1,0]):.2f} / {abs(d['delta_deg'][-1,1]):.2f} deg", transform=axis.transAxes)
    axes[0, 0].legend(); fig.suptitle('Gas force off; gravity and friction off; equal and opposite 2 Nm pulses')
    fig.tight_layout(); fig.savefig(args.output/'equal-torque-comparison.png', dpi=150); plt.close(fig)
    protected = joint_report.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'), [])
    result = dict(integrity_passed=True, scope=report['scope'], source_model_sha256=report['source_model_sha256'],
                  new_environment_steps_in_this_report=0, verified_gpu_environment_steps=report['new_environment_steps'],
                  results=results, protected_source_checks=protected, response_fit_accepted=False,
                  conclusions=['Gas force off does not make the source model respond with equal motor angles',
                               'Closed-loop mobility is four leg motor plus two wheel coordinates; no motor is geometrically locked',
                               'Opening constraints increases the angle imbalance; spring assembly removal makes only a small difference',
                               'Source soft constraints deform more than the stiff diagnostic; inertia imbalance remains in the stiff mechanism'],
                  limitations=['A mathematically consistent loop does not independently prove that the CAD model matches hardware',
                               'Inertia preservation checks are not a measurement of the real robot masses or centers of mass'])
    (args.output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(integrity_passed=True, results=results, physical_steps_in_report=0), indent=2))


def report_leg_pose_response():
    """Audit length/tilt and wheel-position errors from saved 0.2ms GPU states; no integration."""
    import csv

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_length_response as pose_fit
    from scripts.agent.real2sim import fit_leg_repaired_loop as fit


    def summarize(real, simulated):
        rl, rt, rp = pose_fit.leg_pose(real)
        sl, st, sp = pose_fit.leg_pose(simulated)
        length = (sl-rl[:, None])*1000
        tilt = np.degrees(np.arctan2(np.sin(st-rt[:, None]), np.cos(st-rt[:, None])))
        endpoint = np.linalg.norm(sp-rp[:, None], axis=-1)*1000
        rows = {}
        for index, branch in enumerate(('recorded_torque', 'recorded_target')):
            rows[branch] = {}
            for prefix, values, unit in [('length', length, 'mm'), ('tilt', tilt, 'deg'), ('endpoint', endpoint, 'mm')]:
                e = values[:, index]
                rows[branch].update({prefix+'_rmse_'+unit:np.sqrt(np.mean(e*e, axis=0)).tolist(),
                    prefix+'_peak_'+unit:abs(e).max(0).tolist(), prefix+'_terminal_'+unit:abs(e[-1]).tolist()})
        return rows


    def board_geometry(inputs):
        session = Path(inputs['report']['session']); decoded = session.with_name(session.name+'-output')
        report = json.loads((decoded/'report.json').read_text())
        assert report['stream_sha256'] == inputs['report']['stream_sha256']
        start = inputs['report']['window_start_board_s']; end = start+inputs['report']['duration_s']
        states = {}; feedback = {}; requests = {}; angles = []; geometry = []; counter = 0; missing_feedback = 0
        with (decoded/'outputs.csv').open() as handle:
            for row in csv.DictReader(handle):
                time = int(row['begin_ns'])/1e9
                if not start-.1 <= time <= end+.1: continue
                if row['kind'] == 'leg_state':
                    states[int(row['id'])] = [float(row[f'leg_{j}_position_rad']) for j in range(4)]
                    fields = [row[f'leg_{j}_feedback_torque_nm'] for j in range(4)]
                    if all(fields): feedback[int(row['id'])] = [float(value) for value in fields]
                    else: missing_feedback += 1
                elif row['kind'] == 'control':
                    requests[int(row['id'])] = [float(row[f'request_{j}_firmware_nm']) for j in range(4)]
                elif row['kind'] == 'leg_geometry' and int(row['id']) in states:
                    counter += 1
                    if counter % 10: continue
                    angles.append(states[int(row['id'])])
                    geometry.append([float(row[key]) for key in ['left_leg_length_m', 'right_leg_length_m',
                                                                'left_leg_angle_rad', 'right_leg_angle_rad']])
        assert len(angles) > 10
        length, tilt, _ = pose_fit.leg_pose(np.asarray(angles)); geometry = np.asarray(geometry)
        tilt_error = np.degrees(np.arctan2(np.sin(tilt-geometry[:, 2:]), np.cos(tilt-geometry[:, 2:])))
        length_error = abs(length-geometry[:, :2])*1000
        assert length_error.max() < .01 and abs(tilt_error).max() < .01
        paired = sorted(set(feedback)&set(requests))
        torque = dict(paired_count=0, missing_feedback_records=missing_feedback,
                      scope='The complete-output CSV fields are unfilled; this check cannot compare request and feedback torque')
        if paired:
            requested = np.asarray([requests[k] for k in paired]); returned = np.asarray([feedback[k] for k in paired])
            torque = dict(paired_count=len(paired), missing_feedback_records=missing_feedback,
                request_rms_nm=np.sqrt(np.mean(requested**2, axis=0)).tolist(),
                feedback_rms_nm=np.sqrt(np.mean(returned**2, axis=0)).tolist(),
                difference_rms_nm=np.sqrt(np.mean((returned-requested)**2, axis=0)).tolist(),
                difference_mean_nm=np.mean(returned-requested, axis=0).tolist(),
                scope='Same frame-id firmware fields; feedback may be delayed/estimated and is not an independently calibrated load sensor')
        return dict(sample_count=len(angles), length_max_error_mm=length_error.max(0).tolist(),
            tilt_max_error_deg=abs(tilt_error).max(0).tolist(), decoded_report_sha256=fit.audit.digest(decoded/'report.json'),
            request_vs_motor_feedback=torque,
            decoded_csv_sha256=fit.audit.digest(decoded/'outputs.csv'))


    def mirror_torque(inputs):
        """Use the existing 100Hz mirror when the 1kHz output CSV lacks torque feedback."""
        mirror = fit.prior.replay.mirror; parser = mirror.FrameParser(); requests = []; feedback = []
        start = inputs['report']['window_start_board_s']; end = start+inputs['report']['duration_s']
        for event in mirror.iter_session_events(Path(inputs['report']['session'])):
            if event['type'] != 'data': continue
            for frame in parser.feed(bytes.fromhex(event['data_hex'])):
                time = mirror.read_u32(frame[8:10])/1000
                if not start <= time <= end: continue
                row = mirror.telemetry_row(frame)
                a = [row.get(f'gated_torque_{name}_firmware_nm') for name in mirror.MOTORS[:4]]
                b = [row.get(f'feedback_torque_{name}_firmware_nm') for name in mirror.MOTORS[:4]]
                if any(value is None for value in a+b): continue
                requests.append(a); feedback.append(b)
        if not requests: return dict(valid_samples=0, scope='No jointly valid request/feedback mirror samples')
        a = np.asarray(requests); b = np.asarray(feedback)
        return dict(valid_samples=len(a), request_rms_nm=np.sqrt(np.mean(a*a, axis=0)).tolist(),
            feedback_rms_nm=np.sqrt(np.mean(b*b, axis=0)).tolist(),
            difference_rms_nm=np.sqrt(np.mean((b-a)**2, axis=0)).tolist(),
            difference_mean_nm=np.mean(b-a, axis=0).tolist(),
            scope='100Hz latest output and motor-reported torque; source validity/age gated by the production decoder, timing/torque calibration not independently identified')


    def main():
        parser = argparse.ArgumentParser(report_leg_pose_response.__doc__)
        parser.add_argument('--experiment', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--sessions', nargs='+', choices=tuple(fit.REFERENCES))
        args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
        parent = json.loads((args.experiment/'report.json').read_text()); results = {}; baselines = {}; board = {}
        for name in fit.REFERENCES:
            if args.sessions and name not in args.sessions: continue
            inputs = fit.input_data(name); directory = args.experiment/('final-'+name)
            rows, trace = pose_fit.pose_metrics(directory, inputs)
            assert rows[0] == parent['pose_results'][name]
            with np.load(directory/'leg-length.npz') as saved:
                for key, value in trace.items(): fit.audit.close(saved[key], value, 'Saved pose '+key, 0.)
            board[name] = board_geometry(inputs)
            model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
            mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
            raw = inputs['saved']['real_motor_state']
            with np.load(directory/'physics.npz') as saved:
                time = np.r_[saved['time_s'], trace['time_s'][-1]]
                q = np.concatenate((saved['qpos'][:, :, mq], saved['final_qpos'][:, mq][None]))
            absolute = time+inputs['report']['window_start_board_s']
            real = np.column_stack([np.interp(absolute, raw[:, 0], raw[:, j+1]) for j in range(4)])
            results[name] = summarize(real, q*inputs['sign'][:4]+inputs['zero'])
            baselines[name] = {}
            for key, root in [('previous_length', 'artifacts/real2sim/h7-leg-length-fit-20261104-02-sidewise'),
                              ('previous_joint', 'artifacts/real2sim/h7-ordered-refit-20261104-02-best')]:
                rows, _ = pose_fit.pose_metrics(Path(root)/('final-'+name), inputs)
                baselines[name][key] = rows[0]
        def combined(names, key):
            values = [x*x for n in names if n in results for x in results[n]['recorded_torque'][key]]
            return float(np.sqrt(np.mean(values))) if values else None
        summary = dict(integrity_passed=True, source_report_sha256=fit.audit.digest(args.experiment/'report.json'),
            new_physics_steps=0, full_physics_sample_dt_s=.0002, results=results, baseline_1ms_results=baselines,
            board_geometry_checks=board,
            audited_sessions=list(results), all_four_recordings_audited=len(results)==len(fit.REFERENCES),
            combined_fit_length_rms_mm=combined(['original', 'wide'], 'length_rmse_mm'),
            combined_fit_tilt_rms_deg=combined(['original', 'wide'], 'tilt_rmse_deg'),
            combined_fit_endpoint_rms_mm=combined(['original', 'wide'], 'endpoint_rmse_mm'),
            shared_model_modified=False, hardware_access=False, physical_parameter_identification_unique=False)
        fit.search.write_json(args.output/'verification.json', summary)
        print(json.dumps(summary), flush=True)

    main()


def report_leg_repaired_fit():
    """Audit all 0.2ms saved states/forces of a repaired-loop fit, without any dynamics steps."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit
    from scripts.agent.real2sim import report_leg_response_joint as audit
    from scripts.agent.real2sim import report_leg_loop_failure as loops

    parser = argparse.ArgumentParser(report_leg_repaired_fit.__doc__); parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sessions', nargs='+', choices=tuple(fit.REFERENCES),
                        help='Audit selected recordings; coverage is explicitly included in the report')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent = json.loads((args.experiment/'report.json').read_text()); rows = {}; all_pass = True; solver_settings={}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name in fit.REFERENCES:
        if args.sessions and name not in args.sessions: continue
        directory = args.experiment/('final-'+name); result = json.loads((directory/'report.json').read_text())
        profile = result['results'][0]['parameters']; assert profile == parent['selected_parameters']
        assert len(result['results']) == 1 and result['physics_backend'] == 'mujoco_warp_gpu'
        for path, value in result['input_sha256'].items(): assert audit.digest(Path(path)) == value
        assert audit.digest(Path(result['rc_path'])) == result['rc_sha256']
        assert audit.digest(directory/'model.xml') == result['model_sha256']
        inputs = fit.input_data(name); model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
        solver_settings[name]=dict(profile=result.get('solver_profile','incremental'),iterations=model.opt.iterations,
            tolerance=model.opt.tolerance,solver_type=int(model.opt.solver),cone_type=int(model.opt.cone))
        source = mujoco.MjModel.from_xml_string(ET.tostring(fit.canonical_xml(inputs), encoding='unicode'))
        fields = ['body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
                  'jnt_axis', 'jnt_pos', 'jnt_range', 'jnt_limited', 'eq_data', 'qpos0', 'site_pos', 'dof_armature']
        assert all(np.array_equal(getattr(model, f), getattr(source, f)) for f in fields), 'Physical arrays differ from canonical shared model; legacy inertia is prohibited'
        assert model.opt.timestep == .0002
        assert np.all(model.eq_solref[:, 0] == .0004)
        assert np.all(model.jnt_solref[model.jnt_limited.astype(bool), 0] == .0004)
        mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
        mv = [model.joint(n).dofadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
        sq = [model.joint(s+'_spring2_joint').qposadr[0] for s in ('left', 'right')]
        sv = [model.joint(s+'_spring2_joint').dofadr[0] for s in ('left', 'right')]
        aid = [model.actuator(n+'_motor').id for n in fit.prior.replay.mirror.MOTORS]
        sid = [model.actuator(s+'_gas_spring_motor').id for s in ('left', 'right')]
        saved = np.load(directory/'physics.npz'); q = saved['qpos']; v = saved['qvel']; ctrl = saved['ctrl']
        capacity = saved['friction_capacity']; times = saved['time_s']
        assert q.shape[1:] == (2, model.nq) and np.isfinite(q).all() and np.isfinite(v).all()
        assert np.isfinite(ctrl).all() and np.isfinite(capacity).all() and capacity.min()>=0.
        assert np.max(abs(ctrl[:, :, aid[:4]]))<=40.000001
        commands = inputs['saved']['submitted_model_torque'][:, 0]
        assert len(q) == len(commands)*5 and result['new_gpu_environment_steps'] == len(q)*2
        audit.close(q[0], np.broadcast_to(inputs['saved']['qpos'][0, 0], q[0].shape), 'Initial pose', 1e-7)
        audit.close(v[0], np.broadcast_to(inputs['saved']['qvel'][0, 0], v[0].shape), 'Initial velocity', 1e-7)
        audit.close(ctrl[:, 0, aid], np.repeat(commands, 5, axis=0), 'Recorded motor torque', 1e-6)
        spring = audit.spring_force(q[:, :, sq], v[:, :, sv], profile)
        spring_error = audit.close(ctrl[:, :, sid], spring, 'Spring control every physics step', .002)
        resistance = audit.native_motor_friction(q[:, :, sq], v[:, :, mv], profile)
        friction_error = audit.close(capacity[:, :, mv], resistance, 'Motor friction capacity every physics step', 2e-5)
        audit.close(capacity[:, :, sv], np.broadcast_to(profile['spring_friction_n'], capacity[:, :, sv].shape),
                    'Slider friction capacity', 2e-5)
        recovering = np.full(1, inputs['recovering']); blocked = np.zeros(1, dtype=bool); expected = []
        for k in range(len(commands)):
            expected.append(fit.controller(q[k*5, 1:2], v[k*5, 1:2], mq, mv, inputs, k, recovering, blocked)[0])
        feedback_error = audit.close(ctrl[:, 1, aid[:4]], np.repeat(expected, 5, axis=0), 'Held feedback torque', 5e-5)
        assert not np.any(ctrl[:, 1, aid[4:]])
        qfull = np.concatenate((q, saved['final_qpos'][None])); tfull = np.r_[times, len(commands)*.001]
        raw = inputs['saved']['real_motor_state']; absolute = tfull+inputs['report']['window_start_board_s']
        real = np.column_stack([np.interp(absolute, raw[:, 0], raw[:, j+1]) for j in range(4)])
        error = np.degrees(qfull[:, :, mq]*inputs['sign'][:4]+inputs['zero']-real[:, None, :])
        branches = []
        for branch, key in enumerate(('recorded_torque', 'recorded_target')):
            physical, gaps, area, excess = loops.audit.metrics(model, tfull, qfull[:, branch], qfull[:, branch])
            all_gaps = loops.all_gaps(model, qfull[:, branch])
            assert np.allclose(all_gaps[:, :4], gaps, atol=1e-12)
            stable = bool(all_gaps.max()<.0001 and excess.max()<np.radians(.1)
                          and physical['first_triangle_area_sign_change_s'] == [None, None])
            rmse, peak, terminal = audit.metrics(error[:, branch])
            passed = bool(stable and rmse.max()<3. and peak.max()<5. and abs(terminal).max()<1. and not blocked[0])
            all_pass &= passed
            branches.append(dict(input_branch=key, rmse_deg=rmse.tolist(), peak_deg=peak.tolist(),
                terminal_deg=abs(terminal).tolist(), max_all_six_pin_gaps_mm=float(all_gaps.max()*1000),
                max_limit_excess_deg=physical['max_limit_excess_deg'],
                first_triangle_area_sign_change_s=physical['first_triangle_area_sign_change_s'],
                numerical_loop_stability_passed=stable, response_thresholds_passed=passed))
        with np.load(directory/'trials.npz') as sampled:
            audit.close(sampled['qpos'][:-1], q[::5], '1ms state archive', 0.)
            audit.close(sampled['qvel'][:-1], v[::5], '1ms velocity archive', 0.)
        for branch, key in enumerate(('recorded_torque', 'recorded_target')):
            sampled_error = error[::5, branch]
            rmse, peak, terminal = audit.metrics(sampled_error)
            for field, value in [('rmse_deg', rmse), ('peak_deg', peak), ('terminal_deg', abs(terminal))]:
                audit.close(value, result['results'][0][key][field], 'Reported '+key+' '+field, 1e-5)
        rows[name] = dict(branches=branches, submitted_control_checks=dict(spring_max_error_n=spring_error,
            motor_friction_capacity_max_error_nm=friction_error, feedback_motor_max_error_nm=feedback_error),
            profile_equal_to_frozen_selected=True)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
        stride = 50
        for j, ax in enumerate(axes.flat):
            ax.plot(tfull[::stride], np.degrees(real[::stride, j]-real[0, j]), label='Measured')
            for b, label in enumerate(('Recorded torque', 'Recorded target feedback')):
                prediction = (qfull[:, b, mq[j]]-qfull[0, b, mq[j]])*inputs['sign'][j]
                ax.plot(tfull[::stride], np.degrees(prediction[::stride]), label=label, alpha=.8)
            ax.set_title(fit.prior.replay.mirror.MOTORS[j]); ax.set_ylabel('Angle change (deg)'); ax.set_xlabel('Time (s)'); ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8); fig.suptitle(name+' - repaired loops; one frozen parameter set; response fit provisional')
        fig.tight_layout(); fig.savefig(args.output/(name+'-joint-response.png'), dpi=150); plt.close(fig)
        print(json.dumps(dict(verified_session=name, results=branches)), flush=True)
    protected = audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'), [])
    parity={}
    for value,expected in parent.get('pool_report_hashes',{}).items():
        path=Path(value);assert audit.digest(path)==expected
        pool=json.loads(path.read_text());name=path.parent.name;index=parent['selected_index'];count=len(pool['results'])
        assert pool['results'][index]['parameters']==parent['selected_parameters']
        with np.load(path.with_name('trials.npz')) as batched, np.load(args.experiment/('final-'+name)/'trials.npz') as single:
            model=mujoco.MjModel.from_xml_path(str(args.experiment/('final-'+name)/'model.xml'))
            mq=[model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
            stride=int(round(pool['saved_dt_s']/.001))
            assert np.allclose(single['time_s'][::stride],batched['time_s'],atol=1e-12)
            difference=np.degrees(single['qpos'][::stride,:,:][:,:,mq]-batched['qpos'][:,[index,count+index],:][:,:,mq])
            parity[name]=dict(max_same_grid_motor_difference_deg=abs(difference).max(0).tolist(),
                             saved_positions_bitwise_identical=bool(np.all(difference==0)))
    result = dict(integrity_passed=True, response_thresholds_passed=all_pass, sessions=rows,
                  audited_sessions=list(rows), all_four_recordings_audited=len(rows)==len(fit.REFERENCES),
                  thresholds=dict(joint_rmse_deg=3., joint_peak_deg=5., terminal_deg=1., pin_gap_mm=.1),
                  verified_gpu_environment_steps=parent.get('verified_gpu_environment_steps',parent['new_gpu_environment_steps']),
                  new_gpu_environment_steps=parent['new_gpu_environment_steps'], new_physics_steps_in_report=0,
                  protected_source_checks=protected, physical_parameter_arrays_preserved=fields,
                  single_vs_batch_same_grid=parity,solver_settings=solver_settings,
                  runtime_solver_options=dict(integrator='implicitfast', jacobian='dense', iterations=100,
                                              tolerance=1e-10, impratio=10., timestep_s=.0002),
                  shared_model_modified=False, hardware_access=False, policy_training_updates=0,
                  limitations=['All four recordings are existing development/regression data, not a new blind hardware trial.',
                               'Estimated spring/friction are effective parameters, not independently measured component values.',
                               'The XML is a template; the fitting script explicitly sets runtime solver options and per-world resistance.'])
    search_path = args.output/'verification.json'; fit.search.write_json(search_path, result)
    print(json.dumps(dict(integrity_passed=True, response_thresholds_passed=all_pass)), flush=True)


def report_leg_response_alignment():
    """Verify a response candidate, compare GPU trajectories and export a separate model."""
    import shutil
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay
    from scripts.agent.real2sim import elastic_joint_resistance as elastic

    parser=argparse.ArgumentParser(report_leg_response_alignment.__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--stiff',type=Path,required=True)
    parser.add_argument('--aligned',type=Path,required=True)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--validation-inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    paths=[args.baseline,args.stiff,args.aligned]
    reports=[json.loads((p/'report.json').read_text()) for p in paths]
    states=[]
    for path in paths:
        with np.load(path/'replay.npz') as archive:
            states.append({key:archive[key] for key in archive.files})
    baseline,stiff,aligned=reports
    for key in ('stream_sha256','source_model_sha256','config_sha256','spring_model','training_spring_source_sha256','dt_s','duration_s'):
        assert all(r[key]==baseline[key] for r in reports),key
    for state in states[1:]:
        for key in ('time_s','real_geometry','real_motor_state','initial_qpos','initial_qvel'):
            assert np.array_equal(state[key],states[0][key]),key
        assert np.array_equal(state['submitted_model_torque'][:,0],states[0]['submitted_model_torque'][:,0])
    profile=aligned['response_parameters']
    assert profile and aligned['constraint_check']=='stiff' and not stiff.get('response_parameters')
    old=ET.parse(args.stiff/'fixed-base-model.xml').getroot()
    new=ET.parse(args.aligned/'fixed-base-model.xml').getroot()
    allowed=('frictionloss','damping','solreffriction','solimpfriction','armature')
    for name in replay.mirror.MOTORS[:4]:
        first,last=[r.find(f".//joint[@name='{name}']") for r in (old,new)]
        for key in allowed:
            if key in first.attrib:last.set(key,first.get(key))
            else:last.attrib.pop(key,None)
    assert ET.tostring(old)==ET.tostring(new),'Unexpected model difference beyond resistance candidate'
    source=Path(aligned['source_model'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==aligned['source_model_sha256']
    config=Path(json.loads((Path(aligned['session'])/'meta.json').read_text())['machine_config']['path'])
    assert hashlib.sha256(config.read_bytes()).hexdigest()==aligned['config_sha256']
    sign,zero=replay.mirror.load_mapping(config)
    model=mujoco.MjModel.from_xml_path(str(args.aligned/'fixed-base-model.xml'))
    mq=[model.joint(n).qposadr[0] for n in replay.mirror.MOTORS[:4]]
    sq=[model.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
    sv=[model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
    sample_time=aligned['window_start_board_s']+states[-1]['time_s']
    measured=states[-1]['real_motor_state']
    real=np.column_stack([np.interp(sample_time,measured[:,0],measured[:,1+i]) for i in range(4)])
    errors=[];predicted=[];metrics={}
    for label,state,report in zip(('original','stiff_only','aligned'),states,reports):
        q=np.take(state['qpos'],mq,axis=2)*sign[:4]+zero
        error=q-real[:,None,:]
        predicted.append(q);errors.append(error)
        metrics[label]={}
        for branch,name in enumerate(('recorded_torque','recorded_target_feedback')):
            rmse=np.sqrt(np.mean(error[:,branch]**2,axis=0))
            assert np.allclose(rmse,report['metrics'][name]['motor_position_rmse_rad'],atol=1e-10)
            metrics[label][name]=dict(motor_rmse_deg=np.degrees(rmse).tolist(),
                                      peak_error_deg=np.max(np.abs(np.degrees(error[:,branch])),axis=0).tolist(),
                                      final_error_deg=np.degrees(error[-1,branch]).tolist(),
                                      combined_rmse_deg=float(np.degrees(np.sqrt(np.mean(rmse**2)))),
                                      pin_error_max_mm=(1000*np.array(report['metrics'][name]['max_loop_pin_residual_m'])).tolist())
    assert np.max(np.sqrt(np.mean(errors[-1]**2,axis=0)))<np.deg2rad(3.)
    assert np.max(np.abs(errors[-1][-1]))<np.deg2rad(1.)
    assert np.max(np.abs(errors[-1]))<np.deg2rad(5.)
    assert max(max(m['pin_error_max_mm']) for m in metrics['aligned'].values())<.1
    assert not aligned['feedback_branch_blocked']
    expected=replay.training_spring.gas_spring_force(states[-1]['qpos'][:-1,:,sq].astype(np.float32),
                                                   states[-1]['qvel'][:-1,:,sv].astype(np.float32))
    spring_error=float(np.max(np.abs(expected-states[-1]['spring_force_n'])))
    assert spring_error<2e-5
    elastic_error=0.;minimum_loss=0.;minimum_discrete_loss=0.;total_discrete_loss=0.
    stiffness=np.asarray(profile.get('stiffness_nm_rad',[0.]*4))
    if np.any(stiffness>0):
        limit=np.asarray(profile['friction_nm']);mask=stiffness>0
        holding=np.asarray(aligned['elastic_preload']['holding_torque_nm'])
        force=np.tile(np.where(mask,np.clip(states[-1]['submitted_model_torque'][0,0,:4]-holding,-limit,limit),0.),(2,1))
        stored_force=states[-1]['elastic_resistance_nm']
        for k in range(len(stored_force)):
            elastic_error=max(elastic_error,float(np.max(np.abs(force-stored_force[k]))))
            delta=np.take(states[-1]['qpos'][k+1]-states[-1]['qpos'][k],mq,axis=1)
            delta=np.where(mask,delta,0.)
            previous_force=force.copy()
            force,loss=elastic.advance(force,delta,limit,np.maximum(stiffness,1.))
            minimum_loss=min(minimum_loss,loss)
            discrete=previous_force*delta+np.asarray(profile['damping_nms_rad'])/aligned['dt_s']*delta**2-(force**2-previous_force**2)/(2*np.maximum(stiffness,1.))
            minimum_discrete_loss=min(minimum_discrete_loss,float(discrete.min()))
            total_discrete_loss+=float(discrete.sum())
        assert elastic_error<1e-5 and minimum_loss>=-1e-8
        assert minimum_discrete_loss>=-1e-7 and total_discrete_loss>=0
    validation=json.loads((args.validation/'report.json').read_text())
    v=np.load(args.validation/'trials.npz');vi=np.load(args.validation_inputs/'replay.npz')
    assert validation['best']['parameters']==profile
    assert validation['fit_window_from_start_s']==[0.,8.] and not validation['selection_uses_validation']
    assert validation['objective_branches']==['recorded_torque','recorded_target_feedback']
    assert np.array_equal(v['qpos'][0],states[-1]['qpos'][0])
    prefix_error=float(np.max(np.abs(v['qpos'][:801]-states[-1]['qpos'][::10])))
    assert prefix_error<1e-4,'Batch/controller implementation mismatch'
    extended_q=v['qpos'][:,:,mq]*sign[:4]+zero
    vt=aligned['window_start_board_s']+v['time_s'];vm=vi['real_motor_state']
    extended_real=np.column_stack([np.interp(vt,vm[:,0],vm[:,1+i]) for i in range(4)])
    extended_error=extended_q-extended_real[:,None,:]
    hold=v['time_s']>8.
    hold_rmse=np.degrees(np.sqrt(np.mean(extended_error[hold]**2,axis=0)))
    end=np.degrees(extended_error[-1])
    assert np.max(hold_rmse)<1.5 and np.max(np.abs(end))<1.5
    assert max(validation['best_sampled_pin_error_m'])<.0001
    result=dict(scope='Same-trial response candidate, not independent physical friction calibration',
                metrics=metrics,postfit_15s_motor_rmse_deg=hold_rmse.tolist(),postfit_final_error_deg=end.tolist(),
                sample_criteria=dict(each_8s_motor_rmse_deg_below=3.,each_8s_final_error_deg_below=1.,
                                     each_8s_peak_error_deg_below=5.,postfit_rmse_and_final_error_deg_below=1.5,connection_gap_mm_below=.1),
                criteria_passed=True,parameters=profile,source_model_sha256=aligned['source_model_sha256'],
                source_model_modified=False,firmware_modified=False,independent_trial_tested=False,
                validation_batch_scalar_max_qpos_difference=prefix_error,spring_force_check_max_difference_n=spring_error,
                elastic_force_check_max_difference_nm=elastic_error,minimum_elastic_dissipation=minimum_loss,
                minimum_discrete_resistance_work_margin_j=minimum_discrete_loss,total_discrete_resistance_dissipation_j=total_discrete_loss,
                same_initial_states_and_torque_inputs=True,model_changes_only_documented_resistance=True,
                physics_steps=0,scope_of_this_report='saved-GPU-state checks and static compilation only')
    args.output.mkdir(parents=True,exist_ok=False)
    # 导出实际验证的固定机身模型；有状态阻力须配套JSON和运行时，不伪装为已验收的训练模型。
    candidate=ET.parse(args.aligned/'fixed-base-model.xml').getroot()
    candidate.find('option').attrib.update(timestep=str(aligned['dt_s']),integrator='implicitfast',jacobian='dense')
    xml=ET.tostring(candidate,encoding='unicode')
    exported=mujoco.MjModel.from_xml_string(xml)
    assert exported.nv==model.nv and candidate.find('.//freejoint') is None
    (args.output/'candidate-fixed-base.xml').write_text(xml)
    result['candidate_requires_companion_friction_runtime']=bool(np.any(stiffness>0))
    result['candidate_xml_sha256']=hashlib.sha256(xml.encode()).hexdigest()
    (args.output/'response-candidate.json').write_text(json.dumps(profile,indent=2)+'\n')
    (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot_time=sample_time-aligned['first_dial_board_s']
    fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
    for i,name in enumerate(replay.mirror.MOTORS[:4]):
        for branch in range(2):
            ax=axes[i,branch]
            ax.plot(plot_time,np.degrees(real[:,i]),color='black',lw=1.8,label='Recorded robot')
            ax.plot(plot_time,np.degrees(predicted[-1][:,branch,i]),color='tab:orange',label='GPU resistance candidate')
            ax.set_ylabel(name+' (deg)');ax.grid(alpha=.3)
    axes[0,0].set_title('Same recorded torque');axes[0,1].set_title('Same targets + feedback')
    for ax in axes[0]:ax.legend()
    for ax in axes[-1]:ax.set_xlabel('Time from first dial input (s)')
    fig.tight_layout();fig.savefig(args.output/'alignment-8s.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
    for i,name in enumerate(replay.mirror.MOTORS[:4]):
        ax=axes[i];ax.plot(v['time_s'],np.degrees(extended_real[:,i]),color='black',label='Recorded robot')
        for b,label in enumerate(('GPU: torque','GPU: target feedback')):
            ax.plot(v['time_s'],np.degrees(extended_q[:,b,i]),label=label)
        ax.axvline(8,color='grey',ls='--',label='End of fitting window' if i==0 else None)
        ax.set_ylabel(name+' (deg)');ax.grid(alpha=.3)
    axes[0].legend();axes[-1].set_xlabel('Time from replay start (s); no state resets')
    fig.tight_layout();fig.savefig(args.output/'validation-23s.png',dpi=150);plt.close(fig)
    for path in (Path(__file__),Path(replay.__file__),Path(replay.training_spring.__file__),Path(elastic.__file__)):
        dest=args.output/'source'/path.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    print(json.dumps(result,indent=2),flush=True)


def report_leg_response_refit():
    """Audit finite leg-response trials and plot fixed-parameter crosschecks; no integration."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay


    from scripts.agent.shared.files import sha256 as sha


    def main():
        parser=argparse.ArgumentParser(report_leg_response_refit.__doc__)
        parser.add_argument('--experiment',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args()
        before=json.loads((args.experiment/'before-sources.json').read_text())
        protected={p:h for p,h in before['sources'].items() if p.startswith(('resources/','mjlab_training/'))}
        for path,digest in protected.items():assert sha(path)==digest,path
        for path,digest in before['firmware_sources'].items():
            assert sha(Path('deployment/H7_RL_ros')/path)==digest,path
        parameters=json.loads((args.experiment/'rated-fixed-crosscheck-parameters.json').read_text())[0]
        rows=[];plots=[];maximum_force_error=0.;default_force_error=0.
        for name in ('wide','slow','fast','original'):
            directory=args.experiment/('rated-fixed-'+name)
            report=json.loads((directory/'report.json').read_text())
            reference=Path(report['reference']);source=json.loads((reference/'report.json').read_text())
            assert report['physics_backend']=='mujoco_warp_gpu'
            assert report['worlds']==2 and len(report['trials'])==1
            assert report['best']['parameters']==parameters
            assert report['source_model_sha256']==source['source_model_sha256']==sha(source['source_model'])
            config=Path(json.loads((Path(source['session'])/'meta.json').read_text())['machine_config']['path'])
            assert sha(config)==source['config_sha256']
            sign,zero=replay.mirror.load_mapping(config)
            model=mujoco.MjModel.from_xml_path(str(directory/'candidate-model.xml'))
            data=mujoco.MjData(model)
            mq=[model.joint(n).qposadr[0] for n in replay.mirror.MOTORS[:4]]
            sq=[model.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
            sv=[model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
            springs=[model.actuator(s+'_gas_spring_motor').id for s in ('left','right')]
            assert np.allclose(model.dof_armature[mq],parameters['armature_kg_m2'])
            assert np.all(model.actuator_forcerange[springs,1]>=parameters['spring_force_limit_n'])
            with np.load(directory/'trials.npz') as saved,np.load(reference/'replay.npz') as original:
                q=saved['qpos'];v=saved['qvel'];times=saved['time_s'];real=saved['real_motor_q']
                assert np.allclose(q[0],original['qpos'][0,0],rtol=0,atol=1e-7)
                assert np.allclose(v[0],original['qvel'][0,0],rtol=0,atol=1e-7)
                absolute=times+source['window_start_board_s'];measured=original['real_motor_state']
                expected=np.column_stack([np.interp(absolute,measured[:,0],measured[:,1+i]) for i in range(4)])
                assert np.array_equal(expected,real)
                predicted=q[:,:,mq]*sign[:4]+zero
                error=np.degrees(predicted-real[:,None,:])
                rmse=np.sqrt(np.mean(error**2,axis=0));peak=np.max(np.abs(error),axis=0)
                best=report['best']
                assert np.allclose(rmse[0],best['all_motor_rmse_deg'],atol=1e-6)
                assert np.allclose(rmse[1],best['feedback_motor_rmse_deg'],atol=1e-6)
                assert np.allclose(error[-1,0],best['final_error_deg'],atol=1e-6)
                assert np.allclose(error[-1,1],best['feedback_final_error_deg'],atol=1e-6)
                assert np.allclose(peak[0],best['peak_error_deg'],atol=1e-6)
                assert np.allclose(peak[1],best['feedback_peak_error_deg'],atol=1e-6)
                assert np.isfinite(q).all() and np.isfinite(v).all()
                # 逐个保存状态核对诊断公式，并核对MuJoCo执行器确实没有夹在150N。
                expected_force=np.clip(150.+np.asarray(parameters['spring_stiffness_n_m'])*
                                       (np.maximum(0.,.010-q[:,:,sq])-.005)-50.*v[:,:,sv],
                                       0.,np.asarray(parameters['spring_force_limit_n']))
                actual=replay.spring_state(q[:,:,sq],'linear-damped',v[:,:,sv],parameters)[1]
                maximum_force_error=max(maximum_force_error,float(np.max(np.abs(expected_force-actual))))
                old=replay.spring_state(q[:,:,sq],'linear-damped',v[:,:,sv])[1]
                default_force_error=max(default_force_error,float(np.max(np.abs(old-replay.training_spring.gas_spring_force(q[:,:,sq],v[:,:,sv])))))
                for position,velocity,force in zip(q.reshape(-1,model.nq),v.reshape(-1,model.nv),actual.reshape(-1,2)):
                    data.qpos[:]=position;data.qvel[:]=velocity;data.ctrl[:]=0.;data.ctrl[springs]=force
                    mujoco.mj_forward(model,data)
                    maximum_force_error=max(maximum_force_error,float(np.max(np.abs(data.actuator_force[springs]-force))))
                plots.append((name,times.copy(),np.degrees(real),np.degrees(predicted)))
            passed=bool(np.all(rmse<3.) and np.all(peak<5.) and np.all(np.abs(error[-1])<1.) and
                        max(report['best_sampled_pin_error_m'])<.0001 and not best['feedback_blocked'])
            rows.append(dict(trajectory=name,duration_s=float(times[-1]),recording_sha256=report['stream_sha256'],
                             data_role='development_selection' if name=='wide' else 'fixed_parameter_development_crosscheck',
                             joint_rmse_deg=rmse.tolist(),combined_rmse_deg=np.sqrt(np.mean(rmse**2,axis=1)).tolist(),
                             peak_error_deg=peak.tolist(),final_error_deg=error[-1].tolist(),
                             maximum_pin_error_m=max(report['best_sampled_pin_error_m']),
                             feedback_blocked=best['feedback_blocked'],response_thresholds_passed=passed))
        assert maximum_force_error<1e-4 and default_force_error==0.
        # 已完成的有限批次全部计数；初始化失败且无report的目录不计物理步。
        reports=[]
        for path in args.experiment.rglob('report.json'):
            report=json.loads(path.read_text())
            if report.get('physics_backend')=='mujoco_warp_gpu' and 'worlds' in report:
                reports.append(dict(path=str(path),environment_steps=report['new_environment_steps'],
                                    candidate_evaluations=len(report['trials'])))
        result=dict(integrity_checks_passed=True,response_alignment_passed=all(r['response_thresholds_passed'] for r in rows),
                    scope='Fixed-base offline diagnostic; no adopted training model or independent hardware acceptance',
                    protected_source_hashes=protected,unchanged_firmware_sources=len(before['firmware_sources']),
                    motor_order=list(replay.mirror.MOTORS[:4]),branch_order=['recorded_torque','recorded_target_feedback'],
                    fixed_diagnostic_parameters=parameters,trajectories=rows,
                    maximum_spring_formula_and_actuator_error_n=maximum_force_error,default_shared_force_error_n=default_force_error,
                    completed_gpu_batches=reports,total_gpu_environment_steps=sum(r['environment_steps'] for r in reports),
                    candidate_evaluations=sum(r['candidate_evaluations'] for r in reports),
                    new_environment_steps_in_this_report=0,policy_training_updates=0,
                    limitations=['Manufacturer nominal 150N is user-confirmed; actual force curve/reference and maximum remain unmeasured',
                                 '5mm reference convention and tested slopes are hypotheses, not specifications for the actual unidentified part',
                                 'All existing recordings are development/regression data, not independent acceptance after parameter selection',
                                 'Fixed-base support and commanded motor torque are assumptions; actual shaft torque and support motion were not independently measured'])
        args.output.mkdir(parents=True,exist_ok=False)
        (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for name,times,real,predicted in plots:
            fig,axes=plt.subplots(4,1,figsize=(11,9),sharex=True)
            for i,ax in enumerate(axes):
                ax.plot(times,real[:,i],label='Measured',color='black')
                ax.plot(times,predicted[:,0,i],label='Recorded torque',alpha=.8)
                ax.plot(times,predicted[:,1,i],label='Recorded target feedback',alpha=.8)
                ax.set_ylabel(replay.mirror.MOTORS[i]+' (deg)');ax.grid(alpha=.25)
            axes[0].legend();axes[-1].set_xlabel('Time (s)');fig.tight_layout()
            fig.savefig(args.output/(name+'.png'),dpi=130);plt.close(fig)
        print(json.dumps(dict(integrity_checks_passed=True,response_alignment_passed=result['response_alignment_passed'],
                              total_gpu_environment_steps=result['total_gpu_environment_steps'],trajectories=rows),indent=2))

    main()


def report_partial_leg_response():
    """Score a frozen candidate before lockout without claiming a complete protocol."""
    from datetime import datetime

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.validate_leg_response_gpu import sha
    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser=argparse.ArgumentParser(report_partial_leg_response.__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--trial-report',type=Path,required=True)
    parser.add_argument('--frozen-candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    freeze=json.loads((args.frozen_candidate/'preparation.json').read_text())
    report=json.loads((args.replay/'report.json').read_text())
    trial=json.loads((args.trial_report/'report.json').read_text())
    meta,asset,config=replay.mirror.load_session(Path(report['session']))
    assert report['stream_sha256']==trial['stream_sha256']==meta['stream_sha256']!=freeze['fit_stream_sha256']
    assert datetime.fromisoformat(meta['started_utc'])>datetime.fromisoformat(freeze['frozen_utc'])
    assert report['response_parameters_sha256']==freeze['response_parameters_sha256']
    assert sha(asset)==freeze['model_sha256'] and sha(config)==freeze['config_sha256']
    assert report['training_spring_source_sha256']==freeze['spring_source_sha256']
    assert all(sha(path)==digest for path,digest in freeze['validation_sources'].items())
    assert report['physics_backend']=='mujoco_warp_gpu' and report['reused_replay'] is None
    assert report['replay_window_has_no_output_sequence_gaps']
    model=mujoco.MjModel.from_xml_path(str(args.replay/'fixed-base-model.xml'))
    motors=[model.joint(n).qposadr[0] for n in replay.mirror.MOTORS[:4]]
    sign,zero=replay.mirror.load_mapping(config)
    with np.load(args.replay/'replay.npz') as data:
        times=report['window_start_board_s']+data['time_s'];state=data['real_motor_state']
        measured=np.column_stack([np.interp(times,state[:,0],state[:,1+i]) for i in range(4)])
        prediction=np.take(data['qpos'],motors,axis=2)*sign[:4]+zero
    error=np.degrees(prediction-measured[:,None,:]);criteria=freeze['acceptance'];metrics={}
    for branch,name in enumerate(('recorded_torque','recorded_target_feedback')):
        rmse=np.sqrt(np.mean(error[:,branch]**2,axis=0));peak=np.max(np.abs(error[:,branch]),axis=0)
        final=np.abs(error[-1,branch]);pin=np.asarray(report['metrics'][name]['max_loop_pin_residual_m'])*1000
        blocks=[]
        for block in trial['normal_input_blocks']:
            mask=(times>=block['start_board_s'])&(times<=block['end_board_s']+.2)
            if not np.any(mask):continue
            blocks.append(dict(**block,motor_rmse_deg=np.sqrt(np.mean(error[mask,branch]**2,axis=0)).tolist()))
        metrics[name]=dict(motor_rmse_deg=rmse.tolist(),combined_rmse_deg=float(np.sqrt(np.mean(error[:,branch]**2))),
                           peak_error_deg=peak.tolist(),final_error_deg=final.tolist(),max_pin_error_mm=pin.tolist(),
                           blocks=blocks,angular_and_closure_thresholds_passed=bool(np.max(rmse)<criteria['rmse_deg']
                           and np.max(peak)<criteria['peak_deg'] and np.max(final)<criteria['final_deg']
                           and np.max(pin)<criteria['pin_error_mm']))
    result=dict(scope='Independent pre-lockout response assessment only; no refit or protocol acceptance',
                complete_protocol_passed=False,interrupted_by_physical_lockout=trial['first_lock'],
                candidate_frozen_before_capture=True,parameters_refitted=False,
                response_thresholds_passed=all(m['angular_and_closure_thresholds_passed'] for m in metrics.values()) and not report['feedback_branch_blocked'],
                stream_sha256=meta['stream_sha256'],candidate_sha256=freeze['response_parameters_sha256'],
                window_start_board_s=report['window_start_board_s'],duration_s=report['duration_s'],
                criteria=criteria,metrics=metrics,feedback_branch_blocked=report['feedback_branch_blocked'],
                measured_motor_excursion_deg=np.ptp(np.degrees(measured),axis=0).tolist(),
                physics_backend=report['physics_backend'],total_environment_steps=report['total_environment_steps'],
                limitations=['No full two-speed round-trip protocol completion or terminal hold',
                             'No post-lockout physical response replay','Fixed body only; no free-body/ground acceptance'])
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='metrics'},indent=2))
    for name,m in metrics.items():print(name,'RMSEdeg',m['motor_rmse_deg'],'peakdeg',m['peak_error_deg'])
