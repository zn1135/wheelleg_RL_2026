"""real2sim / spring reports. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def report_gas_gravity_refit():
    """Independently verify gravity-separated spring fit and its saved GPU replay; no steps."""

    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation


    def read_npz(path):
        with np.load(path) as saved:
            return {key: saved[key] for key in saved.files}


    def main():
        parser = argparse.ArgumentParser(report_gas_gravity_refit.__doc__)
        parser.add_argument('--fit', type=Path, required=True)
        parser.add_argument('--baseline', type=Path, required=True)
        parser.add_argument('--local-fit', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        fit = json.loads((args.fit / 'report.json').read_text())
        parameters = json.loads((args.fit / 'parameters.json').read_text())
        gpu = json.loads((args.fit / 'gpu-replay/report.json').read_text())
        if gpu['effective_load_parameters_sha256'] != hashlib.sha256((args.fit / 'parameters.json').read_bytes()).hexdigest():
            raise ValueError('GPU replay uses a different spring candidate')
        for path, digest in fit['source_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError('Protected source has changed')
        dynamic, static = [read_npz(args.fit / name) for name in ('inverse.npz', 'static.npz')]
        force_error = torque_error = 0.
        for values, moving in ((dynamic, True), (static, False)):
            slide_v = values['slide_v'] if moving else np.zeros_like(values['compression'])
            force = np.clip(np.asarray(parameters['spring_reference_force_n'])
                            + (values['compression'] - .005) * parameters['spring_stiffness_n_m']
                            - slide_v * parameters['spring_damping_ns_m'], 0., parameters['spring_force_limit_n'])
            torque = np.sum(values['basis'] * force[:, None, :], axis=2)
            if moving:
                torque += np.sign(values['v']) * parameters['friction_nm'] + values['v'] * parameters['damping_nms_rad']
            force_error = max(force_error, float(abs(force - values['force']).max()))
            torque_error = max(torque_error, float(abs(torque - values['predicted']).max()))
            if np.any(values['train'] & values['heldout']):
                raise ValueError('Fitted and heldout samples overlap')
        if max(force_error, torque_error) > 1e-9:
            raise ValueError('Gas fit reconstruction mismatch')
        cache = read_npz(args.fit / 'verified-inputs.npz')
        saved = read_npz(args.fit / 'gpu-replay/replay.npz')
        frames, ft = cache['frames'], cache['ft']
        first = np.flatnonzero((cache['stage'] == 0) & (cache['axis'] == 0))[0]
        f0 = frames[np.searchsorted(ft, cache['board_ns'][first] / 1e9, side='right') - 1]
        r0 = Rotation.from_quat(f0[[23, 24, 25, 22]]).as_matrix()
        quat = frames[:, 22:26].astype(float).copy()
        for i in range(1, len(quat)):
            if quat[i] @ quat[i - 1] < 0:
                quat[i] *= -1
        model = mujoco.MjModel.from_xml_path(str(args.fit / 'gpu-replay/model.xml'))
        gravity = []
        for axis in range(4):
            ix = np.flatnonzero((cache['stage'] == 0) & (cache['axis'] == axis))
            bt = cache['board_ns'][ix] / 1e9
            orientation = np.column_stack([np.interp(bt, ft, quat[:, j]) for j in range(4)])
            rotation = Rotation.from_quat(orientation[:, [1, 2, 3, 0]]).as_matrix()
            gravity.append(np.einsum('ij,tjk,k->ti', r0, rotation.transpose(0, 2, 1), model.opt.gravity))
        gravity_error = float(abs(np.stack(gravity, axis=1) - saved['gravity_m_s2']).max())
        if gravity_error > 1e-5:
            raise ValueError('Recorded gravity direction replay mismatch')
        for side, prefix in enumerate(('left', 'right')):
            actuator = model.actuator(prefix + '_gas_spring_motor').id
            if model.actuator_forcerange[actuator, 1] != parameters['spring_force_limit_n'][side]:
                raise ValueError('Candidate spring force clipped by a different native limit')
        old, local = [read_npz(p / 'replay.npz') for p in (args.baseline, args.local_fit)]
        for source in (old, local):
            if any(not np.array_equal(source[key], saved[key]) for key in ('time_s', 'real', 'target')):
                raise ValueError('Replay targets or truth changed')
        heldout = (saved['time_s'] >= 15.5) & (saved['time_s'] < 24.5)
        metrics = []
        for source in (old, local, saved):
            error = np.degrees(source['simulated'] - source['real'])
            per_joint = np.sqrt(np.mean(error[heldout] ** 2, axis=0)).diagonal()
            metrics.append(dict(joint_rmse_deg=per_joint.tolist(), balanced_rmse_deg=float(np.sqrt(np.mean(per_joint ** 2)))))
        missing_gravity_force = []
        for side in (0, 1):
            b = static['basis'][:, 2 * side:2 * side + 2, side]
            g = static['gravity'][:, 2 * side:2 * side + 2]
            missing_gravity_force.append(np.sum(b * g, axis=1) / np.sum(b * b, axis=1))
        result = dict(passed=True, spring_fit_force_reconstruction_error_n=force_error,
                      spring_fit_torque_reconstruction_error_nm=torque_error, recorded_gravity_error_m_s2=gravity_error,
                      heldout_metrics=dict(nominal=metrics[0], local_load=metrics[1], gas_spring=metrics[2]),
                      elastic_force_at30mm_n=(np.asarray(parameters['spring_reference_force_n']) + .025 * np.asarray(parameters['spring_stiffness_n_m'])).tolist(),
                      hypothetical_omitted_gravity_force_overestimate_n=[[float(np.min(x)), float(np.max(x))] for x in missing_gravity_force],
                      previous_gravity_already_included=True, new_gpu_environment_steps=0,
                      limitation='Hypothetical omitted-gravity bias is a projection diagnostic, not evidence that earlier fits omitted gravity. Spring/resistance separation remains conditional.')
        (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for side, name in enumerate(('Left', 'Right')):
            ax = axes[0, side]
            b = static['basis'][:, 2 * side:2 * side + 2, side]
            y = static['target'][:, 2 * side:2 * side + 2]
            projected = np.sum(b * y, axis=1) / np.sum(b * b, axis=1)
            x = static['compression'][:, side] * 1000
            grid = np.linspace(x.min(), x.max(), 150)
            curve = parameters['spring_reference_force_n'][side] + parameters['spring_stiffness_n_m'][side] * (grid / 1000 - .005)
            ax.scatter(x, projected, s=20, alpha=.7, label='Static projection; includes stiction')
            ax.plot(grid, curve, color='tab:red', label='New elastic curve')
            ax.plot(grid, np.clip(150 * grid / 90, 0, 150), '--', color='gray', label='Old nominal curve')
            ax.axhline(150, color='tab:green', ls=':', label='150N rated reference')
            ax.set_title(name + ' spring')
            ax.set_xlabel('Model compression (mm)')
            ax.set_ylabel('Axial force (N)')
            ax.legend(fontsize=7)
            ax.grid(alpha=.2)
            ax = axes[1, side]
            angle = np.degrees(static['old_angle'][:, side])
            ax.scatter(angle, static['gravity'][:, 2 * side], label='Front motor')
            ax.scatter(angle, static['gravity'][:, 2 * side + 1], label='Rear motor')
            ax.set_title(name + ': per-pose gravity retained')
            ax.set_xlabel('Leg tilt (deg)')
            ax.set_ylabel('Gravity torque, model coordinates (Nm)')
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        fig.suptitle('Gravity-separated gas-spring refit; no physical calibration changes')
        fig.tight_layout()
        fig.savefig(args.output / 'spring-and-gravity.png', dpi=145)
        plt.close(fig)
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        for axis, label in enumerate(('LF', 'LR', 'RF', 'RR')):
            ax = axes[axis]
            ax.plot(saved['time_s'], np.degrees(saved['real'][:, axis, axis]), color='black', label='Real')
            ax.plot(local['time_s'], np.degrees(local['simulated'][:, axis, axis]), alpha=.7, label='Previous local load fit')
            ax.plot(saved['time_s'], np.degrees(saved['simulated'][:, axis, axis]), label='Gas spring + resistance')
            ax.axvspan(15.5, 24.5, color='green', alpha=.07)
            ax.set_ylabel(label + ' (deg)')
            ax.grid(alpha=.2)
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel('Segment time (s)')
        fig.tight_layout()
        fig.savefig(args.output / 'response-comparison.png', dpi=140)
        print(json.dumps(result, indent=2))

    main()


def report_length_only_smooth():
    """Length-only response summary; never uses angle in ranking or acceptance."""

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    base=Path('artifacts/length-response-fit');run=base/'20261110-length-only-smooth-final-01'
    proof=json.loads((run/'verification.json').read_text());assert proof['software_verified']
    assert proof['response_objective']=='length_only_recorded_torque'
    report=json.loads((run/'report.json').read_text())
    search=json.loads((base/'20261110-length-only-smooth-fit-01/progress.json').read_text())
    assert all(x['objective']=='length' for x in search)
    output=base/'20261110-length-only-smooth-result-02';output.mkdir(exist_ok=False)
    with np.load(base/'20261109-inputs-02/inputs.npz') as a:
        t=a['time_s'][:17501];real=a['real_length'][:17501,1]*1000;mq=a['mq'].astype(int);sign=a['sign'];zero=a['zero']
    with np.load(base/'20261110-nonlinear-elastic-only-01/gpu/signals.npz') as a:old=a['length_m'][:,0]*1000
    with np.load(run/'traces.npz') as a:
        from scripts.agent.real2sim.control_leg_pose_gpu import leg_pose
        new=leg_pose(a['qpos'][:,:,mq]*sign+zero)[0][:,0,1]*1000
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    axes[0].plot(t,real,'k',lw=1.4,label='Real');axes[0].plot(t,old,label='Current model');axes[0].plot(t,new,label='Length-only fit')
    axes[0].set(ylabel='Right leg length [mm]',title='Same recorded motor torque; only length is scored')
    axes[1].plot(t,old-real,label='Current error');axes[1].plot(t,new-real,label='Length-only error');axes[1].axhline(0,color='black',lw=.6)
    axes[1].set(xlabel='Time [s]',ylabel='Simulated - real length [mm]')
    for ax in axes:ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(output/'length-only.png',dpi=150);plt.close(fig)
    old_score=search[-1]['baseline_score'];new_score=report['trials'][0]['branches']['recorded_torque']['length_rmse_mm']
    p=Path('resources/robots/chuanliantui_new_1/mjlab/fitted_leg_load.json')
    digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest=='e6ef82fa4380fa01341fa2166be56282c5290c82fec2b2a04e5b3107ce49218f'
    extra=json.loads((base/'20261110-length-only-start-stop-01/gpu/report.json').read_text())
    best_extra=min(extra['trials'],key=lambda x:x['branches']['recorded_torque']['length_rmse_mm'])
    result=dict(objective='length_only_recorded_torque',angle_used_in_ranking=False,seconds=35,
        baseline_length_rmse_mm=old_score,fitted_length_rmse_mm=new_score,improvement_percent=(old_score-new_score)/old_score*100,
        fitted_length_max_error_mm=report['trials'][0]['branches']['recorded_torque']['length_max_error_mm'],
        software_verified=True,adopted_parameters_unchanged_sha256=digest,policy_training_updates=0,hardware_commands=0,
        new_gpu_environment_steps=search[-1]['new_gpu_environment_steps']+report['new_gpu_environment_steps']+extra['new_gpu_environment_steps'],
        start_stop_grid_trials=len(extra['trials']),start_stop_grid_best_length_rmse_mm=best_extra['branches']['recorded_torque']['length_rmse_mm'],
        curve='Monotone shape-preserving cubic elastic force; existing joint correction retained',
        empirical_curve='../20261110-length-torque-relation-02/average-torque-length.csv',
        limitations=['Small same-trajectory35s gain; no independent or full-hold validation',
            'A smooth mean torque/length relation mixes motion and holding states and is not a unique passive load'])
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    sources=[Path(__file__),Path('scripts/agent/real2sim/nonlinear_spring.py'),Path('scripts/agent/real2sim/refine_nonlinear_spring.py'),
        Path('scripts/agent/real2sim/report_length_response_fit.py'),Path('scripts/agent/real2sim/summarize_length_torque_relation.py')]
    for p in sources:(output/p.name).write_bytes(p.read_bytes())
    (output/'source-sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    print(json.dumps(result,indent=2))


def report_mechanical_replacement():
    """Check saved cross-plant fixtures and report the mechanical wheel replacement limits."""

    import numpy as np

    ROOT=Path(__file__).resolve().parents[3]
    BASE=ROOT/'artifacts/fudan_ppo_walk/20261112-output045-resume14679-3000-01/evaluation/model17679'

    p=argparse.ArgumentParser(report_mechanical_replacement.__doc__);p.add_argument('--experiment',type=Path,required=True);a=p.parse_args();out=a.experiment
    check=json.loads((out/'implementation-check/report.json').read_text());assert check['passed']
    common=('qpos','qvel','nominal','kp','kd','strength','body_mass','body_inertia','body_ipos','geom_friction','geom_solref',
        'action_delay_steps','sensor_delay_steps','episode_wrench_body','push_seed','push_force_scale')
    pairs=[];scores=[];rows=[]
    groups=[('zero',out/'production-zero-legacy/no_external',out/'production-zero-mechanical/no_external')]
    groups += [(g,BASE/g,out/'mechanical-parking'/g) for g in ('no_external','configured_external')]
    for group,before,after in groups:
        protocols=[json.loads((d/'protocol.json').read_text()) for d in (before,after)]
        assert protocols[0]['validation_backend']==protocols[1]['validation_backend']=='mujoco_warp_gpu'
        new_profile=protocols[1]['physical_wheel_model'];assert new_profile['actuator_gain']==1. and new_profile['extra_output_gain']==1. and not new_profile['speed_shaping']
        assert len(protocols[0]['samples'])==len(protocols[1]['samples'])
        for s,t in zip(protocols[0]['samples'],protocols[1]['samples']):
            assert s['id']==t['id'] and s['case']==t['case'] and s['seed']==t['seed']
            sid=s['id']
            with np.load(before/'fixtures'/f'{sid}_initial.npz') as x,np.load(after/'fixtures'/f'{sid}_initial.npz') as y:
                for field in common:assert np.array_equal(x[field],y[field]),(group,sid,field)
                m=json.loads((after/'fixtures/mapping.json').read_text());wheel=np.asarray(m['motor_v'])[[2,5]];acts=np.asarray(m['motor_ids'])[[2,5]]
                assert np.all(y['actuator_gainprm'][acts,0]==1.) and float(y['wheel_motor_gain'])==1.
                for name in ('armature','damping','frictionloss'):assert np.allclose(y['dof_'+name][wheel],new_profile[name],atol=1e-8,rtol=0)
                assert np.array_equal(np.delete(x['dof_armature'],wheel),np.delete(y['dof_armature'],wheel))
            pairs.append(dict(group=group,id=sid,common_initial_arrays_exact=True,physics_intentionally_different=True))
        for label,folder in (('legacy_curve045',before),('mechanical',after)):
            if group=='zero':score_path=folder.parent/'acceptance/acceptance.json'
            else:score_path=folder.parent/(group+'-acceptance')/'acceptance.json'
            score=json.loads(score_path.read_text());assert all(r['complete'] and r['finite'] for r in score['samples'])
            scores.append(dict(group=group,model=label,passed=score['technical_passed'],total=score['total'],passing_ids=[r['sample_id'] for r in score['samples'] if r['passed']]))
            mapping=json.loads((folder/'fixtures/mapping.json').read_text());legs=np.asarray(mapping['motor_q'])[[0,1,3,4]]
            for s in json.loads((folder/'protocol.json').read_text())['samples']:
                with np.load(folder/'traces'/f'{s["id"]}.npz') as tr:
                    end=s['case']['duration'];qm=(tr['qpos_time']>=end-1)&(tr['qpos_time']<end);mask=(tr['time']>=end-5)&(tr['time']<end)
                    w,x,y,z=tr['qpos'][:,3:7].T;yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
                    rows.append(dict(group=group,model=label,sample_id=s['id'],height=s['case']['segments'][0]['command'][2],
                        leg_last1s_pp_deg=float(np.ptp(np.rad2deg(tr['qpos'][qm][:,legs]),axis=0).max()),
                        pitch_last5s_pp_deg=float(np.ptp(tr['roll_pitch_deg'][mask,1])),
                        horizontal_speed_last5s_peak=float(np.linalg.norm(tr['linear_world'][mask,:2],axis=1).max()),
                        yaw_total_deg=float(np.rad2deg(yaw[-1]-yaw[0]))))
    result=dict(passed=True,scope='Same policy/PD/commands/initial states, intentionally different wheel physics; not hardware calibration or full987',
        pairs=pairs,scores=scores,rows=rows,parameters=check['parameters'],control_check=check['max_force_error_nm'],
        pulse_diagnostic=json.loads((out/'pulse-check/report.json').read_text())['aggregate'],policy_updates=0)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    paths=[ROOT/'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/wheel_physics.py',ROOT/'resources/robots/chuanliantui_new_1/mjlab/wheel_mechanical.json',
        ROOT/'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py',ROOT/'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/wheel_motor.py',
        ROOT/'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk_config.py',ROOT/'mjlab_training/src/ct_mjlab/envs/chuanliantui/huananhu_action.py',
        ROOT/'mjlab_training/src/ct_mjlab/fudan_ppo_walk/measurement.py',ROOT/'mjlab_training/src/ct_mjlab/rsl_rl/runners/fudan_on_policy_runner.py',Path(__file__)]
    import shutil
    hashes={}
    for path in paths:
        relative=path.relative_to(ROOT);target=out/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        hashes[str(relative)]=hashlib.sha256(target.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps(dict(pairs=len(pairs),scores=scores,zero=[r for r in rows if r['group']=='zero']),indent=2))


def report_nonlinear_spring_trial():
    """Summarize bounded nonlinear-spring experiments from saved GPU traces only."""

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    base=Path('artifacts/length-response-fit')
    output=base/'20261110-nonlinear-axial-result-01';output.mkdir(exist_ok=False)
    run=base/'20261110-nonlinear-axial-final-01'
    proof=json.loads((run/'verification.json').read_text());assert proof['software_verified']
    report=json.loads((run/'report.json').read_text())
    control=base/'20261110-nonlinear-elastic-only-01/gpu'
    grid=json.loads((control/'report.json').read_text())
    inverse=json.loads((base/'20261110-nonlinear-axial-seed-01/report.json').read_text())
    with np.load('artifacts/length-response-fit/20261109-inputs-02/inputs.npz') as src:
        time=src['time_s'][:17501];real_l=src['real_length'][:17501,1]*1000;real_a=np.degrees(src['real_angle'][:17501,1])
    with np.load(control/'signals.npz') as src:
        old_l=src['length_m'][:,0]*1000;old_a=np.degrees(src['angle_rad'][:,0]);old_target=src['length_m'][:,10]*1000
    with np.load(run/'traces.npz') as src:
        from scripts.agent.real2sim.control_leg_pose_gpu import leg_pose
        with np.load(base/'20261109-inputs-02/inputs.npz') as a:mq=a['mq'].astype(int);sign=a['sign'];zero=a['zero']
        length,angle,_=leg_pose(src['qpos'][:,:,mq]*sign+zero)
    rows=[dict(family='current_linear_foundation_with_joint_load',metrics=grid['trials'][0]['branches']),
          dict(family='same_linear_curve_piecewise_control',metrics=grid['trials'][1]['branches']),
          dict(family='nonlinear_axial_only',metrics=report['trials'][0]['branches']),
          dict(family='nonlinear_elastic_with_fixed_joint_load',metrics=report['trials'][1]['branches'])]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    knots=np.array(report['trials'][0]['parameters']['spring_curve_compression_m'])
    axes[0,0].plot(knots*1000,150*knots/.09,label='Current linear foundation')
    for i,label in enumerate(('Nonlinear axial only','Nonlinear + fixed joint load')):
        p=report['trials'][i]['parameters'];axes[0,0].plot(knots*1000,p['spring_curve_force_n'],'o-',label=label)
    axes[0,0].set(xlabel='Compression [mm]',ylabel='Axial elastic force [N]',title='Candidate curves; no independent force measurement')
    for ax,actual,old,sim,label in [(axes[0,1],real_l,old_l,length[:,:,1]*1000,'Leg length [mm]'),
                                  (axes[1,0],real_a,old_a,np.degrees(angle[:,:,1]),'Leg angle [deg]')]:
        ax.plot(time,actual,'k',lw=1.4,label='Real');ax.plot(time,old,label='Current model')
        ax.plot(time,sim[:,0],label='Nonlinear axial only');ax.plot(time,sim[:,1],label='Nonlinear + fixed joint load')
        ax.set(xlabel='Time [s]',ylabel=label,title='Same recorded torque; free integration')
    ax=axes[1,1];ax.plot(time,real_l,'k',lw=1.4,label='Real');ax.plot(time,old_target,label='Current model')
    ax.plot(time,length[:,2,1]*1000,label='Nonlinear axial only');ax.plot(time,length[:,3,1]*1000,label='Nonlinear + fixed joint load')
    ax.set(xlabel='Time [s]',ylabel='Leg length [mm]',title='Same target/controller; feedback can hide plant error')
    for ax in axes.flat:ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)
    datasets=[base/'20261110-nonlinear-axial-grid-01/report.json',
        base/'20261110-nonlinear-axial-refine-01/round-00/report.json',
        base/'20261110-nonlinear-axial-refine-01/round-01/report.json',control/'report.json',run/'report.json',
        base/'20261110-nonlinear-axial-smoke-02/report.json']
    steps=sum(json.loads(p.read_text())['new_gpu_environment_steps'] for p in datasets)
    formal=Path('resources/robots/chuanliantui_new_1/mjlab/fitted_leg_load.json')
    digest=hashlib.sha256(formal.read_bytes()).hexdigest()
    assert digest=='e6ef82fa4380fa01341fa2166be56282c5290c82fec2b2a04e5b3107ce49218f'
    result=dict(scope='Finite35-second same-data experiment, not independent gas spring calibration',
        software_verified=True,rows=rows,compression_range_m=inverse['compression_range_m'],
        inverse_axial_unexplainable_rmse_nm=inverse['trials'][0]['axial_unexplainable_component_rmse_nm'],
        new_gpu_environment_steps=steps,policy_training_updates=0,hardware_commands=0,
        adopted_training_parameters_unchanged_sha256=digest,
        findings=['No tested nonlinear curve beat the current model under the predefined combined free-response score',
            'Strict axial-only model also removes existing joint-potential compensation; this is a separate model-family test',
            'Controlled elastic-only comparison keeps all other adopted parameters fixed',
            'Good target tracking does not establish the correctness of the spring force',
            'Finite search failure does not prove all nonlinear spring models impossible'],
        limitations=['One main retraction trajectory does not uniquely identify pressure versus friction',
            'Only about28-43mm compression covered; curve held constant outside this range',
            '600N bound is diagnostic numerical scope, not a measured physical ceiling',
            'No189-second extension or independent trajectory run because35-second candidates already regressed'])
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    sources=[Path(__file__),Path('scripts/agent/real2sim/replay_length_response_gpu.py'),Path('scripts/agent/real2sim/nonlinear_spring.py'),
        Path('scripts/agent/real2sim/report_length_response_fit.py'),Path('scripts/agent/real2sim/seed_nonlinear_spring.py'),Path('scripts/agent/real2sim/refine_nonlinear_spring.py')]
    for source in sources:(output/source.name).write_bytes(source.read_bytes())
    (output/'source-sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    print(json.dumps(result,indent=2))
