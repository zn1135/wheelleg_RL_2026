"""fudan_ppo_walk / run analysis. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def audit_fitted_run():
    """Audit an iteration-budget run, parameter identity and TensorBoard evidence."""

    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from ct_mjlab.envs.chuanliantui.fitted_leg_load import parameter_record


    from scripts.agent.shared.files import sha256 as sha


    def main():
        parser = argparse.ArgumentParser(audit_fitted_run.__doc__)
        parser.add_argument('--run', type=Path, required=True)
        parser.add_argument('--experiment', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        torch.set_num_threads(1)
        budget = json.loads((args.experiment / 'budget.json').read_text())
        process = json.loads((args.experiment / 'train-execution.json').read_text())
        report = json.loads((args.run / 'training_report.json').read_text())
        additional = budget.get('train_iterations', budget.get('additional_iterations'))
        start, n = budget.get('start_iteration', 0), budget['num_envs']
        target = start + additional
        initial = torch.load(args.run / 'model_initial.pt', map_location='cpu', weights_only=False)
        final = torch.load(args.run / 'model_final.pt', map_location='cpu', weights_only=False)
        assert process['exit_code'] == 0
        assert report['iterations'] == target
        assert report['iterations_added'] == report['iteration_budget'] == additional
        assert report['initial_iterations'] == start and report['stopped_by'] == 'iteration_budget'
        assert report['transitions'] == initial['transitions'] + additional * n * 48
        assert report['primary_updates'] == report['encoder_updates'] == target * 20
        assert not report['partial_update'] and not final['partial_update']
        if start == 0:
            assert final['initialization'] == initial['initialization'] == 'random_from_scratch_seed_1'
            assert final['resume_from'] is initial['resume_from'] is None
            assert initial['transitions'] == 0
            assert not initial['optimizer_state_dict']['state'] and not initial['encoder_optimizer_state_dict']['state']
        else:
            assert final['initialization'] == initial['initialization'] == 'resumed_learning_state_fresh_environment'
            source = Path(budget['resume_checkpoint'])
            assert final['resume_from'] == initial['resume_from']
            assert initial['resume_from']['sha256'] == sha(source) == budget['resume_checkpoint_sha256']
            assert initial['resume_from']['iterations'] == start
            # 完整模型/两优化器/RNG逐值恢复另由audit_resume_run核对。
            assert initial['optimizer_state_dict']['state'] and initial['encoder_optimizer_state_dict']['state']
        assert initial['iterations'] == start
        assert initial['primary_updates'] == initial['encoder_updates'] == start * 20
        assert final['iterations'] == target and final['transitions'] == report['transitions']
        assert final['num_envs'] == initial['num_envs'] == n
        for key in ('reset_contract', 'config', 'disturbances', 'command_sampling', 'physical_leg_load'):
            assert initial[key] == final[key], key
        for optimizer in ('optimizer_state_dict', 'encoder_optimizer_state_dict'):
            steps = {int(state['step']) for state in final[optimizer]['state'].values()}
            assert steps == {target * 20}, (optimizer, steps)
        assert all(torch.isfinite(value).all() for value in final['model_state_dict'].values())
        assert any(not torch.equal(value, initial['model_state_dict'][name])
                   for name, value in final['model_state_dict'].items())
        assert report['checkpoint_sha256'] == sha(args.run / 'model_final.pt')
        frozen = args.run / 'source/resources/robots/chuanliantui_new_1/mjlab/fitted_leg_load.json'
        assert final['physical_leg_load'] == parameter_record() == process['physical_leg_load']
        assert sha(frozen) == final['physical_leg_load']['sha256'] == budget['parameters_sha256']
        manifest = json.loads((args.run / 'source_sha256.json').read_text())
        prefix = 'mjlab_training/src/ct_mjlab/'
        source_checked = 0
        for name, digest in manifest.items():
            assert sha(Path(name)) == digest, 'Live source changed during training: ' + name
            if name.startswith(prefix):
                assert sha(args.run / 'source/ct_mjlab' / name.removeprefix(prefix)) == digest, name
                source_checked += 1
        checkpoints = []
        for path in sorted(args.run.glob('model_*.pt')):
            suffix = path.stem.removeprefix('model_')
            if suffix.isdigit():
                assert int(suffix) <= target
                checkpoints.append(dict(path=str(path), iteration=int(suffix), sha256=sha(path)))
        assert any(row['iteration'] == target for row in checkpoints)
        events = EventAccumulator(str(args.run), size_guidance={'scalars': 0}).Reload()
        rewards = json.loads((args.experiment / 'provenance/effective-config.json').read_text())['env']['rewards']['scales']
        scalar_tags = ['Train/reward'] + ['Rewards/' + name for name in rewards]
        expected_steps = list(range(start + 1, target + 1))
        values = {}
        for tag in scalar_tags:
            rows = events.Scalars(tag)
            assert [row.step for row in rows] == expected_steps, tag
            assert all(torch.isfinite(torch.tensor(row.value)) for row in rows), tag
            values[tag] = [row.value for row in rows]
        sum_error = max(abs(sum(values['Rewards/' + name][i] for name in rewards) - values['Train/reward'][i])
                        for i in range(additional))
        assert sum_error < 1e-6
        result = dict(passed=True, iterations=target, initial_iterations=start, additional_iterations=additional,
                      transitions=report['transitions'],
                      primary_updates=target * 20, encoder_updates=target * 20,
                      physical_leg_load=final['physical_leg_load'], source_files_verified=source_checked,
                      parameter_snapshot_sha256=sha(frozen), final_checkpoint_sha256=sha(args.run / 'model_final.pt'),
                      initial_checkpoint_sha256=sha(args.run / 'model_initial.pt'),
                      tensorboard_reward_tags=len(scalar_tags), tensorboard_steps=additional,
                      reward_sum_max_error=sum_error, checkpoints=checkpoints, process_exit_code=process['exit_code'],
                      scope='Counts, initialization or resume identity, unchanged source/parameter identity, finite weights and reward logs; not motion acceptance')
        with args.output.open('x') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'checkpoints'}, indent=2))

    main()


def audit_iteration_run():
    """Audit completed iteration-budget checkpoints and source snapshots, without inference."""
    import argparse,hashlib,json
    import torch

    p=argparse.ArgumentParser(audit_iteration_run.__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    budget=json.loads((a.experiment/'budget.json').read_text());target=budget['iteration_budget']
    process_path=a.experiment/'process-result.json'
    process_exit_verified=process_path.exists()
    process=json.loads((process_path if process_exit_verified else a.experiment/'process-exit-observation.json').read_text())
    report=json.loads((a.run/'training_report.json').read_text())
    if process_exit_verified:assert process['returncode']==0
    else:assert process['training_process_returncode'] is None and process['training_pid_not_running']
    assert report['stopped_by']=='iteration_budget'
    assert report['iteration_budget']==report['iterations']==target
    assert report['transitions']==target*budget['num_envs']*budget['rollout_steps']
    assert report['primary_updates']==report['encoder_updates']==target*20
    assert not report['partial_update'] and report['checkpoint_sha256']==sha(a.run/'model_final.pt')
    initial=torch.load(a.run/'model_initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(a.run/'model_final.pt',map_location='cpu',weights_only=False)
    assert initial['iterations']==initial['transitions']==initial['primary_updates']==initial['encoder_updates']==0
    assert initial['initialization']==final['initialization']=='random_from_scratch_seed_1'
    assert not initial['optimizer_state_dict']['state'] and not initial['encoder_optimizer_state_dict']['state']
    assert final['reset_contract']==initial['reset_contract']
    assert final['iterations']==target and final['transitions']==report['transitions']
    assert not final['partial_update']
    optimizer_steps={}
    for name in ('optimizer_state_dict','encoder_optimizer_state_dict'):
        values=[int(state['step']) for state in final[name]['state'].values()]
        assert values and set(values)=={target*20}
        optimizer_steps[name]=dict(parameters_with_state=len(values),minimum=min(values),maximum=max(values))
    assert all(torch.isfinite(value).all() for value in final['model_state_dict'].values())
    assert (final['model_state_dict']['std']>0).all()
    changed=any(not torch.equal(value,initial['model_state_dict'][name]) for name,value in final['model_state_dict'].items())
    assert changed
    checkpoints=[]
    for i in range(100,target+1,100):
        path=a.run/f'model_{i}.pt';saved=torch.load(path,map_location='cpu',weights_only=False)
        assert saved['iterations']==i and saved['primary_updates']==saved['encoder_updates']==i*20
        assert saved['transitions']==i*budget['num_envs']*budget['rollout_steps']
        checkpoints.append(dict(iteration=i,path=str(path),sha256=sha(path)))
    manifest=json.loads((a.run/'source_sha256.json').read_text());checked=0
    prefix='mjlab_training/src/ct_mjlab/'
    for name,digest in manifest.items():
        if name.startswith(prefix):
            assert sha(a.run/'source/ct_mjlab'/name.removeprefix(prefix))==digest,name
            checked+=1
    baseline=json.loads((a.experiment/'baseline_sha256.json').read_text())
    changed_source=[name for name,digest in baseline.items() if manifest[name]!=digest]
    assert set(Path(name).name for name in changed_source)=={'__main__.py','runner.py'}
    result=dict(passed=True,scope='Counts, optimizer states, finite parameters and captured source; no behavioral validation',
        iterations=target,transitions=report['transitions'],primary_updates=target*20,encoder_updates=target*20,
        optimizer_steps=optimizer_steps,parameters_changed=bool(changed),parameter_finiteness=True,
        initial_checkpoint_sha256=sha(a.run/'model_initial.pt'),final_checkpoint_sha256=sha(a.run/'model_final.pt'),
        source_files_verified=checked,budget_only_source_changes=changed_source,checkpoints=checkpoints,
        process=process,process_exit_verified=process_exit_verified,training=report,physics_steps=0,optimizer_updates=0,network_forwards=0,
        behavior_accepted=False,cpu_launch_resolved=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('checkpoints','training')},indent=2))


def diagnose_launch_cause():
    """Offline energy and closed-loop audit of the saved zero-action launch sample."""
    import mujoco
    import numpy as np

    p=argparse.ArgumentParser(diagnose_launch_cause.__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    # 禁止物理积分；仅对已保存姿态计算惯性、几何和势能。
    def forbidden(*args,**kwargs):raise RuntimeError('Offline audit must not integrate physics')
    for name in ('mj_step','mj_step1','mj_step2'):setattr(mujoco,name,forbidden)
    fixture=a.root/'precheck-v2/fixtures'
    model_path=fixture/'model.mjb';initial_path=fixture/'precheck_18_initial.npz'
    model=mujoco.MjModel.from_binary_path(str(model_path));data=mujoco.MjData(model)
    mapping=json.loads((fixture/'mapping.json').read_text())
    with np.load(initial_path) as f:initial={k:f[k].copy() for k in f.files}
    for key in ('body_mass','body_inertia','body_ipos','geom_friction','geom_solref'):
        getattr(model,key)[:]=initial[key]
    mujoco.mj_setConst(model,data)
    legs=np.array([0,1,3,4]);qadr=np.array(mapping['motor_q'])[legs]
    gains=60.*initial['kp'][legs]*initial['strength'][legs]
    target=np.clip(initial['nominal'][legs],np.array(mapping['reference'])[legs]-3.14,
        np.array(mapping['reference'])[legs]+3.14)
    motor_ids=np.array(mapping['motor_ids'])[legs]
    assert np.all(model.actuator_gainprm[motor_ids,0]==1.)
    assert np.all(model.actuator_gear[motor_ids,0]==1.) and not np.any(model.jnt_stiffness)

    def energy_parts():
        gravity=-float(np.sum(model.body_mass[:,None]*data.xipos*model.opt.gravity))
        compression=np.maximum(.01-data.qpos[mapping['spring_q']],0.)
        spring=float(np.sum(np.where(compression<=.09,.5*(150./.09)*compression**2,
            .5*(150./.09)*.09**2+150.*(compression-.09))))
        error=np.abs(target-data.qpos[qadr])
        # 固定目标位置PD的位置项可写成势能；饱和区用线性段接续。
        pd=float(np.sum(np.where(error<=40./gains,.5*gains*error**2,
            40.*error-.5*1600./gains)))
        return dict(gravity_J=gravity,gas_spring_J=spring,pd_position_J=pd,
            potential_lower_bound_J=gravity+spring+pd)

    data.qpos[:]=initial['qpos'];data.qvel[:]=initial['qvel']
    mujoco.mj_forward(model,data);mujoco.mj_energyVel(model,data)
    initial_energy=energy_parts();initial_energy['kinetic_J']=float(data.energy[1])
    initial_energy['total_J']=initial_energy['potential_lower_bound_J']+initial_energy['kinetic_J']
    nominal_error=float(np.abs(data.qpos[qadr]-target).max())
    rows=[];inputs={}
    for engine,folder in [('GPU','precheck-v2'),('CPU','precheck-v2-native-recorded')]:
        path=a.root/folder/'precheck_18.npz';inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as f:
            for time_s,pose in zip(f['qpos_time'],f['qpos'],strict=True):
                data.qpos[:]=pose;data.qvel[:]=0.;mujoco.mj_fwdPosition(model,data)
                ids=np.flatnonzero(np.asarray(data.efc_type)==mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                worst=ids[np.abs(data.efc_pos[ids]).argmax()]
                eq_id=int(data.efc_id[worst]);eq_rows=ids[np.asarray(data.efc_id)[ids]==eq_id]
                penetration=float(min(0.,data.contact.dist[:data.ncon].min())) if data.ncon else 0.
                tick=int(round(float(time_s)/.002));parts=energy_parts()
                rows.append(dict(engine=engine,time_s=float(time_s),root_height_m=float(pose[2]),
                    equality_max_abs_component_m=float(np.abs(data.efc_pos[worst])),
                    equality_name=model.equality(eq_id).name,
                    equality_vector_m=data.efc_pos[eq_rows].tolist(),
                    deepest_contact_distance_m=penetration,
                    recorded_base_contact_N=float(f['base_contact'][tick]),
                    recorded_vertical_velocity_m_s=float(f['linear_world'][tick,2]),**parts))
    selected=[r for r in rows if any(abs(r['time_s']-t)<1e-8 for t in (0.,.94,.95,.96,.97,1.,1.26))]
    collision=np.flatnonzero((model.geom_contype!=0)&(model.geom_bodyid==mapping['base']))[0]
    report=dict(mode='saved_state_offline_causal_evidence_not_integration_comparison',
        mujoco_version=mujoco.__version__,physics_integration_steps=0,network_forwards=0,optimizer_updates=0,
        initial_energy=initial_energy,initial_pd_target_error_max_rad=nominal_error,
        contact_solref=model.geom_solref[collision].tolist(),contact_solimp=model.geom_solimp[collision].tolist(),
        nominal_contact_damping_ratio=float(-model.geom_solref[collision,1]/(2*np.sqrt(-model.geom_solref[collision,0]))),
        integrator=mujoco.mjtIntegrator(model.opt.integrator).name,timestep_s=float(model.opt.timestep),
        selected_states=selected,states=rows,inputs_sha256=inputs,
        interpretation='Large nonphysical energy gain and loop violation occur at CPU impact; contact/constraint/control numerical instability is strongly indicated',
        unresolved='No original per-substep joint velocity, torque, solver iteration or residual logs; cannot isolate integration versus contact/constraint/control contributions',
        limitations=['Potential is a lower bound on the audited physical/P-D storage model, not an exact MuJoCo soft-constraint energy invariant',
            'Contact penetration and constraint residual are CPU static reconstructions of saved 100 Hz poses; impact peak is recorded at 500 Hz',
            'Fixed PD targets, zero policy action, positive damping and fixed spring curve are required for the energy interpretation',
            'No 0.5 ms run or force/solver ablation was performed'])
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(initial_energy=initial_energy,selected_states=selected),indent=2))


def diagnose_precheck_launch():
    """Read saved precheck traces and inspect mesh clearance; never step physics."""
    import mujoco
    import numpy as np
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import mesh_vertices

    p=argparse.ArgumentParser(diagnose_precheck_launch.__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(a.root/'precheck-v2/fixtures/model.mjb'))
    data=mujoco.MjData(model)
    collision=[i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith('robot/') and
        (model.geom_contype[i] or model.geom_conaffinity[i])]
    assert all(model.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH for i in collision)
    rows=[]
    for engine,folder in [('GPU','precheck-v2'),('CPU','precheck-v2-native-recorded')]:
        for i in range(20):
            path=a.root/folder/f'precheck_{i}.npz'
            with np.load(path) as f:
                t=f['time'];z=f['position'][:,2];vz=f['linear_world'][:,2];force=f['base_contact']
                def event(index):
                    return dict(time_s=float(t[index]),root_height_m=float(z[index]),
                        world_vertical_velocity_m_s=float(vz[index]),base_contact_N=float(force[index]))
                peak=int(z.argmax());pose_index=int(np.abs(f['qpos_time']-t[peak]).argmin())
                # 仅重建已录制姿态的几何，确认高点是实际离地而非镜头运动。
                data.qpos[:]=f['qpos'][pose_index];mujoco.mj_kinematics(model,data)
                clearance=min(float(mesh_vertices(model,data,j)[:,2].min()) for j in collision)
                rows.append(dict(engine=engine,sample=f'precheck_{i}',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    initial=event(0),peak_height=event(peak),peak_upward_velocity=event(int(vz.argmax())),
                    peak_base_contact=event(int(force.argmax())),base_contact_peak_weight_ratio=float(force.max()/f['weight'][0]),
                    nearest_peak_pose_time_s=float(f['qpos_time'][pose_index]),
                    minimum_robot_collision_mesh_height_at_nearest_peak_m=clearance))
    report=dict(physics_integration_steps=0,network_forwards=0,optimizer_updates=0,samples=rows,
        conclusion='CPU sample18 launches after a large recorded impact; finite-state checks do not establish dynamic validity',
        cause='Unresolved: saved traces lack full joint velocities, torques, and solver internals; no integration-step comparison was run')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([row for row in rows if row['sample']=='precheck_18'],indent=2))


def report_refresh_probe():
    """Read completed timing/action probes and report measured effects without new dynamics."""

    import numpy as np


    from scripts.agent.shared.files import sha256 as sha


    def first_difference(left,right,threshold,dt):
        difference=np.abs(left-right).reshape(len(left),-1)
        indices=np.flatnonzero((difference>threshold).any(axis=1))
        return dict(threshold=threshold,first_time_s=None if not len(indices) else int(indices[0])*dt,
            maximum_abs_difference=float(difference.max()))


    def averaged_body_velocity(data,k):
        if k==0:return None
        poses=data['states_qpos'];q=poses[k*5,3:7].astype(np.float64);q/=np.linalg.norm(q)
        world=(poses[k*5,:3]-poses[(k-1)*5,:3])/.01
        cross=np.cross(q[1:],world)
        return world-2.*q[0]*cross+2.*np.cross(q[1:],cross)


    def main():
        parser=argparse.ArgumentParser(report_refresh_probe.__doc__);parser.add_argument('--experiment',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
        root=args.experiment;args.output.mkdir(parents=True,exist_ok=False)
        budget=json.loads((root/'budget.json').read_text());mapping=json.loads((Path(budget['source_recording'])/'fixtures/mapping.json').read_text())
        runs={};meta={};inputs={};summaries={}
        v=np.asarray(mapping['motor_v']);wheel_response=np.asarray(mapping['wheel_response'])
        gains=np.array([1.,1.,wheel_response[0,0],1.,1.,wheel_response[1,0]])
        for folder in ('runs','repeat-audit'):
            for path in sorted((root/folder).glob('*.npz')):
                name=path.stem;meta[name]=json.loads(path.with_suffix('.json').read_text())
                assert meta[name]['complete'] and meta[name]['pd_steps']==500 and meta[name]['states']==501
                with np.load(path,allow_pickle=False) as saved:runs[name]={k:saved[k].copy() for k in saved.files}
                d=runs[name];assert all(np.isfinite(value).all() for value in d.values())
                assert d['pd_actuator_force_Nm'].shape==(500,6) and d['policy_history'].shape==(100,125)
                assert np.max(np.abs(d['pd_actuator_force_Nm']-d['pd_generalized_force_Nm']))<1e-5
                gain_error=float(np.max(np.abs(d['pd_actuator_force_Nm']-d['pd_motor_ctrl']*gains)))
                assert gain_error<2e-5
                pitch=d['states_row'][:,13];k=int(np.abs(pitch).argmax());force=d['states_row'][:,16]
                found=np.flatnonzero(force>10.)
                summaries[name]=dict(pitch_peak_deg=float(pitch[k]),pitch_peak_s=k*.002,
                    body_force_peak_N=float(force.max()),first_body_force_over10N_s=None if not len(found) else int(found[0])*.002,
                    applied_force_gain_check_max_error_Nm=gain_error,
                    warmstart_change_due_to_extra_forward_max=float(np.abs(d['pd_qacc_warmstart_after_refresh']-d['pd_qacc_warmstart_before_refresh']).max()),
                    estimator_evaluated=meta[name]['estimator_evaluated'])
                inputs[str(path)]=sha(path)
        assert len(runs)==10
        a=runs['cpu_pd_closed'];b=runs['cpu_end_closed'];g=runs['gpu_closed']
        identical={field:bool(np.array_equal(a[field],b[field])) for field in
            ('states_qpos','states_qvel','policy_action_raw','policy_obs','policy_estimated_velocity_scaled','pd_actuator_force_Nm')}
        assert all(identical.values())
        cpu_self={name:bool(np.array_equal(runs[name]['states_qpos'],runs[name.replace('_closed','_self_actions')]['states_qpos'])) for name in ('cpu_pd_closed','cpu_end_closed')}
        assert all(cpu_self.values())
        assert np.array_equal(g['policy_action_raw'],runs['gpu_self_actions']['policy_action_raw'])
        differences={field:[first_difference(g[field],a[field],eps,.01 if field.startswith('policy') else .002)
            for eps in (1e-4,.01,.1,.5,1.)] for field in ('policy_obs','policy_action_raw','policy_estimated_velocity_scaled','pd_actuator_force_Nm')}
        groups=dict(gyro=slice(0,3),gravity=slice(3,6),command=slice(6,9),leg_position=slice(9,13),
            motor_velocity=slice(13,19),previous_action=slice(19,25))
        group_diff={name:first_difference(g['policy_obs'][:,slot],a['policy_obs'][:,slot],1e-4,.01) for name,slot in groups.items()}
        assert group_diff['command']['maximum_abs_difference']==0.
        timeline={};limits={}
        for name in ('gpu_closed','cpu_pd_closed'):
            d=runs[name];timeline[name]=[]
            for k in (0,4,10,15,20,25,26,28,30,31):
                p=k*5
                timeline[name].append(dict(time_s=k*.01,estimated_vx_m_s=float(d['policy_estimated_velocity_scaled'][k,0]/2),
                    actual_vx_m_s=float(d['policy_true_velocity_body'][k,0]),action_raw=d['policy_action_raw'][k].tolist(),
                    position_difference_velocity_body=None if k==0 else averaged_body_velocity(d,k).tolist(),
                    pd_target=d['pd_pd_target'][p].tolist(),actual_torque_Nm=d['pd_actuator_force_Nm'][p].tolist(),
                    wheel_qvel_rad_s=d['pd_qvel_pre'][p,v[[2,5]]].tolist(),wheel_nominal_torque_Nm=d['pd_nominal_pd_torque'][p,[2,5]].tolist()))
            before_contact=slice(100,157)  # .200 <= t < .314, same interval for both engines.
            velocity=d['pd_qvel_pre'][before_contact][:,v[[2,5]]]
            nominal=d['pd_nominal_pd_torque'][before_contact][:,[2,5]]
            actual=d['pd_actuator_force_Nm'][before_contact][:,[2,5]]
            along=np.maximum(np.sign(nominal)*velocity,0.)
            zero=(np.abs(actual)<.01)&(np.abs(nominal)>1.)
            limits[name]=dict(window_s=[.2,.314],wheel_response=wheel_response.tolist(),
                zero_actual_despite_nominal_over1Nm_fraction=zero.mean(axis=0).tolist(),
                at_or_over_drive_cutoff_fraction=(along>=wheel_response[:,1]).mean(axis=0).tolist(),
                mean_abs_actual_torque_Nm=np.abs(actual).mean(axis=0).tolist(),
                leg_nominal_torque_at40Nm_fraction=(np.abs(d['pd_nominal_pd_torque'][:157][:,[0,1,3,4]])>=39.99).mean(axis=0).tolist(),
                wheel_target_at150_fraction=(np.abs(d['pd_pd_target'][:157][:,[2,5]])>=150.).mean(axis=0).tolist())
        paired_initial=dict(qpos_equal=bool(np.array_equal(g['states_qpos'][0],a['states_qpos'][0])),
            qvel_equal=bool(np.array_equal(g['states_qvel'][0],a['states_qvel'][0])),
            obs_max_abs_difference=float(np.abs(g['policy_obs'][0]-a['policy_obs'][0]).max()),
            action_max_abs_difference=float(np.abs(g['policy_action_raw'][0]-a['policy_action_raw'][0]).max()))
        assert paired_initial['qpos_equal'] and paired_initial['qvel_equal']
        r=g['policy_estimated_velocity_scaled']/2.;truth=g['policy_true_velocity_body']
        source=Path(budget['source_recording'])/'traces/diagnostic_2.npz'
        with np.load(source) as original:
            original_peak=float(np.abs(original['roll_pitch_deg'][:,1]).max())
            original_pose_diff=float(np.abs(original['qpos'][:101]-g['states_qpos'][::5]).max())
        result=dict(scope='Same7000-v2 diagnostic_2 initial state,1s probes; no production correction or behavior acceptance',
            summaries=summaries,paired_initial=paired_initial,refresh_timing_state_and_action_identical=identical,
            cpu_self_replays_bit_identical=cpu_self,first_differences=differences,observation_group_differences=group_diff,
            timeline=timeline,motor_limits=limits,
            initial_estimate_m_s=r[0].tolist(),initial_actual_velocity_m_s=truth[0].tolist(),
            gpu_original_peak_deg=original_peak,gpu_new_peak_deg=abs(summaries['gpu_closed']['pitch_peak_deg']),
            gpu_repeat_peak_deg=abs(summaries['gpu_repeat']['pitch_peak_deg']),gpu_original_vs_new_pose_max_difference=original_pose_diff,
            gpu_self_replay_action_identical=True,gpu_self_replay_reproduces_closed_state=bool(np.array_equal(g['states_qpos'],runs['gpu_self_actions']['states_qpos'])),
            conclusions=['CPU forward placement does not cause the extra pitch in this case; pose/action/actuator force match bit-for-bit',
                'Only contact-force reporting changes with forward placement',
                'Startup estimate has wrong forward-speed sign on both engines; later CPU estimate underestimates backward speed',
                'CPU commands reach wheel-speed target limits and actual wheel effort intermittently vanishes near the calibrated drive cutoff',
                'Long fixed-action replay is unstable even on the same GPU; cannot use cross-engine replay peaks as a clean causal decomposition'],
            limitations=['No intervention selectively corrected estimator outputs or the drive curve; causal contribution sizes are not established',
                'Fixed policy actions keep local PD/spring feedback active; this is not identical applied-torque playback',
                'GPU closed repeats have small numerical differences and new instrumented baseline differs from old12.24deg recording',
                'One initial state for1s; no full15-case regression or new training'],
            inputs_sha256=inputs,additional_physics_steps=0,additional_model_forwards=0,optimizer_updates=0)
        (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,2,figsize=(13,11),constrained_layout=True)
        colors={'gpu_closed':'#167e57','cpu_pd_closed':'#c94333','cpu_end_closed':'#343d48'}
        for name in ('gpu_closed','cpu_pd_closed','cpu_end_closed'):
            d=runs[name];t=np.arange(501)*.002
            axes[0,0].plot(t,d['states_row'][:,13],label=name,color=colors[name],ls='--' if name=='cpu_end_closed' else '-')
        for name in ('gpu_closed','cpu_pd_closed'):
            d=runs[name];t=np.arange(100)*.01;tp=np.arange(500)*.002;c=colors[name]
            axes[0,1].plot(t,d['policy_estimated_velocity_scaled'][:,0]/2,color=c,label=name+' estimated')
            axes[0,1].plot(t,d['policy_true_velocity_body'][:,0],color=c,ls='--',label=name+' true')
            axes[1,0].plot(tp,d['pd_pd_target'][:,2],color=c,label=name)
            axes[1,1].plot(tp,d['pd_pd_target'][:,1],color=c,label=name)
            axes[2,0].plot(tp,d['pd_actuator_force_Nm'][:,2],color=c,label=name,alpha=.85,lw=.9)
        for name,label,color,style in [('gpu_closed','GPU closed','#167e57','-'),('gpu_self_actions','GPU own actions replay','#7c4197','-'),
                ('cpu_pd_closed','CPU closed','#c94333','-'),('cpu_pd_self_actions','CPU own actions replay','#343d48','--')]:
            axes[2,1].plot(np.arange(501)*.002,runs[name]['states_row'][:,13],label=label,color=color,ls=style)
        titles=[('Changing CPU refresh timing does not change pitch','Pitch (deg)'),
            ('Velocity estimate differs from actual motion','Body vx (m/s)'),('Left wheel target reaches -150rad/s','Target speed (rad/s)'),
            ('Leg motor lf00 target also diverges','Target angle (rad)'),('Actual left wheel torque near drive cutoff','Applied torque (Nm)'),
            ('Own-action replay: CPU exact, GPU open-loop unstable','Pitch (deg)')]
        for axis,(title,ylabel) in zip(axes.flat,titles):
            axis.set(title=title,ylabel=ylabel,xlabel='Time (s)');axis.grid(alpha=.2);axis.legend(fontsize=7)
        for axis in [axes[0,1],axes[1,0],axes[1,1],axes[2,0]]:axis.set_xlim(0.,.5)
        axes[1,0].axhline(-150.,color='#777777',ls=':',lw=1)
        fig.savefig(args.output/'timing-feedback.png',dpi=150);plt.close(fig)
        lines=['# 同初态刷新时序与动作/力矩对照','',
            '**主要结论：CPU每2ms与每10ms刷新，姿态、关节速度、策略输入/动作和实际电机力矩逐位相同，峰值均24.337°。刷新频率不是这例额外倾角的原因；此前优先怀疑该项，被本次对照否定。接触力记录的相位/峰值会改变，不应与运动状态改变混为一谈。**','',
            '按用户授权，同一7000轮v2模型/diagnostic_2初态，最初8组1s探针，因新GPU基线与旧录像略不同，又在同一截止内补2组必要重复性核对。初始qpos/qvel逐位相同，夹具所有数组核对，PD/物理/模型/奖励/生产源保持；只有独立诊断中的forward位置是对照因素。','',
            '| 运行 | 最大pitch | 峰值时刻 | 机身接触峰值(N) |', '|---|---:|---:|---:|']
        for name,row in summaries.items():lines.append(f"| {name} | {row['pitch_peak_deg']:.3f}° | {row['pitch_peak_s']:.3f}s | {row['body_force_peak_N']:.2f} |")
        lines.extend(['','## 新记录给出的放大链路','',
            f"初始真实vx={truth[0,0]:.6f}m/s，估速={r[0,0]:.6f}m/s，方向相反；两个引擎几乎相同。encoder训练目标为速度×2，报告已除2还原为m/s。首次历史来自重复首帧，无法包含真正的过去运动；但没有做只修正估速的干预，不能把错误全部归给历史填充。",'',
            '约.04s起，陀螺仪/电机速度输入和动作出现可见分叉；命令槽始终一致。到.30s，GPU估速−1.509、实际瞬时−1.378m/s；CPU估速−.955、实际瞬时−1.429m/s。训练的估速监督采用最近10ms位置差分，而非瞬时qvel；用同一口径重算，此刻CPU为−1.408m/s、GPU为−1.359m/s，CPU偏慢仍然明显，不能用采样定义差别解释。复位首帧缺少过去位置，原训练代码将该差分状态初始化为0，这与真实初速不同，初始估速误差应连同冷启动可观测性理解。CPU同时输出更大的轮子动作和不同的腿目标，随后姿态过冲。估速误差与动作变化形成了可观测链条，但二者可能互相放大，尚未独立干预确认各自贡献。','',
            'CPU轮速目标从.260s起顶到±150rad/s，GPU在机身触地前没有顶到此上限；.30s左轮目标CPU−150、GPU−124.17rad/s。实际轮速却接近电机响应模型的62.54/63.71rad/s驱动截止，名义PD仍在请求驱动力时，实际力矩会间歇归零。例如.28s CPU双轮名义力矩−3.9/+3.9Nm，实际两轮均0；.30s CPU左轮仍0，GPU左轮约−4.82Nm。该力矩曲线是原有G/V/p物理响应，本次未修改。不能把它未经对照就称作唯一根因，也不能直接提高物理边界。','',
            '四腿在起步触地前没有撞到±40Nm名义力矩限制；因此不能把本例简单解释为腿力矩限幅不足。轮子实际扭矩还包含XML固定增益，约7.2Nm峰值并不等于名义PD的3.9Nm限制被代码漏掉；两者均保存并核对了实际actuator_force与广义关节力。','',
            '## 对照有效性与限制','',
            'CPU自身动作重放与闭环轨迹逐位一致；两种刷新时序的所有姿态/动作也一致。GPU闭环新采集两次峰值10.822°/10.826°，与旧12.244°有差异，所以本次因果比较使用同时记录的新基线，不把旧新差别归因于时序。GPU相同初态、重放自己的相同动作仍会随微小数值差逐步偏离，1s达到44.8°；CPU重放GPU动作达到47.8°。这种固定动作试验撤掉了神经策略反馈，连同引擎自身也会发散，不能用这些峰值干净地分摊CPU/GPU或估速的因果贡献。固定raw action也仍保留本地PD和弹簧反馈，并非固定实际力矩。','',
            '记录包含：100Hz当前25/历史125/估速/真实速度/raw和裁剪后动作；500Hz pre-qpos/qvel、PD目标（腿rad/轮rad/s）、名义PD力矩、实际ctrl/actuator_force/qfrc_actuator、采样电机速度、qacc_warmstart及独立当前姿态。固定动作分支没有执行估速，相关字段为占位值且metadata标estimator_evaluated=false，不当作零估速。','',
            '下一步优先做同一保存状态、同实际力矩输入的单个2ms响应对照，重点核.20～.31s转速触边附近，避免长开环重放的发散混淆；之后再用仅在诊断中校正估速的分支验证是否能减少触边和过冲。正式模型/控制/物理不据本次单例自动修改，也未追加训练。','',
            '[六项时间曲线](timing-feedback.png)、[完整指标JSON](report.json)、[原始记录目录](../runs/)、[预算与实际计数](../completion.json)。'])
        (args.output/'README.md').write_text('\n'.join(lines)+'\n')
        for path,digest in inputs.items():assert sha(Path(path))==digest
        print(json.dumps(dict(refresh_timing_identical=identical,initial_velocity_estimate=r[0].tolist(),initial_velocity_true=truth[0].tolist(),
            motor_limits=limits,additional_physics_steps=0,additional_model_forwards=0),indent=2))

    main()


def summarize_diagnostic():
    """Summarize a diagnostic subset without presenting it as the formal matrix."""
    import argparse,json
    import numpy as np
    from .score import score

    p=argparse.ArgumentParser(summarize_diagnostic.__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    protocol=json.loads((a.directory/'protocol.json').read_text())
    assert protocol['mode']=='diagnostic_not_formal_acceptance'
    rows=[]
    for sample in protocol['samples']:
        path=a.directory/'traces'/(sample['id']+'.npz')
        if path.exists():
            with np.load(path) as data:row=score(sample,data)
        else:row=dict(sample_id=sample['id'],passed=False,complete=False)
        row['case']=sample['case'];rows.append(row)
    report=dict(mode='diagnostic_not_formal_acceptance',total=len(rows),
        technical_passed=sum(r['passed'] for r in rows),complete=sum(r['complete'] for r in rows),
        numerical_failures=sum(r.get('numerical_failure',False) for r in rows),samples=rows,
        final_acceptance='pending_user_video_review')
    (a.directory/'diagnostic_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
