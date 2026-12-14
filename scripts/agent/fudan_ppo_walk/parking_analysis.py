"""fudan_ppo_walk / parking analysis. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze_parking_com():
    """Offline CoM geometry from saved GPU parking poses; no physics or policy calls."""

    import mujoco
    import numpy as np

    parser = argparse.ArgumentParser(analyze_parking_com.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []; sources = {}; series = {}
    for height in ('h022', 'h026', 'h030'):
        reference_model = None
        for branch in ('8000_zero', '8000_plus1', '8000_plus2'):
            folder = args.recording / height / branch
            model_path = folder / 'fixtures/model.mjb'
            sources[str(model_path)] = hashlib.sha256(model_path.read_bytes()).hexdigest()
            model = mujoco.MjModel.from_binary_path(str(model_path))
            if reference_model is None:
                reference_model = model
            for field in ('body_mass', 'body_ipos', 'body_inertia'):
                assert np.array_equal(getattr(model, field), getattr(reference_model, field))
            data = mujoco.MjData(model)
            base = model.body('robot/base_link').id
            wheels = [model.body('robot/' + n).id for n in ('lfwheel', 'rfwheel')]
            masses = model.body_mass
            for sid in ('diagnostic_0', 'diagnostic_13', 'diagnostic_14'):
                path = folder / 'traces' / (sid + '.npz')
                sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path) as trace:
                    # 与旧报告一致：10～15秒，左闭右开；姿态100Hz、速度500Hz。
                    poses = trace['qpos'][(trace['qpos_time'] >= 10.) & (trace['qpos_time'] < 15.)]
                    mask = (trace['time'] >= 10.) & (trace['time'] < 15.)
                    pitch = trace['roll_pitch_deg'][mask, 1]
                    speed = trace['linear_body'][mask, 0]
                    encoder = trace['encoder_m_s'][(trace['policy_time'] >= 10.) & (trace['policy_time'] < 15.), 0]
                geometry = []
                for qpos in poses:
                    data.qpos[:] = qpos
                    # 只算已保存姿态的运动学和质量加权位置，不积分运动方程。
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)
                    com = np.sum(data.xipos * masses[:, None], axis=0) / masses.sum()
                    np.testing.assert_allclose(com, data.subtree_com[base], atol=1e-12)
                    axis = data.xpos[wheels].mean(axis=0)
                    rotation = data.xmat[base].reshape(3, 3)
                    forward = rotation[:, 0].copy(); forward[2] = 0.
                    forward /= np.linalg.norm(forward)
                    delta = com - axis
                    body_delta = data.xipos[base] - axis
                    origin_delta = data.xpos[base] - axis
                    geometry.append([delta @ forward, delta[2], body_delta @ forward,
                                     origin_delta @ forward, *((rotation.T @ delta)[[0, 2]])])
                geometry = np.asarray(geometry)
                series[(height, branch, sid)] = geometry
                mean = geometry.mean(axis=0)
                rows.append(dict(height=height, branch=branch, sample=sid, samples=len(poses),
                    pitch_deg=float(pitch.mean()), vx_m_s=float(speed.mean()),
                    encoder_vx_m_s=float(encoder.mean()), mass_kg=float(masses.sum()),
                    com_axle_forward_mm=float(mean[0]*1000),
                    com_axle_forward_std_mm=float(geometry[:, 0].std()*1000),
                    com_above_axle_mm=float(mean[1]*1000),
                    base_com_axle_forward_mm=float(mean[2]*1000),
                    base_origin_axle_forward_mm=float(mean[3]*1000),
                    com_axle_body_x_mm=float(mean[4]*1000),
                    com_axle_body_z_mm=float(mean[5]*1000)))
    for row in rows:
        old = next(r for r in rows if r['height'] == row['height'] and r['sample'] == row['sample'] and r['branch'] == '8000_zero')
        delta = np.deg2rad(row['pitch_deg'] - old['pitch_deg'])
        # 冻结原腿形后，绕轮轴增加相同pitch的几何估算；不是新的可实现动态轨迹。
        predicted = old['com_axle_forward_mm'] * np.cos(delta) + old['com_above_axle_mm'] * np.sin(delta)
        row['frozen_pose_rotation_shift_mm'] = float(predicted - old['com_axle_forward_mm'])
        row['observed_com_shift_mm'] = row['com_axle_forward_mm'] - old['com_axle_forward_mm']
        row['pose_adjustment_residual_mm'] = row['com_axle_forward_mm'] - predicted
    result = dict(rows=rows, input_sha256=sources, window_s=[10., 15.],
        definition='Mass-weighted whole robot CoM minus midpoint of wheel body origins, projected on horizontal body-forward axis; positive is forward',
        scope='Saved zero-extra-delay GPU trajectories, 8000 model, three heights x three parking cases x 0/1/2deg; offline position kinematics only',
        limitation='A correlation and frozen-pose geometry comparison, not independent mass/COM or policy/encoder causal intervention; axle proxy is not contact CoP',
        physics_steps=0, policy_forwards=0, optimizer_updates=0)
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print('height branch pitch_deg vx_m_s com_x_mm com_z_mm frozen_rotation_mm residual_mm')
    for height in ('h022', 'h026', 'h030'):
        for branch in ('8000_zero', '8000_plus1', '8000_plus2'):
            group = [r for r in rows if r['height'] == height and r['branch'] == branch]
            keys = ('pitch_deg', 'vx_m_s', 'com_axle_forward_mm', 'com_above_axle_mm', 'frozen_pose_rotation_shift_mm', 'pose_adjustment_residual_mm')
            print(height, branch, *[f'{np.mean([r[k] for r in group]):.5f}' for k in keys])


def diagnose_parking():
    """Bounded GPU parking estimator intervention; no training or production policy changes."""
    import time
    PROCESS_STARTED=time.time()
    from contextlib import ExitStack
    import signal
    from unittest.mock import patch
    import numpy as np
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from ct_mjlab.fudan_ppo_walk.contract import RESET_V2_CONTRACT
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
    from ct_mjlab.fudan_ppo_walk.measurement import configure_samples,update_evaluation_commands,gpu_row,arrays
    from .evaluate import command

    BRANCHES=('baseline','true_vx_at_parking','true_xyz_at_parking')
    CASES={'diagnostic_0':(2.,7.),'diagnostic_13':(10.,15.),'diagnostic_14':(10.,15.)}


    from scripts.agent.shared.files import sha256 as sha


    def intervention(estimate,label,active,branch):
        result=estimate.clone()
        if branch=='true_vx_at_parking':result[active,0]=2.*label[active,0]
        elif branch=='true_xyz_at_parking':result[active]=2.*label[active]
        elif branch!='baseline':raise ValueError(branch)
        return result


    def check():
        estimate=torch.arange(12,dtype=torch.float32).reshape(4,3)
        label=torch.full((4,3),-.051);active=torch.tensor([False,True,False,True])
        for branch in BRANCHES:
            used=intervention(estimate,label,active,branch)
            assert torch.equal(used[~active],estimate[~active])
            if branch=='baseline':assert torch.equal(used,estimate)
            elif branch=='true_vx_at_parking':
                assert torch.equal(used[:,1:],estimate[:,1:]) and torch.equal(used[active,0],2*label[active,0])
            else:assert torch.equal(used[active],2*label[active])
        return dict(passed=True,branches=3,label_scale=2.,physics_steps=0,model_forwards=0,optimizer_updates=0)


    def run(args):
        args.output.mkdir(parents=True,exist_ok=False)
        start=PROCESS_STARTED;deadline=start+args.budget_seconds;stop=deadline-15.
        def guard():
            if time.time()>=stop:raise TimeoutError('Diagnostic compute budget exhausted')
        def terminated(*a):raise TimeoutError('External diagnostic deadline reached')
        signal.signal(signal.SIGTERM,terminated)
        def forbidden(*a,**kw):raise AssertionError('Optimizer updates forbidden')
        source=args.recording
        items=json.loads((source/'protocol.json').read_text())['samples']
        assert len(items)==15 and all(not x['randomized'] for x in items)
        assert {x['id'] for x in items}=={f'diagnostic_{i}' for i in range(15)}
        cfg=from_task_config()
        assert not (cfg.action_delay or cfg.sensor_delay or cfg.pushes),'Freeze zero-added-disturbance baseline'
        files=[args.checkpoint,*Path('mjlab_training/src/ct_mjlab/fudan_ppo_walk').glob('*.py'),
            *Path('mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk').glob('*.py'),
            *Path('mjlab_training/src/ct_mjlab/rsl_rl').rglob('*.py'),
            Path('resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'),Path(__file__)]
        protected={str(p):sha(p) for p in files}
        budget=dict(started_unix=start,deadline_unix=deadline,compute_stop_unix=stop,budget_seconds=args.budget_seconds,
            checkpoint=str(args.checkpoint),checkpoint_sha256=sha(args.checkpoint),recording=str(source),
            branches=BRANCHES,windows=CASES,source_sha256=protected,optimizer_updates=0,
            scope='Frozen7000-v2 GPU counterfactual diagnostic; not deployable policy or final acceptance')
        (args.output/'budget.json').write_text(json.dumps(budget,indent=2)+'\n')
        results=[];env=None;encoder_calls=actor_calls=physical_steps=0;error=None
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.optim.Adam,'step',side_effect=forbidden))
            stack.enter_context(patch.object(torch.optim.SGD,'step',side_effect=forbidden))
            try:
                guard();torch.set_num_threads(1)
                policy,metadata=load_policy(args.checkpoint,'cuda:0')
                assert metadata['iterations']==7000 and metadata['reset_contract']==RESET_V2_CONTRACT
                original={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
                for branch in BRANCHES:
                    guard();folder=args.output/branch;folder.mkdir()
                    torch.manual_seed(50001)
                    env=FudanEnv(15,seed=50001,randomized=True,reset_contract=metadata['reset_contract'],disturbances=cfg)
                    guard();obs,_=configure_samples(env,items,folder/'fixtures')
                    # Same layout and seeded parameters as the original15-environment replay.
                    for sample in items:
                        name=sample['id']+'_initial.npz'
                        with np.load(source/'fixtures'/name) as old,np.load(folder/'fixtures'/name) as new:
                            for key in old.files:assert np.array_equal(old[key],new[key]),(branch,name,key)
                    env.action.record_substeps=True
                    rows=[gpu_row(env.env).cpu().numpy()];poses=[env.env.sim.data.qpos.cpu().numpy().copy()]
                    records=[];post_torques=[];schema=None;completed=0;branch_error=None
                    starts=torch.tensor([CASES[s['id']][0] if s['id'] in CASES else float('inf') for s in items],device=env.device)
                    try:
                        with torch.inference_mode():
                            for step in range(1500):
                                guard();t=step*.01
                                obs=update_evaluation_commands(env,[command(s['case'],t) for s in items],obs)
                                raw,estimate=policy.act_inference(obs,env.history);encoder_calls+=1;actor_calls+=1
                                active=(t>=starts)&env.commands[:,:2].eq(0).all(-1)
                                used=intervention(estimate,env.linear,active,branch)
                                applied=raw
                                if branch!='baseline' and active.any():
                                    applied=policy.actor(torch.cat((obs,used),-1));actor_calls+=1
                                current=gpu_row(env.env)
                                values=dict(obs=obs,history=env.history,estimate_m_s=estimate/2.,used_m_s=used/2.,
                                    label_m_s=env.linear,instantaneous_m_s=current[:,3:6],command=env.commands,
                                    original_action=raw,applied_action=applied,
                                    wheel_target_rad_s=(applied[:,[2,5]].clamp(-100,100)*10.).clamp(-150,150),
                                    wheel_velocity_rad_s=env.env.sim.data.qvel[:,env.action._motor_v_adr][:,[2,5]],
                                    position=current[:,:3],roll_pitch_deg=current[:,12:14],
                                    intervention_active=(active if branch!='baseline' else torch.zeros_like(active))[:,None].float())
                                if schema is None:
                                    schema={};offset=0
                                    for key,value in values.items():schema[key]=[offset,offset+value.shape[1]];offset+=value.shape[1]
                                records.append(torch.cat(list(values.values()),-1).cpu().numpy())
                                guard();obs,_,_,_,_,_=env.step(applied,auto_reset=False,resample=False)
                                completed+=1;physical_steps+=15*5
                                rows.extend(torch.stack(env.action.substep_rows).cpu().numpy())
                                poses.append(env.env.sim.data.qpos.cpu().numpy().copy())
                                post_torques.append(env.action.torques.cpu().numpy().copy())
                                if step%300==0:print(json.dumps(dict(branch=branch,step=step,elapsed_s=time.time()-start)),flush=True)
                    except BaseException as exc:
                        branch_error=repr(exc);raise
                    finally:
                        records=np.asarray(records[:completed]);rows=np.asarray(rows);poses=np.asarray(poses)
                        trace=folder/'traces';trace.mkdir()
                        origins=env.env.scene.env_origins.cpu().numpy()
                        if completed:
                            data={k:records[:,:,a:b] for k,(a,b) in schema.items()}
                            np.savez_compressed(folder/'policy.npz',time=np.arange(completed)*.01,**data,
                                last_pd_torques_after_step=np.asarray(post_torques))
                            for i,sample in enumerate(items):
                                end=min(len(rows),round(sample['case']['duration']/.002)+1)
                                q=poses[:min(len(poses),round(sample['case']['duration']/.01)+1),i].copy();q[:,:3]-=origins[i]
                                np.savez_compressed(trace/(sample['id']+'.npz'),**arrays(rows[:end,i],q))
                        record=dict(branch=branch,complete=completed==1500,policy_steps=completed,error=branch_error,
                            initial_states_identical_to_source=True,finished_unix=time.time())
                        results.append(record);(folder/'execution.json').write_text(json.dumps(record,indent=2)+'\n')
                        (folder/'protocol.json').write_text(json.dumps(dict(samples=items,branch=branch,validation_engine='gpu',
                            disturbances=cfg.record(),intervention_windows=CASES),indent=2)+'\n')
                        env.close();env=None
                torch.cuda.synchronize()
                assert all(torch.equal(value,policy.state_dict()[key].cpu()) for key,value in original.items())
            except BaseException as exc:
                error=repr(exc)
            finally:
                if env is not None:env.close()
                unchanged=all(sha(p)==value for p,value in protected.items())
                report=dict(complete=len(results)==3 and all(x['complete'] for x in results),error=error,
                    branches=results,started_unix=start,finished_unix=time.time(),wall_s=time.time()-start,
                    encoder_batch_calls=encoder_calls,actor_batch_calls=actor_calls,
                    explicit_environment_physics_substeps=physical_steps,optimizer_updates=0,protected_files_unchanged=unchanged,
                    budget_exceeded=time.time()>deadline,backend_preparation='GPU environment initialization/capture included in wall clock, not explicit substep counter')
                (args.output/'execution.json').write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps(report,indent=2),flush=True)
        if error:raise RuntimeError(error)


    def analyze(root):
        report=json.loads((root/'execution.json').read_text());assert report['complete'] and not report['budget_exceeded']
        results={};datasets={}
        for branch in BRANCHES:
            with np.load(root/branch/'policy.npz') as saved:datasets[branch]={k:saved[k].copy() for k in saved.files}
            d=datasets[branch];results[branch]={}
            for name,(lo,hi) in CASES.items():
                i=int(name.split('_')[-1]);mask=(d['time']>=lo)&(d['time']<hi)
                assert mask.sum()==500
                with np.load(root/branch/'traces'/f'{name}.npz') as saved:
                    t=saved['time'];select=(t>=lo)&(t<hi)
                    speed=np.linalg.norm(saved['linear_world'][select,:2],axis=1)
                    first=round(lo/.002);last=round(hi/.002)
                    displacement=saved['position'][first:last+1,:2]-saved['position'][first,:2]
                    row=dict(mean_speed_m_s=float(speed.mean()),peak_speed_m_s=float(speed.max()),
                        net_dx_m=float(displacement[-1,0]),max_displacement_m=float(np.linalg.norm(displacement,axis=1).max()),
                        pitch_peak_deg=float(np.abs(saved['roll_pitch_deg'][select,1]).max()),
                        base_contact_peak_N=float(saved['base_contact'][select].max()))
                row.update(estimate_vx_m_s=float(d['estimate_m_s'][mask,i,0].mean()),
                    label_vx_m_s=float(d['label_m_s'][mask,i,0].mean()),
                    estimator_bias_m_s=float((d['estimate_m_s'][mask,i,0]-d['label_m_s'][mask,i,0]).mean()),
                    wheel_target_rad_s=d['wheel_target_rad_s'][mask,i].mean(0).tolist(),
                    wheel_velocity_rad_s=d['wheel_velocity_rad_s'][mask,i].mean(0).tolist())
                results[branch][name]=row
        comparisons={}
        for branch in BRANCHES[1:]:
            comparisons[branch]={}
            for name,(lo,hi) in CASES.items():
                i=int(name.split('_')[-1]);before=datasets[branch]['time']<lo
                baseline=results['baseline'][name]['max_displacement_m'];changed=results[branch][name]['max_displacement_m']
                comparisons[branch][name]=dict(drift_reduction_fraction=1-changed/baseline,
                    pre_intervention_max_position_difference_m=float(np.abs(datasets[branch]['position'][before,i]-datasets['baseline']['position'][before,i]).max()))
        result=dict(results=results,comparisons=comparisons,windows=CASES,execution=report,
            conclusion_scope='Nominal0.30m GPU intervention; true velocity is privileged diagnostic input, not a deployed repair')
        (root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


    def main():
        p=argparse.ArgumentParser(diagnose_parking.__doc__);p.add_argument('--check-only',action='store_true');p.add_argument('--analyze',type=Path)
        p.add_argument('--checkpoint',type=Path);p.add_argument('--recording',type=Path);p.add_argument('--output',type=Path)
        p.add_argument('--budget-seconds',type=float,default=300.)
        args=p.parse_args()
        if args.check_only:print(json.dumps(check(),indent=2));return
        if args.analyze:analyze(args.analyze);return
        if not args.checkpoint or not args.recording or not args.output:p.error('checkpoint, recording and output required')
        if not 0<args.budget_seconds<=300:p.error('This diagnostic is bounded to at most300 seconds')
        run(args)

    main()


def report_leg_jitter():
    """Read-only leg smoothness analysis of paired GPU qpos/action recordings."""

    import numpy as np

    parser = argparse.ArgumentParser(report_leg_jitter.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []; sources = {}; plot = {}
    for height in ('h022', 'h026', 'h030'):
        for sid, lo, hi in (('diagnostic_0', 2., 7.), ('diagnostic_13', 10., 15.), ('diagnostic_14', 10., 15.)):
            for branch in ('baseline', 'candidate'):
                folder = args.recording / height / branch
                mapping_path = folder / 'fixtures/mapping.json'
                mapping = json.loads(mapping_path.read_text())
                indices = np.asarray(mapping['motor_q'])[[0, 1, 3, 4]]
                path = folder / 'traces' / (sid + '.npz')
                for source in (path, mapping_path):
                    sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
                with np.load(path) as trace:
                    time = trace['qpos_time']; assert np.allclose(np.diff(time), .01)
                    i, j = round(lo / .01), round(hi / .01)
                    q = trace['qpos'][i:j+1, indices].astype(np.float64)
                    action = trace['action'][i:j, :][:, [0, 1, 3, 4]].astype(np.float64)
                # 由100Hz保存位置做相邻差分；不是500Hz瞬时关节速度。
                velocity = np.diff(q, axis=0) / .01
                centered = q[:-1] - q[:-1].mean(axis=0)
                power = np.abs(np.fft.rfft(centered, axis=0))**2; power[0] = 0.
                frequency = np.fft.rfftfreq(len(centered), .01)
                rows.append(dict(height=height, sample_id=sid, branch=branch, window=[lo, hi],
                    joints=['lf0', 'lf00', 'rf0', 'rf00'],
                    combined_velocity_rms_rad_s=float(np.sqrt(np.mean(velocity**2))),
                    per_joint_velocity_rms_rad_s=np.sqrt(np.mean(velocity**2, axis=0)).tolist(),
                    per_joint_angle_range_deg=np.rad2deg(np.ptp(q, axis=0)).tolist(),
                    dominant_frequency_hz=frequency[power.argmax(axis=0)].tolist(),
                    target_step_rms_deg=np.rad2deg(np.sqrt(np.mean(np.diff(action, axis=0)**2, axis=0)) * .5).tolist()))
                if sid == 'diagnostic_0':
                    plot[(height, branch)] = (np.arange(i, j)*.01, centered[:, 1], (action[:, 1]-action[:, 1].mean())*.5)
    result = dict(rows=rows, input_sha256=sources, physics_steps=0, model_forwards=0, optimizer_updates=0,
        scope='100Hz saved motor positions and actions; excludes startup and replay loop reset; no new physics',
        limitation='Finite-difference leg speed is not instantaneous 500Hz qvel; frequencies above50Hz are not resolved',
        verdict='rejected_by_user_severe_leg_oscillation', newly_invented_acceptance_threshold=False)
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), constrained_layout=True)
    for row, height in enumerate(('h022', 'h026', 'h030')):
        for branch, label in (('baseline', '8000'), ('candidate', '9000')):
            t, q, target = plot[(height, branch)]
            axes[row, 0].plot(t, np.rad2deg(q), label=label, linewidth=1.)
            axes[row, 1].plot(t, np.rad2deg(target), label=label, linewidth=1.)
        axes[row, 0].set_title(height + ': lf00 measured angle, mean removed')
        axes[row, 1].set_title(height + ': lf00 commanded target, mean removed')
        for ax in axes[row]:
            ax.set_xlabel('Time (s)'); ax.set_ylabel('Angle (deg)'); ax.grid(alpha=.2); ax.legend()
    fig.savefig(args.output / 'oscillation.png', dpi=150); plt.close(fig)
    text = ['# 9000轮严重抖腿：既有轨迹核对', '', '用户明确因严重抖腿拒绝本模型；统一运动评分45/45未覆盖腿部平滑性，不能视为模型被接受。', '',
        '| 高度/工况 | 8000四腿速度RMS rad/s | 9000 | 倍率 |', '|---|---:|---:|---:|']
    for height in ('h022', 'h026', 'h030'):
        for sid in ('diagnostic_0', 'diagnostic_13', 'diagnostic_14'):
            old, new = [next(r for r in rows if r['height']==height and r['sample_id']==sid and r['branch']==b) for b in ('baseline','candidate')]
            x, y = old['combined_velocity_rms_rad_s'], new['combined_velocity_rms_rad_s']
            text.append(f'| {height}/{sid} | {x:.5f} | {y:.5f} | {y/x:.1f}× |')
    text += ['', '100Hz位置差分，原地2～7秒、停车10～15秒，排除启动和播放器回到开头的跳变。主振动频率约2.8～3.0Hz；原始动作目标也往复变化，不能仅归因于显示跳帧。不能据此分离策略、估速和物理接触的独立因果。', '',
        '本次没有新增物理、网络前向、训练或奖励修改，没有把任何新平滑阈值追溯应用于历史验收。下一步先拆现有轨迹中停车收益和动作一阶/二阶差分惩罚，再决定修改；关节瞬时速度及完整力矩惩罚缺测须如实保留。', '',
        '[原始量与输入指纹](metrics.json) · [关节及动作曲线](oscillation.png)']
    (args.output / 'README.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text[4:14]))


def report_reference_zero():
    """Correct the original scene's platform-relative height using saved GPU poses only."""
    import shutil
    import time

    import mujoco
    import numpy as np

    parser = argparse.ArgumentParser(report_reference_zero.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    args = parser.parse_args()
    root = args.recording
    budget = json.loads((root / 'budget.json').read_text())
    if time.time() >= budget['deadline_unix']:
        raise TimeoutError('Original total budget expired')
    source = root / 'traces/reference_zero.npz'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as saved:
        trace = {k: saved[k].copy() for k in saved.files}
    model = mujoco.MjModel.from_binary_path(str(root / 'fixtures/model.mjb'))
    data = mujoco.MjData(model)
    platform = model.geom('landing_box').id
    assert model.geom_type[platform] == mujoco.mjtGeom.mjGEOM_BOX
    assert np.array_equal(model.geom_quat[platform], [1., 0., 0., 0.])
    assert model.geom_bodyid[platform] == 0
    center = model.geom_pos[platform]
    half = model.geom_size[platform]
    ground_z = float(center[2] + half[2])
    wheels = [model.body(n).id for n in ('l_wheel_Link', 'r_wheel_Link')]
    geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] in wheels]
    assert len(geoms) == 2
    clearance = []; margin = []
    # 只重建已保存姿态的几何，不调用mj_step或任何策略。
    for index in np.flatnonzero(trace['qpos_time'] >= 2.):
        if time.time() >= budget['deadline_unix']:
            raise TimeoutError('Original total budget expired')
        data.qpos[:] = trace['qpos'][index]
        mujoco.mj_kinematics(model, data)
        for geom in geoms:
            assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER
            axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
            radius, length = model.geom_size[geom, :2]
            extent = radius * np.sqrt(np.maximum(0., 1. - axis**2)) + length * np.abs(axis)
            position = data.geom_xpos[geom]
            margin.append(float(np.min(half[:2] - np.abs(position[:2] - center[:2]) - extent[:2])))
            clearance.append(float(position[2] - extent[2] - ground_z))
    assert min(margin) > 0., 'Wheel footprint leaves horizontal platform; cannot apply constant support height'
    assert max(np.abs(clearance)) < .005, 'Saved wheel geometry does not establish contact with this platform'
    target = root / 'platform-relative'
    target.mkdir(exist_ok=False)
    (target / 'traces').mkdir(); (target / 'fixtures').mkdir()
    protocol = json.loads((root / 'protocol.json').read_text())
    protocol['position_frame'] = dict(xy='world', z='world minus verified landing_box top', support_height_m=ground_z)
    (target / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    shutil.copy2(root / 'execution.json', target / 'execution.json')
    for path in (root / 'fixtures').iterdir():
        shutil.copy2(path, target / 'fixtures' / path.name)
    trace['position_world'] = trace['position'].copy()
    trace['position'][:, 2] -= ground_z
    np.savez_compressed(target / 'traces/reference_zero.npz', **trace)
    result = dict(source_trace_sha256=source_hash, source_unchanged=hashlib.sha256(source.read_bytes()).hexdigest() == source_hash,
        source_file=str(source), derived_recording=str(target), support_geom='landing_box', support_height_m=ground_z,
        checked_saved_poses=len(clearance)//2, minimum_xy_footprint_margin_m=min(margin),
        wheel_surface_clearance_range_m=[min(clearance), max(clearance)],
        corrected_steady_height_mean_m=float(trace['position'][trace['time']>=2., 2].mean()),
        fields_changed=['position[:,2]'], fields_added=['position_world'], physics_steps=0, model_forwards=0,
        reporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), finished_unix=time.time())
    (root / 'platform-height-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def report_torque_ablation():
    """Read paired torque experiment results; optionally wait for its existing runner."""
    import time

    import numpy as np

    parser=argparse.ArgumentParser(report_torque_ablation.__doc__);parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--wait',action='store_true');args=parser.parse_args();root=args.experiment.resolve()
    while True:
        status=json.loads((root/'status.json').read_text())
        if status['status'] in ('complete','failed'):break
        if not args.wait:raise RuntimeError('Experiment is still running')
        time.sleep(15)
    if status['status']=='failed':
        (root/'RESULTS.md').write_text('# 试验未完成\n\n阶段：'+status['stage']+'\n\n错误：'+status['error']+'\n\n已保留现场，不自动重试或追加训练；未完成配对，不能判断外矩影响。\n')
        return
    plan=json.loads((root/'plan.json').read_text())
    folders={'baseline10000':Path(plan['baseline_recording']),
        'no_torque10500':root/'no_torque-evaluation','torque10_10500':root/'torque10-evaluation'}
    leg=json.loads((root/'leg-motion/leg-motion.json').read_text())['rows']
    result=dict(scope='One-seed500-iteration-per-arm exploration; no real-robot verification',groups={},pairing=[])
    for arm in ('no_torque','torque10'):
        audit=json.loads((root/arm/'resume-audit.json').read_text())
        assert audit['passed'] and audit['additional_iterations']==500 and audit['final_iteration']==10500
    for group in ('no_external','configured_external'):
        table={}
        baseline=json.loads((folders['baseline10000']/(group+'-acceptance/acceptance.json')).read_text())
        original={s['sample_id']:s for s in baseline['samples']}
        for name,folder in folders.items():
            run=json.loads((folder/'run.json').read_text())
            model=Path(run['checkpoint']).stem+f' P{run["leg_p"]:g}/D{run["leg_d"]:g}'
            values=[r for r in leg if r['model']==model and r['group']==group and r['case'].startswith('stop_')]
            assert len(values)==6
            score=json.loads((folder/(group+'-acceptance/acceptance.json')).read_text())
            rows=score['samples'];stops=[r for r in rows if r['case']['category'].startswith('stop_')]
            table[name]=dict(median_last_second_joint_pp_deg=float(np.median([r['last_second_max_peak_to_peak_deg'] for r in values])),
                maximum_last_second_joint_pp_deg=max(r['last_second_max_peak_to_peak_deg'] for r in values),
                median_last_five_seconds_joint_pp_deg=float(np.median([r['max_peak_to_peak_deg'] for r in values])),
                stop_passed=sum(r['passed'] for r in stops),stop_total=6,total_passed=score['technical_passed'],total=9,
                lost_baseline_samples=[r['sample_id'] for r in rows if original[r['sample_id']]['passed'] and not r['passed']],
                samples=values)
            for sample in rows:
                filename=sample['sample_id']+'_initial.npz'
                with np.load(folder/group/'fixtures'/filename) as a,np.load(folders['baseline10000']/group/'fixtures'/filename) as b:
                    result['pairing'].append(dict(model=name,group=group,sample_id=sample['sample_id'],
                        equal=all(np.array_equal(a[k],b[k]) for k in a.files)))
        result['groups'][group]=table
    assert all(v['equal'] for v in result['pairing'])
    a=result['groups']['no_external']['no_torque10500'];b=result['groups']['no_external']['torque10_10500']
    result['clean_comparison']=dict(no_torque_median_lower=a['median_last_second_joint_pp_deg']<b['median_last_second_joint_pp_deg'],
        no_torque_pass_count_not_lower=a['stop_passed']>=b['stop_passed'],
        no_torque_retains_original_success=not a['lost_baseline_samples'])
    (root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 持续外力矩配对试验结果','',
        '两组均从10000/P60D2新增500完整轮到10500，恢复与日志审计通过。原16项奖励和原随机化相同，仅训练持续外矩0或±10Nm不同；持续外力/推扰均关闭。',
        '', '## 无外力停车：腿摆与停稳','',
        '摆幅为六个行驶后停车样本末1秒、四个实际腿关节最大峰峰值的中位数；不是机身倾角。正式停车评分仍按原窗口/速度≤0.05m/s等条件。','',
        '| 模型 | 摆幅中位数 | 最差摆幅 | 行驶后停车通过 | 丢失10000原通过样本 |',
        '|---|---:|---:|---:|---|']
    for name,row in result['groups']['no_external'].items():
        lines.append(f'| {name} | {row["median_last_second_joint_pp_deg"]:.3f}° | {row["maximum_last_second_joint_pp_deg"]:.3f}° | {row["stop_passed"]}/6 | {", ".join(row["lost_baseline_samples"]) or "无"} |')
    lines+=['','## 解读','']
    if a['median_last_second_joint_pp_deg']<b['median_last_second_joint_pp_deg']:
        lines.append('无外矩组的摆幅中位数较低，支持外矩可能加重本次训练结果的摆动；是否值得采用仍须逐例核对停稳和原成功保持。')
    else:
        lines.append('无外矩组的摆幅中位数没有更低，本次对照不支持“去掉持续外矩就能减轻摆腿”；不能把假设写成已证原因。')
    if a['lost_baseline_samples']:
        lines.append('无外矩候选丢失原通过样本，不因摆幅变化直接采用。')
    lines+=['','只有一个种子、各500轮；训练奖励/动作曲线不能替代真机结果。未做完整987或新真机验证，无自动追加训练。',
        '', '[全部对照数据](comparison.json) · [腿部曲线](leg-motion/leg-oscillation.png)',
        '', '[无外矩组正常速度停车视频](no_torque-evaluation/video/no_external_parking_5_side.mp4)',
        '', '[外矩±10组正常速度停车视频](torque10-evaluation/video/no_external_parking_5_side.mp4)',
        '', '两视频均完整15秒，第7秒零指令，跟随相机；看速度/世界位置读数判断漂移。正式验收仍待用户观看。']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
