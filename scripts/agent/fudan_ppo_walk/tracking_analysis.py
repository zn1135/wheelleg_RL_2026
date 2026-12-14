"""fudan_ppo_walk / tracking analysis. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import json
import shutil
from pathlib import Path


def analyze_critic_scan_failures():
    """复算已保存GPU轨迹的失败原因；仅几何回放，零新增积分/网络/学习。"""
    import ast
    from collections import Counter

    import mujoco
    import numpy as np

    from .inspect_critic_scan_stage import ARMS, terrain_path
    from .inspect_randomization_4000 import sha, write


    def evidence(source):
        manifest=json.loads((source/'evidence-index.json').read_text())['files_sha256']
        checked={}
        def verify(path):
            key=str(path.relative_to(source))
            assert key in manifest and sha(path)==manifest[key],key
            checked[key]=manifest[key]
            return path
        def read(path):return json.loads(verify(path).read_text())
        return verify,read,checked


    def source_audit():
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        run,experiment=ARMS['scan']
        path=run/'source/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py'
        manifest=json.loads((run/'source_sha256.json').read_text())
        key='mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py'
        assert sha(path)==manifest[key]
        tree=ast.parse(path.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FudanEnv')
        functions={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
        raw=next(n.value for n in ast.walk(functions['reward']) if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='raw' for t in n.targets))
        terms={k.arg:ast.unparse(k.value) for k in raw.keywords}
        assert terms['collision']=='torch.zeros_like(error)'
        step=ast.unparse(functions['step'])
        assert 'base_contact' not in step and 'undesired_contact' not in step
        events=EventAccumulator(str(run),size_guidance={'scalars':0}).Reload()
        values=events.Scalars('Rewards/collision')
        assert values and all(x.value==0 for x in values)
        config=json.loads((experiment/'budget.json').read_text())['actual_config']
        return dict(passed=True,source=str(path),source_sha256=sha(path),
            collision_raw_expression=terms['collision'],collision_weight=config['rewards']['scales']['collision'],
            all_collision_reward_events_zero=True,collision_reward_events=len(values),
            collision_event_range=[values[0].step,values[-1].step],
            contact_is_not_a_direct_training_termination=True,
            stopping_tracks_forward_velocity_and_yaw_not_horizontal_peak=True,
            velocity_tracking_sigma=config['rewards']['tracking_sigma'],
            reward_at_forward_speed_error_0p1=float(np.exp(-.1**2/config['rewards']['tracking_sigma'])),
            normal_command_high_yaw_zero_vx_probability=.8,
            normal_command_probability=.8,theoretical_reset_high_yaw_only_probability=.64,
            theoretical_not_measured_command_distribution=True)


    def geometrical_contact(model,data,trace,tick):
        # 只在已记录姿态上求接触几何；不执行mj_step，不将CPU力当GPU接触力。
        qi=min(int(np.ceil(trace['time'][tick]/.01)),len(trace['qpos'])-1)
        data.qpos[:]=trace['qpos'][qi]
        mujoco.mj_forward(model,data)
        base=model.body('robot/base_link').id
        contacts=[]
        rotation=data.xmat[base].reshape(3,3)
        for c in data.contact:
            ids=[int(i) for i in c.geom]
            if base not in [model.geom_bodyid[i] for i in ids]:continue
            if not any(model.body(model.geom_bodyid[i]).name=='terrain' for i in ids):continue
            contacts.append(dict(geom_ids=ids,geom_names=[model.geom(i).name for i in ids],
                body_names=[model.body(model.geom_bodyid[i]).name for i in ids],
                separation_m=float(c.dist),point_world_m=c.pos.tolist(),
                point_in_base_m=((c.pos-data.xpos[base])@rotation).tolist()))
        return dict(recorded_pose_time_s=float(trace['qpos_time'][qi]),contacts=contacts,
                    scope='CPU geometry at saved10ms pose; actual force/time from1ms GPU trace')


    def analyze(source,out):
        verify,read,checked=evidence(source)
        result=dict(source_recording=str(source),iteration=5700,physics_steps=0,model_forwards=0,
            optimizer_updates=0,cpu_geometry_only=True,arms={},training_source=source_audit())
        for arm in ARMS:
            terrain_rows=[]
            for folder in ('terrain','terrain-height-extra'):
                root=terrain_path(source,arm,folder,5700)
                rows=read(root/'result.json')['rows']
                model=mujoco.MjModel.from_binary_path(str(verify(root/'fixtures/model.mjb')))
                data=mujoco.MjData(model)
                for r in rows:
                    path=verify(root/'traces'/(r['id']+'.npz'))
                    with np.load(path) as saved:tr={k:saved[k].copy() for k in saved.files}
                    assert all(np.isfinite(v).all() for v in tr.values())
                    t=tr['time'];body=np.flatnonzero(tr['base_contact']>10)
                    angle=np.flatnonzero(np.abs(tr['roll_pitch_deg']).max(-1)>60)
                    row=dict(id=r['id'],family=r['family'],slope_deg=r['slope_deg'],height=r['height'],
                        command_vx=r['command_vx'],complete=r['complete'],reached=r['reached'],
                        passed=r['passed'],drive=r['drive'],stop=r['stop'],
                        endpoint_error_m=r['endpoint_error_m'],mean_drive_vx_m_s=r['mean_drive_vx_m_s'],
                        end_time_s=float(t[-1]),peak_body_contact_N=float(tr['base_contact'].max()),
                        peak_roll_pitch_deg=np.abs(tr['roll_pitch_deg']).max(0).tolist(),
                        first_body_over10_s=float(t[body[0]]) if len(body) else None,
                        first_tilt_over60_s=float(t[angle[0]]) if len(angle) else None)
                    if not r['complete']:
                        assert r['failure_reason']=='fall_angle_or_body_contact'
                        assert len(body) or len(angle)
                        first=int(body[0]) if len(body) else int(angle[0])
                        qi=min(int(np.floor(t[first]/.01)),len(tr['qpos'])-1)
                        row.update(cause='body_contact' if len(body) and (not len(angle) or body[0]<=angle[0]) else 'tilt_over60',
                            roll_pitch_at_first_event_deg=tr['roll_pitch_deg'][first].tolist(),
                            before_event_pose_time_s=float(tr['qpos_time'][qi]),
                            before_event_local_height_m=float(tr['height_local_policy'][qi]),
                            before_event_height_deficit_m=float(r['height']-tr['height_local_policy'][qi]),
                            geometry=geometrical_contact(model,data,tr,first))
                    else:
                        row['cause']='goal_not_reached' if not r['reached'] else 'reached_but_motion_or_stop_failed'
                        select=(t>=r['duration']-2)&(t<r['duration'])
                        qs=(tr['qpos_time']>=r['duration']-2)&(tr['qpos_time']<r['duration'])
                        q=tr['qpos'][qs,:2];speed=np.linalg.norm(tr['linear_world'][select,:2],axis=-1)
                        row.update(stop_mean_horizontal_m_s=float(speed.mean()),
                            stop_peak_body_vx_vy_m_s=np.abs(tr['linear_body'][select,:2]).max(0).tolist(),
                            stop_net_displacement_m=float(np.linalg.norm(q[-1]-q[0])),
                            stop_total_path_m=float(np.linalg.norm(np.diff(q,axis=0),axis=-1).sum()))
                    terrain_rows.append(row)
            nominal=read(source/arm/'nominal/unified-acceptance/acceptance.json')
            failures=[]
            for row in nominal['samples']:
                if row['passed']:continue
                with np.load(verify(source/arm/'nominal/gpu/traces'/(row['sample_id']+'.npz'))) as tr:
                    phases=[]
                    for phase in row['motion_phases']:
                        if phase['passed']:continue
                        low,high=phase['window'];sel=(tr['time']>=low)&(tr['time']<high)
                        phases.append(dict(**phase,mean_actual_yaw_rad_s=float(tr['angular_body'][sel,2].mean()),
                            mean_actual_vx_m_s=float(tr['linear_body'][sel,0].mean())))
                failures.append(dict(id=row['sample_id'],category=row['case']['category'],
                                     failure_reasons=row['failure_reasons'],phases=phases))
            extras={}
            for label in ('high-yaw','speed3'):
                accepted=read(source/arm/label/'unified-acceptance/acceptance.json')
                bad=[]
                for row in accepted['samples']:
                    if row['passed']:continue
                    v=dict(id=row['sample_id'],reasons=row['failure_reasons'],phases=row['motion_phases'])
                    if 'final_second_attitude' in row['failure_reasons']:
                        with np.load(verify(source/arm/label/'traces'/(row['sample_id']+'.npz'))) as tr:
                            v['existing_attitude_verdict']=row['legacy_v2_diagnostic']['final_second_attitude']
                            # 10ms四元数与同拍角速度配对，剔除沿重力自转分量；不替换原1ms验收。
                            mask=(tr['qpos_time']>=6)&(tr['qpos_time']<7)
                            qw,qx,qy,qz=tr['qpos'][mask,3:7].T
                            gravity=np.stack((2*(qw*qy-qx*qz),-2*(qy*qz+qw*qx),2*(qx*qx+qy*qy)-1),-1)
                            omega=tr['angular_body'][np.rint(tr['qpos_time'][mask]/.001).astype(int)]
                            perpendicular=omega-(omega*gravity).sum(-1)[:,None]*gravity
                            v['gravity_perpendicular_rate_at10ms_peak_rad_s']=float(np.linalg.norm(perpendicular,axis=-1).max())
                            v['diagnostic_only_original_attitude_score_unchanged']=True
                    bad.append(v)
                extras[label]=bad
            causes=dict(Counter(r['cause'] for r in terrain_rows))
            result['arms'][arm]=dict(terrain=terrain_rows,terrain_primary_causes=causes,
                nominal_failures=failures,extras_failures=extras)
        scan=result['arms']['scan']['terrain']
        hits=[r for r in scan if r['cause']=='body_contact']
        assert len(hits)==19 and not any(r['first_tilt_over60_s'] is not None for r in hits)
        assert all(r['before_event_height_deficit_m']>0 for r in hits)
        rough=[r for r in scan if r['family']=='rough']
        assert len(rough)==16 and all(r['complete'] and r['reached'] and r['drive']['passed'] and not r['stop']['passed'] for r in rough)
        result['confirmed']=dict(scan_body_contact_failures=19,scan_tilt_over60_recorded=0,
            scan_body_collisions_with_geometrical_confirmation=sum(bool(r['geometry']['contacts']) for r in hits),
            before_contact_height_deficit_minmax_m=[min(r['before_event_height_deficit_m'] for r in hits),max(r['before_event_height_deficit_m'] for r in hits)],
            rough_stop_horizontal_peak_minmax_m_s=[min(r['stop']['metrics']['horizontal_peak'] for r in rough),max(r['stop']['metrics']['horizontal_peak'] for r in rough)],
            rough_stop_mean_horizontal_minmax_m_s=[min(r['stop_mean_horizontal_m_s'] for r in rough),max(r['stop_mean_horizontal_m_s'] for r in rough)],
            rough_stop_net_displacement_minmax_m=[min(r['stop_net_displacement_m'] for r in rough),max(r['stop_net_displacement_m'] for r in rough)])
        result['evidence_sha256']=checked
        write(out/'failure-analysis.json',result)
        shutil.copy2(__file__,out/'analysis-source.py')
        return result


    def plot(source,out):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        from scipy.spatial import ConvexHull
        font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=11)
        root=terrain_path(source,'scan','terrain',5700)
        model=mujoco.MjModel.from_binary_path(str(root/'fixtures/model.mjb'));data=mujoco.MjData(model)
        with np.load(root/'traces/pyramid_3_up_v1.npz') as saved:tr={k:saved[k].copy() for k in saved.files}
        data.qpos[:]=tr['qpos'][-1];mujoco.mj_forward(model,data)
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        ax=axes[0,0]
        for body,color,label in [('base_link','#758397','机身'),('lfwheel','#2374ab','车轮')]:
            bid=model.body('robot/'+body).id
            gid=next(i for i in range(model.ngeom) if model.geom_bodyid[i]==bid and model.geom_group[i]==3)
            mesh=model.geom_dataid[gid];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
            vertices=model.mesh_vert[start:start+count]@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid]
            projected=vertices[:,[0,2]];hull=ConvexHull(projected);polygon=projected[hull.vertices]
            ax.fill(polygon[:,0]-8.,polygon[:,1],color=color,alpha=.75,label=label)
        x=np.linspace(7.8,8.65,100);y=np.maximum(x-8.,0)*np.tan(np.deg2rad(20))
        ax.plot(x-8.,y,color='#926c15',lw=3,label='20°坡面')
        for c in data.contact:
            if model.body('robot/base_link').id in [model.geom_bodyid[int(i)] for i in c.geom]:
                ax.scatter(c.pos[0]-8.,c.pos[2],color='red',s=50,zorder=10)
        ax.set(xlim=(-.18,.65),ylim=(-.02,.5),xlabel='X from ramp foot (m)',ylabel='Z (m)',aspect='equal')
        ax.set_title('0.45秒：机身靠坡侧下沿已碰坡',fontproperties=font);ax.legend(prop=font,fontsize=9)
        ax=axes[0,1]
        ax.plot(tr['qpos_time'],tr['height_local_policy'],label='Actual ground clearance')
        ax.axhline(.26,color='black',ls='--',label='Command0.26m');ax.axvline(.442,color='red',ls=':')
        ax.set(xlabel='Time (s)',ylabel='Clearance (m)');ax.set_title('碰地前离地高度已低于指令',fontproperties=font);ax.legend()
        ax=axes[1,0];other=ax.twinx()
        ax.plot(tr['time'],tr['base_contact'],label='Body contact',color='red')
        ax.axhline(10,color='red',ls='--',alpha=.5)
        other.plot(tr['time'],tr['roll_pitch_deg'][:,1],label='Pitch',color='orange')
        ax.set(xlabel='Time (s)',ylabel='Body contact (N)');other.set_ylabel('Pitch (deg)')
        ax.set_title('触发的是碰撞，机身没有翻到60°',fontproperties=font)
        with np.load(root/'traces/rough_0_dir1_v1.npz') as rough:
            select=(rough['time']>=5)&(rough['time']<7)
            ax=axes[1,1]
            ax.plot(rough['time'][select],np.linalg.norm(rough['linear_world'][select,:2],axis=-1),lw=.9,label='Horizontal speed')
            ax.axhline(.05,color='red',ls='--',label='Parking limit0.05')
            ax.set(xlabel='Time (s)',ylabel='Speed (m/s)');ax.set_title('崎岖路面停车：仍有前后回摆',fontproperties=font);ax.legend()
        for ax in axes.flat:ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'failure-mechanisms.png',dpi=160);plt.close(fig)


    def main():
        p=argparse.ArgumentParser(analyze_critic_scan_failures.__doc__)
        p.add_argument('--recording',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True)
        a=p.parse_args();source=a.recording.resolve();out=a.output.resolve()
        out.mkdir(parents=True,exist_ok=False)
        result=analyze(source,out);plot(source,out)
        print(json.dumps(result['confirmed'],ensure_ascii=False),flush=True)

    main()


def diagnose_estimator():
    """Audit estimator labels/packing and existing predictions; no physics or forwards."""
    import ast
    from contextlib import ExitStack
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    import torch

    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.fudan_ppo_walk.contract import RESET_V2_CONTRACT
    from ct_mjlab.rsl_rl.storage.fudan_rollout_storage import RolloutStorage


    from scripts.agent.shared.files import sha256 as sha


    def body_rotation(q):
        q=np.asarray(q,dtype=np.float64);q=q/np.linalg.norm(q)
        w,x,y,z=q
        return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
            [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
            [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


    def label_check(initial,mapping):
        checks=[]
        def verify(name,value):
            assert value,name
            checks.append(name)
        def forbidden(*a,**kw):raise AssertionError('Physics, policy forward or update forbidden')
        with ExitStack() as stack:
            for name in ('mujoco.mj_step','mujoco.mj_step1','mujoco.mj_step2','torch.nn.Linear.forward','torch.optim.Adam.step'):
                stack.enter_context(patch(name,side_effect=forbidden))
            env=object.__new__(FudanEnv);env.num_envs=1;env.device='cpu';env.randomized=False;env.reset_contract=RESET_V2_CONTRACT
            q=torch.tensor(initial['qpos'][None],dtype=torch.float32);v=torch.tensor(initial['qvel'][None],dtype=torch.float32)
            env.env=SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=v)),scene=SimpleNamespace(env_origins=torch.zeros(1,3)))
            env.robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=q[:,:3],root_link_quat_w=q[:,3:7],
                root_link_ang_vel_b=v[:,3:6],projected_gravity_b=torch.tensor([[0.,0.,-1.]])))
            env.action=SimpleNamespace(_motor_q_adr=torch.tensor(mapping['motor_q']),nominal_positions=torch.tensor(initial['nominal'][None],dtype=torch.float32),
                raw_action=torch.zeros(1,6),torques=torch.zeros(1,6),nominal_offset=torch.zeros(1,6),sample_velocity=torch.zeros(1,6))
            env.commands=torch.tensor([[-2.,0.,.30]]);env.previous=torch.zeros(1,6,2);env.previous_vel=torch.zeros(1,6)
            env.previous_position=q[:,:3].clone();env._update_state();frame_a=env.frame().clone();_,critic=env.observations()
            verify('reset_velocity_label_zero_with_nonzero_true_velocity',v[:,:3].abs().max()>0 and torch.equal(critic[:,:3],torch.zeros(1,3)))
            v[:,:3]*=-1.;env._update_state();frame_b=env.frame().clone()
            verify('different_root_linear_velocity_same_actor_frame',torch.equal(frame_a,frame_b))
            verify('repeated_initial_history_cannot_disambiguate_velocity',torch.equal(frame_a.repeat(1,5),frame_b.repeat(1,5)))
            q[:,0]+=.002;env._update_state();_,critic=env.observations()
            verify('label_uses10ms_position_difference_not_instantaneous_qvel',torch.allclose(env.linear[:,0],torch.tensor([.2]),atol=1e-6))
            verify('critic_label_scales_velocity_by2_once',torch.allclose(critic[:,0],torch.tensor([.4]),atol=1e-6))

            storage=RolloutStorage(2,3,[25],[144],[125],[6],device='cpu')
            for k in range(3):
                t=RolloutStorage.Transition();token=torch.tensor([k*100.,k*100.+10.])
                t.observations=torch.zeros(2,25);t.observation_history=torch.zeros(2,125)
                t.observation_history[:,:3]=torch.stack([token,token+1,token+2],dim=1)
                t.critic_observations=torch.zeros(2,144);t.critic_observations[:,:3]=t.observation_history[:,:3]
                t.next_observations=torch.zeros(2,25);t.next_observations[:,0]=token+10000
                t.actions=torch.zeros(2,6);t.rewards=torch.zeros(2);t.dones=torch.zeros(2,dtype=torch.bool)
                t.values=torch.zeros(2,1);t.actions_log_prob=torch.zeros(2);t.action_mean=torch.zeros(2,6);t.action_sigma=torch.ones(2,6)
                storage.add_transitions(t)
            seen=[]
            for future,critic,history in storage.encoder_mini_batch_generator(2,1):
                verify('shuffled_batch_history_matches_current_label',torch.equal(critic[:,:3],history[:,:3]))
                verify('future_observation_is_not_current_velocity_label',torch.equal(future[:,0]-10000,critic[:,0]))
                seen.extend(critic[:,0].tolist())
            verify('all_six_synthetic_transitions_retained',sorted(seen)==[0.,10.,100.,110.,200.,210.])
        return checks


    def main():
        parser=argparse.ArgumentParser(diagnose_estimator.__doc__);parser.add_argument('--experiment',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();torch.set_num_threads(1)
        args.output.mkdir(parents=True,exist_ok=False);root=args.experiment
        b=json.loads((root/'budget.json').read_text());source=Path(b['source_recording']);checkpoint=Path(b['checkpoint'])
        assert sha(checkpoint)==b['checkpoint_sha256']
        frozen=checkpoint.parent/'source/ct_mjlab/fudan_ppo_walk';current=Path('mjlab_training/src/ct_mjlab/fudan_ppo_walk')
        invariants={}
        for name in ('ppo.py','storage.py','network.py'):
            assert (frozen/name).read_bytes()==(current/name).read_bytes(),name
            invariants[name]='byte_identical_to7000'
        def fn(path,name):return next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name)
        for name in ('frame','_update_state'):
            assert ast.dump(fn(frozen/'env.py',name),include_attributes=False)==ast.dump(fn(current/'env.py',name),include_attributes=False),name
            invariants[name]='ast_identical_to7000'
        old_obs=fn(frozen/'env.py','observations');new_obs=fn(current/'env.py','observations')
        critic=lambda node:next(n for n in node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='critic' for t in n.targets))
        assert ast.dump(critic(old_obs),include_attributes=False)==ast.dump(critic(new_obs),include_attributes=False)
        mapping=json.loads((source/'fixtures/mapping.json').read_text())
        with np.load(source/'fixtures/diagnostic_2_initial.npz',allow_pickle=False) as data:initial={k:data[k].copy() for k in data.files}
        checks=label_check(initial,mapping);rows={};inputs={}
        for name,folder in [('gpu_closed','runs'),('gpu_repeat','repeat-audit'),('cpu_pd_closed','runs')]:
            path=root/folder/(name+'.npz');inputs[str(path)]=sha(path)
            with np.load(path,allow_pickle=False) as data:d={k:data[k].copy() for k in data.files}
            pose=d['states_qpos'][::5][:100];vel=d['states_qvel'][::5][:100]
            rotations=np.asarray([body_rotation(q) for q in pose[:,3:7]])
            gravity=np.einsum('nji,j->ni',rotations,np.array([0.,0.,-1.]))
            previous=np.concatenate([np.zeros((1,6)),d['policy_action_applied'][:-1]])
            frame=np.concatenate([vel[:,3:6]*.25,gravity,np.tile([-4.,0.,1.5],(100,1)),
                (pose[:,mapping['motor_q']]-initial['nominal'])[:,[0,1,3,4]],d['states_sample_velocity'][::5][:100]*.05,previous],axis=1)
            pack_error=float(np.abs(np.clip(frame,-100.,100.)-d['policy_obs']).max());assert pack_error<1e-5
            hist=np.tile(d['policy_obs'][0],5);history_errors=[]
            for k in range(100):
                if k:hist=np.concatenate([hist[25:],d['policy_obs'][k]])
                history_errors.append(float(np.abs(hist-d['policy_history'][k]).max()))
            assert max(history_errors)==0.
            labels=np.zeros((100,3))
            for k in range(1,100):labels[k]=rotations[k].T@((pose[k,:3]-pose[k-1,:3])/.01)
            estimate=d['policy_estimated_velocity_scaled']/2.
            error=estimate-labels
            intervals={}
            for lo,hi in [(1,10),(10,30),(15,31),(50,100)]:
                intervals[f'{lo*.01:.2f}_{hi*.01:.2f}']=dict(vx_mae_m_s=float(np.abs(error[lo:hi,0]).mean()),
                    vx_bias_m_s=float(error[lo:hi,0].mean()),axis_mae_m_s=np.abs(error[lo:hi]).mean(axis=0).tolist())
            lag=[];ks=np.arange(15,31)
            for shift in range(-10,11):
                lag.append(dict(shift_s=shift*.01,mae_m_s=float(np.abs(estimate[ks,0]-labels[ks-shift,0]).mean())))
            rows[name]=dict(frame_reconstruction_max_abs_error=pack_error,history_rebuild_max_abs_error=max(history_errors),
                history_abs_max=float(np.abs(d['policy_history']).max()),
                rollback_v3_history_exactly_identical_for_recorded_nominal_inputs=True,intervals=intervals,
                initial_estimate_m_s=estimate[0].tolist(),initial_instantaneous_velocity_m_s=d['policy_true_velocity_body'][0].tolist(),
                initial_training_label_m_s=labels[0].tolist(),at030s=dict(estimate_m_s=estimate[30].tolist(),
                    position_difference_label_m_s=labels[30].tolist(),instantaneous_velocity_m_s=d['policy_true_velocity_body'][30].tolist()),
                lag_fit_015_to030=lag,estimated_m_s=estimate.tolist(),training_definition_labels_m_s=labels.tolist(),
                instantaneous_velocity_m_s=d['policy_true_velocity_body'].tolist())
        result=dict(scope='7000-v2 estimator labels and three existing1s nominal prediction traces; not new inference or training',
            checkpoint_sha256=b['checkpoint_sha256'],source_invariants=invariants,synthetic_checks=checks,
            current_history_and_current_label_alignment_verified=True,velocity_scale_verified=True,
            root_velocity_not_observable_in_repeated_initial_frame_verified=True,nominal_rollback_history_identity_verified=True,
            runs=rows,inputs_sha256=inputs,physics_steps=0,model_forwards=0,optimizer_updates=0,
            limits=['No saved original training rollout inputs/labels; cannot measure training-support coverage',
                'Observed CPU error does not establish independent causal contribution to pitch',
                'Historyv3 identity applies only to these recorded noiseless,unclipped inputs; not all randomized training data'])
        (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        (args.output/'check.json').write_text(json.dumps(dict(passed=True,synthetic_checks=len(checks),
            frame_pack_checks=3,history_identity_checks=3,physics_steps=0,model_forwards=0,optimizer_updates=0),indent=2)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
        colors={'gpu_closed':'#178457','cpu_pd_closed':'#c44736'}
        for name,color in colors.items():
            row=rows[name];est=np.asarray(row['estimated_m_s']);target=np.asarray(row['training_definition_labels_m_s']);t=np.arange(100)*.01
            axes[0].plot(t,est[:,0],color=color,label=name+' estimate')
            axes[0].plot(t,target[:,0],color=color,ls='--',label=name+' position-difference target')
            axes[1].plot(t[1:],(est-target)[1:,0],color=color,label=name)
        axes[0].set(title='Estimator output and same-definition training target',ylabel='Body vx (m/s)')
        axes[1].set(title='Positive error: backward speed is underestimated',ylabel='Estimate minus target (m/s)')
        for ax in axes:ax.set_xlabel('Time (s)');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(args.output/'estimator-error.png',dpi=160);plt.close(fig)
        lines=['# 估速原因核查：7000轮v2','',
            '已排除本例的倍率/字段/历史拼接错误和训练标签错一拍。已确认两类问题：复位首帧的信息不足及标签置零；CPU接触后这段状态下估速持续偏慢。没有用新的模型前向或物理试验作推断。','',
            '## 源码与程序检查','',
            '7000归档的ppo/storage/network与现源码逐字相同，frame及位置差分标签公式AST相同；PPO.act在env.step前同时保存当前history和当前critic[:3]速度标签，打乱小批量仍用同一索引。next_obs虽被生成器返回，但速度MSE用当前critic标签。真实RolloutStorage的6条带时间哨兵数据经打乱后仍逐条配对，未发现未来帧或错拍；×2在训练目标中一次，报告按÷2还原。','',
            '## 起步误差：先分清标签与真实运动','',
            '复位把previous_position设为当前位置，所以差分速度标签是0；真实根初速仍独立随机±.5m/s。本例真实vx−.445、估速+.031，而训练同口径复位标签0。因此不能仅凭第一帧就断言估速网络没学好。用真实FudanEnv.frame构造两组不同根线速度，其余传感状态相同，得到逐位相同的25维输入/125维重复历史，证明网络没有足够信息区分这两种初速。输入包括gyro/重力/命令/腿角/六电机速度/上次动作，不直接包含根线速度。','',
            '## 后续CPU偏慢是真实的同口径误差','',
            '| 运行 | .01～.10s vx MAE | .15～.31s vx MAE | .50～1s vx MAE | .30s估速／差分标签 |',
            '|---|---:|---:|---:|---:|']
        for name,row in rows.items():
            i=row['intervals'];a=row['at030s']
            lines.append(f"| {name} | {i['0.01_0.10']['vx_mae_m_s']:.3f} | {i['0.15_0.31']['vx_mae_m_s']:.3f} | {i['0.50_1.00']['vx_mae_m_s']:.3f} | {a['estimate_m_s'][0]:.3f} / {a['position_difference_label_m_s'][0]:.3f} |")
        lines.extend(['','误差单位m/s。GPU/CPU最初约.1s误差几乎相同，之后CPU明显变差；CPU.30s估速−.955、10ms差分标签−1.408，误差+.453，不能由瞬时/平均速度定义差别解释。输入/历史开始分叉、估速误差扩大与动作变化互相影响；目前能定位到当前网络在这段CPU反馈状态下失准，但没有原训练逐环境数据，不能证明它从未训练过这些状态，也不能仅凭相关性确定估速是倾角的独立起因。','',
            '## 不是历史格式或固定时间延迟的直接证据','',
            '从每个保存状态独立重建25维输入，最大误差约1e−7，支持坐标/顺序/缩放一致。三条记录各100帧的最新帧、FIFO推进均核对通过；输入历史最大幅度不足100，名义无噪声，首帧五份相同。用history-v3的“首帧重复5次、之后clip帧FIFO”重建，125维数据与这些v2记录逐位相同。所以仅切换这段回放的历史格式不会改变输入；重训对其他噪声/极端状态的影响不能由此判断。当前帧已在历史末尾，不存在必须等满50ms才输出的结构性延迟；移位拟合只能说明曲线相似，不能把学习误差认定为固定通信/采样延迟。','',
            '下一步优先在同初态、同物理/驱动曲线下，仅在独立诊断中用同口径真实速度替换encoder三维输出，与原输出配对比较倾角、轮速触边和实际力矩；这能检验估速误差究竟贡献多少，不改正式输入接口或训练配方。本次未执行该新动态分支，也未训练。','',
            '[误差曲线](estimator-error.png)、[全部时序/标签/检查JSON](report.json)。'])
        (args.output/'README.md').write_text('\n'.join(lines)+'\n')
        for path,digest in inputs.items():assert sha(Path(path))==digest
        print(json.dumps(dict(passed=True,synthetic_checks=len(checks),runs={name:{k:v for k,v in row.items() if k in ('frame_reconstruction_max_abs_error','history_rebuild_max_abs_error','history_abs_max','intervals','at030s')} for name,row in rows.items()},physics_steps=0,model_forwards=0,optimizer_updates=0),indent=2))

    main()


def inspect_high_yaw_stage():
    """Inspect a frozen high-yaw training stage while the original bounded run continues."""
    from dataclasses import replace
    import sys
    import time
    from types import SimpleNamespace
    from unittest.mock import patch

    from scripts.agent.fudan_ppo_walk import inspect_randomization_4000 as frozen

    ROOT=frozen.ROOT
    RUN=ROOT/'logs/mjlab/fudan_ppo_walk/20261116_high_yaw10_resume4000_to5000_01'
    EXPERIMENT=ROOT/'artifacts/fudan_ppo_walk/20261116-high-yaw10-resume4000-5000-01'
    OLD4000=ROOT/'artifacts/fudan_ppo_walk/20261115-random4000-effect-01/nominal4000'
    OLD3000=frozen.BASELINE
    STAGE4400=ROOT/'artifacts/fudan_ppo_walk/20261116-high-yaw4400-effect-01'


    def audit(out,iteration):
        import torch
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        model=RUN/f'model_{iteration}.pt';metadata=torch.load(model,map_location='cpu',weights_only=False)
        assert metadata['iterations']==iteration and not metadata['partial_update']
        assert metadata['primary_updates']==metadata['encoder_updates']==iteration*20
        assert metadata['transitions']==iteration*4096*48+184320
        for key in ('optimizer_state_dict','encoder_optimizer_state_dict'):
            assert {int(v['step']) for v in metadata[key]['state'].values()}=={iteration*20}
            assert all(torch.isfinite(v).all() for state in metadata[key]['state'].values()
                       for v in state.values() if isinstance(v,torch.Tensor))
        assert all(torch.isfinite(v).all() for v in metadata['model_state_dict'].values())
        restored=json.loads((EXPERIMENT/'initialization-audit.json').read_text());assert restored['passed']
        assert restored['source_checkpoint_sha256']==metadata['resume_from']['sha256']
        assert metadata['command_sampling']['yaw_range']==[-10.,10.] and metadata['command_sampling']['zero_vx_above_yaw']==2.
        events=EventAccumulator(str(RUN),size_guidance={'scalars':0}).Reload()
        assert [v.step for v in events.Scalars('Train/reward') if v.step<=iteration]==list(range(4001,iteration+1))
        finished=iteration==5000;final_sha=None
        if finished:
            from scripts.agent.fudan_ppo_walk.resume_pd200_random_from3000 import same
            report=json.loads((RUN/'training_report.json').read_text())
            assert report['stopped_by']=='iteration_budget' and report['iterations_added']==report['iteration_budget']==1000
            assert json.loads((EXPERIMENT/'training-audit.json').read_text())['budget_and_learning_state_passed']
            final=torch.load(RUN/'model_final.pt',map_location='cpu',weights_only=False)
            for key in ('model_state_dict','optimizer_state_dict','encoder_optimizer_state_dict','torch_rng','cuda_rng',
                        'iterations','transitions','primary_updates','encoder_updates','command_sampling'):
                assert same(final[key],metadata[key]),key
            final_sha=frozen.sha(RUN/'model_final.pt')
        checks={};drift=[]
        for name,digest in json.loads((RUN/'source_sha256.json').read_text()).items():
            if name.startswith('mjlab_training/src/ct_mjlab/'):
                checks[name]=frozen.sha(RUN/'source/ct_mjlab'/name.removeprefix('mjlab_training/src/ct_mjlab/'))==digest
                assert checks[name],name
                if frozen.sha(ROOT/name)!=digest:drift.append(name)
            elif name.startswith('resources/'):
                checks[name]=frozen.sha(ROOT/name)==digest;assert checks[name],name
        out.mkdir(parents=True,exist_ok=False);(out/'checkpoint').mkdir();shutil.copy2(model,out/'checkpoint'/model.name)
        frozen.write(out/'checkpoint-audit.json',dict(passed=True,iteration=iteration,checkpoint_sha256=frozen.sha(model),
            source_checkpoint=str(model),training_finished=finished,final_checkpoint_sha256=final_sha,original_training_not_interrupted=True,
            snapshot_and_resource_checks=checks,current_workspace_drift=drift,inherited_abandoned_rollout_transitions=184320,
            command_sampling=metadata['command_sampling'],optimizer_updates=0,behavior_accepted=False))
        shutil.copy2(__file__,out/'inspection-source.py')


    def high_yaw(out,iteration,attitude=False):
        import torch
        import numpy as np
        from scripts.agent.fudan_ppo_walk import evaluate
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
        torch.set_num_threads(1)
        conditions=replace(from_record(json.loads((EXPERIMENT/'budget.json').read_text())['disturbances']),
            pushes=False,external_force_range=(0.,0.),external_torque_range=(0.,0.))
        cases=[]
        for height in (.22,.26,.30):
            for yaw in (-10.,-5.,-3.,3.,5.,10.):
                case=dict(id=f'high_yaw_{yaw:g}_{height:g}',category='spin',duration=7.,
                    segments=[dict(start=0.,duration=7.,command=[0.,yaw,height])])
                cases.append(dict(id=case['id']+'__50001',case=case,seed=50001,randomized=False))
        original=evaluate.configure_samples
        paths=[('3000',ROOT/'artifacts/fudan_ppo_walk/models/20261114_model3000_pd200_p20d1_half_random_delay10to20.pt'),
               ('4000',ROOT/'artifacts/fudan_ppo_walk/models/20261115_model4000_pd200_p20d1_full_random_ground04to12_force3_push.pt'),
               (str(iteration),out/'checkpoint'/f'model_{iteration}.pt')]
        if attitude:paths=paths[-1:]
        for label,model in paths:
            target=out/('attitude-diagnostic' if attitude else 'high-yaw')/label
            proof=dict(integrations=0,pd_updates=0,PD_formula_max_error=0.,external_wrench_peak=0.);attitude_frames=[]
            if target.exists():
                # 后续阶段只复用已验证且条件完全相同的旧模型记录，不重复仿真。
                assert label in ('3000','4000') and target.is_symlink()
                assert target.resolve()==STAGE4400/'high-yaw'/label
                protocol=json.loads((target/'protocol.json').read_text())
                assert protocol['samples']==cases and protocol['disturbances']==conditions.record()
                assert json.loads((target/'runtime-audit.json').read_text())['passed']
                assert json.loads((target/'execution.json').read_text())['complete_traces']==18
                continue
            def configured(env,batch,folder):
                value=original(env,batch,folder);a=env.action;sim=env.env.sim;apply=a.apply_actions
                assert (a.cfg.leg_stiffness,a.cfg.leg_damping,a.cfg.wheel_stiffness,a.cfg.wheel_damping)==(20.,1.,.1,0.)
                assert a.cfg.pd_decimation==5 and sim.mj_model.opt.timestep==.001 and a.motor_strength.eq(1).all()
                def observed():
                    if attitude:
                        attitude_frames.append(torch.cat((sim.data.qpos[:,3:7],sim.data.qvel[:,3:6]),-1).clone())
                    update=a._pd_tick==0;apply();proof['integrations']+=1
                    if update:
                        q=sim.data.qpos[:,a._motor_q_adr];v=sim.data.qvel[:,a._motor_v_adr];legs=a._leg_action_ids;wheels=a._wheel_action_ids
                        pos=a._nominal_pos+.5*a._control_actions
                        pos[:,legs]=torch.maximum(torch.minimum(pos[:,legs],a._reference_pos[:,legs]+3.14),a._reference_pos[:,legs]-3.14)
                        expected=torch.zeros_like(q);expected[:,legs]=20*(pos[:,legs]-q[:,legs])-v[:,legs]
                        expected[:,wheels]=.1*((10*a._control_actions[:,wheels]).clamp(-150,150)-v[:,wheels])
                        expected=expected.clamp(-a._effort_limits,a._effort_limits)
                        proof['PD_formula_max_error']=max(proof['PD_formula_max_error'],float((expected-a.torques).abs().max()))
                        proof['external_wrench_peak']=max(proof['external_wrench_peak'],float(sim.data.xfrc_applied.abs().max()))
                        proof['pd_updates']+=1
                a.apply_actions=observed;return value
            request=SimpleNamespace(checkpoint=model,output=target,deadline=time.time()+600,diagnostic=True,
                diagnostic_height=None,batch_size=18,selection=None,leg_load_profile='legacy',response_parameters=None)
            with patch.object(evaluate,'evaluation_items',return_value=cases),patch.object(evaluate,'from_sim2sim_config',return_value=conditions),patch.object(evaluate,'configure_samples',configured):
                evaluate.gpu(request)
            assert proof['integrations']==7000 and proof['pd_updates']==1400 and proof['PD_formula_max_error']<2e-5 and proof['external_wrench_peak']==0.
            frozen.write(target/'runtime-audit.json',dict(passed=True,**proof,optimizer_updates=0))
            if attitude:
                values=torch.stack(attitude_frames).cpu().numpy();t=np.arange(len(values))*.001;last=(t>=6)&(t<7)
                np.savez_compressed(target/'attitude-1ms.npz',time=t,quaternion=values[:,:,:4],angular_body=values[:,:,4:])
                q=values[:,:,:4];w,x,y,z=np.moveaxis(q,-1,0)
                gravity=np.stack((2*(w*y-x*z),-2*(y*z+w*x),2*(x*x+y*y)-1),axis=-1)
                omega=values[:,:,4:];perpendicular=np.linalg.norm(np.cross(omega,gravity),axis=-1)
                derivative=np.linalg.norm(np.diff(gravity,axis=0)/.001,axis=-1);rows=[]
                for i,sample in enumerate(cases):
                    with np.load(target/'traces'/(sample['id']+'.npz')) as trace:
                        alignment=float(np.max(np.abs(trace['angular_body'][:-1]-omega[:,i])))
                        assert alignment<1e-6
                    rows.append(dict(sample_id=sample['id'],body_xy_last1_peak_rad_s=float(np.linalg.norm(omega[last,i,:2],axis=-1).max()),
                        gravity_perpendicular_last1_peak_rad_s=float(perpendicular[last,i].max()),
                        gravity_derivative_last1_peak_rad_s=float(derivative[(t[1:]>=6)&(t[1:]<7),i].max()),
                        quaternion_omega_alignment_max_error=alignment))
                frozen.write(target/'attitude-diagnostic.json',dict(rows=rows,physics_dt=.001,optimizer_updates=0,
                    scope='Diagnostic decomposition along gravity; does not replace the declared body-XY acceptance threshold or alter pass/fail'))


    def report(out,iteration):
        import numpy as np
        from scripts.agent.fudan_ppo_walk import inspect_pd200_training as inspect
        inspect.RUN=RUN;inspect.report(out/'nominal')
        current=json.loads((out/'nominal/summary.json').read_text());before=json.loads((OLD4000/'summary.json').read_text())
        original=json.loads((OLD3000/'summary.json').read_text())
        groups={};rows=[]
        for label in ('3000','4000',str(iteration)):
            folder=out/'high-yaw'/label
            if not (folder/'acceptance/acceptance.json').exists():continue
            accepted=json.loads((folder/'acceptance/acceptance.json').read_text());scored={r['sample_id']:r for r in accepted['samples']}
            protocol=json.loads((folder/'protocol.json').read_text());model_rows=[]
            for sample in protocol['samples']:
                with np.load(folder/'traces'/(sample['id']+'.npz')) as trace:
                    mask=(trace['time']>=2)&(trace['time']<7);cmd=sample['case']['segments'][0]['command']
                    model_rows.append(dict(sample_id=sample['id'],model=label,yaw_command=cmd[1],height_command=cmd[2],
                        yaw_mean_rad_s=float(trace['angular_body'][mask,2].mean()),
                        yaw_mae_rad_s=float(np.abs(trace['angular_body'][mask,2]-cmd[1]).mean()),
                        vx_abs_mean_m_s=float(np.abs(trace['linear_body'][mask,0]).mean()),
                        world_horizontal_speed_peak_m_s=float(np.linalg.norm(trace['linear_world'][mask,:2],axis=1).max()),
                        pitch_peak_deg=float(abs(trace['roll_pitch_deg'][mask,1]).max()),
                        wheel_support_mean_N=trace['wheel_support'][mask].mean(0).tolist(),
                        body_contact_peak_N=float(trace['base_contact'][mask].max()),passed=scored[sample['id']]['passed'],
                        complete=scored[sample['id']]['complete'],finite=scored[sample['id']]['finite']))
            groups[label]=dict(passed=accepted['technical_passed'],total=accepted['total'],rows=model_rows);rows.extend(model_rows)
        zero=[];plans=json.loads((out/'nominal/plan.json').read_text())['samples']
        for height in (.22,.26,.30):
            idx=next(i for i,s in enumerate(plans) if s['case']['category']=='zero' and s['case']['segments'][0]['command'][2]==height)
            sid=plans[idx]['id'];values=[]
            for label,folder,summary in [('3000',OLD3000,original),('4000',OLD4000,before),(str(iteration),out/'nominal',current)]:
                with np.load(folder/'motor-pd200.npz') as motor:
                    mask=(motor['time']>=29)&(motor['time']<30)
                    pp=float(np.ptp(np.rad2deg(motor['values'][mask,idx][:,[6,7,9,10]]),axis=0).max())
                row=next(r for r in summary['rows'] if r['sample_id']==sid)
                values.append(dict(model=label,leg_last1_pp_deg_200Hz=pp,total_displacement_m=row['total_displacement_m'],passed=row['passed']))
            zero.append(dict(height=height,models=values))
        finished=json.loads((out/'checkpoint-audit.json').read_text())['training_finished']
        frozen.write(out/'comparison.json',dict(iteration=iteration,is_final=finished,nominal_passed={
            '3000':original['technical_passed'],'4000':before['technical_passed'],str(iteration):current['technical_passed']},
            zero=zero,high_yaw=groups,reward=current['reward'],optimizer_updates=0,training_original_budget_not_changed=True))
        if groups:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(2,3,figsize=(13,7))
            for row,sign in enumerate((1,-1)):
                for col,magnitude in enumerate((3,5,10)):
                    target=sign*magnitude;sid=f'high_yaw_{target:g}_0.26__50001'
                    ax=axes[row,col];ax.axhline(target,color='black',ls='--',lw=1,label='Command')
                    for label in groups:
                        with np.load(out/'high-yaw'/label/'traces'/(sid+'.npz')) as trace:
                            ax.plot(trace['time'],trace['angular_body'][:,2],lw=.8,label=label)
                    ax.set(title=f'h=0.26m, yaw target {target:+g} rad/s',xlabel='Time (s)',ylabel='Actual yaw rate (rad/s)')
                    ax.grid(alpha=.2);ax.legend()
            fig.tight_layout();fig.savefig(out/'high-yaw-tracking.png',dpi=150);plt.close(fig)


    def video_inputs(out,iteration):
        samples=['zero_0_0_0.26__50001','high_yaw_10_0.26__50001','high_yaw_-10_0.26__50001']
        previous=STAGE4400 if iteration!=5000 else ROOT/'artifacts/fudan_ppo_walk/20261116-high-yaw4800-effect-01'
        previous_label='4400' if iteration!=5000 else '4800'
        before=('4000',OLD4000,out/'high-yaw/4000') if iteration==4400 else (previous_label,previous/'nominal',previous/'high-yaw'/previous_label)
        models=[('before',*before),('after',str(iteration),out/'nominal',out/'high-yaw'/str(iteration))]
        for side,label,nominal,high in models:
            directory=out/'paired-video-inputs'/side;folder=directory/'no_external'
            (folder/'fixtures').mkdir(parents=True);(folder/'traces').mkdir()
            (folder/'fixtures/model.mjb').symlink_to(nominal/'gpu/fixtures/model.mjb')
            chosen=[]
            for sid in samples:
                source=nominal/'gpu' if sid.startswith('zero') else high
                protocol=json.loads((source/'protocol.json').read_text());chosen.append(next(s for s in protocol['samples'] if s['id']==sid))
                (folder/'traces'/(sid+'.npz')).symlink_to(source/'traces'/(sid+'.npz'))
            frozen.write(folder/'protocol.json',dict(samples=chosen,scope='Rendering links to verified GPU trajectories; no physics'))
            checkpoint=Path(json.loads((nominal/'plan.json').read_text())['checkpoint'])
            frozen.write(directory/'run.json',dict(checkpoint=str(checkpoint),sha256=frozen.sha(checkpoint),
                display_label=f'Iteration {label}',leg_p=20.,leg_d=1.))


    def main():
        p=argparse.ArgumentParser(inspect_high_yaw_stage.__doc__);p.add_argument('mode',choices=('audit','nominal','high-yaw','attitude','report','video-inputs','videos'))
        p.add_argument('--iteration',type=int,default=4400);p.add_argument('--output',type=Path,required=True)
        args=p.parse_args();out=args.output.resolve();iteration=args.iteration
        if args.mode=='audit':audit(out,iteration);return
        if args.mode=='video-inputs':video_inputs(out,iteration);return
        if args.mode=='videos':frozen.videos(out);return
        proof=json.loads((out/'checkpoint-audit.json').read_text());assert proof['iteration']==iteration and proof['passed']
        assert frozen.sha(out/'checkpoint'/f'model_{iteration}.pt')==proof['checkpoint_sha256']
        frozen.RUN=RUN;sys.meta_path.insert(0,frozen.FrozenTrainingSource())
        if args.mode in ('high-yaw','attitude'):high_yaw(out,iteration,attitude=args.mode=='attitude')
        elif args.mode=='report':report(out,iteration)
        else:
            from scripts.agent.fudan_ppo_walk import inspect_pd200_training as inspect
            from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
            import torch
            model=out/'checkpoint'/f'model_{iteration}.pt';metadata=torch.load(model,map_location='cpu',weights_only=False)
            conditions=replace(from_record(metadata['disturbances']),pushes=False,external_force_range=(0.,0.),external_torque_range=(0.,0.))
            inspect.MODEL=model;inspect.RUN=RUN;inspect.EXPERIMENT=EXPERIMENT
            inspect.run(out/'nominal',checkpoint_audit=lambda _:proof['snapshot_and_resource_checks'],conditions_override=conditions)
            plan=json.loads((out/'nominal/plan.json').read_text());plan['is_final_checkpoint']=proof['training_finished']
            frozen.write(out/'nominal/plan.json',plan)
        frozen.write(out/(args.mode+'-frozen-execution.json'),dict(modules=frozen.LOADED,optimizer_updates=0))

    main()
