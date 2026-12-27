"""Frozen Down 800 field diagnosis. All simulation changes are local to this process."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
import mujoco
import warp as wp
from scipy.spatial.transform import Rotation
from scipy.signal import savgol_filter
from scripts.agent.fudan_ppo_down import eval_handoff_to_walk as base
from ct_mjlab.envs.chuanliantui.fudan_ppo_down import env as down
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
from scripts.agent.real2sim.replay_usb_pd_targets import PoseSolver
from scripts.agent.real2sim.fit_leg_length_response import leg_pose
from scripts.agent.real2sim.replay_fudan_direct import gravity as projected_gravity

OUT = Path('artifacts/fudan_ppo_down/20261215-real-down800-diag-01')
ZIP = Path.home()/'桌面/交接包/20261215_Down800_v7_55_58.zip'
PACKAGE = Path('exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3')
ONNX = PACKAGE/'policy.onnx'
CK = Path('logs/mjlab/fudan_ppo_down/20261215-075613_center_opening_v8_1000_l40/model_800.pt')
AXES = ('lf','lr','rf','rr','lw','rw')
SIGN = np.array([1,1,-1,-1,1,-1])
ORDER = [0,1,3,4,2,5]
CENTER = np.array([-.6047205544565015,.6083241726212976,.6047205544560037,-.6083241726219305])
REAL_R = .0525
GRID = np.arange(-500,251,5)
LIMITS = np.array([40.]*4+[3.9]*2)


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def load(name):
    return json.loads((OUT/name).read_text())


def tensor(rows,key,axes):
    return np.array([[float(row[f'{key}_{a}']) for a in axes] for row in rows])


def col(rows,key):
    return np.array([float(row[key]) for row in rows])


def qs(a):
    return np.quantile(a,[0,.5,1],axis=0).tolist()


def error(a,b):
    delta=np.abs(a-b)
    assert np.isfinite(delta).all()
    return dict(max=float(delta.max()),mae=float(delta.mean()),per_axis_max=delta.max(0).tolist())


def read(z,folder,filename):
    with z.open(folder+'/'+filename) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')))


def first_time(t,mask):
    return float(t[mask][0]) if mask.any() else None


def lag_fit(t,cmd,feedback,lo=-100,hi=200):
    results=[]
    for j in range(cmd.shape[1]):
        idx=(t>=lo)&(t<=hi)
        x,y=cmd[:,j],feedback[idx,j]
        scores=[]
        for lag in range(0,51,5):
            shifted=np.interp(t[idx]-lag,t,x)
            scores.append(float(np.corrcoef(shifted,y)[0,1]))
        best=int(np.argmax(scores))
        results.append(dict(ms=5*best,r=scores[best],r0=scores[0],correlations=scores))
    return results


def geometry(q, pitch,roll,radius):
    # H7 leg projection and the actual XML base origin use different reference points.
    length,angle,points=leg_pose(q*SIGN[:4])
    solver=PoseSolver()
    wheels=[solver.model.body(name).id for name in ('lfwheel','rfwheel')]
    centers=[]
    gaps=[]
    for joint in q:
        _,gap=solver.solve(np.r_[joint[:2],0.,joint[2:],0.])
        centers.append(solver.data.xpos[wheels].copy())
        gaps.append(gap)
    rot=Rotation.from_euler('xyz',np.column_stack([roll,pitch,np.zeros_like(roll)]),degrees=True).as_matrix()
    relative=np.einsum('nij,nkj->nki',rot,np.array(centers))
    projected=points[:,:,1].mean(1)
    return dict(leg=length,leg_angle=angle,hip_projection=projected,
                height=radius-relative[:,:,2].mean(1),closure=np.asarray(gaps))


def audit_segment(z,meta,folder,net,session):
    ref=meta['reference_ns']
    def times(rows,key='now_ns'):
        return (col(rows,key)-ref)/1e6
    events=read(z,folder,'events.csv')
    events={e['event']:(int(e['now_ns'])-ref)/1e6 for e in events}
    cap=read(z,folder,'control.csv.capture.csv')
    adoption=read(z,folder,'adoption.csv')
    policy=read(z,folder,'control.csv.policy.csv')
    downlog={r['now_ns']:r for r in read(z,folder,'control.csv.down.csv')}
    by_log={r['log_sequence']:r for r in cap}
    valid=[by_log[a['log_sequence']] for a in adoption if a['profile']=='2' and a['adopted_pd_profile']=='2']
    assert len(valid)==meta['down_pd']
    assert all(r['applied_valid']=='1' and r['profile']=='2' and int(r['now_ns'])<meta['fault_ns'] for r in valid)
    assert all(a['adopted_seq']==r['adopted_seq'] and a['now_ns']==r['now_ns'] for a,r in zip(adoption,valid,strict=True))
    key=lambda r:(r['input_reset'],r['sequence'])
    applied=lambda r:(r['reset_count'],r['adopted_seq'])
    request={key(r):r for r in policy if r['event']=='request'}
    returned={key(r):r for r in policy if r['event']=='return' and r['accepted']=='1' and r['valid']=='1'}
    keys=list(dict.fromkeys(map(applied,valid)))
    assert len(keys)==meta['unique_adopted_actions']
    req=[request[k] for k in keys]
    ret=[returned[k] for k in keys]
    assert all(r['profile']=='2' for r in req+ret)
    assert all(r['request_ns']==q['now_ns'] for r,q in zip(ret,req))
    obs=tensor(req,'obs',range(25)).astype('f4')
    hist=tensor(req,'history',range(125)).astype('f4')
    actions=tensor(ret,'actions',range(6)).astype('f4')
    assert np.array_equal(obs,tensor(ret,'obs',range(25)).astype('f4'))
    assert np.array_equal(hist,tensor(ret,'history',range(125)).astype('f4'))
    ort_out=np.concatenate([session.run(['actions'],dict(obs=o[None],obs_history=h[None]))[0] for o,h in zip(obs,hist)])
    pt_out=np.concatenate([net.act_inference(torch.from_numpy(o[None]),torch.from_numpy(h[None]))[0].numpy() for o,h in zip(obs,hist)])
    tc=times(valid)
    tp=times(req)
    cutoff=events['feedback_invalid']
    complete=col(adoption,'submission_complete')==1
    assert complete.sum()==meta['complete_submissions']
    normal=(tc<cutoff)&complete
    selected=np.unique([keys.index(applied(r)) for r,keep in zip(valid,normal) if keep])
    w=(tp>=-500)&(tp<=250)
    adopted=[returned[applied(r)] for r in valid]
    applied_raw=tensor(valid,'actions_raw',range(6))
    used=tensor(valid,'actions_used',range(6))
    all_returns=tensor(adopted,'actions',range(6))
    source={r['now_ns']:r for r in cap}
    sensors=[source[r['now_ns']] for r in req]
    body=np.stack([col(sensors,f'body_g{k}_rad_s') for k in 'xyz'],1)
    gyro=np.stack([col(sensors,f'raw_g{k}_deg_s') for k in 'xyz'],1)
    raw_body=np.deg2rad(gyro[:,[1,0,2]]*[-1,1,1])
    q=tensor(sensors,'quat','wxyz')
    gravity=projected_gravity(q)
    # Capture model_* describes the adopted command. Inputs use the current request.
    cmd=np.stack([col(sensors,k) for k in ('cmd_vx_before_model_clip','cmd_yaw_before_model_clip','model_height_m')],1)
    measured=tensor(sensors,'position',AXES[:4])*SIGN[:4]
    # Encoder wrap spacing observed between raw CAN and the PD snapshot; check against 2*pi separately.
    turns=np.rint((measured-CENTER)/(2*np.pi))
    measured-=turns*6.28318
    wrapped_error=error(measured+turns*(6.28318-2*np.pi),tensor(sensors,'pd_position',range(4)))
    rates=tensor(sensors,'velocity',AXES)*SIGN
    reconstructed=np.column_stack((body*.25,gravity,cmd*[2,.25,5],measured-CENTER,
                                   rates[:,[0,1,4,2,3,5]]*.05,tensor(sensors,'actions_used',range(6))))
    pd_q=tensor(valid,'pd_position',range(4))
    pd_v=tensor(valid,'pd_velocity',range(6))
    target=tensor(valid,'target',AXES)
    reconstructed_target=used[:,ORDER]*.5
    reconstructed_target[:,:4]+=CENTER
    reconstructed_target[:,4:]=np.clip(used[:,[2,5]]*10,-150,150)
    pd=np.c_[20*(target[:,:4]-pd_q)-pd_v[:,:4],.1*(target[:,4:]-pd_v[:,4:])]
    clipped=tensor(valid,'torque_clipped',AXES)
    fb=tensor(valid,'feedback_nm',AXES)*SIGN
    sent=tensor(valid,'applied_physical_nm',AXES)*SIGN
    imu_age=tc-times(valid,'imu_rx_ns')
    motor_age=tc[:,None]-(tensor(valid,'fb_rx_ns',AXES)-ref)/1e6
    rt=times(ret)-tp
    pd_age=tc-times(adopted,'request_ns')
    stats=dict(valid_pd=len(valid),complete=int(complete.sum()),unique=len(keys),healthy_pd=int(normal.sum()),
               healthy_unique=len(selected),events_ms=events,window_policy_samples=int(w.sum()),
               input_range=qs(obs[w]),command_range=qs(obs[w,6:9]/[2,.25,5]),
               trt_ort=error(actions[selected],ort_out[selected]),trt_pt=error(actions[selected],pt_out[selected]),
               pt_ort=error(pt_out[selected],ort_out[selected]),window_trt_ort=error(actions[w],ort_out[w]),
               all_valid_including_stale_trt_ort=error(actions,ort_out),all_valid_including_stale_trt_pt=error(actions,pt_out),
               request_to_pd_ms=qs(pd_age[normal]),request_to_return_ms=qs(rt[selected]),
               inference_ms=qs(((col(ret,'inference_end_ns')-col(ret,'inference_begin_ns'))/1e6)[selected]),
               policy_dt_ms=qs(np.diff(tp[selected])),pd_dt_ms=qs(np.diff(tc[normal])),
               motor_age_ms=qs(motor_age[normal]),imu_age_ms=qs(imu_age[normal]),
               raw_to_body_gyro=error(raw_body[selected],body[selected]),
               obs_rebuild=error(obs[selected],reconstructed[selected]),
               newest=error(hist[selected,-25:],obs[selected]),
               history_shift=error(hist[selected[1:],:100],hist[selected[1:]-1,25:])['max'],
               previous_action=error(obs[selected[1:],19:],actions[selected[1:]-1]),
               pd_adoption=error(applied_raw[normal],all_returns[normal]),used_raw=error(used[normal],applied_raw[normal]),
               target_rebuild=error(target[normal],reconstructed_target[normal]),
               pd_rebuild=error(pd[normal],tensor(valid,'torque_unclipped',AXES)[normal]),
               sign=error(clipped[normal],(tensor(valid,'request_physical_nm',AXES)*SIGN)[normal]),
               wheel_feedback_available=bool(np.isfinite(fb[normal,4:]).any()))
    stats['observer_window_phase_counts']=dict(Counter(
        downlog[r['now_ns']]['phase'] for r,keep in zip(req,w) if keep))
    stats['window_observer_cmd_error']=max(abs(float(downlog[r['now_ns']]['vx_cmd'])-float(o[6])/2.)
                                           for r,o,keep in zip(req,obs,w) if keep)
    stats['window_ramp_active']=int(col(sensors,'down_ramp_active')[w].sum())
    stats['angle_wrap_using_math_2pi']=wrapped_error
    stats['q_revolutions']=qs(turns[selected])
    stats['window_obs_rebuild']=error(obs[w],reconstructed[w])
    stats['window_motors_age_ms']=qs(motor_age[(tc>=-500)&(tc<=250)])
    stats['window_imu_age_ms']=qs(imu_age[(tc>=-500)&(tc<=250)])
    stats['window_pt']=error(actions[w],pt_out[w])
    stats['clip_check']=error(clipped[normal],np.clip(pd[normal],-LIMITS,LIMITS))
    stats['pd_position_check']=error(tensor(sensors,'pd_position',range(4))[selected],measured[selected])
    stats['adopted_times_match']=all(a['return_ns']==r['now_ns'] for a,r in zip(adoption,adopted))
    stats['post_turn_error']=error(obs[selected,9:13],measured[selected]-CENTER)
    stats['post80_requests']=int((tp[selected]>=events['pitch_80']).sum())
    stats['before80_trt_ort']=error(actions[tp<events['pitch_80']],ort_out[tp<events['pitch_80']])
    stats['before80_trt_pt']=error(actions[tp<events['pitch_80']],pt_out[tp<events['pitch_80']])
    dyn=read(z,folder,'control.csv')
    dyn=[r for r in dyn if -550<= (int(r['now_ns'])-ref)/1e6 <=260]
    t1=times(dyn)
    pitch=col(dyn,'pitch_deg')
    gy=np.deg2rad(col(dyn,'gx_deg_s'))
    alpha=savgol_filter(gy,11,3,deriv=1,delta=.001)
    stats['pitch_crossings_ms']={k:first_time(t1,pitch>=int(k)) for k in ['5','15','30','45','60','80']}
    select=(t1>=0)&(t1<=200)
    stats['gyro_peak_rad_s']=float(gy[select].max())
    stats['accel_peak_rad_s2']=float(alpha[select].max())
    stats['accel_peak_ms']=float(t1[select][alpha[select].argmax()])
    np.savez_compressed(OUT/(folder+'_inference.npz'),request_ms=tp,seq=col(req,'sequence'),obs=obs,history=hist,
                        engine=actions,onnx=ort_out,pt=pt_out,healthy_indices=selected,pd_ms=tc,normal_pd=normal,
                        adoption_seq=col(valid,'adopted_seq'),obs_rebuilt=reconstructed,complete=complete)
    take=normal & (tc>=-505)&(tc<=255)
    rows=[r for r,flag in zip(valid,take) if flag]
    t=tc[take]
    data=dict(ms=t,pitch=col(rows,'raw_pitch_deg'),roll=-col(rows,'raw_roll_deg'),gyro=col(rows,'body_gy_rad_s'),
              alpha=np.interp(t,t1,alpha),q=pd_q[take],v=pd_v[take,:4],target=target[take,:4],tau=pd[take,:4],
              clipped=clipped[take,:4],sent=sent[take,:4],actual=fb[take,:4],
              wheel=pd_v[take,4:]*[1,-1]*REAL_R,wheel_target=target[take,4:]*[1,-1]*REAL_R,
              wheel_tau=clipped[take,4:]*[1,-1],wheel_sent=sent[take,4:]*[1,-1],
              current=tensor(rows,'current_physical_raw',AXES[4:]),saturated=col(rows,'saturated'),
              reference_height=col(rows,'geometry_height_m'),cmd=col(rows,'model_vx'))
    data['age_ms']=motor_age[take]
    data['imu_ms']=imu_age[take]
    data['sequence']=col(rows,'adopted_seq')
    data['submit_delay_ms']=(tensor(rows,'submit_end_ns',AXES)-col(rows,'now_ns')[:,None])/1e6
    data['wheel_raw_command']=tensor(rows,'command_code',AXES[4:])
    data['fb_timestamp_ns']=tensor(rows,'fb_rx_ns',AXES)
    data.update(geometry(data['q'],data['pitch'],data['roll'],REAL_R))
    stats['leg_check']=error(data['leg'],tensor(rows,'measured_leg',['l_m','r_m']))
    stats['projection_check']=error(data['hip_projection'],data['reference_height'])
    stats['wheel_lag_current']=lag_fit(t,data['wheel_sent'],data['current'])
    stats['hip_lag']=lag_fit(t,data['sent'],data['actual'])
    stats['hip_angle_lag']=lag_fit(t,data['target'],data['q'])
    stats['wheel_lag_speed']=lag_fit(t,data['wheel_target'],data['wheel'])
    stats['hip_lag_impact']=lag_fit(t,data['sent'],data['actual'],0,200)
    stats['wheel_current_lag_impact']=lag_fit(t,data['wheel_sent'],data['current'],0,200)
    stats['hip_lag_pre']=lag_fit(t,data['sent'],data['actual'],-450,-5)
    stats['approach_speed']=float(col(read(z,folder,'approach.csv'),'mean_m_s').mean())
    full_speed=np.column_stack([col(dyn,'wheel_velocity0'),col(dyn,'wheel_velocity1')])*REAL_R
    stats['wheel_5ms']=drop(t1,full_speed)
    np.savez_compressed(OUT/(folder+'.npz'),**data)
    np.savez_compressed(OUT/(folder+'_1ms.npz'),ms=t1,pitch=pitch,gyro=gy,alpha=alpha,wheel=full_speed)
    save(folder+'.json',stats)


def drop(t,wheel):
    delta=wheel[5:]-wheel[:-5]
    select=(t[5:]>=-50)&(t[5:]<=60)
    return [dict(first_ms=first_time(t[5:],select & (delta[:,k]<-.25)),
                 steepest_m_s2=float(delta[select,k].min()/.005),
                 steepest_ms=float(t[5:][select][delta[select,k].argmin()])) for k in range(2)]


@torch.inference_mode()
def field():
    import onnxruntime as ort
    info=json.loads((PACKAGE/'interface.json').read_text())
    assert base.sha(ONNX)==info['onnx_sha256'] and base.sha(CK)==info['checkpoint_sha256']
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(ONNX),sess_options=opt,providers=['CPUExecutionProvider'])
    net,_,audit=base.frozen(CK,info['checkpoint_sha256'],'cpu')
    with ZipFile(ZIP) as z:
        assert z.testzip() is None
        for meta,folder in zip(json.loads(z.read('index.json'))['segments'],('01_RL_55','02_RL_58'),strict=True):
            audit_segment(z,meta,folder,net,sess)
    assert audit['weights_sha256_before']==base.weight_sha(net)
    save('sources.json',dict(archive_sha256=base.sha(ZIP),model=info['checkpoint_sha256'],onnx=info['onnx_sha256'],
                             weights=base.weight_sha(net),updates=0))



def mesh_radii(model):
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    radii=[]
    for name in ('lfwheel','rfwheel'):
        body=model.body('robot/'+name).id
        gid,=np.flatnonzero((model.geom_bodyid==body)&(model.geom_contype!=0))
        mid=model.geom_dataid[gid]
        start=model.mesh_vertadr[mid]
        pts=model.mesh_vert[start:start+model.mesh_vertnum[mid]]
        xyz=pts@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid]-data.xpos[body]
        radii.append(float(np.linalg.norm(xyz[:,[0,2]],axis=1).max()))
    return radii


def simulation(label,radius=.060,lip=None,extra=False,offset=0.):
    torch.manual_seed(1)
    cfg=base.FudanDownCfg()
    cfg.down.approach_speed_min_m_s=.35
    cfg.down.approach_height_range_m=(.24,.35)
    cfg.commands.velocity_initial=cfg.commands.velocity_max=1.3
    cfg.down.stall_timeout_s=0.
    cfg.env.episode_length_s=8.
    if lip is not None:
        # Keep the upper deck and apron fixed, move only the lip top.
        cfg.down.profile['drop_m']+=lip-cfg.down.profile['lip_rise_m']
        cfg.down.profile['lip_rise_m']=lip
    cfg.down.contact_capacity=128
    cfg.down.constraint_capacity=512
    dist=replace(base.from_task_config(cfg),action_delay_ms=(15.,15.),sensor_delay_ms=(2.,2.))
    info=json.loads((PACKAGE/'interface.json').read_text())
    model,metadata,audit=base.frozen(CK,info['checkpoint_sha256'],'cuda:0')
    original=down.make_down_env_cfg
    def modified(*args,**kwargs):
        physics=original(*args,**kwargs)
        robot=physics.scene.entities['robot']
        create=robot.spec_fn
        def wheel_spec():
            spec=create()
            for name in ('lfwheel','rfwheel'):
                mesh=spec.mesh(name)
                mesh.scale[:]=np.asarray(mesh.scale)*[radius/.060,1.,radius/.060]
            if offset:
                for geom in spec.body('base_link').geoms:
                    if geom.contype or geom.conaffinity:
                        geom.pos[2]+=offset
            return spec
        if radius!=.060 or offset:
            robot.spec_fn=wheel_spec
        return physics
    cases=[(v,h,mu) for v in (1.5,1.8) for h,mu in
           ((.30,.8),(.30,1.5),(.28,.8),(.29,.8),(.31,.8),(.32,.8),(.33,.8),(.34,.8),(.35,.8))]
    variants = ['reference','yaw+4','yaw-4','hip10','hip15','hip20','wheel+5','wheel+10',
                'hip15_wheel+5','mass_COM','mass_COM_hip15','mass_COM_hip15_yaw+4','mass_COM_hip15_yaw-4',
                'mass_COM_hip15_friction','mass_COM_hip15_wheel+5']
    if extra:
        cases=[(v,.30,1.5 if 'friction' in arm else .8) for v in (1.5,1.8) for arm in variants]
    n=len(cases)
    with patch.object(down,'make_down_env_cfg',side_effect=modified):
        env=down.DownEnv(n,randomized=False,device='cuda:0',cfg=cfg,
                         reset_contract=metadata['reset_contract'],disturbances=dist)
    try:
        sim=env.env.sim
        m=sim.mj_model
        actual_radii=mesh_radii(m)
        assert max(abs(v-radius) for v in actual_radii)<.0001,actual_radii
        print('radii',actual_radii,flush=True)
        env.env.cfg.auto_reset=False
        if 'geom_friction' not in sim.expanded_fields:
            fields=('geom_friction',)
        if extra:
            fields+=('body_mass','body_inertia','body_ipos')
        sim.expand_model_fields(fields)
        sim.model.geom_friction[...,0]=.8
        m.geom_friction[:,0]=.8
        speed,height,base_mu=env.commands.new_tensor(cases).T
        sim.model.geom_friction[:,env.base_geom,0]=base_mu
        if extra:
            from mjlab.managers.event_manager import RecomputeLevel
            arms=variants*2
            has_mass=torch.tensor(['mass_COM' in arm for arm in arms],device=env.device)
            bid=m.body('robot/base_link').id
            factor=(m.body_mass[bid]+3.7054)/m.body_mass[bid]
            sim.model.body_mass[has_mass,bid]+=3.7054
            sim.model.body_inertia[has_mass,bid]*=factor
            sim.model.body_ipos[has_mass,bid,0]+=.021
            sim.recompute_constants(RecomputeLevel.set_const)
            hip_delay=torch.tensor([next((i for i in (10,15,20) if f'hip{i}' in arm),0)
                                    for arm in arms], device=env.device)
            wheel_delay=speed.new_tensor([5. if 'wheel+5' in arm else 10. if 'wheel+10' in arm else 0. for arm in arms])
            motor=env.action.wheel_motor
            motor.configure(delay_ms=(motor.delay_steps+motor.delay_fraction)+wheel_delay)
        env.terrain.terrain_levels.fill_(3)
        env.terrain.terrain_types.fill_(1)
        ids=torch.arange(n,device=env.device)
        env.reset_idx(ids)
        if extra:
            angle=speed.new_tensor([4 if 'yaw+4' in arm else -4 if 'yaw-4' in arm else 0 for arm in arms])
            sim.data.qpos[:,3]=(angle.deg2rad()/2).cos()
            sim.data.qpos[:,6]=(angle.deg2rad()/2).sin()
            # Delay only the hip effort after PD. Keep the policy's 15/2 ms queues intact.
            real_apply=env.action.apply_actions
            pending=speed.new_zeros((21,n,4))
            legs=env.action._leg_action_ids
            def delayed():
                real_apply()
                pending[tick%21]=env.action.torques[:,legs]
                delayed_torque=pending[(tick-hip_delay)%21,ids]
                env.robot.set_joint_effort_target(delayed_torque,joint_ids=env.action._physical_joint_ids[legs])
            env.action.apply_actions=delayed
        sim.data.qpos[:,2]+=radius-.060
        sim.forward()
        env.env.scene.update(dt=0.)
        sim.sense()
        env._update_state()
        env.previous_position.copy_(env.position)
        env.commands[:]=env.commands[0].clone()
        fifo=env.action.disturbances
        fifo.sensors[:]=env.action.sensor_frame()
        assert (fifo.sensor_steps==2).all() and (fifo.action_steps==15).all()
        origin=env.terrain.env_origins.clone()
        origin[:,0]+=env.edge_from_spawn
        probe=base.LandingProbe(env,cases)
        action=env.action
        order=torch.tensor(ORDER,device=env.device)
        a_ids=[m.actuator('robot/'+k+'_motor').id for k in ('lf0','lf00','rf0','rf00','lfwheel','rfwheel')]
        center=env.commands.new_tensor(CENTER)
        ph=env.commands.new_tensor([1.,-1.])
        buf=env.commands.new_empty((4200,n,43))
        mu_seen=torch.zeros((n,2),device=env.device)
        mu_max_err=torch.zeros_like(mu_seen)
        tick=0
        update=env.contacts.update
        base_sensor=env.env.scene['step_base']
        wheel_sensor=env.env.scene['step_wheels']
        def capture():
            nonlocal tick
            result=update()
            q=sim.data.qpos
            v=sim.data.qvel
            w,x,y,z=q[:,3:7].unbind(-1)
            pitch=(2*(w*y-z*x)).clamp(-1.,1.).asin().rad2deg()
            roll=torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)).rad2deg()
            speed_now=v[:,action._motor_v_adr][:,order]
            pos=q[:,action._motor_q_adr][:,order[:4]]
            target=action._control_actions[:,order]
            tau=action.torques[:,order]
            applied=sim.data.actuator_force[:,a_ids]
            wx,_=env.wheel_section()
            base_force=base_sensor.data.force.norm(dim=-1).amax(-1)
            wheel_force=wheel_sensor.data.force.reshape(n,2,4,3).sum(2)
            scalar=torch.stack((pitch,roll,v[:,4],q[:,2]-origin[:,2],q[:,0]-origin[:,0],v[:,0],
                                base_force,env.commands[:,0]),1)
            row=torch.cat((scalar,pos,speed_now[:,:4],center+target[:,:4]*.5,tau[:,:4],applied[:,:4],
                           speed_now[:,4:]*ph*radius,target[:,4:].mul(10.).clamp(-150,150)*ph*radius,
                           tau[:,4:]*ph,applied[:,4:]*ph,wx,wheel_force[:,:,0],wheel_force[:,:,2],
                           base_sensor.data.pos[:,0,0:1]-origin[:,0:1]),1)
            buf[tick].copy_(row)
            if tick%50==0 or (base_force>1).any():
                count=int(probe.count.max())
                pair=probe.geom[:count].long()
                world=probe.world[:count].long()
                terrain=(probe.geom_body[pair]==probe.terrain_body).any(-1)
                for j,mask in enumerate((probe.wheel_body[pair].any(-1),(pair==env.base_geom).any(-1))):
                    valid=terrain & mask
                    idx=world[valid]
                    if idx.numel():
                        mu_seen[:,j].add_(torch.bincount(idx,minlength=n))
                        expected=base_mu[idx] if j else .8
                        diff=(probe.friction[:count,:2][valid].T-expected).abs().amax(0)
                        mu_max_err[:,j].scatter_reduce_(0,idx,diff,reduce='amax')
            tick+=1
            return result
        with patch.object(env.contacts,'update',side_effect=capture):
            obs,_,_,_,_,history=env.step(env.position.new_zeros((n,6)),auto_reset=False)
            env.commands[:,:2]=0.
            env.commands[:,2]=height
            term=[]
            for k in range(365):
                if k==50:
                    env.commands[:,0]=speed
                    obs[:,6:9]=env.commands*obs.new_tensor(cfg.normalization.command)
                act,_=model.act_inference(obs,history)
                obs,_,_,done,detail,history=env.step(act,auto_reset=False)
                term.append(torch.stack([done,detail['down_bottom_out'],env.past_lip,env.ray_failed],1))
        assert not env.contacts.capacity_overflow.any()
        assert (mu_seen[:,0]>0).all() and mu_max_err.max()<1e-5,mu_max_err
        assert base.weight_sha(model)==audit['weights_sha256_before']
        traces=buf[:tick].cpu().numpy()
        assert np.isfinite(traces).all()
        np.savez_compressed(OUT/(label+'.npz'),data=traces,events=torch.stack(term).cpu().numpy())
        save(label+'.json',dict(radius=radius,actual_radii=actual_radii,lip=cfg.down.profile['lip_rise_m'],
             cases=cases,arms=arms if extra else ['standard']*n,base_offset_m=offset,
             mass_kg=sim.model.body_mass[:,env.robot.indexing.body_ids].sum(-1).tolist(),mu_samples=mu_seen.tolist(),mu_max_error=mu_max_err.tolist(),
             overflow=False,weights=base.weight_sha(model),updates=0))
    finally:
        env.close()


NAMES = ('01_RL_55','02_RL_58')
LABELS = ('r60','r52.5','r50','lower3','lip40','lip60','lag52','lag60','lift40','lift100','lift180')


def sample_grid(a):
    t=a['ms']
    idx=np.searchsorted(t,GRID)
    idx=np.clip(idx,1,len(t)-1)
    idx-=np.abs(t[idx-1]-GRID)<np.abs(t[idx]-GRID)
    assert np.max(np.abs(t[idx]-GRID))<2.6 and (np.diff(idx)==1).all()
    return {k:v[idx] for k,v in a.items()}


def write_csv(path,arrays):
    columns={}
    for name,values in arrays.items():
        if values.ndim==1:
            columns[name]=values
        else:
            for j in range(values.shape[1]):
                label=(AXES[4:] if values.shape[1]==2 else AXES)[j]
                columns[name+'_'+label]=values[:,j]
    with (OUT/path).open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values(),strict=True))


def sim_case(x,radius,k):
    # Each capture is at the end of a 1 ms step. Hold the target used at PD update.
    target_tick=np.arange(len(x))//5*5
    take=k+GRID
    selected=x[take].astype(float)
    command=x[target_tick[take]]
    return dict(ms=GRID,pitch=selected[:,0],roll=selected[:,1],gyro=selected[:,2],
                alpha=savgol_filter(x[:,2],11,3,deriv=1,delta=.001)[take],
                height=selected[:,3],root_x=selected[:,4],vx=selected[:,5],base_force=selected[:,6],
                cmd=selected[:,7],q=selected[:,8:12],v=selected[:,12:16],target=command[:,16:20],
                tau=selected[:,20:24],sent=selected[:,20:24],actual=selected[:,24:28],
                wheel=selected[:,28:30],wheel_target=command[:,30:32],wheel_tau=selected[:,32:34],
                wheel_sent=selected[:,34:36],wheel_x=selected[:,36:38],wheel_fx=selected[:,38:40],
                wheel_fz=selected[:,40:42],leg=leg_pose(selected[:,8:12]*SIGN[:4])[0])


def timing_diff(a,b):
    # Compare the disturbance response after subtracting each approach mean.
    limits=dict(wheel=.25,gyro=1.,pitch=5.,roll=5.,q=.1,actual=5.,wheel_tau=1.)
    result={}
    for key,limit in limits.items():
        delta=a[key]-b[key]
        delta=delta-delta[(GRID>=-105)&(GRID<-5)].mean(0)
        mag=np.abs(delta.reshape(len(GRID),-1)).max(1)
        above=(mag>=limit)&(GRID>=0)
        first=np.flatnonzero(above[:-2]&above[1:-1]&above[2:])
        result[key]=dict(threshold=limit,first_ms=int(GRID[first[0]]) if len(first) else None)
    return result


def breakdown(data):
    w=(data['ms']>=0)&(data['ms']<=200)
    pre=(data['ms']>=-105)&(data['ms']<-5)
    moment=lambda torque: -torque@SIGN[:4]
    result=dict(pre_mean={key:np.mean(data[key][pre],axis=0).tolist() for key in
                           ('height','q','leg','roll','pitch','gyro','wheel','target','actual','wheel_target')},
                peak_abs={k:abs(data[k][w]).max(0).tolist() for k in ('tau','sent','actual','wheel_tau','wheel','gyro','roll')},
                hip_error_rms=np.sqrt(np.mean((data['sent'][w]-data['actual'][w])**2,axis=0)).tolist(),
                wheel_saturation_count=(np.abs(data['wheel_tau'][w])>=3.899).sum(0).tolist(),
                hip_saturation_count=(np.abs(data['sent'][w])>=39.999).sum(0).tolist(),
                samples=int(w.sum()))
    result['wheel_sat_onset_ms']=[first_time(data['ms'],w&(abs(a)>=3.899)) for a in data['wheel_tau'].T]
    result['hip_reaction_Nm']=[]
    for start in range(0,200,25):
        mask=(data['ms']>=start)&(data['ms']<start+25)
        result['hip_reaction_Nm'].append([start,*[float(moment(data[k])[mask].mean()) for k in ('sent','actual')]])
    return result


def compare():
    summary=dict(sources=load('sources.json'),field={},sim=[],alignment={},diagnostic={})
    real=[]
    for folder in NAMES:
        raw=dict(np.load(OUT/(folder+'.npz')))
        stats=load(folder+'.json')
        stats.update(breakdown(raw))
        stats['closure_max_m']=float(raw['closure'].max())
        a=sample_grid(raw)
        real.append(a)
        write_csv(folder+'_5ms.csv',dict(grid_ms=GRID,**a))
        stats['keyframes']={str(t):{key:a[key][j].tolist() for key in ['ms','pitch','gyro','roll','wheel','height',
                    'q','actual','sent','target','wheel_tau']} for j,t in enumerate(GRID) if t%25==0}
        summary['field'][folder]=stats
    nominal={}
    for name in LABELS:
        settings=load(name+'.json')
        arrays=np.load(OUT/(name+'.npz'))
        states,events=arrays['data'],arrays['events']
        result=[]
        for i,(speed,cmd_h,mu) in enumerate(settings['cases']):
            x=states[:,i]
            wheel=x[:,28:30]
            candidates=np.flatnonzero(((wheel[5:]-wheel[:-5]).min(1)<-.25)&(x[5:,36:38].max(1)>-.28))+5
            assert len(candidates)>0
            k=int(candidates[0])
            t=np.arange(len(x))-k
            assert 500<=k<len(x)-250
            ts=np.arange(len(events))*10+19-k
            window=(t>=0)&(t<=250)
            pre=(t>=-105)&(t<-5)
            sim=sim_case(x,settings['radius'],k)
            first80=first_time(t,(t>=0)&(x[:,0]>=80))
            bottom=first_time(ts,events[:,i,1])
            stop=first_time(ts,events[:,i,0])
            base_hit=first_time(t,x[:,6]>1.)
            correction=x[window,2]
            data=dict(label=name,index=i,speed=speed,cmd_h=cmd_h,base_mu=mu,variant=settings.get('arms',['standard']*len(settings['cases']))[i],
                      actual_radius_m=settings['actual_radii'],lip_m=settings['lip'],offset=settings.get('base_offset_m',0.),
                      mass_kg=settings.get('mass_kg',[None]*len(settings['cases']))[i],k=k,first80_ms=first80,
                      pre_height=float(x[pre,3].mean()),pre_speed=float(x[pre,5].mean()),
                      pre_wheel=wheel[pre].mean(0).tolist(),wheel_5ms=drop(t,wheel),
                      pitch_max_250=float(x[window,0].max()),pitch_peak_ms=int(x[window,0].argmax()),
                      pitch_200=float(x[k+200,0]),gyro_200=float(x[k+200,2]),gyro_max=float(correction.max()),
                      peak_base_force=float(x[window,6].max()),first_base_ms=base_hit,
                      first_base_x=float(x[k+int(base_hit),42]) if base_hit is not None else None,
                      first_clear_ms=first_time(ts,events[:,i,2]),bottom_ms=bottom,done_ms=stop,
                      ray_miss=bool(events[:,i,3].any()),wheel_x_200=x[k+200,36:38].tolist(),
                      reverse_ms=first_time(t,window&(t>=50)&(x[:,2]<0)),
                      mu_samples=settings['mu_samples'][i],mu_error=settings['mu_max_error'][i])
            result.append(data)
            if cmd_h==.30 and mu==.8 and settings.get('arms',['standard']*len(settings['cases']))[i] in ('standard','reference'):
                label=f'{name}_{speed}'
                nominal[label]=sim
                data['dynamics']=breakdown(sim)
                if name in ('r60','r52.5','r50'):
                    write_csv(label+'_5ms.csv',sim)
                    summary['alignment'][label]=[timing_diff(r,sim) for r in real]
        summary['sim']+=result
    for r in summary['sim']:
        r['matched_80']=r['first80_ms'] is not None and 180<=r['first80_ms']<=230
    summary['diagnostic']['high_resolution']={}
    for folder,real5 in zip(NAMES,real):
        one=np.load(OUT/(folder+'_1ms.npz'))
        result={}
        for label in ('r60','r52.5'):
            for row in summary['sim']:
                if row['label']!=label or row['cmd_h']!=.30 or row['base_mu']!=.8:
                    continue
                grid=np.arange(-500,251)
                x=np.load(OUT/(label+'.npz'))['data'][row['k']+grid,row['index']]
                onset={}
                for key,sim,limit in [('wheel',x[:,28:30],.25),('gyro',x[:,2:3],1.),('pitch',x[:,:1],5.)]:
                    field=np.column_stack([np.interp(grid,one['ms'],v) for v in one[key].reshape(len(one['ms']),-1).T])
                    delta=field-sim
                    delta-=delta[(grid>=-105)&(grid<-5)].mean(0)
                    over=(np.abs(delta[grid>=0])>=limit).any(1)
                    hits=np.flatnonzero(np.convolve(over.astype(int),np.ones(5),mode='valid')==5)
                    onset[key]=dict(first_ms=int(hits[0]) if len(hits) else None, threshold=limit, consecutive_samples=5)
                result[f'{label}_{row["speed"]}']=onset
        for key in ('actual','sent'):
            reaction=-real5[key]@SIGN[:4]
            neg=(reaction<0)&(real5['ms']>110)
            result[key+'_pitch_reaction_negative_ms']=first_time(real5['ms'][:-1],neg[1:]&neg[:-1])
        result['snapshots']={str(ms):{key:np.asarray(one[key][np.argmin(abs(one['ms']-ms))]).tolist()
                               for key in ('pitch','gyro','alpha','wheel')} for ms in (0,10,25,50,75,100,125,150,175,200,250)}
        summary['diagnostic']['high_resolution'][folder]=result
    summary['diagnostic']['match_definition']='first pitch >=80 deg at +180..230 ms from drop, no prior dual clearance'
    for row in summary['sim']:
        row['matched_80']=row['matched_80'] and (row['first_clear_ms'] is None or row['first_clear_ms']>row['first80_ms'])
    summary['diagnostic']['gpu_columns']=['pitch_deg','roll_deg','gyroY_rad_s','root_height_above_approach_m',
        'root_x_m','vx_world','base_force_N','cmd_x','q[4]','dq[4]','current_delayed_target[4]','pd_clipped[4]',
        'actuator_force[4]','wheel_speed[2]','wheel_target[2]','wheel_pd[2]','wheel_effort[2]','wheel_x[2]',
        'wheel_fx[2]','wheel_fz[2]','base_contact_x_m']
    summary['diagnostic']['total']=len(summary['sim'])
    summary['diagnostic']['matched']=sum(r['matched_80'] for r in summary['sim'])
    summary['diagnostic']['labels']=dict(real_radius_m=REAL_R,simulation_actions_ms=15,simulation_sensors_ms=2,
        hip_axes=AXES[:4], wheel_axes=AXES[4:], quantile_order=['min','median','max'],
        high_resolution='approach mean subtracted, 1ms interpolation, sustained five samples',
        feedback_lag='maximum Pearson correlation over 0..50 ms by 5 ms in -100..200 ms; includes sampling',
        attachment='reference_ns, nearest original control sample on -500:5:250 grid')
    save('diag_summary.json',summary)
    with (OUT/'sensitivity.csv').open('w',newline='') as stream:
        keys=[k for k in summary['sim'][0] if k!='dynamics']
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summary['sim'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    series=[('RL 55',real[0],'#c84238'),('RL 58',real[1],'#e58d15'),
            ('60 mm 1.50',nominal['r60_1.5'],'#56a0cc'),('60 mm 1.80',nominal['r60_1.8'],'#184980'),
            ('52.5 mm 1.80',nominal['r52.5_1.8'],'#168066')]
    def style(ax,title):
        ax.set_title(title,fontsize=10,loc='left')
        ax.grid(alpha=.18)
        ax.axvline(0,color='.25',lw=.8)
        ax.set_xlim(-500,250)
        ax.set_xticks([-500,-350,-200,-100,0,100,200,250])
    fig,axes=plt.subplots(5,3,figsize=(17,15),sharex=True)
    for ax,(key,title) in zip(axes.flat,[
        ('pitch','Pitch (deg)'),('gyro','Body gyro Y (rad/s)'),('alpha','Gyro Y derivative (rad/s²)'),
        ('roll','Roll (deg)'),('height','Base height (m) · real = flat-support estimate'),('leg','Mean leg length (m)'),
        ('wheel0','Left wheel peripheral speed (m/s)'),('wheel1','Right wheel peripheral speed (m/s)'),
        ('wheel_tau','Mean clipped wheel request (Nm)'),
        ('q','Mean front hip angle (rad, mirrored)'),('target','Mean front hip target (rad, mirrored)'),
        ('actual','Front hip feedback / sim effort (Nm, mirrored)'),
        ('sent','Rear hip PD request (Nm, mirrored)'),('rear','Rear hip feedback / sim effort (Nm, mirrored)'),
        ('wheel_target','Mean wheel speed target (m/s)')],strict=True):
        style(ax,title)
        for label,a,color in series:
            if key in ('wheel0','wheel1'):
                value=a['wheel'][:,int(key[-1])]
            elif key in ('q','target','actual'):
                value=(a[key][:,0]-a[key][:,2])*.5
            elif key in ('sent','rear'):
                u=a['actual' if key=='rear' else key]
                value=(u[:,1]-u[:,3])*.5
            elif key in ('leg','wheel_tau','wheel_target'):
                value=a[key].mean(1)
            else:
                value=a[key]
            ax.plot(a['ms'],value,color=color,label=label,lw=1.25)
        if key=='roll':
            ax.set_title('Roll (deg) · Euler singularity near 90° pitch',loc='left',fontsize=9)
    axes[0,0].axhline(80,color='grey',ls='--',lw=.7)
    for ax in axes[-1]:
        ax.set_xlabel('ms from first wheel-speed drop')
    fig.suptitle('Down 800   |   two field failures and frozen GPU rollouts',fontsize=18,y=.995)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='upper center',bbox_to_anchor=(.5,.978))
    fig.tight_layout(rect=[0,.01,1,.951])
    fig.savefig(OUT/'sim_vs_real_crash.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(6,4,figsize=(21,16),sharex=True)
    for j,(label,a,_) in enumerate(series[:4]):
        for i in range(6):
            ax=axes[i,j]
            style(ax,label+' · '+AXES[i].upper()+(' (rad)' if i<4 else ' (m/s)'))
            if i<4:
                target,measured=a['target'][:,i],a['q'][:,i]
                tau,effort=a['sent'][:,i],a['actual'][:,i]
            else:
                target,measured=a['wheel_target'][:,i-4],a['wheel'][:,i-4]
                tau=a['wheel_tau'][:,i-4]
                effort=a['wheel_sent'][:,i-4] if j>=2 else None
            ax.plot(a['ms'],target,'--',color='#6194be',lw=1)
            ax.plot(a['ms'],measured,color='#103c75',lw=1.4)
            twin=ax.twinx()
            twin.plot(a['ms'],tau,'--',color='#dc9236',lw=1)
            if effort is not None:
                twin.plot(a['ms'],effort,color='#9f241d',lw=1.2)
            twin.set_ylabel('Nm',color='#9f241d',fontsize=8)
            twin.set_ylim((-42,42) if i<4 else (-4.4,4.4))
            ax.set_ylim((-2.5,2.5) if i<4 else (-8,8))
            if i==5:
                ax.set_xlabel('ms')
    fig.suptitle('Blue: target (dashed) and actual   |   Red: PD request (dashed) and feedback / GPU effort   |   No wheel torque feedback on hardware',y=.992)
    fig.tight_layout(rect=[0,0,1,.975])
    fig.savefig(OUT/'actuator_detail.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['field','sim','extra','contact','report'])
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    OUT=args.output
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.stage=='report':
            compare()
        elif args.stage=='field':
            field()
        elif args.stage=='contact':
            # Diagnostic only: lift the collision envelope to delay/remove the supporting impact.
            simulation('lift40',.0525,offset=.04)
            simulation('lift100',.0525,offset=.10)
            simulation('lift180',.0525,offset=.18)
        elif args.stage=='extra':
            simulation('lag52',.0525,extra=True)
            simulation('lag60',.06,extra=True)
            simulation('lower3',.060,offset=-.003)
        else:
            for radius in (.06,.0525,.05):
                simulation(f'r{radius*1000:g}',radius)
            simulation('lip40',.06,.04)
            simulation('lip60',.06,.06)
