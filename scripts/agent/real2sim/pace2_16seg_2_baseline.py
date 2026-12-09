"""GPU replay of independent fixed-base trials with the complete H7 double loop."""

import argparse
import copy
from pathlib import Path
import re
import time
from unittest.mock import patch

import mujoco
import mujoco_warp as mw
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force
from scripts.agent.real2sim import ordered_leg_constraints as ordered
from scripts.agent.real2sim.fit_pace2_suspended import build_fixed_base_model, mirror, solve_initial_state
from scripts.agent.real2sim.pace2_16seg_common import AXES, OUT, SIGN, controller, load_json, segments, sha, write_json
from scripts.agent.real2sim.pace2_16seg_1_snr_and_delay import harmonic, window


MOTORS = ('lf0','lf00','rf0','rf00')
SPRING_HISTORY = dict(force=[131.52,107.78],stiffness=[1822.,3081.],damping=[1152.97,706.56],bias=[0.,0.])
DT = .0002
CDT = .002


@wp.kernel
def measure_substep(active: wp.array(dtype=wp.int32), pos: wp.array2d(dtype=wp.float32),
                    equality_count: int, qpos: wp.array2d(dtype=wp.float32),
                    knee_q: wp.array(dtype=wp.int32), knee_lower: wp.array(dtype=wp.float32),
                    knee_upper: wp.array(dtype=wp.float32), peak: wp.array(dtype=wp.float32),
                    margin: wp.array(dtype=wp.float32), faults: wp.array(dtype=wp.int32)):
    w=wp.tid()
    if active[w] != 0:
        for i in range(equality_count):
            row=3*i
            err=wp.length(wp.vec3(pos[w,row],pos[w,row+1],pos[w,row+2]))
            peak[w]=wp.max(peak[w],err)
            if not wp.isfinite(err):
                faults[w]+=1
        for i in range(2):
            angle=qpos[w,knee_q[i]]
            margin[w]=wp.min(margin[w],wp.min(angle-knee_lower[i],knee_upper[i]-angle))
            if not wp.isfinite(angle):
                faults[w]+=1


def with_chain(cfg,stage1):
    receipt = stage1['delay_by_scope']['fit_only']
    return dict(cfg,delay_ms=[receipt[a]['pure_delay_ms'] for a in AXES],
                lag_ms=[receipt[a]['first_order_ms'] for a in AXES],gain=[receipt[a]['gain'] for a in AXES])


def baselines(model,stage1,include_open=True):
    v=[model.joint(n).dofadr[0] for n in MOTORS]
    nominal=dict(armature=model.dof_armature[v].tolist(),friction=model.dof_frictionloss[v].tolist(),
                 damping=model.dof_damping[v].tolist(),delay_ms=[0.]*4,lag_ms=[0.]*4,gain=[1.]*4)
    candidates=[dict(nominal,name='nominal_0ms',spring=None),
                dict(nominal,name='refit180_0ms',spring=SPRING_HISTORY),
                with_chain(dict(nominal,name='refit180_stage1delay',spring=SPRING_HISTORY),stage1)]
    if include_open:
        candidates.append(dict(nominal,name='refit180_feedback_open_loop',spring=SPRING_HISTORY,open_loop=True))
    return candidates


def setup(out,logs):
    model=build_fixed_base_model(out)
    mapping=out/'handoff/控制与解码源码/imcalib/config/machine_config.c'
    source=mapping.read_text().split('.rl = {',1)[1]
    sign,zero=[np.array([float(v.strip().rstrip('f')) for v in re.search(r'\.'+key+r'\s*=\s*\{([^}]+)\}',source)[1].split(',') if v.strip()]) for key in ('motor_sign','motor_zero')]
    assert sign.shape==(6,) and np.array_equal(sign[:4],SIGN) and np.array_equal(zero,np.zeros(4))
    for s in logs:
        # Older MirrorPose accepts a different C configuration layout. Reuse its geometry with the checked mapping.
        with patch.object(mirror,'load_mapping',return_value=(sign,zero)):
            s['qpos0'],s['qvel0']=solve_initial_state(model,mapping,s['q_model'][0],s['v_model'][0])
        stamps=s['elapsed_us'].astype(np.int64)
        grid=np.rint(stamps/200).astype(np.int64)
        assert np.all(np.diff(grid)==10),(s['name'],np.unique(np.diff(grid)))
        s['max_clock_rounding_us']=int(abs(stamps-grid*200).max())
        quat=s['quat_wxyz']
        s['gravity']=Rotation.from_quat(quat[:,[1,2,3,0]]).apply([0.,0.,-9.81],inverse=True).astype(np.float32)
    return model


def draw_model(model,configs,nseg,mv):
    n=len(configs)*nseg
    expanded={k:np.tile(getattr(model,k),(n,1)) for k in ('dof_armature','dof_damping','dof_frictionloss')}
    fields=('dof_invweight0','body_invweight0','actuator_acc0')+ (('tendon_invweight0',) if model.ntendon else ())
    derived={k:[] for k in fields}
    ref=copy.copy(model);d=mujoco.MjData(ref)
    caches={}
    for i,c in enumerate(configs):
        sl=slice(i*nseg,(i+1)*nseg)
        for k,v in (('dof_armature',c['armature']),('dof_damping',c['damping']),('dof_frictionloss',c['friction'])):
            expanded[k][sl,mv]=v
        key=tuple(c['armature'])
        if key not in caches:
            ref.dof_armature[mv]=key
            mujoco.mj_setConst(ref,d)
            caches[key]={k:getattr(ref,k).copy() for k in fields}
        for k in fields:
            derived[k].extend([caches[key][k]]*nseg)
    expanded.update(derived)
    gm=mw.put_model(model,batch_sizes={k:n for k in expanded})
    for k,v in expanded.items():
        getattr(gm,k).assign(np.ascontiguousarray(v,dtype=np.float32))
    return gm


def replay(model,logs,configs,substep_checks=False):
    """GPU integration only, real frame counts preserved independently in each world."""
    wp.init()
    begin=time.monotonic();nseg=len(logs);n=nseg*len(configs)
    lengths=np.tile([len(s['t']) for s in logs],len(configs))
    out={key:np.empty((int(lengths.max()),n,size),dtype=np.float32) for key,size in
         dict(q=4,request=4,applied=4,length=2,spring_force=2).items()}
    mq=np.array([model.joint(k).qposadr[0] for k in MOTORS]);mv=np.array([model.joint(k).dofadr[0] for k in MOTORS])
    motors=[model.actuator(k+'_motor').id for k in MOTORS]
    sq,sv,spring_ids = [[getattr(model.joint(k+'_spring2_joint'),field)[0] for k in ('left','right')]
                        for field in ('qposadr','dofadr')] + [[model.actuator(k+'_gas_spring_motor').id for k in ('left','right')]]
    kids=[model.joint(name).id for name in ('lf1','rf1')];kq=model.jnt_qposadr[kids]
    cfg_ids=np.repeat(np.arange(len(configs)),nseg)
    delay=np.array([c['delay_ms'] for c in configs],dtype=np.float32)[cfg_ids]/2.
    lag=np.array([c['lag_ms'] for c in configs],dtype=np.float32)[cfg_ids]
    gains=np.array([c['gain'] for c in configs],dtype=np.float32)[cfg_ids]
    delay_n=np.floor(delay).astype(np.int32);fraction=delay-delay_n.astype(np.float32)
    ring=np.zeros((int(delay_n.max())+2,n,4),dtype=np.float32)
    alpha=-np.expm1(-2./np.maximum(lag,1e-8))
    world=np.arange(n)[:,None]; axes=np.arange(4)[None,:]
    custom=np.array([c['spring'] is not None for c in configs])[cfg_ids]
    opened=np.array([c.get('open_loop',False) for c in configs])[cfg_ids]
    sp={k:np.array([(c['spring'] or SPRING_HISTORY)[k] for c in configs],dtype=np.float32)[cfg_ids] for k in SPRING_HISTORY}
    targets,feedback,gravity={}, {}, {}
    maxlen=int(lengths.max())
    for name,result in (('target_model',targets),('feedback_model',feedback),('gravity',gravity)):
        result['tape']=np.ascontiguousarray(np.stack([s[name][np.minimum(np.arange(maxlen),len(s['t'])-1)]
                                                   for s in logs],axis=1),dtype=np.float32)
    ctrl=np.zeros((n,model.nu),dtype=np.float32)
    knee_margin=np.full(n,np.inf);closure=np.zeros(n);guard=np.zeros(n,int);knee_hits=np.zeros(n,int)
    saturation=np.zeros(n,int);overflow=np.zeros(n,int);bad=np.zeros(n,int)
    with wp.ScopedDevice('cuda:0'):
        gm=draw_model(model,configs,nseg,mv)
        gm.opt.gravity=wp.array(np.tile(gravity['tape'][0],(len(configs),1)),dtype=wp.vec3,device='cuda:0')
        gd=mw.put_data(model,mujoco.MjData(model),nworld=n,nconmax=32,njmax=40)
        gd.qpos.assign(np.asarray([s['qpos0'] for s in logs]*len(configs),np.float32))
        gd.qvel.assign(np.asarray([s['qvel0'] for s in logs]*len(configs),np.float32))
        mw.forward(gm,gd)
        order=ordered.buffers(gm,gd)
        if substep_checks:
            physical_active=wp.ones(n,dtype=wp.int32)
            physical_peak=wp.zeros(n,dtype=wp.float32)
            physical_margin=wp.full(n,np.inf,dtype=wp.float32)
            physical_faults=wp.zeros(n,dtype=wp.int32)
            kp_addr=wp.array(kq,dtype=wp.int32)
            kp_lo,kp_hi=[wp.array(model.jnt_range[kids,col],dtype=wp.float32) for col in (0,1)]
        with wp.ScopedCapture() as cap:
            for _ in range(10):
                mw.step1(gm,gd);ordered.apply(gd,order)
                if substep_checks:
                    wp.launch(measure_substep,dim=n,inputs=[physical_active,gd.efc.pos,model.neq,gd.qpos,
                              kp_addr,kp_lo,kp_hi,physical_peak,physical_margin,physical_faults])
                mw.step2(gm,gd)
        for tick in range(maxlen):
            active=tick<lengths
            q,v=gd.qpos.numpy(),gd.qvel.numpy()
            finite=np.isfinite(q).all(1)&np.isfinite(v).all(1)
            bad+=~finite&active
            joint,aux,request,leg,geom_valid=controller(q[:,mq]*SIGN,v[:,mv]*SIGN,np.tile(targets['tape'][tick],(len(configs),1))*SIGN)
            request*=SIGN
            raw=np.abs(joint+aux).max(1)
            geometry_ok=(geom_valid&(leg>=.14)).all(1)
            guard+=~geometry_ok&active
            margin=np.minimum(q[:,kq]-model.jnt_range[kids,0],model.jnt_range[kids,1]-q[:,kq]).min(1)
            knee_margin=np.minimum(knee_margin,np.where(active,margin,np.inf))
            knee_hits+=(margin<0.)&active
            saturation+=(raw>40.)&active&~opened
            # Capture all equality rows in sorted connect-ID order (three Cartesian rows per connect).
            eq_rows=model.neq*3
            pos=gd.efc.pos.numpy()[:,:eq_rows]
            error=np.linalg.norm(pos.reshape(n,model.neq,3),axis=2).max(1)
            closure=np.maximum(closure,np.where(active,error,0.))
            overflow+=gd.overflow.numpy().reshape(n,-1).any(1)&active
            ring[tick%len(ring)]=request
            if tick==0:
                ring[:]=request
            tap=tick-delay_n
            u=(1-fraction)*ring[tap%len(ring),world,axes]+fraction*ring[(tap-1)%len(ring),world,axes]
            actuator=gains*u if tick==0 else actuator+alpha*(gains*u-actuator)
            applied=np.where(opened[:,None],np.tile(feedback['tape'][tick],(len(configs),1)),actuator)
            applied=np.where((finite&geometry_ok&(raw<=40.))[:,None]|opened[:,None],np.clip(applied,-40,40),0.)
            squeeze=np.maximum(0.,.010-q[:,sq])
            calibrated=np.clip(sp['force']+sp['bias']+sp['stiffness']*(squeeze-.005)-sp['damping']*v[:,sv],0.,600.)
            springs=np.where(custom[:,None],calibrated,gas_spring_force(q[:,sq],v[:,sv]))
            out['q'][tick]=q[:,mq];out['request'][tick]=request;out['applied'][tick]=applied
            out['length'][tick]=leg;out['spring_force'][tick]=springs
            ctrl[:,motors]=applied;ctrl[:,spring_ids]=springs
            if tick+1<maxlen:
                if substep_checks:
                    physical_active.assign((tick+1<lengths).astype(np.int32))
                gd.ctrl.assign(ctrl);gm.opt.gravity.assign(np.tile(gravity['tape'][tick],(len(configs),1)))
                wp.capture_launch(cap.graph)
        if substep_checks:
            closure=np.maximum(closure,physical_peak.numpy())
            knee_margin=np.minimum(knee_margin,physical_margin.numpy())
            bad+=physical_faults.numpy()
    diagnostics=[dict(closure_mm=float(closure[i]*1000),knee_margin_deg=float(np.degrees(knee_margin[i])),
                      guard_ticks=int(guard[i]),knee_limit_ticks=int(knee_hits[i]),saturation_ticks=int(saturation[i]),
                      overflow_ticks=int(overflow[i]),nonfinite_ticks=int(bad[i])) for i in range(n)]
    result=[]
    for i in range(n):
        result.append(({k:v[:lengths[i],i] for k,v in out.items()},diagnostics[i]))
    ticks=int((lengths-1).sum())*10
    print(f'CUDA worlds={n} world_steps={ticks} wall_s={time.monotonic()-begin:.2f}',flush=True)
    return result,ticks


def rmse(a,b):
    return np.sqrt(np.mean((a-b)**2,axis=0)).tolist()


def score(log,trace,diagnostic,motion,config):
    t=log['t'];axis=log['axis_id'];sweep=(t>=5)&(t<25)
    q=trace['q']; real=log['q_model']; drift=lambda a:np.degrees(a[t>=29.5].mean(0)-a[(t>=4.5)&(t<5)].mean(0))
    rows=[]
    for item in motion:
        if not item['driven']:
            continue
        result=dict(freq_hz=item['freq_hz'],status=item['status'],gain=None,phase_deg=None,passed=None)
        if item['status']=='IDENTIFIABLE_MOTION':
            mask,p,e=window(log,*item['freq_hz'])
            a=harmonic(t[mask],p[mask],e[mask],real[mask,axis])[0]
            b=harmonic(t[mask],p[mask],e[mask],q[mask,axis])[0]
            ratio=b/a; g=float(abs(ratio)); phi=float(np.angle(ratio,deg=True))
            result.update(gain=g,phase_deg=phi,passed=bool(.8<=g<=1.2 and abs(phi)<=10.))
        rows.append(result)
    return dict(name=log['name'],config=config['name'],axis=AXES[axis],frames=len(t),
                angle_rmse_deg=rmse(np.degrees(q),np.degrees(real)),
                sweep_rmse_axis_deg=float(rmse(np.degrees(q[sweep,axis]),np.degrees(real[sweep,axis]))),
                measured_angle_pp_deg=float(np.degrees(np.ptp(real[sweep,axis]))),simulated_angle_pp_deg=float(np.degrees(np.ptp(q[sweep,axis]))),
                drift_measured_deg=drift(real).tolist(),drift_simulated_deg=drift(q).tolist(),
                drift_error_deg=abs(drift(q)-drift(real)).tolist(),length_rmse_mm=rmse(trace['length']*1000,log['length_m']*1000),
                request_rmse_nm=None if config.get('open_loop') else rmse(trace['request'],log['request_model']),
                feedback_rmse_nm=rmse(trace['applied'],log['feedback_model']),
                feedback_is_open_loop_input=bool(config.get('open_loop')), bands=rows,**diagnostic)


def save(out,folder,logs,configs,results,stage1):
    directory=out/folder;directory.mkdir(exist_ok=True)
    scored=[]
    for i,config in enumerate(configs):
        for j,log in enumerate(logs):
            data,diagnostic=results[i*len(logs)+j]
            scored.append(score(log,data,diagnostic,stage1['motion'][log['name']],config))
            np.savez_compressed(directory/f"{config['name']}__{log['name']}.npz",**data,t=log['t'])
    return scored


def strictly_valid(row):
    return row['closure_mm']<.01 and row['knee_margin_deg']>=0. and not any(row[k] for k in ('guard_ticks','knee_limit_ticks','saturation_ticks','overflow_ticks','nonfinite_ticks'))


def short_comparison(out,logs,configs,substep_checks=False):
    """Compare mechanical and closed-loop predictions before open-loop state drift dominates."""
    shots=[]
    for log in logs:
        for start in (0.,10.,20.):
            start_i=np.searchsorted(log['t'],start)
            indices=slice(start_i,start_i+76)  # 150 ms of 2 ms steps
            shot={k:(v[indices] if isinstance(v,np.ndarray) and len(v.shape) and len(v)==len(log['t']) else v) for k,v in log.items()}
            shot.update(name=f"{log['name']}_t{start:g}",source=log['name'],start_s=float(shot['t'][0]))
            shots.append(shot)
    model=setup(out,shots)
    configs=[c for c in configs if c['name'] in ('refit180_0ms','refit180_feedback_open_loop')]
    results,ticks=replay(model,shots,configs,substep_checks=substep_checks)
    rows=[]; folder=out/'short-open-traces';folder.mkdir(exist_ok=False)
    for i,config in enumerate(configs):
        for j,shot in enumerate(shots):
            data,diag=results[i*len(shots)+j]
            rows.append(dict(shot=shot['name'],source=shot['source'],start_s=shot['start_s'],config=config['name'],
                             angle_rmse_deg=rmse(np.degrees(data['q']),np.degrees(shot['q_model'])),
                             length_rmse_mm=rmse(data['length']*1000,shot['length_m']*1000),**diag))
            np.savez_compressed(folder/f"{config['name']}__{shot['name']}.npz",**data,t=shot['t'])
    return rows,ticks


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--reuse-full-open-diagnostic',action='store_true')
    parser.add_argument('--substep-checks',action='store_true')
    a=parser.parse_args();out=a.output
    stage1=load_json(out/'stage1_snr_delay.json');assert stage1['passed']
    logs=segments(out);target=out/'stage2_baseline.json'
    if a.reuse_full_open_diagnostic:
        report=load_json(target);assert report['stage1_sha256']==sha(out/'stage1_snr_delay.json')
        assert not report['passed'] and len(report['cases'])==64
        assert all(strictly_valid(r) for r in report['cases'] if not r['feedback_is_open_loop_input'])
        (out/'stage2_full_run_attempt.json').write_bytes(target.read_bytes())
    else:
        model=setup(out,logs);configs=baselines(model,stage1)
        values,ticks=replay(model,logs,configs,substep_checks=a.substep_checks)
        rows=save(out,'baseline-traces',logs,configs,values,stage1)
        report=dict(backend='MuJoCo Warp CUDA',dt_s=DT,control_dt_s=CDT,configs=configs,cases=rows,
                    physics_world_steps=ticks,guard_closure_sample_dt_s=DT if a.substep_checks else CDT,policy_training_updates=0,
                    maximum_clock_rounding_us=max(s['max_clock_rounding_us'] for s in logs),stage1_sha256=sha(out/'stage1_snr_delay.json'))
    rows=report['cases']
    shot_rows,shot_ticks=short_comparison(out,logs,report['configs'],substep_checks=a.substep_checks)
    failed_open=[r['name'] for r in rows if r['feedback_is_open_loop_input'] and not strictly_valid(r)]
    valid=all(map(strictly_valid,shot_rows+[r for r in rows if not r['feedback_is_open_loop_input']]))
    report.update(passed=valid,full_open_loop_failed_trials=failed_open,
                  short_matched_open_closed=shot_rows,short_window_s=.150,
                  comparison_note='Long measured-torque replay is retained as a diverging diagnostic. Safety and closure gates apply to all complete closed-loop comparisons and reinitialized 150 ms open/closed window pairs.',
                  physics_world_steps=report['physics_world_steps']+shot_ticks)
    write_json(target,report)
    if not valid:
        print([r for r in shot_rows if not strictly_valid(r)])
    assert valid


if __name__=='__main__':
    main()
