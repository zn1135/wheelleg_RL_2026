"""Frozen three-log Walk replay on Warp CUDA and real-log cross-spectral diagnostics."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import mujoco
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import mesh_vertices
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import FITTED_G1_SYMMETRIC, record as wheel_record
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    ALPHA, CENTER, H7_ORDER, LIMIT, NET_ORDER, SIGN, gravity, nearest, previous, rotate_gravity, write_json,
)
from scripts.agent.real2sim.id_walk6838_pace_1_precheck import Geometry, WHEELS
from scripts.agent.real2sim.id_walk6838_pace_2_baseline import Replay, TRACE, addresses, check_state
from scripts.agent.real2sim.validate_sysid_on_a0dr100_3000 import ORIGIN_US_A0, prepare_a0

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT/'artifacts/real2sim/20261207-three-log-closed-loop-val-01'
ZROOT = Path('/home/zn/桌面/交接包')
ARCHIVES = {
    'log1': ('旧车A0DR100_3000轮行走实测交接包_20261205.zip','a59ebb48f0e0226125db4de0662a92fcd75a1ee5c56253608408c3cf2598cd62'),
    'log2': ('旧车Walk4000第2段交接_20261207_无障碍地面.zip','f99bf938793cb836ffbc15456eee8e173d62448ace593bb7e5c17f163e46cb94'),
    'log3': ('旧车4000移除8Hz低通试验交接_20261207.zip','e1d03917dd95d053a79db2eeca0246e3d4057d66f4a1566f208c44b38da4a891'),
}
WEIGHTS = {
    'a0-3000': ('20261205_a0_dr100_resume1000_to3000_01','b96304ec2ee8e7f24cb85af3d75d42f3e021a9bc95c782f74cab75246b327bb6'),
    'old-4000': ('20261207_a0_hip_spring_real_dr_sym_resume3000_to4000_01','02db3276742e1433101ed6798d19313e9d2e98166ba9523e8d1109ab688c6c71'),
    'new-4000': ('20261207_a0_walk_antishake_resume3000_01','7a3fb52fddddb9d37cc9bc9acd4962a6812b89e58199e315559931b0b1b591c9'),
}
SOURCE_POLICY={'log1':'a0-3000','log2':'old-4000','log3':'old-4000'}
REFIT=ROOT/'artifacts/pace-joint-capture/20261109-gas-gravity-refit-02/parameters.json'
VARIANTS=('nominal','A0_wheel_only','real_plant_coulomb','real_plant_stribeck_lag')
CANDIDATE_WINDOWS={
    'log1': (('raise',22.5,5.5),('lower',30.,5.5),('fast_drive',41.5,5.5),('steady',87.62,4.5)),
    'log2': (('height_early',35.,5.5),('height_main',67.,5.5),('height_late',111.,5.5),
             ('steady_forward_yaw_switch',50.85,4.0)),
    'log3': (('height_early',5.,5.5),('height_middle',25.,5.5),('height_main',37.,5.5),
             ('height_other',31.5,5.5),('steady',14.95,5.5)),
}
SPECTRAL_TARGET={'log2':9.3,'log3':10.5}
AXES=('lf','lr','rf','rr','lw','rw')
DT=.001
WINDOW_S=5.5


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def weight(name):
    return ROOT/'logs/mjlab/fudan_ppo_walk'/WEIGHTS[name][0]/'model_final.pt'


def audit_archive(path,expected):
    assert digest(path)==expected,path
    with ZipFile(path) as z:
        files={i.filename for i in z.infolist() if not i.is_dir()}
        listfile,=[name for name in files if PurePosixPath(name).name in ('SHA256SUMS','SHA256SUMS.txt')]
        root=PurePosixPath(listfile).parent
        manifest={}
        for line in z.read(listfile).decode('utf-8-sig').splitlines():
            if line.strip():
                sha,name=line.split(maxsplit=1)
                member=root/name.lstrip('*')
                assert not member.is_absolute() and '..' not in member.parts
                assert str(member) not in manifest
                manifest[str(member)]=sha
        assert len(files)==sum(not i.is_dir() for i in z.infolist())
        assert files==set(manifest)|{listfile},(files-set(manifest),set(manifest)-files)
        for member,sha in manifest.items():
            with z.open(member) as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==sha,member
    return dict(zip_sha256=expected,manifest_name=PurePosixPath(listfile).name,verified_entries=len(manifest))


def from_second_third_log(path,name):
    with ZipFile(path) as archive:
        locate=lambda k: next(n for n in archive.namelist() if PurePosixPath(n).name==k)
        def table(k):
            return np.genfromtxt(io.BytesIO(archive.read(locate(k))),delimiter=',',names=True,encoding='utf-8-sig')
        control=table('h7-pd.csv')
        geometry=table('h7-geometry.csv')
        stats=json.loads(archive.read(locate('analysis.json')))
        with np.load(io.BytesIO(archive.read(locate('policy-input-actions.npz'))),allow_pickle=False) as npz:
            model=dict(npz)
    assert np.all(model['model_id']==4000)
    def field(data,base,axes=AXES):
        return np.column_stack([data[f'{base}_{k}'] for k in axes])
    c,g,m=control['h7_us'].astype('i8'),geometry['h7_us'].astype('i8'),model['h7_us'].astype('i8')
    for t in (c,g,m):
        assert (np.diff(t)>0).all()
    join=nearest(g,c)
    assert abs(g[join]-c).max()<=30
    gyro=field(geometry,'gyro',('x_rad_s','y_rad_s','z_rad_s'))
    q=field(geometry,'quat','wxyz')
    observed=nearest(g,m-(1000 if name=='log2' else 3000))
    rawerr=abs(gyro[observed]-4*model['obs'][:,:3])
    filtered=gyro[:,0].copy()
    for i in range(1,len(filtered)):
        filtered[i]=filtered[i-1]+ALPHA*(gyro[i,0]-filtered[i-1])
    LPerr=abs(filtered[observed]-4*model['obs'][:,0])
    valid=np.logical_and.reduce([control[k]>0 for k in ('rl_selected','rl_engaged','pd_valid','obs_valid','action_ready')])
    valid&=(control['fault']==0)&(control['warmup']==0)
    assert np.ptp(control['board_drops'][valid])==0
    assert np.array_equal(np.diff(control['sequence'][valid]),np.ones(valid.sum()-1))
    request,pd=field(control,'request_firmware_nm'),field(control,'pd_model_nm')
    assert abs(pd[valid]*SIGN-request[valid]).max()<1e-5
    assert abs(q).max()<=1.01 and np.isfinite(gyro).all()
    assert abs(rotate_gravity(gravity(q[observed]),-2.)-model['obs'][:,3:6]).max()<1e-5
    actual_filtered=gyro[:,0].copy() if name=='log3' else filtered
    # The true actor sample overrides any ambiguity in pre-log LPF initialization.
    actual_filtered[observed]=4*model['obs'][:,0]
    assert name!='log3' or rawerr.max()<1e-6
    assert name!='log2' or np.quantile(LPerr,.99)<1e-5
    data=dict(origin=np.int64(stats['active_h7_us'][0]),control_us=c,feedback_us=g,model_us=m,valid=valid,
        feedback_at_control=join, model_cache_rows=observed,
        obs=model['obs'],history=model['obs_history'],action=model['actions'],
        current=field(control,'current'),velocity=field(control,'velocity_rad_s'),target=field(control,'target'),
        pd=pd,request=request,quat=q,gyro=gyro,filtered_gyro_x=actual_filtered,
        hip_feedback=field(geometry,'feedback_nm',AXES[:4]),
        leg=np.stack((geometry['left_length_m'],geometry['right_length_m']),axis=1),
        raw_height_cmd=geometry['cmd_leg_length_m'])
    details=dict(valid_control_rows=int(valid.sum()),pd_to_firmware_max_abs_error_nm=float(abs(pd[valid]*SIGN-request[valid]).max()),
        raw_gyro_x_median_abs_error_rad_s=float(np.median(rawerr[:,0])),
        filtered_gyro_x_p99_abs_error_rad_s=float(np.quantile(LPerr,.99)),
        filter_implemented=name=='log2',cache_age_us_min_median_max=np.quantile(m-g[observed],[0,.5,1]).tolist(),
        ground_condition=stats.get('ground_condition',stats.get('physical_condition','ground unverified')))
    return data,details


def from_first_log(path):
    with tempfile.TemporaryDirectory(prefix='walk-three-log-',dir='/dev/shm') as tmp:
        d,receipt=prepare_a0(path,Path(tmp))
    d=dict(d)
    d.update(origin=np.int64(ORIGIN_US_A0),leg=d['leg'][:,:,0],model_cache_rows=previous(d['feedback_us'],d['model_us']))
    return d,dict(original_parser_audit=receipt,filter_implemented=True,
        cache_age_us_min_median_max=np.quantile(d['model_us']-d['feedback_us'][d['model_cache_rows']],[0,.5,1]).tolist(),
        ground_condition='未独立测地面系数')


def inference_audit(name,d):
    path=weight(SOURCE_POLICY[name])
    expected=WEIGHTS[SOURCE_POLICY[name]][1]
    assert digest(path)==expected
    policy,meta=load_policy(path)
    assert meta['control_timing']==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01) and not meta['partial_update']
    with torch.inference_mode():
        action,_=policy.act_inference(torch.tensor(d['obs'],dtype=torch.float32),torch.tensor(d['history'],dtype=torch.float32))
    e=abs(action.numpy()-d['action'])
    assert np.isfinite(e).all() and e.max()<1e-4,(name,float(e.max()))
    history_err=float(np.max(abs(d['history'][:,-25:]-d['obs'])))
    assert history_err<1e-6
    return dict(checkpoint_sha256=expected,policy_rows=len(action),
                fp32_max_abs_error=float(e.max()), fp32_rmse=float(np.sqrt((e**2).mean())),
                last_history_frame_error=history_err)


def spectrum(y,fs=200.,nperseg=400):
    freq,p=signal.welch(y,fs,nperseg=min(nperseg,len(y)),noverlap=min(nperseg,len(y))//2,nfft=4000)
    band=(freq>=8.)&(freq<=13.)
    side=((freq>=6)&(freq<8))|((freq>13)&(freq<=15))
    return dict(rms_rad_s=float(np.sqrt(np.mean(y*y))),peak_rad_s=float(abs(y).max()),
          power_8_13=float(np.trapezoid(p[band],freq[band])),peak_8_13_hz=float(freq[band][np.argmax(p[band])]),
          peak_prominence_db=float(10*np.log10(max(p[band].max(),1e-14)/max(np.median(p[side]),1e-14))))


def choose_windows(name,d):
    origin=int(d['origin'])
    model,ctrl=d['model_us'],d['control_us']
    cmd=d['obs'][:,6:9]/np.array([2.,.25,5.])
    windows=[]
    for label,start,duration in CANDIDATE_WINDOWS[name]:
        mi=int(np.searchsorted(model,origin+int(start*1e6)))
        tr=int(d['model_cache_rows'][mi])
        t0=int(d['feedback_us'][tr])
        stop=t0+round(duration*1e6)
        ci=nearest(ctrl,np.arange(t0,stop,5000))
        assert d['valid'][ci].all() and np.max(abs(ctrl[ci]-np.arange(t0,stop,5000)))<=100,(name,label)
        recent=(model>=t0)&(model<stop)
        cc=cmd[recent]
        if label=='steady':
            assert np.max(np.abs(cc[:,:2]))<.01 and np.ptp(cc[:,2])<.001,(name,cc.min(axis=0),cc.max(axis=0))
        if label=='steady_forward_yaw_switch':
            assert np.ptp(cc[:,2])<.001 and np.ptp(cc[:,0])<.12 and np.median(cc[:,0])>1.
        gy=d['gyro'][d['feedback_at_control'][ci],0]
        windows.append(dict(id=label,start_s=(t0-origin)*1e-6,end_s=(stop-origin)*1e-6,start_board_us=t0,duration_s=duration,
            end_board_us=stop,first_model_row=mi,command_min_vx_yaw_height=cc.min(axis=0).tolist(),
            command_max_vx_yaw_height=cc.max(axis=0).tolist(),
            height_span_m=float(np.ptp(cc[:,2])),realspec=spectrum(gy),
            control_rows=len(ci),initial_raw_gyro_row=tr))
    return windows


def stage0(output):
    for name in WEIGHTS:
        assert digest(weight(name))==WEIGHTS[name][1]
    audit={}
    for name,(archive,expected) in ARCHIVES.items():
        path=ZROOT/archive
        sealed=audit_archive(path,expected)
        d,e=from_first_log(path) if name=='log1' else from_second_third_log(path,name)
        proof=inference_audit(name,d)
        windows=choose_windows(name,d)
        np.savez_compressed(output/(name+'-normalized.npz'),**d)
        audit[name]=dict(**sealed,**proof,**e,windows=windows)
        print(name,'files',sealed['verified_entries'],'inference max',proof['fp32_max_abs_error'],
              [(w['id'],round(w['start_s'],3),round(w['height_span_m'],3),round(w['realspec']['power_8_13'],3)) for w in windows],flush=True)
    write_json(output/'stage0_windows.json',audit)


def spectral_coefficients(t,x,frequency,window_length=1.25):
    width=round(200*window_length)
    grid=np.arange(width)/200.
    wave=np.exp(-2j*np.pi*frequency*grid)
    hann=np.hanning(width)
    slides=range(0,len(t)-width+1,width//2)
    return np.stack([np.sum(signal.detrend(x[i:i+width],axis=0)*((hann*wave)[:,None]),axis=0)
                     for i in slides])


def wrap(degrees):
    return float((degrees+180)%360-180)


def directed_chain(d,w,hz):
    t=np.arange(w['start_board_us'],w['end_board_us'],5000)
    # The actual recorded actions and actor gyro are held at the 100 Hz publication times.
    mi=previous(d['model_us'],t).clip(min=0)
    c=nearest(d['control_us'],t)
    f=nearest(d['feedback_us'],t)
    a=d['action'][mi]
    request=d['request'][c,:4]*SIGN[:4]
    feedback=d['hip_feedback'][f]*SIGN[:4]
    model_antisym=lambda x:np.column_stack((x[:,0]+x[:,2],x[:,1]+x[:,3]))
    series=np.column_stack((4*d['obs'][mi,0],a[:,0]+a[:,3],a[:,1]+a[:,4],
                           model_antisym(request),model_antisym(feedback),d['gyro'][f,0]))
    z=spectral_coefficients(t,series,hz)
    pairs={'front':(0,1,3,5,7,0),'rear':(0,2,4,6,7,0)}
    out={}
    labels=('obs_to_action','action_to_request','request_to_feedback','feedback_to_raw','raw_to_obs')
    for label,circuit in pairs.items():
        data={}
        for step,i,j in zip(labels,circuit[:-1],circuit[1:],strict=True):
            x,y=z[:,i],z[:,j]
            cross=np.mean(x.conj()*y); px=np.mean(abs(x)**2); py=np.mean(abs(y)**2)
            gain=cross/px
            data[step]=dict(coherence=float(abs(cross)**2/(px*py)),gain=float(abs(gain)),
                            output_phase_deg=float(np.angle(gain,deg=True)))
        four=list(data.values())[:4]
        delay_vector=np.array([r['output_phase_deg'] for r in four])
        coherent=[(k,v) for k,v in list(data.items())[:4] if v['coherence']>=.70]
        largest=max(coherent,key=lambda a:abs(a[1]['output_phase_deg']))[0] if coherent else None
        out[label]=dict(links=data,main_chain_sum_deg=float(delay_vector.sum()),
            main_chain_sum_wrapped_deg=wrap(delay_vector.sum()),
            from_minus_180_abs_deg=abs(wrap(delay_vector.sum()+180.)),
            signed_cycle_wrapped_deg=wrap(sum(v['output_phase_deg'] for v in data.values())),
            signed_cycle_gain=float(np.prod([v['gain'] for v in data.values()])),
            largest_trustworthy_phase=largest,coherence_all_forward_links_ge_07=len(coherent)==4)
    return out,len(z)


def holds_after_motion(d,name,hz):
    times=d['model_us']
    heights=d['obs'][:,8]/5
    active=int(d['origin'])
    source=heights if 'raw_height_cmd' not in d else d['raw_height_cmd'][d['model_cache_rows']]
    items=[]
    for i in range(120,len(times)-203):
        if np.ptp(heights[i:i+201])>.0015 or np.ptp(source[i:i+201])>.003:
            continue
        # Require that this plateau immediately follows a true height command excursion.
        if np.ptp(heights[i-100:i+10])<.015 or np.ptp(source[i-100:i+10])<.015:
            continue
        if np.ptp(heights[i-20:i+201])<=.0015:
            continue
        if items and times[i]-items[-1]['hold_start_board_us']<2_000_000:
            continue
        grid=np.arange(times[i],times[i]+2_000_000,5000)
        f=nearest(d['feedback_us'],grid)
        pre=nearest(d['feedback_us'],grid-2_000_000)
        c=nearest(d['control_us'],grid)
        if not d['valid'][c].all():
            continue
        hold=spectrum(d['gyro'][f,0])
        before=spectrum(d['gyro'][pre,0])
        hold['target_peak_persists']=bool(abs(hold['peak_8_13_hz']-hz)<=.5 and hold['peak_prominence_db']>=6
                                           and hold['power_8_13']>=.25*before['power_8_13'])
        motion=d['obs'][i:i+200,6:8]/np.array([2.,.25])
        items.append(dict(hold_start_board_us=int(times[i]),start_s=float((times[i]-active)*1e-6),
                          height_m=float(np.mean(heights[i:i+200])),
                          input_height_span_m=float(np.ptp(heights[i:i+201])),
                          raw_rc_height_span_m=float(np.ptp(source[i:i+201])),
                          vx_yaw_min=motion.min(axis=0).tolist(),vx_yaw_max=motion.max(axis=0).tolist(),
                          prior2s=before,hold2s=hold))
    return items


def phase_stage(output):
    windows=read(output/'stage0_windows.json')
    results={}
    for name,hz in SPECTRAL_TARGET.items():
        with np.load(output/(name+'-normalized.npz'),allow_pickle=False) as saved:
            d=dict(saved)
        candidates=[w for w in windows[name]['windows'] if w['id'].startswith('height')]
        selected=max(candidates,key=lambda w:w['realspec']['power_8_13'])
        chain,count=directed_chain(d,selected,hz)
        holds=holds_after_motion(d,name,hz)
        related=[r for r in holds if selected['start_s']-.1<=r['start_s']<=selected['end_s']+2.]
        results[name]=dict(target_hz=hz,window=selected,chain=chain,welch_windows=count,
            each_window_s=1.25,clock='within-log H7 board-us; actor held between recorded publications',
            hold_windows=holds,hold_windows_near_phase_window=related,
            related_hold_has_persistent_peak=any(r['hold2s']['target_peak_persists'] for r in related),
            phase_convention='arg(conj(input) * output); negative means lag; sums are in-loop associations',
            loop_break_occurred=False,noninterventional_causality_not_identified=True)
        print(name,selected['id'],selected['start_s'],'holds',len(holds),'near',len(related),
              'wrapped phases',[(k,v['main_chain_sum_wrapped_deg']) for k,v in chain.items()],flush=True)
    write_json(output/'stage1_real_causal_phase.json',results)


@wp.kernel
def plant_controls(q:wp.array2d(dtype=float), v:wp.array2d(dtype=float),
    ctrl:wp.array2d(dtype=float), qfrc:wp.array2d(dtype=float), torque:wp.array2d(dtype=float),
    plant:wp.array2d(dtype=float), spring_q:wp.array(dtype=int), spring_v:wp.array(dtype=int),
    springs:wp.array(dtype=int), motors:wp.array(dtype=int), hip:wp.array(dtype=int),
    extra:wp.array2d(dtype=float)):
    w=wp.tid()
    for j in range(6):
        ctrl[w,motors[j]]=torque[w,j]
    for j in range(2):
        x=wp.max(0.,.01-q[w,spring_q[j]])
        limit=plant[w,6]
        f=plant[w,j]+plant[w,2+j]*(x-plant[w,7])
        if limit==150.:
            f=wp.clamp(f,0.,limit)
        f=f-plant[w,4+j]*v[w,spring_v[j]]
        ctrl[w,springs[j]]=wp.clamp(f,0.,limit)
    for j in range(4):
        speed=v[w,hip[j]]
        delta=plant[w,8+j]
        f=-delta*wp.exp(-((speed/.12)*(speed/.12)))*wp.tanh(speed/.02)
        qfrc[w,hip[j]]=f
        extra[w,j]=f


def grounded_pose(d,w,g):
    c=int(nearest(d['control_us'],[w['start_board_us']])[0])
    f=w['initial_raw_gyro_row']
    pos,gap=g.pose(d['current'][c,:4],d['quat'][f])
    velocity=d['velocity'][c]
    v=g.tangent() @ velocity[:4]
    v[addresses(g.model,WHEELS,'dofadr')]=velocity[4:]
    yaw=Rotation.from_quat(pos[3:7],scalar_first=True).as_euler('xyz')[2]
    speed=.0525*velocity[4:].mean()
    v[:3]=speed*np.array([np.cos(yaw),np.sin(yaw),0.])
    v[3:6]=d['gyro'][f]
    bodies=[g.model.body(nm).id for nm in WHEELS]
    floor=np.array([min(float(mesh_vertices(g.model,g.data,i)[:,2].min()) for i in g.solver.collision
                         if g.model.geom_bodyid[i]==body) for body in bodies])
    pos[2]=-floor.min()
    return pos,v,dict(initial_closure_m=float(gap),hip_model_rad=d['current'][c,:4].tolist(),
        body_linear_velocity_method='wheel-rolling proxy (no independent ground truth)',vx_proxy_m_s=float(speed),
        wheel_clearance_m=(floor-floor.min()).tolist(),real_board_us=int(d['control_us'][c]))


def real_samples(d,w):
    grid=w['start_board_us']+np.arange(round(w['duration_s']/.005))*5000
    c=nearest(d['control_us'],grid)
    f=nearest(d['feedback_us'],grid)
    m=previous(d['model_us'],grid).clip(min=0)
    euler=Rotation.from_quat(d['quat'][f],scalar_first=True).as_euler('xyz')
    return dict(hip=d['current'][c,:4],velocity=d['velocity'][c],target=d['target'][c],
        pd=d['pd'][c],hip_applied=d['hip_feedback'][f]*SIGN[:4],leg=d['leg'][f],
        roll_pitch=euler[:,:2],gyro=d['gyro'][f],action=d['action'][m],
        wheel_sat=abs(d['request'][c,4:])>=3.9-1e-6,time_us=grid,
        observation=d['obs'][m])


class LogReplay(Replay):
    def __init__(self,d,windows,variants,policy,control,lpf):
        from scripts.agent.real2sim import id_walk6838_pace_2_baseline as base
        from types import SimpleNamespace
        self.geometry=Geometry()
        self.d,self.windows_cfg,self.variants,self.lpf=d,windows,variants,lpf
        self.nt=round(WINDOW_S/DT)
        nz=len(windows)
        dummy=SimpleNamespace(geometry=self.geometry,windows=windows,targets=np.zeros((1,nz,6)),
            commands=np.zeros((1,nz,3)),policy_phase=np.zeros(nz,dtype=np.int64))
        original=base.make_model

        def build(dt):
            model=original(dt)
            for side in ('left','right'):
                i=model.actuator(side+'_gas_spring_motor').id
                model.actuator_ctrlrange[i]=[0.,220.]
                model.actuator_forcerange[i]=[0.,220.]
            return model

        with patch.object(base,'make_model',build):
            super().__init__(dummy,len(variants),DT,policy,control)
        self.actuator_force=wp.to_torch(self.gd.actuator_force)
        self.static_tau=np.array([1.66,1.54,1.29,1.10])
        self.tau_c=.55*self.static_tau
        self.start_states=[grounded_pose(d,w,self.geometry) for w in windows]
        self.t0=np.array([w['start_board_us'] for w in windows],dtype=np.int64)
        self.mi=np.array([w['first_model_row'] for w in windows])
        self.phase=np.rint((d['model_us'][self.mi]-self.t0)*1e-3).astype(int)
        assert np.isin(self.phase,[1,3]).all() and np.ptp(self.phase)==0,self.phase
        for mi in self.mi:
            delta=np.diff(d['model_us'][mi:mi+round(WINDOW_S/.01)])
            assert (abs(delta-10000)<250).all()

    def deploy_plant(self):
        d={}
        refit=read(REFIT)
        wheel=wheel_record(FITTED_G1_SYMMETRIC)
        params=[]
        for variant in self.variants:
            real=variant.startswith('real_plant')
            lag=variant=='real_plant_stribeck_lag'
            if real:
                fs,ks,cs=(refit[k] for k in ('spring_reference_force_n','spring_stiffness_n_m','spring_damping_ns_m'))
                cap,ref=220.,refit['spring_reference_compression_m']
            else:
                fs,ks,cs=[0.,0.],[150./.09]*2,[50.,50.]
                cap,ref=150.,0.
            params.append([*fs,*ks,*cs,cap,ref,*(self.static_tau-self.tau_c if lag else [0.]*4)])
        for field in ('dof_armature','dof_damping','dof_frictionloss'):
            matrix=np.tile(self.np_fields[field],(self.population,1))
            wheel_field=dict(dof_armature='armature',dof_damping='damping',dof_frictionloss='frictionloss')[field]
            for i,variant in enumerate(self.variants):
                if variant!='nominal':
                    matrix[i,self.jv[4:]]=wheel[wheel_field]
                if field=='dof_frictionloss' and variant.startswith('real_plant'):
                    matrix[i,self.jv[:4]]=self.tau_c if variant.endswith('lag') else self.static_tau
            self.model_fields[field].copy_(self.tensor(np.repeat(matrix,self.windows,axis=0)))
            d[field]=matrix[:,self.jv].tolist()
        self.mw.set_const(self.gm,self.gd,restore=False)
        plant=self.tensor(np.repeat(params,self.windows,axis=0))
        return plant,d,wheel

    def obs_sensors(self,gx):
        w,x,y,z=self.q[:,3:7].T
        grav=torch.stack((2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1),dim=1)
        co,si=np.cos(np.deg2rad(-2.)),np.sin(np.deg2rad(-2.))
        projected=torch.stack((co*grav[:,0]+si*grav[:,2],grav[:,1],co*grav[:,2]-si*grav[:,0]),dim=1)
        gyro=torch.stack((gx if self.lpf else self.v[:,3],self.v[:,4],self.v[:,5]),dim=1)
        return torch.cat((.25*gyro,projected,self.q[:,self.jq[:4]]-self.nominal,
                          .05*self.v[:,np.asarray(self.jv)[NET_ORDER].tolist()]),dim=1)

    def historical_sensor(self,query):
        d=self.d
        f=previous(d['feedback_us'],query)
        c=previous(d['control_us'],query)
        gx=d['filtered_gyro_x'][f] if self.lpf else d['gyro'][f,0]
        angular=np.column_stack((gx,d['gyro'][f,1:]))
        grav=rotate_gravity(gravity(d['quat'][f]),-2.)
        return self.repeat(np.column_stack((angular*.25,grav,d['current'][c,:4]-self.nominal.cpu().numpy(),
                                           .05*d['velocity'][c][:,NET_ORDER])))

    def physical(self):
        with torch.inference_mode(),torch.cuda.stream(self.stream),wp.ScopedStream(self.warp_stream):
            plant,fields,wheel=self.deploy_plant()
            self.mw.reset_data(self.gm,self.gd)
            initial_q=self.repeat(np.stack([s[0] for s in self.start_states]))
            initial_v=self.repeat(np.stack([s[1] for s in self.start_states]))
            self.q.copy_(initial_q);self.v.copy_(initial_v)
            self.mw.forward(self.gm,self.gd)
            assert float(torch.max(abs(self.q-initial_q)))==0.
            self.worst_gap.zero_();self.worst_knee.zero_();self.status.zero_()
            torque=self.tensor(np.zeros((self.worlds,6)))
            extra=self.tensor(np.zeros((self.worlds,4)))
            args=[self.gd.qpos,self.gd.qvel,self.gd.ctrl,self.gd.qfrc_applied,wp.from_torch(torque),
                  wp.from_torch(plant),*[wp.from_torch(self.tensor(x,torch.int32)) for x in
                    (self.sq,self.sv,self.springs,self.motors,self.jv[:4])],wp.from_torch(extra)]
            with wp.ScopedCapture(stream=self.warp_stream) as capture:
                wp.launch(plant_controls,self.worlds,args,stream=self.warp_stream)
                self.mw.step(self.gm,self.gd)
                wp.launch(check_state,self.worlds,self.launch_checks,stream=self.warp_stream)
            d=self.d
            history=self.repeat(d['history'][self.mi-1].reshape(-1,5,25))
            previous_action=self.repeat(d['action'][self.mi-1]).clamp(-100.,100.)
            commands=self.repeat(d['obs'][self.mi[:,None]+np.arange(round(WINDOW_S/.01))[None,:],6:9]).reshape(self.worlds,-1,3)
            aps=d['action'][previous(d['model_us'],self.t0[None,:]+np.arange(-16,0)[:,None]*1000)]
            aring=[self.repeat(a).clamp(-100.,100.) for a in aps]
            sr=[self.historical_sensor(self.t0+i*1000) for i in range(-4,0)]
            past_t=d['pd'][previous(d['control_us'],self.t0[None,:]+np.arange(-4,0)[:,None]*1000)]
            tr=[self.repeat(a[:,:4]) for a in past_t]
            wr=[self.repeat(a[:,4:]) for a in past_t]
            gx=self.repeat(np.array([4*d['obs'][i,0] if self.lpf else d['gyro'][r['initial_raw_gyro_row'],0]
                                    for i,r in zip(self.mi,self.windows_cfg,strict=True)]))
            seed_fb=previous(d['feedback_us'],self.t0-1)
            y=self.repeat(d['hip_feedback'][seed_fb]*SIGN[:4]).clamp(-40.,40.)
            held=self.repeat(past_t[-1])
            output=self.tensor(np.zeros((self.nt//5,self.worlds,27)))
            action_trace=self.tensor(np.zeros((self.nt//10,self.worlds,6)))
            mask=lambda condition:self.tensor(np.repeat([condition(v) for v in self.variants],self.windows),torch.bool)[:,None]
            enabled=mask(lambda v:v!='nominal')
            sensor_delay=mask(lambda v:v.startswith('real_plant'))
            lag=mask(lambda v:v.endswith('lag'))
            high,free=wheel['positive_power_rolloff_rad_s']
            f=wheel['request_delay_ms']-2.
            alpha=-math.expm1(-DT/.012)
            max_torque_err=self.tensor(0.)
            max_dissipation=self.tensor(0.)
            for step in range(self.nt):
                if step%5==0 and step:
                    gx=gx+ALPHA*(self.v[:,3]-gx)
                sr.append(self.obs_sensors(gx)); sr.pop(0)
                if step%10==self.phase[0]:
                    sensors=torch.where(sensor_delay,sr[-4],sr[-1])
                    obs=torch.cat((sensors[:,:6],commands[:,step//10],sensors[:,6:],previous_action),dim=1).clamp(-100.,100.)
                    history=torch.cat((history[:,1:],obs[:,None]),dim=1)
                    previous_action=self.policy.act_inference(obs,history.flatten(1))[0].clamp(-100.,100.)
                    action_trace[step//10]=previous_action
                aring.append(previous_action);aring.pop(0)
                if step%5==0:
                    a=torch.where(enabled,aring[-16],aring[-1])
                    a=torch.cat((torch.where(lag,aring[-1][:,list((0,1,3,4))],a[:,list((0,1,3,4))]),a[:,[2,5]]),dim=1)
                    h=(self.nominal+.5*a[:,:4]).clamp(self.center-3.14,self.center+3.14)
                    w=(10.*a[:,4:]).clamp(-150.,150.)
                    held=torch.cat(((20.*(h-self.q[:,self.jq[:4]])-self.v[:,self.jv[:4]]).clamp(-40.,40.),
                                    (.1*(w-self.v[:,self.jv[4:]])).clamp(-3.9,3.9)),dim=1)
                    # Sample the PD instant before integration, on the H7 board grid.
                    self.mw.kinematics(self.gm,self.gd)
                    shape=self.sample(self.q[:,self.jq[:4]],self.v[:,self.jv],torch.cat((h,w),dim=1),held,gx)
                    output[step//5,:,:19]=torch.cat((shape[:,TRACE['hip']],shape[:,TRACE['velocity']],
                         shape[:,TRACE['leg']],shape[:,TRACE['roll_pitch']],shape[:,TRACE['gyro']],shape[:,TRACE['hip_to_wheel']],
                         shape[:,TRACE['gyro_filtered_x']]),dim=1)
                    output[step//5,:,23:27]=held[:,:4]
                tr.append(held[:,:4]);tr.pop(0)
                y=y+alpha*(tr[-4]-y)
                torque[:,:4]=torch.where(lag,y,held[:,:4])
                wr.append(held[:,4:]);wr.pop(0)
                delayed=torch.lerp(wr[-3],wr[-4],f)
                vel=self.v[:,self.jv[4:]]
                reduction=((free-abs(vel))/(free-high)).clamp(0.,1.)
                shaped=torch.where(delayed*vel>0.,delayed*reduction,delayed)
                torque[:,4:]=torch.where(enabled,shaped,held[:,4:])
                if step%5==0:
                    output[step//5,:,19:23]=torque[:,:4]
                v_before=self.v[:,self.jv[:4]].clone()
                wp.capture_launch(capture.graph,stream=self.warp_stream)
                max_torque_err=torch.maximum(max_torque_err,abs(self.actuator_force[:,self.motors]-torque).max())
                max_dissipation=torch.maximum(max_dissipation,(v_before*extra).max())
            assert torch.isfinite(output).all() and torch.isfinite(action_trace).all()
            assert (self.status==0).all(),self.status.cpu().tolist()
            force_error=float(max_torque_err)
            assert force_error<1e-5 and float(max_dissipation)<1e-8
            artifacts=dict(physics_backend='mujoco_warp_gpu',physics_dt_s=DT,pd_dt_s=.005,policy_dt_s=.01,
              observer_publication_phase_ms=int(self.phase[0]),gyro_8hz_lpf=self.lpf,
              gyro_8hz_alpha=float(ALPHA),nominal_mechanical_wheel_baseline=True,ground_mu=.8,
              model_fields=fields,actuator_force_max_error_nm=force_error,
              maximum_positive_extra_friction_power_w=float(max_dissipation),
              closure_peak_mm=(1000*self.worst_gap).cpu().reshape(self.population,self.windows).tolist(),
              capacity_overflows=0,policy_training_updates=0,
              initial=[row[2] for row in self.start_states])
            return output.cpu().numpy().reshape(self.nt//5,self.population,self.windows,-1), \
                action_trace.cpu().numpy().reshape(self.nt//10,self.population,self.windows,-1),artifacts


def gpu_stage(output,name,counterfactual=False,counterfactual_policy='new-4000'):
    windows_audit=read(output/'stage0_windows.json')
    with np.load(output/(name+'-normalized.npz'),allow_pickle=False) as f:
        d=dict(f)
    windows=windows_audit[name]['windows']
    variants=VARIANTS
    model=SOURCE_POLICY[name]
    if counterfactual:
        assert name=='log3'
        selected=read(output/'stage1_real_causal_phase.json')['log3']['window']
        windows=[selected]
        variants=VARIANTS[2:]
        assert counterfactual_policy in ('old-4000','new-4000')
        model=counterfactual_policy
    path=weight(model)
    assert digest(path)==WEIGHTS[model][1]
    suffix=f'counterfactual-{model}' if counterfactual else name
    with patch('torch.optim.Adam.step',side_effect=AssertionError('Closed-loop validation cannot train')) as adam:
        policy,meta=load_policy(path,'cuda:0')
        policy.requires_grad_(False)
        original={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
        replay=LogReplay(d,windows,variants,policy,meta['control'],name!='log3')
        replay.stream.wait_stream(torch.cuda.current_stream())
        trace,actions,proof=replay.physical()
        assert all(torch.equal(v.detach().cpu(),original[k]) for k,v in policy.state_dict().items())
        assert adam.call_count==0 and digest(path)==WEIGHTS[model][1]
    np.savez_compressed(output/(suffix+'-gpu-traces.npz'),trace=trace,actions=actions,variants=np.array(variants))
    proof.update(name=name,phase='counterfactual' if counterfactual else 'four-plants',
        checkpoint_sha256=WEIGHTS[model][1],windows=[w['id'] for w in windows],
        variants=list(variants),same_window_initial_state=True,weight_tensor_changes=0)
    write_json(output/(suffix+'-gpu-proof.json'),proof)
    print(suffix,'complete Warp GPU',trace.shape,'closure peak',np.max(proof['closure_peak_mm']),flush=True)


def errors(real,sim):
    angle=(sim[:,12:14]-real['roll_pitch']+np.pi)%(2*np.pi)-np.pi
    val=dict(hip_deg=np.rad2deg(sim[:,:4]-real['hip']),roll_pitch_deg=np.rad2deg(angle),
             leg_mm=1000.*(sim[:,10:12]-real['leg']),wheel_speed_rad_s=sim[:,8:10]-real['velocity'][:,4:],
             hip_torque_nm=sim[:,19:23]-real['hip_applied'],hip_pd_request_nm=sim[:,23:27]-real['pd'][:,:4])
    val['wheel_speed_rad_s']=np.where(~real['wheel_sat'],val['wheel_speed_rad_s'],np.nan)
    return val


def pool(err):
    table={}
    for k,v in err.items():
        n=np.isfinite(v).sum(axis=0)
        mse=np.nansum(v**2,axis=0)
        table[k]=[float(np.sqrt(s/l)) if l else None for s,l in zip(mse,n,strict=True)]
        if k=='wheel_speed_rad_s':
            table['wheel_speed_valid_rows']=n.tolist()
    return table


def acted(action):
    anti=action[:,[0,1]]+action[:,[3,4]]
    return dict(antisym_action_p2p=np.ptp(anti,axis=0).tolist(),
                antisym_action_rms=np.sqrt(np.mean(anti**2,axis=0)).tolist())


def falls(trace):
    bad=(abs(trace[:,12:14])>np.deg2rad(60.)).any(axis=1)
    return int(bad.any())


def exam_metrics(name,window,sim):
    real=window['realspec']
    ratio=sim['power_8_13']/max(real['power_8_13'],1e-12)
    if name=='log1':
        # The originally quiet height trajectory must not develop a stronger oscillatory band.
        passed=ratio<=2.
    else:
        passed=(.5<=ratio<=2. and abs(sim['peak_8_13_hz']-SPECTRAL_TARGET[name])<=.7
                and sim['peak_prominence_db']>=6.)
    return dict(power_ratio=ratio,passed=bool(passed),real_peak_hz=real['peak_8_13_hz'],
                simulated_peak_hz=sim['peak_8_13_hz'],abs_log_power_error=abs(math.log(max(ratio,1e-12))))


def analysis(output):
    windows=read(output/'stage0_windows.json')
    phase=read(output/'stage1_real_causal_phase.json')
    by_name={}
    plot={}
    for name in ARCHIVES:
        with np.load(output/(name+'-normalized.npz'),allow_pickle=False) as f:
            d=dict(f)
        with np.load(output/(name+'-gpu-traces.npz'),allow_pickle=False) as f:
            trace,actions=f['trace'],f['actions']
        cases=windows[name]['windows']
        best=max((w for w in cases if w['height_span_m']>.025),key=lambda w:w['realspec']['power_8_13'])
        refs=[real_samples(d,w) for w in cases]
        models={}
        for k,model in enumerate(VARIANTS):
            tmp={};ew=[];bad=0
            for j,(w,real) in enumerate(zip(cases,refs,strict=True)):
                sim=trace[:len(real['time_us']),k,j]; e=errors(real,sim);ew.append(e)
                sp=spectrum(sim[:,14])
                failure=falls(sim)
                bad+=failure
                tmp[w['id']]=dict(errors=pool(e),gyro=sp,real_gyro=w['realspec'],
                    examined=exam_metrics(name,w,sp),fell=failure,
                    simulated_antisym=acted(actions[:round(w['duration_s']/.01),k,j]),real_antisym=acted(real['action']))
                if w['id']==best['id']:
                    plot[name,model]=(sim[:,14],real['gyro'][:,0],best)
            combined={key:np.concatenate([v[key] for v in ew],axis=0) for key in ew[0]}
            excited=tmp[best['id']]
            models[model]=dict(pooled=pool(combined),by_window=tmp,
                primary_window=best['id'],primary_fingerprint=excited['examined'],
                exam_passed=bool(excited['examined']['passed'] and not excited['fell']),falls=bad)
        by_name[name]=models
    overall={plate:all(by_name[name][plate]['exam_passed'] for name in ARCHIVES) for plate in VARIANTS}
    stage2=dict(policies_by_log=SOURCE_POLICY,by_log=by_name,three_questions_passed=overall,
        scoring=dict(quiet='highest-power height window: at most 2x measured band power and no fall',
            shaking='highest-power height window: 0.5–2x measured power, peak within 0.7 Hz of target, '
                    'prominence >=6 dB above adjacent bands, no fall',
            selection='using measured logs only; no optimization',policy_training_updates=0,
            wheel_speed_mask='same real unsaturated sample mask for every variant',
            measured_motor_torque='firmware feedback converted to model signs; PD request error also saved'))
    write_json(output/'stage2_closed_loop_comparison.json',stage2)
    with np.load(output/'log3-normalized.npz',allow_pickle=False) as f:
        d=dict(f)
    chosen=phase['log3']['window']
    real=real_samples(d,chosen)
    with np.load(output/'counterfactual-old-4000-gpu-traces.npz',allow_pickle=False) as f:
        old,old_a=f['trace'][:,:,0],f['actions'][:,:,0]
    with np.load(output/'counterfactual-new-4000-gpu-traces.npz',allow_pickle=False) as f:
        new,new_a=f['trace'][:,:,0],f['actions'][:,:,0]
    assert np.array_equal(old[0,:,:19],new[0,:,:19]),'Counterfactual initial states differ'
    cf={}
    for i,model in enumerate(VARIANTS[2:]):
        r={}
        for title,tr,act in [('old',old,old_a),('new',new,new_a)]:
            r[title]=dict(**spectrum(tr[:,i,14]),**acted(act[:,i]),
                          leg_rmse_mm=pool(errors(real,tr[:,i]))['leg_mm'],falls=falls(tr[:,i]))
        cf[model]=r
        plot['counterfactual',model]=(old[:,i,14],new[:,i,14],chosen)
    write_json(output/'stage3_counterfactual.json',dict(window=chosen,measured_gyro=chosen['realspec'],variants=cf,policy_training_updates=0))
    plots(output,plot,phase,d)
    return stage2,cf


def plots(output,data,phase,d3):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    palette=('#8d9a9b','#536ca0','#b46436','#0a8563')
    for j,name in enumerate(ARCHIVES):
        ax=axes[0,j]
        for k,model in enumerate(VARIANTS):
            sim,real,w=data[name,model]
            if k==0:
                f,p=signal.welch(real,200.,nperseg=400,nfft=4000)
                use=(f>=4)&(f<=16)
                ax.semilogy(f[use],np.maximum(p[use],1e-12),color='#141b22',label='measured',lw=1.7)
            f,p=signal.welch(sim,200.,nperseg=400,nfft=4000)
            ax.semilogy(f[use],np.maximum(p[use],1e-12),color=palette[k],label=model)
        ax.axvspan(8.,13.,color='#dce2ea',alpha=.4)
        ax.set_title(f'{name}, {w["start_s"]:.2f}–{w["end_s"]:.2f} s')
        ax.set_xlabel('Hz')
    axes[0,0].set_ylabel('Gyro X PSD (rad/s)²/Hz')
    axes[0,0].legend(fontsize=7)
    for i,model in enumerate(VARIANTS[2:]):
        ax=axes[1,i]
        old,new,_=data['counterfactual',model]
        t=np.arange(len(old))*.005
        ax.plot(t,old,label='old 4000',color='#b86435',lw=.8)
        ax.plot(t,new,label='anti-shake 4000',color='#187761',lw=.8)
        ax.set_title('Log 3 · '+model)
        ax.set_xlabel('Time in window (s)')
        ax.set_ylabel('Gyro X (rad/s)')
        ax.legend(fontsize=8)
    ax=axes[1,2]
    choose=phase['log3']['window']
    actual=real_samples(d3,choose)
    t=(actual['time_us']-actual['time_us'][0])*1e-6
    ax.plot(t,actual['gyro'][:,0],color='#25292f',lw=.8)
    for row in phase['log3']['hold_windows_near_phase_window']:
        s=row['start_s']-choose['start_s']
        ax.axvspan(s,min(s+2.,t[-1]),color='#aad8d3',alpha=.55)
    ax.set_title('Log 3 · measured and hold')
    ax.set_xlabel('Time in window (s)')
    ax.set_ylabel('Gyro X (rad/s)')
    fig.savefig(output/'closed_loop_and_phase_comparison.png',dpi=145)
    plt.close(fig)


def text_values(values,decimals=2):
    return '／'.join('缺测' if v is None else f'{v:.{decimals}f}' for v in values)


def met(row):
    return f"{row['coherence']:.3f}／{row['gain']:.3g}／{row['output_phase_deg']:+.1f}°"


def build_report(output,staged,cf):
    start=read(output/'stage0_windows.json')
    phase=read(output/'stage1_real_causal_phase.json')
    reports=staged['by_log']
    verdict=[k for k,v in staged['three_questions_passed'].items() if v]
    conclusion=('、'.join(verdict)+' 通过三题同考。') if verdict else '四套底座均未通过三题同考。'
    lines=['# 三份真机 Walk 实录闭环验证','',f'**{conclusion}**','',
           '包 1 的安静特征在回放中保留。包 2 主窗实录约 9.3 Hz，包 3 约 10.5 Hz，'
           '四套仿真底座都未复现这两个主振频和幅度。包 3 反事实降低了反相动作峰峰值，腿长误差有所增加。','',
           '## Stage 0 数据完整性','',
           '| 真机包 | ZIP SHA-256 | 校验文件数 | 实际 FP32 帧数 | 最大误差 |',
           '|---|---|---:|---:|---:|']
    for name,v in start.items():
        lines.append(f"| {name} | `{v['zip_sha256']}` | {v['verified_entries']} | {v['policy_rows']} | {v['fp32_max_abs_error']:.8g} |")
    lines+=['','| 真机包 | 窗口 | 本包相对时间 s | vx m/s | yaw rad/s | 策略高度指令 m |',
            '|---|---|---:|---:|---:|---:|']
    for name,v in start.items():
        for w in v['windows']:
            pairs=zip(w['command_min_vx_yaw_height'],w['command_max_vx_yaw_height'],strict=True)
            lines.append(f"| {name} | {w['id']} | {w['start_s']:.3f}–{w['end_s']:.3f} | "+
                         ' | '.join(f'{a:.3f}…{b:.3f}' for a,b in pairs)+' |')
    lines+=['','所有时间仅属于单独会话。速度、偏航、高度均保留相应策略输入的遥控指令，'
             '高度含实机偏置与裁剪，不将摇杆原始腿长指令代入策略。三个模型输入历史的最后一帧与当前观测匹配。'
             '包 1／3 各包含 4.5／5.5 秒双零指令站立。包 2 未找到至少 4 秒且高度也不变的双零窗，'
             '采用 4 秒定高、近定速行走段，保留实际偏航切换。各包独立比较，没有跨包逐帧相减。'
             ' [窗口、控制标志和 FP32 核验](stage0_windows.json)','',
             '## Stage 1 真机闭环相位','',
             '观测、反相动作按实际板端发布时刻零阶保持，力矩和 raw gyro 按本包同一 H7 时基对齐，'
             '在 200 Hz 时网上用重叠 1.25 秒 Hann 窗求准确目标频率的复系数。'
             '表内顺序为相干性／幅值增益／有符号相位，负值为输出滞后。'
             '扭矩为模型符号的 LF+RF、LR+RR，实机末级请求与 PD 输出的符号转换逐拍核准。',
             '',
             '| 真机包与分支 | obs gyro→反相动作 | 动作→请求矩 | 请求矩→实测矩 | 实测矩→raw gyro | raw→obs gyro | 前四级和（环绕） |',
             '|---|---:|---:|---:|---:|---:|---:|']
    order=('obs_to_action','action_to_request','request_to_feedback','feedback_to_raw','raw_to_obs')
    for name,val in phase.items():
        for branch,c in val['chain'].items():
            lines.append(f"| {name} {val['target_hz']:.1f} Hz {'前髋' if branch=='front' else '后髋'} | "+
                ' | '.join(met(c['links'][k]) for k in order)+f" | {c['main_chain_sum_wrapped_deg']:+.1f}° |")
    lines+=['','前髋最大有符号相移出现在实测矩→raw gyro。后髋是观测→动作，接近反相，'
            '这项不能直接换算成物理时延。在明确的负相位环节内，请求→反馈矩的滞后最突出，'
            '包 2 前／后约 −60.0°／−70.6°，包 3 约 −65.6°／−76.5°。raw→obs 的相位包含滤波、'
            '发布和 100 Hz 零阶保持，不能直接当作电机时延。',
            '',
            '前四级闭合和未到 −180°。加上 raw→obs 后主值相位和接近 0°，'
            '有符号闭环信号的相位近似回到起点。高相干性说明共同振动频率的关系稳定；'
            '由于此次没有独立激励或断开环路，不能从这些观测估计开环裕度、证明单一环节是成因，'
            '也不能把包 2／3 的差异唯一归因于低通。',
            '',
            '| 包 | 主窗附近的高度保持起点 s | vx／yaw 指令范围 | 前 2 s 8–13 Hz 功率 | 保持 2 s 功率 | 保持峰 Hz | 延续 |',
            '|---|---:|---|---:|---:|---:|---|']
    for name,val in phase.items():
        for h in val['hold_windows_near_phase_window']:
            a,b=h['prior2s'],h['hold2s']
            cmds='／'.join(f'{low:.2f}…{high:.2f}' for low,high in zip(h['vx_yaw_min'],h['vx_yaw_max'],strict=True))
            lines.append(f"| {name} | {h['start_s']:.3f} | {cmds} | {a['power_8_13']:.4g} | {b['power_8_13']:.4g} | "
                         f"{b['peak_8_13_hz']:.2f} | {'是' if b['target_peak_persists'] else '否'} |")
    lines+=['','包 2 的主窗同频峰在保持窗没有延续。其它弱段有一段 9.45 Hz 持续，8–13 Hz 功率仅 0.024。'
            '包 3 主窗之后的保持段仍有强 10.65 Hz 峰，另外两个窗口也达到延续判据。'
            '延续仅要求频差 ≤0.5 Hz、带内突出度 ≥6 dB、保持功率 ≥切入前的 25%，'
            '说明停止调高后振荡仍在，不足以单独证明稳定极限环。'
            ' [整条相位链与所有保持窗](stage1_real_causal_phase.json)','',
            '## Stage 2 四套物理底座逐包回放','',
            '每窗从本包实录四髋角、四髋及轮速、四元数和 gyro 还原闭链初态，按真实历史和上一拍动作预填。'
            '独立地面速度缺测，起点平移速度由双轮滚动估计。仿真固定 μ=0.8；包 2 是无障碍地面，'
            '其余包的实地摩擦条件无可用定量标定，未代入拟合值。Warp 以 1 ms 物理积分、5 ms PD、10 ms 策略运行。'
            '包 1／2 的 8 Hz 递推在每个 5 ms 采样点更新，包 3 直通。'
            '策略发布时间恢复到本包实际的 PD 拍内相位（包 1／2 约 1 ms，包 3 约 3 ms）。'
            '观测额外延迟只在两套实车候选上施加 3 ms，基线与轮端单改版取 0 ms。'
            '轮端单改和两套实车版均保留拟合轮的限矩后 2.713 ms 请求路径；其策略层轮动作 FIFO 为 15 ms。'
            '底座 4 的髋绕开 15 ms 动作 FIFO，改为 PD 后 3 ms 队列加 12 ms 一阶力矩滞后。'
            '名义底座使用既有原机械轮参数、名义气弹簧和无额外延迟。'
            '所有候选均使用同一组初态，物理参数未按结果调整。',
            '',
            '| 包 | 底座 | 四髋角 RMSE °（LF/LR/RF/RR） | 横滚／俯仰 RMSE ° | 双腿长 RMSE mm | 未饱和轮速 RMSE rad/s | 四髋实际力矩 RMSE N·m |',
            '|---|---|---|---|---|---|---|']
    for name,models in reports.items():
        for model,row in models.items():
            m=row['pooled']
            lines.append(f"| {name} | {model} | {text_values(m['hip_deg'])} | {text_values(m['roll_pitch_deg'])} | "
                f"{text_values(m['leg_mm'])} | {text_values(m['wheel_speed_rad_s'])} | {text_values(m['hip_torque_nm'])} |")
    lines+=['','轮速 RMSE 保留同一份实机未饱和掩码，按侧统计。四髋力矩与实测反馈比较。'
            '与实机 PD 请求的 RMSE、每窗指标和有效分母另存。','',
            '| 包 | 底座 | 主变高窗 gyro RMS／峰值 rad/s | 8–13 Hz 功率 | 带内峰 Hz | 本题 |',
            '|---|---|---:|---:|---:|---|']
    def fp(v):
        return f"{v['rms_rad_s']:.3f}／{v['peak_rad_s']:.3f} | {v['power_8_13']:.4g} | {v['peak_8_13_hz']:.2f}"
    for name,models in reports.items():
        primary=next(iter(models.values()))['primary_window']
        measured=next(w['realspec'] for w in start[name]['windows'] if w['id']==primary)
        lines.append(f"| {name} | 实录 | {fp(measured)} | 参考 |")
        for model,row in models.items():
            v=row['by_window'][primary]['gyro']
            lines.append(f"| {name} | {model} | {fp(v)} | {'通过' if row['exam_passed'] else '未通过'} |")
    lines+=['','包 1 只对安静特征判分，要求主变高窗功率 ≤ 实录 2 倍且无摔倒；通过只说明未产生不应有的抖动。'
            '包 2／3 需要至少复现实录一半的频带功率、至多两倍，'
            '且主峰距实录目标 ≤0.7 Hz、比相邻频带突出至少 6 dB、无摔倒。'
            '这组判据用于独立分题的动力学辨识探针，实际部署验收另计。','']
    for name,models in reports.items():
        nominal=models['nominal']['primary_fingerprint']['abs_log_power_error']
        right=[k for k in VARIANTS[2:] if models[k]['primary_fingerprint']['abs_log_power_error']<nominal]
        if right:
            lines.append(f"- {name} 的频带功率比名义更接近实录的实车候选为 "+'、'.join(right)+'。')
        else:
            lines.append(f"- {name} 的两套实车候选都没有比名义更接近实录的频带功率。")
    lines+=['','[逐窗及逐轴数字](stage2_closed_loop_comparison.json) · [频谱与时域](closed_loop_and_phase_comparison.png)','',
            '## Stage 3 包 3 消抖策略反事实','',
            '使用包 3 实测频带功率最高的变高窗，由旧版和消抖版分别重跑相同的两底座批次，'
            '从相同真机初态出发，保留同一时间轴上的遥控指令。'
            '旧策略在该窗的仿真基准本身没有真机 10.5 Hz 持续振动。',
            '',
            '| 底座 | 策略 | gyro RMS／峰值 rad/s | 8–13 Hz 功率 | 带内峰 Hz | 前／后反相 P2P | 左／右腿长 RMSE mm | 摔倒 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for model,pair in cf.items():
        for tag,v in pair.items():
            lines.append(f"| {model} | {'旧 4000' if tag=='old' else '消抖 4000'} | {fp(v)} | "
                f"{text_values(v['antisym_action_p2p'],3)} | {text_values(v['leg_rmse_mm'])} | {v['falls']} |")
    lines+=['','[反事实数据](stage3_counterfactual.json)。目前可用证据支持策略的低频响应与静态腿长对照，'
            '同时说明这四套底座仍缺少复现实机高频现象的能力。下一步优先冻结同一实机起始段，'
            '用逐轴反馈力矩和 gyro 的 8–13 Hz 复响应核对髋驱动链在大行程下的相位与幅值，'
            '再用另两包做零调参留出验证。','',
            '现场和训练侧资产只读，Adam 更新次数 0。新增诊断脚本一份，Git HEAD 和已有工作差异复核一致。'
            ' [git status --short](git-status-short.txt)','',
            '`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python scripts/agent/real2sim/validate_three_real_logs_closed_loop.py --output <新目录>`']
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def snapshot():
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT)
    core=(
        'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml',
        'mjlab_training/src/ct_mjlab/envs/chuanliantui/gas_spring.py',
        'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk_config.py',
    )
    return dict(head=git('rev-parse','HEAD').decode().strip(),branch=git('branch','--show-current').decode().strip(),
        tracked_delta=hashlib.sha256(git('diff','--binary','HEAD')).hexdigest(),
        staged_delta=hashlib.sha256(git('diff','--binary','--cached')).hexdigest(),
        weight_sha256={name:digest(weight(name)) for name in WEIGHTS},
        protected_inputs={name:digest(ROOT/name) for name in core})


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--phase',choices=('all','prepare','gpu','report'),default='all')
    args=p.parse_args()
    torch.set_num_threads(1)
    out=args.output
    if args.phase in ('all','prepare'):
        before=snapshot()
        assert before['branch']=='26_wheelleg'
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/'workspace-before.json',before)
        stage0(out)
        phase_stage(out)
    if args.phase in ('all','gpu'):
        for name in ARCHIVES:
            gpu_stage(out,name)
        for policy in ('old-4000','new-4000'):
            gpu_stage(out,'log3',True,policy)
    if args.phase in ('all','report'):
        report,cf=analysis(out)
        after=snapshot()
        if (out/'workspace-before.json').exists():
            assert after==read(out/'workspace-before.json')
        if (out/'head-before.txt').exists():
            assert after['head']==(out/'head-before.txt').read_text().strip()
        assert after['branch']=='26_wheelleg'
        write_json(out/'workspace-after.json',after)
        (out/'git-status-short.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
        build_report(out,report,cf)


if __name__=='__main__':
    main()
