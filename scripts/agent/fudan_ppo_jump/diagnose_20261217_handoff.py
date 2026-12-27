"""Read-only December 17 handoff checks and frozen Warp rollouts. Run from repo root.

PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \
    -m scripts.agent.fudan_ppo_jump.diagnose_20261217_handoff all
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

OUT = Path('artifacts/fudan_ppo_jump/20261217-real40nm-jump-step-diag')
NAME = '20261217_旧车40Nm跳跃与上台_训练交接'
ZIP = Path.home() / '桌面/交接包' / (NAME + '.zip')
ZIP_SHA = 'a2b598b9ed599f97c702611ddfa08cd60633ae0bec4793a986821870ba67e8de'
RAW = OUT / 'raw_handoff' / NAME
PLOTS = OUT / 'plots'
PROFILES = {0: 'walk', 1: 'jump', 3: 'step'}
EXPORTS = dict(walk='20261211_walk_lowh_wheeldr_model4400_v3',
               jump='20261209-sysid-peak-additive-5500', step='20261216_sysid4400_1p5mps_v19_model3300_v3')
ONNX = dict(walk='c7dfbdec68647809912eba8198de5dd5adde977acf8de9a29e4e6229540e5c4b',
            jump='8d861d51b6f5fb6a8c277f9f546dcd92295422192d8b2858888285f8315efa16',
            step='5a56c2165261f402975e38782d03a4b8b2143b57eb9e0d22db14522ecf6291eb')
PT = dict(walk=Path('logs/mjlab/fudan_ppo_walk/20261210_walk_lowh_wheeldr_resume4000_to5000_01/model_4400.pt'),
          jump=Path('logs/mjlab/fudan_ppo_jump/20261209_sysid_peak_additive_resume4500_to5500_01/model_final.pt'),
          step=Path('logs/mjlab/fudan_ppo_step/20261216-173314_sysid4400_1p5_v19_1000_l40/model_3300.pt'))
PT5500 = PT['jump'].with_name('model_5500.pt')
GROUPS = {'重点收腿': ['N11','N05','N03'], '直行对照': ['N01','N02','N04','N07','N12'],
          '转向对照': ['N06','N08','N09','N10','D01','D06'], '边界': ['N13'], '仅实测': ['M02','M03']}
JUMPS = sum(GROUPS.values(), [])
KEY = GROUPS['重点收腿']
CANDIDATES = ['S01','S03','S12']
STEPS = CANDIDATES + ['S10']
HIPS = ('LF','LB','RF','RB')
AXES = (*HIPS,'LW','RW')
ORDER = [0,1,3,4,2,5]  # model joint channels to physical motor columns
SIGNS = np.array([1.,1.,-1.,-1.,1.,-1.])
RADIUS = .0525
SEED = 20261217
VERIFY = OUT/'stage1_verify.json'
REAL = OUT/'stage2_real_diag.json'
SIM = OUT/'stage3_sim2real.json'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, data):
    def convert(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v.item()
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=convert)+'\n')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(name, key='id'):
    with (RAW/name).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if key is None:
        return rows
    assert len(set(r[key] for r in rows)) == len(rows)
    return {r[key]:r for r in rows}


def tools(name):
    spec = importlib.util.spec_from_file_location(name, RAW/'tools'/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unpack(*,extract=False):
    assert sha(ZIP) == ZIP_SHA
    with ZipFile(ZIP) as z:
        assert z.testzip() is None
        paths = [Path(i) for i in z.namelist()]
        assert len(paths) == len(set(paths))
        for path in paths:
            assert path.parts[0] == NAME and '..' not in path.parts
            target = RAW.parent/path
            if not target.exists() and extract:
                z.extract(str(path), RAW.parent)
            assert target.read_bytes() == z.read(str(path)), path
        assert {p.relative_to(RAW.parent) for p in RAW.rglob('*') if p.is_file()} == set(paths)
    return len(paths)


def identities():
    import torch
    models = {}
    for k, name in PROFILES.items():
        src = RAW/'models'/name
        repo = Path('exports')/('fudan_ppo_'+name)/EXPORTS[name]
        interface = read(repo/'interface.json')
        assert read(src/'interface.json') == interface
        assert sha(src/'policy.onnx') == sha(repo/'policy.onnx') == interface['onnx_sha256'] == ONNX[name]
        assert sha(PT[name]) == interface['checkpoint_sha256']
        ck = torch.load(PT[name], map_location='cpu', weights_only=False)
        assert not ck['partial_update'] and ck['iterations'] == {0:4400,1:5500,3:3300}[k]
        models[name] = dict(profile=k, iterations=ck['iterations'], pt=str(PT[name]), pt_sha256=sha(PT[name]),
                            interface_pt_sha256=interface['checkpoint_sha256'], onnx_sha256=ONNX[name],
                            archive_onnx_sha256=sha(src/'policy.onnx'), repo_onnx_sha256=sha(repo/'policy.onnx'),
                            export_dir=str(repo), interface_equal=True, passed=True)
        if k == 1:
            assert ck['jump_recipe'] == interface['jump_recipe'] == 'fudan-jump-wheel-peak-additive-v6'
            alias = torch.load(PT5500, map_location='cpu', weights_only=False)
            a,b = ck['model_state_dict'],alias['model_state_dict']
            assert a.keys() == b.keys() and all(torch.equal(v,b[key]) for key,v in a.items())
            assert all(ck[key] == alias[key] for key in ('jump_recipe','jump_config','iterations','control_timing'))
            models[name]['numbered_file'] = dict(path=str(PT5500), sha256=sha(PT5500),
                file_sha_matches_interface=sha(PT5500)==sha(PT[name]), identical_model_tensors=len(a),
                recipe=ck['jump_recipe'], parameters_equal=True)
    return models


def span(mask):
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1,2)
    return int((cuts[:,1]-cuts[:,0]).max(initial=0))


def confirmations(us, force):
    # Strategy decisions fall on the intermediate PD tick. Use absolute microseconds.
    times = us[1::2]
    mean = force[1::2].mean(1)
    def confirm(mask, duration, after):
        for a,b in np.flatnonzero(np.diff(np.r_[False, mask & (times>after), False].astype(int))).reshape(-1,2):
            j = times.searchsorted(times[a]+duration)
            if j < b:
                return int(j*2+1)
    air = confirm(mean<35, 30000, -1)
    land = confirm(mean>35, 50000, us[air]) if air is not None else None
    return air,land


def legs(t, mm, air, land):
    vals = tools('leg_metrics').calc(t,*mm.T,air,land)
    idx = (t>=air-.01) & (t<=land-50+.01)
    ext = np.where(t<=air+10,mm.mean(1),-np.inf).argmax()
    before = mm[np.argmin(abs(t-land+50))]
    both = mm[idx].max(1)
    return dict(vals, extension_mm=mm[ext].mean(), ext_t_ms=t[ext], L_min_mm=mm[idx,0].min(),
                R_min_mm=mm[idx,1].min(), preland_L_mm=before[0], preland_R_mm=before[1],
                preland_avg_mm=before.mean(), both180_ms=5*(both<=180).sum(),
                longest170_ms=5*span(both<=170), longest160_ms=5*span(both<=160),
                air_ms=air, land_ms=land, tuck_from_air_ms=vals['tuck_ms']-air,
                air_to_land_ms=land-air, initial_avg_mm=mm[0].mean(), initial_lr_mm=mm[0])


def real_legs(z, row):
    t = (z['pd_ns']-z['start_ns'])*1.e-6
    a,b = confirmations(z['pd_ns']//1000,z['force_est_N'])
    air,land = float(row['air_ms']),float(row['land_ms'])
    assert abs(t[a]-air)<.05 and abs(t[b]-land)<.05
    return legs(t,z['leg_m']*1000,air,land)


def verify():
    import onnxruntime as ort
    files = unpack(extract=True)
    models = identities()
    for script, args in [('replay',['--onnx']),('leg_metrics',[])]:
        result = subprocess.run([sys.executable,'-B',str(RAW/'tools'/(script+'.py')),*args],
                                check=True, capture_output=True, text=True)
        (OUT/(script+'.log')).write_text(result.stdout)
        print(result.stdout.strip(),flush=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    nets = {k:ort.InferenceSession((RAW/'models'/n/'policy.onnx').read_bytes(),opts,providers=['CPUExecutionProvider'])
            for k,n in PROFILES.items()}
    replay = tools('replay')
    checks, tuck, index = table('checks.csv'), table('tuck.csv'), table('index.csv')
    selected = table('选段清单.csv','编号')
    assert set(index) == set(checks) == set(selected) == set(JUMPS + STEPS) and set(tuck)==set(JUMPS)
    rows = {}
    for key,entry in index.items():
        p = RAW/entry['relative_path']
        assert entry['relative_path']==selected[key]['目录']
        check = replay.process(p,nets,False)
        ref = checks[key]
        assert check.keys()==ref.keys() and check['id']==key
        delta = {}
        for k,v in check.items():
            if k=='id' or v=='':
                assert v==ref[k]
                continue
            delta[k] = float(v)-float(ref[k])
            assert abs(delta[k]) <= (1e-5 if k=='max_error' else 1e-10), (key,k,delta[k])
        assert check['can_rejected']==0 and check['submitted']==check['pd']
        with np.load(p/'trial.npz', allow_pickle=False) as z:
            assert tuple(z['motor_order'])==AXES
            assert np.array_equal(z['context_ns'][z['context_is_core']],z['pd_ns'])
            ok = z['feedback_nm_valid']
            assert np.array_equal(ok,np.isfinite(z['feedback_nm'])) and not ok[:,4:].any()
            assert np.isnan(z['feedback_nm'][:,4:]).all()
            if key in ('M02','M03'):
                assert not z['profile_available'] and not {'actions','obs','obs_history'}.intersection(z.files)
                assert check['max_error']==check['history_err']=='' and not check['policies']
                check['max_error']=check['history_err']=check['sensor_same']=None
            else:
                assert z['profile_available'] and check['policies']>0
                assert check['history_err']==0. and check['max_error']<1e-5
            rows[key] = dict(replay_passed=True, replay=check, checks_csv_delta=delta)
            if key in tuck:
                values = real_legs(z,tuck[key])
                diff = {k:float(v)-float(tuck[key][k]) for k,v in values.items() if k in tuck[key]}
                assert all(abs(v)<=.1+1e-6 for v in diff.values()), (key,diff)
                assert all(diff[k]==0 for k in ('longest180_ms','both180_ms','both170_ms','both160_ms'))
                rows[key].update(tuck_csv_delta=diff,leg_metrics=values,leg_passed=True)
    results = [r['replay'] for r in rows.values()]
    counts = {k:sum(r[k] for r in results) for k in ('pd','submitted','policies','can_rejected')}
    assert [counts['pd'],counts['policies'],len(rows),sum(bool(r['policies']) for r in results)] == [4764,2232,21,19]
    assert unpack()==files
    dump(VERIFY,dict(zip_path=ZIP,zip_sha256=sha(ZIP),zip_matches=True,raw_files_equal_to_zip=files,
         models=models,passed=True,episodes=21,policy_episodes=19,legs_checked=17,**counts,
         max_onnx_error=max(r['max_error'] or 0 for r in results),max_history_error=0.,
         max_tuck_delta_mm=max(abs(v) for r in rows.values() for k,v in r.get('tuck_csv_delta',{}).items() if k.endswith('_mm')),
         max_checks_delta=max(abs(v) for r in rows.values() for v in r['checks_csv_delta'].values()),
         runs=['replay.py --onnx','leg_metrics.py'],python=sys.executable,trials=rows))

def percentile(x, p=50):
    return float(np.percentile(x,p)) if len(x) else None


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=float)))) if len(x) else None


def delay_fit(t, x, y, valid):
    # Positive lag means that feedback follows the already limited PD request.
    # Keep complete within-phase pairs, including missed/duplicated sensor frames as seen by PD.
    scores = []
    if len(t)<8:
        return None
    for j in range(min(11,len(t)-7)):
        src = np.arange(len(t)-j)[valid[j:]]
        if len(src)<max(8,len(t)//2):
            continue
        a,b = x[src].astype(float),y[src+j].astype(float)
        da,db = a-a.mean(),b-b.mean()
        den = np.linalg.norm(da)*np.linalg.norm(db)
        if den<1e-10:
            continue
        scores.append(dict(lag_ms=int(j*5), measured_ms=np.median(t[src+j]-t[src]), pairs=len(src),
                           corr=da@db/den, rmse_nm=rms(a-b)))
    if not scores:
        return None
    best = max(scores,key=lambda item:item['corr'])
    return dict(**best,rmse_at_zero_nm=scores[0]['rmse_nm'],corr_at_zero=scores[0]['corr'],
                at_upper_bound=best['lag_ms']==50, curve=[s['corr'] for s in scores])


def torque(t,req,fb,ok):
    x,y,mask = req[:,:4],fb[:,:4],ok[:,:4]
    assert len(t) and np.isfinite(x).all() and np.isfinite(y[mask]).all()
    sat = np.abs(x)>=39.999
    def summary(a,b,c):
        return dict(request_peak_nm=np.max(abs(a)), request_rms_nm=rms(a), feedback_peak_nm=np.max(abs(b)) if b.size else None,
                    feedback_rms_nm=rms(b), feedback_valid_n=b.size, sat_pct=100*c.mean(), sat_n=int(c.sum()))
    motors = {}
    for j,k in enumerate(HIPS):
        col = sat[:,j]
        motors[k] = dict(**summary(x[:,j],y[mask[:,j],j],col),sat_ms=5*int(col.sum()),longest_ms=5*span(col),
                         lag=delay_fit(t,x[:,j],y[:,j],mask[:,j]))
    any_hip = sat.any(1)
    return dict(**summary(x,y[mask],sat), n_pd=len(t), any_hip_pct=100*any_hip.mean(),
                any_hip_ms=int(any_hip.sum()*5),longest_any_hip_ms=5*span(any_hip),
                wheel_request_sat_pct=np.mean(np.abs(req[:,4:])>=3.8999)*100, hips=motors)


def peak(t, vals, phases=None):
    j = int(np.argmax(abs(vals)))
    return dict(deg=abs(vals[j]),signed_deg=vals[j],at_ms=t[j],
                phase=next((k for k,m in (phases or {}).items() if m[j]),None))


def dynamics(t,angles,req,fb,valid,intervals):
    assert np.all(np.stack(list(intervals.values())).sum(0)==1)
    phases = {}
    for k,m in intervals.items():
        if not m.any():
            phases[k] = None
            continue
        phases[k] = dict(begin_ms=t[m][0], last_ms=t[m][-1], roll=peak(t[m],angles[m,0]), pitch=peak(t[m],angles[m,1]),
                         torque=torque(t[m],req[m],fb[m],valid[m]))
    return dict(roll=peak(t,angles[:,0],intervals),pitch=peak(t,angles[:,1],intervals),phases=phases,
                torque=torque(t,req,fb,valid))


def jump_intervals(t,air,land):
    left = t>=air-.01
    right = t>=land-50-.01
    return dict(push=~left,tuck=left&~right,landing=right)


def recovery(t,ang,wheels,vx,yaw,lo,hi):
    # Nominal half-open bins with 0.1 ms jitter allowance, exclusively in Walk.
    m = (t>=lo-.1)&(t<hi-.1)
    if not m.any():
        return None
    speed = wheels[m].mean(1)*RADIUS
    return dict(pd=int(m.sum()),coverage_ms=5*int(m.sum()),full=bool(m.sum()>=(hi-lo)//5),
                roll=peak(t[m],ang[m,0]),pitch=peak(t[m],ang[m,1]),median_deg=np.median(ang[m],axis=0),
                rms_deg=np.sqrt(np.mean(ang[m]**2,axis=0)),wheel_median_rad_s=np.median(wheels[m],axis=0),
                wheel_rms_rad_s=np.sqrt(np.mean(wheels[m]**2,axis=0)),wheel_proxy_median_mps=np.median(speed),
                wheel_proxy_abs_p95_mps=percentile(abs(speed),95),vx_max_abs=np.max(abs(vx[m])),
                yaw_max_abs=None if yaw is None else np.max(abs(yaw[m])))


def raw_angles(g):
    # Invert the logged body-frame gravity mapping. Validate against all 19 packet histories.
    s,c = np.sin(np.deg2rad(2)),np.cos(np.deg2rad(2))
    x,y,z = g.T
    raw_x,raw_z = c*x+s*z,-s*x+c*z
    return np.rad2deg(np.column_stack([np.arctan2(y,-raw_z),np.arcsin(np.clip(raw_x,-1.,1.))]))


def real_array(key):
    p = RAW/table('index.csv')[key]['relative_path']
    with np.load(p/'trial.npz',allow_pickle=False) as pack:
        return {k:pack[k] for k in pack.files}


def timing(z):
    core = z['context_is_core']
    t = (z['pd_ns']-z['start_ns'])*1e-6
    assert ((z['context_ns']>=z['start_ns'])&(z['context_ns']<z['walk_ns'])==core).all()
    assert np.all(z['context_profile'][~core]==0) and np.all(z['context_profile'][core]==z['profile'])
    pre = ((z['context_ns']-z['start_ns'])>=-100100000)&(z['context_ns']<z['start_ns'])
    post = (z['context_ns']>=z['walk_ns'])&~core
    v = z['context_velocity'][:,4:]
    yaw = z.get('context_yaw')
    r = dict(pre100_avg_leg_mm=z['context_leg_m'][pre].mean()*1000,
             pre100_wheel_median_rad_s=np.median(v[pre],axis=0),
             pre100_wheel_proxy_mps=RADIUS*np.median(v[pre].mean(1)),
             pre100_vx_median=np.median(z['context_vx'][pre]),pre100_yaw_median=None if yaw is None else np.median(yaw[pre]),
             peak_vx_cmd=np.max(abs(z['context_vx'][core])),peak_yaw_cmd=None if yaw is None else abs(yaw[core]).max(),
             core_ms=float(z['walk_ns']-z['start_ns'])*1e-6,imu_age_max_ms=z['imu_age_ms'].max(),
             imu_age_max_at_ms=t[z['imu_age_ms'].argmax()],n_pd=len(t),policy_available=bool(z['profile_available']))
    for label,lo,hi in [('walk_first',0,500),('walk_recovery',500,1000),('walk_late',1200,1500)]:
        r[label] = recovery((z['context_ns'][post]-z['walk_ns'])*1.e-6,z['context_roll_pitch_deg'][post],
                            v[post],z['context_vx'][post],None if yaw is None else yaw[post],lo,hi)
    if z['profile_available']:
        ids = np.flatnonzero(np.r_[True,np.diff(z['pd_to_policy'])!=0])
        req = z['request_ns']
        diff = (z['pd_ns'][ids]-req)*1.e-6
        ix = z['context_ns'].searchsorted(req)
        assert np.array_equal(z['context_ns'][ix],req)
        err = abs(raw_angles(z['obs'][:,3:6])-z['context_roll_pitch_deg'][ix])
        assert err.max()<.01
        age = (z['pd_ns'][:,None]-z['feedback_ns'][:,:4])*1.e-6
        hist = z['obs_history'][0].reshape(5,-1)
        after_i = np.flatnonzero(z['context_policy_profile']!=0)[-1]+1
        r.update(pre_walk_height_m=z['context_obs'][after_i-len(ids)-1,8]/5,
                 geometry_at_trigger_m=z['context_geometry_m'][core][0],trigger_history_height_m=hist[:,8]/5,
                 walk_return_history_height_m=z['context_obs_history'][after_i].reshape(5,-1)[:,8]/5,
                 request_to_first_pd_ms_p05_p50_p95=np.percentile(diff,[5,50,95]),
                 feedback_age_ms_median=np.median(age,axis=0),feedback_age_ms_max=age.max(axis=0),
                 repeat_feedback_per_axis=np.sum(np.diff(z['feedback_ns'][:,:4],axis=0)==0,axis=0),
                 repeated_imu_ms_at=t[1:][np.diff(z['context_sensor_ms'][core])==0],
                 raw_angle_inverse_max_error_deg=err.max(axis=0))
    return r


def step_record(key,z,t,events):
    cap = [row for row in tools('replay').lines(RAW/table('index.csv')[key]['relative_path']/'capture.csv.gz')
           if int(z['start_ns']) <= int(row['now_ns']) < int(z['walk_ns'])]
    assert np.array_equal(z['pd_ns'],[int(r['now_ns']) for r in cap])
    def col(name):
        return np.array([float(row[name]) for row in cap])
    phase = col('step_phase')
    support = col('step_support_ticks').astype(int)
    assert int(support.max())==int(events['最高连续承重拍']) and not col('step_completed').any()
    marks = {}
    for label,cn in [('selection','首次选择秒'),('forward','前进秒'),('reach13','达到1点3秒'),('edge','碰沿估计秒'),
                     ('unload','卸载估计秒'),('reload','重新承重估计秒'),('zero','最后归零秒'),
                     ('lever','右拨杆离开上档秒'),('walk','后续首次采用Walk秒')]:
        marks[label] = round(float(events[cn])*1000-float(events['首次采用Step秒'])*1000,4) if events[cn] else None
    for j,k in enumerate(('edge','unload','reload'),1):
        inds = np.flatnonzero(phase==j)
        if marks[k] is None:
            assert not len(inds)
        else:
            assert abs(t[inds[0]]-marks[k])<.11
    assert abs(marks['walk']-(z['walk_ns']-z['start_ns'])*1e-6)<.11
    assert abs(marks['lever']-t[np.flatnonzero(col('rc_s2')!=1)[0]])<.11
    assert (key=='S10') == (marks['reload'] is None)
    edge,unload,load = marks['edge'],marks['unload'],marks['reload']
    v = z['velocity'][:,4:].mean(1)*RADIUS
    a = z['roll_pitch_deg'][:,1]
    cmd = z['context_vx'][z['context_is_core']]
    assert np.isclose(cmd.max(),1.5)
    app = (t>=edge-100-.1)&(t<edge-.1)
    last_zero = np.flatnonzero((cmd==0)&np.r_[False,cmd[:-1]!=0])[-1]
    marks['adopted_zero'] = t[last_zero]
    phases = dict(approach=t<edge-.1,edge=(t>=edge-.1)&(t<unload-.1),
                  unloaded=(t>=unload-.1)&(t<(load if load else np.inf)-.1),
                  loaded=t>=(load if load else np.inf)-.1)
    points = {k:dict(pitch_deg=a[np.argmin(abs(t-at))],vx_cmd=cmd[np.argmin(abs(t-at))],
                     proxy_mps=v[np.argmin(abs(t-at))]) for k,at in marks.items() if at is not None and 0<=at<marks['walk']}
    near = (t>=marks['walk']-50-.1)
    return dict(candidate=key in CANDIDATES,platform_verified=False,completed=False,manual=True,
                event_ms=marks, at_event=points,streak_max=int(support.max()),shortfall_to_30=int(30-support.max()),
                counter_resets=int(np.sum((support[1:]==0)&(support[:-1]>0)&(phase[1:]==3))),
                peak_count_at_ms=t[support.argmax()] if support.max() else None,
                phase3_pre_lever_last_ticks=support[np.where(phase==3)[0][-1]] if load else None,
                reload_to_walk_ms=marks['walk']-load if load else None, reload_to_lever_ms=marks['lever']-load if load else None,
                edge_to_walk_ms=marks['walk']-edge,adopted_zero_to_walk_ms=marks['walk']-t[last_zero],
                edge100_cmd_mps=np.median(cmd[app]), edge100_yaw_rad_s=np.median(col('model_yaw')[app]),
                edge100_wheel_rad_s=np.median(z['velocity'][app,4:],axis=0),edge100_wheel_proxy_mps=np.median(v[app]),
                edge100_proxy_p05_p95=np.percentile(v[app],[5,95]),rise_est_peak_m=col('step_rise_est_m').max(),
                last50_proxy_mps=np.median(v[near]),last50_pitch_slope_deg_s=np.polyfit(t[near]*.001,a[near],1)[0],
                pitch_last_deg=a[-1],edge_to_walk_pitch_peak=peak(t[t>=edge-.1],a[t>=edge-.1]),
                timeline_reference=events),phases


def features(r):
    tor = r['torque']
    d = dict(sat_pct=tor['sat_pct'],any_hip_pct=tor['any_hip_pct'],any_hip_ms=tor['any_hip_ms'],
             request_peak_nm=tor['request_peak_nm'],feedback_peak_nm=tor['feedback_peak_nm'],
             roll_peak=r['roll']['deg'],pitch_peak=r['pitch']['deg'],
             lag_ms=[tor['hips'][k]['lag']['lag_ms'] for k in HIPS],
             rmse_nm=[tor['hips'][k]['lag']['rmse_nm'] for k in HIPS],
             raw_rmse_nm=[tor['hips'][k]['lag']['rmse_at_zero_nm'] for k in HIPS])
    if 'leg' in r:
        d.update({k:v for k,v in r['leg'].items() if k not in ('initial_lr_mm','lag_ms')})
        d['lr_min_lag_ms'] = r['leg']['lag_ms']
        for k in ('push','tuck','landing'):
            d[k+'_sat_pct']=r['phases'][k]['torque']['sat_pct']
    if r.get('walk_first'):
        d.update(walk500_pitch=r['walk_first']['pitch']['deg'],walk500_roll=r['walk_first']['roll']['deg'])
    if r.get('walk_recovery'):
        d.update(walk_later_pitch=r['walk_recovery']['pitch']['deg'],walk_later_roll=r['walk_recovery']['roll']['deg'])
    for k in ('pre100_wheel_proxy_mps','pre100_avg_leg_mm','edge100_wheel_proxy_mps','edge100_cmd_mps',
              'streak_max','edge_to_walk_ms','last50_proxy_mps','pitch_last_deg','gate_threshold','edge_to_walk_pitch_deg'):
        if k in r and r[k] is not None:
            d[k] = r[k]
    return d


def summary(rows):
    if not rows:
        return dict(n=0)
    items = [features(r) for r in rows]
    keys = [k for k in items[0] if all(k in item for item in items)]
    q = {k:np.percentile([item[k] for item in items],[25,50,75],axis=0) for k in keys}
    return dict(n=len(rows),median={k:v[1] for k,v in q.items()},p25={k:v[0] for k,v in q.items()},
                p75={k:v[2] for k,v in q.items()},
                sat_pooled_pct=100*sum(r['torque']['sat_n'] for r in rows)/sum(4*r['torque']['n_pd'] for r in rows))


def bias_comparison():
    src = table('偏斜组仅统计.csv',None)
    ref = table('tuck.csv')
    def group(rows):
        def values(k):
            return np.array([float(r[k]) for r in rows])
        return dict(n=len(rows), median={k:np.median(values(k)) for k in
                    ('roll_before','roll_trigger','both_mm','gap_mm','lag_ms','longest180_ms','both170_ms','roll_peak','pitch_peak')},
                    mean_signed_left_minus_right_mm=(values('L_mm')-values('R_mm')).mean(),
                    min_max_roll_before=[min(values('roll_before')),max(values('roll_before'))],
                    any170=int((values('both170_ms')>0).sum()))
    negative = [r for r in src if float(r['roll_before'])<-2.8]
    assert len(src)==13 and len(negative)==12
    return dict(excluded_from_main=True,all13=group(src),negative_baseline12=group(negative),
                same_session4=group([r for r in negative if r['source']=='e6cc57f7']),
                other_session8=group([r for r in negative if r['source']=='9d621e0c']),
                same_session_N13_trials=group([ref[f'N{n:02}'] for n in range(1,14)]),
                zero_yaw_N9=group([ref[i] for i in JUMPS if i.startswith('N') and float(ref[i]['yaw_max'])==0]),
                trigger_only_exception=[r for r in src if r not in negative])


def real_diagnosis():
    assert read(VERIFY)['passed']
    tuck = table('tuck.csv')
    events = table('上台时序.csv')
    index = table('index.csv')
    result = {}
    for key in JUMPS + STEPS:
        z = real_array(key)
        t = (z['pd_ns']-z['start_ns'])*1.e-6
        rec = timing(z)
        rec.update(session=index[key]['session'],release=index[key]['release'],
                   id=key,roll_pre=index[key]['roll_pre'] or None,roll_post=index[key]['roll_post'] or None)
        if key in JUMPS:
            leg = real_legs(z,tuck[key])
            rec.update(leg=leg,group=next(k for k,v in GROUPS.items() if key in v),
                       land_to_walk_ms=rec['core_ms']-leg['land_ms'])
            phases = jump_intervals(t,leg['air_ms'],leg['land_ms'])
        else:
            step,phases = step_record(key,z,t,events[key])
            rec.update(**step,edge_to_walk_pitch_deg=step['edge_to_walk_pitch_peak']['deg'],
                       switch_probe=step_switch_check(key,z))
        rec.update(dynamics(t,z['roll_pitch_deg'],z['request_nm'],z['feedback_nm'],z['feedback_nm_valid'],phases))
        rec['features'] = features(rec)
        result[key] = rec
    def group(ids):
        return dict(ids=ids,**summary([result[k] for k in ids]))
    groups = {k:group(ids) for k,ids in GROUPS.items()}
    zero = [k for k in JUMPS if result[k]['peak_yaw_cmd']==0]
    groups.update(jump_all=group(JUMPS),jump_zero_yaw=group(zero),step_candidates=group(CANDIDATES),
                  zero_small_wheel=group([k for k in zero if abs(result[k]['pre100_wheel_proxy_mps'])<.15]),
                  zero_large_wheel=group([k for k in zero if abs(result[k]['pre100_wheel_proxy_mps'])>=.15]),
                  night_turn=group([k for k in GROUPS['转向对照'] if k.startswith('N')]))
    assert len(zero)==9
    groups['jump_policy15']=group(JUMPS[:-2])
    diagnostics = dict(motor_order=AXES,actor_to_motor_index=ORDER,model_to_physical_sign=SIGNS,
                       lag_grid_ms=list(range(0,51,5)),wheel_radius_proxy_m=RADIUS,
                       angle_convention='raw IMU, checked vs gravity slots at request times',
                       jump_groups=GROUPS, step_candidates=CANDIDATES, step_review_only=['S10'],
                       groups=groups,trials=result,imu_bias_side_evidence=bias_comparison(),
                       partial_walk_recovery=[k for k,r in result.items() if not (r['walk_recovery'] or {}).get('full')])
    dump(REAL,diagnostics)
    print('Real diagnostic complete:',len(result),diagnostics['partial_walk_recovery'])


def plant_info(env):
    import torch
    from ct_mjlab.fudan_ppo_walk.contract import MOTORS
    a,sim = env.action,env.env.sim
    assert tuple(MOTORS)==('lf0','lf00','lfwheel','rf0','rf00','rfwheel')
    assert sim.data.qpos.is_cuda and str(sim.wp_data.qpos.device)=='cuda:0'
    assert env.dt==.01 and env.env.physics_dt==.001 and a.cfg.pd_decimation==5
    assert a.hip_torque_response_enabled and a.cfg.spring_force_limit_n==250.
    mass = sim.model.body_mass[:,env.robot.indexing.body_ids].sum(-1)
    com = sim.model.body_ipos[:,a._base_id]-sim.get_default_field('body_ipos')[a._base_id]
    limit = a._effort_limits[ORDER].cpu().numpy()
    assert (mass-17.10).abs().max()<1e-4 and (com-com.new_tensor([.021,0.,0.])).abs().max()<1e-6
    np.testing.assert_allclose(limit,[40]*4+[3.9]*2)
    assert (a.disturbances.action_steps==15).all() and (a.disturbances.sensor_steps==3).all()
    assert a._leg_action_ids.tolist()==ORDER[:4] and a._wheel_action_ids.tolist()==ORDER[4:]
    assert not env.cfg.domain_rand.push_robots
    wheel = sim.model.dof_frictionloss[:,a._motor_v_adr[a._wheel_action_ids]]
    assert (wheel-.10129098634).abs().max()<1e-6
    return dict(backend='mujoco_warp_gpu',device=torch.cuda.get_device_name(),physics_pd_policy_ms=[1,5,10],
                total_mass_kg=mass[0].item(),com_shift_m=com[0].tolist(),spring_max_n=a.cfg.spring_force_limit_n,
                hip_p=a.cfg.leg_stiffness,hip_d=a.cfg.leg_damping,hip_delay_ms=a.hip_torque_delays_ms[0].tolist(),
                hip_tau_ms=a.hip_torque_time_constants_ms[0].tolist(),wheel_friction_nm=wheel[0].tolist(),
                hip_friction_nm=sim.model.dof_frictionloss[0,a._motor_v_adr[a._leg_action_ids]].tolist(),
                action_delay_wheel_ms=15,wheel_response_ms=2.7132669228886384,sensor_ms=3,limits_nm=limit,
                motor_order=AXES,imu_convention='invert policy gravity to raw roll/pitch (also report native)',
                ground_friction=env.env._fudan_parameters['friction'].unique().tolist())


class PdProbe:
    """Observe the same two 5 ms boundaries per action without changing the actuator path."""
    def __init__(self,env):
        import torch
        from ct_mjlab.fudan_ppo_walk.contract import MOTORS
        action,sim = env.action,env.env.sim
        apply = action.apply_actions
        self.rows = []
        self.ms = 0
        self.bad = torch.zeros((),dtype=torch.bool,device=env.device)
        motor = [sim.mj_model.actuator('robot/'+MOTORS[i]+'_motor').id for i in ORDER]
        signs = env.commands.new_tensor(SIGNS)
        adr = action._motor_q_adr[action._leg_action_ids]
        wadr = action._motor_v_adr[action._wheel_action_ids]
        def collect():
            assert self.ms%5==action._pd_tick
            apply()
            q,v = sim.data.qpos,sim.data.qvel
            self.bad |= ~torch.isfinite(torch.cat((q[:],v[:],sim.data.actuator_force[:],sim.data.ctrl[:],action.torques),1)).all()
            if self.ms%5==0:
                w,x,y,z = q[:,3:7].unbind(1)
                g = torch.stack((2*(w*y-x*z),-2*(y*z+w*x),2*(x*x+y*y)-1),1)
                # Feedback analogue is the preceding integrated actuator force, sampled before this PD pulse.
                self.rows.append(torch.cat((g,action.torques[:,ORDER]*signs,
                                sim.data.actuator_force[:,motor[:4]]*signs[:4],q[:,adr]*signs[:4],
                                v[:,wadr]*signs[4:],q[:,:3],v[:,:6]),1))
            self.ms+=1
        action.apply_actions = collect

    def arrays(self):
        import torch
        assert not self.bad and len(self.rows)*5==self.ms
        values = torch.stack(self.rows).cpu().numpy()
        g = values[:,:,:3]
        shape = (*g.shape[:2],2)
        angles = raw_angles(g.reshape(-1,3)).reshape(shape)
        native = np.rad2deg(np.stack([np.arctan2(-g[:,:,1],-g[:,:,2]),np.arcsin(g[:,:,0].clip(-1,1))],2))
        return dict(angles=angles, native=native, req=values[:,:,3:9], drive=values[:,:,9:13],
                    hips=values[:,:,13:17],wheels=values[:,:,17:19],position=values[:,:,19:22],velocity=values[:,:,22:28])


def save_trace(name, data):
    for k,v in data.items():
        assert np.isfinite(v).all(),(name,k)
    assert np.abs(data['req'][:,:,:4]).max()<=40.00001 and np.abs(data['req'][:,:,4:]).max()<=3.90001
    path = OUT/(name+'.npz')
    np.savez_compressed(path,**data)
    return dict(file=path.name,sha256=sha(path),shapes={k:list(a.shape) for k,a in data.items()},all_finite=True)


def jump_cases():
    # Only use command slots for the matched conditions. No measured sensor injection in closed loop.
    cases = []
    def add(group,h,step_v=0.,yaw=0.,pre_v=0.,key=None,shift=0.,bias=0.):
        for seed_v in (-.12,0.,.12):
            cases.append(dict(group=group, id=group+'_'+str(len(cases)),walk_height=float(h),vx=step_v,yaw=yaw,
                              walk_vx=pre_v,root_vx0=seed_v,real_id=key,hip_delay_delta_ms=shift,roll_offset_deg=bias))
    for key in JUMPS:
        if key.startswith('M'):
            continue
        z = real_array(key)
        at = np.flatnonzero(z['context_policy_profile']==1)[0]
        h = z['context_obs'][at-1,8]/5
        add('matched_'+key,h,key=key)
    for h,tag in [(.17648,'176'),(.18648,'186'),(.26,'260')]:
        add('stand_'+tag,h)
        add('low_to_zero_'+tag,h,pre_v=.3)
        add('moving_'+tag,h,step_v=.3,pre_v=.3)
        add('yaw_plus_'+tag,h,yaw=2.)
        add('yaw_minus_'+tag,h,yaw=-2.)
    for sign in [-1,1]:
        add('lag_delta_'+str(sign*2),.17648,shift=sign*2.)
    add('imu_minus4',.17648,bias=-4.)
    return cases


def jump_schedule(cases, ticks, start):
    commands = np.zeros((ticks,len(cases),5),np.float32)
    # Columns are Walk vx, yaw, height and Jump vx, yaw. Separate height histories are used on the car.
    for j,c in enumerate(cases):
        commands[:,j,:3]=[c['walk_vx'],0.,c['walk_height']]
        commands[start:,j,0]=c['vx']
        commands[start:,j,3:]=[c['vx'],c['yaw']]
        if c['real_id']:
            z = real_array(c['real_id'])
            profile = z['context_policy_profile']
            obs = z['context_obs']
            at = np.flatnonzero(profile==1)[0]
            stop = np.flatnonzero(profile==1)[-1]+1
            n = min(at,start)
            commands[start-n:start,j,:3] = obs[at-n:at,6:9]/[2.,.25,5.]
            commands[start-n:start,j,3:5] = commands[start-n:start,j,:2]
            assert np.allclose(obs[at:stop,8],1.30)
            # Hold the last Jump command if simulated support confirmation is later.
            ix = np.arange(start,ticks)-start
            commands[start:,j,3:5]=obs[np.minimum(at+ix,stop-1),6:8]/[3.,.25]
            commands[start:,j,:3]=obs[np.minimum(stop+ix,len(obs)-1),6:9]/[2.,.25,5.]
        else:
            commands[start-4:start,j,3]=c['walk_vx']
    return commands


def run_jump(walk,jump,refit,probe_mode=None):
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import nominal_sysid
    from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
    from scripts.agent.fudan_ppo_step.evaluate_sysid import identified_springs
    from scripts.agent.real2sim.fit_leg_length_response import leg_pose
    start,ticks = 150,370
    cases = jump_cases()
    if probe_mode:
        cases = [c for c in cases if c['real_id'] or c['group']=='stand_176']
        if probe_mode=='lag4':
            for c in cases:
                c['hip_delay_delta_ms']=-4.
    n = len(cases)
    torch.manual_seed(SEED)
    cfg = nominal_sysid(jump_config(peak_additive=True,real_plant_training=True))
    cfg.env.reset_velocity_range = [0.,0.]
    # Retain the calibrated plant at zero sampling width. play=True would remove it.
    env = JumpEnv(n,SEED,'cuda:0',True,cfg=cfg,record_flat=True)
    name = 'jump_'+probe_mode if probe_mode else ('jump_refit' if refit else 'jump_nominal')
    try:
        with identified_springs(refit) as plant:
            a,sim = env.action,env.env.sim
            ten = env.commands.new_tensor
            if plant and probe_mode!='spring':
                sim.model.dof_frictionloss[:,a._motor_v_adr[a._leg_action_ids]] = ten(plant['hip_friction_nm'])
            env.reset_idx(torch.arange(n,device=env.device))
            meta = plant_info(env)
            meta.update(plant=plant or 'training_springs',seed=SEED,trigger_tick=start,worlds=n,
                        probe_mode=probe_mode, spring_only=probe_mode=='spring')
            sim.data.qvel[:,0] = ten([c['root_vx0'] for c in cases])
            sim.forward()
            env.env.scene.update(dt=.001)
            # Adjust the response delay only in paired sensitivity worlds, retaining the same time constant.
            shift = ten([c['hip_delay_delta_ms'] for c in cases])
            a.hip_torque_delays_ms += shift[:,None]
            a._hip_torque_ticks.copy_(a.hip_torque_delays_ms.long())
            a._hip_torque_fraction.copy_(a.hip_torque_delays_ms-a._hip_torque_ticks)
            meta['effective_hip_delays_ms'] = torch.unique(a.hip_torque_delays_ms,dim=0).tolist()
            a._hip_torque_fifo = torch.cat((a._hip_torque_fifo,a._hip_torque_fifo[:2].clone()))
            assert a._hip_torque_ticks.max()+1 < len(a._hip_torque_fifo)
            original_frame = env.trace_frame
            def with_load():
                force = env.env.scene['jump_wheel'].data.force[:,:,2].abs()
                return torch.cat((original_frame(),force),1)
            env.trace_frame = with_load
            cmds = ten(jump_schedule(cases,ticks,start))
            env.commands.copy_(cmds[0,:,:3])
            initq,initv = sim.data.qpos.clone(),sim.data.qvel.clone()
            obs,_,_,done,_,_ = env.step(torch.zeros_like(a.raw_action),auto_reset=False,resample=False)
            assert not done.any()
            probe = PdProbe(env)
            sw = torch.full((n,),-1,dtype=torch.long,device=env.device)
            reason = torch.zeros_like(sw)
            low,high,air,land = (torch.zeros_like(sw) for _ in range(4))
            active = torch.zeros_like(sw,dtype=torch.bool)
            rows,actions,control,profiles,feats = [],[],[],[],[]
            bias = ten([c['roll_offset_deg'] for c in cases]).deg2rad()
            shift_bias = bias.ne(0)
            wh = jh = None
            for k in range(ticks):
                walking = (sw>0)&(sw<=k)
                active = (k>=start)&~walking
                cmd = cmds[k,:,:3].clone()
                if k>=start:
                    # Walk's time origin after the switch is local to each simulated landing.
                    since = (k-sw).clamp(0,ticks-start-1)
                    cmd[walking] = cmds[start+since[walking],env.action._env_ids[walking],:3]
                    cmd[active,0:2] = cmds[k,active,3:]
                env_cmd = cmd.clone()
                env_cmd[active,2]=.26
                obs = update_evaluation_commands(env,env_cmd,obs)
                jo = obs.clone()
                jo[:,6:8] = torch.where((active | (k<start))[:,None],cmds[k,:,3:],cmd[:,:2])*ten([3.,.25])
                jo[:,8]=1.3
                wo = obs.clone()
                wo[:,6:9]=cmd*ten([2.,.25,5.])
                # A small isolated offset in the raw-roll gravity channel. Gyro is unchanged.
                for frame in (jo,wo):
                    x,y,z = frame[:,3:6].unbind(-1)
                    c,s = np.cos(np.deg2rad(2)),np.sin(np.deg2rad(2))
                    rx,rz = c*x+s*z,-s*x+c*z
                    ry = y*bias.cos()-rz*bias.sin()
                    rz = y*bias.sin()+rz*bias.cos()
                    frame[shift_bias,3:6]=torch.stack([c*rx-s*rz,ry,s*rx+c*rz],1)[shift_bias]
                jh = jo.repeat(1,5) if jh is None else torch.cat((jh[:,25:],jo),1)
                wh = wo.repeat(1,5) if wh is None else torch.cat((wh[:,25:],wo),1)
                if k==start:
                    trig_q,trig_v,h0 = sim.data.qpos.clone(),sim.data.qvel.clone(),jh.clone()
                    assert torch.allclose(jh.reshape(n,5,25)[:,:,8],ten(1.30))
                out = torch.where(active[:,None],jump.act_inference(jo,jh)[0],walk.act_inference(wo,wh)[0])
                actions.append(out)
                profiles.append(active)
                control.append(env_cmd)
                env.substeps.clear()
                obs,_,reward,done,_,_ = env.step(out,auto_reset=False,resample=False)
                reason = torch.where(done & (reason==0),k+1,reason)
                assert len(env.substeps)==10 and not sim.wp_data.overflow.numpy().any()
                tr = torch.stack(env.substeps)
                rows.append(tr)
                feats.append(torch.cat((obs,reward[:,None]),1))
                if k>=start:
                    # Sample support at +5 ms, then every 10 ms, as in the real policy clock.
                    load = tr[4,:,-2:].mean(1)
                    low = torch.where(active & (load<35.),low+1,0)
                    air = torch.where((air==0)&(low>=4),k-start+1,air)
                    high = torch.where(active&(air>0)&(load>35.),high+1,0)
                    land = torch.where((land==0)&(high>=6),k-start+1,land)
                    sw = torch.where(active&(land>0)&(k-start+1>=land+20),k+1,sw)
            arr = probe.arrays()
            ms = torch.cat(rows,0).cpu().numpy()
            assert np.isfinite(ms).all() and torch.isfinite(torch.stack(feats)).all()
            arr.update(leg=leg_pose(arr['hips'])[0]*1000,force=ms[4::5,:,-2:],
                       wheel_bottom=ms[:,:,6:8],body_force=ms[:,:,10],wheel_contact=ms[:,:,8:10].astype(bool),
                       initial_q=initq.cpu().numpy(),initial_v=initv.cpu().numpy(),
                       trigger_q=trig_q.cpu().numpy(),trigger_v=trig_v.cpu().numpy(),history0=h0.cpu().numpy(),
                       action=torch.stack(actions).cpu().numpy(),profile=torch.stack(profiles).cpu().numpy(),
                       command=torch.stack(control).cpu().numpy(),switch_tick=sw.cpu().numpy(),done_tick=reason.cpu().numpy())
            meta.update(trace=save_trace(name,arr),cases=cases,physics_ms=probe.ms,
                        first_confirm_tick=land.cpu().tolist(),first_air_tick=air.cpu().tolist())
            dump(OUT/(name+'.json'),meta)
            print(name,n,'switched',int((sw>0).sum()),'terminal',int((reason>0).sum()),flush=True)
    finally:
        env.close()


def gpu(which):
    import torch
    import mujoco
    import warp
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
    from scripts.agent.fudan_ppo_step.eval_handoff import policy_inputs,weights_sha
    assert os.environ['MUJOCO_GL']=='egl' and torch.cuda.is_available()
    assert which in ('jump','step','paired','sensitivity')
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    expected = read(VERIFY)['models']
    assert identities()==expected
    with torch.inference_mode(),patch('torch.optim.Adam.step',side_effect=AssertionError('Frozen only')) as adam, \
            patch('torch.optim.AdamW.step',side_effect=AssertionError('Frozen only')) as adamw:
        (step,_),(walk,_) = policy_inputs([PT['step'],PT['walk']])
        jump,saved = load_jump_policy(PT['jump'],'cuda:0')
        jump.eval().requires_grad_(False)
        nets = dict(walk=walk,step=step,jump=jump)
        before = {k:weights_sha(net.state_dict()) for k,net in nets.items()}
        tests = {}
        for profile,name in PROFILES.items():
            net = nets[name]
            assert not net.training and not any(p.requires_grad for p in net.parameters())
            ck = torch.load(PT[name],map_location='cpu',weights_only=False)
            assert before[name]==weights_sha(ck['model_state_dict'])
            if name!='jump':
                assert all(ck[k]==saved[k] for k in ('control_timing','reset_contract','control'))
            io = []
            for key in JUMPS+STEPS:
                if key.startswith('M'):
                    continue
                z = real_array(key)
                pick = z['context_policy_profile']==profile
                io.append([z['context_'+k][pick] for k in ('obs','obs_history','actions')])
            o,h,ref = [torch.from_numpy(np.concatenate(x)).cuda() for x in zip(*io)]
            actual = net.act_inference(o,h)[0]
            err = (actual-ref).abs().max().item()
            assert err<5e-5,(name,err)
            tests[name] = dict(context_rows_with_possible_overlap=len(o),max_abs_error=err)
        for refit in (False,True):
            if which=='sensitivity':
                run_jump(walk,jump,True,'lag4' if refit else 'spring')
            elif which=='jump':
                run_jump(walk,jump,refit)
            else:
                run_step(walk,step,refit,paired=which=='paired')
        after = {k:weights_sha(net.state_dict()) for k,net in nets.items()}
        assert before==after and identities()==expected
        assert not adam.call_count and not adamw.call_count and not torch.is_grad_enabled()
        dump(OUT/(which+'_audit.json'),dict(backend='mujoco_warp_gpu',torch=torch.__version__,mujoco=mujoco.__version__,
             warp=warp.__version__,device=torch.cuda.get_device_name(),optimizer_updates=adam.call_count+adamw.call_count,
             inference_only=True,state_before=before,state_after=after,weights_unchanged=True,
             stage1_sha_equal=True,pt_vs_saved_action=tests,pt_sha256={k:sha(path) for k,path in PT.items()}))


def step_cases(suite):
    from scripts.agent.fudan_ppo_step.eval_handoff import archived
    folder,archive,ids,proto = archived(suite)
    base = [archive[j] for j in ids]
    assert all(c['height']==.2 and c['speed']==1.5 and c['wait']==0 for c in base)
    cases = [dict(c,arm='gate',gate=g,zero_after_edge=-1,manual_after_edge=-1)
             for g in (30,3,8,18) for c in base]
    # Diagnostic timing probes use the same near-edge landmark as eval_handoff.summarize.
    # Controlled comparisons separate the stop command and the policy switch.
    measured = read(REAL)['trials']
    for key in CANDIDATES:
        t = measured[key]['event_ms']
        zero,manual = [round((t[label]-t['edge'])/10) for label in ('adopted_zero','walk')]
        for c in base:
            if c['friction']==.8 and abs(c['angle_deg'])<=10:
                for arm,z,m in [('manual',zero,manual),('hold_to_manual',-1,manual),('zero_gate30',zero,-1)]:
                    cases.append(dict(c,arm=arm,gate=30,zero_after_edge=z,manual_after_edge=m,pattern=key))
    return cases,folder,proto


def run_step(walk,step,refit,paired=False):
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg,SYSID_FIXED
    from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
    from scripts.agent.fudan_ppo_step.eval_handoff import (ContactProbe,TrialEnv,identified_springs,SEED as STEP_SEED,
                            startup,snapshot_queues,contact_friction,RAMP,OBSERVE,GATE)
    suite = 'refit' if refit else 'nominal'
    name = ('paired_' if paired else 'step_')+suite
    cases,folder,proto = step_cases(suite)
    if paired:
        cases = cases[:60]+[dict(c,arm='sham') for c in cases[:15]]
    assert GATE==30 and RAMP==50 and OBSERVE==250
    # Use archived physical evaluation fixtures just as eval_handoff.build, with the v19 network.
    torch.manual_seed(STEP_SEED)
    cfg = FudanStepCfg(SYSID_FIXED)
    cfg.step.curriculum = False
    cfg.step.patch_size = (26.,26.)
    cfg.step.gyro_perturbation = None
    n = len(cases)
    env = TrialEnv(n,cfg=cfg,seed=STEP_SEED,randomized=False)
    try:
        with identified_springs(refit) as plant:
            obs,fixture = startup(env,cases,plant)
            meta = plant_info(env)
            meta.update(plant=plant or 'training_springs',seed=STEP_SEED,worlds=n,
                        cases=cases,source_protocol_sha256=sha(folder/'step-protocol.json'))
            sim = env.env.sim
            reference_ids = [int(c['id'].split('_')[-1]) for c in cases]
            with np.load(folder/'initial.npz') as old:
                diff = {k:float(np.max(abs(v-old[k][reference_ids]))) for k,v in fixture.items() if not k.startswith('warm_')}
                assert max(diff.values()) < 1e-6,diff
                meta['archived_initial_max_abs_diff']=diff
            probe = ContactProbe(env,False)
            pd = PdProbe(env)
            dev = env.device
            zeros = torch.zeros(n,dtype=torch.long,device=dev)
            active = torch.ones_like(zeros,dtype=torch.bool)
            gate,switch,checked,near = zeros.clone(),zeros.clone(),zeros.bool(),zeros.clone()
            rows = {}
            def field(key):
                return torch.tensor([c[key] for c in cases],device=dev)
            gate_need,release,manual = map(field,('gate','zero_after_edge','manual_after_edge'))
            records = []
            if paired:
                parent = torch.arange(n,device=dev)%15
                pending = torch.arange(n,device=dev)>=15
                branch_at = zeros.clone()
                split_ticks = torch.where(torch.arange(n,device=dev)>=60,3,gate_need)
                meta['state_fields_verified'] = 0
            error = 0.
            friction_worlds = set()
            limit = 420
            # Same 10 substep conjunction, stop/ramp, state and queue preservation as eval_handoff.
            for t in range(limit+OBSERVE):
                walking = active & (switch>0)
                first = walking & (switch==t)
                cmd = env.commands.new_zeros((n,3))
                cmd[:,0],cmd[:,2]=1.5,.35
                zero = (near>0)&(release>=0)&(t>=near+release)
                cmd[walking|~active|zero,:2]=0.
                progress = ((t-switch).float()/RAMP).clamp(0.,1.)
                cmd[walking,2] = (.35-.05*progress.square()*(3.-2.*progress))[walking]
                changing = bool(first.any())
                if changing:
                    queues = snapshot_queues(env)
                    prev = env.history[first].clone()
                obs = update_evaluation_commands(env,cmd,obs)
                assert torch.equal(obs,env.history[:,-25:])
                out = torch.where(walking[:,None],walk.act_inference(obs,env.history)[0],
                                  step.act_inference(obs,env.history)[0])
                if changing:
                    assert torch.equal(prev[:,:100],env.history[first,:100])
                    assert all(torch.equal(x,y) for x,y in zip(queues,snapshot_queues(env),strict=True))
                    old_hist = env.history[first,25:].clone()
                out[~active]=0.
                probe.clean.clear()
                probe.rows.clear()
                obs,_,rew,done,info,_ = env.step(out,auto_reset=False,resample=False)
                if changing:
                    assert torch.equal(old_hist,env.history[first,:100])
                    checked |= first
                assert len(probe.clean)==10 and not env.contacts.capacity_overflow.any()
                if t<20 or t%100==0:
                    got = contact_friction(env,include_range=True)
                    friction_worlds.update(got['contact_worlds'])
                    error = max(error,got['max_error'])
                wheels = env.env.sim.data.xpos[:,env.wheel_ids]-env.env.scene.env_origins[:,None,:]
                dx = wheels[...,0]-1.2
                near = torch.where((near==0)&active&(dx.amax(1)>=-.065),t+1,near)
                usable = torch.stack(probe.clean,1)
                clean = usable.all(1) & ((env.support_height-.20).abs()<=.01).all(1) & info['terrain_valid']
                fall = env.fail_ticks>env.cfg.env.fail_ticks
                failed = (info['step_failure']|fall|(done & ~env.success & ~info['time_outs'])) & active
                gate = torch.where(active & ~walking & clean & ~failed,gate+1,0)
                if paired:
                    # Each threshold is a branch of its 30-tick parent. No restart at the platform.
                    for counter in (gate,near,failed):
                        counter[pending]=counter[parent[pending]]
                    branching = pending & (gate>=split_ticks) & active & ~failed
                    if branching.any():
                        dst = branching.nonzero().flatten()
                        meta['state_fields_verified'] = branch_state(env,obs,parent[dst],dst)
                        branch_at[dst]=t+1
                        pending[dst]=False
                ready = torch.where(manual>=0,(near>0)&(t+1>=near+manual),gate>=gate_need)
                ready &= active & ~failed & ~walking & (t+1<=limit)
                switch = torch.where(ready,t+1,switch)
                sub = torch.stack(probe.rows,1)
                data = dict(valid=active.clone(),command=cmd,action=out,clean=clean,walk=walking,gate=gate,
                            dx=dx,wheel_y=wheels[...,1],failed=failed,fall=fall,terrain=info['terrain_valid'],
                            speed=env.contacts.step_speed_peak.clone(),velocity_body=env.linear.clone(),
                            load=sub[:,:,:2],support_ms=usable,nonwheel=torch.stack(env.contacts.step_forces,1),
                            crossed=env.crossed.clone(),support_height=env.support_height.clone())
                for k,v in data.items():
                    rows.setdefault(k,[]).append(v)
                records.append(torch.cat((obs,rew[:,None]),1))
                active &= ~(failed | ((switch>0)&(t+1>=switch+OBSERVE)) | ((switch==0)&(t+1>=limit)))
                if not active.any():
                    break
                dead = (~active & (done | (t%25==0))).nonzero().flatten()
                if len(dead):
                    with torch.random.fork_rng(devices=[0]):
                        env.reset_idx(dead)
            assert torch.isfinite(torch.stack(records)).all() and not active.any()
            assert torch.equal(checked,switch>0) and len(friction_worlds)==n
            arr = pd.arrays()
            arr.update({k:torch.stack(v).cpu().numpy() for k,v in rows.items()})
            arr.update(switch_tick=switch.cpu().numpy(),near_tick=near.cpu().numpy(),
                       initial_q=fixture['qpos'],initial_v=fixture['qvel'],initial_history=fixture['warm_history'])
            if paired:
                arr['branch_at'] = branch_at.cpu().numpy()
                meta['branch_count'] = int((branch_at>0).sum())
                assert meta['state_fields_verified']>0
                # A branch consists of the parent's prefix and its own independent physical continuation.
                # Discard all unused scratch-world history before the actual fork.
                for j in range(15,n):
                    cut = int(branch_at[j]) or len(arr['valid'])
                    for key in rows:
                        arr[key][:cut,j] = arr[key][:cut,j%15]
                    for key in ('angles','native','req','drive','hips','wheels','position','velocity'):
                        arr[key][:2*cut,j] = arr[key][:2*cut,j%15]
                    arr['initial_history'][j] = arr['initial_history'][j%15]
                    if cut<len(arr['valid']):
                        for key in ('angles','hips','position','velocity','wheels','drive'):
                            np.testing.assert_array_equal(arr[key][2*cut,j],arr[key][2*cut,j%15])
            meta.update(trace=save_trace(name,arr),physics_ms=pd.ms,friction_error=error,
                        capacity_overflow=bool(env.contacts.capacity_overflow.any()),gate_limit_ticks=limit,
                        handoff_verified=int(checked.sum()),walk_observe_ticks=OBSERVE,ramp_ticks=RAMP)
            dump(OUT/(name+'.json'),meta)
            print(name,n,'switched',int(checked.sum()),'terminal',int(arr['failed'].any(0).sum()),flush=True)
    finally:
        env.close()


def open_suite(name):
    meta = read(OUT/(name+'.json'))
    path = OUT/meta['trace']['file']
    assert sha(path)==meta['trace']['sha256']
    with np.load(path,allow_pickle=False) as file:
        data = {k:file[k] for k in file.files}
    assert all(np.isfinite(a).all() for a in data.values())
    assert meta['backend']=='mujoco_warp_gpu'
    return meta,data


def sim_core(d,j,start,stop,intervals):
    lo,hi = start*2,stop*2
    core = slice(lo,hi)
    t = np.arange(hi-lo)*5
    drive = d['drive'][core,j]
    angles = d['angles'][core,j]
    native = d['native'][core,j]
    return dict(**dynamics(t,angles,d['req'][core,j],drive,np.ones_like(drive,dtype=bool),intervals),
                native_roll_pitch_peak=np.max(abs(native),axis=0),
                core_ms=5*len(t),pitch_last_deg=angles[-1,1],last50_proxy_mps=np.median(d['wheels'][hi-10:hi,j].mean(1))*RADIUS)


def sim_post(r,d,j,sw,end):
    t = np.arange(2*(end-sw))*5
    after = slice(2*sw,2*end)
    cmd = np.repeat(d['command'][sw:end,j],2,axis=0)
    for key,lo,hi in [('walk_first',0,500),('walk_recovery',500,1000)]:
        r[key] = recovery(t,d['angles'][after,j],d['wheels'][after,j],cmd[:,0],cmd[:,1],lo,hi)


def diff(sim,real):
    return {k:np.subtract(s,real[k]) for k,s in sim.items() if k in real and real[k] is not None}


def compare_jump(suite,measured):
    from scripts.agent.real2sim.fit_leg_length_response import leg_pose
    meta,d = open_suite('jump_'+suite)
    start = meta['trigger_tick']
    lo = start*2
    trigger_leg,_,points=leg_pose(d['hips'][lo])
    np.testing.assert_allclose(trigger_leg*1000,d['leg'][lo],atol=.0001)
    projection_mm=points[:,:,1].mean(1)*1000
    rows = []
    for j,c in enumerate(meta['cases']):
        sw = int(d['switch_tick'][j])
        hi = 2*sw
        assert not d['done_tick'][j] and sw>start
        assert d['profile'][start:sw,j].all() and d['profile'][:,j].sum()==sw-start
        t = np.arange(hi-lo)*5
        length = d['leg'][lo:hi,j]
        # Force is sampled at each 5 ms interval end. PD q and angles are sampled at the beginning.
        force = d['force'][lo-1:hi-1,j]
        a,b = confirmations(t*1000,force)
        assert t[a]==meta['first_air_tick'][j]*10-5 and t[b]==meta['first_confirm_tick'][j]*10-5
        assert (sw-start)*10==t[b]+205
        leg = legs(t,length,t[a],t[b])
        body = d['body_force'][start*10:sw*10,j]
        contact = d['wheel_contact'][start*10:sw*10,j].any(1)
        bottom = d['wheel_bottom'][start*10:sw*10,j].min(1)
        # First actual touch after a sustained, upward loss of wheel support, separately from inferred load.
        runs = np.flatnonzero(np.diff(np.r_[False,~contact,False].astype(int))).reshape(-1,2)
        flights = [(u,v) for u,v in runs if v-u>=20 and bottom[u:v].max()>.001]
        u,v = flights[0]
        assert v<len(contact) and contact[v]
        r = sim_core(d,j,start,sw,jump_intervals(t,t[a],t[b]))
        # Auxiliary first-flight window. Preserve the handoff calc() result even when it includes a bounce.
        stop_before_touch = t[t<v+1][-1]
        first = legs(t,length,t[a],stop_before_touch+50)
        r.update(first_flight_leg={k:first[k] for k in ('both_mm','tuck_ms','gap_mm','longest180_ms','both170_ms','both160_ms')},
                 tuck_after_first_touch=bool(leg['tuck_ms']>=v+1))
        r.update(case=c,leg=leg,pre100_wheel_proxy_mps=RADIUS*np.median(d['wheels'][lo-20:lo,j].mean(1)),
                 pre100_avg_leg_mm=d['leg'][lo-20:lo,j].mean(), root_z_mm=d['position'][lo,j,2]*1e3,
                 hip_wheel_projection_mm=projection_mm[j],
                 first_unloaded_ms=u+1,first_touch_ms=v+1,first_flight_ms=v-u,body_touch_ms=int((body>1.).sum()),
                 first_peak_wheel_mm=bottom[u:v].max()*1e3,second_air_before_switch=len(flights)>1,
                 first_touch_leg_mm=np.mean(length[(v+1)//5]),confirmation_after_touch_ms=t[b]-(v+1),
                 pre_touch_sat_pct=100*np.mean(abs(d['req'][lo:lo+(v+1)//5,j,:4])>=39.999))
        sim_post(r,d,j,sw,len(d['profile']))
        r['features']=features(r)
        if c['real_id']:
            # Additional fixed real-duration comparison excludes differing switch times from the denominator.
            n = measured[c['real_id']]['n_pd']
            r['same_duration_sat_pct']=100*np.mean(abs(d['req'][lo:lo+n,j,:4])>=39.999)
            r['same_duration_angle_peak']=abs(d['angles'][lo:lo+n,j]).max(0)
            r['same_duration_full_jump']=hi-lo>=n
        rows.append(r)
    def group(items):
        cols = ('first_touch_leg_mm','first_peak_wheel_mm','first_touch_ms','first_flight_ms',
                'confirmation_after_touch_ms','pre_touch_sat_pct','root_z_mm','hip_wheel_projection_mm','core_ms','native_roll_pitch_peak')
        extra = {k:np.median([r[k] for r in items],axis=0) for k in cols}
        if all('same_duration_sat_pct' in r for r in items):
            extra['same_duration_sat_pct']=np.median([r['same_duration_sat_pct'] for r in items])
            extra['same_duration_angle_peak']=np.median([r['same_duration_angle_peak'] for r in items],axis=0)
        extra['first_flight_both_mm']=np.median([r['first_flight_leg']['both_mm'] for r in items])
        extra['first_flight_longest180_ms']=np.median([r['first_flight_leg']['longest180_ms'] for r in items])
        return dict(**summary(items),extra_medians=extra,
                    tuck_after_touch_count=sum(r['tuck_after_first_touch'] for r in items),
                    second_air_count=sum(r['second_air_before_switch'] for r in items))
    groups = {key:group([r for r in rows if r['case']['group']==key])
              for key in dict.fromkeys(c['group'] for c in meta['cases'])}
    pairs = {}
    for key in JUMPS:
        ref = 'matched_'+key if key[0]!='M' else 'stand_176'
        g = groups[ref]
        pairs[key] = dict(reference=ref,matched_commands=key[0]!='M',real=measured[key]['features'],sim=g['median'],
                          sim_minus_real=diff(g['median'],measured[key]['features']))
    for name,ids in [('matched15',JUMPS[:-2]),('highlights',KEY),*list(GROUPS.items())[1:4]]:
        groups[name] = group([r for r in rows if r['case']['real_id'] in ids])
        groups[name]['vs_real'] = diff(groups[name]['median'],summary([measured[i] for i in ids])['median'])
    return dict(protocol=meta,groups=groups,pairs=pairs,rollouts=rows)


def branch_state(env,obs,src,dst):
    """Continue from the very same state as the 30-tick trajectory at the first qualifying instant."""
    import torch
    a,sim,w = env.action,env.env.sim,env.action.wheel_motor
    # Ring cursors and PD phase are common to all worlds. Only copy state along the world axis.
    fields = [obs,env.history,env._history_frame,env.previous,env.previous_position,env.previous_vel,
              env.position,env.linear,env.angular,env.gravity,env.height,env.commands,env.velocity,env.acceleration,
              env.fail_ticks,env.finished,env.episode_steps,env.ray_failed,env.crossed,env.parking_ticks,env.parking_time,
              env.landing_ticks,env.max_approach_speed,env.success,env.support_height,env.terrain_samples,env.normal_support,
              a.sample_velocity,a.last_sample_q,a._raw_actions,a._control_actions,a._torques,a._motor_response_torque,
              w.last_ctrl,w.last_shaft_torque,w.last_delayed,w.last_limited,w.state,
              env.env.action_manager.action,env.env.action_manager.prev_action,env.env.action_manager.prev_prev_action]
    fields.extend(getattr(sim.data,k) for k in ('qpos','qvel','qacc_warmstart','ctrl','actuator_force','qacc',
                  'qfrc_actuator','qfrc_applied','xfrc_applied','time','xpos','xquat','cvel','subtree_com','sensordata')
                  if hasattr(sim.data,k))
    fields.extend(v for k,v in vars(env.contacts).items() if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==env.num_envs)
    fields.extend(v.transpose(0,1) for v in (a.disturbances.actions,a.disturbances.sensors,
                  a._action_history,a._hip_torque_fifo,w.history))
    assert sim.mj_model.na==0 and a._pd_tick==0
    for v in fields:
        v[dst]=v[src]
    assert all(torch.equal(v[dst],v[src]) for v in fields)
    return len(fields)


def step_rollout(j,c,d):
    valid = d['valid'][:,j]
    n = int(valid.sum())
    assert np.array_equal(valid,np.arange(len(valid))<n)
    sw = int(d['switch_tick'][j])
    near = int(d['near_tick'][j])
    stop = sw or n
    assert 10<near<stop and not d['walk'][:stop,j].any() and d['walk'][stop:n,j].all()
    gate = d['gate'][:stop,j]
    clean = d['clean'][:stop,j] & ~d['failed'][:stop,j]
    ticks = np.arange(1,stop+1)
    np.testing.assert_array_equal(gate,ticks-np.maximum.accumulate(np.where(clean,0,ticks)))
    if sw and c['manual_after_edge']<0:
        assert gate[-1]==c['gate'] and gate.max()==c['gate']
        assert d['support_ms'][stop-c['gate']:stop,j].all()
        assert not (d['nonwheel'][stop-c['gate']:stop,j]>1.).any()
    if sw:
        assert (d['command'][sw:n,j,:2]==0.).all()
        u = np.clip(np.arange(n-sw)/50,0.,1.)
        np.testing.assert_allclose(d['command'][sw:n,j,2],.35-.05*u*u*(3.-2.*u),atol=1e-6)
        if c['manual_after_edge']>=0:
            assert sw==near+c['manual_after_edge']
    if c['zero_after_edge']>=0:
        assert (d['command'][near+c['zero_after_edge']:stop,j,0]==0.).all()
    assert (d['command'][:near,j,0]==1.5).all()
    t = np.arange(stop*2)*5
    phases = dict(approach=t<near*10,edge_to_switch=t>=near*10)
    r = sim_core(d,j,0,stop,phases)
    e = r['phases']['edge_to_switch']
    app = slice(near*2-20,near*2)
    terminal = bool(d['failed'][:n,j].any())
    complete = bool(sw and n-sw==250 and not terminal)
    crossed = bool(d['crossed'][:stop,j].any())
    failure = None
    if terminal:
        failure = 'fall' if d['fall'][:n,j].any() else ('ray' if not d['terrain'][:n,j].all() else
                  'lane' if np.abs(d['wheel_y'][n-1,j]).max()>.534 else 'far' if d['dx'][n-1,j].max()>1.84 else 'other')
    elif not sw:
        failure = 'gate_timeout' if crossed else 'no_cross_at_timeout'
    r.update(case=c,near_tick=near,gate_threshold=c['gate'] if c['manual_after_edge']<0 else None,
             streak_max=int(gate.max()),streak_last=int(gate[-1]),edge_to_walk_ms=10*(sw-near) if sw else None,
             edge_to_walk_pitch_deg=e['pitch']['deg'],near_to_end_ms=10*(stop-near),
             edge100_wheel_proxy_mps=np.median(d['wheels'][app,j].mean(1))*RADIUS,
             approach_body_mps=np.mean(d['velocity_body'][near-11:near-1,j,0]),
             hip_sat_edge_pct=e['torque']['sat_pct'],switched=bool(sw),switch_ms=sw*10 if sw else None,
             valid_ticks=n,walk_ticks=n-stop,crossed=crossed,terminal=terminal,complete=complete,
             failure=failure,fall=bool(d['fall'][:n,j].any()),speed_tail_mps=None,clean_last_second=False,
             nonwheel_after_ms=None,post_peak_native=None,stable_proxy=False,stable_005_proxy=False)
    if sw:
        sim_post(r,d,j,sw,n)
        r['wheels']=wheel_near_switch(np.arange(2*n)*5-sw*10,d['wheels'][:2*n,j],d['req'][:2*n,j,4:])
        r['nonwheel_after_ms'] = (d['nonwheel'][sw:n,j].max(-1)>1.).sum()
        r['post_peak_native'] = np.max(abs(d['native'][sw*2:n*2,j]))
    if complete:
        r['speed_tail_mps'] = d['speed'][n-100:n,j].max()
        r['clean_last_second'] = bool(d['clean'][n-100:n,j].all())
        ok = r['clean_last_second'] and not r['nonwheel_after_ms'] and r['post_peak_native']<=5.
        r['stable_proxy'] = bool(ok and r['speed_tail_mps']<=.12)
        r['stable_005_proxy'] = bool(ok and r['speed_tail_mps']<=.05)
    if 'branch_at' in d:
        r['branch_tick'] = int(d['branch_at'][j])
    r['features'] = features(r)
    # Keep the individual motor fit, avoid repeating correlation vectors throughout the GPU report.
    for part in (r,*r['phases'].values()):
        for h in part['torque']['hips'].values():
            if h['lag']:
                del h['lag']['curve']
    return r


def step_summary(rows):
    out = summary(rows)
    for key in ('switched','crossed','complete','terminal','fall','stable_proxy','stable_005_proxy','clean_last_second'):
        out[key]=sum(r[key] for r in rows)
    for k in ('speed_tail_mps','switch_ms','edge_to_walk_ms','approach_body_mps','streak_last','post_peak_native','hip_sat_edge_pct'):
        out['median'][k]=percentile([r[k] for r in rows if r[k] is not None])
    for key,field in [('walk_first','walk500_pitch'),('walk_recovery','walk_later_pitch')]:
        peaks = [r[key]['pitch']['deg'] for r in rows if r.get(key) and r[key]['full']]
        out[field+'_n'] = len(peaks)
        out['median'][field] = percentile(peaks)
        out[field+'_gt5'] = sum(bool(p>5.) for p in peaks)
        out[field+'_max'] = max(peaks) if peaks else None
    out['wheels'] = {w:{k:percentile([r['wheels'][w][k] for r in rows if w in r.get('wheels',{})])
                           for k in ('sat_pct','high_positive_power_pct')} for w in ('before','after')}
    out['failures'] = {r['case']['id']:r['failure'] for r in rows if r['failure']}
    return out


def compare_step(suite,measured,paired=False):
    meta,d = open_suite(('paired_' if paired else 'step_')+suite)
    records = [step_rollout(j,c,d) for j,c in enumerate(meta['cases'])]
    assert sum(r['switched'] for r in records)==meta['handoff_verified']
    groups = {}
    for r in records:
        c = r['case']
        key = ('g'+str(c['gate'])) if c['arm']=='gate' else (c.get('pattern','')+c['arm'])
        groups.setdefault(key,[]).append(r)
    stats = {k:step_summary(v) for k,v in groups.items()}
    contrasts = {}
    for k in ['g3','g8','g18']+(['sham'] if paired else []):
        pairs = []
        for j,(left,right) in enumerate(zip(groups['g30'],groups[k],strict=True)):
            assert left['case']['id']==right['case']['id']
            if paired and right['branch_tick']:
                split = right['branch_tick']
                other = records.index(right)
                assert d['gate'][split-1,j]==(3 if k=='sham' else right['case']['gate'])
                assert np.array_equal(d['angles'][:split*2+1,j],d['angles'][:split*2+1,other])
            def has_peak(row):
                return row.get('walk_first') and row['walk_first']['full']
            if has_peak(left) and has_peak(right):
                a,b = (r['walk_first']['pitch']['deg'] for r in [left,right])
                pairs.append(dict(id=left['case']['id'],g30=a,other=b,delta_deg=b-a,
                                  delta_switch_ms=right['switch_ms']-left['switch_ms']))
        delta = [p['delta_deg'] for p in pairs]
        contrasts[k] = dict(n=len(pairs),median_delta_deg=percentile(delta),positive=sum(bool(x>0) for x in delta),
                            median_abs_delta_deg=percentile(np.abs(delta)),
                            median_delta_switch_ms=percentile([p['delta_switch_ms'] for p in pairs]),pairs=pairs)
    comparisons = {}
    for k in CANDIDATES:
        real = measured[k]['features']
        comparisons[k] = dict(real=real)
        for label in ['g30','g'+str(measured[k]['streak_max'])]+([] if paired else [k+'manual']):
            vals = {key:v for key,v in stats[label]['median'].items() if v is not None}
            comparisons[k][label] = dict(median=vals,sim_minus_real=diff(vals,real))
    return dict(protocol=meta,groups=stats,contrasts=contrasts,comparisons=comparisons,rollouts=records)


def response_prediction(req,delay_ms,tau_ms):
    """Offline 1 ms hold + fractional delay + first-order response, sampled just before the next PD."""
    from scipy.signal import lfilter
    s = np.repeat(req.astype(float),5)
    j = np.arange(len(s))-delay_ms
    lagged = np.interp(j,np.arange(len(s)),s)
    alpha = -np.expm1(-1./tau_ms)
    y = lfilter([alpha],[1.,-(1.-alpha)],lagged,zi=[(1.-alpha)*s[0]])[0]
    return np.r_[s[0],y[4::5][:-1]]


def response_check():
    # Compare fixed, common offsets only. The cmd -> reported CAN channel is not an identified shaft transfer.
    dly = np.array([7.218,11.485]*2)
    tau = np.array([13.129,11.454]*2)
    sweep = [-6,-5,-4,-3,-2,-1,0,1,2]
    per = {}
    for key in JUMPS+STEPS:
        z = real_array(key)
        per[key] = {}
        for shift in sweep:
            fits = []
            for j in range(4):
                guess = response_prediction(z['request_nm'][:,j],dly[j]+shift,tau[j])
                keep = z['feedback_nm_valid'][:,j] & (np.arange(len(guess))>=20)
                fits.append(rms(guess[keep]-z['feedback_nm'][keep,j]))
            per[key][str(shift)] = fits
    # Independently verify the discrete formula on actual GPU torque traces.
    meta,d = open_suite('jump_refit')
    err = []
    for i,case in enumerate(meta['cases']):
        for j in range(4):
            pred = response_prediction(d['req'][:,i,j],dly[j]+case['hip_delay_delta_ms'],tau[j])
            err.append(np.max(abs(pred[50:]-d['drive'][50:,i,j])))
    assert max(err)<.001,max(err)
    groups = dict(night=JUMPS[:8]+['N06','N08','N09','N10','N13'],other_jumps=['M02','M03','D01','D06'],
                  candidates=CANDIDATES,review=['S10'])
    curves = {}
    for name,ids in groups.items():
        curve = []
        for shift in sweep:
            rmse = np.array([per[k][str(shift)] for k in ids])
            curve.append(dict(offset_ms=shift,rmse_median_nm=np.median(rmse),per_axis_nm=np.median(rmse,0)))
        curves[name] = dict(ids=ids,values=curve,best=min(curve,key=lambda item:item['rmse_median_nm']))
    return dict(per_trial=per,curves=curves,delay_ms=dly,tau_ms=tau,skip_first_ms=100,verified_max_nm=max(err))


def prior_step_checks():
    root = Path('artifacts/fudan_ppo_step/20261216-sysid4400-handoff-1720/v19')
    info = {}
    for name in ('nominal','extra','refit','dr'):
        path = root/name/'metrics.json'
        past = read(path)
        assert past['policy']['sha256']==sha(PT['step']) and past['walk']['sha256']==sha(PT['walk'])
        assert past['optimizer_updates']==0 and len(past['rows'])==past['stats']['n']
        part = {}
        for mode,speed in sorted({(r['group'],r['speed']) for r in past['rows']}):
            subset = [r for r in past['rows'] if r['group']==mode and r['speed']==speed]
            item = dict(n=len(subset),group=mode,cmd=speed,
                        near_median=percentile([r['near_speed'] for r in subset if r['near_speed'] is not None]))
            for field in ('in_band','crossed','switched','complete','practical','research','practical_in_band'):
                item[field]=sum(row[field] for row in subset)
            part[mode+'_'+str(speed)] = item
        info[name]=dict(file=str(path),sha256=sha(path),stats=past['stats'],groups=part,archived_only=True)
    return info


def stage3():
    measured = read(REAL)['trials']
    ver = read(VERIFY)
    assert identities()==ver['models']
    audits = {k:read(OUT/(k+'_audit.json')) for k in ('jump','step','paired','sensitivity')}
    for a in audits.values():
        assert a['pt_sha256']=={k:x['pt_sha256'] for k,x in ver['models'].items()}
        assert a['weights_unchanged'] and a['state_before']==a['state_after']==audits['jump']['state_before']
        assert a['optimizer_updates']==0 and a['inference_only']
    result = dict(backend='mujoco_warp_gpu',weights=ver['models'],audits=audits,optimizer_updates=0,
                  all_finite=True,weights_verified=True,response_sensitivity=response_check())
    for key in ('jump','step','paired'):
        result[key]={}
        for plant in ('nominal','refit'):
            if key=='jump':
                group = compare_jump(plant,measured)
            else:
                group = compare_step(plant,measured,paired=key=='paired')
            result[key][plant] = group
    for variant in ('spring','lag4'):
        result['jump'][variant]=compare_jump(variant,measured)
    result['total_worlds'] = sum(len(v['rollouts']) for k in ('jump','step','paired') for v in result[k].values())
    result['prior_step_evidence']=prior_step_checks()
    result['jump_real15']=summary([measured[k] for k in JUMPS[:-2]])
    for value in result['jump'].values():
        value['median_absolute_paired_error']={key:np.median([abs(np.array(value['pairs'][k]['sim_minus_real'][key]))
                   for k in JUMPS[:-2]],axis=0) for key in value['pairs']['N11']['sim_minus_real']}
    dump(SIM,result)
    print('Warp paths checked',result['total_worlds'],flush=True)


BLUE = '#135f86'
ORANGE = '#c85424'
TEAL = '#128170'
PURPLE = '#7654a0'
GRAY = '#627487'
INK = '#142f42'
GOLD = '#d79814'


def plot_style():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.labelcolor':INK,'axes.edgecolor':'#b3c5cf','axes.titlecolor':INK,'axes.titleweight':'bold',
                         'axes.titlelocation':'left','axes.titlepad':11,'text.color':INK,
                         'xtick.color':GRAY,'ytick.color':GRAY,'axes.axisbelow':True,
                         'grid.color':'#dce5ea','grid.linewidth':.7,'legend.frameon':False,
                         'xtick.major.size':0,'ytick.major.size':0,'axes.grid':True,'axes.grid.axis':'y'})
    return plt


def plot_frame(plt,shape,title,subtitle,size=(14,8.4),top=.82):
    fig,ax = plt.subplots(*shape,figsize=size)
    fig.subplots_adjust(left=.07,right=.975,top=top,bottom=.095,wspace=.18,hspace=.42)
    fig.text(.035,.943,title,fontsize=19,weight='bold')
    fig.text(.035,.897,subtitle,fontsize=11,color=GRAY)
    return fig,ax


def save_fig(plt,fig,name,note):
    fig.text(.035,.024,note,fontsize=10,color=GRAY)
    fig.savefig(PLOTS/(name+'.png'),dpi=155,facecolor='white')
    plt.close(fig)


def jump_plots(plt,r):
    fig,axes = plot_frame(plt,(2,2),'实测 Jump   /   左右腿最短的一拍与保持时间',
        '横轴为首次采用 Jump 后的时间（ms）   ·   纵轴为髋轴至轮轴长度（mm）   ·   实线为左腿，虚线为右腿，圆点标出同拍最短值')
    for ax,k in zip(axes.flat,KEY+['N13']):
        z = real_array(k)
        t = (z['pd_ns']-z['start_ns'])*1.e-6
        v = r[k]['leg']
        for lo,hi,color in ((0,v['air_ms'],'#f8edd5'),(v['air_ms'],v['land_ms']-50,'#dff2eb'),
                            (v['land_ms']-50,r[k]['core_ms'],'#e7eef7')):
            ax.axvspan(lo,hi,color=color,alpha=.67,zorder=-3)
        for y in (160,180):
            ax.axhline(y,color=GRAY,ls=':',lw=1)
        for j,color in enumerate((BLUE,ORANGE)):
            ax.plot(t,z['leg_m'][:,j]*1000,ls=['-','--'][j],color=color,lw=2.2)
            ax.scatter(v['tuck_ms'],v[['L_mm','R_mm'][j]],s=44,zorder=4,ec='white',color=color)
        ax.axvline(v['land_ms'],color=GRAY,lw=1,ls='--')
        ax.set_title(f"{k}    双腿 {v['both_mm']:.1f} mm    ·    ≤180 mm 连续 {v['longest180_ms']} ms    ·    左右差 {v['gap_mm']:.1f} mm",fontsize=12)
        ax.set(xlim=(0,765),ylim=(115,385),yticks=[120,160,180,240,300,360],xticks=np.arange(0,751,100))
    save_fig(plt,fig,'jump_phases_key_trials','浅黄为蹬伸，浅绿为收腿搜索窗，浅蓝为落地缓冲。灰竖线是估计承重确认时刻。腿长无法给出真实跳高。')

    fig,axes = plot_frame(plt,(2,2),'实测 Jump   /   N11 四髋力矩跟随',
        '蓝色为限幅后请求，橙色为髋反馈，灰虚线为请求按互相关峰值右移。红点为达到 ±40 N·m 的请求。横轴为 ms，纵轴为 N·m。')
    k='N11'
    z=real_array(k)
    t=(z['pd_ns']-z['start_ns'])*1.e-6
    for j,(ax,motor) in enumerate(zip(axes.flat,HIPS)):
        h = r[k]['torque']['hips'][motor]
        fit = h['lag']
        q = z['request_nm'][:,j]
        valid = z['feedback_nm_valid'][:,j]
        ax.axvspan(r[k]['leg']['air_ms'],r[k]['leg']['land_ms']-50,color='#e6f4ef',zorder=-3)
        ax.step(t,q,where='post',lw=1.4,color=BLUE)
        ax.plot(t+fit['lag_ms'],q,lw=1.2,color=GRAY,ls='--')
        ax.plot(t[valid],z['feedback_nm'][valid,j],lw=2.,color=ORANGE)
        mark = abs(q)>=39.999
        ax.scatter(t[mark],q[mark],s=18,color='#b32b2b',zorder=5)
        ax.set_title(f"{motor}    滞后 {fit['lag_ms']} ms    ·    对齐后误差 {fit['rmse_nm']:.2f} N·m    ·    限幅 {h['sat_ms']} ms",fontsize=12)
        ax.set(xlim=(0,750),ylim=(-46,46),yticks=range(-40,41,20))
    delays = np.median([r[key]['features']['lag_ms'] for key in JUMPS],axis=0)
    save_fig(plt,fig,'jump_hip_torque_lag','17 跳全核心滞后中位数（LF / LB / RF / RB）为 '+' / '.join(f'{v:g}' for v in delays)
             +' ms。浅绿色为收腿窗。滞后含采样、传输和执行器响应。')


def step_plot(plt,r):
    fig,axes = plot_frame(plt,(4,2),'实测 Step   /   碰沿、卸载与手动交接',
        '相对首次采用 Walk（s）   ·   左列为前进指令与双轮换算（m/s），右列为原始俯仰（°）   ·   红线为 Walk 首拍，灰虚线为拨杆离开上档',
        (15,11),.835)
    fig.subplots_adjust(hspace=.62,wspace=.12)
    for row,k in enumerate(STEPS):
        z = real_array(k)
        t = (z['context_ns']-z['walk_ns'])*1.e-9
        m = t>=-r[k]['core_ms']*.001-.0001
        x = r[k]
        times = {name:(v-x['event_ms']['walk'])*.001 for name,v in x['event_ms'].items() if v is not None}
        a,b = axes[row]
        a.plot(t[m],z['context_velocity'][m,4:].mean(1)*RADIUS,color=TEAL,lw=1.6)
        a.step(t[m],z['context_vx'][m],where='post',color=BLUE,lw=2)
        a.set(xlim=(-3.25,.5),ylim=(-1.5,3.9),yticks=[-1,0,1.5,3])
        a.set_title(f"{k}   {'仅核对' if k=='S10' else '候选'}    ·    碰沿前 100 ms 指令 {x['edge100_cmd_mps']:.2f}，轮速换算 {x['edge100_wheel_proxy_mps']:.2f}",fontsize=11)
        a.scatter(times['adopted_zero'],0,color=BLUE,s=33,ec='white',zorder=7)
        b.plot(t[m],z['context_roll_pitch_deg'][m,1],color=INK,lw=2)
        b.set(xlim=(-1.15,1.02),ylim=(-14,46),yticks=[-10,0,10,20,30,40])
        b.set_title(f"连续承重最高 {x['streak_max']} 拍    ·    切回前峰值 {x['pitch']['deg']:.1f}°    ·    后 0.5 s 峰值 {x['walk_first']['pitch']['deg']:.1f}°",fontsize=11)
        for ax in (a,b):
            ax.axvspan(times['edge'],times['unload'],color='#fae6bd',alpha=.6,zorder=-2)
            ax.axvspan(times['unload'],times.get('reload',0),color='#f5d7ca',alpha=.8,zorder=-2)
            if 'reload' in times:
                ax.axvspan(times['reload'],0,color='#d4ece5',alpha=.85,zorder=-2)
            ax.axvline(times['lever'],color=GRAY,ls=':',lw=1)
            ax.axvline(0,color=ORANGE,lw=1.6)
            ax.axhline(0,color='#9bacb4',ls='--',lw=.7)
        if k=='S01':
            a.scatter((x['imu_age_max_at_ms']-x['core_ms'])*.001,0,s=60,marker='x',color=ORANGE,zorder=5)
            a.text(-3.1,2.7,'×  IMU 年龄 7.04 ms',fontsize=10,color=ORANGE)
        b.scatter(x['walk_first']['pitch']['at_ms']/1000,x['walk_first']['pitch']['signed_deg'],color=ORANGE,s=35,zorder=5)
    save_fig(plt,fig,'step_handoff_timeline','蓝线为指令，绿线为双轮平均角速度乘 0.0525 m，不能当作地速。浅黄始于碰沿估计，浅橙为卸载，浅绿始于重新承重。S10 未记录重新承重。')


def compare_plots(plt,r,sim):
    fig,axes = plot_frame(plt,(2,2),'Jump   /   实测与同指令冻结回放',
        '深蓝为实测，绿色为拟合底座，金色为名义底座。每个实测编号配三组 GPU 初态，取中位数。灰区的 M02、M03 缺策略，只画实测。',(15,8.5))
    keys = JUMPS
    a = np.arange(len(keys))
    for ax,(metric,heading) in zip(axes.flat,[('both_mm','双腿同拍最短值（mm）'),('longest180_ms','同时 ≤180 mm 最长连续时长（ms）'),
                                              ('sat_pct','全核心四髋请求限幅率（%）'),('preland_avg_mm','承重确认前 50 ms 平均腿长（mm）')]):
        ax.axvspan(14.5,16.5,color='#eff2f5',zorder=-2)
        for idx in (2.5,7.5,13.5):
            ax.axvline(idx,color='#c8d4db',lw=.8)
        for side,color,mark,dx in [('nominal',GOLD,'^',-.18),('refit',TEAL,'s',0),('real',BLUE,'o',.18)]:
            vals = ([r[k]['features'][metric] for k in keys] if side=='real' else
                    [sim['jump'][side]['pairs'][k]['sim'][metric] for k in keys[:-2]])
            ax.scatter(a[:len(vals)]+dx,vals,s=44,lw=.6,ec='white',c=color,marker=mark,zorder=4)
        if metric=='both_mm':
            ax.axhline(160,ls='--',lw=1.2,c=GRAY)
        ax.set_title(heading,fontsize=13)
        ax.set_xticks(a,keys,rotation=50,fontsize=9)
        ax.set_xlim(-.6,len(keys)-.4)
    save_fig(plt,fig,'sim_vs_real_jump_leg_torque','底座变化会影响首次触地后的弹跳。右下图严格沿用估计承重倒推窗口，部分仿真已进入压缩期。限幅率按四髋 × PD 拍计算。')

    fig,axes = plot_frame(plt,(2,2),'Step   /   提前交接会放大短时俯仰，仍有未解释的差距',
        '以切回 Walk 为零点。上排为原始等效俯仰角，下排为交接后 0.5 s 内绝对峰值。拟合底座按同一过沿状态分叉，保留动作和延迟队列。',(15,9))
    aa,bb,cc,dd = axes.flat
    for k,color in zip(CANDIDATES,[BLUE,ORANGE,PURPLE]):
        z=real_array(k)
        t=(z['context_ns']-z['walk_ns'])*1.e-9
        aa.plot(t,z['context_roll_pitch_deg'][:,1],lw=2,color=color,label=k)
    aa.set_title('实测候选   /   切回前已出现大俯仰',fontsize=12)
    aa.legend(ncol=3,fontsize=10,loc='upper left')
    meta,d=open_suite('paired_refit')
    gates=[3,8,18,30]
    colors=[ORANGE,GOLD,TEAL,BLUE]
    times=np.arange(-100,200)*.005
    for i,(g,color) in enumerate(zip(gates,colors)):
        data=[]
        for j,c in enumerate(meta['cases']):
            if c['arm']=='gate' and c['gate']==g and d['switch_tick'][j]:
                at=2*d['switch_tick'][j]
                if d['valid'][:,j].sum()*2>=at+200:
                    data.append(d['angles'][at-100:at+200,j,1])
        if data:
            bb.plot(times,np.median(data,0),color=color,lw=2,label=f'{g} 拍')
    for ax in [aa,bb]:
        ax.axvline(0,c=GRAY,ls='--')
        ax.axvspan(0,.5,color='#f5ede2',alpha=.65,zorder=-2)
        ax.set(xlim=(-.5,1.),ylim=(-14,46),ylabel='俯仰（°）',xlabel='相对 Walk（s）')
    bb.legend(ncol=4,fontsize=10,loc='upper left')
    bb.set_title('拟合底座   /   分拍数的时序中位线',fontsize=12)
    for j,plant in enumerate(('nominal','refit')):
        group=sim['paired'][plant]['groups']
        cc.plot(range(4),[group['g'+str(g)]['median']['walk500_pitch'] for g in gates],marker='o',
                color=[GOLD,TEAL][j],lw=2.4,label=['名义','拟合'][j])
    cc.set_xticks(range(4),[f'{g} 拍' for g in gates])
    cc.set(ylabel='峰值中位数（°）',ylim=(0,10))
    cc.axhline(5,color=GRAY,ls=':')
    cc.legend(ncol=2,loc='upper right')
    cc.set_title('同状态分叉   /   交接门槛与俯仰',fontsize=12)
    for j,k in enumerate(CANDIDATES):
        n=r[k]['streak_max']
        for m,(color,label,value) in enumerate([
            (BLUE,'实测',r[k]['walk_first']['pitch']['deg']),
            (TEAL,'按相同拍数切换',sim['paired']['refit']['groups']['g'+str(n)]['median']['walk500_pitch']),
            (PURPLE,'按实测相对时刻切换',sim['step']['refit']['groups'][k+'manual']['median']['walk500_pitch'])]):
            at=j+(m-1)*.24
            dd.bar(at,value,width=.215,color=color,label=label if j==0 else None)
            dd.text(at,value+.6,f'{value:.1f}',ha='center',fontsize=10)
    dd.set_xticks(range(3),[f"{k}  ·  {r[k]['streak_max']} 拍" for k in CANDIDATES])
    dd.set(ylabel='俯仰峰值（°）',ylim=(0,54))
    dd.legend(loc='upper center',ncol=3,fontsize=9)
    dd.set_title('实测与拟合底座   /   两种手动切换近似',fontsize=12)
    fig.subplots_adjust(hspace=.51)
    save_fig(plt,fig,'sim_vs_real_step_pitch','实测拍数取 v22 的最长连续计数，仿真取严格目标面承重，两者不等价。时刻对照按近沿后归零与切模时间近似，不能确认真实登台。')


def plots():
    plt = plot_style()
    trials = read(REAL)['trials']
    jump_plots(plt,trials)
    step_plot(plt,trials)
    compare_plots(plt,trials,read(SIM))


def wheel_near_switch(t,w,q):
    out = {}
    for key,lo,hi in [('before',-100,0),('after',0,100)]:
        m = (t>=lo-.1)&(t<hi-.1)
        if m.sum()<20:
            continue
        s = w[m]
        u = q[m]
        out[key] = dict(speed_median_rad_s=np.median(s,0),peak_abs_rad_s=np.max(abs(s),0),
                        sat_pct=np.mean(abs(u)>=3.8999)*100,
                        high_positive_power_pct=np.mean((s*u>0)&(abs(s)>=55.768319593))*100)
    return out


def step_switch_check(key,z):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    step = ort.InferenceSession(str(RAW/'models/step/policy.onnx'),opt,providers=['CPUExecutionProvider'])
    cmd = read(RAW/'models/jump/interface.json')['control']
    center = np.array(cmd['nominal_leg_positions'])
    cap = list(tools('replay').lines(RAW/table('index.csv')[key]['relative_path']/'capture.csv.gz'))
    m = np.searchsorted(z['context_ns'],z['walk_ns'])
    k = z['context_pd_to_policy'][m]
    obs,hist = z['context_obs'],z['context_obs_history']
    assert np.array_equal(hist[k,:100],hist[k-1,25:])
    assert np.array_equal(obs[k,19:],z['context_actions'][k-1])
    alt = step.run(None,dict(obs=obs[k:k+1],obs_history=hist[k:k+1]))[0][0]
    lim = np.array([40.]*4+[3.9]*2)
    def pd(i,action):
        q = np.array([float(cap[i]['pd_position_'+str(j)]) for j in range(4)])
        v = np.array([float(cap[i]['pd_velocity_'+str(j)]) for j in range(6)])
        u = action[ORDER]
        total = np.r_[20*(center+np.clip(.5*u[:4],-3.14,3.14)-q)-v[:4],.1*(np.clip(u[4:]*10,-150,150)-v[4:])]
        return SIGNS*np.clip(total,-lim,lim)
    real = z['context_request_nm']
    err = max(abs(pd(i,z['context_actions'][z['context_pd_to_policy'][i]])-real[i]).max() for i in range(m-10,m+20))
    assert err<1.e-4
    alternative = pd(m,alt)
    delta = real[m]-alternative
    return dict(actual_walk_nm=real[m],previous_step_nm=real[m-1],step_same_input_nm=alternative,
                walk_minus_step_nm=delta,hip_max_delta_nm=abs(delta[:4]).max(),pd_check_max_nm=err,
                history_preserved=True,first_walk_cmd=obs[k,6:9]/[2,.25,5],
                wheels=wheel_near_switch((z['context_ns']-z['walk_ns'])*1.e-6,
                                         z['context_velocity'][:,4:],real[:,4:]))


def fmt(v,places=2,signed=False):
    if v is None:
        return '—'
    if isinstance(v,(list,tuple,np.ndarray)):
        return '/'.join(fmt(x,places,signed) for x in v)
    val = float(v)
    if abs(val)<.5*10**-places:
        val = 0.
    return format(val,('+' if signed else '')+'.'+str(places)+'f')


def cells(xs):
    return '| ' + ' | '.join(str(x) for x in xs) + ' |'


def mdtable(lines,headers,rows):
    lines.extend(['',cells(headers),cells(['---']*len(headers))])
    for row in rows:
        assert len(row)==len(headers),(headers,row)
        lines.append(cells(row))
    lines.append('')


def captions(lines,file,caption):
    lines.extend(['',f'![{caption}](plots/{file}.png)',''])


def report_intro(lines,v,r,s):
    intro = f"""# 旧车 40 N·m 跳跃与上台诊断

2026-12-17　·　Walk 4400 / Jump 5500 / Step v19 3300　·　分支 `26_wheelleg`　·　仅离线复算和冻结 GPU 回放

**Jump 优先补短响应工况，Step 优先控制交接状态。** 重点三跳的保持时间已能在拟合底座上复现。主要偏差出现在其他跳的保持时间、左右差及接地前后的姿态。Step 切回前俯仰已经很大，提前切模会使情况变差，仍解释不了全部实测峰值。没有证据支持提高髋限矩。

| 决策用指标 | 实机 | 拟合底座 GPU | 解读 |
| --- | --- | --- | --- |
| Jump 重点三跳，双腿最短 / ≤180 mm 最长持续 | 160.8 mm / 65 ms | {s['jump']['refit']['groups']['highlights']['median']['both_mm']:.1f} mm / {s['jump']['refit']['groups']['highlights']['median']['longest180_ms']:.0f} ms | 重点组经过筛选，不能代替总体 |
| Jump 有策略的 15 跳，同上 | 174.5 mm / 35 ms | {s['jump']['refit']['groups']['matched15']['median']['both_mm']:.1f} mm / {s['jump']['refit']['groups']['matched15']['median']['longest180_ms']:.0f} ms | 真机保持更短 |
| Jump 15 跳，四髋请求限幅率 | 3.83% | {s['jump']['refit']['groups']['matched15']['median']['sat_pct']:.2f}%，等实测时长为 {s['jump']['refit']['groups']['matched15']['extra_medians']['same_duration_sat_pct']:.2f}% | 交接时刻会改变分母 |
| Step 三候选，切回前 / 后 0.5 s 俯仰峰中位数 | 23.84° / 37.81° | {s['paired']['refit']['groups']['g30']['median']['edge_to_walk_pitch_deg']:.2f}° / {s['paired']['refit']['groups']['g30']['median']['walk500_pitch']:.2f}° | 仿真需连续 30 拍严格承重，实测均为手动 |
| 复算及仿真完整性 | 21 段，4,764 核心 PD 拍 | {s['total_worlds']} 条诊断路径，0 次更新 | 有限性检查通过，含失败和未触发样本 |

**读表约定**　PD 是每 5 ms 把策略目标换成电机请求的控制器。策略每 10 ms 输出一次动作，物理积分为 1 ms。四髋顺序一律为 LF / LB / RF / RB，即左前、左后、右前、右后。峰指绝对峰值，另标正负的列除外。分组取逐段或逐条轨迹的中位数，保留原始精度计算后再显示。仿真与实机的差均为仿真减实机。所有百分数之差用百分点。

## 1　交接包、复算及身份

[交接说明](raw_handoff/{NAME}/数据说明.md) · [选段清单](raw_handoff/{NAME}/选段清单.csv) · [复算明细](stage1_verify.json) · [自带 replay 输出](replay.log) · [自带 leg_metrics 输出](leg_metrics.log)

- ZIP SHA-256 为 `{v['zip_sha256']}`，与指定值一致。解压后 {v['raw_files_equal_to_zip']} 个文件逐字节等于压缩包，未执行重建。
- 21/21 段通过。核心 PD 提交 4,764/4,764，拒帧 0。19 段共 2,232 个核心独立动作，历史衔接最大误差 0，含上下文 ONNX 最大误差 {v['max_onnx_error']:.12g}（N04），小于 1e−5。M02/M03 不运行策略比对。
- `checks.csv` 所有可比字段最大差为 {v['max_checks_delta']:g}。17 跳的 `leg_metrics.calc` 逐项复算通过，补算蹬伸、极小值和预伸后，对 `tuck.csv` 最大长度差 {v['max_tuck_delta_mm']:.5f} mm，持续时长差 0。逐列差见 JSON 的 `trials.<编号>.checks_csv_delta` 与 `tuck_csv_delta`。
- **模型文件名修正**　Jump 导出说明和两份 `interface.json` 的源权重指纹对应 `model_final.pt`。同目录 `model_5500.pt` 实际 SHA-256 为 `{v['models']['jump']['numbered_file']['sha256']}`。两文件迭代数、配方、控制周期与 {v['models']['jump']['numbered_file']['identical_model_tensors']} 个模型张量逐个相同。本次加载导出清单指向的 `model_final.pt`，保留两者的真实文件哈希。
"""
    lines.append(intro)
    mdtable(lines,['模型','包内与仓内 ONNX SHA-256','实际加载 PT SHA-256','GPU 对保存动作最大差'],
            [(name+' '+str(m['iterations']),f"`{m['onnx_sha256']}`",f"`{m['pt_sha256']}`",
              f"{s['audits']['jump']['pt_vs_saved_action'][name]['max_abs_error']:.3e}") for name,m in v['models'].items()])
    for name,m in v['models'].items():
        lines.append(f"- {name} 用 `{m['pt']}`，对应 `{m['export_dir']}/policy.onnx`。")
    lines.append('\n每行的动作数仅含核心，CAN 与 ONNX 完整核验覆盖各包自带窗口。相邻 Walk 有重叠，不跨段加总窗口行数。')
    rows = []
    for k in JUMPS+STEPS:
        check = v['trials'][k]
        x = check['replay']
        val = x['max_error']
        mm = max((abs(x) for n,x in check.get('tuck_csv_delta',{}).items() if n.endswith('_mm')),default=None)
        rows.append([k, f"{x['submitted']}/{x['pd']}",x['policies'],x['can_rejected'],fmt(x['history_err'],1),
                     '—' if val is None else f'{val:.4e}',fmt(mm,4),fmt(x['imu_max_ms'],4),fmt(x['sensor_same'],0),'通过'])
    mdtable(lines,['段','提交/PD','动作','拒帧','历史差','ONNX 最大差','最大腿长差 mm','IMU 最老 ms','传感重复','复算'],rows)
    lines.append("""## 2　实机信号

[逐拍统计与分相位原始数字](stage2_real_diag.json) · [原始逐跳收腿表](raw_handoff/"""+NAME+"""/tuck.csv)

**边界与单位**　只取 `context_is_core` 和 `pd_ns` 一致的半开核心区间，首次有效 PD 采用即 0 ms，首个 Walk PD 不计在内。前后 Walk 只描述起始状态和恢复。全部实机均为直连 SocketCAN、D16、DM20，髋反馈期限 20 ms。Jump 输出倍率 1.0，髋请求上限 ±40 N·m，MIT 软件范围 ±54 N·m，轮请求上限 ±3.9 N·m。

**相位**　以每个 10 ms 周期的 +5 ms PD 拍对齐策略时钟，按绝对微秒戳复算左右支撑估计均值小于 35 N 连续 30 ms、高于 35 N 连续 50 ms。17 跳均复现交接包的离地与承重拍。蹬伸段从 Jump 开始至离地确认前，收腿段从离地确认至承重确认前 50 ms，剩下至 Walk 为落地缓冲。动力学分段左闭右开。腿长计算严格调用包内函数，搜索含右端点，在两侧较长腿最短的同一拍读取 L、R、双腿值与差。蹬伸峰取起点至离地确认后 10 ms 内双腿平均最大值，预伸取承重确认前 50 ms 最近一拍。滤除晚期压缩的效果会随承重信号变化。

**动力学**　每髋绝对请求 ≥39.999 N·m 计限幅，四髋限幅率为限幅电机拍数除以 4 × PD 拍数。任髋率按至少一髋限幅的 PD 拍统计。持续时长以样本数 × 5 ms 表示。RMS 即均方根，用来衡量整段出力强度。滞后取同一相位内请求在前、反馈在后，0 至 50 ms 每 5 ms 的归一化互相关最大点。每档只配对有效重叠区，至少 8 对且不少于半段。RMSE 是对齐后请求与反馈差的均方根，不扣零偏或调增益。短窗低相关和搜索端点不用于硬件辨识。

**数据映射**　电机顺序 LF/LB/RF/RB/LW/RW，CSV 后缀 lf/lr/rf/rr/lw/rw。网络顺序 lf0/lf00/lfwheel/rf0/rf00/rfwheel，按下标 0/1/3/4/2/5 重排。通过目标、PD、裁剪后再按物理轴符号 +/+/−/−/+/− 换算。包中 request 与 feedback 已是物理轴，不重复变号。只使用 `feedback_nm_valid` 为真的髋反馈，轮列均为 NaN。轮速代理取两轮物理正向角速度平均乘 0.0525 m，仅作工况比较。原始 IMU 欧拉角与策略坐标分开处理。

### 2.1　Jump 分组""")
    rows=[]
    for label,key in [(k,k) for k in GROUPS]+[('17 跳全部','jump_all'),('有策略 15 跳','jump_policy15'),
                                             ('零偏航 9 跳','jump_zero_yaw'),('夜间转向 4 跳','night_turn')]:
        g=r['groups'][key]
        m=g['median']
        rows.append([label,g['n'],*[fmt(m[n],d) for n,d in [('extension_mm',1),('both_mm',1),('gap_mm',1),('longest180_ms',1),
                     ('both170_ms',1),('both160_ms',1),('preland_avg_mm',1),('sat_pct',2),('roll_peak',2),('pitch_peak',2)]]])
    mdtable(lines,['组','跳','蹬伸 mm','双腿 mm','差 mm','≤180 最长 ms','≤170 累计 ms','≤160 累计 ms','预伸 mm','四髋 %','横滚 °','俯仰 °'],rows)
    captions(lines,'jump_phases_key_trials','N11、N05、N03 与 N13 的双侧时序')


ZH = dict(push='蹬伸',tuck='收腿',landing='缓冲',approach='接近',edge='碰沿',unloaded='卸载',loaded='承重')


def real_tables(lines,r):
    trials=r['trials']
    lines.append("""### 2.2　17 跳逐段腿长与确认时刻

长度均为 mm。前 100 为触发前 100 ms 双腿均值。L/R 为同拍，分侧极小各自搜索，Δt 是左右最短时刻差。""")
    rows=[]
    for k in JUMPS:
        x=trials[k]
        z=x['leg']
        rows.append([k,fmt(x['pre100_avg_leg_mm'],1),fmt(z['initial_avg_mm'],1),fmt(z['extension_mm'],1),
                     fmt([z['L_mm'],z['R_mm']],1),fmt(z['both_mm'],1),fmt(z['gap_mm'],1),
                     fmt([z['L_min_mm'],z['R_min_mm']],1),fmt(z['lag_ms'],0),fmt(z['shrink_mm'],1),fmt(z['preland_avg_mm'],1)])
    mdtable(lines,['段','前 100','首拍','蹬伸','L/R','双腿','差','分侧极小','Δt ms','缩短','预伸'],rows)
    rows=[]
    for k in JUMPS:
        x=trials[k]
        z=x['leg']
        rows.append([k,*[fmt(z[k],0) for k in ('ext_t_ms','air_ms','tuck_ms','land_ms','air_to_land_ms')],
                     fmt(x['core_ms'],0),fmt(x['land_to_walk_ms'],0),
                     *[fmt([z[f'longest{th}_ms'],z[f'both{th}_ms']],0) for th in (180,170,160)]])
    mdtable(lines,['段，ms','蹬伸峰','离地','同拍最短','承重','离地至承重','回 Walk','承重至回切','≤180 最长/累计','≤170 最长/累计','≤160 最长/累计'],rows)
    lines.append("""N11 的 159.8 mm 出现在 +295 ms，同时 ≤160 mm 只有 5 ms。N05 同拍差 2.7 mm，左右各自极小却错开 10 ms。N13 零偏航仍出现 27.1 mm 左右差，D06 跳前有运动且起始双腿均长 267.0 mm。两者都保留在统计中并标为边界。""")
    lines.append('\n### 2.3　姿态峰值与 Walk 恢复\n')
    lines.append('角度列为原始 IMU。峰值格式为带符号角度 @ 核心相对毫秒，括号为相位。恢复窗为切回后 [0.5,1.0) s，截短窗不补齐。轮速列给左右中位数，末列用于识别主动转向或再移动。')
    rows=[]
    for k in JUMPS+STEPS:
        x=trials[k]
        w=x['walk_recovery']
        def peak_cell(a):
            return f"{fmt(a['signed_deg'])} @ {fmt(a['at_ms'],0)}（{ZH[a['phase']]}）"
        rows.append([k,fmt(x['pre100_wheel_proxy_mps']),fmt(x['peak_yaw_cmd']),peak_cell(x['roll']),peak_cell(x['pitch']),
                    w['coverage_ms'],fmt(w['median_deg']),fmt([w['roll']['deg'],w['pitch']['deg']]),
                    fmt(w['wheel_median_rad_s'],1),fmt([w['vx_max_abs'],w['yaw_max_abs']])])
    mdtable(lines,['段','起跳/启动前代理 m/s','偏航峰 rad/s','横滚 °','俯仰 °','覆盖 ms','恢复中位 R/P °','恢复峰 R/P °','轮 L/R rad/s','指令峰 v/ω'],rows)
    lines.append('17 跳横滚和俯仰峰都落在缓冲段。恢复窗口只有 11/17 跳完整，缺口出现在 '+ '、'.join(r['partial_walk_recovery'])+'。N13 回切后该窗横滚中位数 −0.70°，期间仍有转向。N05 后续也在转向。不可把这些状态当作静止回零标定。')
    lines.append('\n### 2.4　四髋跟随与限幅\n')
    rows=[]
    for k in JUMPS+STEPS:
        x=trials[k]
        tor=x['torque']
        m=x['features']
        rows.append([k,fmt([tor['request_peak_nm'],tor['request_rms_nm']]),fmt([tor['feedback_peak_nm'],tor['feedback_rms_nm']]),
                     fmt(tor['sat_pct']),fmt(tor['any_hip_pct']),fmt([tor['any_hip_ms'],tor['longest_any_hip_ms']],0),
                     fmt(m['lag_ms'],0),fmt(m['raw_rmse_nm'],1),fmt(m['rmse_nm'],1),fmt(x.get('feedback_age_ms_median'))])
    mdtable(lines,['段','请求峰/RMS N·m','反馈峰/RMS N·m','四髋 %','任髋 %','任髋总/最长 ms','四髋滞后 ms','原 RMSE','对齐 RMSE','反馈年龄中位 ms'],rows)
    lines.append('全 17 跳四髋共 429/10,104 拍达到限幅，合并率 4.25%，逐跳中位数 3.83%。任髋都算的逐跳中位数为 10.81%。N13 反馈峰 42.45 N·m 只说明上报值高于请求限幅，不能据此判断指令越限或轴上真值。完整的分相位、分电机数据在附表 A。')
    rows=[]
    for ph,cn in [('push','蹬伸'),('tuck','收腿'),('landing','缓冲')]:
        vals=[trials[k]['phases'][ph]['torque'] for k in JUMPS]
        n=sum(q['sat_n'] for q in vals)
        den=sum(q['n_pd'] for q in vals)*4
        by_axis=np.sum([[q['hips'][k]['sat_n'] for k in HIPS] for q in vals],axis=0)
        rows.append([cn,f'{n}/{den}',fmt(by_axis,0),fmt(100*n/den),
                     *[fmt(np.median([q[field] for q in vals])) for field in
                       ['sat_pct','any_hip_ms','request_peak_nm','request_rms_nm','feedback_peak_nm','feedback_rms_nm']]])
    mdtable(lines,['相位','限幅/髋拍','按四髋分布','合并 %','中位 %','任髋总 ms','请求峰','请求 RMS','反馈峰','反馈 RMS'],rows)
    captions(lines,'jump_hip_torque_lag','N11 分髋力矩对齐')
    lines.append("""### 2.5　IMU 偏斜旁证

[原始偏斜统计](raw_handoff/"""+NAME+"""/偏斜组仅统计.csv) 只有汇总数字。先按跳前 `roll_before` 筛选，末行 9d621e0c 的第 14 跳跳前为 +0.096°，触发时却为 −5.30°，单列后还剩 12 段符合负基线。""")
    rows=[]
    for key,label in [('same_session_N13_trials','同会话 N01–13'),('zero_yaw_N9','其中零偏航'),('negative_baseline12','负基线 12 段'),
                      ('same_session4','其中同会话 4 段'),('other_session8','其中另一会话 8 段'),('all13','旁证全 13 段')]:
        x=r['imu_bias_side_evidence'][key]
        m=x['median']
        rows.append([label,x['n'],fmt(x['min_max_roll_before'],3),fmt(m['roll_before']),
                      fmt(m['both_mm'],1),fmt(m['gap_mm'],1),fmt(m['lag_ms'],1),fmt(m['longest180_ms'],1),
                      x['any170'],fmt([m['roll_peak'],m['pitch_peak']])])
    mdtable(lines,['组','n','跳前横滚范围 °','中位 °','双腿 mm','同拍差 mm','极小时差 ms','≤180 ms','曾到 ≤170 段','峰 R/P °'],rows)
    lines.append("""最可比的同会话负偏 4 段相对 N01–13，双腿值增加 8.6 mm，≤180 mm 缩短 30 ms，左右差却从 7.9 降到 6.7 mm。负偏 12 段没有一跳同时进入 170 mm。样本选择、髋超时设置、指令及会话均可能混杂，不能据此断言 IMU 偏斜引起不对称。上述 13 段未加入主样本。""")


def real_step_tables(lines,r):
    tr=r['trials']
    lines.append("""### 2.6　Step 指令、轮速与承重时序

[上台时序原表](raw_handoff/"""+NAME+"""/上台时序.csv) 采用单调时钟。下表统一换成首次采用 Step 之后的毫秒。四段首次选择均在 −10 ms，最大前进指令均到过 1.5 m/s。碰沿、卸载、重新承重取 v22 估计，逐段核过 capture 相位。归零分为原表命令时刻和 PD 采用的模型指令时刻。""")
    rows=[]
    for k in STEPS:
        y=tr[k]
        t=y['event_ms']
        rows.append([k]+[fmt(t[a],0) for a in ['forward','reach13','edge','unload','reload','zero','adopted_zero','lever','walk']]
                    +[fmt(t['walk']-t['lever'],0),fmt(y['reload_to_walk_ms'],0)])
    mdtable(lines,['段，ms','前进','达 1.3','碰沿','卸载','再承重','原表归零','采用归零','拨杆','Walk','拨杆至 Walk','承重至 Walk'],rows)
    rows=[]
    for k in STEPS:
        y=tr[k]
        p=y['walk_first']['pitch']
        rows.append([k,fmt(y['edge100_cmd_mps']),fmt(y['edge100_wheel_rad_s'],1),fmt(y['edge100_wheel_proxy_mps']),
                     fmt(y['last50_proxy_mps']),fmt(y['at_event'].get('reload',{}).get('pitch_deg')),
                     fmt(y['pitch_last_deg']),fmt(y['last50_pitch_slope_deg_s'],1),
                     f"{fmt(p['deg'])} @ +{fmt(p['at_ms'],0)}",fmt(y['walk_late']['median_deg'])])
    mdtable(lines,['段','沿前指令 m/s','沿前轮 L/R rad/s','沿前代理 m/s','末 50 ms 代理','承重时俯仰 °','末拍俯仰 °','末 50 ms 斜率 °/s','回切后 0.5 s 峰 ° @ ms','1.2–1.5 s 中位 R/P °'],rows)
    lines.append('沿前值取碰沿前 100 ms 中位数。S12 的该窗指令仅 0.94 m/s，S10 双轮换算仅 0.81 m/s。切回前俯仰斜率为末 50 ms 的直线拟合，不等于原始陀螺仪读数。S10 后续还有前进指令。三候选记录均未提供平台真值。')
    rows=[]
    for k in STEPS:
        x=tr[k]
        rows.append([k,fmt(x['reload_to_lever_ms'],0),x['streak_max'],fmt(x['phase3_pre_lever_last_ticks'],0),
                     x['counter_resets'],x['shortfall_to_30'],fmt(x['rise_est_peak_m']*1000,1),int(x['completed']),
                     f"{fmt(x['imu_age_max_ms'])} @ {fmt(x['imu_age_max_at_ms'],0)}",
                     fmt(x['repeated_imu_ms_at'],0) or '—'])
    mdtable(lines,['段','承重至拨杆 ms','最长拍','相位 3 末拍计数','计数归零次数','离 30 差拍','抬升估计峰 mm','完成','IMU 最老 ms @ ms','传感重复 @ ms'],rows)
    lines.append('v22 的连续计数会被中断，表中列出全段最高值和最后一个承重相位采样值。S12 重新承重至拨杆经过 365 ms，连续计数只到过 8。S01 最老 IMU 样本在 +915 ms，距估计碰沿还有 1,925 ms。其余三段没有重复时刻。旧判据的全部内部条件未随包提供，不用仿真 30 拍替代板端判据，也不推断未部署的 v23 行为。')
    captions(lines,'step_handoff_timeline','Step 指令和交接时间轴')
    lines.append("""#### 第一拍换策略究竟改变多少请求

取首个 Walk 动作保存的 25 维观测、125 维历史和相同的 4 个关节角、6 个关节速度，额外用 Step 3300 ONNX 推理一次。四段前四帧及上一动作跨交接连续。按同一个真实 PD 状态和控制律还原两套请求。轮列仅比较请求。该计算只解释第一拍，不能外推后续运动。""")
    rows=[]
    for k in STEPS:
        z=tr[k]['switch_probe']
        w=z['wheels']
        rows.append([k,fmt(z['actual_walk_nm'][:4],1),fmt(z['step_same_input_nm'][:4],1),fmt(z['hip_max_delta_nm']),
                     fmt(z['actual_walk_nm'][4:]),fmt(z['step_same_input_nm'][4:]),
                     fmt([w['before']['sat_pct'],w['after']['sat_pct']],1),
                     fmt([w['before']['high_positive_power_pct'],w['after']['high_positive_power_pct']],1)])
    mdtable(lines,['段','实际 Walk 四髋 N·m','同输入 Step 四髋','最大单髋差','Walk 轮 L/R','Step 轮 L/R','轮请求限幅前/后 %','高速同向前/后 %'],rows)
    lines.append(f"""用实际动作反算切换前 10 拍至后 20 拍 PD，请求最大偏差 {max(tr[k]['switch_probe']['pd_check_max_nm'] for k in STEPS):.3g} N·m。轮比例窗各 100 ms，分母为两轮 × 20 PD 拍。高速同向取 |轮速|≥55.768 rad/s 且请求与转速同号，阈值来自 Step 接口的拟合正功率降矩起点，仅作工作区间标记。S03 切换前两轮请求已频繁限幅，切后首 100 ms 高速同向占 100%。S12 切换后轮请求限幅占 80%，同时存在最大的髋请求变化。没有轮轴力矩、抓地或滑移真值。""")


PLANT_NAMES={'nominal':'名义','spring':'只换弹簧','refit':'拟合','lag4':'拟合，髋延迟 −4 ms'}


def jump_sim_tables(lines,r,s):
    jump = s['jump']
    sim = jump['refit']
    lines.append("""## 3　冻结权重 GPU 对照

[仿真全记录索引与结果](stage3_sim2real.json) · [Jump 审计](jump_audit.json) · [Step 审计](step_audit.json) · [分叉审计](paired_audit.json) · [单因素审计](sensitivity_audit.json)

### 3.1　实际运行条件

- MuJoCo 3.11.0、Warp 1.17.0、Torch 2.14.0+cu130，RTX 4060 Laptop GPU，`cuda:0`。逐毫秒检查物理状态、力矩和控制值，逐批检查动作、观测、奖励、保存的完整轨迹。未发现 NaN/Inf 或接触容量溢出。加载前后比对阶段 1 三份 PT 哈希、网络张量摘要，冻结梯度、开启推理模式并拦截 Adam 与 AdamW。优化器调用及学习更新均为 0。
- 两种底座均实际核对 17.10 kg、质心 X 偏移 +21 mm、髋 20/1、轮 0.1/0、限矩 40/3.9 N·m。复用 `nominal_sysid` 的零宽随机范围，保留实车物理，前/后髋纯延迟 7.218/11.485 ms，时间常数 13.129/11.454 ms。时间常数描述力矩逐步跟上目标的快慢。髋有独立请求响应，绕过通用动作等待，轮保留 15 ms 动作队列与 2.713 ms 轮响应，观测延迟 3 ms。实机策略请求到首个 PD 采用约 5 ms，两条控制链未假定逐毫秒等价。
- 名义底座使用训练弹簧偏置 122.5 N 和四髋干摩擦各 1 N·m。拟合底座复用 `evaluate_sysid.identified_springs`，左右参考力 131.52/107.78 N，刚度 1821.85/3080.72 N/m，阻尼 1152.97/706.56 N·s/m，髋摩擦 1.66/1.54/1.29/1.10 N·m。弹簧上限均 250 N。主对照取既有拟合底座，同时展示名义结果。两套均为近似。
- 实测取原始欧拉角。仿真将机体重力投影反向旋转 2° 并还原横滚方向，生成实测等效角。该转换在 19 段每个策略请求时刻与原始记录的最大差 <0.001°。原生角另存于 `native`，停车门槛用原生角，回放控制输入沿用原底座。模拟髋反馈取发出本拍 PD 请求前的执行器力矩，不含 CAN 回传，等效滞后不能直接当纯延迟。
- 共 618 条路径。Jump 名义/拟合各 99，隔离弹簧/延迟各 48，Step 两底座分别 87 条独立路径、75 条同状态分叉路径。不同实验复用初态，路径总数不代表独立样本量。固定种子约束初态，GPU 碰撞并不保证跨次逐帧相同。

### 3.2　Jump 5500 与 Walk 4400

使用 `JumpEnv`、`load_jump_policy` 和 Walk 4400。固定种子 20261217、地面摩擦 0.8，从根速度 −0.12/0/+0.12 m/s 三个初态出发。零动作热步后由 Walk 闭环驱动 1.50 s，Jump 切入时固定指令高 0.26 m。记录首拍真实几何和轮速代理以检查相似程度。0.17648/0.18648 m 是实测低位 Walk 指令，0.26 m 是另一个起始对照。无外测根高，不把几何投影写成车体离地高度。

匹配组按 15 段已保存的策略命令复放末段 Walk、Jump 指令序列，若仿真跳得更久则保持末个 Jump 指令，回 Walk 重新从实测回切命令起算。五帧历史分别按 Walk 的 vx×2、Jump 的 vx×3 和各自高度编码，策略动作取自仿真闭环，未灌入逐拍实测反馈。M02/M03 仅对照最接近其初始腿长的低位静站组，不补造策略或假定偏航为零。

按 `leg_pose` 从四髋角复算同一五连杆几何。与真机使用同一个 `leg_metrics.calc` 函数、5 ms 栅格、35 N 阈值和 30/50 ms 计时。仿真输入为轮地竖直力绝对值，真机输入为控制器支撑估计。承重确认后约 200 ms 切回 Walk，仿真从 +5 ms 计时落到下一动作边界，实际间隔为 205 ms。每条累计记录 3.70 s，不含热步。
""")
    rows=[]
    for k in KEY+['N13','D06']:
        measured=r['trials'][k]
        g=sim['groups']['matched_'+k]
        u=g['extra_medians']
        rows.append([k,fmt(measured['pre_walk_height_m']*1000,2),fmt(measured['trigger_history_height_m'][-1]*1000,1),
                     fmt(measured['geometry_at_trigger_m']*1000),fmt(u['hip_wheel_projection_mm']),fmt(u['root_z_mm']),
                     fmt([measured['pre100_wheel_proxy_mps'],g['median']['pre100_wheel_proxy_mps']])])
    mdtable(lines,['触发对齐','Walk 指令 mm','Jump 指令 mm','实测投影 mm','拟合投影 mm','仅仿真根高 mm','触发前轮速代理 实/拟 m/s'],rows)
    lines.append('以上投影取两腿髋轮向量在机体竖直轴的平均投影。19 段可读髋角的实测数据，用同一几何公式复算腿长最大差 0.0059 mm。重点三跳触发投影接近，残余轮速并不完全匹配。')
    rows=[]
    for label,m in [('实测 17 跳',r['groups']['jump_all']['median']),('实测有策略 15 跳',s['jump_real15']['median']),
                    *[(PLANT_NAMES[p]+' 45 条',x['groups']['matched15']['median']) for p,x in jump.items()],
                    ('实测重点 3 跳',r['groups']['重点收腿']['median']),
                    *[(PLANT_NAMES[p]+' 重点 9 条',x['groups']['highlights']['median']) for p,x in jump.items()]]:
        rows.append([label]+[fmt(m[k],nd) for k,nd in [('initial_avg_mm',1),('extension_mm',1),('both_mm',1),('gap_mm',1),
                    ('longest180_ms',0),('both170_ms',0),('both160_ms',0),('preland_avg_mm',1),('air_to_land_ms',0),
                    ('roll_peak',2),('pitch_peak',2),('sat_pct',2)]])
    mdtable(lines,['组','首拍 mm','蹬伸','双腿','差','≤180 ms','≤170 ms','≤160 ms','预伸 mm','离至承 ms','横滚 °','俯仰 °','四髋 %'],rows)
    lines.append('对照组是每个编号各三条路径整体的中位数。下表另以每个编号先取三态中位数，再对 15 个绝对误差取中位数。越小表示该指标更贴近实测。')
    names=['extension_mm','both_mm','gap_mm','longest180_ms','preland_avg_mm','air_to_land_ms','sat_pct','roll_peak','pitch_peak']
    mdtable(lines,['底座','蹬伸 mm','双腿 mm','差 mm','≤180 ms','预伸 mm','离至承 ms','限幅百分点','横滚 °','俯仰 °'],
            [[PLANT_NAMES[p]]+[fmt(x['median_absolute_paired_error'][k]) for k in names] for p,x in jump.items()])
    lines.append("""#### 时窗口径敏感性

模拟承重需要连续满足 50 ms。轮子已经触地时，短暂卸载可推迟确认，使“承重前 50 ms”落入压缩期。为此另量首次离轮至少 20 ms 且有 >1 mm 净空后第一次轮触地。以下均为 15 × 3 路径中位数或计数。等时长限幅率只截取与各自实测 Jump 完全相同的 PD 拍数。""")
    rows=[]
    for p,x in jump.items():
        g=x['groups']['matched15']
        more=g['extra_medians']
        rows.append([PLANT_NAMES[p],fmt(more['core_ms'],0),fmt(more['first_flight_ms'],0),fmt(more['first_touch_ms'],0),
                     fmt(more['confirmation_after_touch_ms'],0),fmt(more['first_touch_leg_mm'],1),
                     fmt(more['first_peak_wheel_mm'],1),g['second_air_count'],g['tuck_after_touch_count'],
                     fmt(g['median']['sat_pct']),fmt(more['same_duration_sat_pct'])])
    mdtable(lines,['底座','核心 ms','首段离轮 ms','初触 ms','触至确认 ms','初触腿 mm','轮底峰 mm','再离轮条','最短晚于初触条','全程 %','等时长 %'],rows)
    late = [v for v in sim['rollouts'] if v['case']['real_id']=='D06']
    mm,ms = [np.median([v['first_flight_leg'][k] for v in late]) for k in ('both_mm','longest180_ms')]
    d06=sim['pairs']['D06']['sim']
    lines.append(f"""拟合底座 D06 的 {sum(v['tuck_after_first_touch'] for v in late)}/3 条路径在首次触地后才取到双腿最短值。原口径为 {d06['both_mm']:.1f} mm / {d06['longest180_ms']:.0f} ms，限制为首次触地前变为 {mm:.1f} mm / {ms:.0f} ms。实测为 207.3 mm / 0 ms。两种仿真口径都保留，不能把原算法选出的深压缩当空中动作。再离轮含弹跳及连续策略再次发力，不能据此确认二次主动起跳。轮底峰仅在 GPU 可测。""")
    captions(lines,'sim_vs_real_jump_leg_torque','17 跳及名义与拟合底座的腿长、保持、限幅和预伸')

    lines.append('#### 逐跳主对照\n\n每格为实测 / 拟合 GPU。每个 GPU 数取该命令三态中位数。M 组星号表示公共低位参考，不纳入 15 跳配对。附表 B 单列所有差值。')
    fields=[('initial_avg_mm',1),('extension_mm',1),('both_mm',1),('longest180_ms',0),('preland_avg_mm',1),
            ('roll_peak',2),('pitch_peak',2),('sat_pct',2)]
    rows=[]
    for k in JUMPS:
        pair=sim['pairs'][k]
        rows.append([k+('※' if k.startswith('M') else '')]+[fmt([pair['real'][key],pair['sim'][key]],nd) for key,nd in fields])
    mdtable(lines,['段','初长 mm','蹬伸 mm','双腿 mm','≤180 ms','预伸 mm','横滚 °','俯仰 °','四髋 %'],rows)

    lines.append("""#### 同底座触发条件

每行每套三态。静站为 Walk 与 Jump 同为零速，低速转零为 Walk 0.3、Jump 0，行进为均 0.3 m/s。偏航仅在 Jump 指令中持续施加。额外 −4° 只偏置原始横滚对应的重力投影，不修改机身姿态或陀螺仪。±2 ms 仅变髋请求纯延迟，时间常数不变。""")
    rows=[]
    for label in ('176','186','260'):
        for base,cn in [('stand','静站'),('low_to_zero','低速转零'),('moving','行进'),('yaw_plus','偏航 +2'),('yaw_minus','偏航 −2')]:
            rows.append((label+' '+cn,base+'_'+label))
    rows.extend([('176 髋 −2 ms','lag_delta_-2'),('176 髋 +2 ms','lag_delta_2'),('176 横滚 −4°','imu_minus4')])
    cols=[('initial_avg_mm',1),('both_mm',1),('longest180_ms',0),('gap_mm',1),('sat_pct',2),('roll_peak',2),('pitch_peak',2)]
    mdtable(lines,['Walk 高度档与条件','初长 mm','双腿 mm','≤180 ms','差 mm','四髋 %','横滚 °','俯仰 °'],
            [[label]+[fmt([jump[p]['groups'][key]['median'][col] for p in ('nominal','refit')],nd) for col,nd in cols] for label,key in rows])
    lines.append('上表每格为名义 / 拟合。高度档 176、186、260 分别代表 176.48、186.48、260 mm 指令。实测有策略的 15 跳在 Jump 核心内全部为零前进指令，低速与持续负偏航组用于测试敏感性，不能当实测对应样本。')


def sim_step_tables(lines,r,s):
    lines.append("""### 3.3　髋响应与滞后

仿真取每个 5 ms 区间开始时流经执行器的力矩为反馈对照。互相关结果含系统惯性、采样保持及时间戳，和底座的纯延迟参数不是同一个量。表内顺序为 LF/LB/RF/RB，RMSE 单位 N·m。""")
    rows=[]
    for label,m in [('实测 17 跳',r['groups']['jump_all']['median']),('实测重点',r['groups']['重点收腿']['median']),
                    ('拟合重点',s['jump']['refit']['groups']['highlights']['median']),
                    *[(PLANT_NAMES[k]+' 45 条',v['groups']['matched15']['median']) for k,v in s['jump'].items()],
                    ('实测 Step 候选',r['groups']['step_candidates']['median']),
                    ('拟合 Step 30 拍',s['paired']['refit']['groups']['g30']['median'])]:
        rows.append([label,fmt(m['lag_ms'],0),fmt(m['raw_rmse_nm']),fmt(m['rmse_nm']),
                     fmt([m.get(k+'_sat_pct') for k in ('push','tuck','landing')])])
    mdtable(lines,['核心','滞后 ms','原 RMSE','对齐 RMSE','蹬伸/收腿/缓冲 %'],rows)
    z=s['response_sensitivity']
    lines.append(f"""附加只读检验固定实测请求，每 5 ms 保持，按仓内 1 ms 分数延迟加一阶响应公式推进，和实际髋反馈比较。每段跳过前 100 ms 消除初始化影响，固定时间常数和增益，只改四髋共同的纯延迟偏移。离散公式与 GPU 轨迹逐轴交叉核对最大差 {z['verified_max_nm']:.3g} N·m。下表按各段各髋 RMSE 取中位数。先看 N 组，再看其他会话，S10 单列。""")
    mdtable(lines,['组，N·m']+[f'{v:+d} ms' for v in range(-6,3)],[
       [label]+[fmt(v['rmse_median_nm'],3) for v in z['curves'][k]['values']]
       for label,k in [('N 组 13','night'),('D/M 组 4','other_jumps'),('S 候选 3','candidates'),('S10','review')]])
    lines.append("""等效偏移 −4 ms 能减小上报力矩误差，放回闭环却使重点收腿变浅。真实请求至首次 PD、反馈年龄、设备内部滤波和物理响应无法分开辨识。保留原始参数和短延迟压力测试两组，不把偏移解释为已测到的电机纯延迟。

### 3.4　Step v19 3300 接 Walk 4400

复用 `eval_handoff.archived`、`TrialEnv`、`startup`、`ContactProbe` 和 `snapshot_queues`。按既有评测用 v16 固定底座夹具承载 v19 策略，未运行 v16 策略。与原夹具逐项比较第一次积分前状态。种子 440015，200 mm 台阶，距离 1.2 m，指令 1.5 m/s、偏航 0、机高 0.35 m，摩擦 0.4/0.8/0.95 × 角度 0/±10/±20°。第一只轮心到沿前 65 mm 记为近沿，和 v22 估计碰沿只近似可比。

每个 10 ms 策略拍内，十个 1 ms 子步均须双轮在目标面、越沿 ≥150 mm、通道内、接触高差在 ±15 mm 内、法向竖直分量绝对值 >0.7、力 >1 N，无轮侧及非轮接触。另核支撑射线 ±10 mm 和地形有效。连续达标后下一拍切到 Walk，前进和偏航即刻归零，0.5 s 平滑降至 0.30 m。保留历史、上一动作、物理状态与队列。训练环境 `landing_s=.1` 的越沿标记、仿真 `GATE=30` 的交接判据、v22 的连续估计计数单列。

**主对照从同一个物理状态分叉**。每套 15 个父轨迹固定 30 拍。首次达到 3/8/18 拍时复制当时的物理积分量、策略历史、控制器和传感器队列等 75 个状态字段，逐项断言相等，接着切 Walk。另在 3 拍复制后继续执行 30 拍规则，量化仅重放引起的偏差。每套 60 个分支，分叉前沿用父轨迹。因碰撞求解顺序，分叉后仍有浮点波动。独立同初态、全程各自运行的复核列在附表 C。

下表 n 固定 15。越沿为环境的 `crossed` 标记在切回之前成立，3 拍切换可能早于原 10 拍越沿标记。完整指 Walk 观察够 2.5 s 且未终止。0.5 s 峰值只用完整对应窗，未交接不记作零。末秒水平峰速仅计完整观察。末列为诊断性停车计数，使用 5 ms 原生两轴峰 ≤5°、无非轮接触、末秒连续承重、末秒 1 ms 峰速 ≤0.12 m/s，未交接或提前结束留在分母。""")
    def one_row(plant,key,g):
        m=g['median']
        return [plant, key, g['crossed'],g['switched'],g['complete'],fmt(m['edge_to_walk_pitch_deg']),fmt(m['pitch_last_deg']),
                fmt(m['walk500_pitch']),str(g['walk500_pitch_gt5'])+'/'+str(g['walk500_pitch_n']),
                fmt(m['walk_later_pitch']),fmt(m['edge_to_walk_ms'],0),fmt(m['sat_pct']),fmt(m['speed_tail_mps'],3),g['stable_proxy']]
    headers=['底座','拍','越沿','交接','完整','过沿峰 °','末拍 °','后 0.5 s 峰 °','>5°/有效','0.5–1 s 峰 °','沿至切 ms','髋 %','末速','停车']
    mdtable(lines,headers,[one_row(PLANT_NAMES[p],key[1:] if key.startswith('g') else '复制30',v['groups'][key])
              for p,v in s['paired'].items() for key in ('g3','g8','g18','g30','sham')])
    rows=[]
    for k,group in s['paired'].items():
        for label,c in group['contrasts'].items():
            rows.append([PLANT_NAMES[k],label[1:] if label!='sham' else '复制30',c['n'],c['positive'],
                         fmt(c['median_delta_switch_ms'],0),fmt(c['median_delta_deg'],2,True),fmt(c['median_abs_delta_deg'])])
    mdtable(lines,['底座','对比 30 拍','双方首窗完整对数','峰增大对数','切回时间差 ms','峰值配对差中位 °','绝对差中位 °'],rows)
    stepgroup=s['paired']['refit']['groups']['g30']
    complete=[x for x in s['paired']['refit']['rollouts'][:15] if x['speed_tail_mps'] is not None]
    on_speed=sum(abs(x['approach_body_mps']-1.5)<=.1 for x in s['paired']['refit']['rollouts'][:15])
    under=sum(x['speed_tail_mps']<=.12 for x in complete)
    lines.append(f"拟合 30 拍组近沿前机体前向均速中位 {stepgroup['median']['approach_body_mps']:.2f} m/s，命中 1.5±0.1 m/s 的有 {on_speed}/15。同区段轮速代理中位 {stepgroup['median']['edge100_wheel_proxy_mps']:.2f} m/s。实测三候选只有轮速代理，中位 1.44 m/s。核心横滚峰中位实机 4.01°、拟合 {stepgroup['median']['roll_peak']:.2f}°。拟合组末秒水平峰速中位 {stepgroup['median']['speed_tail_mps']:.3f} m/s，仅速度项过 0.12 m/s 线的有 {under}/{len(complete)}。轮请求限幅在切前、切后 100 ms 的组中位均为 0%。")
    lines.append('配对差先按初态相减再取中位数，与两列中位数直接相减不同。30 拍能降低早期俯仰，不能保证末秒停车或无越界。诊断给 Step 至多 4.20 s，与正式矩阵的 20 s 不同，超时单列。')
    rows=[]
    for k in CANDIDATES:
        x=r['trials'][k]
        comp=s['paired']['refit']['comparisons'][k]
        sim=comp['g'+str(x['streak_max'])]['median']
        bytime=s['step']['refit']['groups'][k+'manual']['median']
        rows.append([k,x['streak_max'],fmt([x['edge_to_walk_pitch_deg'],sim['edge_to_walk_pitch_deg']]),
            fmt([x['pitch_last_deg'],sim['pitch_last_deg']]),fmt([x['last50_proxy_mps'],sim['last50_proxy_mps']]),
            fmt([x['walk_first']['pitch']['deg'],sim['walk500_pitch'],comp['g30']['median']['walk500_pitch'],bytime['walk500_pitch']]),
            fmt(sim['walk500_pitch']-x['walk_first']['pitch']['deg'],2,True)])
    mdtable(lines,['候选','最长拍','过沿峰 实/同拍 °','末拍 实/同拍 °','末 50 ms 轮速代理 实/同拍','后半秒峰 实/同拍/30拍/对时 °','同拍减实 °'],rows)
    lines.append("""**对时试验**取 μ=0.8、0/±10° 三态，按实测近沿至模型采用归零、至手动 Walk 的相对时长取整到 10 ms。S01 约 290/390 ms，S03 约 80/600 ms，S12 约 630/1060 ms。对照一保持速度到同一切回点，对照二保留原归零时间、等满 30 拍。只复现事件间隔，未重放真实障碍、全部拨杆轨迹、护绳或车体速度。""")
    rows=[]
    for k in CANDIDATES:
        for arm,label in [('manual','按时归零并切回'),('hold_to_manual','保速至切回'),('zero_gate30','按时归零等 30 拍')]:
            g=s['step']['refit']['groups'][k+arm]
            m=g['median']
            rows.append([k,label,g['crossed'],g['switched'],g['complete'],fmt(m['streak_max'],0),
                         fmt(m['edge_to_walk_pitch_deg']),fmt(m['walk500_pitch']),fmt(m['speed_tail_mps'],3)])
    mdtable(lines,['拟合','策略，n=3','切前越沿','交接','完整','最长承重拍','过沿峰 °','后 0.5 s 峰 °','末速 m/s'],rows)
    captions(lines,'sim_vs_real_step_pitch','同状态交接与按时手动交接对照')
    lines.append('S03 对时并等待 30 拍时 3/3 未越沿、未触发。S12 对时的仿真姿态远小于实测。这些反例限制了时间差能解释的范围。')
    lines.append('\n#### 同权重历史验收旁证\n\n另核仓内 `artifacts/fudan_ppo_step/20261216-sysid4400-handoff-1720/v19/{nominal,extra,refit,dr}/metrics.json`。每份 Step 与 Walk 权重指纹均和本次相同，原表为 30 拍标准交接。这些是此前的冻结验收，未并入本次 618 条轨迹。')
    history=[]
    for name,x in s['prior_step_evidence'].items():
        for g in x['groups'].values():
            history.append([name+' / '+g['group'],g['n'],fmt(g['cmd'],1),fmt(g['near_median'],3),
                            g['in_band'],g['crossed'],g['switched'],g['complete'],g['practical'],g['practical_in_band']])
    mdtable(lines,['历史组','n','指令','沿前速度中位','命中速度带','越沿','交接','完整','实用停车','停车且命中速度带'],history)
    lines.append('先前拟合组同样 0/15 命中 1.5±0.1 m/s。历史名义 1.3 m/s 指令的近沿均速中位数为 1.513 m/s，仍没有通过实用停车的样本。全幅随机化 150 例仅 4 例通过实用线，其中 1 例同时命中速度带。降低指令或只改善交接瞬态不足以证明停车达标。')
    lines.append('\n<details><summary>附表 C　独立同初态的全程复核与对时明细</summary>\n')
    mdtable(lines,headers,[one_row(PLANT_NAMES[p],key,g) for p,v in s['step'].items() for key,g in v['groups'].items()])
    lines.append('独立组的 g 开头各 15 条，其余每组 3 条。manual 为对时，hold_to_manual 为保速到手动点，zero_gate30 为按时归零等 30 拍。\n\n</details>\n')


def interpretation(lines,r,s):
    j=s['jump']
    fit=j['refit']['groups']
    paired=s['paired']['refit']
    c=paired['contrasts']
    gate=paired['groups']
    tr=r['trials']
    same=fit['matched15']['extra_medians']
    peak=gate['g30']['median']
    lines.append(f"""## 4　根因排序与证据强度

以下优先级按现有证据对下一步决策的帮助排序。实测分组是关联，GPU 单因素结果只对该仿真成立。

### Jump

1. **先分开底座误差和落地判窗。** 名义底座 15 段逐编号双腿误差中位数 {j['nominal']['median_absolute_paired_error']['both_mm']:.1f} mm，单换拟合弹簧后 {j['spring']['median_absolute_paired_error']['both_mm']:.1f} mm，再采用拟合髋摩擦后 {j['refit']['median_absolute_paired_error']['both_mm']:.1f} mm。拟合底座虽然最接近，离地至承重仍比实测长约 {fit['matched15']['median']['air_to_land_ms']-310:.0f} ms。实际仿真初触腿长 {same['first_touch_leg_mm']:.1f} mm，确认倒推值仅 {fit['matched15']['median']['preland_avg_mm']:.1f} mm。估计力与真实轮载不等价，不能把这段差额全部归给预伸策略。实机左右差 7.94 mm、横滚峰 8.95°，拟合组为 {fit['matched15']['median']['gap_mm']:.2f} mm、{fit['matched15']['median']['roll_peak']:.2f}°，落地非对称仍明显低估。
2. **髋响应存在差距，限矩集中在起跳。** 蹬伸占限幅计数 388/429，其中后髋 281/388。收腿段 0/3,520，最大请求 28.22 N·m。拟合组全程限幅更多，但用实测长度截窗降到 {same['same_duration_sat_pct']:.2f}%。髋相关峰相对实测晚约 5–10 ms。缩短 4 ms 使其他跳的固定请求预测误差由 4.38 降到 3.54 N·m，闭环重点组却从 {fit['highlights']['median']['both_mm']:.1f} mm / {fit['highlights']['median']['longest180_ms']:.0f} ms 变为 {j['lag4']['groups']['highlights']['median']['both_mm']:.1f} mm / {j['lag4']['groups']['highlights']['median']['longest180_ms']:.0f} ms。优先验证短延迟鲁棒性，保留 40 N·m。
3. **起跳前状态与保持时长。** 核心 vx 均为零并不意味着触发时车已停稳。在同会话零偏航 9 跳中，按前 100 ms 轮速代理绝对值 0.15 m/s 做探索性分组，低组 5 跳为 163.5 mm / 65 ms，高组 4 跳为 177.0 mm / 22.5 ms。低组含特选三跳。拟合底座 176 档静站/低速转零/持续 0.3 的保持中位数分别为 {fit['stand_176']['median']['longest180_ms']:.0f}/{fit['low_to_zero_176']['median']['longest180_ms']:.0f}/{fit['moving_176']['median']['longest180_ms']:.0f} ms，未复现实测分组的全部差距。全程 260 档则为 {fit['stand_260']['median']['longest180_ms']:.0f} ms。17 跳仅 6 跳曾进 170 mm，仅 N11 曾进 160 mm。不能用一次最深动作推断保持能力。
4. **偏航使部分工况变差。** 同会话零偏航 9 跳与转向 4 跳为 169.0/174.2 mm、50/35 ms。176 档拟合仿真由零偏航改为 +2/−2 rad/s，保持变为 {fit['yaw_plus_176']['median']['longest180_ms']:.0f}/{fit['yaw_minus_176']['median']['longest180_ms']:.0f} ms。真实各段偏航起止与持续幅值不同，D06 还有高位及跳前运动，N13 在零偏航下也未同时进入 180 mm。偏航是风险工况，不能解释所有异常。
5. **IMU 偏斜只作旁证。** 负偏样本没有进入 170 mm 的记录，也没有一致的左右差增大。只向 176 档重力观测注入 −4°，拟合仿真双腿值从 {fit['stand_176']['median']['both_mm']:.1f} 到 {fit['imu_minus4']['median']['both_mm']:.1f} mm，差从 {fit['stand_176']['median']['gap_mm']:.1f} 到 {fit['imu_minus4']['median']['gap_mm']:.1f} mm。不能据此证明安装发生偏移，亦不宜做固定角度补偿。

### Step

1. **最明显的失配是交接前的运动状态。** 实测三段过沿俯仰峰中位 23.84°，拟合组 {peak['edge_to_walk_pitch_deg']:.2f}°。两者都发生大俯仰，区别在于手动切回末拍三段仍为 +25.13°、+23.84°、+14.97°，拟合 30 拍组末拍有符号中位 {peak['pitch_last_deg']:+.2f}°。S01/S03 末 50 ms 仍以约 +139/+212 °/s 抬头。S12 的近沿指令未保持在 1.5 m/s。实测与仿真髋请求限幅均为零，轮速和轮请求则出现明显分化。缺少接触、滑移与护绳真值，具体外力来源未知。
2. **过早交接会放大瞬态，无法独立解释全部差距。** 拟合组 3/8/18 拍对 30 拍的首 0.5 s 峰值配对差中位为 {c['g3']['median_delta_deg']:+.2f}/{c['g8']['median_delta_deg']:+.2f}/{c['g18']['median_delta_deg']:+.2f}°，3 拍组有 {c['g3']['positive']}/{c['g3']['n']} 对增大。仅复制继续 30 拍的绝对差中位为 {c['sham']['median_abs_delta_deg']:.2f}°。S01 按时切模出现了较大的峰值。S03 归零早，切模时两轮转速已经较高。S12 切模第一拍的髋请求变化最大。三者不能用一个固定等待毫秒数概括。
3. **v22 自动完成未发生是确定事实。** 三候选最长连续计数分别 3、18、8，拨杆提前离开后 10 ms 采用 Walk。S10 在卸载后即切档，没有重新承重记录。旧计数与仿真严格目标面承重来源不同，不能把差的 27/12/22 拍写成板端必然还需的等待时间。v19 是策略版本，v22 是宿主版本。
4. **IMU 抖动靠后。** S01 仅一次重复传感时刻，最老 7.04 ms 远早于碰沿。S03、S12 没有重复却在回切后达到 37.81°、41.16°。该异常降低 S01 精细辨识可信度，不足以解释共性问题。""")


def plan(lines):
    lines.append("""## 5　下一轮只改一个因素

下面是待验证设计，所有门槛中的新增数值是本次提出的实验筛选线。原有 7 项已修改、3 项未跟踪文件均由开始时的内容哈希复核。只新增本任务脚本和独立产物。未改任何默认配置、固件或 XML，未执行预检、反向计算、训练或 TensorBoard。所有候选与原权重使用相同的固定初态、相同命令和种子，单独开目录。旧通过样本逐编号回归，不用新增成功抵消旧成功丢失。

### Jump 首选　只扩展髋纯延迟的短端

- 从上文哈希匹配的 Jump 5500 `model_final.pt`、`fudan-jump-wheel-peak-additive-v6` 出发。保留 Walk 4400、DR 1.0、髋/轮限幅、`TUCK=.16`、`leg_tuck=1.7`、`wheel_peak_gain=64`、预伸和落地奖励。DR 指训练中随机抽取不同物理参数，让模型适应变化。
- **唯一因素**为 `mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_jump/config.py` 的 `jump_config()` 在调用 `real_car_training_plant(cfg)` 后，仅对未来专用候选将 `cfg.domain_rand.hip_torque_delay_ms` 前/后两段下界各减 2 ms，即 `[[5.0,9.5],[9.0,14.0]] → [[3.0,9.5],[7.0,14.0]]`。这覆盖此次 −4 ms 压测点 3.218/7.485。上界、`hip_torque_tau_ms` 和公共 Walk 底座保持原值。不把实测互相关值直接填到该参数中。
- 预期缩短响应时仍能保持双腿同步收回。风险是正常延迟下过度收腿、腾空收益下降、着地预伸推迟或再次弹跳。**先看**当前拟合 −4 ms 压测的重点 9 条，≤180 mm 时长中位数从 25 ms 至少增加 10 ms，双腿值至少改善 5 mm 且不偏离 160 mm 目标更远。标准拟合重点中位保持 ≥60 ms、同拍差不比基线增加超过 2 mm。拟合与名义的首段轮底峰不降低超过 5%，首次触地前腿长中位数不得缩短超过 10 mm，再离轮数不得增加。等实测时长的髋限幅率不得增加 >1 个百分点，落地横滚/俯仰 P95 不得增加 >2°。±2 偏航、移动、N13、D06 独立列，新增跌倒、丢失原通过样本、非有限值或未按期切回均阻断。
- 迁移前提是为候选单独登记配方身份并让 `fudan_ppo_jump/train.py` 的 `JumpRunner.load`、`load_jump_policy` 与 `scripts/agent/fudan_ppo_jump/check.py` 只接受上述白名单差异。保留两套优化器、计数、随机数状态，复位物理回合。现有 v6 完整配方校验会拒绝直接改参数后的旧存档，不能删掉校验。通过 20 环境零更新预检后，再用同一协议比较两套底座和短响应组。另按任务文档跑 5/10 cm 横条和统一 GPU 验收。该历史横条使用 6838，与本次 4400 分开判读。

### Step 首选　先固定交接协议，再只改过沿俯仰项

- 起点为 Step v19 `model_3300.pt`，接收端固定 Walk 4400。先冻结现有网络，用完整 30 拍目标面判据作评估基线，并保留 3/8/18 拍及归零时序压力测试。实机旧 v22 只保留手动候选身份。先查 `step_phase`、`step_support_ticks`、`step_completed`、拨杆和俯仰在同一拍的状态，尤其关注计数清零、俯仰仍上升以及轮请求封顶。30 拍需要仿真真值，不能在板端照搬或只按等长定时器切换。
- **唯一训练因素**放在 `mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_step/env.py` 的 `StepEnv.reward()`。当前 `traversing` 且非零指令时 `terms['orientation']` 只保留横滚。未来仅在上台该掩码内把 `self.gravity[:,1].square()` 换成 `self.gravity[:,1].square() + 0.10 * self.gravity[:,0].square()`，仍乘原 `orientation=-10` 和 dt、沿用原裁剪。可在同目录 `config.py` 的候选 `FudanStepCfg` 中新增单一系数 `cfg.step.traversing_pitch_ratio=0.10`，原 v19 隐含值为 0。此字段当前不存在。固定 1.5 m/s 评估、200 mm 地形、完整随机化、`landing_s=.1`、`landing_clearance_m=.15` 和 `eval_handoff.GATE=30` 均不变。
- 预期降低过沿积累的俯仰，避免强抑制抬轮。以纯俯仰 20° 为例，新增惩罚约 0.00117/10 ms。该掩码在速度与偏航同时归零后失效，不能直接解决 S03 早松杆或 Walk 停车。风险为搭沿能力下降、越沿变慢、未触发率上升。先在两套 15 初态的同状态组看过沿峰中位数至少降低 3°，3 拍首窗峰至少降低 2°，30 拍首窗峰不增、>5° 段数不增，原越沿、有效交接和完整观察 ID 均不丢。近沿实测机体速度按 1.5±0.10 m/s 单列命中数，防止靠接近变慢换取小姿态。若过沿改善而 S03 等早归零组仍未越沿，只能宣称对应条件改善。
- 为候选新增独立版本并登记 `SYSID_RECIPES`，继承 v19 的全幅随机化分支。使用 `prepare_sysid` 显式迁移，`check_sysid` 的全幅检查按白名单核对单一差异，不能用 v16 半幅替代。正式回归包括 nominal/extra/refit/dr/red/blue、16 转向样本及统一入口。交接后 2.5 s 无非轮接触和越界，横滚及俯仰均 ≤5°，末 1 s 严格支撑，水平峰速分别按 0.12/0.05 m/s 统计实用/科研线，全幅实用目标 ≥128/150。交接和停车分开记，缺测算未通过。

### 预检模板　仅供后续授权使用

以下前两条模块命令是**当前基线**的真实入口。现有代码未注册上述新配方，不能用基线预检证明候选通过。Step 的 4096 环境容量检查需要满足显存条件，本机本次未测。每次重新生成独立时间戳目录。

```bash
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
py=mjlab_training/.venv/bin/python
stamp=$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)
jump=logs/mjlab/fudan_ppo_jump/20261209_sysid_peak_additive_resume4500_to5500_01/model_final.pt
step=logs/mjlab/fudan_ppo_step/20261216-173314_sysid4400_1p5_v19_1000_l40/model_3300.pt
jc=artifacts/fudan_ppo_jump/"$stamp"_short_delay_check
sc=artifacts/fudan_ppo_step/"$stamp"_pitch_check
"$py" -m scripts.agent.fudan_ppo_jump.check --jump-peak-additive --dr-scale 1 \\
  --resume "$jump" --video --output "$jc/base"
"$py" -m scripts.agent.fudan_ppo_step.check_sysid --version sysid4400-fixed200-fulldr-1p5mps-v19 \\
  --source "$step" --deadline "$(( $(date +%s)+1200 ))" --output "$sc/base"
```

下段是**未来候选模板**。变量须填实现并注册后真实存在的入口或版本。未赋值时主动停止，避免误跑基线。Jump 的候选选项应直接派生完整 v6。Step 的迁移目标应完整派生 v19。

```bash
: "${jump_candidate_flag:?填已注册的 Jump 短延迟候选开关}"
"$py" -m scripts.agent.fudan_ppo_jump.check "$jump_candidate_flag" --dr-scale 1 \\
  --resume "$jump" --video --output "$jc/candidate"
: "${step_candidate_version:?填已注册的 Step 俯仰候选版本}"
"$py" -m scripts.agent.fudan_ppo_step.prepare_sysid --source "$step" \\
  --target "$step_candidate_version" --output "$sc/migrate"
"$py" -m scripts.agent.fudan_ppo_step.check_sysid --version "$step_candidate_version" \\
  --source "$sc/migrate/resume.pt" --deadline "$(( $(date +%s)+1200 ))" --output "$sc/candidate"
```

验收预检结果时，Jump 看 `precheck.json` 的 passed、worlds=20、optimizer_updates=0、resume_sha256 与配置快照，并复核 20 环境视频。Step 看 `report.json` 的 20 环境物理、4096×48 采样、双优化器各 20 个反传批次、网络摘要不变、零更新和 ONNX 检查。行为验收另行进行，预检不代表达标。

### 正式冻结验收模板　尚未执行

```bash
: "${jump_candidate_pt:?后续 Jump 候选完整权重路径}"
"$py" -m scripts.agent.fudan_ppo_jump.evaluate --checkpoint "$jump_candidate_pt" --output "$jc/bars"
scripts/mjlab.sh accept --task fudan_ppo_jump --recording "$jc/bars" --output "$jc/bars_accept"
: "${step_candidate_pt:?后续 Step 候选完整权重路径}"
for suite in nominal extra refit dr red blue; do
  "$py" -m scripts.agent.fudan_ppo_step.eval_handoff --suite "$suite" --checkpoint "$step_candidate_pt" \\
    --deadline "$(( $(date +%s)+2400 ))" --output "$sc/eval/$suite" || exit 1
done
"$py" -m scripts.agent.fudan_ppo_step.handoff_review --checkpoint "$step_candidate_pt" \\
  --deadline "$(( $(date +%s)+1800 ))" --output "$sc/eval/turns"
scripts/mjlab.sh accept --task fudan_ppo_step --recording "$sc/eval" --output "$sc/accept"
```

不得只看默认横条结果来决定 4400 交接。复用本次矩阵评估新模型前，另建候选目录、登记候选权重 SHA 和真实配方，不覆盖本目录或跳过基线身份断言。""")


def appendices(lines,r,s):
    tr=r['trials']
    lines.append("""## 6　适用边界与复核入口

- 没有独立同步视频、车辆位移、真实地速、测力、平台接触、护绳受力、真实跳高或轮底净空真值。力、抬升与碰沿来自估计。真实台阶高度、摩擦、入射角、轮子打滑和两轮是否都上台未独立确认。200 mm、指定摩擦和角度是仿真条件。实测收腿深度、腿长、几何投影、模型机高指令和车体高度不可互换。
- 髋反馈为驱动器上报量，缺少独立轴力矩标定与驱动参数回读。轮反馈无绝对标定，供电为模块侧记录或缺测，动力母线、瞬时功率及驱动器是否实际执行不可确认。0 拒帧和提交位图 31 只说明保留窗口内主机检查通过。N/M 只存部分 CAN，未保留正常双轮原始帧。真实主控 1 ms、PD 5 ms、策略 10 ms，短窗互相关不是电机内部物理延迟。接收时刻重复、采样错位和量化会影响估计。
- N/M 用 v20，D/S 用 v22。N 缺独立策略请求返回文件，靠已采用序号、输入、历史和 ONNX 复算。M02/M03 无策略、完整陀螺仪和偏航，缺测保持为空。N/M 缺 air_valid。部分会话启动快照或收尾未结算，D06/S 源会话未正常结束，完整性结论只覆盖选段。前后安静窗定义随来源不同，部分缺失。按 session 和核心段隔离，重叠上下文不重复充当独立样本。
- S01 的 IMU 最大年龄 7.04 ms 且一次重复，S10 仅到卸载，S01/S03/S12 仅为手动候选，4 段 `platform_verified=0`、无自动完成。上台表有的峰值按不同采样层取值，例如 S10 原表 14.99°，本报告统一取核心 PD 14.89°。N13、D06 保留为边界。偏斜旁证 13 段只存统计，不能和 17 跳混算。
- 这是经过选择的小样本。重点三跳是优选组，不能估计总体成功率。GPU 固定初态不复刻完整实机传感器、驱动器、轮胎、操作或护绳，力阈值输入和交接定义存在差异。姿态、轮端和收腿的配对误差不保证相互独立。无实车操作、固件部署、真实登台放行或正式 GPU 行为验收。

### 图表与证据索引

1. [重点腿长与相位](plots/jump_phases_key_trials.png)
2. [N11 请求、反馈与互相关对齐](plots/jump_hip_torque_lag.png)
3. [四段上台指令与承重时间轴](plots/step_handoff_timeline.png)
4. [Jump 实测、名义和拟合底座](plots/sim_vs_real_jump_leg_torque.png)
5. [Step 交接俯仰与配对试验](plots/sim_vs_real_step_pitch.png)

脚本仅新增 `scripts/agent/fudan_ppo_jump/diagnose_20261217_handoff.py`。产物在 `artifacts/fudan_ppo_jump/20261217-real40nm-jump-step-diag/`，Git 忽略该目录。归档身份、实际环境、脚本和轨迹指纹、已有改动核对见 [交付自检](audit.json)。下列调用从指定仓库根目录执行。可用 `audit` 只检查既有结果，或用 `all` 在相同路径重新生成诊断结果。解压文件一旦与 ZIP 不一致会停止，不执行重建。重新运行 GPU 可能产生细小或碰撞放大的数值差异。

```bash
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
py=mjlab_training/.venv/bin/python
"$py" -m scripts.agent.fudan_ppo_jump.diagnose_20261217_handoff audit
# 需要重新复算和冻结回放时才执行下一条
"$py" -m scripts.agent.fudan_ppo_jump.diagnose_20261217_handoff all
```

**复核路径**　`stage1_verify.json` 按 trials 查看逐段偏差，`stage2_real_diag.json` 按 trials → 编号 → phases → 相位 → torque → hips 查看对齐曲线。仿真按 `stage3_sim2real.json` 的 jump/step/paired → 底座 → groups、rollouts、protocol 查看，序号从 0 开始。各 NPZ 的第二维与同名前缀 JSON 的 cases 一一对应，初态、索引等静态数组首维为世界。angles、req、drive、hips、wheels 取 PD 起点，Jump force 取 PD 终点，action、command、valid 取策略拍，wheel_bottom、body_force 及 Step 逐子步接触以 1 ms 为单位采集。Step 仅 valid 部分有效，分叉前用父轨迹，switch_tick 为首个 Walk 动作索引。文件摘要和形状见各 protocol.trace。""")
    rows=[]
    for key,x in [('jump',s['jump']),('step',s['step']),('paired',s['paired'])]:
        for p,g in x.items():
            m=g['protocol']
            name=m['trace']['file'][:-4]
            rows.append([f'[{name}]({name}.json)',len(g['rollouts']),m['seed'],m['physics_ms'],
                         m.get('handoff_verified',len(g['rollouts'])),fmt(max(m.get('archived_initial_max_abs_diff',{}).values(),default=None),6),
                         f'[轨迹]({name}.npz)'])
    mdtable(lines,['矩阵元数据','路径','种子','最长积分 ms，除热步','交接数','夹具最大差','明细'],rows)
    lines.append("""**仓内依据**　`docs/mjlab-fudan-ppo-jump.md`、`docs/mjlab-fudan-ppo-step.md`、`artifacts/fudan_ppo_step/20261216-sysid4400-handoff-1720/protocol.md`、两任务导出 `interface.json`，以及各任务 `config.py`、`env.py`、Jump `landing.py`。参考 `replay_jetson_jump10_gpu.py`、`flight_analysis.py`、`landing_analysis.py` 和 `diagnose_real_down800.py` 的采样与对齐方法。旧脚本的 6838、5200 或旧物理参数未用作本次回放权重。Step 交接与名义底座来自 `eval_handoff.py` 和 `evaluate_sysid.py`，髋执行响应来自 `huananhu_action.py`。""")
    lines.append('\n## 附表 A　四髋逐段分相位数字\n')
    lines.append('请求峰、RMS、反馈峰、RMS 和误差单位均为 N·m。限幅列给出比例、总毫秒及最长连续毫秒。r 是对齐后的相关系数。若最高点在 0 或 50 ms、或 r 低于 0.5，优先看整段结果。')
    for name,ids in [('Jump 17 跳',JUMPS),('Step 4 段',STEPS)]:
        rows=[]
        for key in ids:
            for phase,x in [('core',tr[key]),*tr[key]['phases'].items()]:
                if x is None:
                    continue
                tor=x['torque']
                for h,a in tor['hips'].items():
                    lag=a['lag'] or {}
                    rows.append([key,ZH.get(phase,'核心'),h,tor['n_pd'],fmt(a['request_peak_nm']),fmt(a['request_rms_nm']),
                                 fmt(a['feedback_peak_nm']),fmt(a['feedback_rms_nm']),fmt(a['sat_pct']),a['sat_ms'],a['longest_ms'],
                                 fmt(lag.get('lag_ms'),0),fmt(lag.get('corr'),3),fmt(lag.get('rmse_nm'))])
        lines.append(f'\n<details><summary>{name}，整段及分段共 {len(rows)} 行</summary>\n')
        mdtable(lines,['段','相位','髋','拍','请求峰','RMS','反馈峰','RMS','限幅 %','总 ms','最长 ms','滞后 ms','r','对齐误差'],rows)
        lines.append('</details>\n')
    lines.append('## 附表 B　逐跳差值和三套敏感性对照\n\n下表为仿真减实测，M 两段只列公共静站参考差，未作策略配对。')
    for key in ('refit','nominal','spring','lag4'):
        rows=[]
        for k,pair in s['jump'][key]['pairs'].items():
            delta=pair['sim_minus_real']
            rows.append([k+('※' if not pair['matched_commands'] else '')]+[fmt(delta[x],d,True) for x,d in [
                ('extension_mm',1),('both_mm',1),('gap_mm',1),('longest180_ms',0),('preland_avg_mm',1),
                ('air_to_land_ms',0),('roll_peak',2),('pitch_peak',2),('sat_pct',2),('lag_ms',0)]])
        lines.append(f"\n<details><summary>{PLANT_NAMES[key]}，17 段</summary>\n")
        mdtable(lines,['段','蹬伸 mm','双腿 mm','差 mm','≤180 ms','预伸 mm','离至承 ms','横滚 °','俯仰 °','限幅百分点','四髋滞后 ms'],rows)
        lines.append('</details>\n')
    lines.append('## 附表 D　同状态分叉逐例结果\n\n每组按 3/8/18/30 拍、复制后仍等 30 拍的顺序给出。缺完整观察窗的项目不填零。')
    for key,group in s['paired'].items():
        lines.append(f"\n<details><summary>{PLANT_NAMES[key]}，同一批 15 初态</summary>\n")
        rows=[]
        for j in range(15):
            xs=group['rollouts'][j::15]
            c=xs[0]['case']
            rows.append([c['id'],c['friction'],c['angle_deg'],fmt([x['streak_max'] for x in xs],0),
                        fmt([x['switch_ms'] for x in xs],0),
                        fmt([x['walk_first']['pitch']['deg'] if x.get('walk_first') and x['walk_first']['full'] else None for x in xs]),
                        fmt([x['speed_tail_mps'] for x in xs],3),'/'.join(x['failure'] or '完整' for x in xs)])
        mdtable(lines,['编号','μ','角度 °','最长承重拍','切模 ms','后 0.5 s 峰 °','末秒峰速 m/s','观察状态'],rows)
        lines.append('</details>\n')


def report():
    v,r,s=map(read,(VERIFY,REAL,SIM))
    lines=[]
    report_intro(lines,v,r,s)
    real_tables(lines,r)
    real_step_tables(lines,r)
    jump_sim_tables(lines,r,s)
    sim_step_tables(lines,r,s)
    interpretation(lines,r,s)
    plan(lines)
    appendices(lines,r,s)
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def browser_report():
    """Render the numeric report locally. No external assets or network requests."""
    from markdown_it import MarkdownIt
    import html
    import re
    md = MarkdownIt('commonmark',{'html':True}).enable('table')
    body = md.render((OUT/'RESULTS.md').read_text())
    nav = []
    def section(m):
        idx='part-'+str(len(nav)+1)
        nav.append((idx,m[1]))
        return '<h2 id="'+idx+'">'+m[1]+'</h2>'
    body=re.sub('<h2>([^<]+)</h2>',section,body)
    links=''.join('<a href="#'+k+'">'+html.escape(label)+'</a>' for k,label in nav)
    body=body.replace('<table>','<div class="frame"><table>').replace('</table>','</table></div>')
    document = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>旧车 40 N·m 跳跃与上台诊断 · 2026-12-17</title>
<style>
*{box-sizing:border-box}html{background:#f0f4f6;color:#163044;font:16px/1.75 "Noto Sans CJK SC","Microsoft YaHei",sans-serif}
body{margin:0}main{max-width:1680px;display:grid;grid-template-columns:225px minmax(0,1fr);margin:auto}
nav{padding:34px 12px 32px 10px;position:sticky;top:0;align-self:start;max-height:98vh;overflow:auto}
nav strong{display:block;font-size:12px;letter-spacing:.05em;padding:0 9px 16px;color:#436174}
nav a{color:#234f68;display:block;font-size:14px;text-decoration:none;padding:9px 9px;border-bottom:1px solid #d8e2e8}
nav a:hover,nav a:focus{background:#dcebe8;color:#026751}
article{min-width:0;background:white;padding:36px clamp(20px,4vw,64px) 80px}
h1{line-height:1.25;font-size:clamp(26px,2.6vw,38px);margin:4px 0 12px;color:#12374b}
h1+p{color:#627789;font-size:14px}h2{padding:22px 0 5px;border-top:3px solid #18765f;margin:46px 0 16px;line-height:1.35}
h3{margin:32px 0 14px;color:#135f86}p,li{max-width:106ch}li{margin:8px 0}li::marker{color:#13816c;font-weight:bold}
a{color:#096683;text-underline-offset:3px}img{display:block;width:100%;max-width:1320px;margin:24px auto}
.frame{overflow:auto;border:1px solid #d9e4e9;margin:15px 0 26px;border-radius:6px;max-height:78vh}
table{font-size:14px;font-variant-numeric:tabular-nums;border-spacing:0;white-space:nowrap;width:100%}
td,th{text-align:right;padding:7px 11px;border-bottom:1px solid #e4ebee}tr:nth-child(odd){background:#f2f7f8}
tr:nth-child(even){background:white}tr:hover{background:#e1f2ef}th{background:#184963;color:white;font-weight:500;position:sticky;top:0;z-index:2}
tr>:first-child{position:sticky;left:0;text-align:left}td:first-child{background:inherit;font-weight:bold;z-index:1}
th:first-child{z-index:3}td code{white-space:normal;display:inline-block;max-width:37ch;text-align:left;word-break:break-all}
code{font: .91em/1.65 "DejaVu Sans Mono",monospace;color:#125775;overflow-wrap:anywhere}
pre{overflow:auto;padding:17px 20px;color:white;background:#123549;border-radius:6px}pre code{color:inherit}
details{margin:16px 0}summary{cursor:pointer;font-weight:600;color:#15597a;padding:12px 16px;background:#eff5f6;border-radius:5px}
@media(max-width:1000px){main{display:block}nav{position:static;padding:12px}nav a{display:inline-block;font-size:13px}
nav strong{display:none}article{padding-top:25px}th,td{padding:6px 8px}table{font-size:13px}}
@media print{nav{display:none}main{display:block}article{padding:0}.frame{max-height:none;overflow:visible}table{font-size:8pt;white-space:normal}th,td{padding:2px;position:static!important}tr,img{break-inside:avoid}}
</style><main><nav><strong>2026.12.17　/　40 N·m</strong>"""+links+"""
<a href="RESULTS.md">Markdown 原文</a><a href="stage1_verify.json">01　校验 JSON</a>
<a href="stage2_real_diag.json">02　实测 JSON</a><a href="stage3_sim2real.json">03　仿真 JSON</a>
</nav><article>"""+body+"""</article></main></html>"""
    assert len(nav)>=8 and body.count('<img ')==5 and body.count('<table>')>=25
    (OUT/'RESULTS.html').write_text(document,encoding='utf-8')


def git(*args):
    return subprocess.check_output(['git',*args],text=True)


def audit():
    """Recheck saved results against the source signals and physical traces, with no new rollout."""
    from importlib.metadata import version
    from html.parser import HTMLParser
    from urllib.parse import unquote
    import re
    from PIL import Image
    from scripts.agent.real2sim.fit_leg_length_response import leg_pose
    v,r,s = map(read,(VERIFY,REAL,SIM))
    assert unpack()==v['raw_files_equal_to_zip'] and identities()==v['models']==s['weights']
    assert v['episodes']==21 and v['policy_episodes']==19 and v['max_onnx_error']<1e-5
    assert v['legs_checked']==17 and v['max_tuck_delta_mm']<=.1 and v['max_history_error']==0.
    assert v['can_rejected']==0 and v['submitted']==v['pd']==4764
    assert all(q['replay_passed'] and q['replay']['can_rejected']==0 for q in v['trials'].values())
    assert all(q['replay']['history_err']==0. and q['replay']['max_error']<1e-5
               for q in v['trials'].values() if q['replay']['policies'])
    assert v['max_checks_delta']<1e-5 and s['optimizer_updates']==0 and s['all_finite']
    assert set(v['trials'])==set(r['trials'])==set(JUMPS+STEPS)
    rep = tools('replay')
    geometry = {}
    missing = []
    checks = table('checks.csv')
    for k,row in table('index.csv').items():
        z = real_array(k)
        x = r['trials'][k]
        assert (z['pd_ns'][0]==z['start_ns']) and np.all(z['pd_ns']<z['walk_ns'])
        assert len(z['pd_ns'])==x['n_pd']==sum(w['torque']['n_pd'] for w in x['phases'].values() if w)
        assert abs(x['roll']['deg']-float(checks[k]['roll_peak']))<.001
        assert abs(x['pitch']['deg']-float(checks[k]['pitch_peak']))<.001
        assert z['feedback_nm_valid'][:,:4].all() and not z['feedback_nm_valid'][:,4:].any()
        assert np.isnan(z['feedback_nm'][:,4:]).all()
        assert np.max(abs(z['request_nm'][:,:4]))<=40.00001 and np.max(abs(z['request_nm'][:,4:]))<3.90001
        for j,h in enumerate(HIPS):
            u=z['request_nm'][:,j]
            y=z['feedback_nm'][:,j]
            q=x['torque']['hips'][h]
            assert q['sat_n']==(abs(u)>=39.999).sum()
            raw=[np.corrcoef(u[:len(u)-a],y[a:])[0,1] for a in range(11)]
            assert int(np.argmax(raw))*5==q['lag']['lag_ms']
        if z['profile_available']:
            cap=[p for p in rep.lines(RAW/row['relative_path']/'capture.csv.gz') if int(p['profile'])!=0]
            leg=leg_pose(rep.grouped(cap,'position')[:,:4])[0]
            geometry[k]=float(abs(leg-z['leg_m']).max()*1000)
            assert geometry[k]<.01
        else:
            missing.append(k)
            assert k in ('M02','M03') and 'actions' not in z
        if k in STEPS:
            assert not x['completed'] and not x['platform_verified'] and x['manual']
        else:
            expected=v['trials'][k]['leg_metrics']
            assert expected==x['leg']
    assert set(missing)=={'M02','M03'}
    assert r['trials']['S10']['streak_max']==0 and r['trials']['S10']['event_ms']['reload'] is None
    assert r['step_candidates']==CANDIDATES and [r['trials'][k]['streak_max'] for k in CANDIDATES]==[3,18,8]
    assert len(r['trials']['S01']['repeated_imu_ms_at'])==1
    for kind,a in s['audits'].items():
        assert a['optimizer_updates']==0 and a['inference_only'] and a['state_before']==a['state_after']
        assert all(a['pt_sha256'][k]==v['models'][k]['pt_sha256'] for k in PT)
        assert a==read(OUT/(kind+'_audit.json'))
    sims={}
    for kind in ('jump','step','paired'):
        for suite,group in s[kind].items():
            name=kind+'_'+suite
            meta,d = open_suite(name)
            assert group['protocol']==meta and not meta.get('capacity_overflow')
            assert meta['worlds']==len(group['rollouts'])==d['angles'].shape[1]
            assert d['req'].shape[0]==len(d['command'])*2
            for j,x in enumerate(group['rollouts']):
                assert meta['cases'][j]==x['case']
                start=meta.get('trigger_tick',0)*2
                end=2*int(d['switch_tick'][j] or d['valid'][:,j].sum())
                assert end-start==x['torque']['n_pd']
                pct=(abs(d['req'][start:end,j,:4])>=39.999).mean()*100
                assert abs(x['torque']['sat_pct']-pct)<1e-6
                assert np.isclose(abs(d['angles'][start:end,j,1]).max(),x['pitch']['deg'])
                if kind=='jump':
                    assert d['done_tick'][j]==0
                    assert x['leg']['land_ms']+205==x['core_ms']
                    assert 2*d['switch_tick'][j]-start>=0
                    cm=d['leg'][start:end,j]
                    index=(np.arange(len(cm))*5>=x['leg']['air_ms'])&(np.arange(len(cm))*5<=x['leg']['land_ms']-50)
                    assert np.isclose(x['leg']['both_mm'],cm[index].max(1).min())
                elif x['switched'] and x['gate_threshold']:
                    assert x['streak_last']==x['gate_threshold']
                    assert d['support_ms'][end//2-x['gate_threshold']:end//2,j].all()
                if x.get('walk_first'):
                    stop=min(end+100,len(d['angles']) if kind=='jump' else x['valid_ticks']*2)
                    assert np.isclose(abs(d['angles'][end:stop,j,1]).max(),x['walk_first']['pitch']['deg'])
            sims[name]=dict(worlds=meta['worlds'],file_sha256=meta['trace']['sha256'],
                            finite=True,hip_limit_ok=True,profiles_checked=True)
    assert sum(m['worlds'] for m in sims.values())==s['total_worlds']==618
    assert s['weights_verified'] and s['prior_step_evidence']==prior_step_checks()
    class Reader(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links=[]
            self.ids=set()
            self.tables=0
            self.images=0
            self.row=None
        def handle_starttag(self,tag,attrs):
            x=dict(attrs)
            if 'id' in x:
                self.ids.add(x['id'])
            if tag in ('img','a'):
                self.links.append(x.get('src') or x.get('href'))
            if tag=='img':
                self.images+=1
            if tag=='table':
                self.tables+=1
                self.cols=None
            if tag=='tr':
                self.row=0
            if tag in ('th','td'):
                self.row+=1
        def handle_endtag(self,tag):
            if tag=='tr':
                if self.cols is None:
                    self.cols=self.row
                assert self.row==self.cols
    parsed=Reader()
    parsed.feed((OUT/'RESULTS.html').read_text())
    assert parsed.images==5 and parsed.tables>=30
    for link in parsed.links:
        if link.startswith('#'):
            assert link[1:] in parsed.ids
        elif link!='audit.json':
            assert (OUT/unquote(link)).is_file(),link
    md=(OUT/'RESULTS.md').read_text()
    cmds=re.findall(r'```bash\n(.*?)\n```',md,flags=re.S)
    assert len(cmds)==4
    for cmd in cmds:
        subprocess.run(['bash','-n'],input=cmd,text=True,check=True)
        assert 'mjlab.sh train' not in cmd and '--rebuild' not in cmd
    pics={}
    for p in sorted(PLOTS.glob('*.png')):
        with Image.open(p) as img:
            img.load()
            pics[p.name] = list(img.size)
            assert img.width>=2000 and img.height>=1200
    assert len(pics)==5
    branch = git('branch','--show-current').strip()
    status = git('status','--short')
    before = (OUT/'status_before.txt').read_text()
    script = Path(__file__).resolve().relative_to(Path.cwd().resolve())
    own = '?? '+str(script)
    assert branch=='26_wheelleg' and len(before.splitlines())==10
    assert [l for l in status.splitlines() if l!=own]==before.splitlines(),status
    assert not git('diff','--cached','--name-only')
    base = (OUT/'existing_changes.sha256').read_text().splitlines()
    assert len(base)==10 and all(sha(line[66:])==line[:64] for line in base)
    assert not git('diff','--name-only','--','resources','deployment')
    assert git('rev-parse','HEAD').strip()=='560f61cedd11801868b2f6b267475063d7c3f200'
    (OUT/'status_after.txt').write_text(status)
    files = [p for p in OUT.iterdir() if p.is_file() and p.name!='audit.json']+list(PLOTS.glob('*.png'))
    sources = ['docs/mjlab-fudan-ppo-jump.md','docs/mjlab-fudan-ppo-step.md',
               'scripts/agent/fudan_ppo_step/eval_handoff.py','scripts/agent/fudan_ppo_step/evaluate_sysid.py',
               'scripts/agent/real2sim/fit_leg_length_response.py']
    pkg=Path('mjlab_training/src/ct_mjlab/envs/chuanliantui')
    sources += [str(pkg/f'fudan_ppo_{task}'/f) for task in ('jump','step') for f in ('config.py','env.py')]
    sources += [str(pkg/f) for f in ['fudan_ppo_jump/landing.py','huananhu_action.py','fudan_ppo_walk/fudan_ppo_walk.py']]
    audit_info=dict(passed=True,branch=branch,head=git('rev-parse','HEAD').strip(),status_before=before.splitlines(),
                    status_after=status.splitlines(),existing_files_unchanged=10,staged=0,raw_handoff_matches_zip=True,
                    script=str(script),script_sha256=sha(script),python=sys.executable,
                    versions={p:version(p) for p in ('numpy','scipy','matplotlib','onnxruntime','torch','mujoco','warp-lang')},
                    geometry_from_hips_max_abs_mm=geometry,angle_inverse_max_error_deg=max(
                        max(x['raw_angle_inverse_max_error_deg']) for x in r['trials'].values() if x['policy_available']),
                    real_phases_checked=True,real_correlation_pair_recheck=84,step_review_excluded=True,
                    onnx_policy_episodes=19,optimizer_updates=0,models_verified=True,warp=sims,
                    plots=pics,report_tables=parsed.tables,local_links_checked=len(parsed.links),shell_blocks_syntax=len(cmds),
                    source_sha256={k:sha(k) for k in sources},evidence_sha256={str(p.relative_to(OUT)):sha(p) for p in sorted(files)})
    dump(OUT/'audit.json',audit_info)
    print('PASS',len(geometry),'geometry checks,',s['total_worlds'],'finite Warp paths,',parsed.tables,'tables,',
          len(pics),'plots, 10 untouched changes\n'+status)


def main():
    opts=('verify','real','jump','step','paired','sensitivity','summary','plots','report','audit','all')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=opts)
    stage=parser.parse_args().stage
    if not __debug__ or Path(sys.prefix).resolve()!=Path('mjlab_training/.venv').resolve():
        raise RuntimeError('Run from the repository root with mjlab_training/.venv/bin/python and assertions enabled')
    sys.dont_write_bytecode=True
    PLOTS.mkdir(parents=True,exist_ok=True)
    if stage in ('verify','all'):
        if not (OUT/'status_before.txt').exists():
            own='?? '+str(Path(__file__).resolve().relative_to(Path.cwd().resolve()))
            lines=[s for s in git('status','--short').splitlines() if s!=own]
            (OUT/'status_before.txt').write_text(''.join(s+'\n' for s in lines))
            (OUT/'existing_changes.sha256').write_text(''.join(sha(s[3:])+'  '+s[3:]+'\n' for s in lines))
        verify()
    if stage in ('real','all'):
        real_diagnosis()
    for which in ('jump','step','paired','sensitivity'):
        if stage==which:
            gpu(which)
        if stage=='all':
            with (OUT/(which+'_gpu.log')).open('w') as fp:
                subprocess.run([sys.executable,'-B','-u','-m','scripts.agent.fudan_ppo_jump.diagnose_20261217_handoff',which],
                               check=True,stdout=fp,stderr=subprocess.STDOUT)
    if stage in ('summary','all'):
        stage3()
    if stage in ('plots','all'):
        plots()
    if stage in ('report','all'):
        report()
        browser_report()
    if stage in ('audit','all'):
        audit()


if __name__=='__main__':
    main()
