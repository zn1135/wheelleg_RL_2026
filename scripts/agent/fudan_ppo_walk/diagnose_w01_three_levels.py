"""W01 frozen walk diagnosis. Run with the mjlab venv, PYTHONPATH=mjlab_training/src:."""
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT/'artifacts/fudan_ppo_walk'
OUT = ART/'20261217-w01-three-level-diagnosis-01'
SCREEN = ART/'20261209-walk-parking-fix-screen-01/screen.py'
ZIP = Path.home()/'桌面/交接包/20261217_Walk4400_v26_平地三档辨识与续训_首段_3e78622d.zip'
PKG = OUT/'unpacked'/ZIP.stem
MODEL = ROOT/'logs/mjlab/fudan_ppo_walk/20261210_walk_lowh_wheeldr_resume4000_to5000_01/model_4400.pt'
PT_SHA = 'b4bbcc90b528184ee46870bd677c97a676f8039b3322ffe8f5aab391e34746b3'
ZIP_SHA = '321c3fdb34d57149e3818a6809245b4499dbae3b962c121a38c20ee18db8a806'
HEIGHT = np.array([.17648, .23824, .30])
LEVEL = ['low', 'mid', 'high']
ORDER = [0, 1, 3, 4, 2, 5]
SIGN = np.array([1, 1, -1, -1, 1, -1])
BIASES = [0, 57.72, 100, 122.5, 145]
N = 1100  # 11 s per GPU batch, 100 Hz policy
SEEDS = range(61, 67)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, values):
    (OUT/name).write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False,
                                    default=lambda a: a.tolist())+'\n')


def read(path):
    return json.loads(path.read_text())


def data():
    with np.load(PKG/'data/W01.npz', allow_pickle=False) as z:
        return dict(z)


def windows():
    with (PKG/'data/zero_windows.csv').open(encoding='utf-8-sig') as f:
        return [tuple(int(row[k]) for k in ('start_pd','stop_pd_exclusive','first_after2s'))
                for row in csv.DictReader(f)]


def audit():
    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from scripts.agent.real2sim.replay_fudan_direct import gravity
    import onnxruntime as ort
    assert sha(ZIP) == ZIP_SHA
    with zipfile.ZipFile(ZIP) as src:
        if not PKG.exists():
            src.extractall(OUT/'unpacked')
        for entry in src.namelist():
            assert (OUT/'unpacked'/entry).read_bytes() == src.read(entry)
    interface = read(PKG/'model/interface.json')
    onnx = PKG/'model/policy.onnx'
    assert interface['checkpoint_sha256'] == sha(MODEL) == PT_SHA
    assert sha(onnx) == interface['onnx_sha256']
    tools = {}
    for cmd in ('tools/example.py', 'tools/dataset.py --onnx', 'tools/audit.py'):
        tools[cmd] = subprocess.check_output([sys.executable, '-B', *cmd.split()], cwd=PKG, text=True)
    z = data()
    policy, meta = load_policy(MODEL)
    assert meta['iterations'] == 4400 and not meta['partial_update']
    assert not meta['dr'].get('walk_parking_fix')
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    net = ort.InferenceSession(str(onnx), opt, providers=['CPUExecutionProvider'])
    pred = np.concatenate([net.run(None, {k:z[k][i:i+1] for k in ('obs','obs_history')})[0]
                           for i in range(len(z['obs']))])
    pt = policy.act_inference(torch.from_numpy(z['obs']), torch.from_numpy(z['obs_history']))[0].numpy()
    np.testing.assert_allclose(pred, pt, atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(pred, z['actions'], atol=2e-5, rtol=1e-5)
    # 只逆算用于核对，实测网络输入原样保留。
    ix = np.searchsorted(z['pd_ns'], z['request_ns'][1:])
    assert np.array_equal(z['pd_ns'][ix], z['request_ns'][1:])
    np.testing.assert_allclose(gravity(z['quat_wxyz'][ix]),z['obs'][1:,3:6],rtol=0.,atol=2e-5)
    x,y,v = z['obs'][1:,3:6].T
    s,c = np.sin(np.deg2rad(2)),np.cos(np.deg2rad(2))
    imu = np.rad2deg(np.c_[np.arctan2(y, s*x-c*v),np.arcsin(c*x+s*v)])
    err = abs(imu-z['euler_deg'][ix,:2]).max(0)
    assert max(err)<.001
    nominal = meta['control']['nominal_leg_positions']
    np.testing.assert_allclose(z['obs'][1:,9:13],z['pd_position'][ix]-nominal,atol=2e-6)
    from scripts.agent.real2sim.fit_leg_length_response import leg_pose
    e = abs(leg_pose(z['position'][:,:4])[0]-z['leg_m']).max()
    assert e < 1e-5
    assert np.array_equal(z['policy_first_pd'], np.arange(0,len(z['pd_ns']),2))
    assert np.array_equal(z['model_command'], z['policy_command'][z['pd_to_policy']])
    assert (z['request_ns'][z['pd_to_policy']] < z['pd_ns']).all()
    assert (z['submit_begin_ns'] >= z['pd_ns'][:,None]).all()
    np.testing.assert_allclose(z['model_torque_clipped']*SIGN,z['applied_nm'],atol=1e-5)
    return dict(zip_sha256=ZIP_SHA, onnx_sha256=sha(onnx), npz_sha256=sha(PKG/'data/W01.npz'),
                interface_sha256=sha(PKG/'model/interface.json'), tools=tools,
                samples=len(pt), max_abs_pt_onnx=abs(pt-pred).max(),
                max_abs_onnx_actions=abs(pred-z['actions']).max(), leg_check_max_m=e,
                roll_pitch_check_max_deg=err, nominal_rad=nominal, motor_order=z['motor_order'],
                command_sampling=interface['training_command_sampling'], parking_fix=False,
                height_reward=meta['height_reward'], posture_reward=meta['posture_reward'],
                quality=read(PKG/'data/quality.json'), source_quality=read(PKG/'data/source_quality.json'))


def segments(x):
    edges = np.flatnonzero(np.r_[True,x[1:] != x[:-1],True])
    return list(zip(edges,edges[1:]))


def cases(z, frozen):
    cases, commands = [], []
    def add(tag, u, seeds=SEEDS, variant='base'):
        for seed in seeds:
            cases.append(dict(tag=tag, seed=seed, variant=variant, steps=len(u)))
            commands.append(np.pad(u, ((0,N-len(u)),(0,0)), mode='edge'))

    def constant(h,v=0.,n=N):
        return np.tile([v,0.,h],(n,1))

    for variant in (['base','pitch0', 'wheel5','fast_hip'] + [f'bias{x}' for x in BIASES]
                    if frozen else ['base','pitch0']):
        if variant not in ('wheel5','fast_hip'):
            for name,h in zip(LEVEL, HEIGHT):
                for speed in (0,.5,1.5):
                    add(f'hold_{name}_{speed}',constant(h,speed,1000),variant=variant)
        for h in [HEIGHT[0],.186,*HEIGHT[1:]]:
            u = constant(h)
            u[:300,0] = 1.
            add(f'stop_{h}',u,variant=variant)
        for j,(start,end,_) in enumerate(windows(),1):
            u = z['policy_command'][start//2-300:end//2].copy()
            add(f'w{j}',u,variant=variant)
            if variant == 'base':
                u[:,2] = HEIGHT[0]
                add(f'w{j}_low',u)
    # 8 s 分块，除首块外先回放前 3 s，保留完整 W01 逐拍掩码。
    for i in range(0,len(z['policy_command']),800):
        u = z['policy_command'][max(i-300,0):i+800]
        for variant in (['base','bias0'] if frozen else ['base']):
            add(f'block_{i}',u,seeds=SEEDS[:3],variant=variant)
    for src,dst in ((0,1),(1,2),(1,0),(0,2)):
        for ms in (0,20,30,40,50,1000):
            u = constant(HEIGHT[src],n=800)
            u[400:400+ms//10,2] = HEIGHT[dst]
            add(f'pulse_{src}_{dst}_{ms}',u)
    return cases,np.stack(commands,axis=1).astype('f')


def simulate(screen, policy, meta, z, frozen):
    from ct_mjlab.fudan_ppo_walk.measurement import configure_samples, update_evaluation_commands
    from ct_mjlab.fudan_ppo_walk.selected_policy import rotate_gravity
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_sim2sim_config
    name = 'frozen' if frozen else 'nominal'
    rows,u = cases(z,frozen)
    save(name+'_cases.json',rows)
    batch = [dict(id=str(i), seed=r['seed'],randomized=False,
                  case=dict(id='paired_w01',segments=[dict(command=u[0,i].tolist())]))
             for i,r in enumerate(rows)]
    print(name,len(rows),'worlds',flush=True)
    context = screen.plant(meta['dr']['noise_scales']) if frozen else nullcontext(
        (screen.physics.FudanEnv,configure_samples,None))
    with context as (Env,place,_), tempfile.TemporaryDirectory(dir=OUT) as scratch:
        cfg = screen.config(meta)
        cfg.domain_rand.nominal_offset_range = (0.,0.)
        delay = screen.evaluate.from_task_config(cfg) if frozen else from_sim2sim_config(cfg)
        env = Env(len(rows),seed=50001,device='cuda:0',randomized=True,cfg=cfg,
                  reset_contract=meta['reset_contract'],disturbances=delay)
        try:
            # 消除不同世界坐标和随机标称角浮点舍入对配对的影响。
            a,sim = env.action,env.env.sim
            assert sim.data.qpos.is_cuda and next(policy.parameters()).is_cuda
            a._nominal_pos[:,a._leg_action_ids] = a._nominal_pos.new_tensor(cfg.control.nominal_leg_positions)
            a._nominal_pos[:,a._wheel_action_ids] = 0.
            a.nominal_offset.zero_()
            env.env.scene.env_origins.zero_()
            obs,_ = place(env,batch,Path(scratch))
            assert not env.noise_mask.any() and not a._spring_force_bias.any()
            v0 = sim.data.qvel.cpu().numpy().copy()
            q0 = sim.data.qpos.cpu().numpy().copy()
            assert np.unique(q0,axis=0).shape[0]==1, np.ptp(q0,axis=0)
            assert np.array_equal(v0,np.stack([v0[r['seed']-61] for r in rows]))
            assert len(np.unique(v0,axis=0)) == len(SEEDS)
            if frozen:
                # 仅这些对照行改变弹簧、轮动作延迟或髋响应，其它行保留 screen.plant。
                a.disturbances.action_steps[[r['variant']=='wheel5' for r in rows]] = 5
                fast = [r['variant']=='fast_hip' for r in rows]
                a._hip_torque_ticks[fast] = 0
                a._hip_torque_fraction[fast] = 0
                a._hip_torque_alpha[fast] = 1
                ids = torch.tensor([i for i,r in enumerate(rows) if r['variant'].startswith('bias')],device=env.device)
                bias = obs.new_tensor([float(rows[i]['variant'][4:]) for i in ids.tolist()])[:,None]
            ref = obs.new_tensor([0 if r['variant']=='pitch0' else -np.pi/90 for r in rows])
            cmds = obs.new_tensor(u)
            apply = a.apply_actions
            record = []
            valid = torch.ones(len(rows),device=env.device,dtype=torch.bool)
            def capture():
                tick = a._pd_tick
                apply()
                q,v = sim.data.qpos,sim.data.qvel
                if frozen:
                    x = (.01-q[:,a._spring_q_adr][ids]).clamp(min=0.)
                    linear = (x*(150/.09)).clamp(max=150.) + bias - 50*v[:,a._spring_v_adr][ids]
                    sim.data.ctrl[ids[:,None],a._spring_ids] = linear.clamp(0.,250.)
                valid.logical_and_(torch.isfinite(torch.cat((q[:],v[:],sim.data.ctrl[:],a.torques),1)).all(1))
                if tick == 0:
                    record.append(torch.cat((q[:,2:7],v[:,:3],q[:,a._motor_q_adr],v[:,a._motor_v_adr],
                                            a.torques,sim.data.ctrl[:,a._spring_ids],a.raw_action),1))
            traces,done = [],[]
            with patch.object(a,'apply_actions',capture):
                for t in range(N):
                    obs = update_evaluation_commands(env,cmds[t],obs)
                    current = rotate_gravity(obs,ref)
                    history = rotate_gravity(env.history.view(-1,5,25),ref[:,None]).flatten(1)
                    action,_ = policy.act_inference(current,history)
                    obs,_,_,d,_,_ = env.step(action,auto_reset=False,resample=False)
                    assert len(record)==2 and not sim.wp_data.overflow.numpy().any()
                    traces.append(torch.stack(record).cpu().numpy())
                    done.append(d.cpu().numpy())
                    record.clear()
                    if t%200==0:
                        print(name,t,'done',sum(np.any(done,axis=0)),flush=True)
            tr = np.concatenate(traces)
            assert valid.all() and np.isfinite(tr).all()
            np.savez(OUT/(name+'.npz'),trace=tr,done=np.array(done),cmd=u,q0=q0,v0=v0)
            return dict(worlds=len(rows),gpu=torch.cuda.get_device_name(),physical_steps_per_world=N*10,
                        dt_s=env.env.physics_dt,plant=screen.frozen.PLANT if frozen else 'default linear 150 N',
                        compiled_mass_kg=sim.mj_model.body_mass.sum(), delays=delay.record(),
                        done_worlds=int(np.any(done,axis=0).sum()),finite=True,overflow=False,
                        file_sha256=sha(OUT/(name+'.npz')),cases_sha256=sha(OUT/(name+'_cases.json')))
        finally:
            env.close()


def gpu(z):
    spec = importlib.util.spec_from_file_location('w01_screen', SCREEN)
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    policy,meta = screen.load_policy(MODEL,'cuda:0')
    policy.requires_grad_(False)
    result = {}
    for frozen in (True,False):
        result['frozen' if frozen else 'nominal'] = simulate(screen,policy,meta,z,frozen)
    with np.load(OUT/'nominal.npz') as n,np.load(OUT/'frozen.npz') as f:
        for key in ('v0','q0'):
            np.testing.assert_array_equal(n[key][:6],f[key][:6])
    return result


def rms(x):
    return np.sqrt(np.mean(np.square(x,dtype=float),axis=0))


def dist(x):
    return dict(median=np.median(x,axis=0),p95=np.percentile(x,95,axis=0),max=np.max(x,axis=0))


def feedback(z):
    # 按每轴唯一接收时间回查之前的提交。相关峰仅估算时差，不推定电机响应因果。
    result, stamps = [], []
    for k in range(4):
        rx = z['feedback_ns'][:,k]
        fresh = np.r_[True,np.diff(rx)>0] & z['feedback_nm_valid'][:,k]
        ids = np.flatnonzero(fresh)
        sent = z['submit_begin_ns'][:,k]
        pd = z['pd_ns']
        idx = np.searchsorted(pd,rx[ids],side='right')-1
        stamp = np.full(len(rx),-1)
        stamp[ids] = idx
        stamps.append(stamp)
        lag_r = []
        for lag in range(0,41):
            j = np.searchsorted(sent,rx[ids]-lag*1000000,side='right')-1
            ok = (j>=0)&(idx>=0)&z['fit_mask'][ids]&z['fit_mask'][j]
            lag_r.append(np.corrcoef(z['applied_nm'][j[ok],k],z['feedback_nm'][ids[ok],k])[0,1])
        result.append(dict(unique=len(ids),peak_lag_ms=int(np.argmax(lag_r)),correlation_0_to_40_ms=lag_r,
                           request_to_first_pd_ms=dist((pd[z['policy_first_pd']]-z['request_ns'])*1e-6),
                           pd_to_submit_ms=dist((sent-pd)*1e-6)))
    return stamps,result


def real_stats(z,mask,stamps,nominal):
    if not mask.any():
        return dict(n=0)
    fb = [z['feedback_nm'][(s>=0)&mask[s]&z['fit_mask'],k] for k,s in enumerate(stamps)]
    return dict(n=mask.sum(),leg_m=np.median(z['leg_m'][mask],0),leg_p10_p90_m=np.percentile(z['leg_m'][mask],[10,90],0),
                geometry_height_m=np.median(z['geometry_height_m'][mask]),
                roll_pitch_deg=np.median(z['euler_deg'][mask,:2],0),
                hip_relative_model_rad=np.median(z['pd_position'][mask]-nominal,0),
                hip_applied_nm=np.median(z['applied_nm'][mask,:4],0),
                hip_feedback_unique_n=[len(v) for v in fb],
                hip_feedback_nm=[np.median(v) if len(v) else None for v in fb])


def spectrum(x):
    from scipy.signal import periodogram
    return periodogram(x,fs=200.,window='hann',detrend='constant',axis=0)


def oscillation(speed,angles,tau,limits):
    vals = np.column_stack((speed,angles))
    f,p = spectrum(vals)
    result = dict(n=len(speed),peak_mps=max(abs(speed)),rms_mps=rms(speed),mean_mps=np.mean(speed),
                  ac_rms_mps=np.std(speed),torque_rms_nm=rms(tau),limit_pct=100*limits.mean(0),
                  roll_pitch_ptp_deg=np.ptp(angles,axis=0),resolution_hz=f[1])
    for key,lo,hi in [('full',0.01,100),('low',.5,3),('roll_band',8,14)]:
        m = (f>=lo)&(f<=hi)
        result[key] = dict(peak_hz=f[m][np.argmax(p[m],axis=0)],band_rms=np.sqrt(p[m].sum(0)*f[1]))
    return result


def aggregate(items):
    def median(v):
        if isinstance(v[0],dict):
            return {k:median([x[k] for x in v]) for k in v[0]}
        return np.median(v,axis=0)
    return dict(median=median(items),seeds=items)


def decode(t):
    from scripts.agent.real2sim.fit_leg_length_response import leg_pose
    w,x,y,v = np.moveaxis(t[...,1:5],-1,0)
    angles = np.rad2deg(np.stack((-np.arctan2(2*(w*x+y*v),1-2*(x*x+y*y)),
                                 np.arcsin(np.clip(2*(w*y-v*x),-1,1))),-1))
    q = t[...,8:14][...,ORDER]
    leg,tilt,_ = leg_pose(q[...,:4]*SIGN[:4])
    return dict(leg_m=leg,geometry_height_m=(leg*np.cos(tilt)).mean(-1),base_height_m=t[...,0],
                speed=(t[...,16]-t[...,19])*.0525/2,world_xy=np.linalg.norm(t[...,5:7],axis=-1),
                angles=angles,applied=t[...,20:26][...,ORDER]*SIGN,spring=t[...,26:28],
                actions=t[...,28:34],hip_rad=q[...,:4])


def steady(t,nominal):
    d = decode(t)
    return dict(base_height_m=np.median(d['base_height_m']),leg_m=np.median(d['leg_m'],0),
                geometry_height_m=np.median(d['geometry_height_m']),hip_applied_nm=np.median(d['applied'][:,:4],0),
                roll_pitch_deg=np.median(d['angles'],0),hip_relative_model_rad=np.median(d['hip_rad']-nominal,0),
                spring_n=np.median(d['spring'],0),wheel_rms_mps=rms(d['speed']),
                wheel_median_mps=np.median(d['speed']),leg_std_mm=d['leg_m'].std(0)*1000)


def parking(t):
    d = decode(t)
    out = oscillation(d['speed'],d['angles'],d['applied'],abs(d['applied'])>=np.array([40]*4+[3.9]*2)-1e-6)
    out.update(world_xy_peak_mps=d['world_xy'].max(),world_xy_rms_mps=rms(d['world_xy']),
               leg_m=np.median(d['leg_m'],0))
    return out


def load_sim(name,proof):
    for file,key in [(name+'.npz','file_sha256'),(name+'_cases.json','cases_sha256')]:
        assert sha(OUT/file)==proof['gpu'][name][key]
    rows = read(OUT/(name+'_cases.json'))
    with np.load(OUT/(name+'.npz')) as f:
        tr,done,cmd = f['trace'],f['done'],f['cmd']
        assert np.isfinite(tr).all() and np.isfinite(cmd).all()
    groups = {}
    for i,row in enumerate(rows):
        tag = row['tag']
        n = row['steps']
        groups.setdefault((row['variant'],tag),[]).append(i)
        if done[:n,i].any():
            print('terminated',name,row,np.argmax(done[:,i]))
    return {key:(tr[:rows[ix[0]]['steps']*2,ix],done[:rows[ix[0]]['steps'],ix],cmd[:rows[ix[0]]['steps'],ix])
            for key,ix in groups.items()}


def pulse(t,base,direction):
    a,b = decode(t[800:960]),decode(base[800:960])
    delta = a['leg_m']-b['leg_m']
    pre,pre0 = decode(t[640:800]),decode(base[640:800])
    return dict(pre_leg_delta_mm=abs(pre["leg_m"]-pre0["leg_m"]).max()*1000,
                pre_wheel_delta_mps=abs(pre["speed"]-pre0["speed"]).max(),leg_peak_mm=abs(delta).max(0)*1000,directional_leg_mm=(direction*delta).max(0)*1000,
                delta_hip_peak_nm=abs(a['applied'][:,:4]-b['applied'][:,:4]).max(),
                hip_peak_nm=abs(a['applied'][:,:4]).max(),wheel_delta_peak_mps=max(abs(a['speed']-b['speed'])),
                roll_pitch_delta_deg=abs(a['angles']-b['angles']).max(0),
                leg_last100ms_delta_mm=abs(delta[-20:]).max()*1000)


def real_events(z):
    tags = z['height_level']
    runs = segments(tags)
    actions = z['actions'][z['pd_to_policy']][:,ORDER]
    jumps = abs(np.diff(actions,axis=0,prepend=actions[:1]))
    events = []
    time = (z['pd_ns']-z['pd_ns'][0])*1e-9
    for k,(i,j) in enumerate(runs[1:],1):
        direction = np.sign(int(tags[i])-int(tags[i-1]))
        leg = z['leg_m']*1000
        angle = z['euler_deg'][:,:2]
        target = (HEIGHT[tags[i]+1]-.03648)*1000
        base = np.median(leg[max(0,i-10):i],0)
        def metrics(s):
            return dict(n=len(leg[s]),hip_peak_nm=abs(z['applied_nm'][s,:4]).max(),
                        action_jump_inf=jumps[s].max(),leg_ptp_mm=np.ptp(leg[s],axis=0),
                        roll_pitch_ptp_deg=np.ptp(angle[s],axis=0))
        pre = slice(max(0,i-60),i)
        post = slice(i,i+60)
        step = slice(i,min(i+60,j))
        events.append(dict(to_run=k+1,from_level=tags[i-1],to_level=tags[i],start_s=time[i],pd=j-i,
                           short=j-i<10,prev_short=i-runs[k-1][0]<10,pre=metrics(pre),post=metrics(post),
                           edge_jump_inf=jumps[i].max(),edge_jump_by_axis=jumps[i],
                           edge_hip_jump_nm=abs(z['applied_nm'][i,:4]-z['applied_nm'][i-1,:4]).max(),
                           directed_excursion_mm=((leg[post]-base)*direction).max(0),
                           overshoot_while_active_mm=np.maximum(0,((leg[step]-target)*direction).max(0)),
                           beyond_old_baseline_mm=abs(leg[post]-base).max(0),
                           near_other_edges=int(np.count_nonzero(abs(np.array([a for a,b in runs[1:]])-i)<60)-1)))
    def summarize(items):
        flat = [dict(edge_jump_inf=e['edge_jump_inf'],edge_hip_jump_nm=e['edge_hip_jump_nm'],
                     pre_hip_nm=e['pre']['hip_peak_nm'],post_hip_nm=e['post']['hip_peak_nm'],
                     change_of_peak_nm=e['post']['hip_peak_nm']-e['pre']['hip_peak_nm'],
                     leg_excursion_mm=max(e['directed_excursion_mm']),overshoot_mm=max(e['overshoot_while_active_mm']),
                     post_roll_pitch_ptp_deg=e['post']['roll_pitch_ptp_deg'],
                     pre_roll_pitch_ptp_deg=e['pre']['roll_pitch_ptp_deg']) for e in items]
        return dict(n=len(items),**{key:dist([v[key] for v in flat]) for key in flat[0]})
    short = [e for e in events if e['short']]
    assert len(events)==62 and len(short)==23
    return dict(all=summarize(events),short_entries=summarize(short),
                isolated_short_entries=summarize([e for e in short if e['near_other_edges']==1]),
                run12_13_14=events[11:13],events=events)


def filter_ch5(x,enter,leave,ms):
    # 每 5 ms 采样，候选连续经过完整驻留时间才切换。初值取第一拍。
    out = np.zeros_like(x)
    active = pending = int(np.sign(x[0])) if abs(x[0])>=enter else 0
    since = 0
    for i,value in enumerate(x):
        if abs(value)>=enter:
            desired = 1 if value>0 else -1
        elif active*int(value)>=leave:
            desired = active
        else:
            desired = 0
        if pending != desired:
            pending,since = desired,i
        if (i-since)*5>=ms:
            active = pending
        out[i] = active
    return out


def filters(z):
    x = z['operator'][:,4]
    raw = np.sign(x)
    r = segments(raw)
    adopted = segments(z['height_level'])
    assert len(r)==len(adopted) and all(raw[i]==z['height_level'][a] for (i,j),(a,b) in zip(r,adopted))
    intended = []
    active = raw[0]
    for i,j in r:
        if j-i>=20 and raw[i]!=active:
            intended.append((i,j))
            active = raw[i]
    scores = []
    for enter,leave in [(1,1),(10,10),(20,20),(20,10),(50,25),(300,150),(550,275)]:
        for ms in (0,30,40,50,80,100,150):
            out = filter_ch5(x,enter,leave,ms)
            transitions = np.flatnonzero(np.diff(out))+1
            times,miss = [],[]
            for i,j in intended:
                found = transitions[(transitions>=i)&(transitions<j)&(out[transitions]==raw[i])]
                if len(found):
                    times.append((z['pd_ns'][found[0]]-z['pd_ns'][i])*1e-6)
                else:
                    miss.append(i*.005)
            retained = [n+1 for n,((i,j),(a,b)) in enumerate(zip(r,adopted))
                        if b-a<10 and (out[i:j]==raw[i]).any()]
            scores.append(dict(enter=enter,leave=leave,dwell_ms=ms,switches=len(transitions),
                               removed=len(r)-1-len(transitions),rejected_23=23-len(retained),
                               kept_short_runs=retained,matched=len(times),missed_s=miss,
                               delay_ms=dist(times),delay_each_ms=times,
                               extra_edges=len(transitions)-len(times)))
    # 先经过 5 ms 状态机，再按真实请求时刻取样并保持到 PD 采用。
    chosen = filter_ch5(x,20,10,50)
    rid = np.searchsorted(z['pd_ns'],z['request_ns'][1:])
    np.testing.assert_array_equal(x[rid],z['policy_request_ch5'][1:])
    delivered = np.r_[z['height_level'][0],chosen[rid]][z['pd_to_policy']]
    changes = np.flatnonzero(np.diff(delivered))+1
    assert len(changes)==len(intended)
    delay = []
    for k,(i,j) in zip(changes,intended,strict=True):
        assert i<=k<j and delivered[k]==raw[i]
        a = adopted[next(n for n,(start,_) in enumerate(r) if start==i)][0]
        delay.append((z['pd_ns'][k]-z['pd_ns'][a])*1e-6)
    return dict(delivered_switches=len(changes),pd_extra_ms=dist(delay),pd_each_ms=delay,
                raw_lt10=sum(j-i<10 for i,j in r),stable_proxy_s=[i*.005 for i,j in intended],
                nominal_short=23,actual_lt50_ms=24,scores=scores,
                chosen=next(v for v in scores if (v['enter'],v['leave'],v['dwell_ms'])==(20,10,50)))


def real_report(z,proof):
    hip,lag = feedback(z)
    h = dict(feedback_lag=lag,groups={},runs={},steady={},matched={})
    p = dict(real={},gpu={})
    c = dict(observed=real_events(z),filters=filters(z),gpu={})
    def describe(m):
        return real_stats(z,m,hip,proof['nominal_rad'])
    held = z['height_held500']
    keep = held & z['fit_mask']
    vx,yaw,_ = z['model_command'].T
    for k,level in enumerate(LEVEL):
        m = z['height_level']==k-1
        h['groups'][level] = dict(held500=describe(m&held),fit_held500=describe(m&keep),
                                  slow_straight=describe(m&keep&(abs(vx)<=.5)&(abs(yaw)<=.1)&~z['zero_command']),
                                  zero=describe(m&keep&z['zero_command']),
                                  zero2s=describe(m&keep&z['zero_command_2s']))
    runs = segments(z['height_level'])
    for k in [3,6,12,13,14]:
        i,j = runs[k-1]
        mask = np.zeros_like(held)
        mask[i:j] = True
        h['runs'][k] = describe(keep&mask)
    for j,(a,b,i) in enumerate(windows(),1):
        s = slice(i,b)
        q = oscillation(z['wheel_speed_proxy_mps'][s],z['euler_deg'][s,:2],
                        z['applied_nm'][s],z['torque_limited'][s])
        q.update(hip_feedback_rms_nm=[rms(z['feedback_nm'][(ix>=i)&(ix<b),k]) for k,ix in enumerate(hip)],
                 fit_n=z['fit_mask'][s].sum(),after2_start_pd=i,levels=np.bincount(z['height_level'][s]+1,minlength=3),
                 before2_limit_pct=100*z['torque_limited'][a:i].mean(0),
                 pre3_limit_pct=100*z['torque_limited'][a-600:a].mean(0))
        p['real'][f'w{j}'] = q
        for label,start in [('full',a),('after2',i)]:
            mask = np.zeros_like(held)
            mask[start:b]=True
            h['runs'][f'w{j}_{label}'] = dict(fit=describe(mask&z['fit_mask']),held_fit=describe(mask&keep))
    return h,p,c


def immediate(z,c):
    # 固定请求观测与前四帧，仅回退本帧高度，量化一次推理的直接高度效应。
    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    net,_ = load_policy(MODEL)
    k = np.flatnonzero(np.diff(z['policy_height_level']))+1
    obs = torch.from_numpy(z['obs'][k])
    hist = torch.from_numpy(z['obs_history'][k])
    act = net.act_inference(obs,hist)[0].numpy()
    np.testing.assert_allclose(act,z['actions'][k],atol=2e-5,rtol=1e-5)
    obs[:,8] = torch.from_numpy(z['obs'][k-1,8])
    hist[:,-17] = obs[:,8]
    alt = net.act_inference(obs,hist)[0].numpy()
    delta = (act-alt)[:,ORDER]
    for e,d in zip(c['observed']['events'],delta,strict=True):
        e['height_only_action_delta'] = d
    short = z['short_height_run'][z['policy_first_pd'][k]]
    c['direct_short_action_inf'] = dist(abs(delta[short]).max(1))
    c['direct_short_hip_pd_unclipped_nm'] = dist(10*abs(delta[short,:4]).max(1))


def analyze_sim(z,proof,h,p,c):
    waves,matched = {},{}
    for name in ('nominal','frozen'):
        groups = load_sim(name,proof)
        p['gpu'][name],h['steady'][name],c['gpu'][name] = {},{},{}
        for (v,tag),(tr,done,u) in groups.items():
            if tag.startswith('block'):
                continue
            ids = np.flatnonzero(~done.any(0))
            if tag.startswith('hold'):
                stats = [steady(tr[1000:,i],proof['nominal_rad']) for i in ids]
                group = h['steady'][name].setdefault(v,{})
            elif tag.startswith('pulse'):
                src,dst,ms = map(int,tag.split('_')[1:])
                base = groups[v,f'pulse_{src}_{dst}_0'][0]
                np.testing.assert_array_equal(tr[0,:,:28],base[0,:,:28])
                stats = [pulse(tr[:,i],base[:,i],np.sign(dst-src)) for i in ids]
                group = c['gpu'][name]
            else:
                begin = 1000
                if tag.startswith('w'):
                    a,b,i = windows()[int(tag[1])-1]
                    begin = i-a+600
                    if tag in ('w1','w2'):
                        assert np.array_equal(u[:,0],z['policy_command'][a//2-300:b//2])
                    else:
                        assert np.allclose(u[:,:,2],HEIGHT[0])
                    assert len(tr)-begin==b-i
                    if v=='base':
                        waves[name,tag] = decode(tr[:,ids[0]])
                stats = []
                for ix in ids:
                    m = parking(tr[begin:,ix])
                    m['early_wheel_limit_pct'] = 100*(abs(tr[600:begin,ix][:,[22,25]])>=3.9-1e-6).mean(0)
                    stats.append(m)
                group = p['gpu'][name].setdefault(v,{})
            group[tag] = dict(aggregate(stats) if stats else {},successfully_traced_seeds=ids+61,
                              terminated_seeds=np.flatnonzero(done.any(0))+61)
        for v in (['base','bias0'] if name=='frozen' else ['base']):
            legs,valid = [],[]
            for i in range(0,len(z['policy_command']),800):
                tr,d,u = groups[v,f'block_{i}']
                skip = min(300,i)
                np.testing.assert_array_equal(u[skip:,0],z['policy_command'][i:i+800])
                legs.append(decode(tr[2*skip:])['leg_m'])
                valid.append(np.repeat(~np.maximum.accumulate(d,axis=0)[skip:],2,axis=0))
            matched[name if v=='base' else 'linear0'] = (np.concatenate(legs),np.concatenate(valid))
    common = np.logical_and.reduce([y for x,y in matched.values()]).all(1)
    h['valid_pd_all_3_seeds'] = common.sum()
    for k,level in enumerate(LEVEL):
        held = (z['height_level']==k-1)&z['height_held500']
        fit = held&z['fit_mask']
        h['matched'][level] = {}
        for label,m in [('held500',held),('fit_held500',fit),('quiet2',fit&z['zero_command_2s'])]:
            if not (m&common).any():
                continue
            all_real = np.median(z['leg_m'][m],0)*1000.
            legs = {key:np.median(x[m&common],axis=0)*1000 for key,(x,y) in matched.items()}
            real = np.median(z['leg_m'][m&common].astype(float),0)*1000.
            target = HEIGHT[k]*1000-36.48
            n,f,l = [np.median(legs[key],0) for key in ('nominal','frozen','linear0')]
            row = dict(n=m.sum(),matched_n=(m&common).sum(),target_mm=target,real_mm=real,all_real_mm=all_real,
                       by_seed_mm=legs,total_mm=real-target,nominal_mm=n-target,fixture_mm=f-n,
                       other_physics_mm=l-n,spring_curve_mm=f-l,residual_mm=real-f)
            np.testing.assert_allclose(row['nominal_mm']+row['fixture_mm']+row['residual_mm'],row['total_mm'])
            h['matched'][level][label]=row
    return waves


def report(z,proof):
    h,p,c = real_report(z,proof)
    immediate(z,c)
    waves = analyze_sim(z,proof,h,p,c)
    for name,obj in [('height_bias_breakdown',h),('parking_oscillation_comparison',p),('ch5_switch_filter_eval',c)]:
        save(name+'.json',obj)
    plots(z,h,p,c,waves)
    assert h['valid_pd_all_3_seeds']==len(z['pd_ns'])
    for plant,variants in p['gpu'].items():
        for group in variants.values():
            assert all(len(a['seeds'])==6 for a in group.values())
    proof['analysis'] = dict(backend='mujoco_warp_gpu',seeds=list(SEEDS),block_seeds=list(SEEDS[:3]),
        pd_hz=200,physics_hz=1000,policy_hz=100,angle_order=['roll','pitch'],
        spectrum_order=['wheel_mps','roll_deg','pitch_deg'],sim_pitch_reference_deg=-2,
        trace_layout='T_pd x world x 34: base_z,quat_wxyz,v_world_xyz,q6,dq6,pd_nm6,spring_N2,action6',
        network_order=z['action_order'],nominal_stop_s=[2,8],hold_s=[5,10],pulse_s=[4,4.8],
        fit_held500_counts=[h['groups'][k]['fit_held500']['n'] for k in LEVEL],
        checksum={f.name:sha(f) for f in OUT.iterdir() if f.suffix in ('.png','.json') and f.name!='stage1_audit.json'})
    source = ROOT/'mjlab_training/src/ct_mjlab/envs/chuanliantui'
    paths = [source/'gas_spring.py',source/'huananhu_action.py',SCREEN,
             ART/'20261207-sysid-com-lag-scratch1000-01/accept-local.py',
             ART/'20261207-mass1710-walk-eval-01/replay1710.py',
             ART/'20261207-walk-antishake-eval-01/replay.py',
             ROOT/'mjlab_training/src/ct_mjlab/fudan_ppo_walk/measurement.py',
             ROOT/'scripts/agent/real2sim/fit_leg_length_response.py']
    paths.extend(sorted((source/'fudan_ppo_walk').glob('*.py')))
    proof['source_files_at_report'] = {str(f.relative_to(ROOT)):sha(f) for f in paths}


def plots(z,h,p,c,waves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.unicode_minus':False,'axes.axisbelow':True})
    blue,teal,red,ink = '#3967B0','#058478','#CB592D','#162D43'
    def finish(fig,file):
        fig.savefig(OUT/file,dpi=165,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    fig,axs = plt.subplots(1,2,figsize=(12,4.5),layout='constrained',width_ratios=[1.45,1])
    ax=axs[0]
    items=[h['matched'][key]['fit_held500'] for key in LEVEL]
    for i,(k,color,label) in enumerate(zip(['nominal_mm','fixture_mm','residual_mm','total_mm'],
                                           [blue,teal,red,ink],['名义闭环','夹具净增量','实车残差','实车总偏差'])):
        ax.bar(np.arange(6)+(i-1.5)*.205,np.ravel([v[k] for v in items]),.19,color=color,label=label)
    ax.axhline(0,color=ink,lw=.8)
    ax.set_xticks(range(6),['低 L','低 R','中 L','中 R','高 L','高 R'])
    ax.set_ylabel('腿长误差 / mm')
    ax.set_title('W01 同指令分块回放   ·   前三项之和为实车总偏差',loc='left')
    ax.grid(axis='y',alpha=.22)
    ax.legend(ncol=2,fontsize=9,frameon=False,loc='lower left')
    ax=axs[1]
    for key,color in zip(['0','0.5','1.5'],[blue,teal,red]):
        f=h['steady']['frozen']
        vals = [np.mean(f[f'bias{x}']['hold_low_'+key]['median']['leg_m'])*1000-140 for x in BIASES]
        ax.plot(BIASES,vals,'o-',color=color,label=key+' m/s')
    ax.axhline(0,color=ink,lw=.8)
    ax.set_xticks(BIASES,['0','57.72','100','122.5','145'])
    ax.set_title('低档直行   ·   冻结车身，替换为线性弹簧',loc='left')
    ax.set(xlabel='双侧等量偏置 / N',ylabel='左右腿偏差均值 / mm')
    ax.grid(axis='y',alpha=.22)
    ax.legend(frameon=False)
    finish(fig,'height_bias.png')

    fig,axs=plt.subplots(4,2,figsize=(13,10),layout='constrained')
    for col,(a,b,i) in enumerate(windows()):
        tag=f'w{col+1}'
        signals=[('实车',ink,z['wheel_speed_proxy_mps'][a:b],z['euler_deg'][a:b,0])]
        for label,color,name,post in [('名义',blue,'nominal',''),('冻结',red,'frozen',''),('冻结全低档',teal,'frozen','_low')]:
            d=waves[name,tag+post]
            signals.append((label,color,d['speed'][600:],d['angles'][600:,0]))
        for label,color,speed,roll in signals:
            t=np.arange(len(speed))*.005
            axs[0,col].plot(t,speed,color=color,lw=1.25,label=label)
            axs[1,col].plot(t,roll,color=color,lw=1.2)
            for row,values,hi in [(2,speed,4),(3,roll,16)]:
                f,y=spectrum(values[i-a:])
                mask=(f>0)&(f<=hi)
                axs[row,col].semilogy(f[mask],np.maximum(y[mask],1e-10),'.-',ms=4,color=color)
        for row in range(4):
            ax=axs[row,col]
            ax.grid(alpha=.2)
            if row<2:
                ax.axvspan(0,2,color=ink,alpha=.055)
                ax.axvline(2,color=ink,ls=':',lw=1)
                ax.set_xlim(0,(b-a)*.005)
            else:
                ax.axvspan(*((.5,3) if row==2 else (8,14)),color=teal,alpha=.08)
                ax.set_xlabel('频率 / Hz')
        axs[1,col].set_xlabel('进入零指令后的时间 / s')
        axs[0,col].set_title(f'窗 {col+1}    {a*.005:.2f}–{b*.005:.2f} s',loc='left')
        axs[0,col].margins(y=.21)
        axs[0,col].legend(loc='upper right',frameon=False,ncol=4,fontsize=8)
    for ax,l in zip(axs[:,0],['双轮速度代理 / (m/s)','横滚 / °','轮速功率谱 / (m/s)²/Hz','横滚功率谱 / °²/Hz']):
        ax.set_ylabel(l)
    fig.suptitle('W01 停车   ·   灰区为前 2 s，频谱只取灰区之后   ·   GPU 展示同一初态 61',color=ink)
    finish(fig,'parking_wave_psd.png')

    fig,axs=plt.subplots(3,1,figsize=(12,7),layout='constrained')
    x=z['operator'][:,4]
    t=(z['pd_ns']-z['pd_ns'][0])*1e-9
    out=filter_ch5(x,20,10,50)
    for j,(lo,hi) in enumerate([(0,117.62),(69.16,73.32),(35.65,36.15)]):
        ax=axs[j]
        ax.step(t,np.sign(x),where='post',color=red,lw=1.25,label='原始 CH5 符号')
        ax.step(t,out,where='post',color=teal,lw=1.7,label='进入 20 / 退出 10，确认 50 ms')
        ax.set_yticks([-1,0,1],['低','中','高'])
        ax.set(xlim=(lo,hi),ylim=(-1.25,1.25))
        ax.grid(alpha=.2)
        ax.set_title(['全程    62 → 14 次切换','第一窗    6 次短暂升档被抑制','run 12 → 13    保留中转高，延后约 50 ms'][j],loc='left')
    axs[0].legend(loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1,1.26))
    axs[2].set_xlabel('距首拍 / s')
    finish(fig,'ch5_filter.png')


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    before = sha(MODEL)
    assert before == PT_SHA and __debug__
    with patch('torch.optim.Adam.step', side_effect=AssertionError('W01 inference only')) as guard, torch.no_grad():
        path = OUT/'stage1_audit.json'
        try:
            for stage in sys.argv[1:] or ['audit','gpu','report']:
                proof = read(path) if path.exists() else {}
                if stage == 'audit':
                    proof.update(audit())
                elif stage == 'gpu':
                    assert proof['npz_sha256'] == sha(PKG/'data/W01.npz')
                    proof['gpu'] = gpu(data())
                    proof['gpu_source_sha256'] = sha(Path(__file__))
                    proof['screen_sha256'] = sha(SCREEN)
                elif stage == 'report':
                    report(data(),proof)
                    proof['report_source_sha256'] = sha(Path(__file__))
                else:
                    raise ValueError(stage)
                assert guard.call_count == 0 and sha(MODEL)==before
                proof.update(checkpoint_before=before,checkpoint_after=sha(MODEL),optimizer_updates=guard.call_count)
                save(path.name,proof)
                print(stage,'OK',flush=True)
        finally:
            assert sha(MODEL) == before and guard.call_count == 0


if __name__ == '__main__':
    main()
