"""fudan_ppo_jump / landing analysis. Run with python -m scripts.agent fudan_ppo_jump <action>."""
import argparse
import csv
import json
from pathlib import Path


def compare_command_height():
    """冻结5200，对照0/2 m/s下0.22和0.26m机高命令，GPU采集后渲染。"""
    from unittest.mock import patch

    import mujoco
    import numpy as np
    import torch
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
    from .evaluate import policies, WALK
    from .media import render
    from .probe_takeoff_work import CHECKPOINT, CHECKPOINT_SHA, collect_profile, write_json


    def run(output):
        assert sha(CHECKPOINT) == CHECKPOINT_SHA
        output.mkdir(parents=True, exist_ok=False)
        walk, jump, _ = policies(CHECKPOINT, 'cuda:0')
        networks = [(p, {k: v.cpu().clone() for k, v in p.state_dict().items()}) for p in (walk, jump)]
        result = dict(checkpoint_sha256=CHECKPOINT_SHA, walk_sha256=sha(WALK),
                      backend='mujoco_warp_gpu', worlds=20, seed=823, duration_s=6.,
                      switch_s=2., handoff_ms=80, optimizer_updates=0, groups={}, comparisons={})
        with patch('torch.optim.Adam.step', side_effect=RuntimeError('Frozen evaluation')):
            for speed in (2., 0.):
                for height in (.26, .22):
                    key = f'v{speed:g}_h{height:.2f}'
                    folder = output/key
                    folder.mkdir()
                    print('Collecting', key, flush=True)
                    summary = collect_profile(folder/'probe', walk, jump, probe=True, height=height, speed=speed)
                    cases = json.loads((folder/'probe/cases.json').read_text())
                    for case in cases:
                        with np.load(folder/'probe'/f'start{case["id"]:02d}.npz') as raw:
                            assert np.allclose(raw['history0'].reshape(5, 25)[:, 8], height*5)
                            assert np.allclose(raw['history0'].reshape(5, 25)[:, 6], speed*3)
                            jumps = case['jumps']
                            case['landing_nonwheel_contact_ms'] = None
                            if jumps:
                                land = round(1000*(jumps[0]['takeoff_s']+jumps[0]['airtime_s']))
                                if land+1000 <= len(raw['trace']):
                                    case['landing_nonwheel_contact_ms'] = int((raw['trace'][land:land+1000, 10]>1.).sum())
                    first = [c['jumps'][0] for c in cases if c['jumps']]
                    summary.update(command=[speed, 0., height], cases=cases,
                                   first_peak_median_m=float(np.median([j['peak_lower_wheel_m'] for j in first])) if first else None,
                                   first_peak_max_m=max((j['peak_lower_wheel_m'] for j in first), default=None),
                                   landing_nonwheel_contact_cases=sum(c['landing_nonwheel_contact_ms'] not in (None, 0) for c in cases),
                                   missing_landing_window_cases=sum(c['landing_nonwheel_contact_ms'] is None for c in cases))
                    result['groups'][key] = summary
                    write_json(output/'result.json', result)
        assert all(torch.equal(v.cpu(), before[k]) for p, before in networks for k, v in p.state_dict().items())
        for speed in (2., 0.):
            baseline = result['groups'][f'v{speed:g}_h0.26']
            candidate = result['groups'][f'v{speed:g}_h0.22']
            pairs = []
            for i in range(20):
                a = output/f'v{speed:g}_h0.26/probe/start{i:02d}.npz'
                b = output/f'v{speed:g}_h0.22/probe/start{i:02d}.npz'
                with np.load(a) as old, np.load(b) as new:
                    assert np.array_equal(old['qpos0'], new['qpos0']) and np.array_equal(old['qvel0'], new['qvel0'])
                    history = old['history0'].reshape(5, 25).copy()
                    history[:, 8] = new['history0'].reshape(5, 25)[:, 8]
                    assert np.array_equal(history.flatten(), new['history0'])
                old_jumps, new_jumps = baseline['cases'][i]['jumps'], candidate['cases'][i]['jumps']
                difference = new_jumps[0]['peak_lower_wheel_m']-old_jumps[0]['peak_lower_wheel_m'] if old_jumps and new_jumps else None
                pairs.append(dict(id=i, initial_physical_state_exact=True, peak_difference_m=difference))
            result['comparisons'][str(speed)] = pairs
            eligible = [c for c in candidate['cases'] if c['jumps']]
            ordered = sorted(eligible, key=lambda c: c['jumps'][0]['peak_lower_wheel_m'])
            selected = ordered[(len(ordered)-1)//2]['id'] if ordered else 0
            folder = output/f'v{speed:g}_h0.22'
            with np.load(folder/'probe'/f'start{selected:02d}.npz') as raw:
                poses = raw['qpos_pre'][::40, None, :]
            model = mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
            render(model, poses, folder/'replay.mp4')
            candidate['video_case'] = selected
            candidate['video_frames'] = len(poses)
        result['network_parameters_unchanged'] = True
        result['source_sha256'] = sha(Path(__file__))
        write_json(output/'result.json', result)
        lines = ['# Jump5200机高命令对照', '',
                 '0.22和0.26m分别用于WALK助跑/站立及Jump全过程，五帧历史从起始即使用对应高度。'
                 '每组20个相同物理初态、6秒GPU物理，2秒时切入Jump，触轮后80ms交回WALK，0学习。', '',
                 '| 前进指令 | 机高命令 | 起跳 | 首跳轮底峰值中位 | 最高 | 落地首秒非轮接触 | 连续双轮支撑1秒 |',
                 '| --- | --- | --- | --- | --- | --- | --- |']
        for group in result['groups'].values():
            speed, _, height = group['command']
            median = f'{group["first_peak_median_m"]*100:.2f} cm' if group['first_peak_median_m'] is not None else '缺测'
            highest = f'{group["first_peak_max_m"]*100:.2f} cm' if group['first_peak_max_m'] is not None else '缺测'
            lines.append(f'| {speed:g} m/s | {height:.2f} m | {group["cases_with_takeoff"]}/20 | {median} | {highest} | {group["landing_nonwheel_contact_cases"]}/20 | {group["first_landing_stable_cases"]}/20 |')
        lines += ['', '峰值按同一时刻较低轮底统计。0m/s为零速度指令，机器人实际速度由闭环产生。'
                  '本次采用仿真接触切模，实机的支持力估计切模和实际传感状态需另行对齐。'
                  '已有同初态GPU普通重复出现约2cm逐例峰值波动，本次每条件一批，厘米级差异应结合该波动判断。', '',
                  '[2m/s、0.22m中位高度样本视频](v2_h0.22/replay.mp4) · [0m/s、0.22m中位高度样本视频](v0_h0.22/replay.mp4) · [完整逐例数据](result.json)', '']
        (output/'README.md').write_text('\n'.join(lines))
        print(json.dumps({k: {n: g[n] for n in ('cases_with_takeoff', 'first_peak_median_m', 'first_peak_max_m', 'first_landing_stable_cases')} for k, g in result['groups'].items()}), flush=True)

    parser = argparse.ArgumentParser(description=compare_command_height.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)


def probe_landing_handoff():
    """用同一 Jump 模型核对切回行走的时机对平地落地的影响。"""
    from unittest.mock import patch

    import numpy as np
    from . import measure_flat as flat

    CHECKPOINT = Path('logs/mjlab/fudan_ppo_jump/20261118_resume200_to1200_4096_01/model_final.pt')


    def run(output):
        output.mkdir(parents=True, exist_ok=False)
        walk, jump, saved = flat.policies(CHECKPOINT, 'cuda:0')
        assert saved['iterations'] == 1200
        summary = {}
        for ticks in (48, 80, 100):
            folder = output/f'after_{ticks*10}ms'
            with patch.object(flat, 'JUMP_TICKS', ticks):
                data = flat.collect_profile(folder, 'walk_jump_walk', walk, jump)
            contacts = []
            for case in json.loads((folder/'cases.json').read_text()):
                event = next((j for j in case['jumps'] if j['landed']), None)
                if event is None:
                    continue
                with np.load(folder/f"start{case['id']:02}.npz") as recorded:
                    trace = recorded['trace']
                    touch = round(1000*(event['takeoff_s']+event['airtime_s']))
                    start = int(np.flatnonzero(recorded['mode'])[0])*10
                    contacts.append(dict(world=case['id'], wheel_touch_ms=touch-start,
                        nonwheel_ms=int((trace[touch:touch+1000,10]>1.).sum()),
                        complete_window=len(trace)>=touch+1000))
            data['contacts'] = contacts
            data['median_nonwheel_ms'] = float(np.median([c['nonwheel_ms'] for c in contacts])) if contacts else None
            summary[str(ticks*10)] = data
            (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        for i in range(flat.WORLDS):
            with (np.load(output/'after_480ms'/f'start{i:02}.npz') as a,
                  np.load(output/'after_800ms'/f'start{i:02}.npz') as b,
                  np.load(output/'after_1000ms'/f'start{i:02}.npz') as c):
                assert all(np.array_equal(a[k],b[k]) and np.array_equal(a[k],c[k])
                           for k in ('qpos0','qvel0','history0'))

    parser = argparse.ArgumentParser(description=probe_landing_handoff.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)


def probe_touchdown_delay():
    """在同一组平地初态上改变触轮后交接延时，分离第一次跳跃与落地后的再次腾空。"""
    from unittest.mock import patch

    import numpy as np

    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
    from . import evaluate as bars
    from . import handoff
    from . import measure_flat as flat


    def run(output, checkpoint):
        walk, jump, saved = flat.policies(checkpoint, 'cuda:0')
        output.mkdir(parents=True, exist_ok=False)
        report = dict(model_sha256=sha(checkpoint), iteration=saved['iterations'], updates=0, delays={})
        for delay in (200, 40, 80):
            folder = output/f'{delay}ms'
            with patch.object(handoff, 'LANDING', dict(handoff.LANDING, buffer_ticks=delay//10)):
                profile = flat.collect_profile(folder, 'walk_jump_walk', walk, jump, landing_handoff=True)
                rows = []
                for item in json.loads((folder/'cases.json').read_text()):
                    name = f"start{item['id']:02}.npz"
                    with np.load(folder/name) as sample, np.load(output/'200ms'/name) as base:
                        assert all(np.array_equal(base[k],sample[k]) for k in ('qpos0','qvel0','history0'))
                        t, modes = sample['trace'], sample['mode']
                        active = np.flatnonzero(modes)
                        assert len(active)
                        expected, touchdown = handoff.expected_landing_mode(t,int(active[0]))
                        assert np.array_equal(expected,modes)
                        event = next((j for j in item['jumps'] if j['landed']),None)
                        if event is None:
                            rows.append(dict(id=item['id'],complete=False))
                            continue
                        land = round(1000*(event['takeoff_s']+event['airtime_s']))
                        w = t[land:land+1000]
                        assert touchdown>=0 and len(w)==1000
                        switch = 10*int(active[-1]+1)
                        rebounds = [(a,b) for a,b in flat.intervals(~(w[:,8:10]>.5).any(1))
                            if b-a>=30 and w[a:b,6:8].min(1).max()>.02 and w[a:b,19].max()>.15]
                        rows.append(dict(id=item['id'], complete=True,second=bool(rebounds),
                            second_peak_cm=100*max((float(w[a:b,6:8].min(1).max()) for a,b in rebounds),default=0.),
                            contact_ms=int((w[:,10]>1).sum()), vz_at_switch=float(t[switch,19]),
                            actual_switch_ms=switch-land))
            complete = [row for row in rows if row['complete']]
            report['delays'][delay] = dict(cases=len(rows), measured=len(complete),
                stable=profile['first_landing_stable_cases'], second=sum(r['second'] for r in complete),
                median_peak_cm=float(np.median([r['second_peak_cm'] for r in complete])),
                median_contact_ms=float(np.median([r['contact_ms'] for r in complete])),rows=rows)
            (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


    def test_bars(output, checkpoint, delay):
        params = dict(handoff.LANDING, buffer_ticks=delay//10)
        protocol = dict(bars.LANDING_PROTOCOL,buffer_ticks=delay//10)
        with patch.object(handoff,'LANDING',params), patch.object(bars,'LANDING_PROTOCOL',protocol):
            bars.collect(checkpoint,output,'cuda:0',landing_handoff=True)
            report = bars.assess_recording(output)
        (output/'diagnostic-acceptance.json').write_text(json.dumps(report,indent=2)+'\n')

    p=argparse.ArgumentParser(description=probe_touchdown_delay.__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bar-delay-ms',type=int,choices=(40,80,200))
    a=p.parse_args()
    if a.bar_delay_ms:
        test_bars(a.output,a.checkpoint,a.bar_delay_ms)
    else:
        run(a.output,a.checkpoint)


def report_landing_first60():
    """对齐第二跳的实机控制拍和1ms GPU记录，复核接触参数与姿态。"""
    import zipfile

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from .analyze_real022 import matrix, read_csv
    from .compare_landing_lead import ALIGN, ARCHIVE
    from .probe_takeoff_work import ROOT, sha, write_json
    from .report_full_jump import replay
    from .report_landing_attitude import body_angles


    def pitch_rate(angles, omega):
        roll = np.deg2rad(angles[..., 0])
        return omega[..., 1]*np.cos(roll)-omega[..., 2]*np.sin(roll)


    def load(out, digest):
        cap = json.loads((out/'capture.json').read_text())
        assert cap['archive_sha']==digest and cap['contact_profiles'] and cap['optimizer_updates']==0
        assert cap['dt_s']==.001 and cap['pd_ms']==5 and cap['policy_ms']==10
        with np.load(out/'gpu.npz') as gpu, np.load(out/'first-contact.npz') as fine:
            raw = {key:gpu[key] for key in ('q','v','trace','q0','v0','done_ms','initial_obs')}
            q, v, torque, wheel_force = (fine[key] for key in ('q','v','torque','wheel_force'))
        assert all(np.isfinite(a).all() for a in (q,v,torque,wheel_force,raw['trace']))
        np.testing.assert_array_equal(q[9::10][:-1],raw['q'][1:])
        np.testing.assert_array_equal(v[9::10][:-1],raw['v'][1:])
        np.testing.assert_array_equal(abs(wheel_force[...,2])>1,raw['trace'][...,8:10]>.5)
        assert (abs(torque)<=np.asarray([40,40,3.9,40,40,3.9])+1e-5).all()
        assert cap['logged_torque_max_error_Nm']<1e-4
        cases = {}
        for i, info in enumerate(cap['cases']):
            start = round(cap['real_walk_s']*1000)+info['offset_ms']
            key = (start,info['scenario'],info['arm'])
            if info['arm']=='walk':
                matching = [j for j,c in enumerate(cap['cases']) if c['offset_ms']==info['offset_ms']]
                for field in ('q0','v0','initial_obs'):
                    np.testing.assert_array_equal(raw[field][matching],np.repeat(raw[field][i:i+1],len(matching),axis=0))
            angles = body_angles(q[:,i])
            cases[key] = dict(index=i,t=start+np.arange(1,len(q)+1),q=q[:,i],angles=angles,
                              rate=pitch_rate(angles,v[:,i,3:6]),v=v[:,i],torque=torque[:,i],
                              touch=raw['trace'][:,i,8:10]>.5,other_force=raw['trace'][:,i,10],
                              done=raw['done_ms'][i]+round(cap['real_walk_s']*1000))
        return cap, raw['q'], cases


    def csv_rows(path, rows):
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


    def case_rows(cases, real_t, real_angles, left, tag):
        rows = []
        for (start,profile,arm), c in cases.items():
            t, angles = c['t'], c['angles']
            contacts = [t[mask][0].item() if mask.any() else None for mask in c['touch'].T]
            left_ms = contacts[0]
            speed = c['v'][:,left]
            compared = (t[:-5]>=left_ms-4)&(t[:-5]<=left_ms+12) if left_ms and start==520 else None
            window = (t>=left_ms)&(t<=left_ms+60) if left_ms and start==520 else None
            post = (t>=710)&(t<=960)&(np.isnan(c['done']) | (t<=c['done']))
            values = {f'{name}_{at}_deg': np.interp(at,t,angles[:,axis]).item() if t[0]<=at<=t[-1] else None
                      for at in (550,560,610,710,810,900) for axis,name in enumerate(('roll','pitch'))}
            rows.append(dict(batch=tag,start_ms=start,profile=profile,arm=arm,left_contact_ms=left_ms,right_contact_ms=contacts[1],
                             left_max_5ms_drop_rad_s=float((speed[:-5]-speed[5:])[compared].max()) if compared is not None else None,
                             pitch_rmse_first60_deg=float(np.sqrt(np.mean((angles[window,1]-np.interp(t[window],real_t,real_angles[:,1]))**2))) if window is not None else None,
                             pitch_peak_710_960_deg=float(angles[post,1].max()),pitch_peak_time_ms=int(t[post][angles[post,1].argmax()]),
                             leg_or_body_contact_ms=int(((t<=960)&(c['other_force']>1)).sum()),
                             fall_ms=None if np.isnan(c['done']) else int(c['done']),**values))
        return rows


    def legs(model, q):
        d = mujoco.MjData(model)
        wheels = [model.body('robot/'+n).id for n in ('lfwheel','rfwheel')]
        hips = [model.joint('robot/'+n).id for n in ('lf0','rf0')]
        measured = np.empty((len(q),2,2))
        for i, pose in enumerate(q):
            d.qpos[:] = pose
            mujoco.mj_kinematics(model,d)
            local = (d.xpos[wheels]-d.xanchor[hips]) @ d.xmat[model.body('robot/base_link').id].reshape(3,3)
            measured[i,:,0]=np.linalg.norm(local[:,[0,2]],axis=1)
            measured[i,:,1]=np.rad2deg(np.arctan2(local[:,0],-local[:,2]))
        return measured


    def report(out, refinement):
        alignment = json.loads(ALIGN.read_text())
        digest = sha(ARCHIVE)
        assert digest==alignment['archive_sha256']
        second = next(t for t in alignment['trials'] if t['trial']==2)
        video_window = 1000*(np.asarray(second['touchdown_bracket_frames'])/alignment['fps']-second['video_offset_s'])
        with zipfile.ZipFile(ARCHIVE) as archive:
            imu, pd, policy = [read_csv(archive,'试次2-'+name+'.csv') for name in ('H7反馈','H7控制','模型输入动作')]
        ct, st = pd['rel_s']*1000, imu['rel_s']*1000
        rotation = Rotation.from_quat(matrix(imu,[f'quat_{j}' for j in (1,2,3,0)]))
        angles = rotation.as_euler('xyz',degrees=True)
        rate = pitch_rate(angles,matrix(imu,[f'gyro_rad_s_{j}' for j in range(3)]))
        acc = rotation.apply(matrix(imu,[f'acc_g_{j}' for j in range(3)])*[1,-1,-1])[:,2]
        controls = np.flatnonzero((ct>=video_window[0]-5)&(ct<=video_window[1]))
        k = controls[np.argmin(np.diff(pd['velocity_4'])[controls])]
        impact = ct[k:k+2]
        assert (np.diff(impact)<5.1).all() and impact[0]>=video_window[0] and impact[1]<=video_window[1]
        pick = np.flatnonzero((ct>=impact[0]-5.1)&(ct<=impact[0]+65.1))
        interpolated = matrix(imu,['left_leg_0','right_leg_0','left_leg_1','right_leg_1'])

        cap, gpu_q, cases = load(out,digest)
        _, _, extra = load(refinement,digest)
        base = cases[(520,'imu','walk')]
        direct = cases[(520,'imu','recorded_torque')]
        for key in (('imu','walk'),('mu025','walk'),('imu','recorded_torque')):
            a, b = cases[(520,*key)],extra[(520,*key)]
            early = a['t']<=618
            np.testing.assert_allclose(a['angles'][early],b['angles'][early],rtol=0,atol=.001)
        model = mujoco.MjModel.from_binary_path(str(out/'model.mjb'))
        left,right = [int(model.joint('robot/'+name).dofadr[0]) for name in ('lfwheel','rfwheel')]
        arrays = dict(real=(ct,np.column_stack((pd['velocity_4'],pd['velocity_5'],pd['pd_Nm_4'],pd['pd_Nm_5'])),
                            st,np.column_stack((angles[:,:2],rate,acc,interpolated[:,:2],np.rad2deg(interpolated[:,2:])))))
        for name,c in (('closed',base),('torque_replay',direct)):
            leg = legs(model,c['q'][:120])
            arrays[name] = (c['t'],np.column_stack((c['v'][:,[left,right]],c['torque'][:,[2,5]])),
                            c['t'][:120],np.column_stack((c['angles'][:120,:2],c['rate'][:120],np.full(120,np.nan),
                                                          leg[:,:,0],leg[:,:,1])))
        samples = []
        for u in ct[pick]:
            row = dict(Jump_ms=u,ms_from_last_preimpact_control=u-impact[0])
            for name,(t,raw,s,obs) in arrays.items():
                near = np.argmin(abs(s-u))
                row[f'{name}_imu_or_physics_ms']=s[near].item()
                for label,values in zip(('L_rad_s','R_rad_s','L_Nm','R_Nm'),raw.T):
                    row[f'{name}_{label}']=np.interp(u,t,values)
                for label,value in zip(('roll_deg','pitch_deg','pitch_rate_rad_s','acc_z_g','L_m','R_m','L_swing_deg','R_swing_deg'),obs[near]):
                    if np.isfinite(value):
                        row[f'{name}_{label}']=value
            samples.append(row)
        csv_rows(out/'first60.csv',samples)
        rows = case_rows(cases,st,angles,left,'contact')+case_rows(extra,st,angles,left,'refinement')
        csv_rows(out/'cases.csv',rows)
        peak_window = (st>=710)&(st<=960)
        policy_rows = [dict(Jump_ms=float(policy['rel_s'][j]*1000),action_2=float(policy['action_2'][j]))
                       for j in np.flatnonzero(abs(policy['rel_s']-.55)<.011)]
        write_json(out/'report.json',dict(archive_sha=digest,real_contact_video_ms=video_window.tolist(),
            real_left_impact_proxy_ms=impact.tolist(),real_left_drop_rad_s=float(pd['velocity_4'][k]-pd['velocity_4'][k+1]),
            real_right_delta_rad_s=float(pd['velocity_5'][k+1]-pd['velocity_5'][k]),
            real_left_request_Nm=pd['pd_Nm_4'][k:k+2].tolist(),first60=samples,
            real_left_policy_actions_540_560=policy_rows,
            real_pitch_by_ms_deg={str(at):float(np.interp(at,st,angles[:,1])) for at in (550,560,610,710,810,900)},
            real_pitch_peak_710_960_deg=float(angles[peak_window,1].max()),
            real_pitch_peak_time_ms=float(st[peak_window][angles[peak_window,1].argmax()]),
            zero_optimizer_updates=True,cases=rows))

        plt.rcParams.update({'font.family':['Noto Sans CJK SC'],'axes.unicode_minus':False})
        fig, axs = plt.subplots(4,2,figsize=(13,11),constrained_layout=True)
        panels = [(ct,pd['velocity_4'],'左轮速度（rad/s）'), (ct,pd['velocity_5'],'右轮速度（rad/s）'),
                  (st,rate,'俯仰角速度（rad/s）'), (st,angles[:,0],'横滚 / °'),
                  (st,angles[:,1],'俯仰 / °'), (st,angles[:,1],'俯仰 / °'),
                  (st,np.rad2deg(interpolated[:,2]),'左腿摆角 / °'), (st,interpolated[:,0]*100,'左腿长度 / cm')]
        for i,(ax,(t,y,label)) in enumerate(zip(axs.flat,panels)):
            end = 960 if i==5 else 618
            window = (t>=534)&(t<=end)
            ax.plot(t[window],y[window],'k-' if i==5 else 'k.-',label='实机',lw=1.7,ms=4)
            ax.set_ylabel(label)
            ax.axvspan(*impact,color='#e6a556',alpha=.24)
            ax.set_xlim(534,end)
            ax.grid(alpha=.22)
        plotted = [(base,'名义闭环','#3478bb'),
                   (direct,'名义接触 + 实机力矩请求','#8e6bad'),
                   (cases[(520,'mu100_contact05_inertia_half','walk')],'较硬接触 + 较高摩擦 + 减轮惯量','#bb6944'),
                   (cases[(520,'mu025','walk')],'低摩擦反事实','#20845c'),
                   (extra[(520,'mu025_contact05_inertia_half','walk')],'低摩擦 + 较硬接触 + 减轮惯量','#509132')]
        for c,label,color in plotted:
            for i,(ax,y) in enumerate(zip(axs.flat,(c['v'][:,left],c['v'][:,right],c['rate'],c['angles'][:,0],c['angles'][:,1],c['angles'][:,1]))):
                if i==5 and c is direct:
                    continue
                t = c['t']
                window = (t>=534)&(t<=(618 if i<5 else 960))
                ax.plot(t[window],y[window],label=label,color=color,ls='--' if c is direct else '-',lw=1.2)
            t = c['t'][:120]
            length, swing = legs(model,c['q'][:120])[:,0].T
            window = (t>=534)&(t<=618)
            for ax,y in zip(axs[3],(swing,length*100)):
                ax.plot(t[window],y[window],color=color,ls='--' if c is direct else '-',lw=1.2)
        for key,label,style in [(('imu','walk'),'610 ms实机状态起跑，名义摩擦',':'),(('mu025','walk'),'610 ms实机状态起跑，低摩擦','--')]:
            c = extra[(610,*key)]
            window = c['t']<=960
            axs[2,1].plot(c['t'][window],c['angles'][window,1],style,label=label,color='#168a92',lw=1.5)
        axs[2,1].axvline(710,color='#999999',ls=':')
        axs[0,0].legend(fontsize=8)
        axs[2,1].legend(fontsize=7,loc='upper left')
        for ax in axs[3]:
            ax.set_xlabel('切入 Jump 后 / ms，阴影为实机左轮减速区间')
        fig.savefig(out/'first60.png',dpi=150)
        plt.close(fig)
        video = ROOT/'artifacts/fudan_ppo_jump/20261125-ground-replay-01/source/real-video-1.mp4'
        assert sha(video)==alignment['video_sha256']
        indexes = {'base':base['index'],'mu025':cases[(520,'mu025','walk')]['index']}
        rendered_rows = [dict(walk_switch_ms=190) for _ in cap['cases']]
        replay(out,gpu_q[:45],model,indexes,rendered_rows,video,second['video_offset_s']+.52,
               cap['real_walk_s']-.52,{'base':'名义闭环','mu025':'低摩擦复现'},clock_start_ms=520)

    p = argparse.ArgumentParser(description=report_landing_first60.__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('refinement',type=Path)
    args = p.parse_args()
    report(args.out,args.refinement)


def report_landing_lead():
    """报告基线、下降提前10ms和重复基线的配对结果。"""

    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from .compare_landing_lead import PREVIOUS, samples, jump_metrics, extension
    from .probe_takeoff_work import CHECKPOINT, CHECKPOINT_SHA, WALK, sha, write_json

    GROUPS = ('baseline','lead10','repeat')
    LABELS = ('原5200','伸腿提前10 ms','原5200重复')
    MEASURES = ('gap_cm','dual_delay_ms','sink_cm','peak_cm','nonwheel_ms','stable')
    FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


    def replay(out, index):
        model=mujoco.MjModel.from_binary_path(str(out/'baseline/model.mjb'))
        data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.distance=1.35;camera.azimuth=8.;camera.elevation=-10.
        font=ImageFont.truetype(FONT,20)
        records=[samples(out/name,index) for name in GROUPS[:2]]; metrics=[jump_metrics(r) for r in records]
        count=0
        with mujoco.Renderer(model,height=320,width=480) as renderer,imageio.get_writer(out/'paired-slow.mp4',fps=50,codec='libx264',quality=8) as writer:
            for tick in range(2000,max(m['land'] for m in metrics)+351,5):
                canvas=Image.new('RGB',(960,400),'#18242f');draw=ImageDraw.Draw(canvas)
                for col,(raw,m) in enumerate(zip(records,metrics)):
                    data.qpos[:]=raw['qpos_pre'][tick];mujoco.mj_forward(model,data);camera.lookat[:]=[data.qpos[0],data.qpos[1],.44]
                    renderer.update_scene(data,camera=camera);canvas.paste(Image.fromarray(renderer.render()),(col*480,40))
                    draw.text((col*480+10,4),f'{LABELS[col]}  ·  同初态 #{index:02d}',font=font,fill='white')
                    draw.text((col*480+8,365),f'触发后 {tick-2000} ms   距首次承重 {tick-m["land"]:+d} ms',font=font,fill='white')
                writer.append_data(np.asarray(canvas));count+=1
        with imageio.get_reader(out/'paired-slow.mp4') as reader:
            assert reader.get_meta_data()['fps']==50 and sum(1 for _ in reader)==count
        return dict(case=index,frames=count,fps=50,speed=.25,full_decode=True)


    def run(out):
        plt.rcParams['font.family']=['Noto Sans CJK SC','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
        stats={g:[] for g in (*GROUPS,'historical')};curves={g:[] for g in (*GROUPS,'historical')};audit=[]
        intervention=np.load(out/'lead10/intervention.npz');meta=json.loads((out/'baseline/metadata.json').read_text());qcol=np.array(meta['motor_qadr'])[[0,1,3,4]]
        rel=np.arange(-350,151);real=json.loads((out/'real.json').read_text())
        assert sha(CHECKPOINT)==CHECKPOINT_SHA
        for i in range(20):
            inputs=None
            for group in stats:
                path=PREVIOUS if group=='historical' else out/group
                raw=samples(path,i);m=jump_metrics(raw);stats[group].append(m)
                initial=[raw[k] for k in ('qpos0','qvel0','history0')]
                if inputs is None:inputs=initial
                else:assert all(np.array_equal(a,b) for a,b in zip(initial,inputs))
                t=raw['trace'];land=m['land'];assert len(t)==6000 and np.isfinite(t).all() and land+1100<len(t)
                idx=land+rel;target=extension(raw['target'][idx]);actual=extension(raw['qpos_pre'][idx][:,qcol]);requested=extension(raw['pd_torque'][idx][:,[0,1,3,4]]);force=extension(raw['actual_force'][idx][:,[0,1,3,4]])
                assert abs(raw['actual_force'][:,:6]-raw['pd_torque']).max()<1e-4 and abs(raw['actual_force'][:,[0,1,3,4]]).max()<=40.00001
                curves[group].append(np.stack([target[:,1],actual[:,1],requested[:,1],force[:,1],(t[idx,6]-t[idx,7])*100,(t[idx,16]-t[land,16])*100]))
                if group=='lead10':
                    delta=intervention['added_diff_rad'][:,i];ticks=intervention['ticks'][(delta>1e-6).any(1)]*10
                    assert len(ticks) and np.all(raw['mode'][ticks//10]) and (ticks>=m['apex']-1).all() and (ticks<land).all()
                    audit.append(dict(id=i,modified_ticks=len(ticks),first_relative_apex_ms=int(ticks.min()-m['apex']),last_relative_contact_ms=int(ticks.max()-land),max_added_diff_rad=float(delta.max())))
        rows=[]
        for i in range(20):
            item=dict(case=i)
            for g in GROUPS:
                item.update({f'{g}_{key}':stats[g][i][key] for key in MEASURES})
            item.update({f'delta_{key}':stats['lead10'][i][key]-stats['baseline'][i][key] for key in MEASURES[:-1]})
            item['stable_outcome']=('保留' if stats['lead10'][i]['stable'] else '丢失') if stats['baseline'][i]['stable'] else ('新增' if stats['lead10'][i]['stable'] else '均未通过')
            rows.append(item)
        with (out/'paired.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        medians={g:{key:float(np.median([x[key] for x in v])) for key in MEASURES[:-1]} for g,v in stats.items()}
        counts={g:sum(int(x['stable']) for x in v) for g,v in stats.items()}
        # 选取与轮底高差配对变化中位数最接近的初态，所有图表给出同一编号。
        diff=np.array([x['delta_gap_cm'] for x in rows]);i=int(np.argmin(abs(diff-np.median(diff))))
        fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True,constrained_layout=True)
        for col,trial in enumerate((1,2)):
            s=np.load(out/f'real{trial}.npz');series=np.median(curves['historical'],axis=0)
            for j,key in enumerate(('target','request','feedback','gap_cm')):
                ax=axes[j,col];values=s[key] if j==3 else s[key][:,1]
                ax.plot(s['t_ms'],values,label='实机',color='tab:red');ax.plot(rel,series[[0,2,3,4][j]],label='历史GPU中位',color='tab:blue')
                if j==0:
                    ax.plot(s['t_ms'],s['actual'][:,1],ls=':',color='tab:red',label='实机实际角差');ax.plot(rel,series[1],ls=':',color='tab:blue',label='GPU实际角差')
                ax.axvspan(*s['contact_ms'],alpha=.1,color='green');ax.axvline(0,color='grey',lw=.7);ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2)
                ax.set_ylabel(('右腿伸展角差 / rad','右腿请求差动力矩 / N·m','右腿反馈差动力矩 / N·m','左减右轮底 / cm')[j])
            axes[0,col].set_title(f'试次{trial} · 实机零点为视频触地窗口中点')
            axes[-1,col].set_xlabel('相对首次承重 / ms')
        fig.savefig(out/'real-vs-sim.png',dpi=130);plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
        for g,label in zip(GROUPS,LABELS):
            data=curves[g][i]
            for ax,k in zip(axes,(0,4,5)):ax.plot(rel,data[k],label=label)
        for ax,title in zip(axes,('右腿伸展目标 / rad','左减右轮底 / cm','机身相对首次承重高度 / cm')):
            ax.set_ylabel(title);ax.grid(alpha=.2);ax.axvline(0,color='grey',lw=.7);ax.legend()
        axes[0].set_title(f'同初态 #{i:02d} · 各自首次承重对齐');axes[-1].set_xlabel('相对首次承重 / ms');fig.savefig(out/'paired-curves.png',dpi=140);plt.close(fig)
        result=dict(medians=medians,stable_counts=counts,intervention=audit,real=real,video=replay(out,i),
            peak_reference_sha=CHECKPOINT_SHA,walk_sha=sha(WALK),optimizer_updates=0,physics_dt_ms=1,pd_dt_ms=5,policy_dt_ms=10,
            comparisons={key:dict(improved=int(sum(row['delta_'+key]<0 for row in rows)),unchanged=int(sum(row['delta_'+key]==0 for row in rows)),worse=int(sum(row['delta_'+key]>0 for row in rows))) for key in ('gap_cm','sink_cm','dual_delay_ms')})
        write_json(out/'report.json',result);print(json.dumps(dict(medians=medians,stable=counts),indent=2))

    p=argparse.ArgumentParser(description=report_landing_lead.__doc__);p.add_argument('out',type=Path);run(p.parse_args().out)


def report_walk_handoff():
    """实机和GPU配对轨迹的俯仰、轮矩、轮速与姿态慢放。"""
    import zipfile

    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from scipy.spatial.transform import Rotation
    from .reproduce_walk_handoff import ARCHIVE,read_csv,matrix,write_json,mesh_vertices


    def run(folder):
        cap=json.loads((folder/'capture.json').read_text());raw=np.load(folder/'gpu.npz');cases=cap['cases'];t0=cap['real_walk_s']
        with zipfile.ZipFile(ARCHIVE) as z:s,p=[read_csv(z,'试次2-'+n+'.csv') for n in ('H7反馈','H7控制')]
        real_pitch=Rotation.from_quat(matrix(s,[f'quat_{k}' for k in [1,2,3,0]])).as_euler('xyz',degrees=True)[:,1];real_t=(s['rel_s']-t0)*1000;pd_t=(p['rel_s']-t0)*1000
        real_speed=matrix(p,['current_4','current_5'])*[.0525,-.0525];real_torque=matrix(p,['pd_Nm_4','pd_Nm_5'])*[1,-1]
        model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'));data=mujoco.MjData(model)
        wheel_dofs=[model.joint('robot/'+n).dofadr[0] for n in ('lfwheel','rfwheel')]
        rows=[];overview={};tracks=[]
        for j,case in enumerate(cases):
            time=np.arange(len(raw['q']))*10+case['offset_ms'];ms=np.arange(len(raw['trace']))+case['offset_ms'];pose=raw['q'][:,j];vel=raw['v'][:,j];tr=raw['trace'][:,j];ang=Rotation.from_quat(pose[:,[4,5,6,3]]).as_euler('xyz',degrees=True);pitch=ang[:,1];rate=vel[:,4]*np.cos(np.radians(ang[:,0]))-vel[:,5]*np.sin(np.radians(ang[:,0]));ws=vel[:,wheel_dofs]*[.0525,-.0525];tau=raw['torque'][:,j][:,[2,5]]*[1,-1];tracks.append((time,pitch,rate,ws,tau));m=(time>=0)&(time<=250);real=np.interp(time[m],real_t,real_pitch);idx=np.argmax(pitch[m]);row=dict(**case,switch_ms=float(raw['switch_ms'][j]),pitch_at_walk0_deg=float(pitch[time==0][0]),pitch50_deg=float(pitch[time==50][0]),pitch100_deg=float(pitch[time==100][0]),pitch200_deg=float(pitch[time==200][0]),pitch250_deg=float(pitch[time==250][0]),peak250_deg=float(pitch[m].max()),peak250_at_ms=int(time[m][idx]),absolute_peak250_deg=float(abs(pitch[m]).max()),rmse250_deg=float(np.sqrt(np.mean((pitch[m]-real)**2))),nonwheel_first250_ms=int((tr[(ms>=0)&(ms<250),10]>1).sum()),both_wheels_first250_ms=int((tr[(ms>=0)&(ms<250),8:10]>.5).all(1).sum()),terminated=bool(np.isfinite(raw['done_ms'][j])))
            rows.append(row)
            if case['scenario']=='imu' and case['offset_ms']==0:overview[case['arm']]=row
        with (folder/'cases.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        for start in (-50,0):
            for name in set(c['scenario'] for c in cases):
                a=[i for i,c in enumerate(cases) if c['offset_ms']==start and c['scenario']==name];assert all(np.array_equal(raw['q0'][a[0]],raw['q0'][k]) and np.array_equal(raw['v0'][a[0]],raw['v0'][k]) and np.array_equal(raw['initial_obs'][a[0]],raw['initial_obs'][k]) for k in a)
        # 取交接时刻初始化的名义条件，用同一时间轴与实机对照。
        index={c['arm']:j for j,c in enumerate(cases) if c['offset_ms']==0 and c['scenario']=='imu'}
        labels={'walk':'原时刻切 WALK','wait':'等待组','recorded':'实机动作回放'}
        plt.rcParams['font.family']=['Noto Sans CJK SC'];plt.rcParams['axes.unicode_minus']=False
        fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
        mask=(real_t>=0)&(real_t<=500);axes[0].plot(real_t[mask],real_pitch[mask],color='black',label='实机');axes[1].plot(real_t[mask],np.gradient(real_pitch[mask],real_t[mask]/1000),color='black',label='实机姿态差分')
        mask=(pd_t>=0)&(pd_t<=500);axes[2].plot(pd_t[mask],real_speed[mask].mean(1),color='black',label='实机')
        for arm,j in index.items():
            time,pitch,rate,ws,tau=tracks[j];axes[0].plot(time,pitch,label=labels[arm]);axes[1].plot(time,np.degrees(rate),label=labels[arm]);axes[2].plot(time,ws.mean(1),label=labels[arm])
        for a,label in zip(axes,['俯仰 / °','俯仰速度 / °/s','左右轮平均轮缘速度 / m/s']):a.set_ylabel(label);a.grid(alpha=.2);a.legend(ncol=4,fontsize=9);a.set_xlim(0,500);a.axvline(raw['switch_ms'][index['wait']],color='grey',ls=':')
        axes[-1].set_xlabel('相对实机切回 WALK / ms');fig.savefig(folder/'pitch.png',dpi=140);plt.close(fig)
        ar=np.load(ARCHIVE.parent/'displayed-poses.npz');sel=ar['case']==1;qt=(ar['board_us'][sel]-cap_board(s,t0))/1000;real_q=ar['qpos'][sel];bids=[model.body('robot/'+n).id for n in ('lfwheel','rfwheel')];geoms=[g for g in range(model.ngeom) if model.geom_bodyid[g] in bids and model.geom_contype[g]]
        camera=mujoco.MjvCamera();camera.distance=1.05;camera.elevation=-8.;camera.azimuth=90+Rotation.from_quat(raw['q0'][index['walk'],[4,5,6,3]]).as_euler('xyz',degrees=True)[2];font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',19)
        with mujoco.Renderer(model,width=352,height=288) as renderer,imageio.get_writer(folder/'handoff-slow.mp4',fps=25,codec='libx264',quality=8) as writer:
            for k in range(51):
                canvas=Image.new('RGB',(1056,400),'#192737');draw=ImageDraw.Draw(canvas)
                for col,tag in enumerate(('real','walk','wait')):
                    if tag=='real':
                        q=real_q[np.argmin(abs(qt-k*10))].copy();q[:3]=0;data.qpos[:]=q;mujoco.mj_kinematics(model,data);q[2]=-min(mesh_vertices(model,data,g)[:,2].min() for g in geoms);lab='实机姿态 · 轮底对地示意';pitch=np.interp(k*10,real_t,real_pitch)
                    else:
                        j=index[tag];q=raw['q'][k,j];lab='仿真 · '+labels[tag];pitch=tracks[j][1][k]
                    data.qpos[:]=q;mujoco.mj_forward(model,data);camera.lookat[:]=[q[0],q[1],.19];renderer.update_scene(data,camera=camera);canvas.paste(Image.fromarray(renderer.render()),(352*col,48));draw.text((352*col+8,10),lab,font=font,fill='white');draw.text((352*col+8,344),f'俯仰 {pitch:+.1f}°',font=font,fill='white')
                draw.text((8,373),f'交接后 {10*k} ms    0.25×    左栏为实测姿态重建，水平位移未测',font=font,fill='white');writer.append_data(np.asarray(canvas))
        with imageio.get_reader(folder/'handoff-slow.mp4') as reader:assert sum(1 for _ in reader)==51 and reader.get_meta_data()['fps']==25
        real_values={str(k):float(np.interp(k,real_t,real_pitch)) for k in (0,50,100,200,250)}
        real_values['peak_first250_deg']=float(real_pitch[(real_t>=0)&(real_t<=250)].max());real_values['peak_first300_deg']=float(real_pitch[(real_t>=0)&(real_t<=300)].max())
        write_json(folder/'report.json',dict(real=real_values,nominal=overview,all_cases=rows,paired_initial_states_exact=True,video_frames=51))
        print(json.dumps(dict(real=real_values,nominal=overview),indent=2))


    def cap_board(s, switch_s):
        return np.median(s['board_us']-s['rel_s']*1e6)+switch_s*1e6

    p=argparse.ArgumentParser(description=report_walk_handoff.__doc__);p.add_argument('folder',type=Path);run(p.parse_args().folder)
