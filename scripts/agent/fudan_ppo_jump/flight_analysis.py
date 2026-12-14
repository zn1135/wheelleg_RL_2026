"""fudan_ppo_jump / flight analysis. Run with python -m scripts.agent fudan_ppo_jump <action>."""
import argparse
import csv
import json
from pathlib import Path


def align_video_tuck():
    """按用户确认的试次对应关系，将实拍动作事件与日志腿长分段对齐。"""
    import hashlib
    import zipfile

    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from .analyze_real022 import read_csv, matrix
    from .probe_takeoff_work import write_json

    FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    # 视频逐帧人工判读。区间保留30fps的事件边界不确定性。
    EVENTS = [
        dict(trial=1, extension_frame=49, takeoff_bracket_frames=[48, 49],
             touchdown_bracket_frames=[61, 62], apex_bracket_frames=[53, 56],
             landing_compression_frames=[64, 66]),
        dict(trial=2, extension_frame=168, takeoff_bracket_frames=[167, 169],
             touchdown_bracket_frames=[179, 180], apex_bracket_frames=[173, 176],
             landing_compression_frames=[182, 185]),
    ]


    def longest_interval(time, mask):
        edges = np.diff(np.r_[False, mask, False].astype(int))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return max((float(time[b-1]-time[a]) for a, b in zip(starts, ends)), default=0.)


    def plot_background(time, lengths, row):
        fig, ax = plt.subplots(figsize=(12.8, 3.04), dpi=100)
        fig.subplots_adjust(left=.07, right=.985, bottom=.24, top=.88)
        colors = ['#2388d1', '#e78a16']
        for side, name in enumerate(('左腿', '右腿')):
            ax.plot(time, lengths[:, side]*100, label=name+'实测解算腿长', color=colors[side], lw=2)
            metric = row['legs'][side]
            ax.scatter([metric['extension_peak_log_s'], metric['air_min_log_s']],
                       [metric['extension_peak_cm'], metric['air_min_cm']], color=colors[side], s=28, zorder=4)
        begin, end = row['clear_air_video_s']
        ax.axvspan(begin-row['video_offset_s'], end-row['video_offset_s'], color='#76b58b', alpha=.13,
                   label='视频明确腾空窗口')
        ax.set_xlim(-.1, .8);ax.set_ylim(10, 39)
        ax.set_xlabel('日志时间，相对首次Jump推理 / s', fontsize=12)
        ax.set_ylabel('腿长 / cm', fontsize=12)
        ax.grid(alpha=.2);ax.legend(loc='upper right', ncol=3, fontsize=11)
        ax.set_title('实测关节解算腿长；动作事件对齐，非硬件同步', fontsize=13)
        fig.canvas.draw()
        bitmap = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        bounds = ax.get_window_extent()
        geometry = dict(left=bounds.x0, right=bounds.x1, top=304-bounds.y1, bottom=304-bounds.y0)
        plt.close(fig)
        return bitmap, geometry


    def run(video, archive_path, estimate_path, output):
        output.mkdir(parents=True, exist_ok=False)
        plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        reader = imageio.get_reader(video)
        meta = reader.get_meta_data();fps=meta['fps'];assert abs(fps-30)<1e-6
        source_frames = [frame for frame in reader]
        reader.close()
        estimate = np.load(estimate_path)
        rows, traces = [], []
        with zipfile.ZipFile(archive_path) as archive:
            for event in EVENTS:
                number=event['trial'];data=read_csv(archive,f'试次{number}-H7反馈.csv')
                time=data['rel_s'];lengths=matrix(data,['left_leg_0','right_leg_0'])
                early=(time>=.08)&(time<=.23)
                early_ids=np.flatnonzero(early)
                peak_index=int(early_ids[np.argmax(lengths[early].mean(1))])
                offset=event['extension_frame']/fps-time[peak_index]
                clear_air=[event['takeoff_bracket_frames'][1]/fps,event['touchdown_bracket_frames'][0]/fps]
                airborne=(time>=clear_air[0]-offset)&(time<=clear_air[1]-offset)
                # 首次收腿谷值限定在已明确腾空窗口内，远离落地压缩。
                retract=airborne&(time>=.21)&(time<=.42)
                ids=np.flatnonzero(retract)
                legs=[]
                for side,name in enumerate(('left','right')):
                    high=int(early_ids[np.argmax(lengths[early,side])])
                    low=int(ids[np.argmin(lengths[retract,side])])
                    high_cm,low_cm=lengths[[high,low],side]*100
                    min_video=offset+time[low]
                    clear_length=np.interp(clear_air[0]-offset,time,lengths[:,side])*100
                    legs.append(dict(side=name,extension_peak_cm=float(high_cm),air_min_cm=float(low_cm),
                        shortening_cm=float(high_cm-low_cm),shortening_percent=float(100*(high_cm-low_cm)/high_cm),
                        extension_peak_log_s=float(time[high]),air_min_log_s=float(time[low]),
                        air_min_video_s=float(min_video),contraction_time_ms=float((time[low]-time[high])*1000),
                        length_at_first_clear_air_frame_cm=float(clear_length),
                        shortening_after_first_clear_air_frame_cm=float(clear_length-low_cm),
                        longest_below20cm_in_air_ms=1000*longest_interval(time,airborne&(lengths[:,side]<.2)),
                        min_stays_in_clear_air_with_two_frame_offset_error=bool(
                            clear_air[0]<min_video-2/fps and min_video+2/fps<clear_air[1])))
                est_time=estimate[f'trial{number}_relative_s'];height=estimate[f'trial{number}_height_m']
                mask=(est_time>=0)&(est_time<=1);apex_ids=np.flatnonzero(mask)
                apex_time=float(est_time[apex_ids[np.argmax(height[mask])]])
                landing=(time>=.62)&(time<=.8);landing_ids=np.flatnonzero(landing)
                compressed=int(landing_ids[np.argmin(lengths[landing].mean(1))])
                row=dict(**event,video_offset_s=float(offset),video_time_formula='video_s = log_relative_s + offset',
                    clear_air_video_s=clear_air,legs=legs,
                    predicted_imu_apex_video_s=offset+apex_time,
                    predicted_landing_compression_video_s=float(offset+time[compressed]),
                    first_jump_board_us=float(np.median(data['board_us']-time*1e6)),
                    measured_fault_values=np.unique(data['fault'][airborne]).astype(int).tolist())
                row['apex_within_visual_interval']=bool(event['apex_bracket_frames'][0]/fps <= row['predicted_imu_apex_video_s'] <= event['apex_bracket_frames'][1]/fps)
                row['landing_compression_within_visual_interval']=bool(event['landing_compression_frames'][0]/fps <= row['predicted_landing_compression_video_s'] <= event['landing_compression_frames'][1]/fps)
                assert row['apex_within_visual_interval'] and row['landing_compression_within_visual_interval']
                assert all(x['min_stays_in_clear_air_with_two_frame_offset_error'] for x in legs)
                rows.append(row);traces.append((time,lengths))
        result=dict(source_video=str(video.resolve()),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),fps=fps,
            pairing='User confirmed trial1/2 match the two jumps and the waiting interval was cut from video.',
            alignment='Each jump independently anchored at maximal extension near liftoff; apex and landing compression checked separately.',
            uncertainty='Action-event alignment, no shared hardware clock. Minima checked against offsets ±2 video frames.',
            measurement='Logged hip-to-wheel distance computed from measured joints. Peak-to-air-min reduction starts near liftoff, not an exactly timed contact event.',
            trials=rows,physics_steps=0,training_updates=0)
        write_json(output/'result.json',result)
        font=ImageFont.truetype(FONT,25);small=ImageFont.truetype(FONT,20)
        normal_count=slow_count=0
        with imageio.get_writer(output/'aligned-normal.mp4',fps=30,codec='libx264',quality=8) as normal, \
             imageio.get_writer(output/'aligned-slow4x.mp4',fps=30,codec='libx264',quality=8) as slow:
            for row,(time,lengths) in zip(rows,traces):
                chart,box=plot_background(time,lengths,row)
                chart.save(output/f'trial{row["trial"]}-curve.png')
                first=int(np.ceil((row['video_offset_s']-.1)*fps));last=int(np.floor((row['video_offset_s']+.8)*fps))
                min_frame=round(np.mean([x['air_min_video_s'] for x in row['legs']])*fps)
                for frame_id in range(first,last+1):
                    video_s=frame_id/fps;log_s=video_s-row['video_offset_s']
                    current=np.array([np.interp(log_s,time,lengths[:,j])*100 for j in range(2)])
                    # 去除原画面底部空地，保留机器人和接触地面；原像素比例保持。
                    frame=Image.fromarray(source_frames[frame_id]).crop((0,0,1280,480))
                    canvas=Image.new('RGB',(1280,864),'white');canvas.paste(frame,(0,80));canvas.paste(chart,(0,560))
                    draw=ImageDraw.Draw(canvas);draw.rectangle((0,0,1280,80),fill='#17212c')
                    draw.text((14,6),f'第{row["trial"]}跳 | 视频 {video_s:.3f}s | 日志 {log_s:+.3f}s | 左腿 {current[0]:.1f}cm  右腿 {current[1]:.1f}cm',font=font,fill='white')
                    draw.text((14,45),'按蹬伸动作分段对齐；绿色窗口为视频明确腾空段；腿长按日志左右定义',font=small,fill='#c4dce8')
                    x=box['left']+(log_s+.1)/.9*(box['right']-box['left'])
                    draw.line((x,560+box['top'],x,560+box['bottom']),fill='#c32939',width=2)
                    for value,color in zip(current,('#2388d1','#e78a16')):
                        y=560+box['bottom']-(value-10)/29*(box['bottom']-box['top'])
                        draw.ellipse((x-5,y-5,x+5,y+5),fill=color)
                    normal.append_data(np.asarray(canvas));normal_count+=1
                    draw.rectangle((1010,82,1279,114),fill='#17212c')
                    draw.text((1020,84),'0.25×慢放',font=small,fill='white')
                    for _ in range(4):slow.append_data(np.asarray(canvas));slow_count+=1
                    if frame_id==min_frame:canvas.save(output/f'trial{row["trial"]}-minimum.png')
        validation=[]
        for name,count in [('aligned-normal.mp4',normal_count),('aligned-slow4x.mp4',slow_count)]:
            movie=imageio.get_reader(output/name);metadata=movie.get_meta_data();decoded=sum(1 for _ in movie);movie.close()
            assert decoded==count and metadata['fps']==30
            validation.append(dict(file=name,frames=count,duration_s=count/30,full_decode_passed=True))
        result['videos']=validation
        write_json(output/'result.json',result)
        print(json.dumps(rows,ensure_ascii=False,indent=2))

    parser=argparse.ArgumentParser(description=align_video_tuck.__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--height-estimate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.video,args.archive,args.height_estimate,args.output)


def probe_airborne_wheel_inertia():
    """从同一空中状态比较右轮附加惯量，使用同一段已记录的动作。"""
    import zipfile

    import numpy as np
    import torch
    from mjlab.managers.event_manager import RecomputeLevel
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
    from .analyze_real022 import read_csv
    from .compare_landing_lead import ARCHIVE
    from .probe_takeoff_work import ROOT, sha, write_json

    REFERENCE = ROOT/'artifacts/fudan_ppo_jump/20261125-flight-wheel-02'
    START = 18
    STOP = 52
    SCALES = (1., .65, .5, .4)


    @torch.inference_mode()
    def run(out, *, check_speed_taper=False):
        out.mkdir(parents=True, exist_ok=False)
        capture = json.loads((REFERENCE/'capture.json').read_text())
        assert capture['archive_sha']==sha(ARCHIVE)
        idx = next(i for i,c in enumerate(capture['cases']) if c['arm']=='right_wheel_log' and c['scenario']=='imu')
        with np.load(REFERENCE/'gpu.npz') as raw:
            assert raw['intervention'][START:STOP,idx].all()
            q0 = raw['q'][START,idx].copy()
            v0 = raw['v'][START,idx].copy()
            actions = raw['action'][START:STOP,idx].copy()
        with zipfile.ZipFile(ARCHIVE) as archive:
            real = read_csv(archive,'试次2-H7控制.csv')
        scales = (*SCALES, 1., .5) if check_speed_taper else SCALES
        env = JumpEnv(len(scales),823,'cuda:0',False,cfg=jump_config(),record_flat=True)
        try:
            device = env.device
            env.reset_idx(torch.arange(len(scales),device=device))
            sim = env.env.sim
            right = int(sim.mj_model.joint('robot/rfwheel').dofadr[0])
            act_id = int(sim.mj_model.actuator('robot/rfwheel_motor').id)
            assert sim.mj_model.actuator_trnid[act_id,0] == sim.mj_model.joint('robot/rfwheel').id
            assert sim.mj_model.actuator_gainprm[act_id,0] == sim.mj_model.actuator_gear[act_id,0] == 1
            assert not env.action._wheel_speed_shaping and not env.action.wheel_motor.enabled
            sim.expand_model_fields(('dof_armature',))
            armature = float(sim.model.dof_armature[0,right])
            sim.model.dof_armature[:,right] *= torch.tensor(scales,device=device)
            sim.recompute_constants(RecomputeLevel.set_const)
            sim.data.qpos[:] = torch.as_tensor(q0,device=device)
            sim.data.qvel[:] = torch.as_tensor(v0,device=device)
            sim.data.ctrl.zero_()
            sim.data.qacc_warmstart.zero_()
            sim.forward()
            env.env.scene.update(dt=0.)
            sim.sense()
            env.commands[:] = torch.tensor([0.,0.,.22],device=device)
            taper_parameters = None
            if check_speed_taper:
                from ct_mjlab.envs.chuanliantui.huananhu_action import wheel_response_input
                from ct_mjlab.envs.chuanliantui.model import load_model
                legacy_model = load_model()
                legacy_motor = legacy_model.actuator('rfwheel_motor').id
                _, cutoff, exponent = legacy_model.actuator_gainprm[legacy_motor,:3]
                # 保留原速度衰减形状，采用单位低速增益和原命令限矩。
                taper_parameters = [1.,float(cutoff),float(exponent)]
                taper = torch.tensor(taper_parameters,device=device,dtype=torch.float32)[None]
                a = env.action
                apply = a.apply_actions
                joint_ids = a._physical_joint_ids[a._wheel_action_ids[-1:]]
                def apply_taper():
                    apply()
                    request = a.torques[:,5:6]
                    output = request.clone()
                    output[-2:] = wheel_response_input(request[-2:],sim.data.qvel[-2:,right:right+1],taper)
                    a._entity.set_joint_effort_target(output,joint_ids=joint_ids)
                a.apply_actions = apply_taper
            # 记录实际执行器扭矩，不混用控制器目标或实机请求字段。
            frame = env.trace_frame
            torque = []
            def capture_frame():
                trace = frame()
                torque.append(sim.data.actuator_force[:,act_id].clone())
                return trace
            env.trace_frame = capture_frame
            speeds = [sim.data.qvel[:,right].cpu().numpy().copy()]
            traces = []
            for action in torch.as_tensor(actions,device=device):
                env.substeps.clear()
                env.step(action.expand(len(scales),-1),auto_reset=False,resample=False)
                assert len(env.substeps)==10 and not sim.wp_data.overflow.numpy().any()
                speeds.append(sim.data.qvel[:,right].cpu().numpy().copy())
                traces.extend(torch.stack(env.substeps).cpu().numpy())
            speeds, traces = np.asarray(speeds), np.asarray(traces)
            torque = torch.stack(torque).cpu().numpy()
            assert np.isfinite(speeds).all() and abs(torque).max()<=3.900001
            assert not (traces[:,:,8:10]>.5).any() and not (traces[:,:,10]>1).any()
            np.testing.assert_allclose(sim.model.dof_armature[:,right].cpu().numpy(),armature*np.array(scales),atol=1e-8)
            t = np.arange(START,STOP+1)*.01
            measured = np.interp(t,real['rel_s'],real['velocity_5'])
            requested = np.interp(t,real['rel_s'],real['pd_Nm_5'])
            # 实机两端按时间插值。仿真同初始轮速，只比较相对轮速变化，单列绝对轮速。
            end_300 = 30-START
            shift = measured-measured[0]
            rows = []
            for j,multiplier in enumerate(scales):
                change = speeds[:,j]-speeds[0,j]
                rows.append(dict(scale=multiplier,armature_kg_m2=armature*multiplier,speed_taper=j>=len(SCALES),
                    wheel_300=float(speeds[end_300,j]),delta_180_300=float(change[end_300]),wheel_520=float(speeds[-1,j]),
                    initial_aligned_rmse_to_300=float(np.sqrt(np.mean((change[:end_300+1]-shift[:end_300+1])**2))),
                    actual_rmse_330_520=float(np.sqrt(np.mean((speeds[15:,j]-measured[15:])**2))),
                    torque_180_300=float(torque[:120,j].mean())))
            report = dict(archive_sha=sha(ARCHIVE),reference=str(REFERENCE.relative_to(ROOT)),
                window_ms=[180,520],real_v180=float(measured[0]),real_v300=float(measured[end_300]),
                real_v520=float(measured[-1]),real_delta_180_300=float(shift[end_300]),
                real_request_180_300=float(requested[:end_300+1].mean()),
                real_300_420_speed_max_min=np.quantile(measured[end_300:25],[1,0]).tolist(),
                real_330_420_request_max_min=np.quantile(requested[15:25],[1,0]).tolist(),
                sim_initial_speed=float(speeds[0,0]),sim_damping=float(sim.mj_model.dof_damping[right]),
                sim_friction=float(sim.mj_model.dof_frictionloss[right]),taper_parameters=taper_parameters,rows=rows,no_contacts=True,optimizer_updates=0)
            write_json(out/'report.json',report)
            np.savez_compressed(out/'wheel.npz',time_s=t,sim_speed=speeds,sim_torque=torque,real_speed=measured,real_torque_request=requested)
            print(json.dumps(report,indent=2))
        finally:
            env.close()

    p=argparse.ArgumentParser(description=probe_airborne_wheel_inertia.__doc__);p.add_argument('out',type=Path)
    p.add_argument('--check-speed-taper',action='store_true')
    args=p.parse_args()
    run(args.out,check_speed_taper=args.check_speed_taper)


def probe_leg_drive():
    """冻结 Jump 权重。按 PD 更新拍记录控制目标，在原物理子步核对实际执行力矩。"""
    import shutil
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    import numpy as np
    import torch
    from mjlab.utils.lab_api.math import quat_apply_inverse
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import PhysicalAction
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
    from . import evaluate, handoff, measure_flat
    from .attribute_handoff80 import timeline

    MOTORS = ('lf0','lf00','rf0','rf00')


    def run(checkpoint, reference, output, *, keep_flat=False):
        output.mkdir(parents=True,exist_ok=False)
        walk,jump,saved=evaluate.policies(checkpoint,'cuda:0')
        baseline_sha=json.loads((reference.parent/'report.json').read_text())['model_sha256']
        if sha(checkpoint)!=baseline_sha:
            assert (saved.get('resume_from') or {}).get('sha256')==baseline_sha
        apply=PhysicalAction.apply_actions
        frame=JumpEnv.trace_frame
        rows=[]
        held={}
        meta={}

        def probe_pd(action):
            refreshed=action._pd_tick==0
            apply(action)
            legs=action._leg_action_ids
            sim=action._env.sim
            if refreshed:
                delayed=action._action_history[(action._history_head-action.action_delay_steps)%len(action._action_history),
                                               action._env_ids][:,legs]
                center=action._reference_pos[:,legs]
                target=(action._nominal_pos[:,legs]+action.cfg.leg_position_scale*delayed).clamp(center-3.14,center+3.14)
                q=sim.data.qpos[:,action._motor_q_adr[legs]]
                v=sim.data.qvel[:,action._motor_v_adr[legs]]
                strength=action.motor_strength[:,legs]
                prop=action.cfg.leg_stiffness*action.kp_scale[:,legs]*(target-q)
                damp=-action.cfg.leg_damping*action.kd_scale[:,legs]*v
                held.update(target=target,p=prop*strength,d=damp*strength,request=(prop+damp)*strength)
            held['refreshed']=refreshed

        def probe_frame(env):
            trace=frame(env)
            sim=env.env.sim
            a=env.action
            legs=a._leg_action_ids
            if 'motor_ids' not in meta:
                meta['motor_ids']=[sim.mj_model.actuator('robot/'+name+'_motor').id for name in MOTORS]
                meta['limit']=a._effort_limits[legs].cpu().tolist()
                meta['base_slot']=env.env.scene['jump_ground'].primary_names.index('base_link')
                for j,n in enumerate(MOTORS):
                    assert sim.mj_model.joint('robot/'+n).qposadr[0]==int(a._motor_q_adr[legs[j]])
                assert not a.cfg.disturbances.action_delay and a.cfg.pd_decimation==5
            delta=sim.data.xpos[:,env.wheel_ids]-sim.data.xanchor[:,env.hip_ids]
            quat=env.robot.data.root_link_quat_w[:,None].expand(-1,2,-1)
            local=quat_apply_inverse(quat.reshape(-1,4),delta.reshape(-1,3)).reshape(-1,2,3)
            length=local[:,:,(0,2)].norm(dim=-1)
            ids=meta['motor_ids']
            base_force=env.env.scene['jump_ground'].data.force[:,meta['base_slot']].norm(dim=-1,keepdim=True)
            rows.append(torch.cat((held['target'],sim.data.qpos[:,a._motor_q_adr[legs]],held['p'],held['d'],
                held['request'],a._torques[:,legs],sim.data.ctrl[:,ids],sim.data.actuator_force[:,ids],
                length,torch.full_like(length[:,:1],float(held['refreshed'])),base_force),dim=1))
            return trace

        with TemporaryDirectory() as tmp, patch.object(handoff,'LANDING',dict(handoff.LANDING,buffer_ticks=8)), \
             patch.object(PhysicalAction,'apply_actions',probe_pd),patch.object(JumpEnv,'trace_frame',probe_frame):
            work=Path(tmp)/'flat'
            profile=measure_flat.collect_profile(work,'walk_jump_walk',walk,jump,landing_handoff=True)
            batch=torch.stack(rows).cpu().numpy()
            cases=[]
            for i in range(20):
                name=f'start{i:02}.npz'
                with np.load(work/name) as new,np.load(reference/name) as old:
                    assert all(np.array_equal(old[k],new[k]) for k in ('qpos0','qvel0','history0'))
                    t,mode=new['trace'],new['mode']
                    active_steps=np.flatnonzero(mode)
                    if keep_flat:
                        # 直接用执行交接的首次真实承重拍，避免把随后的弹跳选作首跳。
                        confirmed=-1
                        if len(active_steps):
                            expected,confirmed=handoff.expected_landing_mode(t,int(active_steps[0]))
                            assert np.array_equal(expected,mode)
                        if confirmed<0:
                            cases.append(dict(case=i,measured=False,initial_exact=True,reason='no_confirmed_touchdown'))
                            continue
                        first=10*confirmed
                        wheel=first+int(np.flatnonzero((t[first:first+10,8:10]>.5).any(1))[0])
                        switch=10*(int(active_steps[-1])+1)
                        if wheel+1000>len(t):
                            cases.append(dict(case=i,measured=False,initial_exact=True,reason='incomplete_landing_window'))
                            continue
                        other=np.flatnonzero(t[wheel:wheel+1000,10]>1.)+wheel
                    else:
                        _,wheel,switch,other=timeline(t,mode)
                    _,ow,os,oo=timeline(old['trace'],old['mode'])
                    assert wheel+60<switch and len(oo)
                    sl=slice(wheel-30,wheel+81)
                    arr=batch[sl,i]
                    target,q,p,d,req,limited,ctrl,actual=np.split(arr[:,:32],8,axis=1)
                    limit=np.array(meta['limit'])
                    assert np.max(abs(limited-np.clip(req,-limit,limit)))<1e-4
                    assert np.max(abs(ctrl-limited))<1e-4 and np.max(abs(actual-ctrl))<1e-4
                    assert np.max(abs(req-p-d))<1e-4
                    active=mode[np.arange(wheel,wheel+61)//10]
                    assert active.all() and arr.shape==(111,36) and np.isfinite(arr).all()
                    np.savez_compressed(output/name,ms=np.arange(-30,81),target=target,q=q,p=p,d=d,requested=req,
                        applied=actual,ctrl=ctrl,limit=limit,length=arr[:,32:34],refresh=arr[:,34],
                        trace=t[sl],wheel_ms=wheel,switch_ms=switch,first_nonwheel_ms=int(other[0]) if len(other) else -1)
                    cases.append(dict(case=i,measured=True,wheel_ms=wheel,original_wheel_ms=ow,hit_delta_ms=int(other[0]-wheel) if len(other) else None,
                        original_hit_delta_ms=int(oo[0]-ow),switch_delta_ms=switch-wheel,original_switch_delta_ms=os-ow,
                        exact_trace=np.array_equal(old['trace'],t),exact_mode=np.array_equal(mode,old['mode'])))
            if keep_flat:
                np.savez_compressed(output/'base_contact.npz',force_N=batch[:,:,35])
                shutil.copytree(work,output/'flat')
                (output/'profile.json').write_text(json.dumps(profile,indent=2)+'\n')
        (output/'capture.json').write_text(json.dumps(dict(motors=MOTORS,checkpoint=sha(checkpoint),
            walk_sha=sha(evaluate.WALK),dt_ms=1,pd_dt_ms=5,policy_dt_ms=10,optimizer_updates=0,**meta,cases=cases),indent=2))

    parser=argparse.ArgumentParser(description=probe_leg_drive.__doc__)
    for arg in ('checkpoint','reference','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--keep-flat',action='store_true')
    args=parser.parse_args()
    run(args.checkpoint,args.reference,args.output,keep_flat=args.keep_flat)


def report_flight_wheel():
    """对比空中轮速干预、首次触轮和 WALK 交接后的实机与仿真轨迹。"""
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
    from .report_full_jump import metrics, replay

    LABELS = {
        'walk': '原策略', 'onset_input': '只替换反转初期输入',
        'right_wheel_log': '复用右轮目标', 'both_wheels_log': '复用双轮目标',
        'right_wheel_log_wait': '复用右轮目标并等待', 'both_wheels_log_wait': '复用双轮目标并等待',
    }


    def pitch_degrees(q):
        return Rotation.from_quat(q[..., [4, 5, 6, 3]].reshape(-1, 4)).as_euler('xyz', degrees=True)[:, 1].reshape(q.shape[:-1])


    def run(out):
        cap = json.loads((out/'capture.json').read_text())
        alignment = json.loads(ALIGN.read_text())
        assert cap['wheel_study'] and cap['archive_sha'] == alignment['archive_sha256'] == sha(ARCHIVE)
        second = next(trial for trial in alignment['trials'] if trial['trial'] == 2)
        touch_window = 1000*(np.asarray(second['touchdown_bracket_frames'])/alignment['fps']-second['video_offset_s'])
        walk_ms = round(cap['real_walk_s']*1000)
        with zipfile.ZipFile(ARCHIVE) as archive:
            inference, feedback, control = [read_csv(archive, f'试次2-{name}.csv') for name in ('模型输入动作', 'H7反馈', 'H7控制')]
        jump_start = np.flatnonzero(inference['model']=='5200')[0]
        real_t = feedback['rel_s']*1000
        real_pd_t = control['rel_s']*1000
        real_pitch = Rotation.from_quat(matrix(feedback,[f'quat_{j}' for j in (1,2,3,0)])).as_euler('xyz',degrees=True)[:,1]
        target_logged = matrix(inference, ['action_2','action_5'])[jump_start:jump_start+cap['steps']]*10
        model = mujoco.MjModel.from_binary_path(str(out/'model.mjb'))
        right_wheel = model.joint('robot/rfwheel').dofadr[0]
        rows = []
        with np.load(out/'gpu.npz') as raw:
            q, trace = raw['q'], raw['trace']
            speeds = raw['v'][:, :, right_wheel]
            targets = (raw['action'][:, :, [2,5]]*10).clip(-150,150)
            intervention = raw['intervention']
            pitch = pitch_degrees(q)
            assert trace.shape == (cap['steps']*10,len(cap['cases']),23) and np.isfinite(trace).all()
            for j,case in enumerate(cap['cases']):
                base = next(i for i,c in enumerate(cap['cases']) if c['scenario']==case['scenario'] and c['arm']=='walk')
                assert all(np.array_equal(raw[key][base],raw[key][j]) for key in ('q0','v0','initial_obs'))
                row = dict(**case,**metrics(trace[:,j],pitch[:,j],raw['switch_ms'][j],raw['done_ms'][j],walk_ms))
                applied = np.flatnonzero(intervention[:,j])
                row['intervention_ticks'] = len(applied)
                arm = case['arm']
                if arm=='walk':
                    assert not len(applied)
                else:
                    assert len(applied)>0 and not raw['mode'][applied,j].any()
                    assert (applied*10 >= row['first_liftoff_ms']).all() and (applied*10 < row['first_wheel_touchdown_ms']).all()
                    if arm.startswith('both_wheels_log'):
                        np.testing.assert_allclose(targets[applied,j],target_logged[applied].clip(-150,150),atol=2e-5,rtol=0)
                    if arm.startswith('right_wheel_log'):
                        np.testing.assert_allclose(targets[applied,j,1],target_logged[applied,1].clip(-150,150),atol=2e-5,rtol=0)
                row['right_target_180_rad_s'] = float(targets[18,j,1])
                row['right_speed_300_rad_s'] = float(speeds[30,j])
                # 取触地前最后一个策略拍，排除接触冲击造成的轮速跳变。
                pre_touch = (row['first_wheel_touchdown_ms']-1)//10
                row['right_speed_before_touchdown_rad_s'] = float(speeds[pre_touch,j])
                first_wheel = trace[row['first_wheel_touchdown_ms'],j,8:10] > .5
                row['first_wheel'] = 'both' if first_wheel.all() else ('left' if first_wheel[0] else 'right')
                before_handoff = trace[:row['walk_switch_ms'],j]
                row['nonwheel_contact_before_walk_ms'] = int((before_handoff[:,10]>1).sum())
                own_switch = row['walk_switch_ms']//10
                row['absolute_pitch_peak_250_after_own_switch_deg'] = float(abs(pitch[own_switch:own_switch+26,j]).max())
                rows.append(row)
        with (out/'cases.csv').open('x') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        nominal_indices = {row['arm']:j for j,row in enumerate(rows) if row['scenario']=='imu'}
        real_peak = float(abs(real_pitch[(real_t>=walk_ms)&(real_t<=walk_ms+250)]).max())
        real_before = control['velocity_5'][np.flatnonzero(real_pd_t<touch_window[0])[-1]]
        report = dict(real=dict(right_target_180_rad_s=float(target_logged[18,1]),
                                right_speed_300_rad_s=float(np.interp(300,real_pd_t,control['velocity_5'])),
                                right_speed_before_touchdown_rad_s=float(real_before), touch_window_ms=touch_window.tolist(),
                                absolute_pitch_peak_250_deg=real_peak),
                      nominal={arm:rows[j] for arm,j in nominal_indices.items()}, case_count=len(rows),
                      pairs_verified=True, logged_targets_verified=True)
        write_json(out/'report.json',report)

        plt.rcParams.update({'font.family':['Noto Sans CJK SC'],'axes.unicode_minus':False})
        fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
        clock=np.arange(len(q))*10
        axes[0].plot(clock,target_logged[:,1],color='black',label='实机')
        axes[1].plot(real_pd_t,control['velocity_5'],color='black',label='实机')
        axes[2].plot(real_t,real_pitch,color='black',label='实机')
        for arm in ('walk','onset_input','right_wheel_log','right_wheel_log_wait'):
            j=nominal_indices[arm]
            for ax,values in zip(axes,(targets[:,:,1],speeds,pitch)):
                ax.plot(clock,values[:,j],label=LABELS[arm])
        for ax,label in zip(axes,('右轮目标 / rad/s','右轮实测或仿真速度 / rad/s','俯仰 / °')):
            ax.set_ylabel(label);ax.set_xlim(100,1050);ax.grid(alpha=.2)
            ax.axvspan(*touch_window,alpha=.14,color='#b65523',label='实拍触地窗口');ax.axvline(walk_ms,color='grey',ls=':',label='实机切 WALK')
        axes[0].legend(ncol=3,fontsize=8)
        axes[-1].set_xlabel('切入 Jump 后 / ms')
        fig.savefig(out/'flight-wheel.png',dpi=145);plt.close(fig)
        video_path=ROOT/'artifacts/fudan_ppo_jump/20261125-ground-replay-01/source/real-video-1.mp4'
        assert sha(video_path)==alignment['video_sha256']
        replay(out,q,model,{arm:nominal_indices[arm] for arm in ('walk','right_wheel_log')},
               rows,video_path,second['video_offset_s'],cap['real_walk_s'],LABELS)

    parser=argparse.ArgumentParser(description=report_flight_wheel.__doc__)
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)


def report_full_swing():
    """全程 GPU 摆角目标对照的时序、落地统计和并排慢放。"""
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
    from .report_full_jump import metrics, replay

    LABELS = {'right_wheel_log':'原摆角', 'logged_swing':'复用实机摆角目标',
              'center_swing':'触地前摆回身下', 'logged_then_center':'先后摆，再摆回身下'}
    DIRECTION = np.array([-180/np.pi,180/np.pi])


    def swing(hips):
        return hips.reshape(*hips.shape[:-1],2,2).mean(-1)*DIRECTION


    def run(out):
        cap=json.loads((out/'capture.json').read_text());alignment=json.loads(ALIGN.read_text())
        assert cap['swing_study'] and cap['archive_sha']==alignment['archive_sha256']==sha(ARCHIVE)
        real = next(trial for trial in alignment['trials'] if trial['trial']==2)
        touch = 1000*(np.array(real['touchdown_bracket_frames'])/alignment['fps']-real['video_offset_s'])
        walk_ms = round(cap['real_walk_s']*1000)
        with zipfile.ZipFile(ARCHIVE) as archive:
            pd, feedback, net = [read_csv(archive,'试次2-'+name+'.csv') for name in ('H7控制','H7反馈','模型输入动作')]
        real_time = feedback['rel_s']*1000
        control_time = pd['rel_s']*1000
        real_angle = np.degrees(matrix(feedback,['left_leg_1','right_leg_1']))
        real_target = swing(matrix(pd,[f'target_{i}' for i in range(4)]))
        real_from_hip = swing(matrix(pd,[f'current_{i}' for i in range(4)]))
        mask = (control_time>=250)&(control_time<=touch[0])
        pairing = np.abs(control_time[mask,None]-real_time).argmin(1)
        coordinate_error = float(abs(real_from_hip[mask]-real_angle[pairing]).max())
        assert coordinate_error < .1
        early = np.argmin(abs(control_time[:,None]-[280,350,500]),axis=0)
        real_samples = [{'ms':float(control_time[i]),'target_deg':real_target[i].tolist(),'actual_deg':real_from_hip[i].tolist()} for i in early]
        orient = matrix(feedback,[f'quat_{j}' for j in (1,2,3,0)])
        real_pitch = Rotation.from_quat(orient).as_euler('xyz',degrees=True)[:,1]
        model=mujoco.MjModel.from_binary_path(str(out/'model.mjb'))
        hip_ids=[model.joint('robot/'+n).qposadr[0] for n in ('lf0','lf00','rf0','rf00')]
        wheel_id=model.joint('robot/rfwheel').dofadr[0]
        with np.load(out/'gpu.npz') as raw,np.load(out/'swing-targets.npz') as interventions:
            q,trace=raw['q'],raw['trace'];clock=np.arange(len(q))*10
            pitch=Rotation.from_quat(q[..., [4,5,6,3]].reshape(-1,4)).as_euler('xyz',degrees=True)[:,1].reshape(q.shape[:2])
            leg_angle = swing(q[:,:,hip_ids]); targets = swing(interventions['applied']); active = interventions['active']
            before, after = interventions['before'], interventions['applied']
            extension_error = float(abs(np.diff(before.reshape(*before.shape[:2],2,2),axis=-1)-np.diff(after.reshape(*after.shape[:2],2,2),axis=-1)).max())
            assert extension_error<1e-6 and np.array_equal(before[~active],after[~active])
            assert not raw['mode'][active].any() and np.isfinite(trace).all()
            jump_idx = np.flatnonzero(net['model']=='5200')[0]
            wheel_tape = net['action_5'][jump_idx:jump_idx+len(q)].clip(-15,15)
            rows=[]
            for j,case in enumerate(cap['cases']):
                base=next(i for i,c in enumerate(cap['cases']) if c['scenario']==case['scenario'] and c['arm']=='right_wheel_log')
                assert all(np.array_equal(raw[key][base],raw[key][j]) for key in ('q0','v0','initial_obs'))
                wheel_active=raw['intervention'][:,j]
                np.testing.assert_allclose(raw['action'][wheel_active,j,5],wheel_tape[wheel_active],atol=1e-6,rtol=0)
                row=dict(**case,**metrics(trace[:,j],pitch[:,j],raw['switch_ms'][j],raw['done_ms'][j],walk_ms))
                land=row['first_wheel_touchdown_ms']; assert land is not None
                applied = clock[active[:,j]]
                # 策略拍开始时只能看到上一拍载荷，首次承重可与末次干预落在同一毫秒。
                assert (applied <= land).all()
                pre=(land-1)//10
                hit=trace[land,j,8:10]>.5
                pitch_post_walk=pitch[walk_ms//10:(walk_ms+250)//10+1,j]
                first_120=pitch[(clock>=land)&(clock<=land+120),j]
                row.update(first_wheel='both' if hit.all() else ('left' if hit[0] else 'right'),
                           swing_before_touchdown_deg=leg_angle[pre,j].tolist(),
                           target_before_touchdown_deg=targets[pre,j].tolist(),
                           right_speed_before_touchdown_rad_s=float(raw['v'][pre,j,wheel_id]),
                           signed_peak_after_walk_deg=float(pitch_post_walk[np.argmax(abs(pitch_post_walk))]),
                           pitch_touch_first_120_deg=[float(first_120.min()),float(first_120.max())],
                           swing_control_window_ms=applied[[0,-1]].tolist() if len(applied) else None)
                rows.append(row)
        with (out/'cases.csv').open('x') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        nominal={c['arm']:j for j,c in enumerate(rows) if c['scenario']=='imu'}
        write_json(out/'report.json',dict(real_samples=real_samples,real_touchdown_ms=touch.tolist(),
            nominal={arm:rows[i] for arm,i in nominal.items()},cases=rows,control_feedback_swing_match_deg=coordinate_error,
            extension_difference_error_rad=extension_error,paired_and_wheel_tape_verified=True,optimizer_updates=0))
        plt.rcParams.update({'font.family':['Noto Sans CJK SC'],'axes.unicode_minus':False})
        fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
        for j,ax in enumerate(axes[:2]):
            ax.plot(control_time,real_target[:,j],color='black',ls='--',label='实机摆角目标')
            ax.plot(real_time,real_angle[:,j],color='black',label='实机摆角反馈')
        axes[2].plot(real_time,real_pitch,color='black',label='实机俯仰')
        for arm,j in nominal.items():
            for side,ax in enumerate(axes[:2]):ax.plot(clock,leg_angle[:,j,side],label=LABELS[arm])
            axes[2].plot(clock,pitch[:,j],label=LABELS[arm])
        for ax,label in zip(axes,('左腿摆角 / °','右腿摆角 / °','机身俯仰 / °')):
            ax.set_ylabel(label);ax.set_xlim(250,1050);ax.grid(alpha=.2);ax.axvspan(*touch,alpha=.12,color='tab:orange');ax.axvline(walk_ms,color='grey',ls=':')
        axes[0].legend(ncol=3,fontsize=8);axes[-1].set_xlabel('切入 Jump 后 / ms，阴影为实拍触地窗口，虚线为切回 WALK')
        fig.savefig(out/'swing-and-landing.png',dpi=145);plt.close(fig)
        source=ROOT/'artifacts/fudan_ppo_jump/20261125-ground-replay-01/source/real-video-1.mp4'
        assert sha(source)==alignment['video_sha256']
        replay(out,q,model,{arm:nominal[arm] for arm in ('logged_swing','logged_then_center')},rows,source,real['video_offset_s'],cap['real_walk_s'],LABELS)

    p=argparse.ArgumentParser(description=report_full_swing.__doc__);p.add_argument('out',type=Path);run(p.parse_args().out)
