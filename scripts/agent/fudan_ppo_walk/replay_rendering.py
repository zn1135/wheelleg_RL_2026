"""fudan_ppo_walk / replay rendering. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def pose_ticks(trace):
    from .render import nearest_trace_ticks
    return nearest_trace_ticks(trace['time'], trace['qpos_time'])


def render_failed_replays():
    """Extract complete failed chapters and annotate their recorded500Hz contact loads."""

    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(render_failed_replays.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--video-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scores = json.loads((args.recording/'diagnostic_summary.json').read_text())
    protocol = json.loads((args.recording/'protocol.json').read_text())
    samples = {sample['id']: sample for sample in protocol['samples']}
    index = json.loads(args.video_index.read_text())
    original = index['videos'][0]
    source = Path(original['path'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original['sha256']
    chapters = {chapter['sample_id']: chapter for chapter in original['chapters']}
    failed = [row for row in scores['samples'] if not row['passed']]
    # 先看机身触地，再看高速前进，其他失败全部保留。
    failed.sort(key=lambda row: (not row.get('fell', False), samples[row['sample_id']]['case']['category'] != 'forward'))
    font = ImageFont.truetype('DejaVuSans.ttf', 16)
    reader = imageio.get_reader(source)
    frames = 0
    results = []
    combined = args.output/'all-failures.mp4'
    with imageio.get_writer(combined, fps=50, codec='libx264', quality=7) as writer:
        for row in failed:
            sid = row['sample_id']
            chapter = chapters[sid]
            assert chapter['complete'] and row['complete']
            trace_path = args.recording/'traces'/(sid+'.npz')
            assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == chapter['trajectory_sha256']
            with np.load(trace_path) as saved:
                trace = {key: saved[key] for key in saved.files}
            duration = chapter['duration_s']
            count = round(duration*50)
            start = frames
            clip = args.output/(sid+'.mp4')
            with imageio.get_writer(clip, fps=50, codec='libx264', quality=7) as single:
                for i in range(count):
                    frame = reader.get_data(round(chapter['start_s']*50)+i)
                    canvas = Image.new('RGB', (960,800), '#17212b')
                    canvas.paste(Image.fromarray(frame), (0,0))
                    draw = ImageDraw.Draw(canvas)
                    # 用实际时间戳覆盖整帧，兼容 1 ms 和 2 ms 物理步。
                    lo, hi = np.searchsorted(trace['time'], (np.array([i,i+1])/50)-1e-9)
                    weight = trace['weight'][lo:hi]
                    wheels = trace['wheel_support'][lo:hi]
                    ratio = wheels.sum(-1)/weight
                    each_ok = bool((wheels >= np.maximum(.1*weight,5.)[:,None]).all())
                    total_ok = bool(((ratio>=.8)&(ratio<=1.2)).all())
                    active = i/50 >= duration-1
                    color = '#66dd99' if each_ok and total_ok else '#ff7777'
                    peak = float(trace['base_contact'][lo:hi].max())
                    reason = 'Startup body contact (whole-trajectory failure)' if row.get('fell') else 'Wheel-load continuity during final1s'
                    lines = [f'FAIL REASON: {reason}',
                        f'20ms loads: L={wheels[:,0].min():.1f}..{wheels[:,0].max():.1f}N  R={wheels[:,1].min():.1f}..{wheels[:,1].max():.1f}N',
                        f'Total/weight={ratio.min():.3f}..{ratio.max():.3f}; required0.8..1.2; each wheel >= {max(.1*float(weight[0]),5.):.1f}N',
                        f'Final1s scoring window: {"ACTIVE" if active else "not yet"} | wheel check: {"OK" if each_ok and total_ok else "outside limits"}',
                        f'Body-force peak in this20ms: {peak:.1f}N | video50fps, normal1x']
                    for j,line in enumerate(lines):
                        draw.text((12,650+28*j),line,font=font,fill=color if j in (1,2,3) and active else 'white')
                    pixels = np.asarray(canvas)
                    writer.append_data(pixels)
                    single.append_data(pixels)
                    if (sid=='diagnostic_9' and i==13) or (sid=='diagnostic_5' and i==310):
                        imageio.imwrite(args.output/(sid+'-review.png'),pixels)
                    frames += 1
            results.append(dict(sample_id=sid,case=samples[sid]['case'],start_s=start/50,duration_s=count/50,
                failure_reason=reason,complete=True,path=str(clip),sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))
    reader.close()
    verified = []
    for path,expected in [(combined,frames),*[(Path(row['path']),round(row['duration_s']*50)) for row in results]]:
        video = imageio.get_reader(path)
        actual = video.count_frames()
        assert actual==expected and video.get_meta_data()['fps']==50.
        video.get_data(actual-1)
        video.close()
        verified.append(dict(path=str(path),frames=actual,fps=50,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert {row['sample_id'] for row in results} == {row['sample_id'] for row in scores['samples'] if not row['passed']}
    report = dict(scope='Existing encoded frames and recorded loads only',source_video=str(source),
        source_video_sha256=original['sha256'],checkpoint_sha256=index['checkpoint_sha256'],
        failed_samples=len(results),chapters=results,all_frames=frames,duration_s=frames/50,verified=verified,
        physics_steps=0,model_forwards=0,optimizer_updates=0,mesh_rendering_steps=0,
        note='Full first episodes, no speed changes; load extrema cover all500Hz samples in each20ms frame')
    (args.output/'index.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(failed_samples=len(results),frames=frames,duration_s=frames/50,verified_videos=len(verified)),indent=2))


def render_height_replay():
    """Render saved GPU height trajectories with actual/target height; no integration."""

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts

    p=argparse.ArgumentParser(render_height_replay.__doc__);p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    folder=a.recording/'no_external';protocol=json.loads((folder/'protocol.json').read_text())
    run=json.loads((a.recording/'run.json').read_text())
    model=mujoco.MjModel.from_binary_path(str(folder/'fixtures/model.mjb'));disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth=960;model.vis.global_.offheight=640;data=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=1.5;cam.elevation=-12.;cam.azimuth=90.
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
    mapping=json.loads((folder/'fixtures/mapping.json').read_text());legs=np.asarray(mapping['motor_q'])[[0,1,3,4]]
    rows=[];videos=[]
    with mujoco.Renderer(model,width=960,height=640) as renderer:
        for sample in protocol['samples']:
            sid=sample['id'];target=sample['case']['segments'][0]['command'][2];end=sample['case']['duration']
            source=folder/'traces'/(sid+'.npz')
            with np.load(source) as saved:tr={k:saved[k].copy() for k in saved.files}
            assert tr['time'][-1]>=end-.002 and np.isfinite(tr['qpos']).all()
            final=(tr['time']>=end-5)&(tr['time']<end);qm=(tr['qpos_time']>=end-1)&(tr['qpos_time']<end)
            height=tr['position'][final,2];w,x,y,z=tr['qpos'][:,3:7].T
            yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
            rows.append(dict(sample_id=sid,target_height_m=target,actual_height_last5s_mean_m=float(height.mean()),
                actual_height_last5s_min_m=float(height.min()),actual_height_last5s_max_m=float(height.max()),
                height_error_last5s_mean_m=float((height-target).mean()),height_reward_last5s_mean=float((.01*np.exp(-(height-target)**2/.001)).mean()),
                leg_last1s_pp_deg=float(np.ptp(np.rad2deg(tr['qpos'][qm][:,legs]),axis=0).max()),
                horizontal_displacement_m=float(np.linalg.norm(tr['qpos'][-1,:2]-tr['qpos'][0,:2])),
                yaw_change_deg=float(np.rad2deg(yaw[-1]-yaw[0]))))
            path=a.output/(sid+'.mp4');frames=0
            ticks=pose_ticks(tr)
            with imageio.get_writer(path,fps=50,codec='libx264',quality=8) as writer:
                for i in range(0,len(tr['qpos'])-1,2):
                    tick=ticks[i];data.qpos[:]=tr['qpos'][i];mujoco.mj_forward(model,data)
                    # 相机只跟随水平位移，竖直观察中心固定，保留高度变化的直观对照。
                    cam.lookat[:]=[data.qpos[0],data.qpos[1],.20]
                    renderer.update_scene(data,camera=cam,scene_option=option)
                    canvas=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(canvas)
                    actual=tr['position'][tick,2];speed=np.linalg.norm(tr['linear_world'][tick,:2])
                    draw.rectangle((0,0,960,127),fill='#18212b')
                    draw.text((12,5),f'{Path(run["checkpoint"]).stem} | leg P60/D2 wheel P0.1 | no external load',font=font,fill='white')
                    draw.text((12,35),f'1x NORMAL | t={i*.01:.2f}s | cmd vx=0 yaw=0 | target h={target:.3f}m',font=font,fill='white')
                    draw.text((12,65),f'ACTUAL h={actual:.3f}m | height error={(actual-target)*100:+.1f}cm',font=font,fill='#ffbd65')
                    drift=np.linalg.norm(tr['qpos'][i,:2]-tr['qpos'][0,:2])
                    draw.text((12,95),f'speed={speed:.3f}m/s | XY from start={drift:.3f}m | horizontal following camera',font=font,fill='white')
                    frame=np.asarray(canvas);writer.append_data(frame);frames+=1
                    if i==round((end-1)*100):imageio.imwrite(path.with_suffix('.png'),frame)
            assert frames==round(end*50)
            videos.append(dict(path=str(path),frames=frames,fps=50,duration_s=end,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),trajectory_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    result=dict(checkpoint=run['checkpoint'],checkpoint_sha256=run['sha256'],rows=rows,videos=videos,
        physics_steps=0,policy_updates=0,scope='Three nominal zero-command height samples; not training population or full behavior acceptance')
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(rows,indent=2))


def render_high_yaw_failures():
    """Render every failed final-stage case from saved GPU poses, without physics steps."""
    import shutil

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts


    from scripts.agent.shared.files import sha256 as sha


    def main():
        parser = argparse.ArgumentParser(render_high_yaw_failures.__doc__)
        parser.add_argument('--evaluation', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        root = args.evaluation.resolve()
        args.output.mkdir(parents=True, exist_ok=False)
        audit = json.loads((root/'checkpoint-audit.json').read_text())
        checkpoint = root/'checkpoint/model_5000.pt'
        assert audit['iteration'] == 5000 and sha(checkpoint) == audit['checkpoint_sha256']
        diagnostic = {r['sample_id']: r for r in json.loads(
            (root/'high-yaw/5000/attitude-diagnostic.json').read_text())['rows']}
        font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        font = ImageFont.truetype(font_path, 20)
        title_font = ImageFont.truetype(font_path, 25)
        rows = []
        reel = args.output/'all_failures_1x.mp4'
        chapter = 0
        forward_calls = 0
        with imageio.get_writer(reel, fps=50, codec='libx264', quality=8) as combined:
            for recording, acceptance in (
                (root/'nominal/gpu', root/'nominal/acceptance/acceptance.json'),
                (root/'high-yaw/5000', root/'high-yaw/5000/acceptance/acceptance.json'),
            ):
                scores = json.loads(acceptance.read_text())
                protocol = json.loads((recording/'protocol.json').read_text())
                samples = {s['id']: s for s in protocol['samples']}
                model_path = recording/'fixtures/model.mjb'
                model = mujoco.MjModel.from_binary_path(str(model_path))
                disable_model_sameframe_shortcuts(model)
                model.vis.global_.offwidth = 768
                model.vis.global_.offheight = 448
                data = mujoco.MjData(model)
                cam = mujoco.MjvCamera()
                cam.distance, cam.elevation, cam.azimuth = 1.5, -12., 90.
                option = mujoco.MjvOption()
                option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
                with mujoco.Renderer(model, width=768, height=448) as renderer:
                    for score in scores['samples']:
                        if score['passed']:
                            continue
                        sid = score['sample_id']
                        case = samples[sid]['case']
                        command = case['segments'][0]['command']
                        duration = case['duration']
                        assert duration == 7 and not score['v1_diagnostic']['fell']
                        trace_path = recording/'traces'/(sid+'.npz')
                        with np.load(trace_path) as saved:
                            trace = {k: saved[k].copy() for k in saved.files}
                        phase = score['motion_phases'][0]
                        yaw_mae = phase['metrics']['yaw_mae']
                        xy_peak = score['v1_diagnostic']['last_second_measurements']['angular_xy_max']
                        # 直接核对原评分窗口；渲染不重标通过，也不推进物理。
                        selected = (trace['time'] >= 2) & (trace['time'] < 7)
                        assert abs(np.abs(trace['angular_body'][selected, 2]-command[1]).mean()-yaw_mae) < 1e-6
                        times = np.arange(round(duration*50))/50
                        pose_indices = np.searchsorted(trace['qpos_time'], times-1e-9)
                        assert np.allclose(trace['qpos_time'][pose_indices], times, atol=1e-6)
                        output = args.output/(sid+'.mp4')
                        with imageio.get_writer(output, fps=50, codec='libx264', quality=8) as writer:
                            for t, i in zip(times, pose_indices):
                                tick = int(np.searchsorted(trace['time'], t-1e-9))
                                data.qpos[:] = trace['qpos'][i]
                                mujoco.mj_forward(model, data)
                                forward_calls += 1
                                cam.lookat[:] = data.qpos[:3]
                                renderer.update_scene(data, camera=cam, scene_option=option)
                                canvas = Image.new('RGB', (768, 704), '#18212b')
                                canvas.paste(Image.fromarray(renderer.render().copy()), (0, 192))
                                draw = ImageDraw.Draw(canvas)
                                draw.text((16, 6), f'5000轮失败回放 {len(rows)+1}/6 | 正常1倍速 | {t:.2f}/7.00秒', font=title_font, fill='white')
                                draw.text((16, 45), f'目标 vx {command[0]:g} m/s   yaw {command[1]:+g} rad/s   高度 {command[2]:.2f} m', font=font, fill='white')
                                draw.text((16, 78), f'实测 vx {trace["linear_body"][tick, 0]:+.3f} m/s   yaw {trace["angular_body"][tick, 2]:+.3f} rad/s', font=font, fill='white')
                                draw.text((16, 112), f'2～7秒 yaw平均绝对误差：{yaw_mae:.4f} / 门槛0.1000 rad/s', font=font, fill='#ff8e8e' if yaw_mae > .1 else '#a9edb0')
                                draw.text((16, 145), f'6～7秒 机体系XY角速度峰：{xy_peak:.4f} / 门槛0.5000 rad/s', font=font, fill='#ff8e8e' if xy_peak > .5 else '#a9edb0')
                                label = '响应阶段0～2秒' if t < 2 else '速度评分阶段2～7秒'
                                if t >= 6:
                                    label += '；同时检查末1秒姿态'
                                draw.text((16, 644), label, font=font, fill='white')
                                note = '完整GPU轨迹；仅离线渲染；未改验收结果'
                                if sid in diagnostic:
                                    value = diagnostic[sid]['gravity_perpendicular_last1_peak_rad_s']
                                    note = f'去除竖直转动后的姿态变化峰 {value:.3f} rad/s（诊断值，未重评分）'
                                draw.text((16, 674), note, font=font, fill='#c8d5df')
                                frame = np.asarray(canvas)
                                writer.append_data(frame)
                                combined.append_data(frame)
                                if abs(t-6) < 1e-8:
                                    canvas.save(output.with_suffix('.png'))
                        row = dict(sample_id=sid, command=command, failure_reasons=score['failure_reasons'],
                            yaw_mae_rad_s=yaw_mae, body_xy_last1_peak_rad_s=xy_peak,
                            chapter_start_s=chapter, duration_s=duration, fps=50, expected_frames=len(times),
                            video=str(output.resolve()), video_sha256=sha(output),
                            trajectory=str(trace_path), trajectory_sha256=sha(trace_path),
                            model=str(model_path), model_sha256=sha(model_path),
                            acceptance=str(acceptance), acceptance_sha256=sha(acceptance))
                        rows.append(row)
                        chapter += duration
                        print(f'Rendered {sid}', flush=True)
        assert len(rows) == 6
        # 全量解码核对帧数与速度；整段保留每例0～7秒。
        for path, expected in [(Path(r['video']), r['expected_frames']) for r in rows]+[(reel, 2100)]:
            with imageio.get_reader(path) as reader:
                fps = reader.get_meta_data()['fps']
                count = sum(1 for _ in reader)
            assert fps == 50 and count == expected, (path, fps, count)
        index = dict(checkpoint=str(checkpoint), checkpoint_sha256=audit['checkpoint_sha256'],
            playback_speed=1, fps=50, duration_s=chapter, physics_steps=0, optimizer_updates=0,
            rendering_forward_calls=forward_calls, full_decode_verified=True,
            reel_sha256=sha(reel), cases=rows)
        (args.output/'video-index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2)+'\n')
        shutil.copy2(__file__, args.output/'render-source.py')
        lines = ['# 5000轮：全部6个失败工况', '', '每例完整7秒，正常1倍速；合辑42秒。红字为超标项，数值为完整评分窗口统计。均未摔倒，原评分保持。', '',
            '[播放全部失败工况](all_failures_1x.mp4)', '', '| 合辑起点 | vx / yaw / 高度 | yaw误差（≤0.1） | XY角速度峰（≤0.5） | 回放 |', '|---|---|---|---|---|']
        for r in rows:
            lines.append(f'| {r["chapter_start_s"]:g}秒 | {r["command"]} | {r["yaw_mae_rad_s"]:.5f} | {r["body_xy_last1_peak_rad_s"]:.5f} | [{r["sample_id"]}]({r["sample_id"]}.mp4) |')
        lines += ['', '高速反向三例的XY角速度含机身倾斜造成的竖直偏航投影；视频底部列出的去投影值仅作诊断，未将其改判为通过。', '',
            '推荐先核对高速姿态评分的坐标定义，再单独诊断真实yaw误差；当前结果不足以支持直接追加训练。', '',
            '来源、模型和视频SHA256、完整解码检查见video-index.json。只有读取轨迹及mj_forward渲染，无物理积分、策略推理、训练或新验收。']
        (args.output/'README.md').write_text('\n'.join(lines)+'\n')
        print('Verified six clips and 42-second reel', flush=True)

    main()


def render_numerical():
    """Show each numerically terminated trajectory at 1x, followed by an explicit missing-data card."""
    import argparse,json
    import numpy as np
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    from ct_mjlab.fudan_ppo_walk.protocol import samples
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha

    p=argparse.ArgumentParser(render_numerical.__doc__);p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    report=json.loads((a.evaluation/'score.json').read_text());lookup={s['id']:s for s in samples()}
    model=mujoco.MjModel.from_binary_path(str(a.model));data=mujoco.MjData(model)
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    disable_model_sameframe_shortcuts(model);model.vis.global_.offwidth=960;model.vis.global_.offheight=640
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    camera=mujoco.MjvCamera();camera.distance=1.8;camera.elevation=-18.;camera.azimuth=110.
    output=[]
    with mujoco.Renderer(model,height=640,width=960) as renderer:
        for row in report['samples']:
            if not row.get('numerical_failure'):continue
            path=a.evaluation/'traces'/(row['sample_id']+'.npz');sample=lookup[row['sample_id']]
            with np.load(path) as saved:trace={k:saved[k] for k in saved.files}
            observed=float(trace['time'][-1]);planned=sample['case']['duration'];video=a.output/(row['sample_id']+'.mp4')
            with imageio.get_writer(video,fps=50,codec='libx264',quality=7) as writer:
                # The final partial PD interval is reported numerically; no invented continuation.
                for t in np.arange(0.,observed,.02):
                    i=min(int(np.searchsorted(trace['qpos_time'],t-1e-9)),len(trace['qpos'])-2)
                    tick=int(np.searchsorted(trace['time'],trace['qpos_time'][i]-1e-9))
                    data.qpos[:]=trace['qpos'][i];mujoco.mj_forward(model,data);camera.lookat[:]=data.qpos[:3]
                    renderer.update_scene(data,camera=camera,scene_option=option)
                    canvas=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(canvas)
                    draw.rectangle((0,0,960,70),fill='#542020')
                    draw.text((10,6),f'CPU NUMERICAL FAILURE | {row["sample_id"]} | t={t:.2f}s | 1x speed',fill='white')
                    draw.text((10,28),f'command={sample["case"]["segments"][0]["command"]} actual vx={trace["linear_body"][tick,0]:.3f} h={trace["position"][tick,2]:.3f}',fill='white')
                    writer.append_data(np.asarray(canvas))
                canvas=Image.new('RGB',(960,640),'#241414');draw=ImageDraw.Draw(canvas)
                for i,line in enumerate(['NUMERICAL TERMINATION - NO FURTHER DATA',row['sample_id'],
                    f'Observed {observed:.3f}s / planned {planned:.3f}s; missing {planned-observed:.3f}s.',
                    'MuJoCo reported unstable acceleration. This is a failed sample, not a completed rollout.',
                    'This 2-second end card is an explanation, not simulated time.']):draw.text((30,100+35*i),line,fill='white')
                for _ in range(100):writer.append_data(np.asarray(canvas))
            output.append(dict(sample_id=row['sample_id'],observed_s=observed,planned_s=planned,complete=False,
                video_sha256=sha(video),trajectory_sha256=sha(path),video=str(video)))
    (a.output/'index.json').write_text(json.dumps(output,indent=2)+'\n')


def render_suite():
    """Normal-speed chaptered videos covering the complete nominal matrix and a random failure."""
    import argparse,json,time
    import numpy as np
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    from ct_mjlab.fudan_ppo_walk.protocol import samples
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha

    p=argparse.ArgumentParser(render_suite.__doc__);p.add_argument('--traces',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--score',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--engine',required=True);p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    report=json.loads(a.score.read_text());scores={s['sample_id']:s for s in report['samples']}
    protocol_path=a.traces.parent/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    source_samples=protocol['samples'] if protocol.get('mode') in ('diagnostic_not_formal_acceptance','fixed-window-v1') else samples()
    nominal=[s for s in source_samples if not s['randomized']]
    random_fail=next((s for s in source_samples if s['randomized'] and scores[s['id']]['complete'] and not scores[s['id']]['passed']),None)
    random_success=next((s for s in source_samples if s['randomized'] and scores[s['id']]['complete'] and scores[s['id']]['passed']),None)
    model=mujoco.MjModel.from_binary_path(str(a.model));data=mujoco.MjData(model)
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth=960;model.vis.global_.offheight=640
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    camera=mujoco.MjvCamera();camera.distance=1.8;camera.elevation=-18.;camera.azimuth=110.
    checkpoint_hash=sha(a.checkpoint);metadata=dict(engine=a.engine,checkpoint_sha256=checkpoint_hash,
        mode=protocol.get('mode','formal_987_samples'),
        final_acceptance='pending_user_video_review',nominal_cases_planned=len(nominal),videos=[],missing=[])
    with mujoco.Renderer(model,height=640,width=960) as renderer:
        for name,items in [('nominal_matrix',nominal),('random_failure',[] if random_fail is None else [random_fail]),('random_success',[] if random_success is None else [random_success])]:
            if not items:continue
            video=a.output/(name+'.mp4');chapters=[];frame_count=0
            with imageio.get_writer(video,fps=50,codec='libx264',quality=7) as writer:
                for sample in items:
                    path=a.traces/(sample['id']+'.npz')
                    if time.time()>=a.deadline or not path.exists() or not scores[sample['id']]['complete']:
                        metadata['missing'].append(sample['id']);continue
                    with np.load(path) as saved:trace={k:saved[k] for k in saved.files}
                    q=trace['qpos'];start_frame=frame_count;complete=True
                    ticks=pose_ticks(trace)
                    for i in range(0,len(q)-1,2):
                        if time.time()>=a.deadline:complete=False;break
                        data.qpos[:]=q[i];mujoco.mj_forward(model,data)
                        camera.lookat[:]=q[i,:3];camera.lookat[2]-=.025
                        renderer.update_scene(data,camera=camera,scene_option=option)
                        # Ground crosses are anchored at integer metre coordinates, not the moving camera.
                        for x in range(int(np.floor(q[i,0]))-2,int(np.floor(q[i,0]))+3):
                            for y in range(int(np.floor(q[i,1]))-2,int(np.floor(q[i,1]))+3):
                                if renderer.scene.ngeom>=renderer.scene.maxgeom:break
                                g=renderer.scene.geoms[renderer.scene.ngeom]
                                mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_BOX,np.array([.05,.05,.003]),
                                    np.array([float(x),float(y),.003]),np.eye(3).reshape(9),np.array([.95,.7,.2,1.]))
                                renderer.scene.ngeom+=1
                        canvas=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(canvas)
                        t=trace['qpos_time'][i];tick=ticks[i];cmd=sample['case']['segments'][0]['command']
                        for segment in sample['case']['segments']:
                            if t>=segment['start']:cmd=segment['command']
                        status='technical PASS' if scores[sample['id']]['passed'] else 'technical FAIL'
                        lines=[f'{a.engine} | {sample["id"]} | model {checkpoint_hash[:12]} | {status}',
                            f't={t:.2f}s  command vx={cmd[0]:+.2f}m/s yaw={cmd[1]:+.2f}rad/s height={cmd[2]:.2f}m',
                            f'actual vx={trace["linear_body"][tick,0]:+.3f}m/s yaw={trace["angular_body"][tick,2]:+.3f}rad/s h={trace["position"][tick,2]:.3f}m',
                            f'pitch={trace["roll_pitch_deg"][tick,1]:+.1f}deg body={trace["base_contact"][tick]:.1f}N xy=({q[i,0]:+.2f},{q[i,1]:+.2f})m | 1x speed | yellow marks 1m']
                        draw.rectangle((0,0,960,90),fill='#17212b')
                        for line,text in enumerate(lines):draw.text((10,6+20*line),text,fill='white')
                        writer.append_data(np.asarray(canvas));frame_count+=1
                    chapters.append(dict(sample_id=sample['id'],start_s=start_frame/50,duration_s=(frame_count-start_frame)/50,
                        complete=complete,technical_pass=scores[sample['id']]['passed'],trajectory_sha256=sha(path)))
                    if not complete:metadata['missing'].append(sample['id'])
            metadata['videos'].append(dict(path=str(video),sha256=sha(video),fps=50,frames=frame_count,chapters=chapters))
    (a.output/'index.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(engine=a.engine,videos=len(metadata['videos']),missing=len(metadata['missing']))))
