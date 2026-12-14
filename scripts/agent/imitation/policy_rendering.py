"""imitation / policy rendering. Run with python -m scripts.agent imitation <action>."""
from pathlib import Path


def render_fast_bc_screen():
    """Recorded20s baseline versus low-noise frozen BC; no simulation or learning."""
    import argparse,json
    import imageio.v2 as imageio
    import mujoco,numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def render(args):
        reports=[json.loads((p/'result.json').read_text()) for p in (args.baseline,args.candidate)]
        clips=[]
        for p,r in zip((args.baseline,args.candidate),reports):
            assert digest(p/'trace.npz')==r['trace_sha256']
            with np.load(p/'trace.npz') as d:
                n=int(d['alive'][:,0].sum());q=d['qpos'][:n,0].copy();v=d['qvel'][:n,0].copy();initial=d['initial_qpos'][0].copy()
            q[:,:2]-=initial[:2];initial[:2]=0;clips.append((q,v,initial))
        np.testing.assert_array_equal(clips[0][2],clips[1][2])
        args.output.mkdir(parents=True,exist_ok=False)
        cfg,train=task_registry.get_cfgs('smp',play=True);env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=1);renderer=None
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            data=mujoco.MjData(model);renderer=mujoco.Renderer(model,width=640,height=360)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',18)
            r=reports[1];titles=['冻结BC · 确定动作',f'冻结BC · 腿噪声{r["leg_std"]}／轮噪声{r["wheel_std"]}']
            movie=args.output/'comparison.mp4'
            with imageio.get_writer(movie,fps=60,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-movflags','+faststart']) as writer:
                for frame in range(1200):
                    t=frame/60;canvas=Image.new('RGB',(1280,460),'#18212b');draw=ImageDraw.Draw(canvas)
                    for i,(q,v,initial) in enumerate(clips):
                        tick=max(0,round(t/.01)-1);ended=tick>=len(q);tick=min(tick,len(q)-1)
                        data.qpos[:]=initial if frame==0 else q[tick];data.qvel[:]=0 if frame==0 or ended else v[tick]
                        camera.lookat[:]=[data.qpos[0],data.qpos[1],.2];mujoco.mj_forward(model,data)
                        renderer.update_scene(data,camera=camera,scene_option=option);canvas.paste(Image.fromarray(renderer.render()),(i*640,100))
                        draw.text((i*640+10,7),titles[i],font=font,fill='white')
                        draw.text((i*640+10,36),f't={t:.2f}s · 位移{np.linalg.norm(data.qpos[:2]):.2f}m · case0',font=font,fill='white')
                        draw.text((i*640+10,65),'已终止，之后定格' if ended else '实际记录回放 · 参数更新0',font=font,fill='#c7e4f3')
                    writer.append_data(np.asarray(canvas))
            reader=imageio.get_reader(movie);assert reader.count_frames()==1200
            for n in (0,600,1199):
                x=reader.get_data(n)
                if n==600:imageio.imwrite(args.output/'poster.png',x)
            reader.close()
            (args.output/'video.json').write_text(json.dumps(dict(frames=1200,fps=60,seconds=20,case=0,
                video_sha256=digest(movie),trace_sha256=[r['trace_sha256'] for r in reports],renderer_sha256=digest(__file__),
                scope='Actual fixed-case saved states, complete20s, no learning; nominal conditions only'),indent=2)+'\n')
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_fast_bc_screen.__doc__)
    for n in ('baseline','candidate','output'):p.add_argument('--'+n,type=Path,required=True)
    render(p.parse_args())


def render_frozen_bc_randomization():
    """Render fixed case0 in all four frozen-BC conditions from recorded states."""
    import argparse,json
    import imageio.v2 as imageio
    import mujoco,numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def render(args):
        names=('nominal_mean','nominal_sample','random_mean','random_sample')
        labels=('名义条件 · 无动作噪声','名义条件 · 动作噪声0.05',
                '训练随机化 · 无动作噪声','训练随机化 · 动作噪声0.05')
        clips=[];rows=[];hashes=[]
        for name in names:
            p=args.run/name;report=json.loads((p/'result.json').read_text());assert digest(p/'trace.npz')==report['trace_sha256']
            row=report['rows'][args.env];rows.append(row);hashes.append(report['trace_sha256'])
            with np.load(p/'trace.npz') as d:
                n=int(d['alive'][:,args.env].sum());q=d['qpos'][:n,args.env].copy();v=d['qvel'][:n,args.env].copy();initial=d['initial_qpos'][args.env].copy()
            q[:,:2]-=initial[:2];initial[:2]=0;clips.append((q,v,initial))
        for q,v,initial in clips:np.testing.assert_array_equal(initial,clips[0][2])
        assert len({(r['group_id'],r['leg_delay_s'],r['wheel_delay_s']) for r in rows})==1
        args.output.mkdir(parents=True,exist_ok=False)
        cfg,train=task_registry.get_cfgs('smp',play=True)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=1);renderer=None
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            data=mujoco.MjData(model);renderer=mujoco.Renderer(model,width=640,height=360)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',18)
            path=args.output/'comparison.mp4'
            with imageio.get_writer(path,fps=60,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-movflags','+faststart']) as writer:
                for frame in range(1200):
                    t=frame/60;canvas=Image.new('RGB',(1280,920),'#18212b');draw=ImageDraw.Draw(canvas)
                    for i,(q,v,initial) in enumerate(clips):
                        x,y=(i%2)*640,(i//2)*460;tick=max(0,round(t/.01)-1);ended=tick>=len(q);tick=min(tick,len(q)-1)
                        data.qpos[:]=initial if frame==0 else q[tick];data.qvel[:]=0 if frame==0 or ended else v[tick]
                        camera.lookat[:]=[data.qpos[0],data.qpos[1],.2]
                        mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
                        canvas.paste(Image.fromarray(renderer.render()),(x,y+100))
                        row=rows[i];status='已终止，之后画面定格' if ended else f'本回合 起立{int(row["strict_rise"])} 平衡{int(row["final_balance_v31"])} 停车{int(row["qualified"])}'
                        draw.text((x+10,y+7),labels[i],font=font,fill='white')
                        draw.text((x+10,y+36),f't={t:.2f}s · 位移{np.linalg.norm(data.qpos[:2]):.2f}m · case{args.env}',font=font,fill='white')
                        draw.text((x+10,y+65),status,font=font,fill='#ffaaaa' if ended else '#c7e4f3')
                    writer.append_data(np.asarray(canvas))
            reader=imageio.get_reader(path);assert reader.count_frames()==1200
            for n in (0,600,1199):
                pixels=reader.get_data(n)
                if n==600:imageio.imwrite(args.output/'poster.png',pixels)
            reader.close()
            (args.output/'video.json').write_text(json.dumps(dict(frames=1200,fps=60,seconds=20,environment=args.env,
                trace_sha256=hashes,video_sha256=digest(path),renderer_sha256=digest(__file__),rows=rows,
                scope='Fixed matched case, actual saved states, uncut20s; explicitly freezes after termination. No simulation or learning.'),indent=2)+'\n')
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_frozen_bc_randomization.__doc__)
    for name in ('run','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--env',type=int,default=0);render(p.parse_args())


def render_lqr_student_comparison():
    """Render matched recorded LQR/direct and live student-PD cases without resimulation."""
    import argparse
    import hashlib
    import json

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML


    from scripts.agent.shared.files import sha256 as digest

    parser = argparse.ArgumentParser(description=render_lqr_student_comparison.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--last5-closeup', action='store_true', help='Render a fixed-camera close-up of t=15..20s')
    parser.add_argument('--training-delays', action='store_true', help='Compare 2/2ms with the largest late leg RMS in the current training grid')
    parser.add_argument('--reference-run', type=Path, help='Matched 2/2ms run to compare against a separate 10ms stress run')
    parser.add_argument('--passed-stress', action='store_true', help='Select the largest late leg RMS among successful stress cases')
    parser.add_argument('--output-dir', type=Path, help='Separate directory for exported media')
    args = parser.parse_args()
    if args.passed_stress and args.reference_run is None:
        parser.error('--passed-stress requires --reference-run')
    output = args.output_dir or args.run
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.run/'pd/result.json').read_text())
    assert digest(MODEL_XML) == report['xml_sha256']
    trace_path = args.run/'pd/trace.npz'
    assert digest(trace_path) == report['trace_sha256']
    reference_report, reference_path = report, trace_path
    if args.reference_run is not None:
        assert report['stress_delay_ms'] == 10
        reference_report = json.loads((args.reference_run/'pd/result.json').read_text())
        reference_path = args.reference_run/'pd/trace.npz'
        assert digest(reference_path) == reference_report['trace_sha256']
        assert report['xml_sha256'] == reference_report['xml_sha256']
        assert report['dataset_fingerprint'] == reference_report['dataset_fingerprint']
        candidates = [row for row in report['rows'] if not args.passed_stress or
                      (row['strict_rise'] and row['final_balance_v31'] and row['full_20s'] and row['finite'])]
        bad = max(candidates, key=lambda row: row['last5s_leg_velocity_rms_rad_s'])
        good = next(row for row in reference_report['rows'] if row['leg_delay_s'] == .002
                    and row['wheel_delay_s'] == .002 and row['episode_id'] == bad['episode_id'])
    elif args.training_delays:
        assert report['training_delay_grid']
        bad = max((row for row in report['rows']
                   if (row['leg_delay_s'], row['wheel_delay_s']) != (.002, .002)),
                  key=lambda row: row['last5s_leg_velocity_rms_rad_s'])
        good = next(row for row in report['rows'] if row['leg_delay_s'] == .002
                    and row['wheel_delay_s'] == .002 and row['episode_id'] == bad['episode_id'])
    else:
        good = next(row for row in report['rows'] if row['leg_delay_s'] == .002 and row['wheel_delay_s'] == .002)
        bad = next(row for row in report['rows'] if row['leg_delay_s'] == .006 and row['wheel_delay_s'] == .010
                   and row['episode_id'] == good['episode_id'])
    manifest = json.loads(args.dataset.read_text())
    episode = next(row for row in manifest['episodes'] if row['episode_id'] == good['episode_id'])
    teacher_path = args.dataset.parent/episode['path']
    assert digest(teacher_path) == episode['sha256']
    with np.load(teacher_path) as teacher, np.load(trace_path) as pd, np.load(reference_path) as reference:
        times = teacher['time'].copy()
        np.testing.assert_allclose(times, pd['time'], atol=1e-6)
        np.testing.assert_allclose(times, reference['time'], atol=1e-6)
        poses = np.stack((teacher['qpos'], reference['qpos'][:, good['env']], pd['qpos'][:, bad['env']]), 1)
        velocities = np.stack((teacher['qvel'], reference['qvel'][:, good['env']], pd['qvel'][:, bad['env']]), 1)
        initial = np.stack((teacher['initial_qpos'], reference['initial_qpos'][good['env']], pd['initial_qpos'][bad['env']]))
        initial_velocity = np.stack((teacher['initial_qvel'], reference['initial_qvel'][good['env']], pd['initial_qvel'][bad['env']]))
        motor_dq = np.stack((teacher['motor_dq'], reference['motor_dq'][:, good['env']], pd['motor_dq'][:, bad['env']]), 1)
    np.testing.assert_allclose(initial[:, 2:], np.repeat(initial[:1, 2:], 3, axis=0), atol=1e-6)
    np.testing.assert_allclose(initial_velocity, np.repeat(initial_velocity[:1], 3, axis=0), atol=1e-6)
    origins = initial[:, :2].copy()
    poses[:, :, :2] -= origins[None]
    initial[:, :2] -= origins
    titles = ['原LQR+VMC | 1ms直接力矩'] + [
        f'闭环LQR→学生PD | 腿/轮{row["leg_delay_s"]*1000:.0f}/{row["wheel_delay_s"]*1000:.0f}ms'
        for row in (good, bad)]
    statuses = ['末段平衡通过'] + [
        '末段平衡通过' if row['final_balance_v31'] else '末段平衡未通过' for row in (good, bad)]
    cfg, train = task_registry.get_cfgs('smp', play=True)
    env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=1)
    renderer = None
    try:
        width, height, header, fps = 640, 448, 112, 60
        model = env.unwrapped.sim.mj_model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height-header)
        renderer = mujoco.Renderer(model, width=width, height=height-header)
        data, camera = mujoco.MjData(model), mujoco.MjvCamera()
        camera.lookat[:] = [(poses[:, :, 0].min()+poses[:, :, 0].max())/2, 0., .20]
        camera.distance, camera.azimuth, camera.elevation = 2.6, 100., -18.
        option = mujoco.MjvOption()
        option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 17)
        start = 15. if args.last5_closeup else 0.
        stem = 'closed-loop-last5-closeup' if args.last5_closeup else 'closed-loop-comparison'
        movie = output/f'{stem}.mp4'
        frames = round((float(times[-1])-start)*fps)
        with imageio.get_writer(movie, fps=fps, codec='libx264', quality=8,
                                macro_block_size=1, ffmpeg_params=['-movflags', '+faststart']) as writer:
            for frame in range(frames):
                t = start+frame/fps
                index = -1 if frame == 0 and start == 0. else min(len(times)-1, max(0, round(t/.01)-1))
                canvas = Image.new('RGB', (3*width, height), '#18212b')
                draw = ImageDraw.Draw(canvas)
                for case in range(3):
                    if args.last5_closeup:
                        camera.lookat[:] = poses[times > 15., case, :3].mean(0)
                        camera.lookat[2] = .20
                        camera.distance = 1.2
                    data.qpos[:] = initial[case] if index < 0 else poses[index, case]
                    data.qvel[:] = initial_velocity[case] if index < 0 else velocities[index, case]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    for x in np.arange(np.floor(poses[:, :, 0].min()*10)/10-.2, .31, .1):
                        reference = abs(x) < 1e-7
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX,
                            np.array([.0015 if reference else .0007, .36, .0005]),
                            np.array([x, 0., .0008]), np.eye(3).ravel(),
                            np.array([.9, .1, .1, 1.] if reference else [.6, .6, .6, .7]))
                        renderer.scene.ngeom += 1
                    canvas.paste(Image.fromarray(renderer.render().copy()), (case*width, header))
                    left = case*width+10
                    draw.text((left, 3), titles[case], font=font, fill='white')
                    draw.text((left, 29), f'{t:.2f}s | 原速 | {statuses[case]}', font=font,
                              fill='#a5e6aa' if statuses[case] == '末段平衡通过' else '#ffb18a')
                    if index >= 0:
                        window = motor_dq[max(0, index-49):index+1, case][:, [0, 1, 3, 4]]
                        rms = float(np.sqrt(np.square(window).mean()))
                        speed = float(np.linalg.norm(velocities[index, case, :2]))
                        draw.text((left, 55), f'速度 {speed:.4f}m/s | 近0.5秒腿速RMS {rms:.4f}rad/s', font=font, fill='#a8cfff')
                    draw.text((left, 81), '同初态 | 前0.2s零主动出力 | 固定相机 | 地面10cm刻度', font=font, fill='white')
                if frame in (0, round(.6*fps), frames-1):
                    canvas.save(output/f'{stem}-{frame:04d}.png')
                writer.append_data(np.asarray(canvas))
                if frame and frame % 150 == 0:
                    print(f'{frame}/{frames} frames', flush=True)
        with imageio.get_reader(movie) as reader:
            assert reader.count_frames() == frames
            reader.get_data(0)
            reader.get_data(frames-1)
        metadata = dict(video_sha256=digest(movie), fps=fps, frames=frames, duration_s=frames/fps,
            source_time_range_s=[start, float(times[-1])],
            teacher_source_sha256=digest(teacher_path), pd_trace_sha256=report['trace_sha256'],
            reference_trace_sha256=reference_report['trace_sha256'],
            xml_sha256=report['xml_sha256'], renderer_sha256=digest(Path(__file__)),
            episode_id=good['episode_id'], pd_envs=[good['env'], bad['env']],
            selection=('Largest last5s leg RMS among successful 10ms stress cases; same-pose 2/2ms reference'
                       if args.passed_stress else
                       'Largest last5s leg RMS in the 10ms stress grid; same-pose 2/2ms reference'
                       if args.reference_run is not None else
                       'Largest last5s leg RMS among non-2/2ms training-grid rows; same initial pose in all columns'
                       if args.training_delays else 'Original 2/2ms and 6/10ms matched comparison'),
            scope='Render actual recorded states only. Identical initial pose/velocities except XY origin; no re-simulation or optimization. Labels are episode-level results, not per-frame acceptance.')
        sidecar = 'video-closeup.json' if args.last5_closeup else 'video.json'
        (output/sidecar).write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
        print(f'Saved and decoded: {movie}', flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        env.close()
