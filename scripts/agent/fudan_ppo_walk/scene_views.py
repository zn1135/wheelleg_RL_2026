"""fudan_ppo_walk / scene views. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import json
import time
from pathlib import Path


def view_default_pose():
    """Display the configured default motor angles as a static MuJoCo pose; no integration."""

    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import ResetGeometry
    from ct_mjlab.fudan_ppo_walk.contract import MOTORS, LEGS

    parser = argparse.ArgumentParser(view_default_pose.__doc__)
    parser.add_argument('--port', type=int, default=8775)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = FudanWalkCfg()
    nominal = np.zeros(6, dtype=np.float32)
    nominal[list(LEGS)] = cfg.control.nominal_leg_positions
    solver = ResetGeometry()
    pose = solver.solve(nominal)
    model = solver.model
    data = mujoco.MjData(model)
    data.qpos[:7] = (0., 0., pose['height'], 1., 0., 0., 0.)
    for name, value in pose['joint_positions'].items():
        data.qpos[solver.qaddr[name]] = value
    # 仅计算几何位置并显示，整个入口没有mj_step、策略推理或优化器更新。
    mujoco.mj_forward(model, data)
    actual = {name: float(data.qpos[solver.qaddr[name]]) for name in ('lf0', 'lf00', 'rf0', 'rf00')}
    report = dict(kind='static_configured_default_pose',default_motor_angles_rad=actual,
        configured_angles_rad=dict(zip(('lf0','lf00','rf0','rf00'),cfg.control.nominal_leg_positions)),
        height_m=pose['height'],closed_chain_residual_m=pose['closed_chain_residual_m'],
        minimum_clearance_m=pose['minimum_ground_clearance_m'],random_offsets=False,
        physics_steps=0,policy_forwards=0,optimizer_updates=0)
    (args.output/'pose.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(args.output/'pose.npz',qpos=data.qpos.copy(),qvel=data.qvel.copy())
    model.vis.global_.offwidth=960
    model.vis.global_.offheight=640
    option=mujoco.MjvOption()
    option.geomgroup[:]=[1,1,1,0,0,0]
    camera=mujoco.MjvCamera()
    camera.lookat[:]=[0.,0.,.19]
    camera.distance=1.15
    camera.elevation=-12.
    with mujoco.Renderer(model,height=640,width=960) as renderer:
        from PIL import Image
        for name,azimuth in [('side',90.),('front',0.),('perspective',125.)]:
            camera.azimuth=azimuth
            renderer.update_scene(data,camera=camera,scene_option=option)
            Image.fromarray(renderer.render()).save(args.output/(name+'.png'))
    server=viser.ViserServer(host='127.0.0.1',port=args.port,label='复旦默认角 · MuJoCo静态姿态')
    scene=MjlabViserScene(server,model,1)
    scene.create_scene_gui(camera_distance=1.25,camera_azimuth=90.,camera_elevation=15.,show_debug_viz_control=False)
    scene.update_from_arrays(data.xpos[None],data.xmat.reshape(1,model.nbody,3,3),qpos=data.qpos[None],qvel=data.qvel[None],ctrl=data.ctrl[None])
    server.scene.add_grid('/ground_reference',width=3.,height=3.,cell_size=.1,plane='xy')
    with server.gui.add_folder('当前默认角与姿态',expand_by_default=True):
        server.gui.add_markdown('**MuJoCo默认角静态姿态**\n\n可拖动旋转查看；显示基准角，未叠加随机偏置。\n\n'+
            '\n'.join(f'- **{name}**：{value:+.8f} rad（{np.degrees(value):+.2f}°）' for name,value in actual.items())+
            f'\n\n机身高度：**{pose["height"]:.4f} m**；轮底间隙约2mm。\n\n固定姿态展示，不是策略运行回放。')
    print(json.dumps(dict(url=f'http://127.0.0.1:{server.get_port()}',**report),ensure_ascii=False),flush=True)
    try:
        while True:
            time.sleep(1.)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def view_gpu_replay():
    """Interactive playback of recorded GPU states; no physics steps or policy inference."""

    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    parser = argparse.ArgumentParser(view_gpu_replay.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8780)
    parser.add_argument('--branch', default='candidate')
    args = parser.parse_args()
    traces = {}; samples = {}
    names = {'zero': '原地停车', 'forward': '前进', 'backward': '后退',
             'spin': '原地转向', 'turn': '行驶转弯', 'stop_forward': '前进后停车', 'stop_backward': '后退后停车'}
    # 新诊断直接读取单个录制目录，旧三高度目录仍按原路径读取。
    direct = (args.recording / 'protocol.json').exists()
    folders = [args.recording] if direct else [args.recording / h / args.branch for h in ('h022', 'h026', 'h030')]
    for folder in folders:
        protocol = json.loads((folder / 'protocol.json').read_text())
        for sample in protocol['samples']:
            case = sample['case']; cmd = case['segments'][0]['command']
            label = f'{cmd[2]:.2f}m | {names.get(case["category"],case["category"])} | vx={cmd[0]:+g}, yaw={cmd[1]:+g} | {sample["id"]}'
            with np.load(folder / 'traces' / (sample['id'] + '.npz')) as saved:
                traces[label] = {k: saved[k] for k in ('qpos', 'qpos_time', 'linear_body', 'linear_world', 'roll_pitch_deg')}
            samples[label] = sample
    iteration = int(args.branch.split('_')[0]) if args.branch.split('_')[0].isdigit() else 9000
    reference = protocol.get('target_pitch_deg',0.)
    title = f'{iteration}轮 · 停车参考{reference:+g}° · GPU轨迹回放'
    if direct:
        budget = args.recording.parent / 'budget.json'
        checkpoint = Path(json.loads(budget.read_text())['checkpoint']).stem if budget.exists() else '已记录模型'
        title = f'{checkpoint} · GPU轨迹回放'
        if 'pd_override' in protocol:
            pd = protocol['pd_override']
            title += f' · P={pd["leg_stiffness"]:g}, D={pd["leg_damping"]:g}'
    model = mujoco.MjModel.from_binary_path(str(folders[0] / 'fixtures/model.mjb'))
    data = mujoco.MjData(model)
    server = viser.ViserServer(host='127.0.0.1', port=args.port, label=title)
    scene = MjlabViserScene(server, model, 1)
    scene.create_scene_gui(camera_distance=1.6, camera_azimuth=110., camera_elevation=18., show_debug_viz_control=False)
    initial = next((k for k in traces if k.startswith('0.30m') and samples[k]['case']['category'] == 'zero'), next(iter(traces)))
    with server.gui.add_folder(title, expand_by_default=True):
        selector = server.gui.add_dropdown('工况', options=list(traces), initial_value=initial)
        playing = server.gui.add_checkbox('播放', initial_value=True)
        slider = server.gui.add_slider('时间 / 秒', min=0., max=15., step=.01, initial_value=0.)
        status = server.gui.add_markdown('')
        server.gui.add_markdown(f'**原始GPU轨迹，正常速度1×**\n\n可拖动旋转、滚轮缩放；可选{len(traces)}个工况。积分补偿关闭。')
    server.scene.add_grid('/world_reference', width=30., height=30., cell_size=.1, section_size=1., plane='xy')
    selected = None; position = 0.; last_slider = 0.; last = time.monotonic(); last_status = 0.
    print(json.dumps(dict(url=f'http://127.0.0.1:{server.get_port()}', trajectories=len(traces),
        checkpoint_iteration=None if direct else iteration,recording=str(args.recording),parking_reference_deg=reference,physics_steps=0,policy_forwards=0,playback='saved GPU trajectories'), ensure_ascii=False), flush=True)
    try:
        while True:
            now = time.monotonic(); elapsed = now - last; last = now
            if selector.value != selected:
                selected = selector.value; position = 0.; last_slider = 0.; slider.value = 0.
            trace = traces[selected]; sample = samples[selected]; duration = float(trace['qpos_time'][-1])
            if slider.value != last_slider:
                position = min(slider.value, duration)
            elif playing.value:
                position = (position + min(elapsed, .1)) % duration
            tick = min(round(position / .01), len(trace['qpos']) - 1)
            data.qpos[:] = trace['qpos'][tick]
            # 只按保存的姿态计算显示位置，不调用mj_step或策略网络。
            mujoco.mj_forward(model, data)
            root = data.qpos[:3].copy()
            with server.atomic():
                scene.update_from_arrays(data.xpos[None], data.xmat.reshape(1, model.nbody, 3, 3),
                    qpos=data.qpos[None], qvel=data.qvel[None], ctrl=data.ctrl[None])
                if now - last_status >= .1:
                    slider.value = round(tick * .01, 2); last_slider = slider.value
                    j = min(tick * 5, len(trace['linear_body']) - 1)
                    command = sample['case']['segments'][0]['command']
                    for segment in sample['case']['segments']:
                        if tick * .01 >= segment['start']:command = segment['command']
                    speed = np.linalg.norm(trace['linear_world'][j, :2])
                    status.content = (f'时间：**{tick*.01:.2f} / {duration:.2f}s**\n\n'
                        f'指令vx：**{command[0]:+.2f}m/s**；实际vx：**{trace["linear_body"][j,0]:+.3f}m/s**\n\n'
                        f'水平速度：**{speed:.3f}m/s**；pitch：**{trace["roll_pitch_deg"][j,1]:+.2f}°**\n\n'
                        f'世界X：**{root[0]:+.3f}m**')
                    last_status = now
            time.sleep(.02)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def view_motor_zeros():
    """Static MuJoCo motor-zero direction overlay; never integrate an unclosed zero pose."""

    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import ResetGeometry
    from ct_mjlab.fudan_ppo_walk.contract import LEGS

    p=argparse.ArgumentParser(view_motor_zeros.__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,default=8776)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    cfg=FudanWalkCfg();solver=ResetGeometry();model=solver.model
    nominal=np.zeros(6,dtype=np.float32);nominal[list(LEGS)]=cfg.control.nominal_leg_positions
    # 同时四零未求得合法闭链时，不强制拼出一幅假站姿。
    try:
        zero_pose=solver.solve(np.zeros(6,dtype=np.float32))
        zero_search=dict(passed=True,residual_m=zero_pose['closed_chain_residual_m'])
    except ValueError as error:
        zero_search=dict(passed=False,error=str(error))
    pose=solver.solve(nominal)
    data=mujoco.MjData(model);data.qpos[:7]=(0.,0.,pose['height'],1.,0.,0.,0.)
    for name,value in pose['joint_positions'].items():data.qpos[solver.qaddr[name]]=value
    mujoco.mj_forward(model,data)
    specs=[('lf0','lf1',-1,(255,150,35)),('lf00','lf01',1,(20,205,240)),
           ('rf0','rf1',-1,(255,150,35)),('rf00','rf01',1,(20,205,240))]
    arrows=[]
    for name,child,sign,color in specs:
        # 只对该关节做静态运动学计算，提取q=0时杆方向的XZ投影。
        probe=mujoco.MjData(model);probe.qpos[:]=data.qpos;probe.qpos[solver.qaddr[name]]=0.
        mujoco.mj_kinematics(model,probe)
        parent=model.body(name).id;tip=model.body(child).id
        direction=probe.xpos[tip]-probe.xpos[parent];direction[1]=0.;direction/=np.linalg.norm(direction)
        assert np.allclose(direction,[sign,0.,0.],atol=1e-7),(name,direction)
        anchor=data.xanchor[model.joint(name).id].copy();outside=anchor.copy()
        outside[1]+=.16 if name.startswith('lf') else -.16
        end=outside+direction*(.24 if sign<0 else .17)
        arrows.append(dict(name=name,axis_position=anchor.tolist(),display_origin=outside.tolist(),
            zero_direction_xz=direction.tolist(),end=end.tolist(),color=color,
            current_q_rad=float(data.qpos[solver.qaddr[name]])))
    report=dict(kind='static_motor_zero_directions',all_four_zero_search=zero_search,arrows=arrows,
        displayed_pose='legal_default_pose_with_zero_direction_overlays',physics_steps=0,policy_forwards=0,
        closed_chain_residual_m=pose['closed_chain_residual_m'],viewer_url=f'http://127.0.0.1:{args.port}')
    (args.output/'zero-directions.json').write_text(json.dumps(report,indent=2)+'\n')
    server=viser.ViserServer(host='127.0.0.1',port=args.port,label='MuJoCo · 四电机零位方向')
    server.gui.configure_theme(dark_mode=True)
    scene=MjlabViserScene(server,model,1)
    scene.create_scene_gui(camera_distance=1.35,camera_azimuth=110.,camera_elevation=15.,show_debug_viz_control=False)
    scene.update_from_arrays(data.xpos[None],data.xmat.reshape(1,model.nbody,3,3),qpos=data.qpos[None],qvel=data.qvel[None],ctrl=data.ctrl[None])
    overlay_root=scene.fixed_bodies_frame.name+'/motor_zero_reference'
    server.scene.add_grid(overlay_root+'/ground',width=3.,height=3.,cell_size=.1,plane='xy')
    groups={side:server.scene.add_frame(overlay_root+'/'+side,show_axes=False,visible=True) for side in ('lf','rf')}
    for item in arrows:
        name=item['name'];side=name[:2];start=np.array(item['display_origin']);end=np.array(item['end']);direction=np.array(item['zero_direction_xz'])
        head=end-direction*.035
        segments=np.array([[start,end],[end,head+[0.,0.,.02]],[end,head-[0.,0.,.02]]])
        base=overlay_root+'/'+side+'/'+name
        server.scene.add_line_segments(base+'/arrow',segments,colors=item['color'],thickness=.007)
        server.scene.add_line_segments(base+'/axis-guide',np.array([[item['axis_position'],start]]),colors=item['color'],thickness=.002)
        label=end+np.array([-.06 if direction[0]<0 else .01,0.,.04])
        server.scene.add_label(base+'/label',name+'  q=0  '+('-X 后方' if direction[0]<0 else '+X 前方'),position=label,font_screen_scale=.9,visible=False)
    with server.gui.add_folder('电机零位参考',expand_by_default=True):
        server.gui.add_markdown('**橙色：lf0 / rf0 主腿杆零位 → 后方 −X**\n\n**蓝色：lf00 / rf00 短摇臂零位 → 前方 +X**\n\n箭头是侧面XZ投影，外移显示并用细线连回轴心。机器人本体保留合法默认姿态。\n\n当前未找到四电机同时归零的合法闭链，不能将此图当成全零站姿；没有推进动力学或运行策略。')
        side_choice=server.gui.add_dropdown('查看侧别',options=('lf侧','rf侧','双侧'),initial_value='双侧')
        @side_choice.on_update
        def select_side(_):
            groups['lf'].visible=side_choice.value in ('lf侧','双侧')
            groups['rf'].visible=side_choice.value in ('rf侧','双侧')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    try:
        while True:time.sleep(1.)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
