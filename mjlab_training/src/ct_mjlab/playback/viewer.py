"""The viewer draws the same GPU states used by the fixed-window tests."""
from collections import deque
import json
import os
import threading
import time

import numpy as np
import torch

from . import flat
from .plant import sha
from .walking import WALKS


def viewer_kind(args):
    kind = args.viewer
    if kind == 'auto':
        kind = 'native' if os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY') else 'viser'
    if args.seconds is not None and (not 0 < args.seconds < float('inf')):
        raise ValueError('--seconds must be finite and positive')
    return kind


def native_window(model, data, callback, distance):
    import mujoco.viewer
    existing = set(threading.enumerate())
    handle = mujoco.viewer.launch_passive(model, data, key_callback=callback,
                                         show_left_ui=False, show_right_ui=False)
    threads = [t for t in threading.enumerate() if t not in existing and '_launch_internal' in t.name]
    with handle.lock():
        handle.cam.distance = distance
        handle.cam.azimuth = 113.
        handle.cam.elevation = -24.
        handle.opt.geomgroup[3:] = 0
    return handle, threads


def close_native(handle, threads):
    # close 只发退出请求，等待渲染线程释放 GLFW 后才让 Python 退出。
    handle.close()
    for thread in threads:
        thread.join()


def trial_limits(run, case):
    commands = [seg['command'] for seg in case['segments']]
    speed = max(abs(c[0]) for c in commands) or run.speed
    # 直行和急停没有转向段，手动接管时沿用该模型演示里的转向上限。
    yaw = (max(abs(c[1]) for c in commands)
           or max(abs(s['command'][1]) for s in run.cases[0]['segments'])
           or min(1.5, run.yaw))
    return speed, yaw, commands[0][2]


def view(run, cases, args, *, trial=False):
    kind = viewer_kind(args)
    interactive = run.task in WALKS
    if interactive:
        speed, yaw_limit, start_height = trial_limits(run, cases[0])
        height = start_height
    physics = run.physics
    model = physics.sim.mj_model
    accel = run.actual.get('vx_accel_limit')
    brake = getattr(getattr(run, 'policy', None), 'stop_decel', None)
    recording = args.output is not None and not trial
    keys = deque()
    handle = server = window = None
    sliders = None
    if kind == 'native':
        import mujoco
        from mujoco.glfw import glfw
        from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
        disable_model_sameframe_shortcuts(model)
        state = mujoco.MjData(model)

        def keypress(key):
            nonlocal window
            window = glfw.get_current_context()
            keys.append(key)

        def held(key):
            return bool(window) and glfw.get_key(window, key) == glfw.PRESS

        handle, render_threads = native_window(model, state, keypress, 1.2 if interactive else 2.1)
    elif kind == 'viser':
        import viser
        from mjlab.viewer.viser.scene import MjlabViserScene
        server = viser.ViserServer(host='127.0.0.1', port=args.viser_port, label=run.task)
        scene = MjlabViserScene(server, model, len(cases), sim_model=physics.sim.model,
                                expanded_fields=physics.sim.expanded_fields)
        scene.create_scene_gui(camera_distance=2., show_debug_viz_control=False)
        server.gui.add_markdown(f"**{run.task}** · 第 {run.iteration} 轮 · {run.actual['mass_kg']:.2f} kg · {cases[0]['id']}")
        if accel is not None:
            server.gui.add_markdown(f'前后速度指令限幅 {accel:g} m/s²')
        if brake == 'auto':
            server.gui.add_markdown('停车减速度随车身高度自动调整')
        elif brake is not None:
            server.gui.add_markdown(f'停车参考减速度 {brake:g} m/s²')
        if trial:
            server.gui.add_button('开始 / 暂停').on_click(lambda _: keys.append(ord('P')))
        if recording:
            server.gui.add_markdown('正在记录预设动作，结束后自动评分。')
        elif interactive:
            sliders = (server.gui.add_checkbox('手动接管', initial_value=trial),
                       server.gui.add_slider('速度 m/s', min=-speed, max=speed, step=.05, initial_value=0.),
                       server.gui.add_slider('转向 rad/s', min=-yaw_limit, max=yaw_limit, step=.05, initial_value=0.),
                       server.gui.add_slider('高度 m', min=min(run.heights), max=max(run.heights),
                                             step=.001, initial_value=height))
        if not recording:
            server.gui.add_button('重新开始').on_click(lambda _: keys.append(ord('D')))
        print(f'GPU viewer http://127.0.0.1:{server.get_port()}', flush=True)
    tick = elapsed = 0
    steps = flat.steps(cases, run.dt)
    limit = max(1, round(args.seconds / run.dt)) if args.seconds else (steps if kind == 'none' else None)
    if recording:
        limit = min(limit or steps, steps)
    # 等用户接管再走第一步，避免窗口打开后车已驶远或翻倒。
    paused = trial
    manual = trial and interactive
    stopped = False
    started = frame = next_tick = time.monotonic()
    measured = 'Ready'
    label = f"{run.task} / {run.iteration} / {run.actual['mass_kg']:.2f} kg"
    if accel is not None:
        label += f' / vx ramp {accel:g} m/s^2'
    if brake == 'auto':
        label += ' / AUTO BRAKE'
    elif brake is not None:
        label += f' / brake {brake:g} m/s^2'
    if trial:
        timing = run.actual['control_timing']
        label += f" / PD {timing['pd_dt']*1000:g} ms"
        if interactive:
            label += f"\nTrial   {start_height*100:g} cm    +/-{speed:g} m/s    +/-{yaw_limit:g} rad/s"
        print(f'Live trial ready: {label} / {cases[0]["id"]}', flush=True)
    try:
        with torch.inference_mode():
            while limit is None or elapsed < limit:
                if handle and not handle.is_running():
                    break
                while keys:
                    key = keys.popleft()
                    if key == ord('P'):
                        paused = not paused
                    if recording:
                        continue
                    if key in (ord('R'), ord('D')):
                        run.reset(cases)
                        manual = interactive and key == ord('R')
                        tick, stopped, paused = 0, False, False
                        if interactive:
                            height = start_height
                        if sliders:
                            sliders[0].value = False
                            sliders[1].value = sliders[2].value = 0.
                            sliders[3].value = start_height
                    if interactive and handle and key in (glfw.KEY_UP, glfw.KEY_DOWN, glfw.KEY_LEFT,
                            glfw.KEY_RIGHT, ord('X'), ord('Q'), ord('E')):
                        manual = True
                        if trial and not tick:
                            paused = False
                        height = min(max(run.heights), max(min(run.heights),
                            height + .005 * ((key == ord('E')) - (key == ord('Q')))))
                if sliders:
                    manual = sliders[0].value
                if not manual and tick >= steps:
                    run.reset(cases)
                    tick, stopped = 0, False
                commands = flat.targets(cases, tick, run.dt)
                if manual and handle:
                    vx = speed * (held(glfw.KEY_UP) - held(glfw.KEY_DOWN))
                    yaw = yaw_limit * (held(glfw.KEY_LEFT) - held(glfw.KEY_RIGHT))
                    if held(ord('X')):
                        vx = yaw = 0.
                    commands = [[vx, yaw, height]] * len(cases)
                elif manual and sliders:
                    commands = [[s.value for s in sliders[1:]]] * len(cases)
                advanced = not paused and not stopped
                if advanced:
                    done = flat.advance(run, commands)
                    tick += 1
                    elapsed += 1
                    stopped = bool(done[0])
                now = time.monotonic()
                if kind != 'none' and now >= frame:
                    if handle:
                        with handle.lock():
                            state.qpos[:] = physics.sim.data.qpos[0].cpu().numpy()
                            state.qvel[:] = physics.sim.data.qvel[0].cpu().numpy()
                            state.time = tick * run.dt
                            mujoco.mj_forward(model, state)
                            handle.cam.lookat[:] = state.qpos[:3]
                        mode = 'ENDED' if stopped else 'PAUSE' if paused else 'MANUAL' if manual else cases[0]['id']
                        hint = 'Arrows drive / steer   Q/E height   X stop\n' if interactive else ''
                        if tick:
                            target = run.delivered[0].tolist()
                            w,x,y,z = state.qpos[3:7]
                            forward = np.array([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)])
                            vx = float(forward @ state.qvel[:3])
                            h = float(state.qpos[2] - physics.scene.env_origins[0, 2])
                            measured = (f'Command   {target[0]:+.2f} m/s    {target[1]:+.2f} rad/s    {target[2]*100:.1f} cm\n'
                                        f'Actual    {vx:+.2f} m/s    {state.qvel[5]:+.2f} rad/s'
                                        + (f'    {h*100:.1f} cm' if interactive else ''))
                            if accel is not None:
                                measured = f'Request   {float(run.requested[0,0]):+.2f} m/s\n' + measured
                            if brake == 'auto':
                                measured += f'\nStop limit   {float(run.policy.brake_info[0,2]):.2f} m/s^2'
                        factor = elapsed*run.dt/max(now-started, .001)
                        hint = 'Recording   P pause' if recording else hint+'R reset   P start/pause   D demo'
                        if trial and paused and not tick:
                            measured = 'Arrow keys to drive  /  D to run demo' if interactive else 'P to start  /  D to restart'
                        handle.set_texts((None, None, f'{label}\n{hint}',
                            f'{mode}   {tick*run.dt:.2f} s   {factor:.2f}x\n{measured}'))
                        handle.sync(state_only=True)
                    else:
                        scene.update(physics.sim.data)
                    frame = now + .025
                if advanced:
                    yield done
                    if stopped and (kind == 'none' or limit is not None):
                        break
                if kind != 'none':
                    next_tick = max(next_tick + (.025 if paused or stopped else run.dt), time.monotonic())
                    time.sleep(max(0., next_tick - time.monotonic()))
    finally:
        if handle:
            close_native(handle, render_threads)
        if server:
            server.stop()
    result = dict(task=run.task, case=cases[0], assets=run.assets, actual=run.actual, seed=args.seed,
                  checkpoint_sha256=sha(args.checkpoint), policy_steps=elapsed,
                  elapsed_sim_s=elapsed*run.dt, ended=stopped, optimizer_updates=0)
    print(json.dumps(result), flush=True)


def replay(args):
    """Draw the recorded states directly. No policy call, learning or new motion."""
    import mujoco
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    from scripts.agent.motion.window_video import measurements
    from .cli import assess

    kind = viewer_kind(args)
    directory = args.recording
    protocol = json.loads((directory/'protocol.json').read_text())
    result = assess(directory, args.task or protocol['task'])
    ids = [row['sample_id'] for row in result['samples']]
    if args.list_cases:
        print('\n'.join(ids))
        return
    case = args.case or ids[0]
    if case not in ids:
        raise ValueError('Case is missing from this recording')
    with np.load(directory/'traces'/(case+'.npz'), allow_pickle=False) as data:
        trace = dict(data)
    dt = protocol['policy_dt']
    with np.load(directory/'initial.npz', allow_pickle=False) as initial:
        poses, times, values = measurements(trace, initial, dt)
    label = f"{result['task']} / {result['iterations']} / {case} / {result['actual']['mass_kg']:.2f} kg"
    if 'vx_accel_limit' in result['actual']:
        label += f" / vx ramp {result['actual']['vx_accel_limit']:g} m/s^2"
    print(f'Recorded GPU trajectory: {label} / {times[-1]:.2f} s', flush=True)
    if kind == 'none':
        return
    model = mujoco.MjModel.from_binary_path(str(directory/'model.mjb'))
    disable_model_sameframe_shortcuts(model)
    state = mujoco.MjData(model)
    state.qpos[:] = poses[0]
    keys = deque()
    handle = server = None
    distance = 1.2 if result['task'] in WALKS else 2.1
    if kind == 'native':
        from mujoco.glfw import glfw
        handle, threads = native_window(model, state, keys.append, distance)
    else:
        import viser
        from mjlab.viewer.viser.scene import MjlabViserScene
        server = viser.ViserServer(host='127.0.0.1', port=args.viser_port, label=case)
        scene = MjlabViserScene(server, model, 1)
        scene.create_scene_gui(camera_distance=distance, show_debug_viz_control=False)
        server.gui.add_markdown('**'+label+'**')
        paused_button = server.gui.add_checkbox('暂停', initial_value=False)
        slider = server.gui.add_slider('回放时间（秒）', min=0., max=float(times[-1]), step=dt, initial_value=0.)
        display = server.gui.add_markdown('原速回放')
        print(f'Replay http://127.0.0.1:{server.get_port()}', flush=True)
    paused = False
    current = 0.
    start = last = time.monotonic()
    try:
        while not handle or handle.is_running():
            now = time.monotonic()
            if args.seconds and now-start >= args.seconds:
                break
            while keys:
                key = keys.popleft()
                if key == ord('P'):
                    paused = not paused
                elif key in (ord('D'), ord('R')):
                    current = 0.
                elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
                    current = np.clip(current+(1. if key == glfw.KEY_RIGHT else -1.), 0., times[-1])
                    paused = True
            if server:
                paused = paused_button.value
                if paused:
                    current = slider.value
            if not paused:
                current = (current+now-last) % times[-1]
            last = now
            i = min(round(current/dt), len(poses)-1)
            command_index = min(i,len(trace['commands'])-1)
            cmd = trace['commands'][command_index]
            vx, yaw, h, pitch = values[i]
            state.qpos[:] = poses[i]
            state.time = times[i]
            mujoco.mj_forward(model, state)
            status = (f'{times[i]:.2f}/{times[-1]:.2f} s  /  Pitch {pitch:+.1f} deg\n'
                      f'Command  {cmd[0]:+.2f} m/s   {cmd[1]:+.2f} rad/s   {cmd[2]*100:.1f} cm\n'
                      f'Actual   {vx:+.2f} m/s   {yaw:+.2f} rad/s' +
                      (f'   {h:.1f} cm' if 'qpos_time' in trace else ''))
            if 'requested_commands' in trace:
                status += f"\nRequest   {trace['requested_commands'][command_index,0]:+.2f} m/s"
            if handle:
                with handle.lock():
                    handle.cam.lookat[:] = poses[i, :3]
                handle.set_texts((None, None, label+'\nP pause   D replay   Left/Right seek 1 s', status))
                handle.sync(state_only=True)
            else:
                scene.update_from_mjdata(state)
                if not paused:
                    slider.value = times[i]
                display.content = status.replace('\n', '  \n')
            time.sleep(max(0., .02-(time.monotonic()-now)))
    finally:
        if handle:
            close_native(handle, threads)
        if server:
            server.stop()
