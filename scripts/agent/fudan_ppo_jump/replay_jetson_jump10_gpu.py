"""Frozen Jump 5200 + WALK 6838 closed-loop GPU handoff counterfactuals."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.transform import Rotation
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from .audit_jetson_jump10 import col, groups, nearest, read_csv, save_json
from .evaluate import WALK, WALK_SHA, policies
from .probe_takeoff_work import CHECKPOINT, CHECKPOINT_SHA, sha
from .render_real_log import H7_PROJECT_CONFIGS, MODEL, MirrorPose
from .reproduce_walk_handoff import seed

TRIALS = ('08', '06', '04', '02', '09')
ARMS = ('reference', 'plus80', 'plus150', 'plus200', 'attitude_gate')
STEPS = 183
WHEEL_FORWARD_SIGN = np.array([1., -1.])
WHEEL_RADIUS_M = .0525  # H7_RL_ros machine_config.c, old-car configuration.


def odometry_seed(sensors, t0, yaw):
    # Anchor in the last supported interval, then only integrate a short IMU increment.
    time = sensors['rel_s']
    select = (time >= t0-.075) & (time <= t0-.025)
    assert select.sum() >= 5
    at = float(np.median(time[select]))
    wheels = col(sensors,'wheel_vel_rad_s_', (0,1))
    speed = float(np.median(wheels[select].mean(axis=1)) * WHEEL_RADIUS_M)
    frame = Rotation.from_euler('z',-yaw) * Rotation.from_quat(col(sensors,'quat_',(1,2,3,0)))
    acceleration = frame.apply(col(sensors,'acc_g_',(0,1,2))*[1,-1,-1])*9.81 - [0,0,9.81]
    grid = np.r_[at, time[(time>at)&(time<t0)], t0]
    delta = trapezoid(np.column_stack([np.interp(grid,time,axis) for axis in acceleration.T]),grid,axis=0)
    heading = frame[nearest(time,at)].as_euler('xyz')[2]
    v = np.r_[speed*np.array([np.cos(heading), np.sin(heading)]),0.] + delta
    return v, dict(anchor_ms=at*1000, wheel_radius_m=WHEEL_RADIUS_M, wheel_twist_assumption='rolling, no slip',
                   anchor_forward_m_s=speed, imu_delta_m_s=delta.tolist(),
                   wheel_at_jump_forward_m_s=(wheels[nearest(time,t0)]*WHEEL_RADIUS_M).tolist())


def load_cases(handover, phase15=False):
    mapping = json.loads((handover/'03_溯源与校验/试次与原始日志映射.json').read_text())
    solver = MirrorPose(MODEL, H7_PROJECT_CONFIGS['H7_ros'])
    archived = solver.model.qpos0.copy()
    trials = {}
    cases = []
    for trial_id in TRIALS:
        item = next(t for t in mapping['trials'] if t['id'] == trial_id)
        n, s, c = (read_csv(handover/item['files'][name]['file'])
                   for name in ('model', 'sensors', 'control'))
        i = nearest(n['rel_s'], 0.)
        assert n['model'][i] == 5200
        yaw = Rotation.from_quat(col(s, 'quat_', (1, 2, 3, 0)))[0].as_euler('xyz')[2]
        q, v, residual = seed(n['rel_s'][i], s, c, solver, archived, yaw)
        assert residual < 1e-7
        reference = int(round((item['end_us']-item['start_us'])/10000))
        walk_has = np.any((n['model'] == 6838) & (n['rel_s'] >= .5))
        trials[trial_id] = (n, s, c, i)
        extra = {'04':['early320'], '06':['static_seed'], '09':['imu_seed']}
        arms = (*ARMS, *[arm for arm in extra.get(trial_id,[]) if phase15 or arm=='early320'])
        for arm in arms:
            target = {'reference': reference, 'plus80': reference+8, 'plus150': reference+15,
                      'plus200': reference+20, 'attitude_gate': reference, 'early320': 32,
                      'static_seed':reference, 'imu_seed':reference}[arm]
            initial = v.copy()
            seed_method, anchor = 'legacy_imu', None
            if phase15 and trial_id=='09' and arm!='imu_seed':
                initial[:3], anchor = odometry_seed(s,n['rel_s'][i],yaw)
                seed_method = 'rolling_wheel_anchor'
            elif arm=='static_seed':
                initial[[0,2]] = 0.
                seed_method = 'zero_world_x_z'
            cases.append(dict(trial=trial_id, arm=arm, target_tick=target, actual_real_walk=bool(walk_has),
                              seed_root_position=q[:3].tolist(), seed_root_velocity=initial[:6].tolist(),
                              seed_method=seed_method, odometry_anchor=anchor,
                              loop_velocity_residual=residual, q=q, v=initial))
    return cases, trials, solver.model


def frozen_artifacts():
    # Both checkpoints must match before either policy is loaded.
    digests = {'5200': sha(CHECKPOINT), '6838': sha(WALK)}
    if digests != {'5200': CHECKPOINT_SHA, '6838': WALK_SHA}:
        raise ValueError(f'Checkpoint digest differs from handover: {digests}')
    return digests


@torch.inference_mode()
def run(handover, output, phase15=False):
    output.mkdir(exist_ok=True, parents=True)
    digests = frozen_artifacts()
    if not torch.cuda.is_available():
        raise RuntimeError('MuJoCo Warp CUDA required')
    cases, trials, source_model = load_cases(handover,phase15)
    size = len(cases)
    dev = 'cuda:0'
    walk, jump, _ = policies(CHECKPOINT, dev)
    env = JumpEnv(size, 823, dev, False, cfg=jump_config(legacy_plant=True), record_flat=True)
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=dev)

    try:
        env.reset_idx(torch.arange(size, device=dev))
        sim = env.env.sim
        assert sim.data.qpos.is_cuda
        assert str(sim.wp_data.qpos.device) == 'cuda:0'
        for j in range(1, source_model.njnt):
            assert sim.mj_model.joint('robot/'+source_model.joint(j).name).qposadr[0] == source_model.jnt_qposadr[j]
        q0, v0 = (np.stack([case.pop(key) for case in cases]) for key in ('q', 'v'))
        sim.data.qpos[:] = tensor(q0)
        sim.data.qvel[:] = tensor(v0)
        sim.data.ctrl.zero_()
        sim.forward()
        env.env.scene.update(dt=.001)
        mujoco.mj_saveModel(sim.mj_model, str(output/'gpu_model.mjb'))
        obs0 = np.stack([col(trials[c['trial']][0], 'obs_', range(25))[trials[c['trial']][3]] for c in cases])
        h0 = np.stack([col(trials[c['trial']][0], 'history_', range(125))[trials[c['trial']][3]] for c in cases])
        action0 = np.stack([col(trials[c['trial']][0], 'action_', range(6))[trials[c['trial']][3]] for c in cases])
        obs, history = tensor(obs0), tensor(h0)
        env.history.copy_(history)
        env._history_needs_fill.zero_()
        env.action.sample_velocity.copy_(sim.data.qvel[:, env.action._motor_v_adr])
        env.action.last_sample_q.copy_(sim.data.qpos[:, env.action._motor_q_adr])
        env.action._raw_actions.copy_(obs[:, 19:25])
        env.previous[:, :, 0] = obs[:, 19:25]
        env.previous_position.copy_(env.robot.data.root_link_pos_w)
        commands = {}
        for key, (n, s, c, i) in trials.items():
            ticks = np.arange(STEPS)*.01
            ix = np.array([nearest(n['rel_s'], tick) for tick in ticks])
            vx = n['obs_6'][ix]/np.where(n['model'][ix] == 5200, 3., 2.)
            yaw = n['obs_7'][ix]/.25
            walk_z = np.clip(np.interp(ticks, s['rel_s'], s['cmd_leg_m']) + .03648, .22, .30)
            observed_walk = n['model'][ix] == 6838
            walk_z[observed_walk] = n['obs_8'][ix[observed_walk]]/5
            if key == '09':
                # H7 command becomes disabled after cold restart. Keep the last RL command.
                walk_z[ticks > n['rel_s'][ix[-1]]] = walk_z[np.flatnonzero(ticks <= n['rel_s'][ix[-1]])[-1]]
            commands[key] = np.column_stack((vx, yaw, walk_z))
        cmd = np.stack([commands[c['trial']] for c in cases], axis=1)
        angle = np.deg2rad(-2.)
        frame = env.trace_frame
        fine = []
        lagged = []
        def capture():
            trace = frame()
            q, v = sim.data.qpos, sim.data.qvel
            delta = sim.data.xpos[:, env.wheel_ids] - sim.data.xanchor[:, env.hip_ids]
            quat = q[:, None, 3:7].expand(-1, 2, -1)
            local = quat_apply_inverse(quat.reshape(-1, 4), delta.reshape(-1, 3)).reshape(size, 2, 3)
            length = local[:, :, (0, 2)].norm(dim=-1)
            wheels = v[:, env.action._motor_v_adr[env.action._wheel_action_ids]]
            fine.append(torch.cat((trace[:, 6:11], length, wheels, q[:, 3:7], v[:, 3:6]), dim=1))
            if len(env.substeps) == 6:
                w, x, y, z = q[:, 3:7].unbind(-1)
                gravity = torch.stack((2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1), dim=1)
                offset = q[:, env.action._motor_q_adr]-env.action.nominal_positions
                lagged.append(torch.cat((v[:, 3:6]*.25, gravity, offset[:, env.action._leg_action_ids],
                                          v[:, env.action._motor_v_adr]*.05), dim=1))
            return trace
        env.trace_frame = capture
        target = np.array([c['target_tick'] for c in cases])
        gated = np.array([c['arm'] == 'attitude_gate' for c in cases])
        switch_tick, done_tick = np.full(size, -1), np.full(size, -1)
        quiet_count = np.zeros(size, dtype=int)
        saw_air = np.zeros(size, bool)
        no_support_ms = np.zeros(size, dtype=int)
        supported = np.zeros(size, bool)
        q_series, actions, errors, actor_input = [], [], [], []
        for tick in range(STEPS):
            q = sim.data.qpos.cpu().numpy()
            q_series.append(q.copy())
            roll, pitch, _ = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler('xyz').T
            omega = sim.data.qvel[:, 3:6].cpu().numpy()
            rate = omega[:, 1]*np.cos(roll)-omega[:, 2]*np.sin(roll)
            quiet = ((tick >= target) & saw_air & supported & (abs(pitch) < np.deg2rad(10))
                     & (abs(roll) < np.deg2rad(10)) & (abs(rate) < .5))
            quiet_count = np.where(quiet, quiet_count+1, 0)
            request = (tick >= target) & (~gated | ((quiet_count >= 3) & (tick < 140)))
            switch_tick[(switch_tick < 0) & request] = tick
            switching = torch.as_tensor(switch_tick >= 0, device=dev)
            env.commands[:] = tensor(cmd[tick])
            env.commands[:, 2] = torch.where(switching, env.commands[:, 2], .22)
            jo = obs.clone()
            jo[:, 6:8] = env.commands[:, :2]*tensor([3., .25])
            jo[:, 8] = 1.1
            jh = history.reshape(size, 5, 25).clone()
            jh[:, -1, 6:9] = jo[:, 6:9]
            if phase15:
                actor_input.append(torch.cat((jo[:,None,:],jh),dim=1).cpu().numpy())
            wo = jo.clone()
            wo[:, 6] *= 2/3
            wo[:, 8] = tensor(cmd[tick, :, 2])*5
            wh = jh.clone()
            wh[:, :, 6] *= 2/3
            wh[:, -1, 8] = wo[:, 8]
            wa, _ = walk.act_inference(wo, wh.flatten(1))
            ja, _ = jump.act_inference(jo, jh.flatten(1))
            action = torch.where(switching[:, None], wa, ja)
            if tick == 0:
                errors = abs(action.cpu().numpy()-action0).max(axis=1).tolist()
                assert max(errors) < 1e-4, errors
            actions.append(action.cpu().numpy().copy())
            env.substeps.clear()
            obs, _, _, done, _, _ = env.step(action, auto_reset=False, resample=False)
            assert len(env.substeps) == 10 and not sim.wp_data.overflow.numpy().any()
            done_tick[(done_tick < 0) & done.cpu().numpy()] = tick+1
            support = (torch.stack(env.substeps)[:, :, 8:10] > .5).cpu().numpy()
            for signal in support.any(axis=2):
                no_support_ms = np.where(signal, 0, no_support_ms+1)
                saw_air |= no_support_ms >= 20
            supported = support.all(axis=(0, 2))
            assert len(lagged) == 1
            sensor = lagged.pop()
            obs[:, :6], obs[:, 9:19] = sensor[:, :6], sensor[:, 6:]
            gx, gz = obs[:, 3].clone(), obs[:, 5].clone()
            obs[:, 3] = np.cos(angle)*gx+np.sin(angle)*gz
            obs[:, 5] = np.cos(angle)*gz-np.sin(angle)*gx
            # Store the applied-policy history in Jump units; WALK converts speed on input.
            obs[:, 6:8] = tensor(cmd[tick, :, :2])*tensor([3., .25])
            obs[:, 8] = env.commands[:, 2]*5
            history = torch.cat((history[:, 25:], obs), dim=1)
        fine = torch.stack(fine).cpu().numpy()
        q_series = np.array(q_series)
        if not np.isfinite(fine).all():
            raise RuntimeError('Nonfinite GPU trajectory')
        extra_trace = {'jump_actor_input':np.asarray(actor_input)} if phase15 else {}
        np.savez_compressed(output/'gpu_trajectories.npz', initial_q=q0, initial_v=v0,
                            q=q_series, fine=fine, switch_tick=switch_tick, done_tick=done_tick,
                            command=cmd, action=np.array(actions), initial_obs=obs0, initial_history=h0,
                            **extra_trace)
        summary = dict(backend='MuJoCo Warp CUDA', device=torch.cuda.get_device_name(0),
                       checkpoint_sha256=digests, optimizer_updates=0, initial_action_max_abs_error=max(errors),
                       physics_ms=1, pd_ms=5, policy_ms=10, sensor_age_ms=3, batch_size=size,
                       seed_injected_once=True, cases=cases)
        save_json(output/'gpu_capture.json', summary)
        print(f'Completed {size} GPU paths, {STEPS} policy steps each, initial action error {max(errors):.3g}', flush=True)
    finally:
        env.close()


def measure_gpu(data, index, case, real):
    fine = data['fine'][:, index]
    wall = np.arange(1,len(fine)+1)
    switch = int(data['switch_tick'][index])*10
    done = int(data['done_tick'][index])*10
    wheel = fine[:,2:4] > .5
    body = fine[:,4] > .1
    rotations = Rotation.from_quat(fine[:,[10,11,12,9]])
    roll, pitch, _ = rotations.as_euler('xyz',degrees=True).T
    air_runs = [g for g in groups(~wheel.any(axis=1)) if len(g)>=20
                and np.max(fine[g,:2].min(axis=1))>.001]
    a = int(air_runs[0][0]) if air_runs else None
    touch = int(air_runs[0][-1])+1 if a is not None else None
    def first(signal):
        i = np.flatnonzero(signal)
        return int(wall[i[0]]) if len(i) else None

    def peak(selection):
        if not (selection.any() and selection.sum() >= 500):
            return None
        p, r = pitch[selection], roll[selection]
        return dict(pitch_abs_deg=abs(p).max(), pitch_signed_deg=p[np.argmax(abs(p))],
                    roll_abs_deg=abs(r).max(), roll_signed_deg=r[np.argmax(abs(r))],
                    nonwheel_contact_ms=int(body[selection].sum()), n_ms=int(selection.sum()))

    touch_index = touch if touch is not None and touch < len(fine) else None
    switch_index = max(0, switch-1) if switch >= 0 else None
    real_t = real.get('real_walk_ms')
    reference_tick = int(round(real['end_ms']/10))*10
    reference_window = peak((wall>reference_tick)&(wall<=reference_tick+500))
    forward_wheels = fine[:,7:9]*WHEEL_FORWARD_SIGN
    return dict(trial=case['trial'], arm=case['arm'], target_ms=case['target_tick']*10,
        seed_method=case.get('seed_method'), seed_root_velocity=case.get('seed_root_velocity'),
        real_walk_observed=case['actual_real_walk'], switch_ms=switch if switch >= 0 else None,
        no_gate_handoff_by_1400=switch<0, done_ms=done if done>=0 else None,
        first_wheel_unloaded_ms=int(wall[a]) if a is not None else None,
        first_wheel_touch_ms=int(wall[touch_index]) if touch_index is not None else None,
        first_nonwheel_touch_ms=first(body), full_record_nonwheel_ms=int(body.sum()),
        body_contact_before_first_wheel_touch=int(body[:touch_index].sum()) if touch_index is not None else None,
        touch_delay_vs_inferred_real_ms=float(wall[touch_index]-real['contact_reference_ms']) if touch_index is not None else None,
        little_or_no_wheel_load_at_switch=not bool(wheel[switch_index].any()) if switch_index is not None else None,
        nonwheel_contact_first_500ms_from_touch=int(body[touch_index:touch_index+500].sum())
            if touch_index is not None and touch_index+500<=len(body) else None,
        max_abs_wheel_air_rad_s=abs(fine[a:touch,7:9]).max(axis=0).tolist() if a is not None else None,
        forward_wheel_air_min_rad_s=forward_wheels[a:touch].min(axis=0).tolist() if a is not None else None,
        forward_wheel_air_max_rad_s=forward_wheels[a:touch].max(axis=0).tolist() if a is not None else None,
        wheel_touch_leg_m=fine[touch_index,5:7].tolist() if touch_index is not None else None,
        minimum_leg_first_180ms_m=fine[touch_index:touch_index+180,5:7].min(axis=0).tolist()
            if touch_index is not None else None,
        switch_state=None if switch_index is None else dict(pitch_deg=pitch[switch_index],roll_deg=roll[switch_index],
            gyro_y_rad_s=fine[switch_index,14],leg_m=fine[switch_index,5:7].tolist(),
            wheel_rad_s=fine[switch_index,7:9].tolist(),
            forward_wheel_rad_s=forward_wheels[switch_index].tolist(),wheel_bottom_m=fine[switch_index,:2].tolist()),
        post_switch_500ms=peak((wall>switch)&(wall<=switch+500)) if switch>=0 else None,
        common_reference_500ms=reference_window,
        common_320_to_820ms=peak((wall>320)&(wall<=820)) if case['trial']=='04' else None,
        real_reference_walk_ms=real_t, real=real)


def make_plots(output, handover, capture, data, real):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mapping = json.loads((handover/'03_溯源与校验/试次与原始日志映射.json').read_text())
    fig, axes = plt.subplots(5,3,figsize=(14,13),constrained_layout=True,sharex=True)
    width = np.arange(1,len(data['fine'])+1)
    colors = {'reference':'#155f78','plus80':'#7f5a99','plus150':'#b66047',
              'plus200':'#755843','attitude_gate':'#278646','early320':'#ca2641',
              'static_seed':'#4679de','imu_seed':'#e89c1b'}
    for index, ident in enumerate(TRIALS):
        ix = [i for i,c in enumerate(capture['cases']) if c['trial'] == ident]
        ri = next(t for t in mapping['trials'] if t['id']==ident)
        sensors = read_csv(handover/ri['files']['sensors']['file'])
        t = (sensors['board_us']-ri['start_us'])/1e3
        if ident=='09':
            available = t <= real[ident]['end_ms']
            t = t[available]
        else:
            available = np.ones(len(t), dtype=bool)
        reference = data['fine'][:,ix[0]]
        axes[index,0].plot(t,sensors['wheel_vel_rad_s_0'][available],'k-',lw=1,label='Real left')
        axes[index,0].plot(t,sensors['wheel_vel_rad_s_1'][available],'k--',lw=1,label='Real right')
        fw = reference[:,7:9]*WHEEL_FORWARD_SIGN
        axes[index,0].plot(width,fw[:,0],color=colors['reference'],lw=1,label='GPU left')
        axes[index,0].plot(width,fw[:,1],'--',color=colors['reference'],lw=1,label='GPU right')
        axes[index,1].plot(t,sensors['left_leg_0'][available],'k-',lw=1,label='Real left')
        axes[index,1].plot(t,sensors['right_leg_0'][available],'k--',lw=1,label='Real right')
        axes[index,1].plot(width,reference[:,5],color=colors['reference'],lw=1,label='GPU left')
        axes[index,1].plot(width,reference[:,6],'--',color=colors['reference'],lw=1,label='GPU right')
        real_quat = col(sensors,'quat_',(1,2,3,0))[available]
        real_pitch = Rotation.from_quat(real_quat).as_euler('xyz',degrees=True)[:,1]
        axes[index,2].plot(t,real_pitch,'k',lw=1.5,label='Real')
        for i in ix:
            case = capture['cases'][i]['arm']
            fine = data['fine'][:,i]
            angles = Rotation.from_quat(fine[:,[10,11,12,9]]).as_euler('xyz',degrees=True)
            axes[index,2].plot(width,angles[:,1],color=colors[case],lw=.95,
                               label=case if case!='early320' else 'Early 320 ms')
            sw = data['switch_tick'][i]*10
            if case in ('reference','early320') and sw>=0:
                axes[index,2].axvline(sw,ls=':',color=colors[case],lw=1)
        for ax in axes[index]:
            ax.axvspan(*real[ident]['first_contact_bracket_ms'],alpha=.2,color='#dfad4f')
            ax.set_xlim(0,1500)
        axes[index,0].set_ylabel(f'Trial {ident}')
    for ax, title in zip(axes[0],('Wheel speed (rad/s, forward positive)','Leg length (m)','Pitch (deg)')):
        ax.set_title(title)
    axes[0,0].legend(loc='upper right',fontsize=7,ncol=2)
    axes[0,2].legend(loc='lower right',fontsize=7,ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel('ms from first Jump action (orange: real contact estimate)')
    fig.savefig(output/'gpu_sim2real_comparison.png',dpi=155)
    plt.close(fig)


def render_comparison(output, capture, data, trial, arms, name, end_tick):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from .render_real_log import reference_ground

    cases = [next(i for i,c in enumerate(capture['cases']) if c['trial']==trial and c['arm']==arm) for arm in arms]
    model = mujoco.MjModel.from_binary_path(str(output/'gpu_model.mjb'))
    state = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 105., -11., 1.65
    path = output/name
    count = 0
    with mujoco.Renderer(model,height=280,width=445) as renderer, imageio.get_writer(
            str(path),fps=25,codec='libx264',macro_block_size=None,
            ffmpeg_params=['-movflags','+faststart']) as writer:
        for tick in range(end_tick):
            canvas = Image.new('RGB',(446*len(cases),280),(20,28,31))
            for column, (arm,i) in enumerate(zip(arms,cases)):
                state.qpos[:] = data['q'][tick,i]
                mujoco.mj_forward(model,state)
                camera.lookat[:] = state.qpos[:3]+np.array([.10,0.,0.])
                renderer.update_scene(state,camera=camera)
                reference_ground(renderer.scene,False)
                tile = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(tile)
                switch = data['switch_tick'][i]
                if switch>=0 and tick>=switch:
                    mode, color = 'WALK 6838', '#77efc6'
                elif tick>=140 and switch<0:
                    mode, color = 'gate timeout | diagnostic tail', '#f99e86'
                else:
                    mode, color = 'JUMP 5200', '#e8c983'
                draw.rectangle((0,0,445,30),fill=(22,28,32))
                draw.text((9,9),f'{trial} | {arm} | {tick*10} ms',fill='white')
                draw.text((246,9),mode,fill=color)
                canvas.paste(tile,(446*column,0))
            writer.append_data(np.asarray(canvas))
            count += 1
    with imageio.get_reader(path) as reader:
        metadata = reader.get_meta_data()
        decoded = sum(1 for _ in reader)
    if decoded != count or metadata['fps'] != 25:
        raise ValueError(f'Incomplete MP4 {name}: {decoded} / {count}')
    return dict(file=name,expected_frames=count,decoded_frames=decoded,fps=25,playback_rate=.25,
                resolution=list(metadata['size']))


def summarize(handover,output,audit=None):
    capture = json.loads((output/'gpu_capture.json').read_text())
    analysis = json.loads(((audit or output)/'analysis_summary.json').read_text())
    real = {item['id']:item for item in analysis['trials']}
    with np.load(output/'gpu_trajectories.npz') as raw:
        # numpy does not cache repeated reads from a compressed archive.
        data = dict(raw)
    rows = [measure_gpu(data,i,c,real[c['trial']]) for i,c in enumerate(capture['cases'])]
    make_plots(audit or output,handover,capture,data,real)
    if any(case.get('seed_method')=='rolling_wheel_anchor' for case in capture['cases']):
        boot = ('Trial 09 uses supported wheel odometry plus a short IMU increment, with a legacy IMU-only arm. '
                'Trial 06 has a zero vx/vz arm.')
    else:
        boot = 'Reconstructed stance at first Jump tick. Initial root velocity comes from IMU integration.'
    videos = [] if audit else [
        render_comparison(output,capture,data,'04',('reference','early320'),'gpu_04_early_switch.mp4',140),
        render_comparison(output,capture,data,'08',('reference','plus80','plus200'),'gpu_08_handoff.mp4',152),
        render_comparison(output,capture,data,'06',('reference','plus80','attitude_gate'),'gpu_06_handoff.mp4',155),
    ]
    summary = dict(capture, results=rows, videos=videos,
        protocol=dict(switch_clock='actual first recorded WALK for 02/04/06/08, hypothetical near observed exit for 09',
            gate='After reference time and verified prior 20-ms wheel unloading: three consecutive policy ticks '
                 'each with dual-wheel support throughout the prior 10 ms, absolute pitch and roll <10 deg, '
                 'absolute kinematic pitch rate <0.5 rad/s. No forced switch at 1.4 s.',
            gate_tail='After a gate miss the frozen Jump policy continues only to expose the simulated failure; '
                      'this tail is not H7 fault-actuation emulation.',
            nonwheel='Force norm >0.1 N on recorded nonwheel ground contact bodies at 1 ms; no equivalent real sensor.',
            contact='First wheel return after >=20 ms with neither wheel supported and >1 mm minimum wheel clearance '
                    'during that interval. Non-wheel contact can coexist, especially trial 09.',
            boot=boot,
            wheel_coordinates='Plot and forward_* fields: real H7 feedback as logged; GPU joint signs [+1,-1]. '
                              'Raw fine channels and switch_state.wheel_rad_s remain in model coordinates.',
            comparison='Frozen policies drive the simulation from initial logged inputs; measured joint/IMU values '
                       'subsequently used for comparison only. Physical speed/yaw commands follow logged model slots.'))
    save_json(output/'gpu_replay_summary.json',summary)
    print([(v['file'],v['decoded_frames']) for v in videos],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('handover', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--phase15',action='store_true')
    parser.add_argument('--audit-dir',type=Path,help='Write the comparison plot to this audit directory without regenerating videos.')
    args = parser.parse_args()
    if args.summarize:
        summarize(args.handover,args.output,args.audit_dir)
    else:
        run(args.handover,args.output,args.phase15)
