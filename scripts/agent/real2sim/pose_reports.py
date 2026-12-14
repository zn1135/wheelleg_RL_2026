"""real2sim / pose reports. Run with python -m scripts.agent real2sim <action>."""
import argparse
import json
from pathlib import Path


def report_right_leg_pose():
    """Verify saved GPU right-leg traces against actual C requests and independent geometry."""
    import ctypes
    import hashlib
    import os
    import shutil
    import subprocess
    import tempfile

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.precheck_right_leg_pose import State, mirror, leg_pose

    parser = argparse.ArgumentParser(report_right_leg_pose.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    h7 = root / 'deployment/H7_RL_ros'
    algorithm = h7 / 'imcalib/Algorithm'
    with np.load(args.run / 'traces.npz') as saved:
        trace = {key: saved[key] for key in saved.files}
    assert all(np.isfinite(value).all() for value in trace.values())
    assert len(trace['time_s']) == 18501 and np.max(abs(np.diff(trace['time_s']) - .002)) < 1e-12
    model = mujoco.MjModel.from_xml_path(str(args.run / 'model.xml'))
    pose = mirror.MirrorPose(machine_config=h7 / 'imcalib/config/machine_config.c')
    mq = [model.joint(n).qposadr[0] for n in mirror.MOTORS[:4]]
    mv = [model.joint(n).dofadr[0] for n in mirror.MOTORS[:4]]
    q, v = trace['qpos'], trace['qvel']
    count = q.shape[1]
    sources = [algorithm / name for name in ('joint_capture.c', 'joint_chirp.c')]
    ffour = ctypes.c_float * 4
    states = [State() for _ in range(count)]
    previous = trace.get('initial_previous_firmware_nm', np.zeros((count, 4))).copy()
    stops = [None] * count
    request_error, target_error, integral_peak = 0., 0., 0.
    signs = (ctypes.c_int8 * 6)(*pose.sign.astype(int))
    zero = ffour(*pose.zero)
    kp, kd = ffour(60, 60, 60, 60), ffour(2, 2, 2, 2)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'verify.so'
        subprocess.run([os.environ.get('CC', 'cc'), '-std=c11', '-O2', '-shared', '-fPIC', *map(str, sources), '-lm', '-o', str(path)], check=True)
        lib = ctypes.CDLL(str(path))
        update = lib.Joint_Capture_Update
        update.argtypes = [ctypes.POINTER(State), ctypes.c_uint32, ctypes.c_uint8, *([ctypes.POINTER(ctypes.c_float)] * 3), ctypes.POINTER(ctypes.c_int8), *([ctypes.POINTER(ctypes.c_float)] * 3), ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_float)]
        guard = lib.Joint_Capture_Geometry
        guard.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_float]
        for step in range(len(q)):
            for trial in range(count):
                fw_q = q[step, trial, mq] * pose.sign[:4] + pose.zero
                output = ffour()
                valid = guard(ffour(*fw_q), .21, .25)
                ok = update(ctypes.byref(states[trial]), step * 2, valid, ffour(*fw_q), ffour(*(v[step, trial, mv] * pose.sign[:4])), ffour(*previous[trial]), signs, zero, kp, kd, .21, .25, 40., output)
                if not ok and stops[trial] is None: stops[trial] = step * .002
                previous[trial] = list(output)
                request_error = max(request_error, float(np.max(abs(previous[trial] * pose.sign[:4] - trace['torque_nm'][step, trial]))))
                target_error = max(target_error, float(np.max(abs(np.array(states[trial].target) - trace['target_q'][step, trial]))))
                integral_peak = max(integral_peak, max(abs(value) for value in states[trial].integral))
    length, angle, _ = leg_pose(q[:, :, mq] * pose.sign[:4] + pose.zero)
    data = mujoco.MjData(model)
    max_gap, length_parity, angle_parity = 0., 0., 0.
    for step in range(0, len(q), 5):
        for trial in range(count):
            data.qpos[:] = q[step, trial]
            mujoco.mj_kinematics(model, data)
            max_gap = max(max_gap, max(np.linalg.norm(data.site(a).xpos - data.site(b).xpos) for group in mirror.PIN_PAIRS for a, b in group))
            delta = data.body('base_link').xmat.reshape(3, 3).T @ (data.xanchor[model.joint('rfwheel').id] - data.xanchor[model.joint('rf0').id])
            length_parity = max(length_parity, abs(np.hypot(delta[0], delta[2]) - length[step, trial, 1]))
            angle_parity = max(angle_parity, abs(np.arctan2(delta[0], -delta[2]) - angle[step, trial, 1]))
    lerror = np.max(abs(length[-1500:, :, 1] - .19), axis=0) * 1000
    metadata=json.loads((args.run/'report.json').read_text()) if (args.run/'report.json').exists() else {}
    target_angle=np.deg2rad(metadata.get('target_right_angle_deg',30.))
    aerror = np.degrees(np.max(abs(angle[-1500:, :, 1] - target_angle), axis=0))
    peak = np.max(abs(trace['torque_nm']), axis=(0, 1))
    joint = model.joint('rf1')
    margin = float(np.minimum(q[:, :, joint.qposadr[0]] - joint.range[0], joint.range[1] - q[:, :, joint.qposadr[0]]).min())
    report = dict(passed=bool(all(stop is None for stop in stops) and request_error < 1e-5 and target_error < 1e-6 and max(lerror) < 1 and max(aerror) < .2 and max_gap < .0001 and margin > 0 and not np.any(trace['torque_nm'][:, :, :2]) and peak.max() < 40),
                  guard_stop_s=stops, last3s_right_length_max_error_mm=lerror.tolist(), last3s_right_angle_max_error_deg=aerror.tolist(),
                  final_right_length_mm=(length[-1, :, 1] * 1000).tolist(), final_right_angle_deg=np.degrees(angle[-1, :, 1]).tolist(),
                  peak_request_nm=peak.tolist(), peak_right_speed_rad_s=float(np.max(abs(v[:, :, mv[2:]]))),
                  peak_moving_phase_right_speed_rad_s=float(np.max(abs(v[2500:, :, mv[2:]]))),
                  min_right_knee_margin_rad=margin, max_pin_gap_mm=max_gap * 1000,
                  geometry_length_max_error_mm=length_parity * 1000, geometry_angle_max_error_deg=float(np.degrees(angle_parity)),
                  actual_C_request_reconstruction_max_nm=request_error, target_reconstruction_max_rad=target_error,
                  integral_peak_nm=integral_peak, local_load_factors=[.7, 1., 1.3], synthetic_prepared_length_mm=255,
                  profile=metadata.get('profile','pose'),target_right_angle_deg=float(np.degrees(target_angle)),
                  verified_saved_gpu_environment_steps=18500 * 10 * count, new_gpu_environment_steps=0,
                  hardware_commands=False, scope='Actual C necessary-condition test on synthetic255mm initial pose; not real robot proof',
                  report_recovery='Reconstruct C/guards and geometry from saved states without rerunning physics; this also recovers the -04 numpy.bool_ reporting failure.')
    report['slow_holding_torque_entry_passed'] = bool(np.max(abs(v[:, :, mv[2:]])) < .15) if np.any(trace.get('initial_previous_firmware_nm', 0)) else None
    if report['slow_holding_torque_entry_passed'] is False: report['passed'] = False
    if metadata.get('profile')=='length-only':
        command_angle=leg_pose(trace['target_q']*pose.sign[:4]+pose.zero)[1][:,:,1]
        report['max_target_angle_drift_deg']=float(np.degrees(np.max(abs(command_angle-target_angle))))
        report['max_actual_angle_deviation_deg']=np.degrees(np.max(abs(angle[:,:,1]-target_angle),axis=0)).tolist()
        report['moving_max_actual_angle_deviation_deg']=np.degrees(np.max(abs(angle[2500:12501,:,1]-target_angle),axis=0)).tolist()
        report['passed']=bool(report['passed'] and report['max_target_angle_drift_deg']<.0001)
    for source in (*sources, algorithm / 'joint_capture.h', algorithm / 'joint_chirp.h', algorithm / 'joint_pose_load.h'):
        shutil.copy2(source, args.run / source.name)
    protected = [mirror.MODEL, h7 / 'imcalib/config/machine_config.c']
    report['source_sha256'] = {str(source): hashlib.sha256(source.read_bytes()).hexdigest() for source in (*sources, *protected, algorithm / 'joint_pose_load.h')}
    (args.run / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    assert report['passed']


def report_right_pose_tracking():
    """Quantify one complete real right-leg pose transition from paired raw records."""
    import struct

    import numpy as np

    from scripts.agent.real2sim.control_leg_pose_gpu import inverse_pose, leg_pose

    parser = argparse.ArgumentParser(report_right_pose_tracking.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--steady-observation', type=Path, required=True)
    parser.add_argument('--exit-observation', type=Path, required=True)
    parser.add_argument('--user-motion-observation', help='Operator observation quoted from this trial; never inferred from telemetry')
    parser.add_argument('--motor-power-off-confirmed', action='store_true')
    args = parser.parse_args()
    audit = json.loads((args.run / 'report.json').read_text())
    assert len(audit['runs']) == 1 and audit['runs'][0]['reached_stage3']
    assert not audit['sequence_gap_count'] and not audit['crc_rejected']
    with np.load(args.run / 'paired-records.npz') as saved:
        rows = {kind: saved[f'kind{kind}'] for kind in (1, 3, 4, 5)}
    maps = {kind: {int(row[4]): row for row in values} for kind, values in rows.items()}
    ids = set.intersection(*(set(values) for values in maps.values()))
    ids = sorted(ids, key=lambda key: maps[5][key][14])
    control, state, geometry, target = [np.array([maps[kind][key] for key in ids]) for kind in (1, 3, 4, 5)]
    assert len(ids) == len(target) == len(rows[5])
    elapsed = target[:, 14].astype(np.int64)
    assert elapsed[0] == 0 and np.all(np.diff(elapsed) == 2)
    profile=int(target[0,20])&28
    assert profile in (8,16)
    assert not np.any(target[:, 5]) and np.all((target[:,20].astype(int)&31)==profile|1)
    assert np.all(control[:, 20].astype(int) & 32) and not np.any(control[:, 5])
    assert not np.any(control[:, [6, 7, 10, 11]])
    assert not np.any((target[:, 20].astype(int) >> 8) & 15)
    initial_l, initial_a, _ = leg_pose(state[:1, 6:10])
    times = elapsed / 1000
    phase = np.clip((times - 5) / 20, 0, 1)
    blend = phase ** 3 * (10 - 15 * phase + 6 * phase ** 2)
    target_l = initial_l[0, 1] + blend * (.19 - initial_l[0, 1])
    goal_angle=initial_a[0,1] if profile==16 else np.pi/6
    target_a = initial_a[0, 1] + blend * (goal_angle - initial_a[0, 1])
    expected_fw = inverse_pose(target_l, target_a)
    target_error = float(np.max(abs(expected_fw - target[:, 8:10])))
    assert target_error < 3e-6
    actual_l = geometry[:, 12]
    actual_a = np.array([struct.unpack('<f', struct.pack('<I', int(value)))[0] for value in geometry[:, 14]])
    reconstructed_l, reconstructed_a, _ = leg_pose(state[:, 6:10])
    lparity = float(np.max(abs(actual_l - reconstructed_l[:, 1])) * 1000)
    aparity = float(np.degrees(np.max(abs(actual_a - reconstructed_a[:, 1]))))
    assert lparity < .01 and aparity < .01
    moving = (elapsed >= 5000) & (elapsed <= 25000)
    settled = elapsed >= elapsed[-1] - 3000
    after_goal=times>=25.
    within_band=after_goal&(abs(actual_l-.19)<=.001)&(abs(actual_a-goal_angle)<=np.deg2rad(.2))
    band_window=1501
    band_sum=np.r_[0,np.cumsum(within_band.astype(int))]
    band_starts=np.flatnonzero(band_sum[band_window:]-band_sum[:-band_window]==band_window)
    band_start_s=float(times[band_starts[0]]) if len(band_starts) else None
    steady = json.loads(args.steady_observation.read_text())
    exit_state = json.loads(args.exit_observation.read_text())
    assert steady['joint_capture']['stage'] == 3 and steady['joint_capture']['flags'] == profile|1 and not steady['fault']
    assert exit_state['strategy'] == 2 and not exit_state['fault'] and not any(exit_state['request_nm'])
    report = dict(source_window=audit['stream_window_sha256'],target_samples=len(ids),time_range_s=[float(times[0]),float(times[-1])],
                  profile='right-length-only-v1' if profile==16 else 'right-pose-v1',target_right_angle_deg=float(np.degrees(goal_angle)),
                  initial_right_length_mm=float(initial_l[0, 1] * 1000),initial_right_angle_deg=float(np.degrees(initial_a[0, 1])),
                  target_formula_max_error_rad=target_error,geometry_length_parity_max_mm=lparity,geometry_angle_parity_max_deg=aparity,
                  moving_length_rmse_mm=float(np.sqrt(np.mean((actual_l[moving] - target_l[moving]) ** 2)) * 1000),
                  moving_angle_rmse_deg=float(np.degrees(np.sqrt(np.mean((actual_a[moving] - target_a[moving]) ** 2)))),
                  moving_length_max_error_mm=float(np.max(abs(actual_l[moving]-target_l[moving]))*1000),
                  moving_angle_max_error_deg=float(np.degrees(np.max(abs(actual_a[moving]-target_a[moving])))),
                  full_window_angle_max_error_deg=float(np.degrees(np.max(abs(actual_a-target_a)))),
                  last3s_length_max_error_mm=float(np.max(abs(actual_l[settled] - .19)) * 1000),
                  last3s_angle_max_error_deg=float(np.degrees(np.max(abs(actual_a[settled] - goal_angle)))),
                  first_3s_within_1mm_and_point2deg_s=band_start_s,
                  settling_delay_after_target_s=band_start_s-25. if band_start_s is not None else None,
                  minimum_length_after_target_mm=float(np.min(actual_l[after_goal])*1000),
                  record_end_right_length_mm=float(actual_l[-1]*1000),record_end_right_angle_deg=float(np.degrees(actual_a[-1])),
                  max_right_motor_reported_speed_rad_s=float(np.max(abs(state[:, 12:14]))),
                  peak_right_request_nm=np.max(abs(control[:, 8:10]),axis=0).tolist(),left_and_wheel_requests_zero=True,
                  faults_zero=True,no_locked_or_saturated_records=True,
                  steady_right_length_mm=steady['lengths_m'][1] * 1000,steady_right_angle_deg=float(np.degrees(steady['angles_rad'][1])),
                  steady_elapsed_s=steady['joint_capture']['elapsed_ms'] / 1000,exit_requests_zero=True,
                  user_report=args.user_motion_observation,motor_power_off_confirmed=args.motor_power_off_confirmed,
                  hardware_commands=False,new_physics_steps=0,
                  scope='Single real closed-loop setpoint trial; not independent physical spring calibration or whole-range validation')
    np.savez_compressed(args.run / 'tracking.npz',time_s=times,target_length_m=target_l,target_angle_rad=target_a,
                        actual_length_m=actual_l,actual_angle_rad=actual_a,request_firmware_nm=control[:, 6:12],
                        measured_fw_q=state[:, 6:10],target_fw_q=target[:, 6:10])
    (args.run / 'tracking-report.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    axes[0].plot(times,actual_l*1000,label='Real solved length');axes[0].plot(times,target_l*1000,'--',label='Target')
    axes[1].plot(times,np.degrees(actual_a),label='Real solved angle');axes[1].plot(times,np.degrees(target_a),'--',label='Target')
    axes[2].plot(times,control[:,8],label='Right front request');axes[2].plot(times,control[:,9],label='Right rear request')
    for ax in axes: ax.legend();ax.grid(alpha=.2)
    axes[0].set_ylabel('Leg length (mm)');axes[1].set_ylabel('Leg angle (deg)');axes[2].set_ylabel('Request (Nm)');axes[2].set_xlabel('Time from engagement (s)')
    fig.tight_layout();fig.savefig(args.run/'tracking.png',dpi=140)
    print(json.dumps(report,indent=2),flush=True)


def view_length_response_fit():
    """Saved right-leg measurement versus GPU response; no USB or control interface."""
    import time

    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    parser=argparse.ArgumentParser(view_length_response_fit.__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8780)
    args=parser.parse_args()
    proof=json.loads((args.run/'verification.json').read_text());assert proof['software_verified']
    report=json.loads((args.run/'report.json').read_text())
    with np.load(args.run/'comparison.npz') as source:a={k:source[k] for k in source.files}
    model=mujoco.MjModel.from_xml_path(str(args.run/'model.xml'))
    for i in range(model.ngeom):
        name=model.body(model.geom_bodyid[i]).name
        if name.startswith(('lf','left_')):model.geom_matid[i]=-1;model.geom_rgba[i,3]=0
        elif name=='base_link':model.geom_matid[i]=-1;model.geom_rgba[i]=[.6,.65,.72,.25]
    server=viser.ViserServer(host='127.0.0.1',port=args.port,label='右腿 · 实录与GPU仿真对照')
    scene=MjlabViserScene(server,model,2);scene.camera_tracking_enabled=False
    scene.create_scene_gui(camera_distance=2.2,camera_azimuth=270.,camera_elevation=10.,show_debug_viz_control=False)
    server.scene.add_grid('/floor',width=4.,height=4.,cell_size=.1,section_size=1.,plane='xy')
    server.gui.add_markdown('**左：实录关节角重建　右：GPU自由仿真**\n\n仅显示机器人自身右腿；机身固定。页面无USB连接，不驱动实机。')
    torque_label='同驱动器估计力矩' if report.get('torque_input_source')=='driver_estimate' else '同实录请求力矩'
    options={torque_label:1,'同目标、同控制器':2}
    mode=server.gui.add_dropdown('回放分支',options=list(options),initial_value=torque_label)
    playing=server.gui.add_checkbox('播放',initial_value=False)
    slider=server.gui.add_slider('时间 / 秒',min=0.,max=float(a['time_s'][-1]),step=.02,initial_value=0.)
    restart=server.gui.add_button('从头播放');table=server.gui.add_markdown('')
    server.gui.add_markdown('当前是这条轨迹的局部候选，**尚未消除全部响应差异**；未改固件、控制增益或训练模型。')
    @restart.on_click
    def reset(_):slider.value=0.;playing.value=True
    @server.on_client_connect
    def connect(client):
        client.camera.position=(.15,-2.3,1.05);client.camera.look_at=(.15,0.,.65);client.camera.up_direction=(0.,0.,1.)
    print(json.dumps(dict(url=f'http://127.0.0.1:{server.get_port()}/',hardware_access=False,new_physics_steps=0)),flush=True)
    last=time.monotonic()
    while True:
        now=time.monotonic()
        if playing.value and server.get_clients():
            slider.value=min(slider.max,slider.value+min(now-last,.1))
            if slider.value>=slider.max:playing.value=False
        last=now;i=min(round(slider.value/.02),len(a['time_s'])-1);branch=options[mode.value]
        positions=a['xpos'][i,[0,branch]].copy();positions[0,:,0]-=.45;positions[1,:,0]+=.45
        scene.update_from_arrays(positions,a['xmat'][i,[0,branch]],qpos=a['qpos'][i,[0,branch]],qvel=np.zeros((2,model.nv)),ctrl=np.zeros((2,model.nu)))
        length=a['length_m'][i,[0,branch]]*1000;angle=np.degrees(a['angle_rad'][i,[0,branch]]);tau=a['request_nm'][i,[0,branch]]
        m=proof['metrics'][branch-1]
        table.content='\n'.join(['| 右腿 | 实录 | 仿真 |','|---|---:|---:|',f'| 长度 mm | {length[0]:.2f} | {length[1]:.2f} |',
                                 f'| 目标长度 mm | {a["target_length_m"][i]*1000:.2f} | {a["target_length_m"][i]*1000:.2f} |',
                                 f'| 腿角 ° | {angle[0]:.2f} | {angle[1]:.2f} |',f'| 前输入 N·m | {tau[0,0]:.2f} | {tau[1,0]:.2f} |',
                                 f'| 后输入 N·m | {tau[0,1]:.2f} | {tau[1,1]:.2f} |','',f'全段长度RMSE {m["length_rmse_mm"]:.2f} mm；腿角RMSE {m["angle_rmse_deg"]:.2f}°。'])
        time.sleep(.03)
