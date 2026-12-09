"""Pure kinematic Viser 3D pose replay of the 45.51s WALK 6838 real handoff log (0 physics steps)."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import viser
from mjlab.viewer.viser.scene import MjlabViserScene

from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS, _SIDES, closed_chain_residual
from .id_walk6838_pace_0_prepare import NET_ORDER, OUT, write_json
from .replay_usb_pd_targets import PoseSolver

DEFAULT_DATASET = OUT / 'prepared_dataset.npz'
DEFAULT_OUTPUT = OUT / 'real_pose_replay'
DISPLAY_DT = 0.02  # 50 Hz

SEGMENTS = [
    ('全程 (0.0–45.5s)', (0.0, 45.51)),
    ('低位起步 (0.0–8.0s)', (0.0, 8.0)),
    ('低→高升腿 (7.5–12.0s)', (7.5, 12.0)),
    ('高位 10Hz 振荡 (15.0–30.0s)', (15.0, 30.0)),
    ('高→低降腿 (27.5–32.0s)', (27.5, 32.0)),
    ('低位快走 (32.0–43.5s)', (32.0, 43.5)),
    ('末尾急刹 (43.5–45.5s)', (43.5, 45.51)),
]


def solve_relaxed(solver: PoseSolver, motors: np.ndarray):
    model, data = solver.model, solver.data
    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    for name, value in zip(ACTUATED_JOINTS, motors):
        data.qpos[solver.qaddr[name]] = value
    for side, hip, knee, passive, pairs, _ in _SIDES:
        names = (knee, *passive[1:])
        ids = [solver.qaddr[n] for n in names]
        lower = np.array([model.qpos0[solver.qaddr[n]] - np.pi for n in names], dtype=np.float64)
        upper = np.array([model.qpos0[solver.qaddr[n]] + np.pi for n in names], dtype=np.float64)
        sites = [(model.site(a).id, model.site(b).id) for a, b in pairs]

        def residual(values):
            data.qpos[ids] = values
            mujoco.mj_kinematics(model, data)
            return np.concatenate([data.site_xpos[a] - data.site_xpos[b] for a, b in sites])

        result = least_squares(
            residual,
            np.clip(data.qpos[ids], lower + 1e-10, upper - 1e-10),
            bounds=(lower, upper),
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=300,
        )
        residual(result.x)
    mujoco.mj_kinematics(model, data)
    for side, parent in (('left', 'lf0'), ('right', 'rf0')):
        delta = data.body(parent).xmat.reshape(3, 3).T @ (
            data.site(side + '_gas_spring_lower').xpos - data.site(side + '_gas_spring_upper').xpos
        )
        quaternion = model.body(side + '_spring1').quat
        angle = 2 * np.arctan2(quaternion[2], quaternion[0])
        data.qpos[solver.qaddr[side + '_spring1_joint']] = np.arctan2(delta[0], delta[2]) - angle
        data.qpos[solver.qaddr[side + '_spring2_joint']] = np.hypot(delta[0], delta[2]) - model.body(side + '_spring2').pos[2]
    mujoco.mj_kinematics(model, data)
    return data.qpos.copy(), closed_chain_residual(model, data)


def prepare(dataset_path: Path, output_dir: Path, force: bool = False) -> Path:
    if output_dir.exists() and not force and (output_dir / 'poses.npz').exists():
        return output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(dataset_path) as d:
        control_s = d['control_s'].copy()
        valid = d['valid'].copy()
        current = d['current'].copy()
        velocity = d['velocity'].copy()
        pd = d['pd'].copy()
        quat = d['quat'].copy()
        gyro = d['gyro'].copy()
        hip_fb = d['hip_feedback'].copy()
        leg = d['leg'].copy()
        hip_to_wheel = d['hip_to_wheel'].copy()
        fb_at_ctrl = d['feedback_at_control'].copy()
        mod_at_ctrl = d['model_at_control'].copy()
        obs = d['obs'].copy()
        height_clamped = d['height_clamped'].copy()
        wheel_sat_l = d['wheel_sat_l'].copy()
        wheel_sat_r = d['wheel_sat_r'].copy()

    valid_idx = np.flatnonzero(valid)
    if not len(valid_idx):
        raise ValueError('No valid control rows in prepared dataset.')
    t_valid = control_s[valid_idx]
    t0, t1 = float(t_valid[0]), float(t_valid[-1])

    dt_ctrl = np.diff(control_s)
    cont = valid[1:] & valid[:-1] & (dt_ctrl > 0.0) & (dt_ctrl < 0.02)
    wheel_vel = velocity[:, 4:6]
    wheel_angle = np.vstack((
        np.zeros((1, 2), dtype=np.float64),
        np.cumsum(0.5 * (wheel_vel[1:] + wheel_vel[:-1]) * dt_ctrl[:, None] * cont[:, None], axis=0),
    ))

    display_times = np.arange(t0, t1 + 1e-9, DISPLAY_DT)
    pos_in_valid = np.clip(np.searchsorted(t_valid, display_times, side='left'), 0, len(t_valid) - 1)
    prev_pos = np.clip(pos_in_valid - 1, 0, len(t_valid) - 1)
    choose_prev = np.abs(t_valid[prev_pos] - display_times) < np.abs(t_valid[pos_in_valid] - display_times)
    sel_valid_pos = np.where(choose_prev, prev_pos, pos_in_valid)
    ctrl_indices = valid_idx[sel_valid_pos]

    solver = PoseSolver()
    knee_names = ('lf1', 'rf1')
    knee_addr = [solver.qaddr[n] for n in knee_names]
    knee_ranges = np.array([solver.model.joint(n).range for n in knee_names], dtype=np.float64)

    n_frames = len(ctrl_indices)
    nq = solver.model.nq
    qpos_yaw_locked = np.empty((n_frames, nq), dtype=np.float64)
    qpos_full_imu = np.empty((n_frames, nq), dtype=np.float64)
    loop_error_m = np.empty(n_frames, dtype=np.float64)
    rpy_deg = np.empty((n_frames, 3), dtype=np.float64)
    knee_limit_exceeded = np.zeros(n_frames, dtype=bool)
    knee_excess_deg = np.zeros(n_frames, dtype=np.float64)
    fb_indices = fb_at_ctrl[ctrl_indices]
    mod_indices = mod_at_ctrl[ctrl_indices]

    for k, (ci, fi) in enumerate(zip(ctrl_indices, fb_indices)):
        h7_motors = np.concatenate((current[ci, :4], wheel_angle[ci]))
        net_motors = h7_motors[NET_ORDER]
        qpos, err = solver.solve(net_motors)
        if err >= 1e-8:
            qpos, err = solve_relaxed(solver, net_motors)
        assert err < 1e-8, f'Closed-chain IK residual too large at frame {k} (t={display_times[k]:.3f}s): {err}'
        loop_error_m[k] = err

        knees = qpos[knee_addr]
        excess = np.maximum(knee_ranges[:, 0] - knees, knees - knee_ranges[:, 1]).clip(min=0.0)
        if np.any(excess > 1e-9):
            knee_limit_exceeded[k] = True
            knee_excess_deg[k] = float(np.degrees(excess.max()))

        q_imu = quat[fi] / np.linalg.norm(quat[fi])
        euler = Rotation.from_quat(q_imu, scalar_first=True).as_euler('xyz')
        rpy_deg[k] = np.degrees(euler)
        q_locked = Rotation.from_euler('xyz', [euler[0], euler[1], 0.0]).as_quat(scalar_first=True)

        qpos_yaw_locked[k] = solver.ground(qpos, q_locked)
        qpos_full_imu[k] = solver.ground(qpos, q_imu)

    cmd_vx_yaw_h = np.column_stack((
        obs[mod_indices, 6] / 2.0,
        obs[mod_indices, 7] / 0.25,
        obs[mod_indices, 8] / 5.0,
    ))
    wheel_sat = np.stack((wheel_sat_l[ctrl_indices], wheel_sat_r[ctrl_indices]), axis=-1)

    assert np.isfinite(qpos_yaw_locked).all() and np.isfinite(qpos_full_imu).all()
    np.savez_compressed(
        output_dir / 'poses.npz',
        time_s=control_s[ctrl_indices],
        qpos_yaw_locked=qpos_yaw_locked,
        qpos_full_imu=qpos_full_imu,
        loop_error_m=loop_error_m,
        roll_pitch_yaw_deg=rpy_deg,
        gyro=gyro[fb_indices],
        cmd_vx_yaw_h=cmd_vx_yaw_h,
        leg_m=leg[fb_indices, :, 0],
        hip_to_wheel_m=hip_to_wheel[fb_indices],
        hip_deg=np.degrees(current[ctrl_indices, :4]),
        pd_nm=pd[ctrl_indices, :4],
        hip_fb_nm=hip_fb[fb_indices],
        wheel_vel=velocity[ctrl_indices, 4:6],
        height_clamped=height_clamped[ctrl_indices],
        wheel_sat=wheel_sat,
        knee_limit_exceeded=knee_limit_exceeded,
        knee_excess_deg=knee_excess_deg,
    )
    mujoco.mj_saveModel(solver.model, str(output_dir / 'display-model.mjb'))
    exceed_idx = np.flatnonzero(knee_limit_exceeded)
    report = dict(
        source_dataset=str(dataset_path.resolve()),
        frames=int(n_frames),
        sample_rate_hz=50.0,
        dt_s=DISPLAY_DT,
        start_s=float(control_s[ctrl_indices[0]]),
        end_s=float(control_s[ctrl_indices[-1]]),
        max_loop_error_m=float(loop_error_m.max()),
        mean_loop_error_m=float(loop_error_m.mean()),
        knee_limit_exceeded_frames=int(len(exceed_idx)),
        knee_limit_exceeded_times_s=[round(float(control_s[ctrl_indices[i]]), 4) for i in exceed_idx],
        max_knee_excess_deg=float(knee_excess_deg.max()) if len(exceed_idx) else 0.0,
        physics_steps=0,
        policy_forwards=0,
        assumptions=[
            'Pure kinematic closed-chain IK from H7 measured hip angles (current_0..3) and integrated wheel velocities',
            'Frames exceeding XML nominal knee limits use relaxed kinematic display bounds only; XML on disk is unchanged',
            'Base XY fixed at origin; base Z grounded per frame so lowest wheel collision mesh touches ground (+2 mm visual clearance)',
            'Roll/Pitch/Yaw taken from H7 IMU quaternion; default view locks Yaw=0 for fixed-angle inspection, toggleable to full IMU orientation',
        ],
    )
    write_json(output_dir / 'report.json', report)
    return output_dir


def view(output_dir: Path, port: int) -> None:
    report = json.loads((output_dir / 'report.json').read_text(encoding='utf-8'))
    with np.load(output_dir / 'poses.npz') as saved:
        data_dict = {k: saved[k].copy() for k in saved.files}

    times = data_dict['time_s']
    t_min, t_max = float(times[0]), float(times[-1])
    seg_bounds = {
        label: (max(t_min, lo), min(t_max, hi))
        for label, (lo, hi) in SEGMENTS
    }

    model = mujoco.MjModel.from_binary_path(str(output_dir / 'display-model.mjb'))
    mj_data = mujoco.MjData(model)

    server = viser.ViserServer(host='127.0.0.1', port=port, label='旧车 WALK 6838 · 实机姿态回放 (45.51s)')
    scene = MjlabViserScene(server, model, 1)
    scene.camera_tracking_enabled = False
    scene.create_scene_gui(camera_distance=1.5, camera_azimuth=120., camera_elevation=18., show_debug_viz_control=False)
    server.scene.add_grid('/floor', width=8., height=8., cell_size=.1, section_size=1., plane='xy')

    @server.on_client_connect
    def connect(client):
        previous = [None]

        @client.camera.on_update
        def resize(camera):
            size = (camera.image_width, camera.image_height)
            if size == previous[0]:
                return
            previous[0] = size
            pixels = camera.image_height / (2 * np.tan(np.pi / 6))
            distance = max(1.5, .65 * pixels / max(180, camera.image_width - 330))
            shift = -165 * distance / pixels
            camera.position = (shift, distance, .75)
            camera.look_at = (shift, 0., .24)
            camera.up_direction = (0., 0., 1.)

    with server.gui.add_folder('实机姿态回放', expand_by_default=True):
        segment_dd = server.gui.add_dropdown('片段跳转', options=list(seg_bounds.keys()), initial_value=SEGMENTS[0][0])
        playing = server.gui.add_checkbox('播放', initial_value=True)
        loop_cb = server.gui.add_checkbox('片段循环', initial_value=True)
        lock_yaw = server.gui.add_checkbox('锁定航向（只看俯仰/横滚/腿长）', initial_value=True)
        speed = server.gui.add_dropdown('倍速', options=['0.1×', '0.25×', '0.5×', '1×', '2×'], initial_value='1×')
        slider = server.gui.add_slider('时间 / s', min=t_min, max=t_max, step=DISPLAY_DT, initial_value=t_min)
        restart = server.gui.add_button('回到段起点')
        status = server.gui.add_markdown('')
        server.gui.add_markdown(
            '**纯运动学闭链姿态重建（50 Hz，0 物理步）**\n\n'
            '机身 XY 固定原点、轮底贴地；默认锁定航向便于观察 `15–30s` 10 Hz 晃动及 `7.5–12s` / `27.5–32s` 变高度动作。'
        )

    position = [t_min]
    last_slider = [t_min]

    @segment_dd.on_update
    def _on_segment(_):
        lo, _ = seg_bounds[segment_dd.value]
        position[0] = lo
        slider.value = lo
        last_slider[0] = lo

    @restart.on_click
    def _on_restart(_):
        lo, _ = seg_bounds[segment_dd.value]
        position[0] = lo
        slider.value = lo
        last_slider[0] = lo

    last_t = time.monotonic()
    last_status = 0.0
    print(json.dumps(dict(
        url=f'http://127.0.0.1:{server.get_port()}',
        frames=report['frames'],
        sample_rate_hz=report['sample_rate_hz'],
        max_loop_error_m=report['max_loop_error_m'],
        knee_limit_exceeded_frames=report['knee_limit_exceeded_frames'],
        physics_steps=0,
    ), ensure_ascii=False), flush=True)

    try:
        while True:
            now = time.monotonic()
            elapsed = now - last_t
            last_t = now
            lo, hi = seg_bounds[segment_dd.value]

            if abs(slider.value - last_slider[0]) > 1e-6:
                position[0] = float(np.clip(slider.value, t_min, t_max))
            elif playing.value and server.get_clients():
                mult = float(speed.value[:-1])
                position[0] += min(elapsed, 0.1) * mult
                if position[0] > hi:
                    if loop_cb.value:
                        position[0] = lo
                    else:
                        position[0] = hi
                        playing.value = False

            idx = int(np.clip(np.searchsorted(times, position[0], side='left'), 0, len(times) - 1))
            if idx > 0 and abs(times[idx - 1] - position[0]) < abs(times[idx] - position[0]):
                idx -= 1

            qpos_arr = data_dict['qpos_yaw_locked'] if lock_yaw.value else data_dict['qpos_full_imu']
            mj_data.qpos[:] = qpos_arr[idx]
            mujoco.mj_kinematics(model, mj_data)
            scene.update_from_arrays(
                mj_data.xpos[None],
                mj_data.xmat.reshape(1, model.nbody, 3, 3),
                qpos=mj_data.qpos[None],
                qvel=mj_data.qvel[None],
                ctrl=mj_data.ctrl[None],
            )

            if now - last_status >= 0.06:
                slider.value = float(times[idx])
                last_slider[0] = slider.value
                last_status = now
                rpy = data_dict['roll_pitch_yaw_deg'][idx]
                gyr = data_dict['gyro'][idx]
                cmd = data_dict['cmd_vx_yaw_h'][idx]
                leg = data_dict['leg_m'][idx] * 1000.0
                h2w = float(data_dict['hip_to_wheel_m'][idx]) * 1000.0
                hip_d = data_dict['hip_deg'][idx]
                pd_n = data_dict['pd_nm'][idx]
                fb_n = data_dict['hip_fb_nm'][idx]
                wvel = data_dict['wheel_vel'][idx]
                wsat = data_dict['wheel_sat'][idx]
                h_tag = ' `[机高限幅 0.30m]`' if data_dict['height_clamped'][idx] else ''
                w_tags = ''.join([
                    ' `[左轮限矩]`' if wsat[0] else '',
                    ' `[右轮限矩]`' if wsat[1] else '',
                ])
                k_tag = (
                    f' `[超名义膝限位 +{data_dict["knee_excess_deg"][idx]:.2f}°]`'
                    if data_dict['knee_limit_exceeded'][idx] else ''
                )
                status.content = (
                    f'**{times[idx]:.2f} / {t_max:.2f} s**（当前段 {lo:.1f}–{hi:.1f} s）\n\n'
                    f'- **姿态 (deg)**：Roll `{rpy[0]:+.2f}` · Pitch `{rpy[1]:+.2f}` · Yaw `{rpy[2]:+.1f}`\n'
                    f'- **角速度 (rad/s)**：`gx={gyr[0]:+.2f}` · `gy={gyr[1]:+.2f}` · `gz={gyr[2]:+.2f}`\n'
                    f'- **网络命令**：`vx={cmd[0]:+.2f} m/s` · `yaw={cmd[1]:+.2f} rad/s` · `h={cmd[2]:.3f} m`{h_tag}\n'
                    f'- **腿长 (mm)**：左 `{leg[0]:.1f}` · 右 `{leg[1]:.1f}` · 髋到轮 `{h2w:.1f}`{k_tag}\n'
                    f'- **四髋角 (°)**：`{hip_d[0]:+.1f} / {hip_d[1]:+.1f} / {hip_d[2]:+.1f} / {hip_d[3]:+.1f}`\n'
                    f'- **PD 矩 (N·m)**：`{pd_n[0]:+.1f} / {pd_n[1]:+.1f} / {pd_n[2]:+.1f} / {pd_n[3]:+.1f}`\n'
                    f'- **反馈矩 (N·m)**：`{fb_n[0]:+.1f} / {fb_n[1]:+.1f} / {fb_n[2]:+.1f} / {fb_n[3]:+.1f}`\n'
                    f'- **轮速 (rad/s)**：左 `{wvel[0]:+.1f}` · 右 `{wvel[1]:+.1f}`{w_tags}\n'
                    f'- **闭链残差**：`{data_dict["loop_error_m"][idx] * 1000:.5f} mm`'
                )
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--port', type=int, default=8788)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    out = prepare(args.dataset, args.output, force=args.force)
    if not args.prepare_only:
        view(out, args.port)


if __name__ == '__main__':
    main()
