"""Recompute the exact Walk leg-angle difference from recorded GPU poses, without simulation."""
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .remote_training import read, sha


def stance_audit(folder: Path):
    protocol = read(folder / 'protocol.json')
    course = protocol['evaluation_config']['up']
    if sha(folder / 'traces.npz') != read(folder / 'summary.json')['trace_sha256']:
        raise ValueError(f'Unexpected trace hash in {folder}')
    model = mujoco.MjModel.from_binary_path(str(folder / 'scene.mjb'))
    state = mujoco.MjData(model)
    hips = [model.joint(f'robot/{side}0').id for side in ('lf','rf')]
    wheels = [model.body(f'robot/{side}wheel').id for side in ('lf','rf')]
    base = model.body('robot/base_link').id
    with np.load(folder / 'initial.npz') as initial:
        levels, origin, geometry = initial['level'], initial['origin'], initial['geometry']
    with np.load(folder / 'traces.npz') as trace:
        fields = trace['fields'].tolist()
        positions, data, length = trace['qpos'], trace['data'], trace['length']
    axes = [fields.index(f'{side}_{axis}') for side in ('left','right') for axis in 'xyz']
    times = np.arange(len(data))
    output = {}
    for level in range(1,5):
        ids = np.flatnonzero(levels == level)
        x_l, x_r = (data[:, ids, fields.index(key)] for key in ('left_x', 'right_x'))
        valid = (times[:, None] < length[ids]) & (data[:, ids, fields.index('terrain_valid')] > 0)
        window = (valid & (np.maximum(x_l, x_r) >= -course['crossing_before_m'])
                  & (np.minimum(x_l, x_r) < 2 * geometry[ids, 3] + course['crossing_after_m']))
        t, local_idx = np.nonzero(window)
        worlds = ids[local_idx]
        if not len(t):
            output[level] = dict(samples=0, leg_split_p95_deg=None, wheel_dx_p95_mm=None)
            continue
        q = positions[t, worlds].astype(np.float64)
        wheel_xyz = data[t, worlds][:, axes].reshape(-1, 2, 3).astype(np.float64)
        wheel_xyz[:, :, :2] += origin[worlds, None, :2]
        # 两髋转轴固定在 base_link。先用 MuJoCo 实测其在机身坐标系的锚点。
        state.qpos[:] = q[0]
        mujoco.mj_kinematics(model, state)
        anchors = (state.xanchor[hips]-state.xpos[base]) @ state.xmat[base].reshape(3,3)
        inverse = Rotation.from_quat(q[:, [4, 5, 6, 3]]).inv().as_matrix()
        local = np.einsum('nij,nkj->nki', inverse, wheel_xyz-q[:, None, :3]) - anchors
        theta = np.arctan2(local[:, :, 0], -local[:, :, 2])
        split = np.degrees(abs(theta[:, 0] - theta[:, 1]))
        dx = 1000 * abs(wheel_xyz[:, 0, 0] - wheel_xyz[:, 1, 0])
        # 用分散采样的原始 qpos 单独前向运动学复核，检出左右顺序、坐标和时序偏差。
        errors = []
        for idx in np.linspace(0, len(q)-1, min(128,len(q)), dtype=int):
            state.qpos[:] = q[idx]
            mujoco.mj_kinematics(model, state)
            direct = (state.xpos[wheels] - state.xanchor[hips]) @ state.xmat[base].reshape(3,3)
            errors.append(float(abs(direct-local[idx]).max()))
        if max(errors) > .0001 or not np.isfinite(split).all() or not np.isfinite(dx).all():
            raise ValueError(f'Leg geometry check failed at level {level}, error {max(errors)} m')
        output[level] = dict(samples=len(t), episodes_in_window=len(np.unique(worlds)),
            leg_split_p95_deg=float(np.percentile(split, 95)), wheel_dx_p95_mm=float(np.percentile(dx, 95)),
            leg_split_median_deg=float(np.median(split)), wheel_dx_median_mm=float(np.median(dx)),
            kinematic_checks=len(errors), max_reconstruction_error_m=max(errors))
    return output
