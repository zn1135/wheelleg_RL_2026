"""MuJoCo Warp closed-loop replay of frozen WALK 6838 time windows."""
import json
import time
from functools import lru_cache
from unittest.mock import patch

import mujoco
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import mesh_vertices
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import mechanical_spec, record
from ct_mjlab.envs.chuanliantui.gas_spring import (
    SPRING_DAMPING, SPRING_FORCE_LIMIT, SPRING_FORCE_MAX_REFERENCE,
    SPRING_INITIAL_COMPRESSION, SPRING_REFERENCE_STROKE,
)
from ct_mjlab.envs.chuanliantui.model import MODEL_XML, closed_chain_residual
from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    ALPHA, CENTER, H7_ORDER, LIMIT, NET_ORDER, ORIGIN_US, audit_frozen,
    load_frozen, load_prepared, nearest, parser, pd_torque, previous, sha, write_json,
)
from scripts.agent.real2sim.id_walk6838_pace_1_precheck import (
    FIT, HOLDOUT, STRESS, SPRINGS, WHEELS, Geometry, band_response,
)

PD_PERIOD = .005
ACTION_TRANSPORT_S = .004
PAST = 6
PASSIVE_FIELDS = ('dof_armature', 'dof_damping', 'dof_frictionloss')
CHANGED = (*PASSIVE_FIELDS, 'dof_invweight0', 'body_mass', 'body_inertia', 'body_iquat',
           'body_ipos', 'body_subtreemass', 'body_invweight0', 'actuator_acc0', 'actuator_biasprm')
BANDS = [(.5, 3), (3, 8), (8, 14), (14, 35)]
PARAMETERS_P1 = ('armature_kg_m2', 'damping_Nm_s_rad', 'frictionloss_Nm', 'bias_rad')
PARAMETERS_P2 = ('spring_bias_N', 'spring_stiffness_scale', 'spring_damping_scale',
                 'body_mass_scale', 'body_com_x_m', 'body_com_z_m', 'body_Ixx_scale')
P2_DEFAULT = [0., 1., 1., 1., 0., 0., 1.]
TRACE = {
    'hip': slice(0, 4), 'velocity': slice(4, 10), 'target': slice(10, 16),
    'pd': slice(16, 22), 'applied': slice(22, 28), 'leg': slice(28, 30),
    'hip_to_wheel': slice(30, 31), 'roll_pitch': slice(31, 33), 'gyro': slice(33, 36),
    'gyro_filtered_x': slice(36, 37), 'height': slice(37, 38), 'closure': slice(38, 39),
    'knee': slice(39, 40),
}


@wp.kernel
def write_controls(q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
                   ctrl: wp.array2d(dtype=float), forces: wp.array3d(dtype=float),
                   spring: wp.array2d(dtype=float), motors: wp.array(dtype=int),
                   sq: wp.array(dtype=int), sv: wp.array(dtype=int), springs: wp.array(dtype=int),
                   phase: int, initial_compression: float, nominal_k: float, nominal_d: float, limit: float):
    world = wp.tid()
    for i in range(6):
        ctrl[world, motors[i]] = forces[phase, world, i]
    for i in range(2):
        compression = wp.max(0., initial_compression - q[world, sq[i]])
        elastic = wp.clamp(nominal_k * spring[world, 1] * compression, 0., limit)
        effort = elastic + spring[world, 0] - nominal_d * spring[world, 2] * v[world, sv[i]]
        ctrl[world, springs[i]] = wp.clamp(effort, 0., limit)


@wp.kernel
def check_state(q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), site: wp.array2d(dtype=wp.vec3),
                pins_a: wp.array(dtype=int), pins_b: wp.array(dtype=int),
                knee: wp.array(dtype=int), knee_range: wp.array2d(dtype=float),
                overflow: wp.array(dtype=int), worst_gap: wp.array(dtype=float),
                worst_knee: wp.array(dtype=float), status: wp.array(dtype=int)):
    world = wp.tid()
    gap = worst_gap[world]
    for i in range(6):
        gap = wp.max(gap, wp.length(site[world, pins_a[i]] - site[world, pins_b[i]]))
    worst_gap[world] = gap
    for i in range(2):
        angle = q[world, knee[i]]
        bound = wp.max(knee_range[i, 0]-angle, angle-knee_range[i, 1])
        worst_knee[world] = wp.max(worst_knee[world], bound)
    if overflow[world] != 0:
        status[world] = status[world] | 1
    for i in range(q.shape[1]):
        if not wp.isfinite(q[world, i]):
            status[world] = status[world] | 2
    for i in range(v.shape[1]):
        if not wp.isfinite(v[world, i]):
            status[world] = status[world] | 2


def window_split():
    return [dict(id=f'{part}{i+1}', part=part, start_s=lo, stop_s=hi)
            for part, windows in [('fit', FIT), ('holdout', HOLDOUT), ('stress', STRESS)]
            for i, (lo, hi) in enumerate(windows)]


def make_model(dt):
    spec = mechanical_spec()
    spec.worldbody.add_geom(name='terrain', type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=(0., 0., .1), contype=1, conaffinity=1,
                            friction=(.8, .005, .0001))
    model = spec.compile()
    model.geom_friction[:, 0] = .8
    model.opt.timestep = dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.iterations = 100
    model.opt.ls_iterations = 20
    model.opt.tolerance = 1e-10
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def addresses(model, names, field):
    return [int(getattr(model.joint(name), field)[0]) for name in names]


def nominal_parameters(model):
    hip = addresses(model, H7_ORDER[:4], 'dofadr')
    return dict(zip(PARAMETERS_P1, [*(getattr(model, k)[hip].tolist() for k in PASSIVE_FIELDS), [0.] * 4]),
                delay_mode='none', delay_ms=0., extra=dict(zip(PARAMETERS_P2, P2_DEFAULT, strict=True)))


class Windows:
    def __init__(self, out, windows):
        self.raw = load_prepared(out)
        self.geometry = Geometry()
        self.windows = windows
        self.assemble()

    def assemble(self):
        d = self.raw
        c, m = d['control_us'], d['model_us']
        self.first = [int(np.searchsorted(c, ORIGIN_US + round(w['start_s'] * 1e6))) for w in self.windows]
        self.t0 = c[self.first]
        self.length = np.asarray([len(np.arange(t, ORIGIN_US + round(w['stop_s'] * 1e6), 5000))
                                  for t, w in zip(self.t0, self.windows)])
        self.count = int(self.length.max())
        ticks = self.t0[None, :] + np.arange(-PAST, self.count)[:, None] * 5000
        idx = nearest(c, ticks)
        self.time_s = (ticks[PAST:] - ORIGIN_US) * 1e-6
        self.valid = np.arange(self.count)[:, None] < self.length
        assert abs(c[idx[PAST:]][self.valid] - ticks[PAST:][self.valid]).max() <= 100
        assert d['valid'][idx[PAST:]][self.valid].all()
        source_row = np.minimum(np.arange(self.count)[:, None], self.length[None, :] - 1)
        ctrl = idx[PAST:][source_row, np.arange(len(self.windows))]
        self.targets = np.concatenate((d['target'][idx[:PAST]], d['target'][ctrl]))
        self.prior_pd = d['pd'][idx[:PAST]]
        mi = previous(m, ticks[PAST:] + 1000).clip(min=0)
        self.commands = d['obs'][mi[source_row, np.arange(len(self.windows))], 6:9]
        expected_request = self.t0 + 1000
        first_tick_policy = abs(m[nearest(m, expected_request)] - expected_request) < 500
        self.policy_phase = (~first_tick_policy).astype(np.int64)
        phase_delta = expected_request + self.policy_phase * 5000
        assert abs(m[nearest(m, phase_delta)] - phase_delta).max() < 500
        seeds = previous(m, self.t0)
        self.history = d['history'][seeds].reshape(-1, 5, 25)
        self.last_action = d['action'][seeds]
        fb = d['feedback_at_control'][ctrl]
        q = d['quat'][fb]
        roll_pitch = Rotation.from_quat(q.reshape(-1, 4), scalar_first=True).as_euler('xyz')
        roll_pitch = roll_pitch[:, :2].reshape(self.count, -1, 2)
        self.real = dict(hip=d['current'][ctrl, :4], velocity=d['velocity'][ctrl],
                         target=d['target'][ctrl], pd=d['pd'][ctrl], leg=d['leg'][fb, :, 0],
                         hip_to_wheel=d['hip_to_wheel'][fb, None], roll_pitch=roll_pitch,
                         gyro=d['gyro'][fb], gyro_filtered_x=d['filtered_gyro_x'][fb, None])
        self.wheel_sat = np.stack((d['wheel_sat_l'][ctrl], d['wheel_sat_r'][ctrl]), axis=-1)

    @lru_cache(maxsize=512)
    def initial(self, index, bias, rolling_start):
        d, g = self.raw, self.geometry
        i = self.first[index]
        f = d['feedback_at_control'][i]
        qpos, gap = g.pose(d['current'][i, :4] + np.asarray(bias), d['quat'][f])
        v = d['velocity'][i]
        qvel = g.tangent() @ v[:4]
        qvel[addresses(g.model, WHEELS, 'dofadr')] = v[4:]
        yaw = Rotation.from_quat(qpos[3:7], scalar_first=True).as_euler('xyz')[2]
        speed = (.0525 * .5 * v[4:].sum()) if rolling_start else 0.
        qvel[:3] = speed * np.array([np.cos(yaw), np.sin(yaw), 0.])
        qvel[3:6] = d['gyro'][f]
        wheels = [g.model.body(name).id for name in WHEELS]
        bottoms = np.array([min(float(mesh_vertices(g.model, g.data, j)[:, 2].min()) for j in
                            g.solver.collision if g.model.geom_bodyid[j] == wheel) for wheel in wheels])
        qpos[2] = -bottoms.min()
        g.data.qpos[:] = qpos
        mujoco.mj_kinematics(g.model, g.data)
        assert closed_chain_residual(g.model, g.data) < 1e-8
        float_pose = qpos.astype(np.float32)
        g.data.qpos[:] = float_pose
        mujoco.mj_kinematics(g.model, g.data)
        float_gap = closed_chain_residual(g.model, g.data)
        assert float_gap < 3e-7
        return qpos, qvel, dict(closure_m=gap, float32_closure_m=float_gap, vx_body_m_s=float(speed),
                                wheel_clearance_m=(bottoms - bottoms.min()).tolist(),
                                source_control_board_us=int(d['control_us'][i])),

class Replay:
    def __init__(self, inputs, population, dt, policy, control):
        import mujoco_warp as mw
        self.wp, self.mw = wp, mw
        self.inputs, self.population, self.policy = inputs, population, policy
        self.model = model = make_model(dt)
        self.dt, self.substeps = dt, round(PD_PERIOD / dt)
        assert self.substeps * dt == PD_PERIOD
        self.windows = len(inputs.windows)
        self.worlds = population * self.windows
        self.device = torch.device('cuda:0')
        wp.init()
        self.stream = torch.cuda.Stream(device=self.device)
        self.warp_stream = wp.stream_from_torch(self.stream)
        self.np_fields = {field: getattr(model, field).copy() for field in CHANGED}
        with wp.ScopedDevice('cuda:0'), wp.ScopedStream(self.warp_stream):
            self.gm = mw.put_model(model, batch_sizes=dict.fromkeys(CHANGED, self.worlds))
            self.gd = mw.put_data(model, mujoco.MjData(model), nworld=self.worlds, nconmax=64, njmax=256)
        torch.cuda.current_stream().wait_stream(self.stream)
        self.q, self.v, self.xpos = [
            wp.to_torch(getattr(self.gd, name)) for name in
            ('qpos', 'qvel', 'xpos')]
        self.model_fields = {field: wp.to_torch(getattr(self.gm, field)) for field in CHANGED}
        self.jq = addresses(model, H7_ORDER, 'qposadr')
        self.jv = addresses(model, H7_ORDER, 'dofadr')
        self.sq = addresses(model, SPRINGS, 'qposadr')
        self.sv = addresses(model, SPRINGS, 'dofadr')
        self.kq = addresses(model, ('lf1', 'rf1'), 'qposadr')
        self.knee_range = self.tensor([model.joint(n).range.tolist() for n in ('lf1', 'rf1')])
        self.motors = [model.actuator(name + '_motor').id for name in H7_ORDER]
        self.springs = [model.actuator(side + '_gas_spring_motor').id for side in ('left', 'right')]
        self.close = list(zip(*inputs.geometry.closure_sites))
        self.wheel_bodies = [model.body(wheel).id for wheel in WHEELS]
        self.hip_bodies = [model.body(name).id for name in H7_ORDER[:4:2]]
        self.base = model.body('base_link').id
        self.nominal = self.tensor(control['nominal_leg_positions'])
        self.center, self.limit = self.tensor(CENTER), self.tensor(LIMIT)
        self.targets = self.tensor(inputs.targets)
        self.commands = self.tensor(inputs.commands)
        self.torque_in = self.tensor(np.zeros((self.substeps, self.worlds, 6)))
        self.spring_params = self.tensor(np.zeros((self.worlds, 3)))
        self.worst_gap = self.tensor(np.zeros(self.worlds))
        self.worst_knee = self.worst_gap.clone()
        self.status = torch.zeros(self.worlds, dtype=torch.int32, device=self.device)
        self.world = torch.arange(self.worlds, device=self.device)
        self.substep = torch.arange(self.substeps, device=self.device)[:, None]
        self.launch_controls = [self.gd.qpos, self.gd.qvel, self.gd.ctrl,
                                wp.from_torch(self.torque_in), wp.from_torch(self.spring_params),
                                *[wp.from_torch(self.tensor(getattr(self, key), torch.int32))
                                  for key in ('motors', 'sq', 'sv', 'springs')]]
        self.launch_checks = [self.gd.qpos, self.gd.qvel, self.gd.site_xpos,
                              *[wp.from_torch(self.tensor(side, torch.int32)) for side in self.close],
                              wp.from_torch(self.tensor(self.kq, torch.int32)),
                              wp.from_torch(self.knee_range), self.gd.overflow, wp.from_torch(self.worst_gap),
                              wp.from_torch(self.worst_knee), wp.from_torch(self.status)]
        self.policy_phase = self.repeat(inputs.policy_phase, torch.long)
        phases = np.tile(inputs.policy_phase, self.population)
        self.policy_worlds = [self.tensor(np.flatnonzero(phases == i), torch.long) for i in (0, 1)]
        self.graph = None

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def repeat(self, value, dtype=torch.float32):
        return self.tensor(value, dtype).repeat((self.population,) + (1,) * (np.ndim(value) - 1))

    def configure(self, candidates):
        model = self.model
        extras = np.array([[c['extra'][name] for name in PARAMETERS_P2] for c in candidates])
        values = {field: np.repeat(value[None], self.population, axis=0)
                  for field, value in self.np_fields.items()}
        for field, param in zip(PASSIVE_FIELDS, PARAMETERS_P1[:3], strict=True):
            values[field][:, self.jv[:4]] = [c[param] for c in candidates]
        base = self.base
        values['body_mass'][:, base] *= extras[:, 3]
        values['body_ipos'][:, base, 0] += extras[:, 4]
        values['body_ipos'][:, base, 2] += extras[:, 5]
        # Re-diagonalize the body-frame inertia after changing the component about the roll axis.
        rot = Rotation.from_quat(model.body_iquat[base], scalar_first=True).as_matrix()
        inertia = rot @ np.diag(model.body_inertia[base]) @ rot.T
        for k, scale in enumerate(extras[:, 6]):
            if scale != 1.:
                adjusted = inertia.copy()
                adjusted[0, 0] *= scale
                principal, axes = np.linalg.eigh(adjusted)
                assert principal[0] > 0 and principal[-1] <= principal[:2].sum()
                axes[:, 0] *= np.linalg.det(axes)
                values['body_inertia'][k, base] = principal
                values['body_iquat'][k, base] = Rotation.from_matrix(axes).as_quat(scalar_first=True)
        for field, value in values.items():
            self.model_fields[field].copy_(self.tensor(np.repeat(value, self.windows, axis=0)))
        self.spring_params.copy_(self.tensor(np.repeat(extras[:, :3], self.windows, axis=0)))
        self.mw.set_const(self.gm, self.gd, restore=False)
        return self.tensor(np.repeat([c['bias_rad'] for c in candidates], self.windows, axis=0))

    def advance(self):
        for substep in range(self.substeps):
            wp.launch(write_controls, self.worlds, [*self.launch_controls, substep,
                      SPRING_INITIAL_COMPRESSION, SPRING_FORCE_MAX_REFERENCE / SPRING_REFERENCE_STROKE,
                      SPRING_DAMPING, SPRING_FORCE_LIMIT])
            self.mw.step(self.gm, self.gd)
            wp.launch(check_state, self.worlds, self.launch_checks)
        # step() leaves the position-derived fields at the pre-integration state.
        self.mw.kinematics(self.gm, self.gd)
        wp.launch(check_state, self.worlds, self.launch_checks)

    def capture(self):
        self.advance()
        self.stream.synchronize()
        with wp.ScopedCapture(stream=self.warp_stream) as capture:
            self.advance()
        self.graph = capture.graph

    def targets_from_action(self, action):
        hip = (self.nominal + .5 * action[:, [0, 1, 3, 4]]).clamp(self.center - 3.14, self.center + 3.14)
        wheel = (10 * action[:, [2, 5]]).clamp(-150., 150.)
        return torch.cat((hip, wheel), dim=1)

    def sample(self, angle, velocity, target, torque, gx):
        w, x, y, z = self.q[:, 3:7].T
        pitch = (2 * (w*y - x*z)).clamp(-1, 1).asin()
        roll = torch.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
        delta = self.xpos[:, self.wheel_bodies] - self.xpos[:, self.hip_bodies]
        # Project the hip-to-wheel vector into the body sagittal plane as in H7 leg geometry.
        body_y = torch.stack((2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)), dim=-1)
        body_down = torch.stack((2*(-x*z - w*y), 2*(w*x - y*z), 2*(x*x + y*y) - 1), dim=-1)
        leg = torch.sqrt((delta.square().sum(-1) - (delta * body_y[:, None]).sum(-1).square()).clamp(min=0.))
        height = (delta * body_down[:, None]).sum(-1).mean(dim=1)
        return torch.cat((angle, velocity, target, torque, self.torque_in[0], leg, height[:, None],
                          roll[:, None], pitch[:, None], self.v[:, 3:6], gx[:, None],
                          self.q[:, 2:3], self.worst_gap[:, None], self.worst_knee[:, None]), dim=1)

    def simulate(self, candidates, mode, rolling_start=True):
        assert len(candidates) == self.population and mode in ('A', 'B')
        assert all(c['delay_mode'] in ('none', 'command', 'torque') and 0. <= c['delay_ms'] <= 25. for c in candidates)
        start = time.monotonic()
        initial, rejected = [], []
        for candidate in candidates:
            for j in range(self.windows):
                try:
                    state = self.inputs.initial(j, tuple(candidate['bias_rad']), rolling_start)
                    rejected.append(False)
                except AssertionError:
                    state = self.inputs.initial(j, (0.,) * 4, rolling_start)
                    rejected.append(True)
                initial.append(state)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(self.stream), self.wp.ScopedStream(self.warp_stream):
            output, invariant = self.rollout(candidates, mode, initial)
        report = dict(**invariant, dt_s=self.dt, mode=mode, rolling_start=rolling_start,
                      elapsed_s=time.monotonic() - start, initial=[p for _, _, p in initial])
        return output, np.asarray(rejected).reshape(self.population, self.windows), report

    def rollout(self, candidates, mode, initial):
        bias = self.configure(candidates)
        if self.graph is None:
            self.q.copy_(self.tensor(np.stack([q for q, _, _ in initial])))
            self.v.zero_()
            self.mw.forward(self.gm, self.gd)
            self.capture()
        self.mw.reset_data(self.gm, self.gd)
        self.q.copy_(self.tensor(np.stack([q for q, _, _ in initial])))
        self.v.copy_(self.tensor(np.stack([v for _, v, _ in initial])))
        self.mw.kinematics(self.gm, self.gd)
        self.worst_gap.zero_()
        self.worst_knee.zero_()
        self.status.zero_()

        modes = [c['delay_mode'] for c in candidates]
        command_steps = self.tensor(np.repeat([round(c['delay_ms']/5.) if m == 'command' else 0
                                               for c, m in zip(candidates, modes)], self.windows), torch.long)
        torque_steps = self.tensor(np.repeat([round(c['delay_ms']*.001/self.dt) if m == 'torque' else 0
                                              for c, m in zip(candidates, modes)], self.windows), torch.long)
        ring_targets = [self.targets[i].repeat(self.population, 1) for i in range(PAST)]
        ring_torques = [self.repeat(sample) for sample in self.inputs.prior_pd]
        history = self.repeat(self.inputs.history)
        last_action = self.repeat(self.inputs.last_action).clamp(-100, 100)
        # Start from the 200 Hz filtered state already sampled at the initial board tick.
        gx = self.repeat(self.inputs.raw['filtered_gyro_x'][
            self.inputs.raw['feedback_at_control'][self.inputs.first]])
        traces = self.tensor(np.zeros((self.inputs.count, self.worlds, 40), dtype=np.float32))
        pd_check_t = torch.zeros((), device=self.device)
        co, si = np.cos(np.deg2rad(-2.)), np.sin(np.deg2rad(-2.))
        transport_ticks = int(np.ceil(ACTION_TRANSPORT_S / PD_PERIOD))
        assert transport_ticks == 1
        deploy_target = torch.where(self.policy_phase[:, None] == 1,
                                    self.targets_from_action(last_action), ring_targets[-1])
        torque_select = ((self.substep - torque_steps[None, :]) // self.substeps) + PAST
        for tick in range(self.inputs.count):
            angle = self.q[:, self.jq[:4]] - bias
            velocity = self.v[:, self.jv]
            if tick:
                gx = gx + ALPHA * (self.v[:, 3] - gx)
            if mode == 'A':
                ring_targets.append(self.targets[tick + PAST].repeat(self.population, 1))
            else:
                ring_targets.append(deploy_target)
                # H7 reads the latest PD sample; its 4 ms input-to-PD schedule
                # puts a policy result from this sample at the following 5 ms boundary.
                update = self.policy_worlds[tick % 2]
                if update.numel():
                    w, x, y, z = self.q[:, 3:7].T
                    grav_x, grav_y, grav_z = 2*(w*y - x*z), -2*(w*x + y*z), 2*(x*x + y*y) - 1
                    gyro = torch.stack((gx, self.v[:, 4], self.v[:, 5]), dim=-1)
                    gravity = torch.stack((co*grav_x + si*grav_z, grav_y, co*grav_z - si*grav_x), dim=-1)
                    obs = torch.cat((.25*gyro, gravity, self.commands[tick].repeat(self.population, 1),
                                     angle - self.nominal, .05*velocity[:, NET_ORDER], last_action), dim=1)
                    obs = obs[update].clamp(-100, 100)
                    history[update] = torch.cat((history[update, 1:], obs[:, None]), dim=1)
                    action, _ = self.policy.act_inference(obs, history[update].flatten(1))
                    last_action[update] = action.clamp(-100, 100)
                    new_target = deploy_target.clone()
                    new_target[update] = self.targets_from_action(last_action[update])
                    deploy_target = new_target
            targets = torch.stack(ring_targets)
            delayed = targets[PAST - command_steps, self.world]
            target = torch.cat((delayed[:, :4], ring_targets[-1][:, 4:]), dim=1)
            ring_targets.pop(0)
            hip_tau = (20. * (target[:, :4] - angle) - velocity[:, :4]).clamp(-40., 40.)
            wheel_tau = (.1 * (target[:, 4:] - velocity[:, 4:])).clamp(-3.9, 3.9)
            tau = torch.cat((hip_tau, wheel_tau), dim=1)
            independent = ((target.double() - torch.cat((angle, velocity[:, 4:]), dim=1).double())
                           * self.tensor([20., 20., 20., 20., .1, .1], torch.float64))
            independent[:, :4] -= velocity[:, :4]
            pd_check_t = torch.maximum(pd_check_t, (tau - independent.clamp(-self.limit, self.limit)).abs().max())
            ring_torques.append(tau)
            delayed_torque = torch.stack(ring_torques)[torque_select, self.world]
            self.torque_in.copy_(torch.cat((delayed_torque[:, :, :4],
                                           tau[None, :, 4:].expand(self.substeps, -1, -1)), dim=2))
            ring_torques.pop(0)
            traces[tick] = self.sample(angle, velocity, target, tau, gx)
            wp.capture_launch(self.graph, stream=self.warp_stream)
            traces[tick, :, TRACE["closure"]] = self.worst_gap[:, None]
            traces[tick, :, TRACE["knee"]] = self.worst_knee[:, None]
        status = self.status.cpu().numpy()
        if (status & 1).any():
            raise RuntimeError('MuJoCo Warp contact or constraint buffer overflow')
        pd_error = float(pd_check_t)
        assert pd_error < 2e-5
        trace = traces.cpu().numpy().reshape(self.inputs.count, self.population, self.windows, -1)
        assert not (status & 2).any() and np.isfinite(trace).all(), 'Nonfinite GPU state'
        independent = pd_torque(trace[..., TRACE['target']],
                                np.concatenate((trace[..., TRACE['hip']], trace[..., 8:10]), axis=-1),
                                trace[..., TRACE['velocity']])
        assert abs(independent - trace[..., TRACE['pd']]).max() < 2e-5
        return trace, dict(pd_max_recompute_error_Nm=pd_error, no_warp_overflow=True,
                           no_nonfinite_state=True, worlds=self.worlds)


def rmse(a, b):
    return np.sqrt(np.mean(np.square(a - b), axis=0)).tolist()


def spectral_peak(x):
    f, power = signal.welch(x, 200., nperseg=min(400, len(x)))
    take = (f >= 8) & (f <= 14)
    return dict(peak_hz=float(f[take][np.argmax(power[take])]),
                band_rms=float(np.sqrt(power[take].sum() * (f[1]-f[0]))))


def summarize(inputs, trace, rejected):
    rows = []
    for index, window in enumerate(inputs.windows):
        n = inputs.length[index]
        sim = {key: trace[:n, index, sl] for key, sl in TRACE.items()}
        real = {key: value[:n, index] for key, value in inputs.real.items()}
        sat_real = inputs.wheel_sat[:n, index]
        wheel_error = sim['velocity'][:, 4:] - real['velocity'][:, 4:]
        sats = {}
        for name, take in [('saturated', sat_real), ('unsaturated', ~sat_real)]:
            sats[name] = [float(np.sqrt(np.mean(wheel_error[mask, i]**2))) if mask.any() else None
                          for i, mask in enumerate(take.T)]
        tilt = np.rad2deg(sim['roll_pitch'])
        diverged = (abs(tilt).max(axis=1) > 60.) | (sim['height'][:, 0] < .09)
        leg_rmse = rmse(1000 * sim['leg'], 1000 * real['leg'])
        hip_mse = np.mean(np.rad2deg(sim['hip'] - real['hip'])**2, axis=0)
        pitch_roll_delta = (sim['roll_pitch'] - real['roll_pitch'] + np.pi) % (2*np.pi) - np.pi
        frequency = {key: band_response(real[key], sim[key], BANDS)
                     for key in ('hip', 'hip_to_wheel', 'leg', 'gyro_filtered_x')}
        frequency['gyro_x'] = band_response(real['gyro'][:, :1], sim['gyro'][:, :1], BANDS)
        rows.append(dict(**window, samples=int(n), actual_start_s=float(inputs.time_s[0, index]),
                         hip_angle_mse_deg2=hip_mse.tolist(), hip_angle_rmse_deg=np.sqrt(hip_mse).tolist(),
                         hip_angle_pooled_rmse_deg=float(np.sqrt(hip_mse.mean())),
                         hip_speed_rmse_rad_s=rmse(sim['velocity'][:, :4], real['velocity'][:, :4]),
                         hip_torque_rmse_Nm=rmse(sim['pd'][:, :4], real['pd'][:, :4]),
                         hip_applied_vs_logged_pd_rmse_Nm=rmse(sim['applied'][:, :4], real['pd'][:, :4]),
                         leg_length_rmse_mm=leg_rmse,
                         hip_to_wheel_rmse_mm=rmse(1000 * sim['hip_to_wheel'], 1000 * real['hip_to_wheel'])[0],
                         roll_pitch_rmse_deg=np.sqrt(np.mean(np.rad2deg(pitch_roll_delta)**2, axis=0)).tolist(),
                         gyro_rmse_rad_s=rmse(sim['gyro'], real['gyro']),
                         filtered_gyro_x_rmse_rad_s=rmse(sim['gyro_filtered_x'], real['gyro_filtered_x'])[0],
                         wheel_speed_rmse_rad_s=sats,
                         wheel_sat_real_fraction=sat_real.mean(axis=0).tolist(),
                         wheel_sat_sim_fraction=(abs(sim['pd'][:, 4:]) >= 3.9 - 1e-6).mean(axis=0).tolist(),
                         diverged=bool(diverged.any()), diverged_samples=int(diverged.sum()),
                         first_diverged_s=float(inputs.time_s[np.flatnonzero(diverged)[0], index]) if diverged.any() else None,
                         closure_max_m=float(sim['closure'].max()), knee_limit_overrun_rad=float(sim['knee'].max()),
                         initial_ik_rejected=bool(rejected[index]), frequency=frequency,
                         gyro_x_real_8to14=spectral_peak(real['gyro'][:, 0]),
                         gyro_x_sim_8to14=spectral_peak(sim['gyro'][:, 0])))
    return rows


def pack_traces(path, inputs, traces):
    np.savez_compressed(path, time_s=inputs.time_s, valid=inputs.valid, wheel_sat=inputs.wheel_sat,
                        windows=np.array([w['id'] for w in inputs.windows]), **traces,
                        **{f'real_{key}': array for key, array in inputs.real.items()})


def main():
    p = parser(__doc__)
    p.add_argument('--fit-only', action='store_true', help='Diagnostic replay limited to the six Fit windows.')
    args = p.parse_args()
    out = args.output
    assert (out / 'stage1_precheck.json').exists()
    split = window_split()
    write_json(out / 'window_split.json', dict(windows=split, timebase='board_us, seconds since RL takeover',
               intervals='[start, stop); the explicitly requested holdout4 is 4.0 s and stress1 is 1.9 s',
               scoring='Fit only. Holdout and Stress never enter candidate ranking, bounds, or stopping.',
               initialization='Each receives only its own initial sensor state and pre-window histories.'))
    inputs = Windows(out, [w for w in split if not args.fit_only or w['part'] == 'fit'])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    policy, control, before = load_frozen('cuda:0')
    rows, traces = {}, {}
    with patch('torch.optim.Adam.step', side_effect=AssertionError('Frozen policy')) as guard:
        replay = Replay(inputs, 1, .001, policy, control)
        candidate = nominal_parameters(replay.model)
        for mode in ('A', 'B'):
            for rolling in (True, False):
                key = mode if rolling else f'{mode}_vx0'
                trace, reject, audit = replay.simulate([candidate], mode, rolling_start=rolling)
                assert not reject.any()
                rows[key] = dict(audit=audit, windows=summarize(inputs, trace[:, 0], reject[0]))
                traces[key] = trace[:, 0]
                print(f'{key} done in {audit["elapsed_s"]:.2f} s', flush=True)
        invariant = audit_frozen(policy, before, guard)
    pack_traces(out / 'baseline_traces.npz', inputs, traces)
    write_json(out / 'stage2_baseline.json', dict(
        **invariant, stage1_verified=True, baseline_parameters=candidate,
        xml_sha256=sha(MODEL_XML.read_bytes()), wheel_profile=record('mechanical'),
        position_and_time='Absolute sampled quaternion. Set z so the lower wheel touches without penetration; residual clearance of the other wheel is reported. A single z cannot force both wheels to touch at an arbitrary measured roll and unequal leg lengths.',
        rolling_start='Initial forward velocity uses signed model wheel rates r(wL+wR)/2 and measured yaw. Zero-velocity paired runs are sensitivity diagnostics.',
        timing='5 ms fixed PD, 10 ms policy, 4 ms inference input-to-adoption absorbed by the next PD boundary with the measured ~1 ms offset from the last PD sample. A receives measured target at the paired PD boundary.',
        mode_B_policy_phase='Per-window controller starts at a PD sample preceding a policy tick or at the other PD phase, determined by the measured request clock.',
        gt='No future measured state is injected. A consumes logged targets. B consumes logged commands only.',
        model_dt_s=.001, ground_friction=.8, fit_only=args.fit_only, results=rows))


if __name__ == '__main__':
    main()
