"""Read verified robot assets and install the old car's identified plant in memory."""
import hashlib
import json
from pathlib import Path
from functools import partial

import numpy as np
import torch
import yaml

from ct_mjlab.utils.task_registry import ROOT
from ct_mjlab.envs.chuanliantui.gas_spring import SPRING_INITIAL_COMPRESSION
from ct_mjlab.envs.chuanliantui.model import MODEL_XML, GAS_SPRING_ACTUATORS, load_model
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import wheel_physics
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig

OLD = 'chuanliantui_new_1'
MANIFEST = ROOT / 'mjlab_training/configs/models_and_tasks.yaml'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_assets(task):
    from ct_mjlab.envs import WHEELLEG_TASKS
    manifest = yaml.safe_load(MANIFEST.read_text())
    robot = manifest['tasks'][task]['robot']
    if robot != (task.removesuffix('_walk') if task in WHEELLEG_TASKS else OLD):
        raise ValueError(f'{task}: robot assignment does not match the registered task')
    entry = manifest['robots'][robot]
    active = entry['active_mjcf']
    path = ROOT / active['path']
    if sha(path) != active['sha256']:
        raise ValueError(f'{robot}: active MJCF checksum mismatch: {path}')
    result = dict(robot=robot, mjcf=active['path'], mjcf_sha256=active['sha256'])
    if robot != OLD:
        return result
    source = entry['evaluation_plant']
    config_path = ROOT / source['path']
    if sha(config_path) != source['sha256']:
        raise ValueError('Identified plant checksum mismatch')
    config = json.loads(config_path.read_text())
    if (config['robot'] != OLD or path.resolve() != MODEL_XML.resolve()
            or config['mjcf_sha256'] != active['sha256']
            or config['wheel_sha256'] != sha(wheel_physics.FITTED_PARAMETERS)):
        raise ValueError('Identified plant does not match active robot or wheels')
    result.update(plant_sha256=source['sha256'], total_mass_kg=config['total_mass_kg'],
                  physical_plant=config['physical_plant'])
    return result


def identified_spec(source, plant):
    spec = source()
    base = spec.body('base_link')
    # XML 给了完整惯量矩阵，必须和配重一起缩放。
    ratio = (base.mass + plant['base_mass_add_kg']) / base.mass
    base.fullinertia[:] = np.asarray(base.fullinertia) * ratio
    base.mass += plant['base_mass_add_kg']
    base.ipos[:] = np.asarray(base.ipos) + plant['com_offset_m']
    for joint, friction in zip(('lf0', 'lf00', 'rf0', 'rf00'), plant['hip_friction_nm'], strict=True):
        spec.joint(joint).frictionloss = friction
    for name in GAS_SPRING_ACTUATORS:
        a = spec.actuator(name)
        a.ctrlrange[:] = a.forcerange[:] = (0., plant['spring_force_limit_n'])
    return spec


def install_mechanics(cfg, plant):
    cfg._evaluation_plant = plant
    robot = cfg.scene.entities['robot']
    robot.spec_fn = partial(identified_spec, robot.spec_fn, plant)
    action = cfg.actions['pd']
    action.spring_force_limit_n = plant['spring_force_limit_n']
    action.spring_force_bias_range = action.spring_force_bias_diff_range = (0., 0.)
    action.hip_torque_delay_ms = tuple((v, v) for v in plant['hip_torque_delay_ms'])
    action.hip_torque_tau_ms = tuple((v, v) for v in plant['hip_torque_tau_ms'])


def install(cfg, plant):
    install_mechanics(cfg, plant)
    action = cfg.actions['pd']
    action.reference_randomization = False
    from ct_mjlab.envs.chuanliantui.direct_can import VERSION
    action.disturbances = DisturbanceConfig(
        direct_can=VERSION if 'feedback_ms' in plant else None,
        action_delay=True, action_delay_ms=(plant['action_delay_ms'],) * 2,
        sensor_delay=True, sensor_delay_ms=(plant['sensor_delay_ms'],) * 2)
    cfg.events.pop('fudan_randomization', None)


class IdentifiedSprings:
    def __init__(self, plant, device):
        self.force, self.stiffness, self.damping = [
            torch.tensor(plant[k], device=device, dtype=torch.float32)
            for k in ('spring_reference_force_n', 'spring_stiffness_n_m', 'spring_damping_ns_m')]
        self.reference = plant['spring_reference_compression_m']
        self.limit = plant['spring_force_limit_n']

    def __call__(self, position, velocity):
        compression = (SPRING_INITIAL_COMPRESSION - position).clamp_min(0.)
        return (self.force + self.stiffness * (compression - self.reference)
                - self.damping * velocity).clamp(0., self.limit)


def verify_plant(env, assets):
    """Read back installed parameters after reset, before the first policy command."""
    direct = assets.get('direct_can')
    if direct:
        from ct_mjlab.envs.chuanliantui.direct_can import TIMING, DirectFeedback
        if direct != TIMING or not isinstance(env.action.disturbances,DirectFeedback) or not env.action.delay_legs:
            raise ValueError('Direct CAN timing mismatch')
        assets = dict(assets, physical_plant=assets['physical_plant'] | direct)
    active = verify_mechanics(env.env, assets)
    act = env.action
    actual = dict(physics_dt=env.env.physics_dt, pd_dt=act.cfg.pd_decimation*env.env.physics_dt,
                  policy_dt=env.env.step_dt)
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import timing_record
    if actual != timing_record(env.cfg) or env.dt != actual['policy_dt']:
        raise ValueError('Unexpected runtime control period')
    active['control_timing'] = actual
    if any(not torch.all(scale == 1.) for scale in (act.kp_scale, act.kd_scale, act.motor_strength)):
        raise ValueError('Unexpected motor randomization in fixed playback')
    state = act.disturbances
    for name, ticks in [('action', state.action_steps), ('sensor', state.sensor_steps)]:
        if not (ticks == ticks[0]).all():
            raise ValueError(f'Unexpected randomized {name} delay in fixed playback')
        active[name+'_delay_ms'] = int(ticks[0]) * env.cfg.sim.dt * 1000
    plant = assets.get('physical_plant')
    if plant:
        for key in ('action_delay_ms', 'sensor_delay_ms'):
            match(key, active[key], plant[key])
        match('wheel_delay', (act.wheel_motor.delay_steps + act.wheel_motor.delay_fraction).cpu().numpy()
              * env.cfg.sim.dt * 1000, plant['separate_wheel_request_delay_ms'])
    else:
        if (not hasattr(act, 'spring_lookup') or not hasattr(act, 'left_hip_resistance')
                or act.identified_springs is not None):
            raise ValueError('Expected the independent 2027 spring and hip models')
    if direct:
        match('feedback ages',state.ages.cpu().numpy(),direct['feedback_ms'])
        active['sensor_delay_ms'] = state.ages[0].tolist()
    return active


def match(key, actual, wanted):
    if not np.allclose(np.asarray(actual, dtype=float), wanted, rtol=1e-6, atol=1e-7):
        raise ValueError(f'Installed {key} does not match the identified plant')


def verify_mechanics(physics, assets):
    sim, act = physics.sim, physics.action_manager.get_term('pd')
    if not sim.data.qpos.is_cuda or not sim.data.qvel.is_cuda:
        raise RuntimeError('Playback requires actual GPU simulation buffers')
    model = sim.mj_model
    masses = sim.model.body_mass[..., physics.scene['robot'].indexing.body_ids].sum(-1)
    expected = assets.get('total_mass_kg', float(model.body_mass.sum()))
    if not torch.isfinite(masses).all() or (masses - expected).abs().max() > 1e-4:
        raise ValueError(f'Unexpected robot mass, expected {expected:g} kg')
    active = dict(mass_kg=round(float(masses.flatten()[0]), 5))
    plant = assets.get('physical_plant')
    if not plant:
        return active
    raw = load_model().body('base_link')
    body = model.body('robot/base_link')
    hips = act._motor_v_adr[act._leg_action_ids]
    match('mass', body.mass, raw.mass + plant['base_mass_add_kg'])
    match('inertia', body.inertia, raw.inertia * body.mass / raw.mass)
    match('com', body.ipos - raw.ipos, plant['com_offset_m'])
    match('friction', sim.model.dof_frictionloss[..., hips].cpu().numpy(), plant['hip_friction_nm'])
    for field in ('actuator_ctrlrange', 'actuator_forcerange'):
        match(field, getattr(model, field)[act._spring_ids.tolist()], [0., plant['spring_force_limit_n']])
    if not act.hip_torque_response_enabled or act.identified_springs is None or act._spring_force_bias.any():
        raise ValueError('Expected identified hip response and springs without added training bias')
    for key, value in [('hip_torque_delay_ms', act.hip_torque_delays_ms),
                       ('hip_torque_tau_ms', act.hip_torque_time_constants_ms)]:
        match(key, value.cpu().numpy(), np.array(plant[key])[act._hip_response_groups.cpu().numpy()])
    active.update(com_offset_m=(body.ipos - raw.ipos).tolist(),
                  hip_delay_ms=act.hip_torque_delays_ms[0].tolist(),
                  hip_tau_ms=act.hip_torque_time_constants_ms[0].tolist(),
                  spring_limit_n=float(act.identified_springs.limit))
    return active
