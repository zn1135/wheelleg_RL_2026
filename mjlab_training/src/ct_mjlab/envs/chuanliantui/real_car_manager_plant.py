"""Opt the old-car manager tasks into the shared Walk mechanical calibration."""
from functools import partial

import torch

from .fudan_ppo_walk.fudan_ppo_walk_config import REAL_CAR_TRAINING_PLANT


def configure_manager_real_car_plant(cfg, startup_event):
    # Keep each task's physics/PD period and wheel transport intact. The shared
    # fractional hip delay derives its tick count from the actual physics period.
    from .fudan_ppo_walk.fudan_ppo_walk import spring_force_spec

    plant = REAL_CAR_TRAINING_PLANT
    action = cfg.actions['pd']
    for field in ('spring_force_bias_range', 'spring_force_bias_diff_range', 'spring_force_limit_n',
                  'hip_torque_delay_ms', 'hip_torque_tau_ms'):
        setattr(action, field, plant[field])
    robot = cfg.scene.entities['robot']
    robot.spec_fn = partial(spring_force_spec, robot.spec_fn, plant['spring_force_limit_n'])
    cfg.events[startup_event].params['real_car_plant'] = True


def randomize_shared_base(env, state, mass_scales):
    plant = REAL_CAR_TRAINING_PLANT
    sim = env.sim
    ids, local = state.body_ids, state.base_local_id
    defaults = sim.get_default_field('body_mass')[ids]
    mass = defaults.expand(env.num_envs, -1).clone()
    state.added_base_mass = mass.new_empty(env.num_envs).uniform_(*plant['added_mass_range'])
    mass[:, local] += state.added_base_mass
    state.com_offset += mass.new_tensor(plant['com_offset'])
    sim.model.body_mass[:, ids] = mass * mass_scales
    inertia_scale = mass_scales * (mass / defaults)
    sim.model.body_inertia[:, ids] = sim.get_default_field('body_inertia')[ids] * inertia_scale[..., None]
    sim.model.body_ipos[:, state.base_id] = sim.get_default_field('body_ipos')[state.base_id] + state.com_offset
    action = env.action_manager.get_term('pd')
    hips = action._motor_v_adr[action._leg_action_ids]
    sim.model.dof_frictionloss[:, hips] = mass.new_empty((env.num_envs, 4)).uniform_(*plant['hip_friction_range'])
