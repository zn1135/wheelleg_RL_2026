"""Exercise the three default Fudan plants and the real-handoff variant on Warp CUDA."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, timing_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import FITTED_G1_SYMMETRIC, record
from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS, _SIDES


def fixture(env):
    """Hold the clipped drive requests and inspect actual actuator force without stepping the fixture."""
    action, sim = env.action, env.env.sim
    motor = action.wheel_motor
    wheels = action._wheel_action_ids
    dofs = action._motor_v_adr[wheels]
    motors = [sim.mj_model.actuator(f'robot/{ACTUATED_JOINTS[i]}_motor').id for i in (2, 5)]
    knee, no_load = motor.rolloff
    middle = (knee + no_load) / 2
    rates = torch.tensor([0., middle, no_load + 2., -middle], device=env.device)
    requests = torch.tensor([[0., 0.], [3.9, -3.9], [-3.9, 3.9], [1.9, -1.9], [0., 0.],
                             [0., 0.], [-3.9, 3.9], [0., 0.], [0., 0.], [0., 0.]], device=env.device)
    fraction = ((no_load - rates.abs()) / (no_load - knee)).clamp(0, 1)[:, None]
    # Compute the delayed requests independently at t = tick−2.7132669 ms on this 1 ms grid.
    delay = response_record(env.cfg)['delay_ms']
    grid = np.arange(-4, len(requests))
    tape = np.vstack((np.zeros((4, 2)), requests.cpu().numpy()))
    delayed = np.column_stack([np.interp(np.arange(len(requests)) - delay, grid, tape[:, side]) for side in (0, 1)])
    motor.reset(slice(None))
    maximum = 0.
    for i, request in enumerate(requests):
        sim.data.qvel[:4, dofs] = rates[:, None]
        action._pd_tick = 1
        action._torques[:, wheels] = request  # Hold an already limited request; normal stepping checks the PD path separately.
        action.apply_actions()
        env.env.scene.write_data_to_sim()
        sim.forward()
        base = torch.as_tensor(delayed[i], device=env.device, dtype=request.dtype).expand(4, 2)
        expected = base * torch.where(base * rates[:, None] > 0., fraction, 1.)
        actual = sim.data.actuator_force[:4, motors]
        torch.testing.assert_close(motor.last_delayed[:4], base, rtol=0., atol=3e-6)
        torch.testing.assert_close(actual, expected, rtol=0., atol=3e-6)
        maximum = max(maximum, float((actual - expected).abs().max()))
    return maximum


def spring_fixture(env):
    action, sim = env.action, env.env.sim
    assert action._spring_force_bias.eq(0.).all() and action.spring_damping.eq(50.).all()
    position = torch.tensor([0., -.01, -.12, .02], device=env.device)
    velocity = torch.tensor([0., .20, -.40, .25], device=env.device)
    sim.data.qpos[:4, action._spring_q_adr] = position[:, None]
    sim.data.qvel[:4, action._spring_v_adr] = velocity[:, None]
    action._pd_tick = 1
    action.apply_actions()
    env.env.scene.write_data_to_sim()
    sim.forward()
    expected = (1666.666666666667 * (.01 - position).clamp(min=0.)).clamp(max=150.)
    expected = (expected - 50. * velocity).clamp(0., 150.)[:, None].expand(4, 2)
    actual = sim.data.actuator_force[:4, action._spring_ids]
    torch.testing.assert_close(actual, expected, rtol=0., atol=1e-5)
    return float((actual - expected).abs().max())


@torch.inference_mode()
def check(name, task, cfg, count, steps):
    env, _ = task_registry.make_env(task, env_cfg=cfg, num_envs=count, seed=30001, device='cuda:0')
    try:
        task_cfg, action, sim = env.cfg, env.action, env.env.sim
        timing = timing_record(task_cfg)
        assert timing == dict(physics_dt=.001, pd_dt=.005, policy_dt=.01)
        assert (env.env.physics_dt, action.cfg.pd_decimation, env.dt) == (.001, 5, .01)
        hip_pd = [action.cfg.leg_stiffness, action.cfg.leg_damping]
        wheel_pd = [action.cfg.wheel_stiffness, action.cfg.wheel_damping]
        assert hip_pd == [20., 1.] and wheel_pd == [.1, 0.]
        delays = env.disturbance_config
        assert delays.action_delay and delays.action_delay_ms == (5., 15.)
        assert delays.sensor_delay and delays.sensor_delay_ms == (0., 5.)
        assert ((action.disturbances.action_steps >= 5) & (action.disturbances.action_steps <= 15)).all()
        assert ((action.disturbances.sensor_steps >= 0) & (action.disturbances.sensor_steps <= 5)).all()
        wheel = record(FITTED_G1_SYMMETRIC)
        assert env.wheel_physics_profile == wheel and not action._wheel_speed_shaping
        for field, expected in (('armature', .003980075), ('damping', .001580271), ('frictionloss', .101290986)):
            np.testing.assert_allclose(wheel[field], [expected, expected], rtol=0., atol=1e-9)
        np.testing.assert_allclose(wheel['positive_power_rolloff_rad_s'], (55.768, 63.787), rtol=0., atol=.0005)
        assert not getattr(action, 'legacy_wheel_overlay', False)
        motor = action.wheel_motor
        assert motor.rolloff == wheel['positive_power_rolloff_rad_s'] and motor.enabled
        assert (motor.delay_steps == 2).all() and (motor.delay_fraction - .7132669228886384).abs().max() < 1e-6
        assert motor.gain.eq(1.).all()
        wheel_dofs = action._motor_v_adr[action._wheel_action_ids]
        hip_dofs = action._motor_v_adr[action._leg_action_ids]
        for field, k in (('dof_armature','armature'),('dof_damping','damping'),('dof_frictionloss','frictionloss')):
            actual = getattr(sim.model, field)
            torch.testing.assert_close(actual[:, wheel_dofs], actual.new_tensor(wheel[k]).expand_as(actual[:, wheel_dofs]))
            expected = .03159 if k == 'armature' else 0.
            torch.testing.assert_close(actual[:, hip_dofs], torch.full_like(actual[:, hip_dofs], expected))
        torch.testing.assert_close(action._effort_limits, action._effort_limits.new_tensor([40., 40., 3.9, 40., 40., 3.9]))

        pairs = [(a,b) for _,_,_,_,leg_pairs,_ in _SIDES for a,b in leg_pairs]
        pairs += [(f'{side}_spring_tip', f'{side}_gas_spring_lower') for side in ('left','right')]
        ids = torch.tensor([[sim.mj_model.site('robot/'+n).id for n in pair] for pair in pairs], device=env.device)
        env.reset()
        peak_gap = 0.
        actions = torch.zeros((count, 6), device=env.device)
        for i in range(steps):
            actions[:, action._wheel_action_ids] = actions.new_tensor([.06, -.06]) * (1 if (i//4)%2 == 0 else -1)
            obs, critic, reward, *_ = env.step(actions)
            for x in (obs, critic, reward, sim.data.qpos, sim.data.qvel):
                assert torch.isfinite(x).all(), name
            assert not sim.wp_data.overflow.numpy().any(), name
            sites = sim.data.site_xpos[:, ids]
            peak_gap = max(peak_gap, float((sites[:, :, 0] - sites[:, :, 1]).norm(dim=-1).max()))
        assert peak_gap < .0005, (name, peak_gap)
        maximum = fixture(env)
        spring_error = spring_fixture(env)
        return dict(timing_s=timing, hip_PD=hip_pd, wheel_PD=wheel_pd, disturbances=delays.record(),
                    wheel=wheel, response=response_record(task_cfg), world_steps=count * steps * 10,
                    peak_closed_chain_gap_mm=peak_gap * 1000, actuator_error_nm=maximum,
                    spring_actuator_error_n=spring_error, capacity_overflows=0)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=20)
    parser.add_argument('--steps', type=int, default=24)
    args = parser.parse_args()
    if args.num_envs < 4 or args.steps < 1:
        parser.error('Use at least four worlds and one policy step')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    with patch('torch.optim.Adam.step', side_effect=AssertionError('Validation cannot train')):
        for task in ('fudan_ppo_walk', 'fudan_ppo_step', 'fudan_ppo_jump', 'jump_real_handoff'):
            task_name = 'fudan_ppo_jump' if task == 'jump_real_handoff' else task
            if task == 'fudan_ppo_walk':
                cfg = FudanWalkCfg()  # Compare the historical A0 evaluation plant.
            else:
                cfg = jump_config(real_handoff=True) if task == 'jump_real_handoff' else task_registry.get_cfgs(task, play=True)[0]
            rows[task] = check(task, task_name, cfg, args.num_envs, args.steps)
    reference = rows['fudan_ppo_walk']
    for row in rows.values():
        for key in ('timing_s','hip_PD','wheel_PD','wheel','response'):
            assert row[key] == reference[key], key
        for key in ('action_delay', 'action_delay_ms', 'sensor_delay', 'sensor_delay_ms'):
            assert row['disturbances'][key] == reference['disturbances'][key], key
    result = dict(passed=True, backend='MuJoCo Warp CUDA', optimizer_updates=0, tasks=rows)
    (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
