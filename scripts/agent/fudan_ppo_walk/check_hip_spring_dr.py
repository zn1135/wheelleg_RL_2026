"""Check Walk-only hip friction and spring thrust on MuJoCo Warp CUDA."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import make_step_env_cfg
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv, make_env_cfg
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, WALK_TRAINING_DR, configure_dr_scale, timing_record,
)
from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force


TASK = 'fudan_ppo_walk'
SEED = 30001


def nominal_action(cfg):
    action = cfg.actions['pd']
    assert action.spring_force_bias_range == (0., 0.) and action.spring_force_limit_n == 150.
    assert action.spring_force_bias_diff_range == (0., 0.)


def check_config():
    walk, ppo = task_registry.get_cfgs(TASK)
    assert walk.domain_rand.hip_friction_range == [.2, 1.8]
    assert walk.domain_rand.spring_force_bias_range == [100., 145.]
    assert walk.domain_rand.spring_force_bias_diff_range == [-10., 10.]
    assert walk.domain_rand.spring_force_limit_n == 250.
    from ct_mjlab.envs.chuanliantui.direct_can import VERSION, NOISE, TAU
    assert walk.domain_rand.delay_ms_range == walk.domain_rand.sensor_delay_ms_range == [5., 5.]
    assert walk.domain_rand.direct_can == VERSION and walk.normalization.noise_scales == NOISE
    assert walk.domain_rand.hip_torque_tau_ms == [list(x) for x in TAU]
    for name, value in dict(action_rate=-.03, action_smooth=-.03, nominal_state=-5.,
                            roll=-100., pitch=-100., base_height=5.).items():
        assert walk.rewards.scales[name] == value
    assert ppo.algorithm.symmetry_loss_coef == 1.
    assert timing_record(walk) == dict(physics_dt=.001, pd_dt=.005, policy_dt=.01)
    play, _ = task_registry.get_cfgs(TASK, play=True)
    step, _ = task_registry.get_cfgs('fudan_ppo_step', play=True)
    jump, _ = task_registry.get_cfgs('fudan_ppo_jump', play=True)
    car2027, _ = task_registry.get_cfgs('2027_wheelleg_walk')
    handoff = jump_config(real_handoff=True)
    for cfg in (FudanWalkCfg(), play, step, jump, handoff, car2027):
        assert not any(hasattr(cfg.domain_rand, key) for key in WALK_TRAINING_DR)
    for cfg in (play, step, jump, handoff):
        assert cfg.domain_rand.delay_ms_range == [5., 15.]
    assert car2027.domain_rand.delay_ms_range == [6., 14.]
    for cfg in (play, step, car2027):
        assert cfg.rewards.scales['action_rate'] == cfg.rewards.scales['action_smooth'] == -.01
    assert jump.rewards.scales['action_rate'] == handoff.rewards.scales['action_rate'] == -.04
    play_physics = make_env_cfg(play=True, task_cfg=walk)
    nominal_action(play_physics)
    assert play_physics.actions['pd'].disturbances.action_delay_ms == (5., 15.)
    nominal_action(make_step_env_cfg(step, randomized=True, num_envs=16, seed=SEED))
    nominal_action(make_env_cfg(task_cfg=jump))
    nominal_action(make_env_cfg(task_cfg=jump_config(real_handoff=True)))
    new_car = import_module('ct_mjlab.envs.2027_wheelleg.env')
    nominal_action(new_car.make_env_cfg(task_cfg=car2027))

    zero, _ = task_registry.get_cfgs(TASK)
    configure_dr_scale(zero, 0.)
    assert zero.domain_rand.hip_friction_range == zero.domain_rand.spring_force_bias_range == [0., 0.]
    assert zero.domain_rand.spring_force_bias_diff_range == [0., 0.]
    assert zero.domain_rand.delay_ms_range == [5., 5.]
    assert zero.domain_rand.hip_torque_tau_ms == [[9.28]*2,[12.21]*2]
    assert zero.domain_rand.spring_force_limit_n == 150.
    nominal_action(make_env_cfg(task_cfg=zero))
    half, _ = task_registry.get_cfgs(TASK)
    configure_dr_scale(half, .5)
    assert half.domain_rand.hip_friction_range == [.1, .9]
    assert half.domain_rand.spring_force_bias_range == [50., 72.5]
    assert half.domain_rand.spring_force_bias_diff_range == [-5., 5.]
    assert half.domain_rand.delay_ms_range == half.domain_rand.sensor_delay_ms_range == [5., 5.]
    assert half.normalization.noise_scales == [x*.5 for x in NOISE]
    return walk, zero


def actual_spring(env, position, velocity):
    action, sim = env.action, env.env.sim
    sim.data.qpos[:, action._spring_q_adr] = position
    sim.data.qvel[:, action._spring_v_adr] = velocity
    action._pd_tick = 1
    action.apply_actions()
    env.env.scene.write_data_to_sim()
    sim.forward()
    force = sim.data.actuator_force[:, action._spring_ids]
    torch.testing.assert_close(sim.data.ctrl[:, action._spring_ids], force, rtol=0., atol=1e-5)
    return force.clone()


def check_spring_range(env, limit):
    sim = env.env.sim
    ids = env.action._spring_ids.tolist()
    for array in (sim.mj_model.actuator_ctrlrange, sim.mj_model.actuator_forcerange):
        assert array[ids].tolist() == [[0., limit], [0., limit]]


def check_unchanged_friction(env, hip_dr):
    sim, action = env.env.sim, env.action
    hips = action._motor_v_adr[action._leg_action_ids]
    actual = sim.model.dof_frictionloss
    nominal = torch.as_tensor(sim.mj_model.dof_frictionloss, dtype=actual.dtype, device=env.device)
    unchanged = torch.ones(nominal.numel(), dtype=torch.bool, device=env.device)
    if hip_dr:
        unchanged[hips] = False
    assert torch.equal(actual[:, unchanged], nominal[unchanged].expand(actual.shape[0], -1))
    return actual[:, hips]


def check_nominal(env):
    check_spring_range(env, 150.)
    assert check_unchanged_friction(env, False).eq(0.).all()
    assert env.action._spring_force_bias.eq(0.).all()
    assert not hasattr(env.action, '_spring_force_common_bias')
    forces = []
    for pos, vel in ((-.02, 0.), (-.11, -.4), (.02, .25), (0., -.2)):
        observed = actual_spring(env, pos, vel)
        q, dq = torch.full_like(observed, pos), torch.full_like(observed, vel)
        torch.testing.assert_close(observed, gas_spring_force(q, dq), rtol=0., atol=1e-5)
        forces.append(observed[0].tolist())
    return forces


def sample_spring_resets(action):
    biases, common = [], []
    for _ in range(256):
        action.reset()
        biases.append(action._spring_force_bias.clone())
        common.append(action._spring_force_common_bias.clone())
    b, c = torch.cat(biases), torch.cat(common)
    diff = b - c
    lr = b[:, 0] - b[:, 1]
    assert ((c >= 100.) & (c <= 145.)).all() and c.std() > 0.
    assert ((b >= 90.) & (b <= 155.)).all() and (diff.abs() <= 10.).all()
    assert lr.abs().max() <= 20. and lr.std() > 0.
    corr = torch.corrcoef(diff.T)[0, 1]
    assert corr.abs() < .10
    ids = torch.arange(action.num_envs, device=b.device)
    former = action._spring_force_bias.clone()
    former_common = action._spring_force_common_bias.clone()
    action.reset(ids[::2])
    assert torch.equal(action._spring_force_bias[1::2], former[1::2])
    assert torch.equal(action._spring_force_common_bias[1::2], former_common[1::2])
    assert not torch.equal(action._spring_force_bias[::2], former[::2])
    return dict(samples=len(b), common_min_n=float(c.min()), common_max_n=float(c.max()),
                common_mean_n=float(c.mean()), common_std_n=float(c.std()),
                bias_min_n=float(b.min()), bias_max_n=float(b.max()), bias_side_std_n=b.std(0).tolist(),
                lr_abs_max_n=float(lr.abs().max()), lr_std_n=float(lr.std()), side_diff_correlation=float(corr),
                partial_reset_preserves_unselected_worlds=True)


def check_direct_gyro(env):
    qvel = env.env.sim.data.qvel
    prior = qvel[:, 3].clone()
    scale = env.cfg.normalization.angular_velocity
    # Alternating the input catches a filter that blends consecutive reads.
    for v in (0., 2., -2., 1., -1.):
        qvel[:, 3] = v
        assert env.action.sensor_frame()[:, 0].eq(v * scale).all()
    qvel[:, 3] = prior


@torch.inference_mode()
def check_gpu(cfg, zero, count):
    train, _ = task_registry.make_env(TASK, env_cfg=cfg, num_envs=count, seed=SEED)
    try:
        check_spring_range(train, 250.)
        hip = check_unchanged_friction(train, True)
        assert hip.shape == (count, 4) and ((hip >= .2) & (hip <= 1.8)).all()
        assert hip.std(0).gt(0.).all() and torch.linalg.matrix_rank(hip - hip.mean(0)) == 4
        assert train.disturbance_config.action_delay_ms == train.disturbance_config.sensor_delay_ms == (5.,5.)
        assert train.action.disturbances.action_steps.eq(5).all() and train.action.delay_legs
        assert train.action.disturbances.ages.shape == (count,7)
        check_direct_gyro(train)
        sampling = sample_spring_resets(train.action)
        train.reset()
        for _ in range(50):
            actions = torch.rand(count, 6, device=train.device) * 2. - 1.
            obs, critic, reward, _, _, history = train.step(actions)
            sim = train.env.sim
            assert all(x.isfinite().all() for x in (obs, critic, reward, history, sim.data.qpos, sim.data.qvel))
            assert not sim.wp_data.overflow.numpy().any()
        biases = train.action._spring_force_bias
        assert biases.shape == (count, 2) and ((biases >= 90.) & (biases <= 155.)).all()
        assert (biases[:, 0] - biases[:, 1]).abs().max() <= 20.
        mid = actual_spring(train, -.02, 0.)
        torch.testing.assert_close(mid, 50. + biases, rtol=0., atol=2e-5)
        assert mid.ge(140.).all() and mid.le(205.).all()
        high = actual_spring(train, -.11, -2.)
        assert high.eq(250.).all()
        report = dict(hip_min_nm=float(hip.min()), hip_max_nm=float(hip.max()), hip_axis_std_nm=hip.std(0).tolist(),
                      spring_bias_min_n=float(biases.min()), spring_bias_max_n=float(biases.max()),
                      spring_side_std_n=biases.std(0).tolist(), spring_at_30mm_min_n=float(mid.min()),
                      spring_at_30mm_max_n=float(mid.max()), spring_peak_n=float(high.max()), nonhip_friction_exact=True,
                      gyro_x_direct_before_sensor_fifo=True, reset_sampling=sampling,
                      rollout_policy_steps=50, rollout_world_steps=50 * count * 10, capacity_overflows=0)
    finally:
        train.close()
    builders = {
        'play': lambda: task_registry.make_env(TASK, env_cfg=cfg, play=True, num_envs=count, seed=SEED)[0],
        'legacy_randomized_evaluation': lambda: FudanEnv(count, seed=SEED, randomized=True, cfg=FudanWalkCfg()),
        'dr_scale_0': lambda: task_registry.make_env(TASK, env_cfg=zero, num_envs=count, seed=SEED)[0],
    }
    nominal = {}
    for name, build in builders.items():
        env = build()
        try:
            nominal[name] = check_nominal(env)
            if name == 'play':
                assert env.disturbance_config.action_delay_ms == (5., 15.)
                assert env.cfg.rewards.scales['action_rate'] == env.cfg.rewards.scales['action_smooth'] == -.01
            if name == 'dr_scale_0':
                assert env.action.disturbances.action_steps.eq(5).all()
                assert env.action.disturbances.ages.eq(env.action.disturbances.nominal).all()
        finally:
            env.close()
    assert nominal['play'] == nominal['legacy_randomized_evaluation'] == nominal['dr_scale_0']
    return report, nominal


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    walk, zero = check_config()
    with patch('torch.optim.Adam.step', side_effect=AssertionError('Physical checks cannot train')):
        actual, nominal = check_gpu(walk, zero, 16)
    report = dict(passed=True, backend='MuJoCo Warp CUDA', num_envs=16, optimizer_updates=0,
                  action_delay_ms=walk.domain_rand.delay_ms_range, sensor_delay_ms=walk.domain_rand.sensor_delay_ms_range,
                  action_rate=walk.rewards.scales['action_rate'], action_smooth=walk.rewards.scales['action_smooth'],
                  config_isolation=['Walk play', 'Step', 'Jump', 'Jump real_handoff', '2027 Wheelleg'],
                  training_gpu=actual, nominal_force_fixture_n=nominal)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
