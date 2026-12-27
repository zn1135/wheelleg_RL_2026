import argparse
import json
from pathlib import Path

import torch

from ct_mjlab.supermimic_walk6000.stage2 import Adapter, Collector, DEFAULT, Stage2, StageReplay


def check(env, learner):
    fields = env.fields()
    assert env.dt == .01 and env.env.physics_dt == .001 and env.cfg.control.pd_decimation == 5
    if env.clean:
        assert env.collector is None and not hasattr(env, '_roll_antishake') and not hasattr(env, 'damping_steps')
        dr = env.env._fudan_parameters
        mass = env.env.sim.get_default_field('body_mass')[env.action._base_id]
        assert torch.allclose(dr['base_mass'], mass + 3.7)
        assert torch.allclose(dr['com'], dr['com'].new_tensor([.021, 0., 0.]))
        for key, expected in dict(spring_common=122.5, spring_diff=0., ground_friction=.8,
                                  action_delay_ms=10, sensor_delay_ms=0).items():
            assert (fields[key] == expected).all(), key
    else:
        assert learner.warm_error < 1e-6
    replay = StageReplay(env.num_envs, 64, env.device)
    for _ in range(32):
        row = learner.collect(0. if env.clean else 1.)
        replay.append(row)
        if env.clean:
            learner.world.observe(row, replay.train, through_terminal=True)
    initial = {name: value.detach().clone() for name, value in learner.world.state_dict().items()}
    learner.world.requires_grad_(True)
    world_grad = learner.backward('world', learner.world.loss(replay.sample(8, 20)), False)
    learner.optimizers['world'].zero_grad(set_to_none=True)
    loss, states, targets, actions, motions = learner.imagine(row, 24)
    jacobian = torch.stack([torch.autograd.grad(channel.sum(), actions[0], retain_graph=True)[0]
                            for channel in motions[0].unbind(-1)])
    gradient = torch.autograd.grad(loss, actions[0], retain_graph=True)[0]
    assert jacobian[..., [2, 5]].abs().max() == 0 and torch.isfinite(gradient).all() and gradient.norm() > 0
    actor_grad = learner.backward('actor', loss, False)
    critic_grad = learner.backward('critic', learner.critic_loss(states, targets), False)
    assert min(world_grad, actor_grad, critic_grad) > 0
    assert all(not optimizer.state for optimizer in learner.optimizers.values())
    assert all(torch.isfinite(value).all() for module in learner.modules.values()
               for value in module.state_dict().values())
    assert all(torch.equal(value, initial[key]) for key, value in learner.world.state_dict().items())
    clean_frame = learner.terms.frame(env.motion(), env.params(), env.commands, env.action.raw_action)
    return dict(passed=True, clean=env.clean, horizon=24, adam_updates=0, max_action_jacobian=float(jacobian.abs().max()),
                first_action_grad=float(gradient.norm()), warm_error=learner.warm_error,
                actor_grad=actor_grad, critic_grad=critic_grad, world_grad=world_grad,
                motion_only_obs_max=float((env.frame() - clean_frame).abs().max()),
                physical_ranges={key: [float(value.min()), float(value.max())] for key, value in fields.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--init-world')
    parser.add_argument('--clean-baseline', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(71)
    torch.set_num_threads(1)
    clean = args.clean_baseline
    env = Adapter(None if clean else Collector(DEFAULT, 'cuda:0'), 20, 71, 'cuda:0', 'clean' if clean else 'full')
    try:
        report = check(env, Stage2(env, args.init_world, not clean, 3e-4 if clean else 3e-5))
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    finally:
        env.close()


if __name__ == '__main__':
    main()
