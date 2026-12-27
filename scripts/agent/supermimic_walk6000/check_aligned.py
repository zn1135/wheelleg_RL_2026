import argparse
import json
from pathlib import Path
import tempfile

import torch

from ct_mjlab.supermimic_walk6000.stage2 import Adapter, PrivilegedCritic, Stage2, StageReplay, evaluation_actor
from scripts.agent.supermimic_walk6000.check import check_causality


def check(env, learner):
    fields = env.fields()
    assert env.clean and env.low_cmd
    assert env.dt == .01 and env.env.physics_dt == .001 and env.cfg.control.pd_decimation == 5
    assert env.cfg.commands.velocity_initial == .5 and env.cfg.commands.velocity_max == .5
    assert env.cfg.commands.yaw_range == [-.5, .5] and env.cfg.commands.stop_speed_range == [.1, .5]
    assert env.speed_limit == .5
    assert isinstance(learner.critic, PrivilegedCritic)
    assert learner.critic.norm.mean.shape == (257,)
    assert learner.grad_value_clip == .1

    replay = StageReplay(env.num_envs, 64, env.device)
    max_vx_cmd, max_yaw_cmd = 0., 0.
    for _ in range(32):
        row = learner.collect(0., exploration_std=.2)
        max_vx_cmd = max(max_vx_cmd, float(row['command'][:, 0].abs().max()))
        max_yaw_cmd = max(max_yaw_cmd, float(row['command'][:, 1].abs().max()))
        replay.append(row)
        learner.world.observe(row, replay.train, through_terminal=True)
    assert max_vx_cmd <= .5 + 1e-6 and max_yaw_cmd <= .5 + 1e-6, (max_vx_cmd, max_yaw_cmd)

    initial_world = {name: value.detach().clone() for name, value in learner.world.state_dict().items()}
    learner.world.requires_grad_(True)
    world_grad = learner.backward('world', learner.world.loss(replay.sample(8, 20)), False)
    world_max_elem = max(float(p.grad.abs().max()) for p in learner.world.parameters() if p.grad is not None)
    assert world_max_elem <= .1 + 1e-6, world_max_elem
    learner.optimizers['world'].zero_grad(set_to_none=True)

    loss, states, targets, actions, motions = learner.imagine(row, 24)
    assert isinstance(states, tuple) and len(states) == 4
    jacobian = torch.stack([torch.autograd.grad(channel.sum(), actions[0], retain_graph=True)[0]
                            for channel in motions[0].unbind(-1)])
    gradient = torch.autograd.grad(loss, actions[0], retain_graph=True)[0]
    assert jacobian[..., [1, 2, 4, 5]].abs().max() == 0
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    # 零初始化的最后一层会让所有导数恰好为零，另用非零读出检查实际可见性。
    causal = check_causality(learner.world, row)

    actor_grad = learner.backward('actor', loss, False)
    actor_max_elem = max(float(p.grad.abs().max()) for p in learner.actor.parameters() if p.grad is not None)
    assert actor_max_elem <= .1 + 1e-6, actor_max_elem

    critic_loss = learner.critic_loss(states, targets)
    norm_count = float(learner.critic.norm.count)
    assert norm_count > 0
    critic_grad = learner.backward('critic', critic_loss, False)
    critic_max_elem = max(float(p.grad.abs().max()) for p in learner.critic.parameters() if p.grad is not None)
    assert critic_max_elem <= .1 + 1e-6, critic_max_elem

    assert min(world_grad, actor_grad, critic_grad) > 0
    assert all(not optimizer.state for optimizer in learner.optimizers.values())
    assert all(torch.isfinite(value).all() for module in learner.modules.values()
               for value in module.state_dict().values())
    assert all(torch.equal(value, initial_world[key]) for key, value in learner.world.state_dict().items())

    # Round-trip checkpoint check (including PrivilegedCritic RunningNorm buffers)
    args = argparse.Namespace(
        init_world=None, clean_baseline=True, clean_low_cmd=True, privileged_critic=True,
        grad_value_clip=.1, exploration_std=.2, init_walk6000_actor=False, world_updates=4,
    )
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = Path(folder) / 'roundtrip.pt'
        torch.save(learner.checkpoint(args, 0, 0), tmp_path)
        other = Stage2(env, None, False, 3e-4, privileged_critic=True, grad_value_clip=.1)
        u, tr = other.restore(tmp_path, 4)
        assert u == 0 and tr == 0
        assert torch.equal(other.critic.norm.count, learner.critic.norm.count)
        assert torch.equal(other.critic.norm.mean, learner.critic.norm.mean)
        assert torch.equal(other.critic.norm.var, learner.critic.norm.var)
        actor = evaluation_actor(tmp_path, env.device)
        assert torch.equal(actor.act(env.obs, env.frames), learner.actor.act(env.obs, env.frames))

    return dict(
        passed=True,
        clean=True,
        low_cmd=True,
        privileged_critic=True,
        critic_input_dim=257,
        critic_norm_count=norm_count,
        grad_value_clip=.1,
        exploration_std=.2,
        horizon=24,
        adam_updates=0,
        max_vx_cmd=max_vx_cmd,
        max_yaw_cmd=max_yaw_cmd,
        causal=causal, max_blocked_jacobian=float(jacobian[..., [1, 2, 4, 5]].abs().max()),
        first_action_grad=float(gradient.norm()),
        world_grad=world_grad,
        actor_grad=actor_grad,
        critic_grad=critic_grad,
        world_max_elem=world_max_elem,
        actor_max_elem=actor_max_elem,
        critic_max_elem=critic_max_elem,
        checkpoint_roundtrip=True,
        physical_ranges={key: [float(value.min()), float(value.max())] for key, value in fields.items()},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(71)
    torch.set_num_threads(1)
    env = Adapter(None, 20, 71, 'cuda:0', 'clean', low_cmd=True)
    try:
        learner = Stage2(env, None, False, 3e-4, privileged_critic=True, grad_value_clip=.1)
        report = check(env, learner)
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps({k: v for k, v in report.items() if k != 'physical_ranges'}, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
