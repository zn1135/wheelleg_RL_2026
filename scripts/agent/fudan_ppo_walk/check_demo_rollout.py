"""复测平地演示回合。使用实际训练采样、复位、延迟和噪声，冻结两个模型，不执行学习。"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import DEMO_MODE, configure_demo, configure_height_range
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, configure_fudan_plane_rewards, dr_record
from ct_mjlab.fudan_ppo_walk.measurement import gpu_row
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import initialize_rollout


def run(path, output, warmup):
    policy, saved = load_policy(path, 'cuda:0')
    task = 'fudan_ppo_walk'
    cfg, ppo = task_registry.get_cfgs(task)
    configure_dr_scale(cfg, 1.)
    configure_fudan_plane_rewards(cfg)
    configure_height_range(cfg, [.19, .22])
    configure_demo(cfg)
    assert dr_record(cfg) == saved['dr'] and list(cfg.rewards.scales) == saved['reward_names']
    seed = 30021
    torch.manual_seed(seed)
    env, _ = task_registry.make_env(task, env_cfg=cfg, train_cfg=ppo, seed=seed, num_envs=1024, device='cuda:0')
    try:
        assert env.disturbance_config.record() == saved['disturbances']
        assert env.reset_contract == saved['reset_contract'] and env.action.hip_torque_response_enabled
        obs, _, _ = initialize_rollout(env)
        ids = (env.command_mode == DEMO_MODE).nonzero().flatten()
        assert ids.numel() and not env.command_elapsed[ids].any()
        # 记录初态、模型和随机数状态，复测时逐项比较，不只比较种子。
        sim, action = env.env.sim, env.action
        # 同一随机种子的 GPU 零动作热步也可能不同。将两次推理起点固定到第一次热步的状态。
        state = dict(qpos=sim.data.qpos, qvel=sim.data.qvel, qacc=sim.data.qacc,
                     warmstart=sim.data.qacc_warmstart, ctrl=sim.data.ctrl, obs=obs, history=env.history,
                     previous=env.previous, previous_velocity=env.previous_vel, previous_position=env.previous_position,
                     last_sample=action.last_sample_q, sample_velocity=action.sample_velocity,
                     motor_response=action._motor_response_torque, torque=action._torques,
                     hip_fifo=action._hip_torque_fifo, wheel_history=action.wheel_motor.history,
                     wheel_state=action.wheel_motor.state, sensors=action.disturbances.sensors,
                     delayed_actions=action.disturbances.actions, action_history=action._action_history)
        if not warmup:
            warmup.update({name: value.clone() for name, value in state.items()})
        delta = {name: float((state[name][ids] - warmup[name][ids]).abs().max())
                 for name in ('qpos', 'qvel', 'history')}
        for name in ('qpos', 'qvel'):
            state[name].copy_(warmup[name])
        sim.forward()
        env.env.scene.update(dt=0.)
        sim.sense()
        for name, value in state.items():
            value.copy_(warmup[name])
        inputs = dict(**state, ids=ids, commands=env.commands, mode=env.command_mode,
                      elapsed=env.command_elapsed, episode_steps=env.episode_steps,
                      kp=action.kp_scale, kd=action.kd_scale, strength=action.motor_strength,
                      nominal=action.nominal_positions, spring=action._spring_force_bias,
                      hip_delay=action.hip_torque_delays_ms, hip_tau=action.hip_torque_time_constants_ms,
                      action_delay=action.disturbances.action_steps, sensor_delay=action.disturbances.sensor_steps)
        for field in ('body_mass', 'body_inertia', 'body_ipos', 'geom_friction', 'geom_solref', 'dof_frictionloss'):
            inputs[field] = getattr(sim.model, field)
        hashes = {k: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest() for k, v in inputs.items()}
        hashes['rng'] = hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
        print('max warmup differences before restore', delta, flush=True)
        scale = obs.new_tensor(cfg.normalization.command)
        action.record_substeps = True
        rows = [gpu_row(env.env)[ids].unsqueeze(0)]
        commands, mismatch, ended = [], [], []
        with torch.inference_mode():
            for _ in range(1750):
                # 在网络调用前读取真正的输入，检查当前帧和历史末帧。
                cmd = env.commands[ids]
                commands.append(cmd)
                mismatch.append((obs[ids, 6:9] != cmd * scale).any() |
                                (env.history[ids, -19:-16] != obs[ids, 6:9]).any())
                motor, _ = policy.act_inference(obs, env.history)
                obs, _, _, done, _, _ = env.step(motor, auto_reset=False, resample=True)
                ended.append(done[ids])
                rows.append(torch.stack(action.substep_rows)[:, ids])
                if sim.wp_data.overflow.numpy().any():
                    raise RuntimeError('GPU contact/constraint overflow')
        commands = torch.stack(commands)
        assert not torch.stack(mismatch).any()
        assert (commands == env.demo_commands[:, None, :]).all()
        data = torch.cat(rows).cpu().numpy()
        assert data.shape == (17501, len(ids), 18) and np.isfinite(data).all()
        hashes['rng_end'] = hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
        n = saved['iterations']
        np.savez_compressed(output/f'{n}.npz', ids=ids.cpu().numpy(), rows=data, commands=commands[:, 0].cpu().numpy(),
                            done=torch.stack(ended).cpu().numpy(), action_delay=action.disturbances.action_steps[ids].cpu().numpy(),
                            sensor_delay=action.disturbances.sensor_steps[ids].cpu().numpy())
        report = dict(iterations=n, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      seed=seed, environments=env.num_envs, demo_count=len(ids), hashes=hashes,
                      warmup_difference_before_restore=delta,
                      observation_mismatches=0, command_steps=len(commands), optimizer_updates=0,
                      sampling=env.command_sampling, dr=dr_record(cfg))
        (output/f'{n}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(n, len(ids), 'demo episodes checked', flush=True)
        return hashes
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs=2, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No learning')):
        warmup = {}
        first, second = [run(path, args.output, warmup) for path in args.checkpoints]
    assert first == second, [k for k in first if first[k] != second[k]]
    print('Paired inputs verified', flush=True)


if __name__ == '__main__':
    main()
