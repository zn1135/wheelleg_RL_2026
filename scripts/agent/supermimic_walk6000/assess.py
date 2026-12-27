"""Walk6000 低速策略的 30 秒 GPU 采集。使用原 SuperMimic 阶段窗口，交给 mjlab.sh accept 评分。"""
import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.fudan_ppo_walk import measurement
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, Collector, evaluation_actor
from ct_mjlab.validation import require_gpu
from scripts.agent.shared.recording import digest, write
from scripts.agent.supermimic.assess_chuanliantui_supermimic import (
    HEIGHT, START, STOP, actor_digest, make_cases, summarize)
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


SECONDS = 30
N = 128
LAYOUT = dict(height=[2, 3], true_velocity=[3, 6], root_linear_velocity_w=[6, 9],
              angular_velocity_xy=[9, 11], yaw_rate_body_z=[11, 12], roll_pitch=[12, 14],
              support=[14, 16], base_contact=[16, 17], weight=[17, 18], applied_command=[18, 21],
              valid=[21, 22], joint_q=[22, 26], yaw=[26, 27], heading_target=[27, 28],
              heading_hold=[28, 29], position_locked=[29, 30])


def commands(device, height=HEIGHT):
    cases = make_cases(96)
    for case in make_cases(32, yaw_rates=(.5, -.5), yaw_acceleration=1.):
        case['env_ids'] = [i + 96 for i in case['env_ids']]
        cases.append(case)
    schedule = torch.zeros(SECONDS * 100, N, 3, device=device)
    schedule[:, :, 2] = height
    time = torch.arange(len(schedule), device=device) * .01
    for case in cases:
        yaw = case['kind'] == 'yaw'
        target = case['yaw_rate'] if yaw else case['speed']
        rate = case['yaw_acceleration'] if yaw else case['acceleration']
        rise = ((time - START) * rate).clamp(0., abs(target))
        fall = ((time - STOP) * rate).clamp(0., abs(target))
        schedule[:, case['env_ids'], int(yaw)] = (rise - fall)[:, None] * float(np.sign(target))
    return cases, schedule


def record(env, policy, model, checkpoint, output, cases, schedule, fixed, sources):
    output.mkdir()
    actor_sha = actor_digest(model)
    checkpoint_sha = digest(checkpoint)
    control = getattr(policy, 'control', None)
    if control is not None:
        control.reset()
    env.enable_support(control is not None)
    assert all(torch.equal(v, fixed[k]) for k, v in initial(env).items())
    origins = env.env.scene.env_origins
    live = torch.ones(N, dtype=torch.bool, device=env.device)
    ends = torch.full((N,), SECONDS * 100, device=env.device, dtype=torch.long)
    failed_at = torch.zeros(N, dtype=torch.int, device=env.device)
    data = env.env.sim.data
    poses = data.qpos.new_empty((len(schedule) + 1, N, 25))
    poses[0] = data.qpos
    trace = poses.new_empty(len(schedule) * 10, N, 30)
    actions = poses.new_empty(len(schedule), N, 6)
    original = measurement.gpu_row
    motors = env.action._motor_q_adr[[0, 1, 3, 4]]
    no_hold = poses.new_zeros(N, 3)

    def sample(raw):
        w, x, y, z = data.qpos[:, 3:7].unbind(1)
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        # Walk6000 没有航向锁定和位置外环，两个开关和未使用的目标均为零。
        return torch.cat((original(raw), env.commands, live[:, None], data.qpos[:, motors],
                          yaw[:, None], no_hold), 1)

    obs, history = env.obs, env.frames
    with patch.object(measurement, 'gpu_row', sample):
        for step, command in enumerate(schedule):
            obs = measurement.update_evaluation_commands(env, command, obs)
            action = policy.act(obs, history).masked_fill(~live[:, None], 0.)
            # 两种策略各自处理输出限幅。保留 Walk 6000 的原动作，统一记录首回合失败。
            obs, _, _, done, _, history = FudanEnv.step(env, action, auto_reset=False, resample=False)
            assert torch.equal(command, env.commands) and torch.equal(action, env.action.raw_action)
            assert len(env.action.substep_rows) == 10
            trace[step*10:(step+1)*10] = torch.stack(env.action.substep_rows)
            actions[step] = action
            poses[step+1] = data.qpos
            first = live & (done | env.failed)
            ends[first] = step + 1
            failed_at[first] = 1 + env.unloaded[first].int() + env.grounded[first].int()
            live &= ~first
            if step % 500 == 0:
                print(output.name, step, 'live', int(live.sum()), flush=True)
    assert not env.env.sim.wp_data.overflow.numpy().any() and torch.isfinite(trace).all()
    assert actor_sha == actor_digest(model) and checkpoint_sha == digest(checkpoint)
    poses[:, :, :3] -= origins
    values = trace.cpu().numpy()
    reasons = [['duration', 'pose_failure', 'unloaded', 'ground_contact'][code] for code in failed_at.tolist()]
    weight = env.weight.cpu().numpy()
    height = float(schedule[0, 0, 2])
    assert torch.all(schedule[:, :, 2] == height)
    summary = summarize(values, LAYOUT, cases, ends.cpu().numpy() * .01, reasons, weight, .001, SECONDS, height)
    np.savez_compressed(output / 'trajectory.npz', values=values, qpos=poses.cpu().numpy(),
                        actions=actions.cpu().numpy(), weight_N=weight, commands=schedule.cpu().numpy(),
                        qpos_time_s=np.arange(len(poses)) * .01, time_s=np.arange(1, len(values)+1) * .001,
                        **{'fixed_' + k: v.cpu().numpy() for k, v in fixed.items()})
    write(output / 'summary.json', dict(**require_gpu(env.device), task='supermimic_walk6000',
          checkpoint=str(checkpoint.resolve()), checkpoint_sha256=checkpoint_sha, actor_sha256=actor_sha,
          trajectory_sha256=digest(output / 'trajectory.npz'), sources=sources, parameter_updates=0,
          layout=LAYOUT, seconds=SECONDS, height_m=height, seed=43, num_envs=N, cases=cases,
          env_spacing_m=env.env.scene.env_spacing,
          policy_dt_s=.01, physics_dt_s=.001, conditions='clean_low_cmd', summary=summary))
    print(output.name, 'survived', summary['survived'], 'balanced', summary['final_balanced'], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--walk6000', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, help='Also replay the pre-resume policy on the same GPU snapshot')
    parser.add_argument('--height', type=float, choices=(.186, .22, HEIGHT), default=HEIGHT)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    sources = {}
    for line in args.sources.read_text().splitlines():
        expected, name = line.split('  ', 1)
        if digest(root / name) != expected:
            raise ValueError('Source mismatch: ' + name)
        sources[name] = expected
    for name in ('scripts/agent/supermimic_walk6000/assess.py',
                 'scripts/agent/supermimic/assess_chuanliantui_supermimic.py',
                 'scripts/agent/shared/recording.py', 'mjlab_training/src/ct_mjlab/validation.py'):
        sources[name] = digest(root / name)
    for name in sources:
        target = args.output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
    torch.set_num_threads(1)
    torch.manual_seed(43)
    cases, schedule = commands('cuda:0', args.height)
    write(args.output / 'plan.json', dict(seed=43, seconds=SECONDS, start_s=START, stop_s=STOP,
          height=args.height, cases=cases, contact='base > 1 N or nonwheel > 20% weight in any 1ms sample',
          baseline=digest(args.baseline) if args.baseline else None,
          checkpoint=digest(args.checkpoint), walk6000=digest(args.walk6000)))
    env = Adapter(None, N, 43, 'cuda:0', 'clean', low_cmd=True)
    try:
        assert env.env.physics_dt == .001 and env.dt == .01 and env.env.sim.data.qpos.is_cuda
        # 只延长评估时限以覆盖 30 秒。关闭自动复位，不改变姿态和接触失败规则。
        env.max_episode_length = len(schedule) + 1
        env.action.record_substeps = True
        measurement.update_evaluation_commands(env, schedule[0], env.obs)
        env.frames.view(N, 5, 25)[:, :, 6:9] = env.obs[:, None, 6:9]
        fixed, restore = initial(env), snapshot(env)
        reference = Collector(args.walk6000, env.device)
        policy = evaluation_actor(args.checkpoint, env.device)
        models = [('reference', reference, reference.policy, args.walk6000)]
        if args.baseline:
            baseline = evaluation_actor(args.baseline, env.device)
            models.append(('baseline', baseline, baseline, args.baseline))
        models.append(('candidate', policy, policy, args.checkpoint))
        for name, p, model, path in models:
            restore()
            record(env, p, model, path, args.output / name, cases, schedule, fixed, sources)
        assert all(digest(root / name) == h for name, h in sources.items())
    finally:
        env.close()


if __name__ == '__main__':
    main()
