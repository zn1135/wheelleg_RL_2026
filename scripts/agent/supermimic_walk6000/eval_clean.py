import argparse
import hashlib
import json
from pathlib import Path

import torch

from ct_mjlab.supermimic_walk6000.stage2 import Adapter, evaluation_actor
from scripts.agent.motion.assess import phase_verdict
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def initial(env):
    data = env.env.sim.data
    return dict(qpos=data.qpos.clone(), qvel=data.qvel.clone(), params=env.params(),
                obs=env.obs.clone(), frames=env.frames.clone(), commands=env.commands.clone(),
                wrench=env.action.disturbances.episode_wrench.clone(),
                sensors=env.action.disturbances.sensors.clone(), actions=env.action.disturbances.actions.clone())


def rollout(env, policy, start):
    for key, value in initial(env).items():
        if not torch.equal(value, start[key]):
            raise RuntimeError(f'Initial mismatch: {key}')
    # 新策略沿用训练时的失败判据，每次从同一起点重建轮载计数。旧模型保留原协议。
    if getattr(policy, 'bounded', False):
        control = getattr(policy, 'control', None)
        if control is not None:
            control.reset()
        env.enable_support(control is not None)
    else:
        env.support = None
    obs, frames = env.obs, env.frames
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows = []
    for _ in range(700):
        action = policy.act(obs, frames).masked_fill(~alive[:, None], 0.)
        obs, _, reward, done, _, frames = env.step(action, auto_reset=False, resample=False)
        pitch = env.gravity[:, 0].clamp(-1., 1.).asin().rad2deg()
        speed = env.env.sim.data.qvel[:, :2].norm(dim=1)
        rows.append(torch.cat((alive[:, None], done[:, None], reward[:, None], env.linear[:, :1],
                               env.angular[:, 2:3], speed[:, None], pitch[:, None], env.height[:, None],
                               env.commands, action), -1))
        alive = alive & ~done
    trace = torch.stack(rows)
    if not torch.isfinite(trace).all() or not (trace[:, :, 8:11] == start['commands']).all():
        raise RuntimeError('Invalid trace or changed command')
    return trace.cpu()


def subset_metrics(trace, mask, complete, passed, selected):
    valid = mask & complete
    subset = trace[selected][:, valid]
    metrics = dict(count=int(mask.sum()), completed=int(valid.sum()), passed=int(passed[mask].sum()))
    if valid.any():
        pitch_peaks = subset[:, :, 6].abs().max(0).values
        horiz_peaks = subset[:, :, 5].max(0).values
        metrics.update(
            vx_mae=float((subset[:, :, 3] - subset[:, :, 8]).abs().mean()),
            yaw_mae=float((subset[:, :, 4] - subset[:, :, 9]).abs().mean()),
            pitch_peak=float(pitch_peaks.max()),
            horizontal_peak=float(horiz_peaks.max()),
            complete_pitch_lt10=int((pitch_peaks < 10.).sum()),
            median_pitch_peak=float(pitch_peaks.median()),
            median_horizontal_peak=float(horiz_peaks.median()),
        )
    return metrics


def score(trace):
    complete = ~trace[:, :, 1].bool().any(0)
    parking = (trace[0, :, 8:10] == 0).all(1)
    walking = trace[0, :, 8].abs() >= .2
    selected = torch.arange(len(trace)) >= 200
    passed = []
    for index, sample in enumerate(trace.transpose(0, 1).numpy()):
        verdict = phase_verdict(vx=sample[:, 3], yaw=sample[:, 4], horizontal_speed=sample[:, 5],
                                pitch_deg=sample[:, 6], vx_target=sample[0, 8], yaw_target=sample[0, 9],
                                selected=selected.numpy(), valid=sample[:, 0].astype(bool),
                                complete=complete[index].item(), parking=parking[index].item(),
                                command_vx=sample[:, 8], command_yaw=sample[:, 9])
        passed.append(verdict['passed'])
    passed = torch.tensor(passed)
    result = dict(
        completed=int(complete.sum()),
        passed=int(passed.sum()),
        mean_return=float((trace[:, :, 2] * trace[:, :, 0]).sum(0).mean()),
        mean_alive_s=float(trace[:, :, 0].sum(0).mean() * .01),
        max_abs_action=float(trace[:, :, 11:].abs().max()),
        moving=subset_metrics(trace, ~parking, complete, passed, selected),
        walking_vx_ge_02=subset_metrics(trace, walking, complete, passed, selected),
        parking=subset_metrics(trace, parking, complete, passed, selected),
    )
    return result, complete, passed


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--low-cmd', action='store_true')
    parser.add_argument('--seed', type=int, default=173)
    parser.add_argument('--num-envs', type=int, default=512)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    env = Adapter(None, args.num_envs, args.seed, 'cuda:0', 'clean', low_cmd=args.low_cmd)
    report = dict(
        seed=args.seed,
        mode='clean_low_cmd' if args.low_cmd else 'clean',
        num_envs=args.num_envs,
        updates=0,
        contract=None,
        protocol='fixed reset commands, response 2s, measure 5s, no autoreset, diagnostic',
        command_ranges=dict(
            velocity_initial=env.cfg.commands.velocity_initial,
            velocity_max=env.cfg.commands.velocity_max,
            yaw_range=list(env.cfg.commands.yaw_range),
            stop_speed_range=list(env.cfg.commands.stop_speed_range),
        ),
        checkpoint_sha256={},
        collector_sha256=None,
        world_init=None,
        columns='alive done reward vx yaw horizontal pitch_deg height cmd_vx cmd_yaw cmd_height action[6]',
    )
    traces = {}
    try:
        start = initial(env)
        restore = snapshot(env)
        max_vx_cmd = float(start['commands'][:, 0].abs().max())
        max_yaw_cmd = float(start['commands'][:, 1].abs().max())
        report['observed_cmd_abs_max'] = dict(vx=max_vx_cmd, yaw=max_yaw_cmd)
        if args.low_cmd:
            assert max_vx_cmd <= .5 + 1e-6 and max_yaw_cmd <= .5 + 1e-6
        for name in args.checkpoints:
            path = args.run_dir / name
            label = Path(name).stem
            report['checkpoint_sha256'][label] = hashlib.sha256(path.read_bytes()).hexdigest()
            saved = torch.load(path, map_location='cpu', weights_only=True)
            contract = saved['contract']
            if not saved['args'].get('clean_baseline') or bool(saved['args'].get('clean_low_cmd')) != args.low_cmd:
                raise ValueError('Clean evaluation command range differs from training')
            if report['contract'] not in (None, contract):
                raise ValueError('Evaluate each policy contract separately')
            report['contract'] = contract
            actor = evaluation_actor(path, 'cuda:0')
            restore()
            traces[label] = rollout(env, actor, start)
            report[label], _, _ = score(traces[label])
            print(label, json.dumps(report[label]), flush=True)
        report['initial_equal'] = True
        torch.save(dict(initial={key: value.cpu() for key, value in start.items()}, **traces),
                   args.output.parent / 'paired_traces.pt')
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    finally:
        env.close()


if __name__ == '__main__':
    main()
