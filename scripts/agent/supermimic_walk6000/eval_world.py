import argparse
import hashlib
import json
from pathlib import Path

import torch
import warp as wp

from ct_mjlab.supermimic.motion import delta46, invariant_features47
from ct_mjlab.supermimic_walk6000.collector import Collector, DEFAULT, SHA
from ct_mjlab.supermimic_walk6000.env_adapter import Adapter, WHEELS
from ct_mjlab.supermimic_walk6000.train import load_world


def metrics(predicted, target, world):
    errors = delta46(target, predicted)
    groups = dict(root_linear_m_s=predicted[:, 23:26] - target[:, 23:26],
                  root_angular_rad_s=errors[:, 25:28], attitude_deg=errors[:, 3:6].norm(dim=-1).rad2deg(),
                  nonwheel_q=errors[:, 6:22], wheel_rad_s=errors[:, [30, 35]],
                  total_normalized=errors / world.targets.std())
    return {key: dict(mae=float(value.abs().mean()), rmse=float(value.square().mean().sqrt()))
            for key, value in groups.items()}


def heldout(env, world, args):
    for _ in range(40):
        env.collect()
    endpoints = {tick: [] for tick in sorted({1, 8, 24, args.horizon})}
    for _ in range(args.windows):
        sequence = []
        for _ in range(args.horizon):
            sequence.append({key: value[::10].clone() for key, value in env.collect().items()})
        rows = {key: torch.stack([row[key] for row in sequence]) for key in sequence[0]}
        valid = ~rows['done'].any(0)
        if not valid.any():
            continue
        rows = {key: value[:, valid] for key, value in rows.items()}
        predictions = world.rollout(rows)
        for tick, pairs in endpoints.items():
            pairs.append(torch.stack((predictions[tick - 1], rows['next_motion47'][tick - 1])))
    if not endpoints[1]:
        raise RuntimeError('No complete held-out windows')
    result = {}
    for tick, pairs in endpoints.items():
        predicted, target = torch.cat(pairs, 1)
        result[f'H{tick}'] = dict(samples=len(target), **metrics(predicted, target, world))
    return result


def counts(real, predicted, noise):
    eligible = real.abs() > (5 * noise).clamp_min(1e-5)
    visible = predicted.abs() > 1e-5
    correct = int((eligible & visible & (real * predicted > 0)).sum())
    total = int(eligible.sum())
    return dict(valid=real.numel(), eligible=total, correct=correct, accuracy=correct / total if total else None,
                opposite=int((eligible & visible & (real * predicted < 0)).sum()),
                weak=int((eligible & ~visible).sum()), true_near_zero=int((~eligible).sum()),
                spurious_nonzero=int((~eligible & visible).sum()),
                real_abs_med=float(real.abs().median()) if real.numel() else None,
                pred_abs_med=float(predicted.abs().median()) if predicted.numel() else None)


def snapshot(env):
    arrays, tensors, scalars = [], [], []
    visited = set()

    def capture(data):
        if id(data) in visited:
            return
        visited.add(id(data))
        for value in vars(data).values():
            if isinstance(value, wp.array) and value.size:
                arrays.append((value, wp.clone(value)))
            elif hasattr(value, '__dict__') and type(value).__module__.startswith('mujoco_warp'):
                capture(value)

    capture(env.env.sim.wp_data)
    if not arrays:
        raise RuntimeError('Missing Warp state')
    for obj in (env, env.action, env.action.disturbances, env.action.wheel_motor,
                env.robot.data, *env.robot._actuators):
        for key, value in vars(obj).items():
            if isinstance(value, torch.Tensor):
                tensors.append((obj, key, value, value.clone()))
            elif type(value) in (int, float, bool):
                scalars.append((obj, key, value))
    rng = torch.cuda.get_rng_state(env.device)

    def restore():
        for target, saved in arrays:
            wp.copy(target, saved)
        for obj, key, target, saved in tensors:
            target.copy_(saved)
            setattr(obj, key, target)
        for obj, key, value in scalars:
            setattr(obj, key, value)
        torch.cuda.set_rng_state(rng, env.device)

    return restore


def direction(env, world, seed, bins):
    delays = env.action.disturbances.action_steps
    ids = torch.arange(0, env.num_envs, 10, device=env.device)
    delays[ids] = ids.new_tensor(bins)[torch.arange(len(ids), device=env.device) % len(bins)]
    torch.manual_seed(seed)
    env.obs, _, env.frames = env.reset()
    env.action_history.zero_()
    alive = torch.ones_like(ids, dtype=torch.bool)
    for _ in range(40):
        alive &= ~env.collect()['done'][ids]
    restore = snapshot(env)
    return {str(amp): probe_amplitude(env, world, ids, bins, alive, restore, amp) for amp in (.1, .5)}


def probe_amplitude(env, world, ids, bins, alive, restore, amp):
    delays = env.action.disturbances.action_steps
    reference = []
    branches = {}
    for label, wheel, change in [('base', 2, 0.), ('repeat', 2, 0.)] + [
            ((wheel, change), wheel, change) for wheel in WHEELS for change in (-amp, amp)]:
        restore()
        live = alive.clone()
        sequence = []
        for tick in range(3):
            if label == 'base':
                reference.append(env.collector.act(env.obs, env.frames))
            action = reference[tick].clone()
            if tick == 0:
                action[ids, wheel] += change
            row = env.collect(action)
            live &= ~row['done'][ids]
            sequence.append({key: value[ids] for key, value in row.items()})
        rows = {key: torch.stack([row[key] for row in sequence]) for key in sequence[0]}
        if label == 'base':
            baseline = rows
        for key in ('motion47', 'params', 'age', 'action_history'):
            if not torch.equal(rows[key][0], baseline[key][0]):
                raise RuntimeError(f'Unmatched probe initial {key}')
        truth = invariant_features47(rows['next_motion47'])[..., 7]
        prediction = invariant_features47(world.rollout(rows))[..., 7]
        if not torch.isfinite(prediction).all():
            raise FloatingPointError('Nonfinite probe prediction')
        branches[label] = (truth, prediction, live)
    noise = (branches['base'][0] - branches['repeat'][0]).abs()
    result = {}
    for delay in bins:
        group = delays[ids] == delay
        result[delay] = dict(possible=2 * int(group.sum()))
        for tick in (1, 3):
            cases = []
            for wheel in WHEELS:
                plus, minus = branches[wheel, amp], branches[wheel, -amp]
                valid = group & plus[2] & minus[2] & branches['base'][2] & branches['repeat'][2]
                cases.append(torch.stack((plus[0] - minus[0], plus[1] - minus[1], noise))[:, tick - 1, valid])
            result[delay][f'H{tick}'] = counts(*torch.cat(cases, 1))
            if not result[delay][f'H{tick}']['valid']:
                raise RuntimeError(f'No matched cases at {delay} ms')
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--collector', default=DEFAULT)
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=173)
    parser.add_argument('--horizon', type=int, default=24)
    parser.add_argument('--windows', type=int, default=20)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if (args.num_envs < 2 or args.horizon < 24 or args.windows < 1 or output.exists()
            or not args.device.startswith('cuda')):
        parser.error('Need GPU, >=2 environments, horizon >=24, positive windows and new output')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    world, layout = load_world(args.checkpoint, args.device)
    collector = Collector(args.collector, args.device)
    report = dict(contract=world.contract, args=vars(args), collector_sha256=SHA, updates=0, mode='full_dr_only',
                  world_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest())
    env = Adapter(collector, args.num_envs, args.seed, args.device, 'full')
    try:
        if list(layout.items()) != list(env.layout.items()):
            raise ValueError('World parameter layout mismatch')
        report['full'] = heldout(env, world, args)
        report['direction_full_dr_ms'] = {}
        size = (args.num_envs + 9) // 10
        bins = [10, 15, 20]
        for start in range(0, len(bins), size):
            probes = direction(env, world, args.seed, bins[start:start + size])
            for amp, group in probes.items():
                report['direction_full_dr_ms'].setdefault(amp, {}).update(group)
    finally:
        env.close()
    payload = json.dumps(report, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        stream.write(payload)
    print(payload)


if __name__ == '__main__':
    main()
