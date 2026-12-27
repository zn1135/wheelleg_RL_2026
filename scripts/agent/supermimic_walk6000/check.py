import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.supermimic_walk6000.buffer import ReplayBuffer
from ct_mjlab.supermimic_walk6000.collector import Collector, DEFAULT, SHA
from ct_mjlab.supermimic_walk6000.env_adapter import Adapter, XML_SHA, WHEELS
from ct_mjlab.supermimic_walk6000.world_model import ACTION_DELAY, HIP_DELAY, WorldModel, causal_actions


def capacity(device, num_envs, steps):
    before = torch.cuda.memory_allocated(device)
    replay = ReplayBuffer(num_envs, steps, device)
    for storage in replay.data.values():
        storage.zero_()
    torch.cuda.synchronize(device)
    measured = torch.cuda.memory_allocated(device) - before
    theoretical = num_envs * steps * replay.row_bytes
    assert sum(storage.nbytes for storage in replay.data.values()) == theoretical <= measured
    return dict(steps=steps, theoretical_bytes=theoretical, allocated_bytes=measured)


def check_causality(world, row):
    ids = torch.arange(11, device=row['action'].device) % len(row['action'])
    params = row['params'][ids].clone()
    params[:, ACTION_DELAY] = torch.arange(10, 21, device=ids.device)
    history = row['action_history'][ids].clamp(-10, 10).requires_grad_()
    action = row['action'][ids].clamp(-10, 10).requires_grad_()
    current, aligned = causal_actions(params, action, history)
    hips = [0, 1, 3, 4]
    visible = params[:, HIP_DELAY] < 10
    assert torch.equal(current[:, hips], action[:, hips] * visible) and not current[:, WHEELS].any()
    for index, delay in enumerate(range(10, 21)):
        for slot, tick in enumerate((5, 0, -5)):
            lag = (delay - tick + 9) // 10
            assert torch.equal(aligned[index].view(3, 6)[slot, WHEELS],
                               history[index].view(3, 6)[lag - 1, WHEELS])

    # 独立非零读出避免零初始化令任意输入都通过检查，原始权重保持冻结。
    readout = {f'net.{len(world.net) - 1}.weight': torch.randn_like(world.net[-1].weight) * .01}

    def predict(value):
        inputs = (row['motion47'][ids], params, value, history, row['age'][ids])
        return torch.func.functional_call(world, readout, inputs)

    predict(action)
    output = predict(action)
    assert torch.equal(output, predict(action))
    masked = action.detach().clone()
    masked[:, WHEELS] += .5
    masked[:, hips] += .5 * (~visible)
    changed = predict(masked)
    difference = (output - changed).abs().max()
    assert difference == 0 and torch.isfinite(output).all(), difference
    gradients = []
    for channel in output.unbind(-1):
        gradients.append(torch.autograd.grad(channel.sum(), action, retain_graph=True)[0])
    response = torch.stack(gradients).abs().amax(0)
    maximum = response[:, WHEELS].max()
    assert torch.equal(response[:, hips] > 0, visible)
    history_grad = torch.autograd.grad(output.sum(), history)[0].view(-1, 3, 6)
    assert maximum == 0 and torch.isfinite(history_grad).all()
    assert (history_grad[:, :, WHEELS].abs().sum((1, 2)) > 0).all()
    assert not history_grad[6:, 0, WHEELS].any() and not history_grad[:6, 2, WHEELS].any()
    return dict(delay_ms=list(range(10, 21)), max_output_diff=float(difference.detach()),
                max_wheel_jacobian=float(maximum), hip_reachability_matches=True,
                history_grad_max=float(history_grad.abs().max()),
                pd_taps_match=True, nonzero_readout=True)


def check(env, args):
    device = args.device
    policy = env.collector.policy
    assert not policy.training and not any(weight.requires_grad for weight in policy.parameters())
    before = {key: value.clone() for key, value in policy.state_dict().items()}
    assert env.env.physics_dt == .001 and env.dt == .01 and env.cfg.control.pd_decimation == 5
    assert env.cfg.control.decimation == 10 and env.action.cfg.spring_force_limit_n == 250
    assert env.cfg.normalization.clip == 100 and env.action.hip_torque_response_enabled
    fields = env.fields()
    ranges = {}
    for name, low, high in [('ground_friction', .4, 1.2), ('action_delay_ms', 10, 20),
                            ('sensor_delay_ms', 0, 5), ('spring_common', 100, 145), ('spring_diff', -10, 10)]:
        values = fields[name]
        assert ((values >= low) & (values <= high)).all(), name
        ranges[name] = [float(values.min()), float(values.max())]
    assert (fields['wheel_friction'][:, :, 0] == fields['ground_friction'][:, None]).all()
    for key, bounds in [('hip_delay_ms', env.cfg.domain_rand.hip_torque_delay_ms),
                        ('hip_tau_ms', env.cfg.domain_rand.hip_torque_tau_ms)]:
        low, high = fields[key].new_tensor(bounds)[env.action._hip_response_groups].T
        assert ((fields[key] >= low) & (fields[key] <= high)).all()
        ranges[key] = [fields[key].amin(0).tolist(), fields[key].amax(0).tolist()]
    assert env.action._motor_v_adr[WHEELS].tolist() == [8, 13]
    replay = ReplayBuffer(args.num_envs, args.buffer_steps, device)
    world = WorldModel(causal=args.causal).to(device)
    initial = [weight.detach().clone() for weight in world.parameters()]
    max_action = 0.
    boundaries = 0
    valid_count = 0
    expected = torch.zeros_like(env.action_history)
    for tick in range(64):
        if tick == 31:
            env.episode_steps[1] = env.max_episode_length
        action = env.collector.act(env.obs, env.frames)
        assert torch.equal(action, policy.act_inference(env.obs, env.frames)[0])
        row = env.collect(action)
        live = ~row['done']
        assert torch.equal(env.action.raw_action[live], action[live])
        max_action = max(max_action, float(action[live].abs().max()))
        assert torch.equal(row['action_history'], expected)
        expected = torch.cat((action, expected[:, :12]), -1)
        expected[~live] = 0
        assert torch.equal(env.action_history, expected)
        if tick == 31:
            assert row['done'][1] and not row['failure'][1]
            assert not torch.equal(row['next_motion47'][1], env.motion()[1])
        assert all(torch.isfinite(value).all() for value in row.values())
        boundaries += int(row['done'].sum())
        replay.append(row)
        world.observe(row, replay.train)
        valid_count += int(live[replay.train].sum())
    assert max_action > 3 and world.inputs.count == world.targets.count == valid_count
    assert (replay.train % 10 != 0).all() and (replay.holdout % 10 == 0).all()
    batch = replay.sample(8, args.batch)
    assert not batch['done'].any() and torch.equal(batch['next_motion47'][:-1], batch['motion47'][1:])
    loss = world.loss(batch)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(world.parameters(), float('inf'), error_if_nonfinite=True)
    assert norm > 0 and torch.isfinite(loss)
    assert torch.equal(row['params'][:, ACTION_DELAY], env.action.disturbances.action_steps)
    causal = check_causality(world, row) if args.causal else None
    assert all(torch.equal(old, new) for old, new in zip(initial, world.parameters()))
    assert all(torch.equal(before[key].view(torch.uint8), value.view(torch.uint8))
               for key, value in policy.state_dict().items())
    with torch.no_grad():
        holdout = world.loss(replay.sample(24, args.batch, holdout=True))
        assert torch.isfinite(holdout)
    return dict(passed=True, contract=world.contract, causal=causal,
                gpu=torch.cuda.get_device_name(device), args=vars(args), ticks=64,
                transitions=64 * args.num_envs, adam_updates=0, collector_sha256=SHA, xml_sha256=XML_SHA,
                frozen_bitwise=True, walk_metadata=env.collector.metadata, layout=env.layout, ranges=ranges,
                max_abs_action=max_action, raw_action_equal=True, forced_timeout_pre_reset=True,
                history_reset=True, boundaries=boundaries, train_norm_rows=valid_count, intact_windows=True,
                loss=float(loss.detach()), grad_norm=float(norm), holdout_h24_loss=float(holdout),
                row_bytes=replay.row_bytes, recommended_steps=512,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-envs', type=int, default=20)
    parser.add_argument('--buffer-steps', type=int, default=512)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--collector', default=DEFAULT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--output', required=True)
    parser.add_argument('--causal', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or not __debug__:
        raise ValueError('Use a new output and enable assertions')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('Zero updates only')):
        sizes = [capacity(args.device, 4096, steps) for steps in (256, 512)]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(args.device)
        env = Adapter(Collector(args.collector, args.device), args.num_envs, args.seed, args.device)
        try:
            report = check(env, args)
        finally:
            env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(dict(report, capacity_4096=sizes), stream, indent=2, allow_nan=False)
    print('PASS', output)


if __name__ == '__main__':
    main()
