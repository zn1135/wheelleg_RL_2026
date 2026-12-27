"""检查冻结速度反馈策略的接口与复位。行为须另用真实 GPU 轨迹验收。"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from ct_mjlab.supermimic_walk6000.height_start import HeightStart, WheelFeedback
from ct_mjlab.supermimic_walk6000.stage2 import LIMITED_CONTRACT, evaluation_actor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error('Requires assertions and a new report')
    device = 'cuda:0'
    source = evaluation_actor(args.source, device)
    policy = evaluation_actor(args.checkpoint, device)
    control = policy.control
    assert type(source.control) is HeightStart and type(control) is WheelFeedback
    assert all(torch.equal(v, source.state_dict()[k]) for k, v in policy.state_dict().items())
    assert not any(p.requires_grad for p in policy.parameters())
    control.reset()
    obs = torch.zeros(4, 25, device=device)
    obs[:, 5], obs[:, 8] = -1., 1.1
    obs[:, 6] = torch.tensor([1., -1., 1., -1.], device=device)
    # 同向欠速、反向欠速、轮子打滑与静止。左右轮轴符号相反。
    obs[:, 15] = torch.tensor([.25, -.25, -.25, 0.], device=device)
    obs[:, 18] = -obs[:, 15]
    frames = obs.repeat(1, 5)
    saved_obs, saved_frames = obs.clone(), frames.clone()
    last = torch.zeros(4, device=device)
    limited = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['contract'] == LIMITED_CONTRACT
    for tick in range(400):
        action = policy.act(obs, frames)
        assert torch.isfinite(action).all() and action.abs().max() <= 3.
        assert torch.equal(obs, saved_obs) and torch.equal(frames, saved_frames)
        assert (control.state[:, 4] - last).abs().max() <= .020001
        last = control.state[:, 4].clone()
        if tick == 0:
            increment = .00051 if limited else .0024
            assert torch.allclose(control.bias, obs.new_tensor([increment, -increment, 0., 0.]))
            assert torch.equal(action, source.act(obs, frames))
            first = action
    assert torch.allclose(control.bias, torch.tensor([.2, -.2, 0., 0.], device=device))
    state, bias = control.state.clone(), control.bias.clone()
    done = torch.tensor([True, False, False, True], device=device)
    control.reset(done)
    for x, old in ((control.state, state), (control.bias, bias)):
        assert not x[done].any() and torch.equal(x[~done], old[~done])
    # 上一方向的补偿不能留到反向起步或零速。
    obs[:, 6].neg_()
    obs[2:, 6] = 0.
    policy.act(obs, frames)
    assert not control.bias.any()
    control.reset()
    assert control.state is None and control.bias is None
    assert torch.equal(first, policy.act(saved_obs, frames))
    report = dict(passed=True, device=torch.cuda.get_device_name(), updates=0, same_weights=True,
                  partial_reset=True, input_unchanged=True, reversed_and_stopped=True,
                  source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    with args.output.open('x') as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == '__main__':
    main()
