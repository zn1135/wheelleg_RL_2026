import json
import time

import torch

from ct_mjlab.supermimic_walk6000.env_adapter import walk_config
from ct_mjlab.supermimic_walk6000.walk_terms import dense_tracking


def main():
    cfg = walk_config(None)
    dt = cfg.sim.dt * cfg.control.decimation
    assert dt == .01
    start = time.perf_counter()
    command = torch.tensor([[2., 4.], [-2., -4.], [0., 10.], [0., 0.]])
    actual = torch.zeros_like(command, requires_grad=True)
    error = (command - actual).square()
    names = ('tracking_lin_vel', 'tracking_ang_vel')
    scales = cfg.rewards.scales
    narrow = (torch.exp(-error / cfg.rewards.tracking_sigma)
              * actual.new_tensor([scales[name] for name in names]) * dt).clamp(-dt, dt)
    enhanced = ((torch.exp(-error / cfg.rewards.tracking_enhance_sigma) - 1.)
                * actual.new_tensor([scales[name + '_enhance'] for name in names]) * dt).clamp(-dt, dt)
    original = (narrow + enhanced).sum(-1)
    dense = dense_tracking(command, actual[:, 0], actual[:, 1], dt, .5, .1)
    gradients = {}
    for name, reward in [('narrow', narrow), ('original', original), ('dense', dense),
                         ('combined', original + dense)]:
        grad = torch.autograd.grad(reward.sum(), actual, retain_graph=True)[0]
        assert torch.isfinite(grad).all()
        gradients[name] = grad
    assert gradients['narrow'][0].abs().max() < 1e-7
    torch.testing.assert_close(gradients['dense'], actual.new_tensor(
        [[.005, .001], [-.005, -.001], [0., .001], [0., 0.]]), rtol=1e-6, atol=1e-9)
    assert (gradients['combined'][0] > 0).all()
    print(json.dumps(dict(passed=True, elapsed_seconds=time.perf_counter() - start,
                          command=command.tolist(), gradients={key: value.tolist()
                          for key, value in gradients.items()}), allow_nan=False))


if __name__ == '__main__':
    main()
