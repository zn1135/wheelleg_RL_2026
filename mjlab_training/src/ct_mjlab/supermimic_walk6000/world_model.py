import torch
from torch import nn

from ct_mjlab.supermimic.motion import delta46, integrate47, invariant_features47
from ct_mjlab.supermimic.networks import RunningNorm, contact_parameters, mlp
from . import CAUSAL_CONTRACT, CONTRACT, LEGACY_CAUSAL_CONTRACT
from .buffer import ReplayBuffer


ACTION_DELAY = 65
HIP_DELAY = slice(69, 73)
WHEEL_LIMIT = 15.  # 原控制器 150 rad/s ÷ 10，保留动作单位。


def limit_wheels(action):
    return torch.cat((action[..., :2], action[..., 2:3].clamp(-WHEEL_LIMIT, WHEEL_LIMIT),
                      action[..., 3:5], action[..., 5:6].clamp(-WHEEL_LIMIT, WHEEL_LIMIT)), -1)


def causal_actions(params, action, action_history, *, legacy=False):
    delay = params[..., ACTION_DELAY:ACTION_DELAY + 1]
    history = action_history.unflatten(-1, (3, 6))
    if legacy:
        current = action.masked_fill(delay >= 10, 0.)
    else:
        # 髋绕开轮端动作队列。只让能在本拍 10 ms 内到达的关节看见当前请求。
        hip = params[..., HIP_DELAY]
        blocked = torch.cat((hip[..., :2] >= 10, delay > 5, hip[..., 2:] >= 10, delay > 5), -1)
        action, history = limit_wheels(action), limit_wheels(history)
        current = action.masked_fill(blocked, 0.)
    # 轮电机延迟 2.713 ms，本拍依次受 -5、0、5 ms 三个 PD 采样影响。
    previous, older, oldest = history.unbind(-2)
    late = torch.where(delay <= 15, previous, older)
    early = torch.where(delay <= 10, previous, older)
    carry = torch.where(delay <= 15, older, oldest)
    if not legacy:
        late = torch.where(delay <= 5, action, late)
        early = torch.where(delay == 0, action, early)
        carry = torch.where(delay <= 5, previous, carry)
    aligned = torch.stack((late, early, carry), -2)
    # 四髋保留三拍历史，轮动作按上面的 PD 时刻对齐。
    combined = torch.cat((history[..., :2], aligned[..., 2:3], history[..., 3:5], aligned[..., 5:]), -1)
    return current, combined.flatten(-2)


class WorldModel(nn.Module):
    def __init__(self, causal=False):
        super().__init__()
        self.contract = CAUSAL_CONTRACT if causal else CONTRACT
        width = 47 + ReplayBuffer.widths['params'] + 6 + 18 + 1
        self.inputs = RunningNorm(width)
        self.targets = RunningNorm(46, eps=1e-4)
        self.net = mlp(width, (512, 512, 256), 46, normalized=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, motion, params, action, action_history, age):
        if self.contract in (CAUSAL_CONTRACT, LEGACY_CAUSAL_CONTRACT):
            action, action_history = causal_actions(params, action, action_history,
                                                    legacy=self.contract == LEGACY_CAUSAL_CONTRACT)
        return torch.cat((invariant_features47(motion), contact_parameters(params),
                          action, action_history, age), -1)

    @torch.no_grad()
    def observe(self, row, train_ids, *, through_terminal=False):
        valid = train_ids if through_terminal else train_ids[~row['done'][train_ids]]
        self.inputs.update(self.features(*(row[key][valid] for key in (
            'motion47', 'params', 'action', 'action_history', 'age'))))
        self.targets.update(delta46(row['motion47'][valid], row['next_motion47'][valid]))

    def forward(self, motion, params, action, action_history, age):
        features = self.features(motion, params, action, action_history, age)
        delta = self.net(self.inputs(features)) * self.targets.std() + self.targets.mean
        return integrate47(motion, delta)

    def rollout(self, rows):
        motion = rows['motion47'][0]
        predictions = []
        for tick in range(len(rows['action'])):
            motion = self(motion, *(rows[key][tick] for key in ('params', 'action', 'action_history', 'age')))
            predictions.append(motion)
        return torch.stack(predictions)

    def loss(self, rows):
        errors = delta46(self.rollout(rows), rows['next_motion47']) / self.targets.std()
        valid = rows['mask'] if 'mask' in rows else rows['done'].cumsum(0) == 0
        return errors[valid].square().mean()
