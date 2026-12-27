import torch


class ReplayBuffer:
    widths = dict(motion47=47, next_motion47=47, params=82, action=6, action_history=18, age=1)
    row_bytes = 4 * sum(widths.values()) + 2

    def __init__(self, num_envs, steps, device):
        self.steps, self.count = steps, 0
        self.device = device
        ids = torch.arange(num_envs, device=device)
        self.train = ids[ids % 10 != 0]
        self.holdout = ids[::10]
        shape = (steps, num_envs)
        self.data = {key: torch.empty(*shape, width, device=device, dtype=torch.float32)
                     for key, width in self.widths.items()}
        for key in ('done', 'failure'):
            self.data[key] = torch.empty(shape, device=device, dtype=torch.bool)

    def append(self, row):
        for key, storage in self.data.items():
            storage[self.count % self.steps].copy_(row[key])
        self.count += 1

    def sample(self, window, batch, holdout=False, *, through_terminal=False):
        ids = self.holdout if holdout else self.train
        first = max(0, self.count - self.steps)
        draws = batch if through_terminal else batch * 2
        starts = torch.randint(first, self.count - window + 1, (draws,), device=self.device)
        envs = ids[torch.randint(len(ids), starts.shape, device=self.device)]
        times = (starts + torch.arange(window, device=self.device)[:, None]) % self.steps
        if through_terminal:
            # 与参考版 sample_windows 一致，包含失败这一步，屏蔽此窗口中其后的所有步。
            rows = {key: value[times, envs] for key, value in self.data.items()}
            done = rows['done']
            rows['mask'] = torch.cat((torch.ones_like(done[:1]), ~done[:-1]), 0).cumprod(0).bool()
            return rows
        valid = (~self.data['done'][times, envs].any(0)).nonzero().flatten()
        if not len(valid):
            raise RuntimeError('No intact rollout windows in sample')
        selected = valid[torch.arange(batch, device=self.device) % len(valid)]
        return {key: value[times[:, selected], envs[selected]] for key, value in self.data.items()}
