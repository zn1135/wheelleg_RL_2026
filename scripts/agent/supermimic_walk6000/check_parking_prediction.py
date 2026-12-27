"""固定零指令，比较真实闭环、重放同动作、想象闭环的短时速度。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.supermimic.networks import ACTION_CLIP
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, CLEAN_CONTRACT, HEIGHT_CONTRACT, evaluation_actor
from ct_mjlab.supermimic_walk6000.walk_terms import WalkTerms
from ct_mjlab.supermimic_walk6000.world_model import WorldModel


def predict(start, world, terms, actor, actions=None):
    if actor.control is not None:
        actor.control.state = start['control'].clone()
    state, params, age = start['motion'], start['params'], start['age']
    frames, history = start['frames'], start['history']
    rows, chosen = [], []
    for i in range(24):
        action = actor.act(frames[:, -25:], frames) if actions is None else actions[i]
        end = world(state, params, action, history, age + i)
        if not torch.isfinite(end).all():
            raise FloatingPointError('Nonfinite prediction')
        # 同 WalkTerms.reward，速度取根位置在一拍内的差分并转换到机体系。
        velocity = quat_apply_inverse(end[:, 3:7], (end[:, :3] - state[:, :3]) / terms.dt)
        rows.append(torch.stack((velocity[:, 0], end[:, 28], end[:, 2], end[:, 23:25].norm(dim=1)), 1))
        chosen.append(action)
        obs = terms.frame(end, params, start['command'], action).clamp(-100., 100.)
        frames = torch.cat((frames[:, 25:], obs), 1)
        history = torch.cat((action, history[:, :12]), 1)
        state = end
    return torch.stack(rows), torch.stack(chosen)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(379)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert saved['contract'] in (CLEAN_CONTRACT, HEIGHT_CONTRACT) and saved['args']['clean_low_cmd']
    env = Adapter(None, 128, 379, 'cuda:0', 'clean', low_cmd=True)
    try:
        env.enable_support(saved['contract'] == HEIGHT_CONTRACT)
        actor = evaluation_actor(args.checkpoint, env.device)
        world = WorldModel(causal=True).to(env.device).eval()
        assert saved['world_contract'] == world.contract and list(saved['layout'].items()) == list(env.layout.items())
        world.load_state_dict(saved['world'])
        terms = WalkTerms(env)
        cmd = env.commands.new_zeros((env.num_envs, 3))
        cmd[:, 2] = .26
        obs = update_evaluation_commands(env, cmd, env.obs)
        env.history.view(-1, 5, 25)[:, :, 6:9] = obs[:, None, 6:9]
        history = env.action_history.clone()
        live = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        rows, actions = [], []
        for tick in range(324):
            if tick == 300:
                start = dict(motion=env.motion(), params=env.params(), history=history.clone(),
                             frames=env.history.clone(), age=env.episode_steps[:, None].float(), command=cmd)
                if actor.control is not None:
                    start['control'] = actor.control.state.clone()
            action = actor.act(obs, env.history).masked_fill(~live[:, None], 0.)
            obs, _, _, done, _, _ = env.step(action, auto_reset=False, resample=False)
            assert torch.equal(cmd, env.commands) and torch.equal(env.action.raw_action, action)
            live &= ~done
            history = torch.cat((action, history[:, :12]), 1)
            if tick >= 300:
                rows.append(torch.stack((env.linear[:, 0], env.angular[:, 2], env.height,
                                         env.env.sim.data.qvel[:, :2].norm(dim=1)), 1))
                actions.append(action)
        assert not env.env.sim.wp_data.overflow.numpy().any()
        truth, raw = torch.stack(rows), torch.stack(actions)
        assert raw.abs().max() <= ACTION_CLIP and torch.isfinite(truth).all()
        real_action, _ = predict(start, world, terms, actor, raw)
        closed, predicted_action = predict(start, world, terms, actor)
        assert torch.equal(raw[0, live], predicted_action[0, live])
        report = dict(n=env.num_envs, valid=int(live.sum()), seed=379, updates=0, command=[0, 0, .26],
                      start_time_s=3., checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      channels=['vx_m_s', 'yaw_rad_s', 'height_m', 'horizontal_speed_m_s'])
        if live.any():
            for key, value in [('measured', truth), ('same_actions', real_action), ('closed_loop', closed)]:
                report[key] = {str(k): dict(mean=value[k-1, live].mean(0).tolist(),
                                            mae=(value[k-1, live] - truth[k-1, live]).abs().mean(0).tolist())
                               for k in (1, 8, 24)}
            report['measured_peak_m_s'] = float(truth[:, live, 3].max())
        np.savez_compressed(args.output / 'data.npz', **{k:v.cpu().numpy() for k,v in
            dict(**start, live=live, actual=truth, same=real_action, predicted=closed, actions=raw,
                 predicted_action=predicted_action).items()})
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print('complete', report['valid'], 'of', report['n'])
    finally:
        env.close()


if __name__ == '__main__':
    main()
