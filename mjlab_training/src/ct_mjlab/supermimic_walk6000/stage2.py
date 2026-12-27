import argparse
import hashlib
import math
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from ct_mjlab.supermimic.motion import delta46, invariant_features47
from ct_mjlab.supermimic.networks import ACTION_CLIP, RunningNorm, contact_parameters, mlp
from ct_mjlab.fudan_ppo_walk.contract import make_network
from ct_mjlab.rsl_rl.algorithms.symmetry import mirror_action, mirror_obs
from . import CAUSAL_CONTRACT, LEGACY_CAUSAL_CONTRACT
from .buffer import ReplayBuffer
from .collector import Collector, DEFAULT, SHA
from .env_adapter import Adapter
from .height_start import HeightStart, WheelFeedback
from .train import load_world
from .walk_terms import WalkTerms
from .world_model import WorldModel

CONTRACT = 'walk6000-supermimic-causalhist3-actor-bptt-v1'
CLEAN_CONTRACT = 'walk6000-supermimic-support-hip-wheel-v2'
HEIGHT_CONTRACT = 'walk6000-supermimic-height-start-v3'
FEEDBACK_CONTRACT = 'walk6000-supermimic-height-start-wheel-feedback-v1'
LIMITED_CONTRACT = 'walk6000-supermimic-height-start-wheel-feedback-v2'
WORLD_SHA = '70c6e86a2ab8fb3ee9cd1c0e83ac04094f3e6f45beadda3b4a786a36777dc374'


def collector_fraction(step, updates, initial, minimum, num_envs):
    scheduled = initial + (minimum - initial) * min(step, updates - 1) / max(1, updates - 1)
    count = max(math.ceil(minimum * num_envs), min(num_envs - 1, round(scheduled * num_envs)))
    return count / num_envs


class StageReplay(ReplayBuffer):
    widths = dict(ReplayBuffer.widths, command=3, frames=125, velocity=6, parking=1, trim=1)
    row_bytes = 4 * sum(widths.values()) + 2


class Actor(nn.Module):
    def __init__(self, bounded=False, height_start_cfg=None):
        super().__init__()
        self.bounded = bounded
        self.control = HeightStart(height_start_cfg) if height_start_cfg is not None else None
        self.net = mlp(150, (256, 128), 6, normalized=True)
        if self.control is not None:
            # 复用本机左右镜像的轴向与符号，索引只生成一次，不增加可训练参数。
            for name, mapping in [('obs', mirror_obs(torch.arange(1., 26.))),
                                  ('act', mirror_action(torch.arange(1., 7.)))]:
                self.register_buffer(name+'_index', mapping.abs().long()-1, persistent=False)
                self.register_buffer(name+'_sign', mapping.sign(), persistent=False)

    def forward(self, obs, history):
        x = torch.cat((obs, history), -1)
        if self.control is None:
            return self.net(x)
        # 对同一网络的原观测与镜像观测求对称输出，抑制收腿后的单侧偏航。
        mirror = x.view(-1, 6, 25).index_select(-1, self.obs_index) * self.obs_sign
        a, b = self.net(torch.cat((x, mirror.flatten(1)))).chunk(2)
        return .5 * (a + b.index_select(-1, self.act_index) * self.act_sign)

    @torch.no_grad()
    def act(self, obs, history):
        if self.control is not None:
            obs, history, trim = self.control.prepare(obs, history)
        action = self(obs, history)
        if self.control is not None:
            action = self.control.correct(action, trim)
        return action.clamp(-ACTION_CLIP, ACTION_CLIP) if self.bounded else action


class WalkActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.encoder = deepcopy(policy.encoder).requires_grad_(True)
        self.actor = deepcopy(policy.actor).requires_grad_(True)

    def forward(self, obs, history):
        return self.actor(torch.cat((obs, self.encoder(history)), -1))

    @torch.no_grad()
    def act(self, obs, history):
        return self(obs, history)


def evaluation_actor(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    clean = saved['args'].get('clean_baseline', False)
    feedback = saved['contract'] in (FEEDBACK_CONTRACT, LIMITED_CONTRACT)
    if feedback and saved.get('inference_only') is not True:
        raise ValueError('Wheel feedback requires a frozen inference policy')
    height_start = feedback or saved['contract'] == HEIGHT_CONTRACT
    bounded = height_start or saved['contract'] == CLEAN_CONTRACT
    if height_start and (not saved['args'].get('clean_low_cmd') or not saved.get('height_start_cfg')):
        raise ValueError('Missing height/start policy configuration')
    if bounded and (not clean or saved['world_contract'] != CAUSAL_CONTRACT
                    or saved['args'].get('init_walk6000_actor')):
        raise ValueError('Incompatible support policy')
    version = (saved['contract'] if height_start else CLEAN_CONTRACT if bounded else CONTRACT)
    expected = (version, None, None) if clean else (CONTRACT, WORLD_SHA, SHA)
    if (saved['contract'], saved['world_init'], saved['collector']) != expected:
        raise ValueError('Stage 2 policy contract mismatch')
    actor = (WalkActor(make_network()) if saved['args'].get('init_walk6000_actor')
             else Actor(bounded, saved['height_start_cfg'] if height_start else None))
    if feedback:
        actor.control = WheelFeedback(saved['height_start_cfg'], limited=saved['contract'] == LIMITED_CONTRACT)
    actor.to(device)
    actor.load_state_dict(saved['actor'])
    return actor.eval().requires_grad_(False)


class PrivilegedCritic(nn.Module):
    def __init__(self):
        super().__init__()
        width = 47 + ReplayBuffer.widths['params'] + 3 + 125
        self.norm = RunningNorm(width, eps=.01)
        self.net = mlp(width, (256, 128), 1, normalized=True)

    @staticmethod
    def features(motion, params, command, frames):
        return torch.cat((invariant_features47(motion), contact_parameters(params), command, frames), -1)

    @torch.no_grad()
    def observe(self, motion, params, command, frames):
        values = self.features(motion, params, command, frames)
        flat = values.reshape(-1, values.shape[-1])
        valid = torch.isfinite(flat).all(-1)
        if valid.any():
            self.norm.update(flat[valid])

    def forward(self, motion, params, command, frames):
        return self.net(self.norm(self.features(motion, params, command, frames)))


class Stage2:
    def __init__(self, env, path, warm=False, actor_lr=3e-4, privileged_critic=False, grad_value_clip=0.,
                 height_start=False):
        if height_start and not env.low_cmd:
            raise ValueError('Height/start training requires clean low-speed mode')
        if env.clean:
            if path or warm or env.collector is not None:
                raise ValueError('Clean run requires scratch initialization without teacher')
            env.enable_support(height_start)
            self.world = WorldModel(causal=True).to(env.device)
        else:
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != WORLD_SHA:
                raise ValueError('Unexpected initial world SHA-256')
            self.world, layout = load_world(path, env.device)
            if self.world.contract != LEGACY_CAUSAL_CONTRACT or list(layout.items()) != list(env.layout.items()):
                raise ValueError('Expected Walk 6000 v2 causal layout')
        self.env = env
        self.contract = HEIGHT_CONTRACT if height_start else CLEAN_CONTRACT if env.clean else CONTRACT
        self.warmup_updates = 0
        self.terms = WalkTerms(env)
        self.actor = (WalkActor(env.collector.policy) if warm
                      else Actor(env.clean, getattr(env, 'height_start_cfg', None)).to(env.device))
        self.control = getattr(self.actor, 'control', None)
        self.warm_error = None
        if warm:
            generator = torch.Generator(device=env.device).manual_seed(71)
            obs, history = [torch.randn(128, width, device=env.device, generator=generator) for width in (25, 125)]
            self.warm_error = float((self.actor.act(obs, history) - env.collector.act(obs, history)).abs().max())
            if not self.warm_error < 1e-6:
                raise ValueError('Walk 6000 actor mismatch')
        self.privileged_critic = privileged_critic
        self.grad_value_clip = grad_value_clip
        self.critic = (PrivilegedCritic() if privileged_critic
                       else mlp(125, (256, 128), 1, normalized=True)).to(env.device)
        self.modules = dict(world=self.world, actor=self.actor, critic=self.critic)
        rates = dict(world=3e-4 if env.clean else 3e-5, actor=actor_lr, critic=3e-4)
        self.optimizers = {name: torch.optim.Adam(module.parameters(), lr=rates[name])
                           for name, module in self.modules.items()}
        self.order = torch.randperm(env.num_envs, device=env.device)

    def checkpoint(self, args, updates, transitions):
        return dict(contract=self.contract, collector=None if self.env.clean else SHA,
                    support_cfg=getattr(self.env, 'support_cfg', None),
                    stability_cfg=self.terms.stability_cfg,
                    height_start_cfg=getattr(self.env, 'height_start_cfg', None),
                    world_init=None if self.env.clean else WORLD_SHA, warm_error=self.warm_error,
                    world_contract=self.world.contract, layout=self.env.layout, args=vars(args),
                    actor_updates=updates, critic_updates=updates, warmup_updates=self.warmup_updates,
                    world_updates=self.warmup_updates + updates * args.world_updates,
                    transitions=transitions, order=self.order,
                    optimizers={name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
                    **{name: module.state_dict() for name, module in self.modules.items()})

    def restore(self, path, world_updates):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        # v2 到 v3 只增加可确定复位的控制状态，三个网络和优化器的张量结构不变。
        migrate = self.control is not None and saved['contract'] == CLEAN_CONTRACT
        if migrate and (not saved['args'].get('clean_low_cmd') or not saved.get('stability_cfg')):
            raise ValueError('Expected a complete low-speed stability checkpoint')
        if self.control is not None and not migrate and saved.get('height_start_cfg') != self.env.height_start_cfg:
            raise ValueError('Height/start configuration mismatch')
        expected = (CLEAN_CONTRACT if migrate else self.contract,
                    None if self.env.clean else SHA, None if self.env.clean else WORLD_SHA,
                    self.world.contract)
        if ((saved['contract'], saved['collector'], saved['world_init'], saved['world_contract']) != expected
                or list(saved['layout'].items()) != list(self.env.layout.items())
                or saved.get('support_cfg') != getattr(self.env, 'support_cfg', None)):
            raise ValueError('Stage 2 checkpoint contract mismatch')
        # 旧存档没有这组奖励，沿用原网络及优化器。新存档再续训时必须匹配。
        if 'stability_cfg' in saved and saved['stability_cfg'] != self.terms.stability_cfg:
            raise ValueError('Stage 2 stability reward mismatch')
        if set(saved.get('optimizers', {})) != set(self.optimizers):
            raise ValueError('Missing Adam states; refusing to reset optimizers')
        updates = saved['actor_updates']
        warmup = saved.get('warmup_updates', 0)
        if (saved['critic_updates'] != updates or saved['world_updates'] != warmup + updates * world_updates
                or saved['order'].shape != self.order.shape):
            raise ValueError('Incompatible update counts or environment count')
        for name, optimizer in self.optimizers.items():
            state = saved['optimizers'][name]['state']
            expected = saved[name + '_updates']
            if expected and (len(state) != len(list(self.modules[name].parameters()))
                             or any(int(item['step']) != expected or 'exp_avg' not in item
                                    or 'exp_avg_sq' not in item for item in state.values())):
                raise ValueError(f'Incomplete Adam state: {name}')
        for name, module in self.modules.items():
            module.load_state_dict(saved[name])
            self.optimizers[name].load_state_dict(saved['optimizers'][name])
        self.order.copy_(saved['order'])
        self.warmup_updates = warmup
        if self.control is not None:
            self.control.reset()
        return updates, saved['transitions']

    @torch.no_grad()
    def collect(self, mix, exploration_std=.1):
        env = self.env
        count = env.num_envs if mix == 1 else min(env.num_envs - 1, round(mix * env.num_envs))
        teacher = self.order < count
        obs, frames, trim = env.obs, env.frames, env.obs.new_zeros(env.num_envs, 1)
        if self.control is not None:
            obs, frames, trim = self.control.prepare(obs, frames)
        student = self.actor(obs, frames)
        if self.control is not None:
            student = self.control.correct(student, trim)
        noisy = student + exploration_std * torch.randn_like(student)
        action = noisy if env.clean else torch.where(teacher[:, None], env.collector.act(env.obs, env.frames), noisy)
        # 与原版一样，先叠加探索噪声，后对执行及回放的六路动作统一限幅。
        limit = ACTION_CLIP if env.clean else 100.
        action = action.clamp(-limit, limit)
        context = dict(command=env.commands.clone(), frames=frames.clone(), trim=trim,
                       velocity=env.velocity.clone(), parking=(torch.zeros_like(env.episode_steps) if env.clean
                                                              else env.damping_steps)[:, None].clone())
        row = env.collect(action)
        if self.control is not None:
            self.control.reset(row['done'])
        return dict(**row, **context)

    @torch.no_grad()
    def update_world_norm(self, row, train_ids, rate):
        keys = ('motion47', 'params', 'action', 'action_history', 'age')
        valid = ~row['done'][train_ids]
        for key in (*keys, 'next_motion47'):
            valid &= torch.isfinite(row[key][train_ids]).all(-1)
        ids = train_ids[valid]
        inputs = self.world.features(*(row[key][ids] for key in keys))
        targets = delta46(row['motion47'][ids], row['next_motion47'][ids])
        finite = torch.isfinite(inputs).all(-1) & torch.isfinite(targets).all(-1)
        inputs, targets = inputs[finite], targets[finite]
        if not len(inputs):
            return
        for norm, values in ((self.world.inputs, inputs), (self.world.targets, targets)):
            variance, mean = torch.var_mean(values, dim=0, unbiased=False)
            # 合并两组分布时保留均值漂移引起的方差，沿用 RunningNorm.std 的下限。
            shift = mean - norm.mean
            norm.var.lerp_(variance + (1 - rate) * shift.square(), rate)
            norm.mean.lerp_(mean, rate)
            if not (torch.isfinite(norm.mean).all() and torch.isfinite(norm.var).all()):
                raise FloatingPointError('Nonfinite world normalization')

    def imagine(self, start, horizon, excess_penalty=0., excess_limit=6., tracking_scale=1.,
                dense_vx=0., dense_yaw=0.):
        if horizon < 8:
            raise ValueError('Causal horizon must be >= 8')
        self.world.requires_grad_(False)
        self.critic.requires_grad_(False)
        motion, params, history, frames, command, velocity = (
            start[key] for key in ('motion47', 'params', 'action_history', 'frames', 'command', 'velocity'))
        parking = start['parking'][:, 0].long()
        if self.control is not None:
            trim = start['trim']
        states, rewards, discounts, motions, actions = [frames], [], [], [], []
        critic_motions = [motion]
        for tick in range(horizon):
            limit = ACTION_CLIP if self.env.clean else 100.
            action = self.actor(frames[:, -25:], frames)
            if self.control is not None:
                action = self.control.correct(action, trim)
            action = action.clamp(-limit, limit)
            endpoint = self.world(motion, params, action, history, start['age'] + tick)
            valid = ((endpoint[:, 2] > 0.) & (endpoint[:, 2] < 1.5)
                     & (endpoint[:, 23:26].norm(dim=-1) < 25.)
                     & (endpoint[:, 26:29].norm(dim=-1) < 60.)
                     & (endpoint.abs().amax(dim=-1) < 1000.))
            endpoint = torch.where(valid[:, None], endpoint, motion.detach())
            reward, terms, survival, parking = self.terms.reward(
                motion, endpoint, params, command, action, history, velocity, parking,
                dense_vx=dense_vx, dense_yaw=dense_yaw)
            if tracking_scale != 1.:
                tracking = (terms['tracking_lin_vel'] + terms['tracking_lin_vel_enhance']
                            + terms['tracking_ang_vel'] + terms['tracking_ang_vel_enhance'])
                reward = reward + (tracking_scale - 1.) * tracking
            if excess_penalty:
                reward = reward - excess_penalty * (action.abs() - excess_limit).clamp_min(0).square().mean(-1)
            obs = self.terms.frame(endpoint, params, command, action).clamp(-100, 100)
            if self.control is not None:
                obs, trim = self.control.advance(obs, frames[:, -19:-18], trim)
            frames = torch.cat((frames[:, 25:], obs), -1)
            # 保留计算图，当前动作在后续控制拍才进入轮电机。
            history = torch.cat((action, history[:, :12]), -1)
            velocity = endpoint[:, self.terms.motor_v]
            motion = endpoint
            states.append(frames)
            rewards.append(torch.where(valid, reward, -torch.ones_like(reward)))
            discounts.append(.99 * survival * valid)
            actions.append(action)
            motions.append(endpoint)
            critic_motions.append(endpoint)
        states = torch.stack(states)
        if self.privileged_critic or self.terms.stability_cfg is not None:
            motion_seq = torch.stack(critic_motions)
        if self.terms.stability_cfg is not None:
            # 同参考版先展开轨迹，再批量计算奖励，策略和价值网络使用同一份回报。
            rewards = torch.stack(rewards) + sum(self.terms.stability(motion_seq, command).values())
        if self.privileged_critic:
            params_seq = params.unsqueeze(0).expand(horizon + 1, -1, -1)
            cmd_seq = command.unsqueeze(0).expand(horizon + 1, -1, -1)
            values = self.critic(motion_seq, params_seq, cmd_seq, states).squeeze(-1)
            critic_states = (motion_seq[:-1].detach(), params_seq[:-1].detach(),
                             cmd_seq[:-1].detach(), states[:-1].detach())
        else:
            values = self.critic(states).squeeze(-1)
            critic_states = states[:-1].detach()
        objective = values[-1]
        target = objective.detach()
        targets = []
        for tick in reversed(range(horizon)):
            objective = rewards[tick] + discounts[tick] * objective
            target = rewards[tick].detach() + discounts[tick].detach() * (
                .05 * values[tick + 1].detach() + .95 * target)
            targets.append(target)
        return -objective.mean(), critic_states, torch.stack(targets[::-1]), actions, motions

    def critic_loss(self, states, targets):
        self.critic.requires_grad_(True)
        if self.privileged_critic:
            motion_seq, params_seq, cmd_seq, frame_seq = states
            with torch.no_grad():
                self.critic.observe(motion_seq, params_seq, cmd_seq, frame_seq)
            pred = self.critic(motion_seq, params_seq, cmd_seq, frame_seq).squeeze(-1)
        else:
            pred = self.critic(states).squeeze(-1)
        return (pred - targets).square().mean()

    def backward(self, name, loss, update, grad_value_clip=None):
        if not torch.isfinite(loss):
            raise FloatingPointError(name)
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.modules[name].parameters(), 1., error_if_nonfinite=True)
        clip = self.grad_value_clip if grad_value_clip is None else grad_value_clip
        if clip > 0.:
            nn.utils.clip_grad_value_(self.modules[name].parameters(), clip)
        if update:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        return float(norm)

    def fit_world(self, replay, args):
        self.world.requires_grad_(True)
        for _ in range(args.world_updates):
            world_loss = self.world.loss(replay.sample(8, args.batch, through_terminal=self.env.clean))
            self.backward('world', world_loss, True)
        return world_loss

    def iteration(self, replay, args):
        world_loss = self.fit_world(replay, args)
        start = {key: value[0] for key, value in replay.sample(1, args.batch).items()}
        loss, states, targets, _, _ = self.imagine(
            start, args.horizon, args.action_excess_penalty, args.action_excess_limit,
            args.imagination_tracking_scale, args.imagination_dense_vx_weight,
            args.imagination_dense_yaw_weight)
        norm = self.backward('actor', loss, True)
        critic_loss = self.critic_loss(states, targets)
        self.backward('critic', critic_loss, True)
        return dict(world=world_loss.item(), actor=loss.item(), critic=critic_loss.item(), actor_grad=norm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--init-world')
    parser.add_argument('--clean-baseline', action='store_true')
    parser.add_argument('--clean-low-cmd', action='store_true')
    parser.add_argument('--height-start', action='store_true', help='Use closed-chain height trim and bounded vx reference')
    parser.add_argument('--privileged-critic', action='store_true')
    parser.add_argument('--grad-value-clip', type=float, default=0.)
    parser.add_argument('--init-walk6000-actor', action='store_true')
    parser.add_argument('--actor-lr', type=float, help='Override saved Actor LR; defaults to 3e-4 on fresh runs')
    parser.add_argument('--action-excess-penalty', type=float, default=0.)
    parser.add_argument('--action-excess-limit', type=float, default=6.)
    parser.add_argument('--imagination-tracking-scale', type=float, default=1.)
    parser.add_argument('--imagination-dense-vx-weight', type=float, default=0.)
    parser.add_argument('--imagination-dense-yaw-weight', type=float, default=0.)
    parser.add_argument('--exploration-std', type=float, default=.1)
    parser.add_argument('--save-interval', type=int, default=500)
    parser.add_argument('--resume', help='Restore models and Adam; --actor-updates is the cumulative target')
    parser.add_argument('--log-dir', required=True)
    parser.add_argument('--actor-updates', type=int, required=True)
    parser.add_argument('--seconds', type=float, help='Maximum time for collection and learning, including warmup')
    parser.add_argument('--wm-only-iters', type=int, default=0, help='World-only iterations before fresh clean actor training')
    parser.add_argument('--world-updates', type=int, choices=(2, 3, 4), default=2)
    parser.add_argument('--world-norm-ema', type=float, default=0.)
    parser.add_argument('--num-envs', type=int, default=4096)
    parser.add_argument('--buffer-steps', type=int, default=256)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--horizon', type=int, default=12)
    parser.add_argument('--collector-mix', type=float, default=.8)
    parser.add_argument('--collector-mix-min', type=float, default=0.)
    parser.add_argument('--collector-decay-steps', type=int, help='Reach minimum at this cumulative Actor step')
    parser.add_argument('--seed', type=int, default=71)
    args = parser.parse_args()
    if args.seconds is not None and not 0 < args.seconds < math.inf:
        parser.error('Expected positive finite training seconds')
    if args.wm_only_iters < 0 or (args.wm_only_iters and (args.resume or not args.clean_baseline)):
        parser.error('World-only warmup requires a fresh clean run')
    if not all(0 <= value < math.inf for value in (args.imagination_dense_vx_weight,
                                                   args.imagination_dense_yaw_weight)):
        parser.error('Dense tracking weights must be finite and nonnegative')
    if not 0 <= args.imagination_tracking_scale < math.inf or not 0 <= args.exploration_std < math.inf:
        parser.error('Tracking scale and exploration std must be finite and nonnegative')
    if not 0 <= args.grad_value_clip < math.inf:
        parser.error('Grad value clip must be finite and nonnegative')
    if args.clean_low_cmd and not args.clean_baseline:
        parser.error('--clean-low-cmd requires --clean-baseline')
    if args.height_start and not args.clean_low_cmd:
        parser.error('--height-start requires --clean-low-cmd')
    if args.clean_baseline:
        if args.init_world or args.init_walk6000_actor or args.world_norm_ema:
            parser.error('Clean baseline uses no pretrained models or EMA')
        args.collector_mix = args.collector_mix_min = 0.
    elif not args.init_world:
        parser.error('Full DR requires --init-world')
    if args.actor_lr is not None and (not math.isfinite(args.actor_lr) or args.actor_lr <= 0):
        parser.error('Invalid actor learning rate')
    if (not 0 <= args.action_excess_penalty < math.inf or not 0 < args.action_excess_limit < math.inf
            or args.save_interval < 1):
        parser.error('Invalid excess penalty, limit or save interval')
    if not 0 <= args.world_norm_ema < 1:
        parser.error('--world-norm-ema must be in [0, 1)')
    if (min(args.horizon, args.buffer_steps) < 8 or args.num_envs < 2
            or min(args.actor_updates, args.batch) < 1
            or (args.collector_decay_steps is not None and args.collector_decay_steps < 2)
            or not 0 <= args.collector_mix_min <= args.collector_mix < 1
            or math.ceil(args.collector_mix_min * args.num_envs) >= args.num_envs):
        parser.error('Need horizon/buffer >=8, >=2 envs, positive budget/batch and mix in [0,1)')
    directory = Path(args.log_dir)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    collector = None if args.clean_baseline else Collector(DEFAULT, 'cuda:0')
    env = Adapter(collector, args.num_envs, args.seed, 'cuda:0',
                  'clean' if args.clean_baseline else 'full', low_cmd=args.clean_low_cmd)
    try:
        learner = Stage2(env, args.init_world, args.init_walk6000_actor, args.actor_lr or 3e-4,
                         privileged_critic=args.privileged_critic, grad_value_clip=args.grad_value_clip,
                         height_start=args.height_start)
        start, prior = learner.restore(args.resume, args.world_updates) if args.resume else (0, 0)
        # Adam 恢复时也加载旧学习率，显式覆盖不重置动量。
        if args.actor_lr is not None:
            for group in learner.optimizers['actor'].param_groups:
                group['lr'] = args.actor_lr
        args.actor_lr = learner.optimizers['actor'].param_groups[0]['lr']
        if start >= args.actor_updates:
            parser.error('Cumulative target already reached')
        replay = StageReplay(args.num_envs, args.buffer_steps, env.device)

        def save(filename, updates):
            torch.save(learner.checkpoint(args, updates, prior + replay.count * args.num_envs),
                       directory / filename)

        def mix_at(step):
            return collector_fraction(step if args.collector_decay_steps else step - start,
                                      args.collector_decay_steps or args.actor_updates - start,
                                      args.collector_mix, args.collector_mix_min, args.num_envs)

        if env.clean and not args.resume:
            save('initial.pt', 0)
        began = time.monotonic()
        deadline = began + args.seconds if args.seconds else math.inf
        completed, reserve = start, 5.
        warmup_mix = mix_at(start) if args.resume or env.clean else 1.
        for _ in range(min(32, args.buffer_steps)):
            if time.monotonic() >= deadline:
                break
            row = learner.collect(warmup_mix, args.exploration_std)
            replay.append(row)
            if env.clean:
                learner.world.observe(row, replay.train, through_terminal=True)
        high_world_streak = 0
        action_peaks, done_rates, command_errors, unloaded = [], [], [], []
        with SummaryWriter(str(directory)) as writer:
            for index in range(args.wm_only_iters):
                if time.monotonic() + reserve >= deadline:
                    break
                row = learner.collect(0., args.exploration_std)
                replay.append(row)
                learner.world.observe(row, replay.train, through_terminal=True)
                world_loss = learner.fit_world(replay, args)
                learner.warmup_updates += args.world_updates
                writer.add_scalar('warmup/world', world_loss.item(), index + 1)
                if (index + 1) % 100 == 0:
                    print(f'warmup={index+1} world={learner.warmup_updates} actor=0 '
                          f'elapsed={time.monotonic()-began:.1f}s loss={world_loss.item():.5g}', flush=True)
            if args.wm_only_iters:
                save('warmup.pt', 0)
            for step in range(start, args.actor_updates):
                tick_start = time.monotonic()
                if tick_start + reserve >= deadline:
                    break
                mix = mix_at(step)
                row = learner.collect(mix, args.exploration_std)
                replay.append(row)
                if env.clean:
                    learner.world.observe(row, replay.train, through_terminal=True)
                elif args.world_norm_ema:
                    learner.update_world_norm(row, replay.train, args.world_norm_ema)
                if time.monotonic() + reserve >= deadline:
                    break
                metrics = learner.iteration(replay, args)
                completed = step + 1
                reserve = max(reserve, 2. * (time.monotonic() - tick_start))
                action_peaks.append(row['action'].abs().max())
                done_rates.append(row['done'].float().mean())
                if env.clean:
                    unloaded.append(env.unloaded.float().mean())
                measured = torch.stack((env.linear[:, 0], env.angular[:, 2]), dim=1)
                command_errors.append((env.commands[:, :2] - measured).abs().mean(0))
                if (step + 1) % 20 == 0:
                    metrics['max_abs_action'] = torch.stack(action_peaks).max().item()
                    metrics['done_rate'] = torch.stack(done_rates).mean().item()
                    if unloaded:
                        metrics['unloaded_rate'] = torch.stack(unloaded).mean().item()
                        unloaded.clear()
                    errors = torch.stack(command_errors).mean(0)
                    metrics['mean_abs_cmd_err'] = errors.mean().item()
                    metrics['vx_mae'], metrics['yaw_mae'] = errors.tolist()
                    print(f'actor={completed} elapsed={time.monotonic()-began:.1f}s '
                          f'world_loss={metrics["world"]:.5g} done={metrics["done_rate"]:.5g} '
                          f'unloaded={metrics.get("unloaded_rate", 0.):.5g} '
                          f'vx_mae={metrics["vx_mae"]:.4f} yaw_mae={metrics["yaw_mae"]:.4f}', flush=True)
                    command_errors.clear()
                    action_peaks.clear()
                    done_rates.clear()
                for key, value in dict(metrics, collector_mix=mix).items():
                    if not math.isfinite(value):
                        raise FloatingPointError(key)
                    writer.add_scalar('stage2/' + key, value, step + 1)
                high_world_streak = high_world_streak + 1 if metrics['world'] > 500 else 0
                if high_world_streak >= 10:
                    save('stopped.pt', step + 1)
                    raise FloatingPointError('10 consecutive stage2/world values above 500')
                if (step + 1) % args.save_interval == 0:
                    save(f'stage2_{step + 1}.pt', step + 1)
                    writer.flush()
            save('final.pt', completed)
            print(f'finished actor={completed} elapsed={time.monotonic()-began:.2f}s', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
