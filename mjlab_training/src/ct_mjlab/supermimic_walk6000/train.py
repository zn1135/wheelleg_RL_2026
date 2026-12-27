import argparse
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from torch.utils.tensorboard import SummaryWriter

from . import CAUSAL_CONTRACT, CONTRACT, LEGACY_CAUSAL_CONTRACT
from .buffer import ReplayBuffer
from .collector import Collector, DEFAULT, SHA
from .env_adapter import Adapter, XML_SHA
from .world_model import WorldModel


def load_world(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if (saved['contract'] not in (CONTRACT, CAUSAL_CONTRACT, LEGACY_CAUSAL_CONTRACT)
            or (saved['collector_sha256'], saved['xml_sha256']) != (SHA, XML_SHA)):
        raise ValueError('World checkpoint contract mismatch')
    world = WorldModel(causal=saved['contract'] != CONTRACT).to(device)
    world.contract = saved['contract']
    world.load_state_dict(saved['world'])
    return world.eval().requires_grad_(False), saved['layout']


def run(args, env, directory):
    replay = ReplayBuffer(args.num_envs, args.buffer_steps, args.device)
    if args.eval_only:
        world, layout = load_world(args.eval_only, args.device)
        if args.causal and world.contract not in (CAUSAL_CONTRACT, LEGACY_CAUSAL_CONTRACT):
            raise ValueError('Expected a causal checkpoint')
        if list(layout.items()) != list(env.layout.items()):
            raise ValueError('Parameter order mismatch')
        optimizer = writer = None
    else:
        world = WorldModel(causal=args.causal).to(args.device)
        optimizer = torch.optim.Adam(world.parameters(), lr=args.lr)
        writer = SummaryWriter(str(directory))
    updates = 0
    environment = {key: value for key, value in vars(env.cfg).items() if not key.startswith('_')}
    for key, section in environment.items():
        if isinstance(section, SimpleNamespace):
            environment[key] = {name: value for name, value in vars(section).items() if not callable(value)}
    audit = dict(contract=world.contract, collector_sha256=SHA, xml_sha256=XML_SHA, layout=env.layout,
                 args=vars(args), walk=env.collector.metadata, network=str(world),
                 environment=environment,
                 optimizer='Adam' if optimizer else None, grad_clip=1., save_interval=1000,
                 input_eps=world.inputs.eps, target_eps=world.targets.eps)
    json.dumps(audit, allow_nan=False)
    start = time.monotonic()

    def expired():
        return args.seconds is not None and time.monotonic() - start >= args.seconds

    @torch.no_grad()
    def save(name):
        error = None
        if replay.count >= args.window:
            error = float(world.loss(replay.sample(args.window, args.batch, holdout=True)))
            if not math.isfinite(error):
                raise FloatingPointError('Nonfinite holdout error')
        audit.update(updates=updates, transitions=replay.count * args.num_envs,
                     elapsed_seconds=time.monotonic() - start, holdout_normalized_mse=error)
        if writer:
            if error is not None:
                writer.add_scalar('holdout/normalized_mse', error, updates)
            torch.save(dict(audit, world=world.state_dict(), optimizer_state=optimizer.state_dict()),
                       directory / name)

    try:
        while not expired() and (args.updates is None or updates < args.updates):
            row = env.collect()
            replay.append(row)
            if args.eval_only:
                if replay.count >= max(64, args.window):
                    break
                continue
            world.observe(row, replay.train)
            if replay.count < args.window or expired():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = world.loss(replay.sample(args.window, args.batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(), 1., error_if_nonfinite=True)
            if expired():
                break
            optimizer.step()
            updates += 1
            if updates == 1 or updates % 20 == 0:
                writer.add_scalar('world/normalized_mse', loss.detach().item(), updates)
            if updates % 1000 == 0:
                save(f'world_{updates}.pt')
        save('final.pt')
        with (directory / 'training_audit.json').open('x') as stream:
            json.dump(audit, stream, indent=2, allow_nan=False)
    finally:
        if writer:
            writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-envs', type=int, default=4096)
    parser.add_argument('--buffer-steps', type=int, default=512)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--log-dir', required=True)
    parser.add_argument('--collector', default=DEFAULT)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--eval-only', metavar='WORLD_PT')
    parser.add_argument('--causal', action='store_true')
    args = parser.parse_args()
    if bool(args.eval_only) == (args.seconds is not None or args.updates is not None):
        parser.error('Choose --eval-only WORLD_PT or a positive --seconds and/or --updates budget')
    if (not args.device.startswith('cuda') or args.num_envs < 2 or not 1 <= args.window <= args.buffer_steps
            or any(not math.isfinite(value) or value <= 0 for value in
                   (args.batch, args.lr, args.seconds, args.updates) if value is not None)):
        parser.error('Invalid GPU, dimensions, learning rate or budget')
    directory = Path(args.log_dir)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    env = Adapter(Collector(args.collector, args.device), args.num_envs, args.seed, args.device)
    try:
        run(args, env, directory)
    finally:
        env.close()
