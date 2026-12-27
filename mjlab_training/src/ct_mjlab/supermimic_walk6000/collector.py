import hashlib
from pathlib import Path

import torch

from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT

DEFAULT = 'logs/mjlab/fudan_ppo_walk/20261221_walk5400_fric_hiphold_to6400_01/model_6000.pt'
SHA = 'cc2757149a5739cc6be34b9f77e4bb2c01b8ca461dd0c36670acb05b5b6260bd'


class Collector:
    def __init__(self, path, device):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA:
            raise ValueError('Unexpected Walk 6000 SHA-256')
        policy, checkpoint = load_policy(path, 'cpu')
        if (checkpoint['contract'] != 'fudan-ppo-walk-physical25-history125-critic144-v1'
                or checkpoint['reset_contract'] != RESET_CONTRACT or checkpoint['iterations'] != 6000):
            raise ValueError('Walk interface mismatch')
        self.policy = policy.requires_grad_(False).to(device)
        self.metadata = {key: checkpoint[key] for key in (
            'contract', 'reset_contract', 'speed_limit', 'control_timing', 'control', 'dr',
            'physical_wheel_model', 'wheel_response', 'command_sampling', 'disturbances', 'terrain')}

    @torch.no_grad()
    def act(self, obs, history):
        return self.policy.act_inference(obs, history)[0]
