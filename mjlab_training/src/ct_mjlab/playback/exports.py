"""Read task-identified 25+125 deployment exports alongside the original checkpoints."""
import json
from types import SimpleNamespace

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import JumpRunner
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import wheel_physics
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.fudan_ppo_walk.contract import CONTRACT, RESET_CONTRACT
from .plant import sha


def read_export(path):
    data = json.loads(path.with_name('interface.json').read_text())
    if data.get('onnx_sha256') != sha(path) or data.get('reset_contract') != RESET_CONTRACT:
        raise ValueError('Wrong ONNX hash or history contract')
    if data['contract'] == JumpRunner.contract:
        cfg = data['jump_config']
        if (cfg['version'] != data['jump_recipe'] or cfg['control'] != data['control']
                or cfg['normalization']['command'] != data['command_scale']):
            raise ValueError('Jump interface does not match the exported configuration')
        sim = SimpleNamespace(**cfg['sim'])
        data.update(task='fudan_ppo_jump', physical_wheel_model=wheel_physics.record(sim.wheel_model),
                    wheel_response=response_record(SimpleNamespace(sim=sim)))
        return data
    check = json.loads(path.with_name('export-check.json').read_text())
    if (data['contract'] != CONTRACT or check.get('task') not in ('fudan_ppo_down', 'fudan_ppo_step')
            or any(check[k] != data[k] for k in ('contract', 'reset_contract', 'control_timing', 'training_control',
                'checkpoint_sha256', 'onnx_sha256', 'checkpoint_iterations', 'physical_wheel_model', 'wheel_response'))):
        raise ValueError('Expected a matching task-specific Step or Down export receipt')
    # 这些导出文件只记录四个增益，缩放和零位沿用该任务的 25+125 控制约定。
    timing = {key.removesuffix('_s'):value for key,value in data['control_timing'].items()}
    control = dict(vars(FudanWalkCfg().control), **data['training_control'])
    control.update(decimation=round(timing['policy_dt']/timing['physics_dt']),
                   pd_decimation=round(timing['pd_dt']/timing['physics_dt']))
    data.update(task=check['task'], recipe=check['recipe'], iterations=check['checkpoint_iterations'],
                control_timing=timing, control=control)
    return data


class ExportActor:
    """Single-world distribution from the exact ONNX file. Physics always runs on CUDA."""
    def __init__(self, path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        io = self.session.get_inputs() + self.session.get_outputs()
        if [(x.name, x.shape, x.type) for x in io] != [
            ('obs', [1, 25], 'tensor(float)'), ('obs_history', [1, 125], 'tensor(float)'),
            ('actions', [1, 6], 'tensor(float)')]:
            raise ValueError('Unexpected ONNX input/output contract')

    def act_inference(self, obs, history):
        if len(obs) != 1:
            raise ValueError('Use one world for this fixed-size ONNX export')
        values = dict(obs=obs.cpu().numpy(), obs_history=history.cpu().numpy())
        action, = self.session.run(['actions'], values)
        if not np.isfinite(action).all():
            raise FloatingPointError('Non-finite ONNX action')
        return torch.as_tensor(action, device=obs.device), None
