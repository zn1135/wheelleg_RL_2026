"""Export the pinned Jump 5500 encoder and actor to a new directory."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT

JUMP_SHA = 'cc152c4ad34e7f757192ae6e55bcc992c44426953336bf39571d9d7c455b4481'
WALK_SHA = '81becccf64d36ae317de064e8310c3e60608c81abf402a2735d1c992d10b9269'
WALK_ONNX_SHA = '630551558fdf5cff38302f7b79625cf66722b55fd3d43d50152be944ca7acdeb'
JETSON = Path('deployment/H7_RL/RL_Jetson_Nona/rl-ynzz_33')
PINNED_EXPORTER = JETSON / 'policy6838-stage/scripts/export_jump5200.py'
WALK_STAGE = JETSON / 'walk-sysid-antishake4000-5dd191a-stage'
INPUTS = {'obs':[1,25], 'obs_history':[1,125]}
OUTPUT = {'actions':[1,6]}
JUMP_SCALE = [3.0,.25,5.0]
ATOL, RTOL = 2e-5, 1e-5


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def walk_interface(walk):
    stage = json.loads((WALK_STAGE/'model/interface.json').read_text())
    require(stage['checkpoint_sha256'] == WALK_SHA and stage['onnx_sha256'] == WALK_ONNX_SHA
            and sha(WALK_STAGE/'model/policy.onnx') == WALK_ONNX_SHA, 'Walk stage identity differs')
    require(stage['checkpoint_iterations'] == walk['iterations'] == 4000, 'Expected Walk 4000')
    require(stage['contract'] == walk['contract'], 'Walk stage contract differs')
    require(stage['reset_contract'] == walk['reset_contract'] == RESET_CONTRACT, 'Walk reset contract differs')
    require(stage['input'] == INPUTS and stage['output'] == OUTPUT, 'Walk stage tensor interface differs')
    require(stage['control_timing'] == {f'{k}_s': v for k,v in walk['control_timing'].items()},
            'Walk stage timing differs')
    require(stage['training_control'] == {k:walk['control'][k] for k in stage['training_control']},
            'Walk stage gains differ')
    return stage


def run(jump_path, walk_path, output):
    require(sha(jump_path) == JUMP_SHA, 'Unexpected Jump checkpoint SHA-256')
    require(sha(walk_path) == WALK_SHA, 'Unexpected Walk checkpoint SHA-256')
    torch.set_num_threads(1)
    full_jump, jump = load_jump_policy(jump_path,'cpu')
    walk = torch.load(walk_path,map_location='cpu',weights_only=False)
    require(jump['contract'] == 'fudan-jump-physical25-history125-v1' and jump['iterations'] == 5500
            and jump['command_scale'] == JUMP_SCALE, 'Unexpected Jump checkpoint contract, rounds or command scale')
    require(jump['jump_recipe'] == 'fudan-jump-wheel-peak-additive-v6' and jump['dr_scale'] == 1.0,
            'Unexpected Jump recipe or DR scale')
    require(jump['jump_config']['domain_rand']['scale_base_inertia_for_added_mass']
            and jump['jump_config']['rewards']['scales']['wheel_peak_gain'] == 64.0,
            'Expected the shared plant and additive wheel-height reward')
    stage = walk_interface(walk)
    for key in ('control','control_timing','reset_contract'):
        require(jump[key] == walk[key], f'Jump / Walk {key} differs')
    walk_scale = list(FudanWalkCfg.normalization.command)
    require(walk_scale == [2.0,.25,5.0], 'Unexpected Walk command scaling')

    spec = importlib.util.spec_from_file_location('archived_jump_export', PINNED_EXPORTER)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    network = reference.Policy(jump['model_state_dict']).eval()
    generator = torch.Generator().manual_seed(5500)
    obs = torch.randn(256,25,generator=generator)
    history = torch.randn(256,125,generator=generator)
    path = output/'policy.onnx'
    torch.onnx.export(network,(obs[:1],history[:1]),path,dynamo=False,opset_version=17,
                      input_names=list(INPUTS),output_names=list(OUTPUT))
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    require([(x.domain,x.version) for x in graph.opset_import] == [('',17)], 'Wrong ONNX opset')
    require(sum(node.op_type=='Elu' for node in graph.graph.node)==5, 'Wrong encoder/actor activations')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    require(session.get_providers() == ['CPUExecutionProvider'], 'Unexpected ONNXRuntime provider')
    for args, expected_io in ((session.get_inputs(),INPUTS),(session.get_outputs(),OUTPUT)):
        require({item.name:item.shape for item in args} == expected_io
                and all(item.type=='tensor(float)' for item in args),'Wrong tensor names, dimensions or data types')
    with torch.inference_mode():
        expected = network(obs,history).numpy()
        checkpoint_actions = full_jump.act_inference(obs,history)[0].numpy()
    np.testing.assert_array_equal(expected,checkpoint_actions)
    x,h = obs.numpy(),history.numpy()
    actual = np.concatenate([session.run(['actions'],{'obs':x[i:i+1],'obs_history':h[i:i+1]})[0]
                             for i in range(len(x))])
    require(np.isfinite(expected).all() and np.isfinite(actual).all(),'Nonfinite reference output')
    error = float(np.abs(expected-actual).max())
    require(np.allclose(actual,expected,atol=ATOL,rtol=RTOL),f'PyTorch / ONNX mismatch: {error}')
    inputs = np.concatenate((x,h),axis=1).astype('<f4')
    inputs.tofile(output/'reference-inputs.bin')
    expected.astype('<f4').tofile(output/'reference-actions.bin')
    np.savez(output/'reference-vectors-256.npz',obs=x,obs_history=h,actions=expected)
    for name, values in (('reference-inputs.bin',inputs),('reference-actions.bin',expected)):
        np.testing.assert_array_equal(np.fromfile(output/name,dtype='<f4').reshape(values.shape),values)

    metadata = {k:jump[k] for k in ('contract','iterations','command_scale','jump_config','control',
                                    'control_timing','reset_contract','jump_recipe','dr_scale')}
    metadata.update(checkpoint_sha256=JUMP_SHA,onnx_sha256=sha(path),opset_version=17,dynamo=False,
        input=INPUTS,output=OUTPUT,dtype='float32',samples=256,reference_seed=5500,
        binary_layout='little-endian float32, 256 rows of obs[25]+obs_history[125]; 256 rows of actions[6]',
        provider='CPUExecutionProvider',max_abs_error=error,atol=ATOL,rtol=RTOL,
        walk4000=dict(stage=str(WALK_STAGE),checkpoint_sha256=WALK_SHA,onnx_sha256=WALK_ONNX_SHA,
            stage_interface_sha256=sha(WALK_STAGE/'model/interface.json'),contract=stage['contract'],
            command_scale=walk_scale,exact_checkpoint_matches=['control','control_timing','reset_contract']),
        proposed_handoff=dict(wheel_touch_buffer_ms=200,training_height_range_m=[.22,.30],
            sim_comparison_height_command_m=.26,scope='host integration pending; outside ONNX graph'),
        full_pytorch_inference_match=True,
        training_commit_at_export=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        exporter_reference_sha256=sha(PINNED_EXPORTER),
        tools=dict(torch=torch.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__),
        files_sha256={name:sha(output/name) for name in ('policy.onnx','reference-inputs.bin',
                        'reference-actions.bin','reference-vectors-256.npz')})
    (output/'interface.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(onnx_sha256=metadata['onnx_sha256'],samples=256,max_abs_error=error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jump',type=Path)
    parser.add_argument('walk',type=Path)
    parser.add_argument('output',type=Path,help='New empty output path, separate from this script')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.mkdir()
    with tempfile.TemporaryDirectory(dir=args.output) as stage:
        scratch=Path(stage)
        run(args.jump,args.walk,scratch)
        for path in scratch.iterdir():
            path.rename(args.output/path.name)


if __name__ == '__main__':
    main()
