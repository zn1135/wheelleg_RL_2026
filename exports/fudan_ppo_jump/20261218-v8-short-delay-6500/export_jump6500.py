"""Export the pinned Jump 6500 encoder and actor to a new directory."""
import argparse
import hashlib
from torch import nn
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

JUMP_SHA = '3e4295c5a866106609eaae7943c95cbe5fa209649bde035085902d682f60aeb1'
WALK_SHA = 'b4bbcc90b528184ee46870bd677c97a676f8039b3322ffe8f5aab391e34746b3'
WALK_ONNX_SHA = 'c7dfbdec68647809912eba8198de5dd5adde977acf8de9a29e4e6229540e5c4b'
WALK_STAGE = Path('exports/fudan_ppo_walk/20261211_walk_lowh_wheeldr_model4400_v3')
N11 = Path('artifacts/fudan_ppo_jump/20261217-real40nm-jump-step-diag/raw_handoff/20261217_旧车40Nm跳跃与上台_训练交接/jump_night/N11/trial.npz')
N11_SHA = '758706c8ba098c489d9270d1e95d8164191b6d721a07f11cccbc4296c8f59904'
INPUTS = {'obs':[1,25], 'obs_history':[1,125]}
OUTPUT = {'actions':[1,6]}
JUMP_SCALE = [3.0,.25,5.0]
ATOL, RTOL = 2e-5, 1e-5


class Policy(nn.Module):
    def __init__(self, state):
        super().__init__()
        def layers(prefix, count):
            result = []
            for index in range(count):
                weight = state[f"{prefix}.{2 * index}.weight"]
                result.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if index < count - 1:
                    result.append(nn.ELU())
            return nn.Sequential(*result)
        self.encoder = layers("encoder", 3)
        self.actor = layers("actor", 4)
        self.load_state_dict({k: v for k, v in state.items()
                              if k.startswith(("encoder.", "actor."))}, strict=True)

    def forward(self, obs, obs_history):
        return self.actor(torch.cat((obs, self.encoder(obs_history)), dim=-1))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def walk_interface(walk):
    stage = json.loads((WALK_STAGE/'interface.json').read_text())
    require(stage['checkpoint_sha256'] == WALK_SHA and stage['onnx_sha256'] == WALK_ONNX_SHA
            and sha(WALK_STAGE/'policy.onnx') == WALK_ONNX_SHA, 'Walk stage identity differs')
    require(stage['checkpoint_iterations'] == walk['iterations'] == 4400, 'Expected Walk 4400')
    require(stage['contract'] == walk['contract'], 'Walk stage contract differs')
    require(stage['reset_contract'] == walk['reset_contract'] == RESET_CONTRACT, 'Walk reset contract differs')
    require(stage['input'] == INPUTS and stage['output'] == OUTPUT, 'Walk stage tensor interface differs')
    require(stage['control_timing'] == {f'{k}_s': v for k,v in walk['control_timing'].items()},
            'Walk stage timing differs')
    require(stage['training_control'] == {k:walk['control'][k] for k in stage['training_control']},
            'Walk stage gains differ')
    graph = onnx.load(WALK_STAGE/'policy.onnx').graph
    for tensors, expected in ((graph.input, INPUTS), (graph.output, OUTPUT)):
        require({v.name:[x.dim_value for x in v.type.tensor_type.shape.dim] for v in tensors} == expected
                and all(v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for v in tensors),
                'Walk graph interface differs')
    return stage


def run(jump_path, walk_path, output):
    require(sha(jump_path) == JUMP_SHA, 'Unexpected Jump checkpoint SHA-256')
    require(sha(walk_path) == WALK_SHA, 'Unexpected Walk checkpoint SHA-256')
    torch.set_num_threads(1)
    full_jump, jump = load_jump_policy(jump_path,'cpu')
    walk = torch.load(walk_path,map_location='cpu',weights_only=False)
    require(jump['contract'] == 'fudan-jump-physical25-history125-v1' and jump['iterations'] == 6500
            and jump['command_scale'] == JUMP_SCALE, 'Unexpected Jump checkpoint contract, rounds or command scale')
    require(jump['jump_recipe'] == 'fudan-jump-wheel-peak-additive-short-delay-v8' and jump['dr_scale'] == 1.0,
            'Unexpected Jump recipe or DR scale')
    require(jump['jump_config']['domain_rand']['scale_base_inertia_for_added_mass']
            and jump['jump_config']['rewards']['scales']['wheel_peak_gain'] == 64.0,
            'Expected the shared plant and additive wheel-height reward')
    stage = walk_interface(walk)
    for key in ('control','control_timing','reset_contract'):
        require(jump[key] == walk[key], f'Jump / Walk {key} differs')
    walk_scale = list(FudanWalkCfg.normalization.command)
    require(walk_scale == [2.0,.25,5.0], 'Unexpected Walk command scaling')

    require(jump['jump_config']['domain_rand']['hip_torque_delay_ms'] == [[3.,9.5],[7.,14.]],
            'Wrong short-delay range')
    require(sha(N11) == N11_SHA, 'Wrong measured trial')
    network = Policy(jump['model_state_dict']).eval()
    generator = torch.Generator().manual_seed(6500)
    obs = torch.randn(256,25,generator=generator)
    history = torch.randn(256,125,generator=generator)
    path = output/'policy.onnx'
    torch.onnx.export(network,(obs[:1],history[:1]),path,dynamo=False,opset_version=17,
                      input_names=list(INPUTS),output_names=list(OUTPUT))
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    require([(x.domain,x.version) for x in graph.opset_import] == [('',17)], 'Wrong ONNX opset')
    require(sum(node.op_type=='Elu' for node in graph.graph.node)==5, 'Wrong encoder/actor activations')
    nodes = [n.op_type for n in graph.graph.node]
    require(nodes == ['Gemm','Elu']*2 + ['Gemm','Concat'] + ['Gemm','Elu']*3 + ['Gemm'],
            f'Unexpected topology: {nodes}')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    require(session.get_providers() == ['CPUExecutionProvider'], 'Unexpected ONNXRuntime provider')
    for args, expected_io in ((session.get_inputs(),INPUTS),(session.get_outputs(),OUTPUT)):
        require({item.name:item.shape for item in args} == expected_io
                and all(item.type=='tensor(float)' for item in args),'Wrong tensor names, dimensions or data types')
    def compare(obs, history):
        with torch.inference_mode():
            expected = network(obs,history).numpy()
            checkpoint_actions = full_jump.act_inference(obs,history)[0].numpy()
        np.testing.assert_array_equal(expected,checkpoint_actions)
        x,h = obs.numpy(),history.numpy()
        actual = np.concatenate([session.run(['actions'],{'obs':x[i:i+1],'obs_history':h[i:i+1]})[0]
                                 for i in range(len(x))])
        require(np.isfinite(expected).all() and np.isfinite(actual).all(),'Nonfinite reference output')
        error = float(np.abs(expected-actual).max())
        require(error < ATOL and np.allclose(actual,expected,atol=ATOL,rtol=RTOL),f'PyTorch / ONNX mismatch: {error}')
        return expected, error

    expected, error = compare(obs, history)
    x,h = obs.numpy(),history.numpy()
    # N11 只复用实测输入，不把旧策略动作当作新模型的目标。
    with np.load(N11,allow_pickle=False) as z:
        real, past = z['obs'], z['obs_history']
        require(real.shape == (75,25) and past.shape == (75,125), 'Incomplete N11 observations')
        _, real_error = compare(torch.from_numpy(real),torch.from_numpy(past))
    inputs = np.concatenate((x,h),axis=1).astype('<f4')
    inputs.tofile(output/'reference-inputs.bin')
    expected.astype('<f4').tofile(output/'reference-actions.bin')
    np.savez(output/'reference-vectors-256.npz',obs=x,obs_history=h,actions=expected)
    for name, values in (('reference-inputs.bin',inputs),('reference-actions.bin',expected)):
        np.testing.assert_array_equal(np.fromfile(output/name,dtype='<f4').reshape(values.shape),values)

    metadata = {k:jump[k] for k in ('contract','iterations','command_scale','jump_config','control',
                                    'control_timing','reset_contract','jump_recipe','dr_scale')}
    metadata.update(checkpoint_sha256=JUMP_SHA,onnx_sha256=sha(path),opset_version=17,dynamo=False,
        input=INPUTS,output=OUTPUT,dtype='float32',samples=256,reference_seed=6500,
        binary_layout='little-endian float32, 256 rows of obs[25]+obs_history[125]; 256 rows of actions[6]',
        provider='CPUExecutionProvider',max_abs_error=error,atol=ATOL,rtol=RTOL,
        graph_check=dict(full_check=True,nodes=nodes,elu_count=nodes.count('Elu')),
        n11=dict(samples=75,source=str(N11),sha256=N11_SHA,max_abs_error=real_error,
                 full_pytorch_inference_match=True,provider='CPUExecutionProvider'),
        checkpoint=str(jump_path), history_preprocessing=stage['history_preprocessing'],
        walk4400=dict(checkpoint=str(walk_path),iterations=4400,input=INPUTS,output=OUTPUT,stage=str(WALK_STAGE),checkpoint_sha256=WALK_SHA,onnx_sha256=WALK_ONNX_SHA,
            stage_interface_sha256=sha(WALK_STAGE/'interface.json'),contract=stage['contract'],
            command_scale=walk_scale,exact_checkpoint_matches=['control','control_timing','reset_contract']),
        proposed_handoff=dict(wheel_touch_buffer_ms=200,training_height_range_m=[.22,.30],
            sim_comparison_height_command_m=.26,scope='host integration pending; outside ONNX graph'),
        full_pytorch_inference_match=True,
        training_commit_at_export=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        exporter_sha256=sha(Path(__file__)),
        exporter_reference_sha256='07695aec5f069f3df9bd76cffb9aaeaa18419d41574ef8ce839d17fe515bdae4',
        tools=dict(torch=torch.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__),
        files_sha256={name:sha(output/name) for name in ('policy.onnx','reference-inputs.bin',
                        'reference-actions.bin','reference-vectors-256.npz')})
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jump',type=Path)
    parser.add_argument('walk',type=Path)
    parser.add_argument('output',type=Path,help='New empty output path, separate from this script')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    names = ('policy.onnx','reference-inputs.bin','reference-actions.bin','reference-vectors-256.npz')
    require(not any((args.output/name).exists() for name in (*names,'interface.json','SHA256SUMS')),
            'Refusing to replace an existing export')
    # 两次分别加载 PT、构造网络和导出，校验通过才落盘。
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        first, second = Path(temp)/'first', Path(temp)/'second'
        first.mkdir()
        second.mkdir()
        meta = run(args.jump,args.walk,first)
        other = run(args.jump,args.walk,second)
        hashes = [m['onnx_sha256'] for m in (meta,other)]
        require(hashes[0] == hashes[1] and (first/'policy.onnx').read_bytes() == (second/'policy.onnx').read_bytes(),
                'Independent exports differ')
        meta['independent_exports'] = dict(sha256=hashes,byte_identical=True,
            max_abs_error=[m['max_abs_error'] for m in (meta,other)],
            n11_max_abs_error=[m['n11']['max_abs_error'] for m in (meta,other)])
        for name in names:
            (first/name).rename(args.output/name)
        (args.output/'interface.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        print(json.dumps(meta['independent_exports']))


if __name__ == '__main__':
    main()
