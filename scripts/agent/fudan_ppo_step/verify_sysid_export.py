"""Two formal exports and 256 FP32 batch-one checks. Creates diagnostic files only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import shutil
import subprocess
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import SYSID_RECIPES, TASK, WALK4400, WALK4400_SHA
from ct_mjlab.fudan_ppo_walk.contract import MOTORS, RESET_CONTRACT
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from .check_sysid import weights_sha

WALK = Path('exports/fudan_ppo_walk/20261211_walk_lowh_wheeldr_model4400_v3')
DOWN = Path('exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3')
NON_RUNTIME = {'checkpoint_sha256','onnx_sha256','cpu_onnx_max_abs_error','training_command_sampling',
               'training_posture_reward','checkpoint_iterations'}


def read(path):
    return json.loads(path.read_text())


def graph(path):
    model = onnx.load(path)
    onnx.checker.check_model(model,full_check=True)
    assert all(np.isfinite(onnx.numpy_helper.to_array(weight)).all() for weight in model.graph.initializer)
    for weight in model.graph.initializer:
        weight.ClearField('raw_data')
        weight.ClearField('float_data')
    return model


def verify(checkpoint, root):
    root.mkdir(parents=True,exist_ok=False)
    assert sha(WALK4400)==WALK4400_SHA
    policy,meta = load_policy(checkpoint)
    assert meta['task']==TASK and not meta['partial_update'] and meta['reset_contract']==RESET_CONTRACT
    assert meta['training_recipe']['step']['version'] in SYSID_RECIPES
    assert meta['transfer']['sha256']==meta['training_recipe']['step']['flat_teacher_sha256']==WALK4400_SHA
    assert meta['training_recipe']['domain_rand']['wheel_friction_range']==[.08,.25]
    before = weights_sha(policy.state_dict())
    policy.eval().requires_grad_(False)
    base = torch.load(WALK4400,map_location='cpu',weights_only=False)
    for key in ('control','control_timing','reset_contract','physical_wheel_model','wheel_response','disturbances'):
        assert base[key]==meta[key]
    outputs = [root/name for name in ('export-a','export-b')]
    for dest in outputs:
        subprocess.run(['scripts/mjlab.sh','fudan-ppo-walk','export','--checkpoint',str(checkpoint),
                        '--output',str(dest)],check=True)
    path = outputs[0]/'policy.onnx'
    assert path.read_bytes()==(outputs[1]/'policy.onnx').read_bytes()
    source = graph(path)
    counts = Counter(node.op_type for node in source.graph.node)
    assert counts==dict(Gemm=7,Elu=5,Concat=1)
    interface = read(outputs[0]/'interface.json')
    assert interface['onnx_sha256']==sha(path) and interface['checkpoint_sha256']==sha(checkpoint)
    interface.update(control_timing={k+'_s':v for k,v in meta['control_timing'].items()},
        training_control={k:meta['control'][k] for k in ('leg_stiffness','leg_damping','wheel_stiffness','wheel_damping')},
        physical_wheel_model=meta['physical_wheel_model'],wheel_response=meta['wheel_response'],
        checkpoint_iterations=meta['iterations'])
    interface['training_command_sampling']['wheel_friction_range_nm'] = meta['training_recipe']['domain_rand']['wheel_friction_range']
    differences = {}
    for baseline in (WALK,DOWN):
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=baseline,check=True)
        expected = read(baseline/'interface.json')
        assert expected.keys()==interface.keys()
        diff = sorted(k for k in expected if expected[k]!=interface[k])
        assert not set(diff)-NON_RUNTIME,diff
        assert graph(baseline/'policy.onnx').graph==source.graph
        assert read(baseline/'export-check.json')['graph_signature']==read(WALK/'export-check.json')['graph_signature']
        differences[str(baseline)] = dict(different_fields=diff,topology_and_attributes_equal=True,
            runtime_interface_difference_count=0,onnx_sha256=sha(baseline/'policy.onnx'))
    assert source.ir_version==8 and [(o.domain,o.version) for o in source.opset_import]==[('',17)]
    reference = WALK/'reference-vectors-256.npz'
    assert sha(reference)=='9de2d5317b504d3472fbcb9755a106ff15e0f04f4a3759b2a4a57810d78b1e72'
    with np.load(reference,allow_pickle=False) as data:
        inputs = {k:data[k] for k in ('obs','obs_history')}
    options = ort.SessionOptions()
    options.intra_op_num_threads=1
    session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    assert [(x.name,x.type,x.shape) for x in (*session.get_inputs(),*session.get_outputs())]==[
        ('obs','tensor(float)',[1,25]),('obs_history','tensor(float)',[1,125]),('actions','tensor(float)',[1,6])]
    assert all(v.dtype==np.float32 and len(v)==256 and np.isfinite(v).all() for v in inputs.values())
    actions,actual = [],[]
    with torch.inference_mode():
        for i in range(256):
            sample = {k:v[i:i+1] for k,v in inputs.items()}
            pt = policy.act_inference(torch.from_numpy(sample['obs']),torch.from_numpy(sample['obs_history']))[0]
            actions.append(pt.numpy()[0])
            actual.append(session.run(['actions'],sample)[0][0])
    expected,actual = np.stack(actions),np.stack(actual)
    assert np.isfinite(expected).all() and np.isfinite(actual).all()
    error = np.abs(actual.astype(np.float64)-expected)
    assert error.shape==(256,6) and error.max()<1.e-4 and before==weights_sha(policy.state_dict())
    result = {k:interface[k] for k in ('contract','reset_contract','input','output','checkpoint_sha256',
        'onnx_sha256','checkpoint_iterations','pd_dt_s','policy_dt_s','training_control','control_timing',
        'physical_wheel_model','wheel_response')}
    result.update(task=TASK,recipe=meta['training_recipe']['step']['version'],source_checkpoint=str(checkpoint),
        samples=256,max_abs_error=float(error.max()),mean_abs_error=float(error.mean()),tolerance=.0001,
        max_abs_error_by_action=error.max(0).tolist(),worst_vector_and_action_zero_based=list(map(int,np.unravel_index(error.argmax(),error.shape))),
        nonfinite_counts=dict(inputs=0,pytorch=0,onnxruntime=0),optimizer_updates=0,
        weights_sha256_before=before,weights_sha256_after=weights_sha(policy.state_dict()),provider=session.get_providers(),
        onnxruntime=ort.__version__,python=platform.python_version(),onnx=onnx.__version__,torch=torch.__version__,
        numpy=np.__version__,onnx_full_checker_passed=True,graph_signature=read(WALK/'export-check.json')['graph_signature'],
        graph_operator_counts=counts,baseline_comparisons=differences,topology_and_attributes_equal=True,
        baseline_reference_vectors=str(reference),baseline_reference_vectors_sha256=sha(reference),
        reference_inputs_byte_equal=True,reference_actions='PyTorch FP32, one inference per input pair',action_order=MOTORS,
        deterministic_export=dict(byte_identical=True,onnx_sha256=[sha(p/'policy.onnx') for p in outputs],
            exporter_source_sha256=sha('mjlab_training/src/ct_mjlab/fudan_ppo_walk/export.py')),
        runtime_interface_difference_count=0,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        git_branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        workspace_dirty=bool(subprocess.check_output(['git','status','--short'])),hardware_verification='待确认',
        scope='Numerical export verification only. Behavioral qualification is separate.')
    folder = root/'numerical-check'
    folder.mkdir()
    shutil.copyfile(path,folder/'policy.onnx')
    np.savez_compressed(folder/'reference-vectors-256.npz',**inputs,actions=expected)
    with np.load(folder/'reference-vectors-256.npz',allow_pickle=False) as v:
        assert all(v[k].tobytes()==data.tobytes() for k,data in inputs.items())
        assert v['actions'].tobytes()==expected.tobytes()
    for name,data in [('interface.json',interface),('export-check.json',result)]:
        (folder/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    files = ['policy.onnx','interface.json','export-check.json','reference-vectors-256.npz']
    (folder/'SHA256SUMS').write_text(''.join(f'{sha(folder/name)}  {name}\n' for name in files))
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=folder,check=True)
    print(json.dumps({k:result[k] for k in ('samples','max_abs_error','mean_abs_error','onnx_sha256')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('No updates during export')):
        verify(args.checkpoint,args.output)
