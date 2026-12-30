"""复核 Walk v3 导出，按单车推理逐组对比训练网络、ONNX Runtime 和 ONNX 参考执行器。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort
import torch

from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT
from ct_mjlab.fudan_ppo_walk.policy import load_policy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'folder', 'repeat', 'vectors'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = args.folder
    model_path = folder/'policy.onnx'
    interface = json.loads((folder/'interface.json').read_text())
    policy, saved = load_policy(args.checkpoint)
    assert not saved['partial_update'] and saved['iterations'] > 0
    assert saved['reset_contract'] == interface['reset_contract'] == RESET_CONTRACT
    assert saved['contract'] == interface['contract']
    assert saved['command_sampling'] == interface['training_command_sampling']
    assert saved['disturbances'] == interface['training_disturbances']
    assert sha(args.checkpoint) == interface['checkpoint_sha256']
    assert sha(model_path) == interface['onnx_sha256'] == sha(args.repeat/'policy.onnx')
    assert model_path.read_bytes() == (args.repeat/'policy.onnx').read_bytes()
    model = onnx.load(model_path)
    onnx.checker.check_model(model, full_check=True)
    assert [(o.domain, o.version) for o in model.opset_import] == [('', 17)]
    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    for nodes, key, shapes in [(session.get_inputs(), 'input', {'obs':[1,25], 'obs_history':[1,125]}),
                               (session.get_outputs(), 'output', {'actions':[1,6]})]:
        assert {v.name:v.shape for v in nodes} == interface[key] == shapes
        assert all(v.type == 'tensor(float)' for v in nodes)
    reference = ReferenceEvaluator(model)
    with np.load(args.vectors, allow_pickle=False) as data:
        obs, hist = data['obs'], data['obs_history']
    assert obs.shape == (256,25) and hist.shape == (256,125)
    assert obs.dtype == hist.dtype == np.float32
    pt, cpu, ref = [], [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        for i in range(len(obs)):
            feed = dict(obs=obs[i:i+1], obs_history=hist[i:i+1])
            out, _ = policy.act_inference(torch.from_numpy(feed['obs']), torch.from_numpy(feed['obs_history']))
            pt.append(out.numpy())
            cpu.append(session.run(['actions'], feed)[0])
            # 核对每个节点返回的张量，区分 ELU 内部的临时溢出警告与输出异常。
            values = reference.run(None, feed, intermediate=True)
            assert all(np.isfinite(v).all() for v in values.values() if isinstance(v, np.ndarray))
            ref.append(values['actions'])
    pt, cpu, ref = map(np.concatenate, (pt, cpu, ref))
    arrays = dict(obs=obs, obs_history=hist, pytorch_actions=pt, onnxruntime_actions=cpu, reference_actions=ref)
    assert all(x.dtype == np.float32 and x.shape == (256,6) for x in (pt,cpu,ref))
    assert all(np.isfinite(x).all() for x in arrays.values())
    error, ref_error = np.abs(pt-cpu), np.abs(pt-ref)
    print('max errors', error.max(), ref_error.max(), 'warnings', sorted({str(w.message) for w in caught}))
    assert max(error.max(), ref_error.max()) <= 1.e-4
    timing = saved['control_timing']
    assert timing['policy_dt']==interface['policy_dt_s'] and timing['pd_dt']==interface['pd_dt_s']
    report = {k:interface[k] for k in ('contract','reset_contract','input','output','checkpoint_sha256',
                                      'onnx_sha256','pd_dt_s','policy_dt_s')}
    report.update(checkpoint_iterations=saved['iterations'], double_export_byte_identical=True,
                  onnx_full_check_passed=True, opset=17, dtype='float32',
                  training_control=saved['control'], control_timing={k+'_s':v for k,v in timing.items()},
                  physical_wheel_model=saved['physical_wheel_model'], wheel_response=saved['wheel_response'],
                  training_terrain=saved['terrain'], training_height_reward=saved['height_reward'],
                  samples=len(obs), vector_source_sha256=sha(args.vectors), tolerance=1.e-4,
                  max_abs_error=float(error.max()), mean_abs_error=float(error.mean()),
                  max_abs_error_by_action=error.max(0).tolist(), ref_max_abs_error=float(ref_error.max()),
                  nonfinite_counts={k:dict(nan=0,inf=0) for k in arrays}, all_reference_nodes_finite=True,
                  reference_warnings=sorted({str(w.message) for w in caught}),
                  versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                onnx=onnx.__version__, onnxruntime=ort.__version__),
                  optimizer_updates=0, numerical_check_passed=True)
    # 独立导出目录，禁止覆盖已有交付记录。
    with (folder/'reference-vectors-256.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    with (folder/'export-check.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    with (folder/'SHA256SUMS').open('x') as f:
        for name in ('policy.onnx', 'interface.json', 'export-check.json', 'reference-vectors-256.npz'):
            f.write(f'{sha(folder/name)}  {name}\n')


if __name__ == '__main__':
    main()
