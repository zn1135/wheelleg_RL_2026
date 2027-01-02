"""独立直下学生：固定 FP32 单车三输入，不替换联合模型。"""
import sys,json
from pathlib import Path
import torch
import onnx
import onnxruntime as ort
import numpy as np
from ct_mjlab.playback.plant import sha
from scripts.agent.fudan_ppo_step.export_exp02_d430 import OneStepGRU
from .coach import Coach
from .visual import load_sensor,Student,VISION
from .world import init


def runtime(path):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    rt=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    assert {v.name:v.shape for v in rt.get_inputs()}==dict(obs=[1,25],depth=[1,1,27,48],h_in=[1,1,249])
    assert {v.name:v.shape for v in rt.get_outputs()}==dict(action=[1,6],h_out=[1,1,249])
    return rt


@torch.no_grad()
def export(teacher,visual,test,dest):
    init()
    dest.mkdir(exist_ok=False)
    coach=Coach().cuda().eval()
    meta=coach.restore(teacher)
    net,weights=load_sensor(teacher,coach,visual)
    model=Student(coach,net).cuda().eval().requires_grad_(False)
    test_data=torch.load(test,map_location='cpu',weights_only=True)
    # 同一留出集上逐拍回送。保留训练时 GRU 的输出，逐元素核对展开单步和 ORT。
    obs=test_data['obs'][:,:4].cuda()
    depth=test_data['depth'][test_data['index'],:4,None].float().cuda()
    h=model.initial(obs.shape[1])
    vectors=[]
    for o,im in zip(obs,depth):
        a,r=model(o,im,h)
        vectors.append((o,im,h[0],a,r[0]))
        h=r
    x,d,si,ref,sr=[torch.cat(values,0).contiguous() for values in zip(*vectors)]
    model.sensor.encoder.gru=OneStepGRU(model.sensor.encoder.gru)
    ma,ms=model(x,d,si[None])
    torch.testing.assert_close(ma,ref,atol=1.e-4,rtol=0.)
    torch.testing.assert_close(ms[0],sr,atol=1.e-4,rtol=0.)
    path=dest/'policy.onnx'
    # 常量折叠在 CPU 完成，参考值保留 GPU 浮点结果。
    torch.onnx.export(model.cpu(),(x[:1].cpu(),d[:1].cpu(),si[None,:1].cpu()),path,input_names=['obs','depth','h_in'],
                      output_names=['action','h_out'],opset_version=17,dynamo=False,external_data=False)
    onnx.checker.check_model(str(path),full_check=True)
    rt=runtime(path)
    arrays={key:v.cpu().numpy() for key,v in zip(('obs','depth','h_in','action','h_out'),(x,d,si,ref,sr))}
    largest=np.zeros(2)
    for o,im,h,y,hn in zip(*arrays.values()):
        a,r=rt.run(None,dict(obs=o[None],depth=im[None],h_in=h[None,None]))
        largest=np.maximum(largest,[np.max(abs(y-a[0])),np.max(abs(hn-r[0,0]))])
    print('PARITY',len(x),largest)
    assert largest.max()<1.e-4
    np.savez_compressed(dest/'reference.npz',**arrays)
    interface=dict(contract=VISION,task='A-A straight descent only',simulation_only=True,
        inputs={v.name:v.shape for v in rt.get_inputs()},outputs={v.name:v.shape for v in rt.get_outputs()},
        action_order=['lf0','lf00','lfwheel','rf0','rf00','rfwheel'],external_clip=[-100.,100.],
        start='all zero h_in on entry; no discarded preview',state='feed back complete h_out every 10 ms even during stop',
        command='2.5 m/s then 0 on confirmed bottom; yaw 0, height 0.33m',
        observation='physical25, commands scaled by [2, 0.25, 5], previous six clipped actions',
        depth='continuous native row order, normalized axial metres (Z-.25)/2.25, 0 invalid, left 3 masked',
        onnx_sha256=sha(path),teacher_sha256=sha(teacher),student_sha256=sha(visual),teacher_iteration=meta['iteration'],
        visual_epoch=weights['epoch'],test_source=sha(test),samples=len(x),max_abs_error=largest.tolist(),
        timing_ms=[1,5,10],dtype='float32',opset=17,prior=meta['prior'])
    for key in ('braking_step','braking_updates','braking_source','steering_source','steering_index',
                'landing_step','landing_updates','landing_source','level_source','level_seed',
                'balance_step','balance_source','balance_updates','damping_source','damping_fit',
                'antiroll_source','antiroll_seed','catch_source','catch_step','catch_updates','catch_seed',
                'catch_threshold','catch_warm','collision_profile','catch_speed_limit','guard_source',
                'lip_robust_source','lip_robust_step','lip_robust_updates','lip_robust_seed',
                'lip_lowspeed_unlock','roll_smooth_cfg'):
        if key in weights:interface[key]=weights[key]
    (dest/'interface.json').write_text(json.dumps(interface,indent=2))
    print('SAVED',sha(path))

if __name__=='__main__':export(*map(Path,sys.argv[1:5]))
