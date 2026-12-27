"""Assemble an offline-only Jetson delivery after acceptance of every numerical gate."""
from pathlib import Path
import datetime
import json
import hashlib
import os
import shutil
import zipfile
import numpy as np
from export_direct_onnx import SOURCE,PARENT,digest,IO
from verify_jetson import LIMIT

assert __debug__
work=Path(__file__).resolve().parent
out=work/'SM8500_Jetson_FP32'
src=work/'build'
def read(name):return json.loads((work/name).read_text())
def put(target,obj):
    target.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
graph=read('build/graph.json')
assert graph['pt_sha256']==SOURCE and graph['parent_sha256']==PARENT and graph['signature']==IO
assert graph['checker_full'] and graph['steps']==8500 and graph['opset']==17
model=digest(src/'policy.onnx')
assert graph['sha256']==model
ref=read('build/reference.json')
assert digest(src/'replay_fp32.npz')==ref['vectors_sha256']
assert ref['quality_counts']==[1,37361,20372,4,800]
providers=read('providers.json')
assert set(providers['node_events'])=={'CUDAExecutionProvider'} and providers['tf32']=='0'
other=read('build/secondary.json')
assert other['model']==model and other['checked'] and other['n']==256 and other['ignored_last6_error']==0.
assert max(other['max_action'],other['max_memory'])<=LIMIT
assert digest(src/'reference_256.npz')==other['sha256']
report={}
with np.load(src/'replay_fp32.npz',allow_pickle=False) as f:
    obs=f['obs']; mem=f['expected_memory_out']; act=f['expected_actions']
    offsets=f['offsets'];labels=f['labels'];tags=f['quality']; real=int(offsets[-2])
    assert real==57738 and len(labels)==14 and (np.diff(offsets)>0).all()
    assert len(obs)==58538 and np.isfinite(obs).all() and np.isfinite(mem).all() and np.isfinite(act).all()
    assert (np.abs(act)<=np.array([6.,6.,15.,6.,6.,15.])).all()
for backend in ('ort','trt'):
    result=read('build/g4-'+backend+'.json')
    assert result['passed'] and result['model_sha256']==model and result['vectors_sha256']==ref['vectors_sha256']
    assert result['max_abs_limit']==LIMIT and result['hardware_outputs_sent']==0
    assert result['verified_real_requests']==real and result['synthetic_frames']==800
    with np.load(src/('g4-'+backend+'.npz'),allow_pickle=False) as vals:
        assert np.array_equal(vals['quality'],tags) and np.array_equal(vals['offsets'],offsets)
        for key in ('continuous_action','continuous_memory','single_action','single_memory'):
            assert vals[key].shape==(58538,) and np.isfinite(vals[key]).all() and vals[key].max()<=LIMIT
    report[backend]=result
check=read('qt/build/input-check.json')
raw=read('qt/build/raw-to-action.json')
assert raw['passed'] and raw['model_sha256']==model and raw['rows']==real and raw['command_matching']==57734
assert raw['backend']['engine_sha256']==report['trt']['execution']['engine_sha256']
assert raw['actions']['frames_above_limit']==raw['memory']['frames_above_limit']==0
assert check['passed'] and check['verified_sensor_rows']==real
assert max(max(x[k] for k in ('gyro_max','gravity_max','command_max','q_max','dq_max')) for x in check['rows'])==0
with np.load(work/'qt/build/raw-to-action.npz',allow_pickle=False) as r:
    assert all(len(r[k])==real and np.isfinite(r[k]).all() and r[k].max()<=LIMIT for k in r)
assert all(row['frames']==int(np.diff(offsets)[i]) for runtime in report.values() for i,row in enumerate(runtime['segments']))
out.mkdir(exist_ok=False)
ev=out/'evidence'
ev.mkdir()
for source,name in [
        (src,'policy.onnx'),(src,'graph.json'),(src,'reference.json'),(src,'replay_fp32.npz'),
        (src,'reference_256.npz'),(work,'verify_jetson.py'),(work/'qt','jetson_direct_state.hpp'),
        (work/'qt','verify_direct_state.cpp'),(work/'docs','README.md'),(work/'docs','INTEGRATION.md'),
        (work/'docs','verify_jetson.sh')]:
    shutil.copy2(source/name,out/name)
for source,name in [(src,'g4-ort.npz'),(src,'g4-ort.json'),(src,'g4-trt.npz'),(src,'g4-trt.json'),(src,'secondary.json'),
        (work,'providers.json'),(work/'qt/build','input-check.json'),(work/'qt/build','raw-to-action.json'),(work/'qt/build','raw-to-action.npz')]:
    shutil.copy2(source/name,ev/name)
meta=dict(contract=graph['contract'],format='onnx',opset=17,ir_version=graph['ir_version'],
    sha256=model,source_sha256=SOURCE,full_checkpoint_sha256=PARENT,actor_updates=8500,
    robot='chuanliantui_new_1',task='supermimic_walk6000',mode='offline_and_shadow_only',hardware_accepted=False,
    deployment_controller_compatible=False,real_motor_control_included=False,
    inputs=[dict(name=k,shape=IO[k],dtype='float32') for k in ('obs','memory_in')],
    outputs=[dict(name=k,shape=IO[k],dtype='float32') for k in ('actions','memory_out')],
    policy_hz=100,pd_hz=200,sim_hz=1000,nominal_request_to_first_pd_ms=5,
    feedback_age_order=['IMU','LF','LR','RF','RR','LW','RW'],simulation_nominal_feedback_age_ms=[1,5,5,4,4,1,1],
    imu_form='body gyro in rad/s, raw quaternion wxyz mapped to w,-y,x,z then normalized, -2 degree pitch reference once',
    observation=[dict(slots=[0,1,2],quantity='body_gyro_rad_s',scale=.25),dict(slots=[3,4,5],quantity='projected_gravity_with_pitch_reference',scale=1),
      dict(slots=[6,7,8],quantity=['vx_m_s','yaw_rad_s','model_height_m'],scale=[2,.25,5]),
      dict(slots=[9,10,11,12],quantity='model_q_minus_nominal_rad',order=['LF','LR','RF','RR'],scale=1),
      dict(slots=[13,14,15,16,17,18],quantity='model_velocity_rad_s',order=['LF','LR','LW','RF','RR','RW'],scale=.05),
      dict(slots=list(range(19,25)),quantity='unused_by_this_graph_zero_allowed')],
    physical_order=['LF','LR','RF','RR','LW','RW'],physical_to_model_sign=[1,1,-1,-1,1,-1],
    model_action_order=['LF','LR','LW','RF','RR','RW'],physical_index_to_network_index=[0,1,3,4,2,5],
    hip_nominal_position_rad=[-.6047205544565015,.6083241726212976,.6047205544560037,-.6083241726229305],
    model_action_abs_limit=[6,6,15,6,6,15],hip_action_scale_rad=.5,wheel_action_scale_rad_s=10.,
    memory=dict(width=139,initial='zeros',carry='memory_out to next memory_in once per accepted policy sequence, never per PD tick',
        history_range_inclusive=[0,124],core_range_inclusive=[125,132],base_action_range_inclusive=[133,138],
        state_fields=['vx_ref','yaw_ref','trim','encoder_avg','speed_integral','yaw_integral','phase_counter','ready']),
    jump_trigger_model_height_m_gt=.45,low_brake=True,tf32=False,validation_max_absolute_error=LIMIT,
    target_engine='Build a fresh FP32 engine on the actual target',platform='Jetson direct CAN, reference only',
    g4_hardware=graph['gpu'],fast_stop_passed=False,manual_trial_confirmed=False)
put(out/'interface.json',meta)
rows=['# G4 离线数值验证','',f"测试设备为 {graph['gpu']}，PyTorch {graph['torch']}、ONNX {graph['onnx']}、CUDA {graph['cuda']}。训练更新 0，硬件发送 0。ONNX 摘要为 `{model}`。",'',
'同一输入列给两个实现相同的上一拍 PyTorch 记忆。连续回写列让各引擎每拍读取自己的上次输出，只有独立段起始才清零。以最大绝对误差 ≤ 0.0001 为门槛，不放宽相对误差。','',
'| 实机日志 | 单拍动作最大误差 | 单拍记忆最大误差 | 连续动作最大误差 | 连续记忆最大误差 |',
'|---|---:|---:|---:|---:|']
for name,r in report.items():
    fields=[r[mode][key]['real']['max_abs'] for mode in ('same_input','continuous') for key in ('actions','memory')]
    rows.append('| '+r['execution']['runtime']+' '+r['execution']['version']+' | '+' | '.join(f'{x:.8g}' for x in fields)+' |')
rows+=['',f"四元数 C++ 重建 → G4 TensorRT 连续推理，全部 {real} 拍动作、状态最大误差 {raw['actions']['max_abs']:.8g}、{raw['memory']['max_abs']:.8g}。超限帧均为 0。重建的 16 个传感器通道与日志逐项一致，四个未采用请求没有独立的首次 PD 命令值，保留记录命令。",
'','较早的欧拉角近似在 R12 和 D16-16 超限，最大动作误差 0.000145。该方法已淘汰。包内只提供与直连代码相同的四元数方案。',
'',f"独立 ONNX ReferenceEvaluator 复核 256 组，最大动作误差 {other['max_action']:.8g}，最大记忆误差 {other['max_memory']:.8g}。CUDA 执行器抽查 30 次，计算事件 {providers['node_events']['CUDAExecutionProvider']} 项均由 CUDA 执行。",'',
'## 历史日志与附加输入','',
'| 段名 | 请求数 | 实际采用 | 质量合格且采用 | ORT 连续动作最大误差 | TRT 连续动作最大误差 |','|---|---:|---:|---:|---:|']
for i,rr in enumerate(ref['rows']):
    rows.append('| '+rr['name']+' | '+str(rr['n'])+' | '+str(rr.get('adopted','—'))+' | '+str(rr.get('qualified','—'))+' | '+' | '.join(f"{r['segments'][i]['free_action']:.8g}" for r in report.values())+' |')
rows+=['','6 段旧车 Walk 行驶，7 段 D16 分档静置。总请求 57,738 个，实际采用 57,734 个，质量合格且采用 57,733 个。质量标记保存在 replay_fp32.npz 的 quality 中。0 表示 W01 局部索引 9706 的质量异常，1 为行驶有效，2 为静置有效，3 为四个未采用的段尾请求，4 为另加的 800 拍离线合成输入。所有索引从 0 起。所有帧都参与数值对比，未采用和异常质量帧不当作实机有效反馈成绩。','',
'旧车实机记录提供输入，新模型对同一串输入产生 PyTorch 参考输出。没有要求新模型模仿原 Walk 动作。单独回放包含不同速度、换向和两次跳跃脉冲，只检查数值分支。Jetson 实际推理时间、输出链和车体闭环均未验证。','',
'## 查看详细记录','',
'- [原生参考与帧质量](reference.json)和[四元数重建](evidence/input-check.json)。',
'- [ONNX Runtime](evidence/g4-ort.json)、[TensorRT](evidence/g4-trt.json)、[原始传感器至动作](evidence/raw-to-action.json)。',
'- 两份 g4-*.npz 分别保存按帧最大动作误差、最大状态误差、一次主机调用耗时和段边界。模型调用耗时不能替代目标机全链路延迟验证。']
(out/'VALIDATION.md').write_text('\n'.join(rows)+'\n')
files=sorted(f for f in out.rglob('*') if f.is_file())
assert not any(f.suffix in ('.pt','.engine','.so','.bin','.csv')for f in files)
(out/'SHA256SUMS').write_text(''.join(digest(f)+'  '+str(f.relative_to(out))+'\n' for f in files))
archive=out.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in files+[out/'SHA256SUMS']:
        z.write(f,f.relative_to(work))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print('SEALED',archive.name,len(files)+1,archive.stat().st_size,digest(archive))
