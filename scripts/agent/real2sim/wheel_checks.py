"""real2sim / wheel checks. Run with python -m scripts.agent real2sim <action>."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path


def audit_wheel_current_chain():
    """Read-only source/current-code audit and legacy pulse feedback inventory."""
    import subprocess

    import numpy as np

    p=argparse.ArgumentParser(audit_wheel_current_chain.__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3]
    driver=root/'deployment/H7_RL_ros/imcalib/drivers/dji.c';header=driver.with_suffix('.h')
    source=driver.read_text();start=source.index('int16_t Dji_Torque_To_Current(');opening=source.index('{',start);depth=1;end=opening+1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    function=source[start:end]
    constants='\n'.join(line for line in header.read_text().splitlines() if line.startswith('#define DJI_') and any(key in line for key in ('CURRENT_MAX','NM_FULL','RATIO_STD')))
    harness='#include <stdint.h>\n#include <stdio.h>\n#define DJI_MOTOR_NUM 2\n#define DJI_M2006 0\n'+constants+'\nstruct config { uint8_t dji_type; float dji_gear_ratio; };\nstatic struct config cfg={1,15.3333333f};\nstatic const struct config *machine=&cfg;\n'+function+'\nint main(void){float x[]={-6,-3.9f,-1,0,1,3.9f,6};for(int i=0;i<7;i++)printf("%.9g,%d\\n",x[i],Dji_Torque_To_Current(0,x[i]));}\n'
    (out/'conversion.c').write_text(harness)
    compiler=shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    values=np.asarray([-6,-3.9,-1,0,1,3.9,6],dtype=np.float32)
    if compiler:
        subprocess.run([compiler,'-std=c99',str(out/'conversion.c'),'-o',str(out/'conversion')],check=True)
        result=subprocess.run([str((out/'conversion').resolve())],check=True,text=True,capture_output=True).stdout
    else:
        per_float=np.float32(np.float32(.30)*np.float32(20)/np.float32(16384))*np.float32(np.float32(15.3333333)/np.float32(19.2))
        result='\n'.join(f'{float(v)},{int(np.clip(np.trunc(v/per_float),-16384,16384))}' for v in values)
    per_raw=(.3*20/16384)*(15.3333333/19.2);rows=[]
    for line in result.splitlines():
        torque,raw=map(float,line.split(','));expected=int(np.clip(np.trunc(torque/per_raw),-16384,16384))
        assert int(raw)==expected
        rows.append(dict(request_Nm=torque,current_code=int(raw),nominal_command_A=float(raw*20/16384)))
    old=root/'artifacts/real2sim/wheel-bench-3p00-300ms-speed30-test-20261021/wheel-bench-3p00-speed30-pulses-20261021/analysis/trajectory.csv'
    fields=['output_tick_ms']+[prefix+wheel+suffix for wheel in ('lfwheel','rfwheel')
        for prefix,suffix in (('gated_torque_','_firmware_nm'),('wheel_current_','_raw'),('motor_age_','_ms'))]
    with old.open() as f:
        records=list(csv.DictReader(f))
    col={name:np.asarray([float(row[name]) for row in records]) for name in fields};pulses=[]
    for wheel in ('lfwheel','rfwheel'):
        request=col['gated_torque_'+wheel+'_firmware_nm'];current=col['wheel_current_'+wheel+'_raw']
        active=abs(request)>.01;begins=np.flatnonzero(active&~np.r_[False,active[:-1]]);ends=np.flatnonzero(active&~np.r_[active[1:],False])+1
        for s,e in zip(begins,ends):
            nominal=request[s:e]/per_raw;ratio=current[s:e]/nominal
            pulses.append(dict(wheel=wheel,start_output_ms=float(col['output_tick_ms'][s]),samples=int(e-s),
                request_Nm=float(request[s]),feedback_mean_raw=float(current[s:e].mean()),
                feedback_to_reconstructed_current_mean=float(ratio.mean()),
                feedback_to_reconstructed_current_minmax=[float(ratio.min()),float(ratio.max())],
                feedback_age_ms_max=float(col['motor_age_'+wheel+'_ms'][s:e].max())))
    current=root/'artifacts/real2sim/model3000-usb-pd500-20261113-01'
    decoded=json.loads((current/'analysis.json').read_text())['decoding']
    with (current/'rl_valid.csv').open() as f:fields=next(csv.reader(f))
    report=dict(source_scope='Current repository H7_RL_ros source, not verified flashed firmware identity for model3000 recording',
        conversion_function_C_checked=bool(compiler),conversion_check='host C execution' if compiler else 'float32 formula versus independent double calculation; native C compiler unavailable',conversion=rows,nominal_Nm_per_raw=per_raw,
        current_log_frame_types=decoded['valid_frame_types'],current_log_actual_current_fields=[name for name in fields if 'current_raw' in name],
        old_capture='2026-10-21 suspended single-wheel pulses; 100Hz mirror, asynchronous command/feedback; not current3000 run',
        old_pulses=pulses,actual_response_tau_identified=False,
        known_existing_fields=dict(vofa_feedback_raw=[150,151],vofa_feedback_age_ms=[142,143],output_capture_CAN='four actual submitted current-code slots plus CAN ID and begin/end times'),
        stale_env_path=dict(path='/home/zn/文档/H7_clion',git_repository=False,gear_ratio=15.5,current_ros_source_gear_ratio=15.3333333,warning='Neither path alone identifies flashed firmware'),
        limits=['Nm-to-raw arithmetic does not calibrate shaft torque or efficiency.','Legacy feedback/request ratios are transient sampled associations, not fixed output gain.','Current log lacks paired actual CAN bytes and motor feedback current; cannot identify actual current-loop lag.'],
        source_sha256={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (driver,header,old,current/'rl_valid.csv')},
        hardware_access=False,physics_steps=0,training_updates=0)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copy2(__file__,out/'source.py')
    print(json.dumps(dict(conversion=rows,legacy_feedback_ratios=[r['feedback_to_reconstructed_current_mean'] for r in pulses],actual_response_tau_identified=False),indent=2))


def check_mechanical_wheel_pulses():
    """Historical suspended-wheel pulse diagnostic with a reduced fixed rotor; no hardware."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    ROOT=Path(__file__).resolve().parents[3]
    DATA=ROOT/'artifacts/real2sim/fixed-h7-fixed300-data-20261021'
    XML=ROOT/'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'
    PARAMS=XML.with_name('wheel_mechanical.json')

    p=argparse.ArgumentParser(check_mechanical_wheel_pulses.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);source=ET.parse(XML).getroot();mechanical=json.loads(PARAMS.read_text())
    results=[];curves=[];hashes={}
    for split in ('fit-complete','validation-complete'):
        directory=DATA/(split+'-analysis');summary=json.loads((directory/'summary.json').read_text())
        path=directory/'outputs.csv';hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            rows=[r for r in csv.DictReader(f) if r['kind']=='control']
        stamps=np.array([int(r['begin_ns']) for r in rows],dtype=np.int64)
        for pulse in summary['pulses']:
            side=0 if pulse['side']=='left' else 1;name=('lfwheel','rfwheel')[side]
            keep=(stamps>=pulse['on_ns']-100000000)&(stamps<=pulse['off_ns']+2500000000)
            chosen=[r for r,ok in zip(rows,keep) if ok];stamp=stamps[keep];start=int(stamp[0]);dt=.002
            actual=np.array([float(r[f'wheel_{side}_speed_rad_s']) for r in chosen])
            age=np.array([float(r[f'wheel_{side}_rx_age_us']) for r in chosen])
            measured_time=(stamp-start-age*1000)/1e9
            grid=np.arange(int(np.ceil((stamp[-1]-start)/1e9/dt))+1)*dt
            index=np.searchsorted(stamp,start+np.rint(grid[:-1]*1e9).astype(np.int64),side='right')-1
            request=np.array([float(r[f'request_{side+4}_firmware_nm']) for r in chosen])[index]
            on=(pulse['on_ns']-start)/1e9;off=(pulse['off_ns']-start)/1e9
            mask=((measured_time>=on+.005)&(measured_time<off-.005))|((measured_time>=off+.005)&(measured_time<=off+2.45))
            body=source.find(f'.//body[@name="{name}"]');joint=body.find('joint');inertial=body.find('inertial')
            gain=np.fromstring(source.find(f'.//general[@name="{name}_motor"]').attrib['gainprm'],sep=' ')
            for profile in ('original_curve','curve045','mechanical'):
                root=ET.Element('mujoco');ET.SubElement(root,'option',timestep=str(dt),gravity='0 0 0',integrator='implicitfast',solver='Newton',iterations='100',tolerance='1e-10')
                b=ET.SubElement(ET.SubElement(root,'worldbody'),'body',name=name)
                fields={f:float(joint.attrib[f]) for f in ('armature','damping','frictionloss')}
                if profile=='mechanical':fields={f:mechanical[f][side] for f in fields}
                ET.SubElement(b,'joint',name=name,type='hinge',axis=joint.attrib['axis'],limited='false',**{k:str(v) for k,v in fields.items()})
                ET.SubElement(b,'inertial',**inertial.attrib)
                ET.SubElement(ET.SubElement(root,'actuator'),'general',name=name+'_motor',joint=name,gear='1',ctrlrange='-3.9 3.9',gaintype='fixed',gainprm=str(1. if profile=='mechanical' else gain[0]))
                model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mujoco.MjData(model);data.qvel[0]=actual[0]
                predicted=[actual[0]]
                for u in request:
                    ctrl=float(np.clip(u,-3.9,3.9))
                    if profile!='mechanical':
                        shape=max(0.,1-max(0.,np.sign(ctrl)*data.qvel[0])/gain[1])**gain[2]
                        ctrl*=shape*(.45 if profile=='curve045' else 1.)
                    data.ctrl[0]=ctrl;mujoco.mj_step(model,data);predicted.append(float(data.qvel[0]))
                prediction=np.interp(measured_time,grid,predicted);error=prediction[mask]-actual[mask]
                results.append(dict(split=split,pulse=pulse['number'],side=pulse['side'],profile=profile,
                    rmse_rad_s=float(np.sqrt(np.mean(error**2))),mae_rad_s=float(np.mean(abs(error))),samples=len(error)))
                if split=='validation-complete':curves.append(dict(pulse=pulse['number'],side=pulse['side'],profile=profile,time=measured_time-on,predicted=prediction,actual=actual))
    aggregates=[]
    for split in ('fit-complete','validation-complete'):
        for profile in ('original_curve','curve045','mechanical'):
            selected=[r for r in results if r['split']==split and r['profile']==profile];n=sum(r['samples'] for r in selected)
            aggregates.append(dict(split=split,profile=profile,rmse_rad_s=float(np.sqrt(sum(r['rmse_rad_s']**2*r['samples'] for r in selected)/n))))
    result=dict(scope='Reduced fixed one-hinge rotor, actual nominal commands and receive-age timestamps; gravity disabled, not full-body GPU acceptance',
        dt_s=.002,mechanical_parameters=mechanical,rows=results,aggregate=aggregates,input_sha256=hashes,training_updates=0,
        limitations=['Historical3Nm/300ms suspended pulses only','No contact/load or low-command calibration','Reduced rotor ignores small gravity moment and measured support pose'])
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(10,10),sharex=True)
    for i,ax in enumerate(axes):
        rows=[r for r in curves if r['pulse']==i+1]
        for r in rows:ax.plot(r['time'],r['predicted'],label=r['profile'])
        ax.plot(rows[0]['time'],rows[0]['actual'],'k--',lw=1,label='measured');ax.set_title(f'Pulse{i+1} {rows[0]["side"]}');ax.set_ylabel('rad/s');ax.grid(alpha=.2)
    axes[0].legend();axes[-1].set_xlabel('Seconds from command onset');fig.tight_layout();fig.savefig(args.output/'pulse-comparison.png',dpi=140)
    print(json.dumps(aggregates,indent=2))


def check_real2sim_policy_pairs():
    """Replay recorded H7 obs39 through an explicit ONNX and compare paired action6."""

    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_dynamics_huananhu as dynamics

    parser = argparse.ArgumentParser(description=check_real2sim_policy_pairs.__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--machine-config', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=dynamics.mirror.MODEL)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    session = dynamics.Session(args.session, model=args.model, config=args.machine_config)
    evaluator = ReferenceEvaluator(onnx.load(str(args.onnx)))
    pairs = {}
    for row, frame in enumerate(session.f):
        if not int(frame[47]) & 1:
            continue
        key = (dynamics.mirror.read_u32(frame[48:50]), dynamics.mirror.read_u32(frame[52:54]))
        obs, action = frame[57:96], frame[96:102]
        if key in pairs:
            previous = pairs[key]
            np.testing.assert_array_equal(obs, previous['obs'])
            np.testing.assert_array_equal(action, previous['action'])
        else:
            pairs[key] = {'row': row, 'obs': obs.copy(), 'action': action.copy()}
    if not pairs:
        raise ValueError('No successful paired policy snapshots')
    checked = []
    for (sequence, tick), pair in pairs.items():
        prediction = np.asarray(evaluator.run(None, {'obs': pair['obs'][None]})[0])
        if prediction.shape != (1, 6) or not np.isfinite(prediction).all():
            raise ValueError('ONNX must produce one finite action6 for obs39')
        difference = abs(prediction[0] - pair['action'])
        checked.append({'policy_sequence': sequence, 'published_tick_ms': tick,
                        'first_row': pair['row'], 'max_action_difference': float(difference.max()),
                        'action_difference': difference.tolist()})
    maximum = max(p['max_action_difference'] for p in checked)
    tolerance = dynamics.sim.ONNX_ACTION_ATOL
    report = {'ok': maximum <= tolerance,
              'scope': 'recorded obs/action numerical parity only; not physics, timing or physical mapping acceptance',
              'session': session.summary, 'onnx': dynamics.identity(args.onnx),
              'unique_policy_pairs': len(checked), 'duplicate_snapshots_identical': True,
              'max_action_difference': maximum, 'action_atol': tolerance,
              'verified_actual_wheel_control_snapshots': session.wheel_response_verified,
              'pairs': checked, 'checker': dynamics.identity(Path(__file__))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'pairs'}, indent=2))
    if not report['ok']:
        raise AssertionError(f'Recorded H7 actions differ from explicit ONNX: {maximum} > {tolerance}')


def check_shared_wheel_response():
    """Check promoted wheel response, train/native equivalence and recorded replay.

Finite interface/numerical checks only. No hardware, policy, learning or RL
trajectory comparison. Historical input recordings retain their frozen model.
"""

    import mujoco
    import numpy as np
    import torch

    ROOT=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(ROOT/'sim2sim'))
    sys.path.insert(0,str(ROOT/'mjlab_training/src'))
    import probe_h7_drive_response as probe
    from wheel_response import prepare_wheel_response, wheel_gain
    from ct_mjlab.envs.chuanliantui import model as training_model
    from ct_mjlab.envs.chuanliantui.huananhu_action import wheel_response_input

    p=argparse.ArgumentParser(description=check_shared_wheel_response.__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    active=training_model.MODEL_XML
    selected=ROOT/'artifacts/real2sim/h7-wheel-best-20261021/selected'
    parameters=json.loads((selected/'parameters.json').read_text())
    native=mujoco.MjModel.from_xml_path(str(active));prepare_wheel_response(native)
    gpu_source=training_model.load_spec().compile()
    reference=mujoco.MjModel.from_xml_path(str(selected/'wheel_response.xml'))
    before=ROOT/'artifacts/model-versions/1ea213314d8fd686841678d28246fbb588d53a5586e08c22ea977e95c0cb4ec5/source/model.xml'
    original=mujoco.MjModel.from_xml_path(str(before))
    fields=('body_mass','body_inertia','body_pos','body_quat','body_ipos','body_iquat',
            'geom_pos','geom_quat','geom_size','geom_friction','geom_contype','geom_conaffinity',
            'mesh_vert','mesh_face','jnt_axis','jnt_pos','jnt_range','qpos0','eq_data','eq_solref','eq_solimp',
            'actuator_ctrlrange','actuator_gear')
    for field in fields:np.testing.assert_array_equal(getattr(native,field),getattr(original,field))
    wheels=[native.joint(n).dofadr[0] for n in probe.dynamics.mirror.WHEELS]
    acts=[native.actuator(n+'_motor').id for n in probe.dynamics.mirror.WHEELS]
    for field in ('dof_armature','dof_damping','dof_frictionloss','actuator_gaintype','actuator_gainprm'):
        np.testing.assert_array_equal(getattr(native,field),getattr(reference,field))
        ids=wheels if field.startswith('dof_') else acts
        np.testing.assert_array_equal(np.delete(getattr(native,field),ids,axis=0),
                                      np.delete(getattr(original,field),ids,axis=0))
    np.testing.assert_array_equal(gpu_source.actuator_gainprm,native.actuator_gainprm)
    assert np.all(gpu_source.actuator_gaintype[acts]==mujoco.mjtGain.mjGAIN_FIXED)
    assert np.all(native.actuator_gaintype[acts]==mujoco.mjtGain.mjGAIN_USER)
    # Existing board/calibration/weights must remain exact. The active XML change
    # is explicitly authorized and is checked above instead of its old hash.
    firmware=json.loads((ROOT/'artifacts/real2sim/h7-bench-fixed300-20261021/firmware-machine-0.json').read_text())
    for name,digest in {**firmware['source_sha256'],**firmware['protected_sha256']}.items():
        if name.endswith('multimode_model3023/chuanliantui.xml'):continue
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    gain=training_model.wheel_response_parameters(gpu_source)
    velocity=np.array([[w,-w] for w in [-80.,-63.,-30.,-1.,0.,1.,30.,63.,80.]])
    command=np.array([[u,-u] for u in [-3.9,-3.,-.1,0.,.1,3.,3.9]])
    uu=np.repeat(command,len(velocity),axis=0);ww=np.tile(velocity,(len(command),1))
    actual=wheel_response_input(torch.tensor(uu),torch.tensor(ww),torch.tensor(gain)).numpy()*gain[:,0]
    expected=uu*gain[:,0]*np.maximum(0,1-np.maximum(0,np.sign(uu)*ww)/gain[:,1])**gain[:,2]
    formula_error=float(np.max(abs(actual-expected)));assert formula_error<1e-12
    # Explicitly cover zero input and the maximum low-speed gain once, not G².
    assert not np.any(actual[uu==0])
    np.testing.assert_allclose(actual[(uu[:,0]==3.9)&(ww[:,0]==0),0],3.9*gain[0,0])
    module=probe.load_data_module();session,pulses=module.load('validation-complete')
    assert session.model_path.resolve()==before.resolve(),'old recording did not load its exact archived model'
    saved=list(csv.DictReader((ROOT/'artifacts/real2sim/h7-wheel-best-20261021/study/predictions.csv').open()))
    errors=[];max_difference=0.;rows=[]
    for pulse in pulses:
        # Only initialize once. All fitted properties now come from active XML,
        # so no candidate parameters or future states are injected in the loop.
        pulse.fixture=probe.dynamics.Fixture(active,pulse.full_qpos,dt=pulse.dt)
        q,v=probe.previous.fast(pulse,np.zeros((2,3)))
        pred=pulse.sampled(v)
        old=[float(r['predicted_rad_s']) for r in saved if r['split']=='validation'
             and r['model']=='joint_sharp' and int(r['pulse'])==pulse.info['number']]
        assert len(old)==len(pred)
        max_difference=max(max_difference,float(np.max(abs(pred-old))))
        mask=pulse.acc|pulse.dec;errors.extend((pred-pulse.actual_v)[mask])
        for i in range(len(pred)):
            rows.append({'pulse':pulse.info['number'],'time_from_on_s':float(pulse.time[i]-pulse.on),
                         'predicted_rad_s':float(pred[i]),'actual_rad_s':float(pulse.actual_v[i])})
    assert max_difference<1e-8,max_difference
    metrics=probe.dynamics.stats(errors)
    target=json.loads((ROOT/'artifacts/real2sim/h7-wheel-best-20261021/selection.json').read_text())['validation_metrics']['rmse']
    assert abs(metrics['rmse']-target)<1e-8
    probe.previous.write_csv(args.out/'active-xml-predictions.csv',rows)
    _,coarse_pulses=module.load('validation-complete',dt=.002)
    coarse_errors=[]
    for pulse in coarse_pulses:
        pulse.fixture=probe.dynamics.Fixture(active,pulse.full_qpos,dt=pulse.dt)
        _,v=probe.previous.fast(pulse,np.zeros((2,3)))
        coarse_errors.extend((pulse.sampled(v)-pulse.actual_v)[pulse.acc|pulse.dec])
    coarse_metrics=probe.dynamics.stats(coarse_errors)
    assert np.isfinite(list(coarse_metrics.values())).all()
    result={'passed':True,'scope':check_shared_wheel_response.__doc__,'active_xml':str(active.relative_to(ROOT)),
            'active_xml_sha256':hashlib.sha256(active.read_bytes()).hexdigest(),
            'protected_fields_unchanged':list(fields),'H7_configuration_and_weights_unchanged':True,
            'native_vs_training_force_formula_max_difference':formula_error,'force_probes':int(actual.size),
            'gain_applied_once':True,'GPU_spec_has_no_user_gain':True,
            'historical_recording_model_hash_preserved':True,'active_xml_replay_max_difference':max_difference,
            'active_xml_replay_metrics':metrics,'no_training_or_hardware':True}
    result['native_2ms_replay_metrics']=coarse_metrics
    result['native_2ms_scope']='native float64 at training timestep with2ms ZOH input grid; not a GPU float32 trajectory comparison or measured delay'
    probe.save(args.out/'report.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


def check_usb_wheel_response():
    """GPU short-window recorded-torque/PD-target comparison of wheel response tau."""
    import time

    import numpy as np
    import torch
    from mjlab.managers.event_manager import RecomputeLevel
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig
    from ct_mjlab.envs.chuanliantui.huananhu_action import HuananhuPdAction
    from .replay_usb_pd_targets import sha,write
    from .check_usb_pd_short_windows import gravity

    p=argparse.ArgumentParser(check_usb_wheel_response.__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profiles',type=Path);p.add_argument('--rolling-only',action='store_true');a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    source=a.experiment/'mujoco-target-replay-01/inputs.npz';initial=a.experiment/'short-window-final-01'
    with np.load(source) as f:inputs={k:f[k].copy() for k in f.files}
    plan=json.loads((initial/'plan.json').read_text());profiles=[];qs=[];vs=[]
    candidates=json.loads(a.profiles.read_text()) if a.profiles else [dict(tau_ms=t) for t in (0,25,30,35)]
    if a.profiles:
        assert candidates[0]==dict(name='baseline') and len(candidates)<=24
        assert all(all(0<=c.get(key,1)<=4 for key in ('armature_scale','damping_scale','frictionloss_scale')) for c in candidates)
    with np.load(initial/'trajectories.npz') as f:
        starts=f['starts'].copy();n=len(starts)
        for mode in ('recorded_torque','PD_targets'):
            for j,c in enumerate(plan['profiles']):
                if c['plant']!='baseline':continue
                if a.rolling_only and c['name']!='rolling':continue
                for candidate in candidates:
                    profile=dict(mode=mode,initial=c['name'],tau_ms=candidate.get('tau_ms',0))
                    if a.profiles:profile['parameters']=candidate
                    profiles.append(profile)
                    qs.append(f['qpos'][0,j*n:(j+1)*n].copy());vs.append(f['initial_qvel'][j*n:(j+1)*n].copy())
    write(out/'plan.json',dict(profiles=profiles,starts_s=(starts*.002).tolist(),window_s=.2,
        source_sha256=sha(source),initial_sha256=sha(initial/'trajectories.npz'),
        criterion='Relative diagnostic gate only: in each initialization and both time partitions, wheel RMS <=90% baseline and leg/gravity RMS <=105% baseline. Not an absolute hardware tolerance or whole-robot acceptance.',
        caveat='Logged torque is controller request, not measured shaft torque. Base velocity/contact and initial motor response state remain assumptions.',training_updates=0))
    shutil.copy2(__file__,out/'source.py')
    cfg=FudanWalkCfg();cfg.control.leg_stiffness=60.;cfg.control.leg_damping=2.;cfg.control.wheel_stiffness=.1
    count=len(profiles)*n;env=FudanEnv(count,seed=30001,randomized=False,disturbances=DisturbanceConfig(),cfg=cfg)
    try:
        sim=env.env.sim;action=env.action;device=env.device;legs=[0,1,3,4];wheels=[2,5]
        qids=action._motor_q_adr;vids=action._motor_v_adr
        motors=[sim.mj_model.actuator('robot/'+name+'_motor').id for name in ('lf0','lf00','lfwheel','rf0','rf00','rfwheel')]
        if a.profiles:
            sim.expand_model_fields(('dof_armature','dof_damping','dof_frictionloss'))
            for j,c in enumerate(profiles):
                for field in ('armature','damping','frictionloss'):
                    getattr(sim.model,'dof_'+field)[j*n:(j+1)*n,vids[wheels]]*=c['parameters'].get(field+'_scale',1.)
            sim.recompute_constants(RecomputeLevel.set_const)
        write(out/'actual-wheel-parameters.json',{name:getattr(sim.model,'dof_'+name)[:,vids[wheels]].cpu().tolist() for name in ('armature','damping','frictionloss')})
        sim.data.qpos.copy_(torch.tensor(np.concatenate(qs),device=device,dtype=torch.float32));sim.data.qvel.copy_(torch.tensor(np.concatenate(vs),device=device,dtype=torch.float32))
        sim.data.ctrl.zero_();sim.forward();env.env.scene.update(dt=0.)
        tau=np.repeat([c['tau_ms'] for c in profiles],n)
        action.wheel_motor.configure(time_constant_ms=tau)
        direct=torch.tensor(np.repeat([c['mode']=='recorded_torque' for c in profiles],n),device=device)
        # 仅使用窗口开始之前的请求初始化响应状态，未来实测运动只参与评分。
        warm={}
        for value in sorted(set(c['tau_ms'] for c in profiles)):
            stream=inputs['recorded_torque'][:,wheels];state=stream[0].copy();before=[]
            alpha=1 if value==0 else -np.expm1(-.002/(value*.001))
            for request in stream:
                before.append(state.copy());state+=alpha*(request-state)
            warm[value]=np.asarray(before)[starts]
        action.wheel_motor.state.copy_(torch.tensor(np.concatenate([warm[c['tau_ms']] for c in profiles]),device=device,dtype=torch.float32))
        previous=action.wheel_motor.state.cpu().numpy().astype(float);alpha=-np.expm1(-.002/np.maximum(tau*.001,1e-12))[:,None]
        positions=[sim.data.qpos.cpu().numpy().copy()];velocities=[sim.data.qvel[:,vids].cpu().numpy().copy()];requests=[];outputs=[];max_error=0.;began=time.time()
        for step in range(100):
            target=torch.tensor(np.tile(inputs['target'][starts+step],(len(profiles),1)),device=device,dtype=torch.float32)
            raw=target.clone();raw[:,legs]=(target[:,legs]-action.nominal_positions[:,legs])/.5;raw[:,wheels]/=10
            action.process_actions(raw);HuananhuPdAction.apply_actions(action)
            request=action._torques.clone();logged=torch.tensor(np.tile(inputs['recorded_torque'][starts+step],(len(profiles),1)),device=device,dtype=torch.float32)
            request[direct]=logged[direct]
            assert (abs(request[:,legs])<=40.0001).all() and (abs(request[:,wheels])<=3.9001).all()
            output=request.clone();output[:,wheels]=action.wheel_motor.apply(request[:,wheels],sim.data.qvel[:,vids[wheels]])
            action._entity.set_joint_effort_target(output,joint_ids=action._physical_joint_ids);env.env.scene.write_data_to_sim()
            written=sim.data.ctrl[:,motors].cpu().numpy();r=request.cpu().numpy();expected=r.copy();previous+=alpha*(r[:,wheels]-previous);expected[:,wheels]=previous
            max_error=max(max_error,float(abs(written-expected).max()));requests.append(r);outputs.append(written)
            sim.step();env.env.scene.update(dt=.002)
            positions.append(sim.data.qpos.cpu().numpy().copy());velocities.append(sim.data.qvel[:,vids].cpu().numpy().copy())
        positions=np.asarray(positions);velocities=np.asarray(velocities);assert np.isfinite(positions).all() and np.isfinite(velocities).all() and max_error<1e-5
        np.savez_compressed(out/'traces.npz',qpos=positions,motor_velocity=velocities,request=np.asarray(requests),output=np.asarray(outputs),starts=starts,tau_ms=tau)
        ticks=starts[None,:]+np.arange(101)[:,None];rows=[]
        for j,c in enumerate(profiles):
            q=positions[:,j*n:(j+1)*n];v=velocities[:,j*n:(j+1)*n]
            leg_error=np.rad2deg(q[:,:,qids.cpu().numpy()[legs]]-inputs['current'][ticks][:,:,legs]);wheel_error=v[:,:,wheels]-inputs['velocity'][ticks][:,:,wheels]
            # 姿态实录为100Hz持有；沿用已冻结的50Hz参考姿态取同一时刻。
            reference=inputs['reference_qpos'][(ticks[::10]//10).ravel(),3:7]
            g=gravity(q[::10,:,3:7].reshape(-1,4));angle=np.rad2deg(np.arccos(np.clip((g*gravity(reference)).sum(-1),-1,1))).reshape(11,n)
            def body_angles(values):return np.c_[np.arctan2(-values[:,1],-values[:,2]),np.arcsin(values[:,0].clip(-1,1))]
            axes_error=np.rad2deg((body_angles(g)-body_angles(gravity(reference))+np.pi)%(2*np.pi)-np.pi).reshape(11,n,2)
            row=dict(profile=c)
            for label,mask in (('first16s',starts<8000),('last8s',starts>=8000)):
                row[label]=dict(leg_RMS_deg=float(np.sqrt(np.mean(leg_error[1:,mask]**2))),wheel_RMS_rad_s=float(np.sqrt(np.mean(wheel_error[1:,mask]**2))),
                    wheel_axes_RMS_rad_s=np.sqrt(np.mean(wheel_error[1:,mask]**2,axis=(0,1))).tolist(),gravity_RMS_deg=float(np.sqrt(np.mean(angle[1:,mask]**2))),
                    roll_RMS_deg=float(np.sqrt(np.mean(axes_error[1:,mask,0]**2))),pitch_RMS_deg=float(np.sqrt(np.mean(axes_error[1:,mask,1]**2))),
                    leg_max_error_deg=float(abs(leg_error[1:,mask]).max()))
            rows.append(row)
        verdicts=[]
        for row in rows:
            c=row['profile']
            if c['tau_ms']==0 and c.get('parameters',{}).get('name','baseline')=='baseline':continue
            base=next(r for r in rows if r['profile']['mode']==c['mode'] and r['profile']['initial']==c['initial'] and r['profile']['tau_ms']==0 and r['profile'].get('parameters',{}).get('name','baseline')=='baseline');ratios={}
            for part in ('first16s','last8s'):ratios[part]={k:row[part][k]/max(base[part][k],1e-12) for k in ('leg_RMS_deg','wheel_RMS_rad_s','gravity_RMS_deg')}
            passed=all(v['wheel_RMS_rad_s']<=.9 and v['leg_RMS_deg']<=1.05 and v['gravity_RMS_deg']<=1.05 for v in ratios.values())
            verdicts.append(dict(profile=c,ratios=ratios,passed=passed))
        write(out/'result.json',dict(complete=True,backend='mujoco_warp_gpu',worlds=count,steps_per_world=100,wall_s=time.time()-began,
            maximum_response_error_Nm=max_error,rows=rows,relative_diagnostic_verdicts=verdicts,training_updates=0,policy_forwards=0,absolute_real2sim_pass=False))
        print(json.dumps(dict(worlds=count,passed=sum(v['passed'] for v in verdicts),total=len(verdicts),rolling_rows=[r for r in rows if r['profile']['initial']=='rolling']),indent=2))
    finally:env.close()


def check_wheel_odometry():
    """Check signed encoder observations and run 20 teacher environments, without learning."""
    from dataclasses import asdict

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations as observations
    from ct_mjlab.smp.dataset import MotionDataset
    from ct_mjlab.smp.features import MotionStateReader
    from ct_mjlab.smp.ppo import SmpCommandCfg, reset_pose
    from ct_mjlab.wheel_odometry import WHEEL_ODOMETRY
    from scripts.agent.imitation.check_lqr_student_closed_loop import BridgeCfg, digest
    from scripts.agent.imitation.check_smp_policy_source import balance_substep


    @torch.inference_mode()
    def check(args):
        args.output.mkdir(parents=True, exist_ok=False)
        data = MotionDataset([args.dataset]);chosen = {}
        for episode in data.splits['train']:
            chosen.setdefault(episode['group_id'], episode)
        episodes = [chosen[k] for k in sorted(chosen)[:5]]
        assert len(episodes) == 5
        initial = []
        for episode in episodes:
            with np.load(episode['path']) as d:
                initial.append((d['initial_qpos'].copy(), d['initial_qvel'].copy()))
        cfg, train = task_registry.get_cfgs('smp', play=True)
        cfg.auto_reset=False;cfg.episode_length_s=21.
        cfg.commands['standup']=SmpCommandCfg()
        cfg.events['reset_pose']=EventTermCfg(func=reset_pose, mode='reset')
        cfg.metrics['source_balance']=MetricsTermCfg(func=balance_substep,per_substep=True,reduce='last')
        cfg.rewards={}
        cfg.actions['pd']=BridgeCfg(**{k:v for k,v in vars(cfg.actions['pd']).items() if k!='class_type'})
        cfg.actions['pd'].action_delay_s=None;cfg.actions['pd'].randomize_delays=False
        observations.configure_wheel_odometry(cfg)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=20,device=args.device)
        renderer=None
        try:
            raw=env.unwrapped;raw.reset(seed=42);action=raw.action_manager.get_term('pd')
            state=observations.get_state(raw);ids=torch.arange(20,device=raw.device)
            adr=state._motor_q_adr[4:6]
            origin=raw.sim.data.qpos[:,adr].clone()
            # 同轴向滚动为前进，反向为后退，两轮反向行驶为原地转向。
            increments=torch.tensor([[1.,-1.],[-1.,1.],[1.,1.],[20*np.pi,-20*np.pi]],device=raw.device).repeat(5,1)
            raw.sim.data.qpos[:,adr]=origin+increments;raw.sim.forward()
            expected=torch.tensor([.06,-.06,0.,1.2*np.pi],device=raw.device).repeat(5)[:,None]
            torch.testing.assert_close(state.wheel_travel(),expected,atol=3e-7,rtol=2e-6)
            q=raw.sim.data.qpos.clone();v=raw.sim.data.qvel.clone();fifo=action._action_history.clone()
            a=observations.wheel_actor_observation(raw);c=observations.wheel_critic_observation(raw)
            assert a.shape==(20,40) and c.shape==(20,83)
            torch.testing.assert_close(a[:,:39],state.actor(),atol=0,rtol=0)
            torch.testing.assert_close(c[:,:82],state.critic(),atol=0,rtol=0)
            torch.testing.assert_close(a[:,39:],expected,atol=3e-7,rtol=2e-6)
            torch.testing.assert_close(c[:,82:],a[:,39:],atol=0,rtol=0)
            torch.testing.assert_close(observations.wheel_actor_observation(raw),a,atol=0,rtol=0)
            assert torch.equal(q,raw.sim.data.qpos) and torch.equal(v,raw.sim.data.qvel)
            assert torch.equal(fifo,action._action_history)
            raw.sim.data.qpos[:,:2]+=10.;raw.sim.forward()
            torch.testing.assert_close(state.wheel_travel(),expected,atol=3e-7,rtol=2e-6)
            old_origin=state.wheel_origin.clone()
            observations.reset_observations(raw,ids[:1])
            assert state.wheel_travel()[0]==0
            torch.testing.assert_close(state.wheel_origin[1:],old_origin[1:],atol=0,rtol=0)
            torch.testing.assert_close(state.wheel_travel()[1:],expected[1:],atol=3e-7,rtol=2e-6)
            pairs=[(a,b) for a in (.002,.004) for b in (.002,.004)]
            raw.reset(seed=42)
            q=torch.tensor(np.array([q for pair in pairs for q,v in initial]),device=raw.device)
            v=torch.tensor(np.array([v for pair in pairs for q,v in initial]),device=raw.device)
            q[:,:2]=raw.scene.env_origins[:,:2]
            raw.sim.data.qpos.copy_(q);raw.sim.data.qvel.copy_(v);raw.sim.forward();action.reset()
            action.action_delay_steps[:]=torch.tensor([round(p[0]/.002) for p in pairs],device=raw.device).repeat_interleave(5)
            action.wheel_action_delay_steps[:]=torch.tensor([round(p[1]/.002) for p in pairs],device=raw.device).repeat_interleave(5)
            raw.command_manager.get_term('standup').ground_start[:]=True
            raw.command_manager.compute(dt=0.);observations.reset_observations(raw,ids)
            obs=raw.observation_manager.compute(update_history=True)
            assert not obs['actor'][:,39].any()
            raw._source_weight=float(raw.sim.get_default_field('body_mass')[raw.scene['robot'].indexing.body_ids].sum())*9.81
            raw._source_probe=dict(live=torch.ones(20,dtype=torch.bool,device=raw.device),hold=torch.zeros(20,dtype=torch.long,device=raw.device),
                strict_run=torch.zeros(20,dtype=torch.long,device=raw.device),strict_ever=torch.zeros(20,dtype=torch.bool,device=raw.device))
            reader=MotionStateReader(raw)
            buffers={key:[] for key in ('qpos','qvel','observation','action','features','teacher_phase','done')}
            for tick in range(2000):
                inputs=obs['actor'].clone()
                # 独立公式核对本拍输入：使用初态轮角，不使用世界坐标或教师参考。
                angles=raw.sim.data.qpos[:,adr]
                reference=q[:,adr]
                distance=.03*((angles[:,0]-reference[:,0])-(angles[:,1]-reference[:,1]))
                torch.testing.assert_close(inputs[:,39],distance,atol=3e-7,rtol=2e-6)
                obs,_,done,_=env.step(torch.zeros(20,6,device=raw.device))
                assert not done.any(), 'Unexpected termination in teacher observation check'
                values=dict(qpos=raw.sim.data.qpos,qvel=raw.sim.data.qvel,observation=inputs,action=action.raw_action,
                    features=reader.features(),teacher_phase=action.teacher.controller.standup.phase,done=done)
                for key,value in values.items():buffers[key].append(value.cpu().numpy().copy())
                if tick<20:assert not raw.sim.data.actuator_force[:,action.teacher.motor_actuators].any()
                if tick%500==0:print(f'teacher check {tick+1}/2000',flush=True)
            arrays={key:np.array(value) for key,value in buffers.items()}
            np.savez_compressed(args.output/'trace.npz',**arrays,initial_qpos=q.cpu().numpy(),initial_qvel=v.cpu().numpy())
            assert np.isfinite(arrays['observation']).all() and np.isfinite(arrays['action']).all()
            # 视频只展示实际教师回放，不能当作新增40维策略已学会。
            movie=args.output/'wheel-observation.mp4';model=raw.sim.mj_model
            model.vis.global_.offwidth=960;model.vis.global_.offheight=540
            renderer=mujoco.Renderer(model,width=960,height=540);display=mujoco.MjData(model)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.3
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',20)
            with imageio.get_writer(movie,fps=60,codec='libx264',quality=8,macro_block_size=1) as writer:
                for frame in range(1200):
                    tick=min(1999,max(0,round(frame/60/.01)-1))
                    display.qpos[:]=q[0].cpu().numpy() if frame==0 else arrays['qpos'][tick,0]
                    display.qvel[:]=0 if frame==0 else arrays['qvel'][tick,0]
                    camera.lookat[:]=display.qpos[:3];mujoco.mj_forward(model,display)
                    renderer.update_scene(display,camera=camera)
                    canvas=Image.fromarray(renderer.render());draw=ImageDraw.Draw(canvas)
                    draw.rectangle((0,0,960,95),fill='#15202b')
                    draw.text((10,5),'LQR教师实际回放｜新增轮式里程观测｜未训练新策略',font=font,fill='white')
                    draw.text((10,34),f't={frame/60:.2f}s | 输入轮式里程={arrays["observation"][tick,0,39]:+.4f}m | actor40 / critic83',font=font,fill='white')
                    draw.text((10,63),'从回合起点累计；不随停车、换命令或起立交接清零',font=font,fill='white')
                    writer.append_data(np.asarray(canvas))
            with imageio.get_reader(movie) as video:
                assert video.count_frames()==1200
                imageio.imwrite(args.output/'preview.png',video.get_data(1080))
            result=dict(passed=True,optimizer_updates=0,num_envs=20,duration_s=20.,wheel_odometry=WHEEL_ODOMETRY,
                forward_reverse_turn_and_multiturn_checked=True,world_translation_invariant=True,
                repeated_reads_and_pd_fifo_unchanged=True,partial_reset_isolated=True,
                actor_first39_critic_first82_unchanged=True,live_pre_step_encoder_pairs_checked=True,
                startup_actual_force_zero=True,strict_rise=int(raw._source_probe['strict_ever'].sum()),
                final_balance=int((raw._source_probe['hold']>=500).sum()),
                video=dict(path=movie.name,sha256=digest(movie),frames=1200,fps=60),trace_sha256=digest(args.output/'trace.npz'),
                checker_sha256=digest(__file__),scope='Observation and teacher execution checks only; no trained40D policy or hardware acceptance')
            (args.output/'check.json').write_text(json.dumps(result,indent=2)+'\n')
            from mjlab.utils.os import dump_yaml
            dump_yaml(args.output/'env.yaml',asdict(cfg));print(json.dumps(result,indent=2))
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=check_wheel_odometry.__doc__);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');check(p.parse_args())
