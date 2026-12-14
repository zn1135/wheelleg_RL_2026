"""real2sim / response inputs. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def extend_leg_response_inputs():
    """Freeze a longer same-trial torque/feedback window for post-fit free GPU validation."""
    import csv

    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser = argparse.ArgumentParser(extend_leg_response_inputs.__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--decoded', type=Path, required=True)
    parser.add_argument('--duration-s', type=float, default=23.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference/'report.json').read_text())
    decoded = json.loads((args.decoded/'report.json').read_text())
    assert decoded['stream_sha256'] == report['stream_sha256']
    start = report['window_start_board_s'];end = start + args.duration_s
    assert args.duration_s > report['duration_s']
    control=[];states={};geometry=[];sequences=[]
    with (args.decoded/'outputs.csv').open() as file:
        for row in csv.DictReader(file):
            t=int(row['begin_ns'])/1e9
            if not start-.1 <= t <= end+.1:
                continue
            sequences.append(int(row['sequence']))
            if row['kind']=='can':
                continue
            assert row['strategy']=='6' and row['fault']=='0'
            key=int(row['id'])
            if row['kind']=='control':
                assert int(row['flags_or_hal'])&62 == 60
                control.append([t,*[float(row[f'request_{i}_firmware_nm']) for i in range(6)]])
            elif row['kind']=='leg_state':
                assert max(float(row[f'leg_{i}_rx_age_us']) for i in range(4)) < 5000
                states[key]=[t,*[float(row[f'leg_{i}_position_rad']) for i in range(4)],
                             *[float(row[f'leg_{i}_velocity_rad_s']) for i in range(4)]]
            elif row['kind']=='leg_geometry':
                assert int(row['leg_valid_flags'])&15 == 15
                geometry.append([t,key,float(row['left_leg_length_m']),float(row['right_leg_length_m']),
                                 float(row['left_leg_test_target_m']),float(row['right_leg_test_target_m']),int(row['leg_valid_flags'])])
    assert not np.any(np.diff(sequences)!=1)
    control=np.asarray(control);geometry=np.asarray(geometry)
    assert np.max(np.diff(control[:,0])) <= .002
    paired=np.asarray([states[int(g[1])] for g in geometry])
    meta=json.loads((Path(report['session'])/'meta.json').read_text())
    config=Path(meta['machine_config']['path'])
    assert hashlib.sha256(config.read_bytes()).hexdigest()==report['config_sha256']
    sign,_=replay.mirror.load_mapping(config)
    steps=round(args.duration_s/report['dt_s'])
    times=np.arange(steps+1)*report['dt_s']
    indices=np.searchsorted(control[:,0],start+times[:-1],side='right')-1
    assert indices.min() >= 0
    torque=control[indices,1:]*sign
    old=np.load(args.reference/'replay.npz')
    assert np.array_equal(torque[:len(old['submitted_model_torque'])].astype(np.float32),
                          old['submitted_model_torque'][:,0].astype(np.float32))
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'replay.npz',time_s=times,qpos=old['qpos'][:1],qvel=old['qvel'][:1],
                        submitted_model_torque=torque[:,None,:],real_motor_state=paired,real_geometry=geometry)
    result={key:report[key] for key in ('spring_model','constraint_check','source_model','source_model_sha256',
                                       'config_sha256','stream_sha256','window_start_board_s','dt_s','session')}
    result.update(input_only=True,physics_steps=0,duration_s=args.duration_s,
                  sequence_contiguous=True,original_prefix_torques_identical=True,
                  max_control_gap_s=float(np.max(np.diff(control[:,0]))),source_reference=str(args.reference))
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    shutil.copy2(args.reference/'fixed-base-model.xml',args.output/'fixed-base-model.xml')
    shutil.copy2(Path(__file__),args.output/'extend_leg_response_inputs.py')
    print(json.dumps(result),flush=True)


def prepare_leg_memory_history():
    """Freeze only pre-window measurements for causal elastic-memory initialization; zero integration."""

    import numpy as np
    from scipy.signal import savgol_filter

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser=argparse.ArgumentParser(prepare_leg_memory_history.__doc__);parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    report=json.loads((args.reference/'report.json').read_text());session=Path(report['session'])
    meta=json.loads((session/'meta.json').read_text());config=Path(meta['machine_config']['path'])
    assert hashlib.sha256(config.read_bytes()).hexdigest()==report['config_sha256']
    start=report['window_start_board_s'];wire=replay.mirror.FrameParser();frames=[]
    for event in replay.mirror.iter_session_events(session):
        if event['type']!='data':continue
        for f in wire.feed(bytes.fromhex(event['data_hex'])):
            t=replay.mirror.read_u32(f[8:10])/1000
            if t>=start:continue
            if int(f[29])&31!=31 or f[31]<0 or f[31]>=5 or f[30]<0 or f[30]>=20:continue
            if not np.isfinite(f[np.r_[10:18,22:29,132:136]]).all():continue
            frames.append(np.r_[t,f[10:14],f[132:136],f[22:26]])
    raw=np.asarray(frames);assert len(raw)>=100,'No sufficient fresh pre-window history'
    raw=raw[np.r_[True,np.diff(raw[:,0])>0]]
    gaps=np.flatnonzero(np.diff(raw[:,0])>.05)
    if len(gaps):raw=raw[gaps[-1]+1:]
    assert len(raw)>=100,'Last source gap leaves too little reliable history'
    index=None
    for i in range(len(raw)-99):
        if raw[i+99,0]-raw[i,0]>.95 and np.max(np.ptp(raw[i:i+100,1:5],axis=0))<.003:
            index=i;break
    assert index is not None,'History has no stationary initialization interval'
    raw=raw[index:];sign,zero=replay.mirror.load_mapping(config)
    pose=replay.mirror.MirrorPose(args.reference/'fixed-base-model.xml',config)
    q=[]
    for row in raw:
        motor=(row[1:5]-zero)*sign[:4]
        assert all(pose._solve_leg(side,motor[side*2:side*2+2]) for side in (0,1)),'Past measured pose does not close'
        q.append(pose.data.qpos.copy())
    with np.load(args.reference/'replay.npz') as saved:
        q.append(saved['qpos'][0,0].copy())
    t=np.r_[raw[:,0],start];q=np.asarray(q)
    # 平滑只用于估计窗口开始前的速度，不使用窗口后的任何测量。
    velocity=np.gradient(q,t,axis=0)
    if len(q)>=11:velocity=savgol_filter(velocity,11,3,axis=0)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'history.npz',time_board_s=t,qpos=q,qvel=velocity,
                        initial_model_torque_nm=raw[0,5:9]*sign[:4],initial_base_quat=raw[0,9:13],
                        recording_sha256=np.array(report['stream_sha256']),source_model_sha256=np.array(report['source_model_sha256']),
                        config_sha256=np.array(report['config_sha256']))
    result=dict(scope='causal initial-memory state estimation input only; never a future leg-state forcing input',
                session=str(session),reference=str(args.reference),recording_sha256=report['stream_sha256'],source_model_sha256=report['source_model_sha256'],
                time_range_board_s=[float(t[0]),float(t[-1])],selected_window_start_board_s=start,samples=len(q),
                maximum_source_gap_s=float(np.max(np.diff(t))),future_measurements_used=False,environment_steps=0,
                history_sha256=hashlib.sha256((args.output/'history.npz').read_bytes()).hexdigest(),
                limitations=['Only the final contiguous fresh history is used',
                             'Internal memory before the first recorded stationary pose remains conditionally initialized',
                             'Measured-position quantization and derivative smoothing affect the observer'])
    assert t[-1]<=start and np.all(np.diff(t)>0)
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


def prepare_leg_supported_stribeck():
    """Seed static/sliding resistance with an explicitly supported extension end; no integration."""
    import copy

    import numpy as np

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse

    parser = argparse.ArgumentParser(prepare_leg_supported_stribeck.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    root = Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    raw = [inverse.load('wide', root/'inverse-preload-hypothesis'), inverse.load('slow', root/'inverse-near-slow'),
           inverse.load('fast', root/'inverse-near-fast'),
           inverse.load('original', Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original'))]
    data = copy.deepcopy(raw)
    for d in data:
        # 只在种子回归排除伸长端；GPU仍从原始起点完整积分，不排除任何评分样本。
        for j in range(4): d['velocity'][d['compression'][:, j//2] < .008, j] = 0.
    inverse.ALL = data
    fits = []
    for common, damping, fixed in [(False, False, None), (False, True, None), (False, False, 150.), (True, False, None)]:
        fits.append(inverse.fit(data, common_spring=common, fit_damping=damping, fixed_reference=fixed))
    candidates = []
    for fit in fits:
        p = fit['parameters']; capacities = []
        for j in range(4):
            loads = []
            for d in raw:
                force = np.asarray(p['spring_reference_force_n'])+np.asarray(p['spring_stiffness_n_m'])*(d['compression']-.005)-np.asarray(p['spring_damping_ns_m'])*d['qvel'][:, inverse.SLIDE_INDEX]
                residual = d['target']-np.einsum('tij,tj->ti', d['spring_basis_nm_per_n'], force)
                quiet = (abs(d['velocity'][:, j]) < .005) & (d['compression'][:, j//2] >= .008)
                quiet[:10] = quiet[-10:] = False
                loads.extend(abs(residual[quiet, j]).tolist())
            capacities.append(max(float(np.percentile(loads, 90)), p['motor_dynamic_positive_nm'][j], p['motor_dynamic_negative_nm'][j]))
        for static_scale in (.75, 1., 1.25):
            for speed in (.005, .015, .04, .1):
                profile = copy.deepcopy(p)
                profile.update(friction_nm=np.maximum(np.asarray(capacities)*static_scale,
                    np.maximum(p['motor_dynamic_positive_nm'], p['motor_dynamic_negative_nm'])).tolist(),
                    damping_nms_rad=np.maximum(p['damping_nms_rad'], .05).tolist(),
                    motor_velocity_scale_rad_s=[speed]*4, armature_kg_m2=[.015795]*4, spring_force_limit_n=[600.]*2,
                    spring_extension_stop_m=[.00737, .00737745], spring_extension_margin_m=[.001]*2)
                for key in ('motor_dynamic_positive_nm', 'motor_dynamic_negative_nm'):
                    profile[key] = np.maximum(profile[key], .02).tolist()
                profile['friction_nm'] = np.maximum(profile['friction_nm'], np.maximum(profile['motor_dynamic_positive_nm'], profile['motor_dynamic_negative_nm'])).tolist()
                candidates.append(profile)
    (args.output/'parameters.json').write_text(json.dumps(candidates, indent=2)+'\n')
    (args.output/'report.json').write_text(json.dumps(dict(scope='Conditional inverse seeds only; extension support is a diagnostic hypothesis',
        environment_steps=0, seed_only_minimum_compression_m=.008, full_gpu_scoring_must_include_original_start=True,
        fits=fits, candidates=len(candidates), sources=[dict(name=d['name'], source=d['source'],
        sha256=hashlib.sha256((Path(d['source'])/'inverse-loads.npz').read_bytes()).hexdigest()) for d in raw]), indent=2)+'\n')
    print(json.dumps(dict(candidates=len(candidates), fits=[f['parameters'] for f in fits]), indent=2))


def prepare_length_response_fit():
    """Freeze measured length-only replay inputs and verify the archived firmware controller."""
    import ctypes
    import os
    import subprocess
    import tempfile

    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from scripts.agent.real2sim.precheck_right_leg_pose import State, mirror

    parser=argparse.ArgumentParser(prepare_length_response_fit.__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3]
    audit=json.loads((args.audit/'report.json').read_text())
    meta=json.loads((args.session/'meta.json').read_text())
    manifest=json.loads((args.release/'firmware-manifest.json').read_text())
    assert meta['complete'] and len(audit['runs'])==1
    assert not audit['sequence_gap_count'] and not audit['crc_rejected']
    assert manifest['candidate']['sha256']==meta['firmware_manifest']['expected_build']['candidate']['sha256']
    with np.load(args.audit/'paired-records.npz') as source: rows={k:source[f'kind{k}'] for k in (1,3,4,5)}
    maps={k:{int(row[4]):row for row in values} for k,values in rows.items()}
    ids=sorted(set.intersection(*(set(values) for values in maps.values())),key=lambda key:maps[5][key][14])
    control,state,geometry,target=[np.array([maps[k][key] for key in ids]) for k in (1,3,4,5)]
    assert len(ids)==len(rows[5]) and np.all(np.diff(target[:,14])==2) and target[0,14]==0
    assert np.all((target[:,20].astype(int)&31)==17) and not np.any(control[:,[6,7,10,11]])
    assert not np.any(control[:,5]) and not np.any((target[:,20].astype(int)>>8)&15)
    stream=args.session/'stream.jsonl';digest=hashlib.sha256();frame_parser=mirror.FrameParser();frames=[]
    with stream.open('rb') as file:
        file.seek(audit['stream_window_start_byte'])
        while file.tell()<audit['stream_window_end_byte']:
            line=file.readline();assert file.tell()<=audit['stream_window_end_byte']
            digest.update(line);event=json.loads(line)
            if event['type']=='data': frames.extend(frame_parser.feed(bytes.fromhex(event['data_hex'])))
    assert digest.hexdigest()==audit['stream_window_sha256']
    frame=np.asarray(frames);ft=np.array([mirror.read_u32(row[8:10])/1000 for row in frame])
    assert np.all(np.diff(ft)>0)
    config_relative='deployment/H7_RL_ros/imcalib/config/machine_config.c'
    config=args.release/'source'/config_relative
    assert hashlib.sha256(config.read_bytes()).hexdigest()==manifest['sources'][config_relative]
    recorder_config=root/meta['machine_config']['project_path']
    assert hashlib.sha256(recorder_config.read_bytes()).hexdigest()==meta['machine_config']['sha256']
    recorder_mapping=mirror.load_mapping(recorder_config)
    actual_mapping=mirror.load_mapping(config)
    assert all(np.array_equal(a,b) for a,b in zip(recorder_mapping,actual_mapping))
    assert hashlib.sha256(mirror.MODEL.read_bytes()).hexdigest()==meta['model']['sha256']
    pose=mirror.MirrorPose(machine_config=config)
    reference=root/'artifacts/pace-joint-capture/20261108-lowfreq-load-fit-01'
    model=mujoco.MjModel.from_xml_path(str(reference/'gpu-replay/model.xml'))
    model.geom_contype[:]=model.geom_conaffinity[:]=0
    mujoco.mj_saveLastXML(str(args.output/'model.xml'),model)
    q0=pose.sign[:4]*(state[0,6:10]-pose.zero)
    for side in (0,1): assert pose._solve_leg(side,q0[2*side:2*side+2])
    initial_q=np.array([pose.data.qpos[pose.model.joint(model.joint(j).name).qposadr[0]] for j in range(model.njnt)])
    initial_v=np.zeros(model.nv)  # 首帧静止；原速度±.01099rad/s为12bit半格，不当作真实初速。
    mq=np.array([model.joint(n).qposadr[0] for n in mirror.MOTORS[:4]])
    mv=np.array([model.joint(n).dofadr[0] for n in mirror.MOTORS[:4]])
    sign=pose.sign[:4];zero=pose.zero
    real_q=(state[:,6:10]-zero)*sign;real_v=state[:,10:14]*sign
    desired_q=(target[:,6:10]-zero)*sign;actual_tau=control[:,6:10]*sign
    age=np.column_stack((state[:,14:16],np.array([np.frombuffer(np.array(row[16:20],dtype='<i2').tobytes(),dtype='<u4') for row in state])))
    age+=((control[:,2]-state[:,2])/1000)[:,None]
    assert np.max(age)<5000 and np.min(age)>=0
    bt=target[:,2]/1e9
    quat=frame[:,22:26].copy()
    for i in range(1,len(quat)):
        if quat[i]@quat[i-1]<0: quat[i]*=-1
    qinterp=np.column_stack([np.interp(bt,ft,quat[:,j]) for j in range(4)])
    qinterp/=np.linalg.norm(qinterp,axis=1,keepdims=True)
    body_rotation=Rotation.from_quat(qinterp[:,[1,2,3,0]]).as_matrix()
    model_rotation=Rotation.from_quat(model.body('base_link').quat[[1,2,3,0]]).as_matrix()
    gravity=np.einsum('tji,j->ti',body_rotation,model.opt.gravity)@model_rotation.T
    direction=gravity/np.linalg.norm(gravity,axis=1,keepdims=True)
    gravity_span=float(np.degrees(np.max(np.arccos(np.clip(direction@direction[0],-1,1)))))
    algorithm=args.release/'source/deployment/H7_RL_ros/imcalib/Algorithm'
    for name in ('joint_capture.c','joint_capture.h','joint_chirp.c','joint_chirp.h','joint_pose_load.h'):
        assert hashlib.sha256((algorithm/name).read_bytes()).hexdigest()==manifest['sources']['deployment/H7_RL_ros/imcalib/Algorithm/'+name]
    f4=ctypes.c_float*4;s6=ctypes.c_int8*6
    ff=np.zeros_like(desired_q);desired_v=np.zeros_like(desired_q);request_error=target_error=0.
    with tempfile.TemporaryDirectory() as temp:
        library=Path(temp)/'controller.so'
        subprocess.run([os.environ.get('CC','cc'),'-std=c11','-O2','-shared','-fPIC',str(algorithm/'joint_capture.c'),str(algorithm/'joint_chirp.c'),'-lm','-o',str(library)],check=True)
        lib=ctypes.CDLL(str(library));generate=lib.Joint_Pose_Target;update=lib.Joint_Capture_Update
        generate.argtypes=[ctypes.c_uint32,ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_int8),ctypes.POINTER(ctypes.c_float),ctypes.c_float,ctypes.c_float,*([ctypes.POINTER(ctypes.c_float)]*3),ctypes.POINTER(ctypes.c_uint8)]
        update.argtypes=[ctypes.POINTER(State),ctypes.c_uint32,ctypes.c_uint8,*([ctypes.POINTER(ctypes.c_float)]*3),ctypes.POINTER(ctypes.c_int8),*([ctypes.POINTER(ctypes.c_float)]*3),ctypes.c_float,ctypes.c_float,ctypes.c_float,ctypes.POINTER(ctypes.c_float)]
        cstate=State();previous=control[0,6:10].copy();sgn=s6(*pose.sign.astype(int));z=f4(*zero)
        for i in range(len(bt)):
            tgt,vel,load,stage=f4(),f4(),f4(),ctypes.c_uint8()
            if i and target[i,14]>=25000:
                ff[i]=ff[i-1];desired_v[i]=desired_v[i-1]
            else:
                assert generate(int(target[i,14]),f4(*q0),sgn,z,.21,.25,tgt,vel,load,ctypes.byref(stage))
                ff[i]=load[:];desired_v[i]=vel[:]
                target_error=max(target_error,float(abs(np.array(tgt[:])-desired_q[i]).max()))
            output=f4()
            assert update(ctypes.byref(cstate),int(target[i,14]),1,f4(*state[i,6:10]),f4(*state[i,10:14]),f4(*previous),sgn,z,f4(60,60,60,60),f4(2,2,2,2),.21,.25,40.,output)
            request_error=max(request_error,float(abs(np.array(output[:])-control[i,6:10]).max()))
            previous=control[i,6:10]
    assert target_error<2e-6 and request_error<.01,(target_error,request_error)
    # 导出量化格只引用首帧与已有MIT量程；不更改实机零点、极性或量程。
    inputs=dict(time_s=target[:,14]/1000,board_s=bt,real_q=real_q,real_v=real_v,recorded_tau=actual_tau,
                target_q=desired_q,target_v=desired_v,feedforward=ff,initial_q=initial_q,initial_v=initial_v,
                initial_request=actual_tau[0],initial_sensor_q=real_q[0],initial_sensor_v=real_v[0],
                delay_s=age*1e-6,gravity=gravity,initial_q0=q0,sign=sign,zero=zero,
                position_quantum=np.full(4,2*3.14159/65535),velocity_quantum=np.full(4,2*45/4095),
                torque_quantum=np.full(4,2*54/4095),real_length=geometry[:,11:13],
                real_angle=np.column_stack((geometry[:,13],np.array([np.frombuffer(np.uint32(v).tobytes(),dtype='<f4')[0] for v in geometry[:,14]]))),mq=mq,mv=mv)
    np.savez_compressed(args.output/'inputs.npz',**inputs)
    shutil.copy2(reference/'parameters.json',args.output/'baseline-parameters.json')
    report=dict(scope='Frozen real inputs; C reconstruction only, no physics or hardware',samples=len(bt),duration_s=float(inputs['time_s'][-1]),
                source_window_sha256=audit['stream_window_sha256'],source_session=str(args.session.resolve()),source_audit=str(args.audit.resolve()),
                source_release=str(args.release.resolve()),input_npz_sha256=hashlib.sha256((args.output/'inputs.npz').read_bytes()).hexdigest(),
                controller_request_reconstruction_max_nm=request_error,target_reconstruction_max_rad=target_error,
                recorded_gravity_span_deg=gravity_span,feedback_delay_range_ms=[float(age.min()/1000),float(age.max()/1000)],
                recorder_config_metadata_mismatch=meta['machine_config']['sha256']!=manifest['sources'][config_relative],
                recorder_and_flashed_model_sign_zero_identical=True,actual_config_sha256=manifest['sources'][config_relative],
                initial_velocity_policy='stationary zero; raw velocity half-code retained in fixed feedback quantizer',
                protected_sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (mirror.MODEL,config)},new_physics_steps=0)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copy2(__file__,args.output/'prepare_length_response_fit.py')
    print(json.dumps(report,indent=2),flush=True)


def prepare_single_leg_pose_load():
    """Export the frozen right-leg model hold-torque table for the slow hardware trial."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.control_leg_pose_gpu import inverse_pose, mirror, initial_preload, gas_spring_force

    parser = argparse.ArgumentParser(prepare_single_leg_pose_load.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    reference = root / 'artifacts/pace-joint-capture/20261108-lowfreq-load-fit-01'
    parameters = reference / 'parameters.json'
    params = json.loads(parameters.read_text())
    model = mujoco.MjModel.from_xml_path(str(reference / 'gpu-replay/model.xml'))
    data = mujoco.MjData(model)
    pose = mirror.MirrorPose(machine_config=root / 'deployment/H7_RL_ros/imcalib/config/machine_config.c')
    source_q = [pose.model.joint(model.joint(j).name).qposadr[0] for j in range(model.njnt)]
    sq = [model.joint(s + '_spring2_joint').qposadr[0] for s in ('left', 'right')]
    qref = np.array(params['reference_q_model_rad'])
    stiffness = np.array(params['stiffness_nm_rad'])
    lengths = np.arange(180, 341, 10) / 1000
    angles = np.deg2rad(np.arange(-10, 41, 5))

    def torque(length, angle):
        q = qref.copy()
        q[2:] = (inverse_pose(length, angle) - pose.zero[2:]) * pose.sign[2:4]
        for side in (0, 1):
            assert pose._solve_leg(side, q[2 * side:2 * side + 2])
        data.qpos[:] = pose.data.qpos[source_q]
        data.qvel[:] = 0
        residual, _ = initial_preload(model, data, np.zeros(4), initial_spring_force=gas_spring_force(data.qpos[sq], np.zeros(2)))
        return (-residual + params['bias_nm'] + (q - qref) @ stiffness.T)[2:]

    table = np.array([[torque(length, angle) for angle in angles] for length in lengths])
    errors = []
    for length in (lengths[:-1] + lengths[1:]) / 2:
        for angle in (angles[:-1] + angles[1:]) / 2:
            i = np.searchsorted(lengths, length) - 1
            j = np.searchsorted(angles, angle) - 1
            errors.append(table[i:i + 2, j:j + 2].mean(axis=(0, 1)) - torque(length, angle))
    digest = hashlib.sha256(parameters.read_bytes()).hexdigest()
    rows = ',\n'.join('    {' + ', '.join('{' + ', '.join(f'{v:.9g}f' if not float(v).is_integer() else f'{v:.1f}f' for v in pair) + '}' for pair in row) + '}' for row in table)
    header = ('/* Right-leg MODEL-coordinate hold torque, Nm; frozen local-load candidate ' + digest + '.\n'
              ' * Length180..340mm/10mm, body-vertical angle -10..40deg/5deg.\n'
              ' * Includes nominal gravity/spring + fitted local conservative load; excludes dry friction.\n'
              ' * Diagnostic feedforward only; no encoder/polarity/torque-scale calibration. */\n'
              '#ifndef JOINT_POSE_LOAD_H\n#define JOINT_POSE_LOAD_H\n'
              'static const float joint_pose_load[17][11][2] = {\n' + rows + '\n};\n#endif\n')
    (args.output / 'joint_pose_load.h').write_text(header)
    (args.output / 'parameters.json').write_bytes(parameters.read_bytes())
    report = dict(parameters_sha256=digest, side='robot_right', length_mm=[180, 340, 10], angle_deg=[-10, 40, 5],
                  max_midpoint_interpolation_error_nm=np.max(abs(np.array(errors)), axis=0).tolist(),
                  new_physics_steps=0, hardware_commands=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
