"""real2sim / load diagnostics. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def diagnose_leg_base_motion():
    """Quantify recorded support rotation in inverse loads; no integration or leg forcing."""

    import mujoco
    import numpy as np
    from scipy.signal import savgol_filter

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser=argparse.ArgumentParser(diagnose_leg_base_motion.__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--inverse',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    report=json.loads((args.reference/'report.json').read_text());session=Path(report['session'])
    parser_wire=replay.mirror.FrameParser();samples=[]
    for event in replay.mirror.iter_session_events(session):
        if event['type']!='data':continue
        for frame in parser_wire.feed(bytes.fromhex(event['data_hex'])):
            t=replay.mirror.read_u32(frame[8:10])/1000
            if report['window_start_board_s']-.1<=t<=report['window_start_board_s']+report['duration_s']+.1:
                samples.append([t,*frame[22:29]])
    samples=np.asarray(samples);source=np.load(args.inverse/'inverse-loads.npz')
    t=source['time_s']+report['window_start_board_s'];q=source['qpos'];v=source['qvel'];a=source['qacc']
    quat=np.column_stack([np.interp(t,samples[:,0],samples[:,1+j]) for j in range(4)]);quat/=np.linalg.norm(quat,axis=1,keepdims=True)
    gyro=np.column_stack([np.interp(t,samples[:,0],samples[:,5+j]) for j in range(3)])
    gyro=savgol_filter(gyro,11,3,axis=0);alpha=savgol_filter(gyro,11,3,deriv=1,delta=.01,axis=0)
    quaternion_rate=[]
    for first,second in zip(quat[:-1],quat[1:]):
        angular=np.empty(3);mujoco.mju_subQuat(angular,second,first);quaternion_rate.append(angular/.01)
    quaternion_rate=np.asarray(quaternion_rate)
    model=mujoco.MjModel.from_xml_path(report['source_model']);model.opt.jacobian=mujoco.mjtJacobian.mjJAC_DENSE
    model.geom_contype[:]=model.geom_conaffinity[:]=0
    mv=[model.joint(n).dofadr[0] for n in replay.mirror.MOTORS[:4]]
    model.dof_armature[mv]=.015795;model.dof_damping[mv]=0.;model.dof_frictionloss[mv]=0.
    mujoco.mj_setConst(model,mujoco.MjData(model));data=mujoco.MjData(model)
    fixed=mujoco.MjModel.from_xml_path(str(args.reference/'fixed-base-model.xml'))
    joints=[fixed.joint(j).name for j in range(fixed.njnt)]
    wheel=[model.joint(n).dofadr[0] for n in replay.mirror.MOTORS[4:]]
    passive=[i for i in range(6,model.nv) if i not in mv+wheel]
    delta=[];base_required=[]
    for index in range(len(q)):
        data.qpos[:3]=[0.,0.,.35];data.qpos[3:7]=quat[index];data.qvel[:]=0.
        acceleration=np.zeros(model.nv)
        for name in joints:
            src=fixed.joint(name);dst=model.joint(name)
            data.qpos[dst.qposadr[0]]=q[index,src.qposadr[0]]
            data.qvel[dst.dofadr[0]]=v[index,src.dofadr[0]]
            acceleration[dst.dofadr[0]]=a[index,src.dofadr[0]]
        mujoco.mj_forward(model,data)
        rows=data.efc_type[:data.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY
        jac=data.efc_J.reshape(data.nefc,model.nv)[rows]
        tangent=np.zeros((model.nv,4));tangent[mv]=np.eye(4)
        tangent[passive]=np.linalg.lstsq(jac[:,passive],-jac[:,mv],rcond=None)[0]
        force=np.empty(model.nv);mujoco.mj_mulM(model,data,force,acceleration)
        nominal=tangent.T@(force+data.qfrc_bias-data.qfrc_passive)
        data.qvel[3:6]=gyro[index];acceleration[3:6]=alpha[index]
        mujoco.mj_forward(model,data);mujoco.mj_mulM(model,data,force,acceleration)
        actual=tangent.T@(force+data.qfrc_bias-data.qfrc_passive)
        delta.append(actual-nominal);base_required.append(actual)
    delta=np.asarray(delta)
    result=dict(scope='measured base-rotation inverse-load sensitivity; translation absent; gyro may include vibration/noise',
                environment_steps=0,recording_sha256=report['stream_sha256'],
                source_model_sha256=hashlib.sha256(Path(report['source_model']).read_bytes()).hexdigest(),
                relative_motor_load_rms_nm=np.sqrt(np.mean(delta**2,axis=0)).tolist(),
                relative_motor_load_abs_p95_nm=np.percentile(abs(delta),95,axis=0).tolist(),relative_motor_load_max_nm=abs(delta).max(0).tolist(),
                smoothed_gyro_rms_rad_s=np.sqrt(np.mean(gyro**2,axis=0)).tolist(),
                quaternion_rate_rms_rad_s=np.sqrt(np.mean(quaternion_rate**2,axis=0)).tolist(),
                gyro_minus_quaternion_rate_rms_rad_s=np.sqrt(np.mean((gyro[:-1]-quaternion_rate)**2,axis=0)).tolist(),
                limitations=['Not a measured translation or complete moving-fixture boundary',
                             'No measured leg poses are applied to an autonomous simulation',
                             'Computed inverse-load differences are diagnostic, not an adopted force correction'])
    np.savez_compressed(args.output/'base-motion.npz',time_s=t-t[0],quat=quat,gyro=gyro,alpha=alpha,relative_motor_load_nm=delta,quaternion_rate=quaternion_rate)
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


def diagnose_leg_breakaway():
    """Find measured rest-to-motion events and compare conditional breakaway loads; no integration."""

    import numpy as np
    from scipy.optimize import lsq_linear

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse

    parser = argparse.ArgumentParser(diagnose_leg_breakaway.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    root = Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    datasets = [inverse.load('wide', root/'inverse-preload-hypothesis'),
                inverse.load('original', Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original')),
                inverse.load('slow', root/'inverse-near-slow'), inverse.load('fast', root/'inverse-near-fast')]
    events = []; checks = []
    for data in datasets:
        force = 150.+750.*(data['compression']-.005)-50.*data['qvel'][:, inverse.SLIDE_INDEX]
        residual = data['target']-np.einsum('tij,tj->ti', data['spring_basis_nm_per_n'], force)
        for motor in range(4):
            q = data['qpos'][:, inverse.MOTOR_INDEX[motor]]; v = data['velocity'][:, motor]
            last = -100
            for i in range(35, len(q)-15):
                if i-last < 40 or abs(v[i]) < .03: continue
                quiet = q[i-30:i-10]
                if np.ptp(quiet) > .0015 or np.max(abs(v[i-30:i-10])) > .012: continue
                displacement = q[i+10]-np.median(quiet)
                if abs(displacement) < .003 or np.sign(displacement) != np.sign(v[i]): continue
                sign = np.sign(displacement); last = i
                # 用起动附近的稳健中位数，避免把一次求二阶导的尖峰当静摩擦阈值。
                load = float(np.median(residual[i-2:i+3, motor]))
                events.append(dict(dataset=data['name'], motor=['lf0', 'lf00', 'rf0', 'rf00'][motor],
                    motor_index=motor, time_s=float(data['time_s'][i]), motion_sign=float(sign),
                    previous_quiet_span_deg=float(np.rad2deg(np.ptp(quiet))),
                    next_100ms_displacement_deg=float(np.rad2deg(displacement)),
                    request_nm=float(np.median(data['drive_torque_nm'][i-2:i+3, motor])),
                    compression_m=float(data['compression'][i, motor//2]),
                    conditional_signed_breakaway_nm=float(sign*load), conditional_residual_nm=load,
                    velocity_rad_s=float(v[i]), other_motor_velocity_rad_s=float(data['velocity'][i, motor^1])))
        checks.append(dict(name=data['name'], source=data['source'], recording_sha256=data['stream_sha256'],
                           inverse_sha256=hashlib.sha256((Path(data['source'])/'inverse-loads.npz').read_bytes()).hexdigest()))
    summaries = []
    for motor in range(4):
        group = [e for e in events if e['motor_index'] == motor]
        row = dict(motor=['lf0', 'lf00', 'rf0', 'rf00'][motor], events=len(group))
        if group:
            y = np.array([e['conditional_signed_breakaway_nm'] for e in group])
            request = np.array([abs(e['request_nm']) for e in group])
            compression = np.array([e['compression_m'] for e in group])
            models = dict(constant=np.ones((len(group), 1)), load=np.column_stack((np.ones(len(group)), request)),
                          compression=np.column_stack((np.ones(len(group)), compression/.01)))
            row.update(negative_conditional_load_events=int(np.sum(y < 0)), request_range_nm=[float(request.min()), float(request.max())],
                       compression_range_mm=[float(compression.min()*1000), float(compression.max()*1000)], models={})
            for name, a in models.items():
                upper = [20.] if name == 'constant' else [20., 1. if name == 'load' else 20.]
                fit = lsq_linear(a, y, bounds=(0., upper))
                row['models'][name] = dict(coefficients=fit.x.tolist(), rmse_nm=float(np.sqrt(np.mean((a@fit.x-y)**2))),
                                           rank=int(np.linalg.matrix_rank(a)))
        summaries.append(row)
    report = dict(scope='Conditional event diagnostic only; no physical friction calibration or response acceptance',
                  environment_steps=0, spring_assumption=dict(reference_force_n=150., stiffness_n_m=750., damping_ns_m=50.),
                  event_definition='200ms nearly still, 100ms derivative guard, then >0.03rad/s and >0.003rad displacement in next100ms',
                  sources=checks, summaries=summaries, events=events,
                  limitations=['Smoothed inverse derivatives and nominal mass affect event load estimates',
                               'Spring and seal losses have not been independently measured',
                               'Request torque is not an independent shaft-torque measurement',
                               'Event regressions are descriptive; full continuous GPU response gates remain unchanged'])
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(summaries, indent=2))


def diagnose_leg_common_load():
    """Separate spring-independent common loads from directional resistance; no integration."""

    import numpy as np
    from scipy.optimize import lsq_linear

    from scripts.agent.real2sim.fit_leg_inverse_curve import load

    parser = argparse.ArgumentParser(diagnose_leg_common_load.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    root = Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    data = [load('wide', root/'inverse-preload-hypothesis'), load('slow', root/'inverse-near-slow'),
            load('fast', root/'inverse-near-fast'),
            load('original', Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original'))]
    results = []
    for side in (0, 1):
        arrays = []; targets = []; groups = []; cancellation = 0.
        section = slice(2*side, 2*side+2)
        for d in data:
            cancellation = max(cancellation, float(np.max(abs(d['spring_basis_nm_per_n'][:, section, side].sum(1)))))
            v = d['velocity'][:, section]
            mask = (abs(v) > .03).all(1) & (v[:, 0]*v[:, 1] < 0)
            mask[:10] = mask[-10:] = False
            # 两个主动关节都运动且反向时，相加消去气弹簧负载；只剩共同方向的负载。
            design = np.column_stack((v[:, 0] > 0, -(v[:, 0] < 0).astype(float),
                                      v[:, 1] > 0, -(v[:, 1] < 0).astype(float), v))
            target = d['target'][:, section].sum(1)
            arrays.append(design[mask]/np.sqrt(max(mask.sum(), 1)))
            targets.append(target[mask]/np.sqrt(max(mask.sum(), 1)))
            groups.append((d['name'], design[mask], target[mask]))
        require_cancellation = cancellation < 1e-8
        assert require_cancellation, 'Spring does not cancel in the common motor direction'
        a = np.concatenate(arrays); b = np.concatenate(targets)
        symmetric = np.column_stack((a[:, 0]+a[:, 1], a[:, 2]+a[:, 3], a[:, 4:6]))
        sym = lsq_linear(symmetric, b, bounds=(0., 8.)).x
        # 设计矩阵不满秩；小正则只挑选一种最小范数种子，不声称单项阻力被辨识。
        directional = lsq_linear(np.vstack((a, np.eye(6)*.001)), np.r_[b, np.zeros(6)], bounds=(0., 8.)).x
        row = dict(side=['lf', 'rf'][side], spring_common_basis_max_m=cancellation,
                   independent_combinations=int(np.linalg.matrix_rank(a)), coefficient_count=6,
                   minimum_norm_directional_coefficients=directional.tolist(), symmetric_coefficients=sym.tolist(), groups=[])
        for name, design, target in groups:
            xs = np.column_stack((design[:, 0]+design[:, 1], design[:, 2]+design[:, 3], design[:, 4:6]))
            row['groups'].append(dict(dataset=name, samples=len(target),
                symmetric_rmse_nm=float(np.sqrt(np.mean((xs@sym-target)**2))) if len(target) else None,
                directional_rmse_nm=float(np.sqrt(np.mean((design@directional-target)**2))) if len(target) else None))
        results.append(row)
    report = dict(scope='Conditional inverse-load diagnosis only; not a physical calibration or response acceptance',
                  environment_steps=0, results=results,
                  sources=[dict(name=d['name'], path=d['source'], stream_sha256=d['stream_sha256'],
                                inverse_sha256=hashlib.sha256((Path(d['source'])/'inverse-loads.npz').read_bytes()).hexdigest()) for d in data],
                  limitations=['Nominal rigid-body masses and observed poses are assumed',
                               'Directional resistance and an omitted conservative load are not uniquely separated',
                               'Six individual coefficients cannot be identified from four independent combinations'])
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(results, indent=2))


def diagnose_leg_extension_support():
    """Check whether a slider end reaction can support the measured initial pose; zero integration."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.fit_leg_response_gpu import set_extension_stop_xml

    parser = argparse.ArgumentParser(diagnose_leg_extension_support.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    reference = Path('artifacts/real2sim/h7-response-align-20261104-01/final-elastic-replay')
    tree = ET.parse(reference/'fixed-base-model.xml').getroot()
    set_extension_stop_xml(tree, [dict(spring_extension_stop_m=[.007]*2, spring_extension_margin_m=[.001]*2)])
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    mq = [model.joint(n).dofadr[0] for n in ('lf0', 'lf00', 'rf0', 'rf00')]
    slider = [model.joint(s+'_spring2_joint').id for s in ('left', 'right')]
    sq = model.jnt_qposadr[slider]; sv = model.jnt_dofadr[slider]
    spring = [model.actuator(s+'_gas_spring_motor').id for s in ('left', 'right')]
    motors = [model.actuator(n+'_motor').id for n in ('lf0', 'lf00', 'rf0', 'rf00')]
    model.dof_armature[mq] = .015795; model.dof_frictionloss[mq] = [2.2, 2.8, 2.2, 2.8]
    model.dof_frictionloss[sv] = 30.; model.dof_damping[mq] = .3
    model.dof_solref[mq] = [.002, 1.]; model.dof_solimp[mq] = [.999, .9999, .001, .5, 2.]
    model.dof_solref[sv] = [.002, 1.]; model.dof_solimp[sv] = [.999, .9999, .001, .5, 2.]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    with np.load(reference/'replay.npz') as recorded:
        initial = recorded['qpos'][0, 0].copy(); control = recorded['submitted_model_torque'][0, 0, :4].copy()
    rows = []
    for endpoint in np.linspace(.0068, .0076, 41):
        model.jnt_range[slider, 1] = endpoint
        data = mujoco.MjData(model); data.qpos[:] = initial; data.qvel[:] = 0.; data.ctrl[motors] = control
        compression = np.maximum(0., .010-initial[sq]); data.ctrl[spring] = 150.+750.*(compression-.005)
        mujoco.mj_forward(model, data)
        reactions = np.zeros(2)
        for i in range(data.nefc):
            if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
                indices = np.flatnonzero(np.asarray(slider) == data.efc_id[i])
                if len(indices): reactions[indices[0]] += data.efc_force[i]
        rows.append(dict(endpoint_m=float(endpoint), margin_m=.001, motor_acceleration_rad_s2=data.qacc[mq].tolist(),
                         slider_end_reaction_n=reactions.tolist(), maximum_motor_acceleration_rad_s2=float(max(abs(data.qacc[mq])))))
    best = min(rows, key=lambda row: row['maximum_motor_acceleration_rad_s2'])
    report = dict(scope='Native forward force balance only; not GPU response acceptance or measured stroke calibration',
                  environment_steps=0, source_reference=str(reference), reference_sha256=hashlib.sha256((reference/'replay.npz').read_bytes()).hexdigest(),
                  initial_slider_position_m=initial[sq].tolist(), motor_friction_nm=[2.2, 2.8, 2.2, 2.8],
                  slider_friction_n=30., spring_reference_force_n=150., spring_stiffness_n_m=750.,
                  results=rows, best_static_balance=best,
                  limitations=['Endpoint is an unmeasured diagnostic hypothesis', 'Static equilibrium does not establish a continuous dynamic fit'])
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(best, indent=2))


def diagnose_leg_input_rank():
    """Audit independent input directions in existing joint recordings; no integration."""

    import numpy as np

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse

    parser = argparse.ArgumentParser(diagnose_leg_input_rank.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    root = Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    data = [inverse.load('wide', root/'inverse-preload-hypothesis'), inverse.load('slow', root/'inverse-near-slow'),
            inverse.load('fast', root/'inverse-near-fast'),
            inverse.load('original', Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original'))]
    rows = []
    for d in data:
        for side in (0, 1):
            section = slice(2*side, 2*side+2); u = d['drive_torque_nm'][:, section]
            singular = np.linalg.svd(u, compute_uv=False)
            common = u.sum(1)/np.sqrt(2.); differential = (u[:, 0]-u[:, 1])/np.sqrt(2.)
            rows.append(dict(dataset=d['name'], side=['lf', 'rf'][side], samples=len(u),
                singular_values=singular.tolist(), second_to_first_singular_value=float(singular[1]/singular[0]),
                rank_at_relative_tolerance_1e_5=int(np.sum(singular > singular[0]*1e-5)),
                common_request_rms_nm=float(np.sqrt(np.mean(common**2))),
                differential_request_rms_nm=float(np.sqrt(np.mean(differential**2))),
                maximum_absolute_common_request_nm=float(max(abs(common)))))
    report = dict(scope='Independent input-direction audit, not proof that a trajectory fit is impossible',
                  environment_steps=0, results=rows,
                  sources=[dict(name=d['name'], source=d['source'], recording_sha256=d['stream_sha256'],
                      inverse_sha256=hashlib.sha256((Path(d['source'])/'inverse-loads.npz').read_bytes()).hexdigest()) for d in data],
                  missing_identification_directions=['Common direction: both active model joint angles change together, approximately preserving leg length',
                      'Current recordings excite differential direction: both active model joint torques oppose each other'],
                  proposed_future_measurement_basis_model_order_lf0_lf00_rf0_rf00=[[1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]],
                  limitations=['This is a data coverage diagnosis, not an executable hardware procedure',
                      'A single independent input direction does not by itself prevent fitting its observed trajectories',
                      'It does prevent treating all motor/seal/spring load combinations as independently measured',
                      'Actual shaft torque and fixture translation are not independently recorded'])
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(rows, indent=2))


def diagnose_leg_resistance():
    """Project measured-motion loads to four motors; no integration or hardware access."""

    import mujoco
    import numpy as np
    from scipy.optimize import nnls,least_squares
    from scipy.signal import savgol_filter

    from scripts.agent.real2sim import replay_leg_test_gpu as replay


    def moving_fit(velocity,residual):
        results=[]
        for i in range(4):
            moving=np.abs(velocity[:,i])>.03
            quiet=(np.abs(velocity[:,i])<.005)
            design=np.column_stack((np.sign(velocity[moving,i]),velocity[moving,i]))
            fitted=nnls(design,residual[moving,i])[0] if moving.sum()>3 else [0.,0.]
            error=design@fitted-residual[moving,i]
            results.append(dict(moving_samples=int(moving.sum()),quiet_samples=int(quiet.sum()),
                                moving_coulomb_nm=float(fitted[0]),moving_viscosity_nms_rad=float(fitted[1]),
                                moving_fit_rmse_nm=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                moving_negative_power_fraction=float(np.mean(residual[moving,i]*velocity[moving,i]<-.01)) if moving.any() else None,
                                quiet_abs_residual_p95_nm=float(np.percentile(np.abs(residual[quiet,i]),95)) if quiet.any() else None,
                                residual_range_nm=np.percentile(residual[:,i],[1,50,99]).tolist()))
        return results


    def main():
        parser=argparse.ArgumentParser(diagnose_leg_resistance.__doc__)
        parser.add_argument('--reference',type=Path,required=True,help='Existing GPU reference with measured states and frozen fixed-base model')
        parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args()
        report=json.loads((args.reference/'report.json').read_text())
        assert report['spring_model']=='linear_0_150N_90mm_CAD10mm_damping50'
        meta,_,config=replay.mirror.load_session(Path(report['session']))
        assert meta['stream_sha256']==report['stream_sha256']
        assert hashlib.sha256(config.read_bytes()).hexdigest()==report['config_sha256']
        with np.load(args.reference/'replay.npz') as saved:
            measured=saved['real_motor_state'];requested=saved['submitted_model_torque'][:,0].copy()
            initial=saved['initial_qpos'].copy()
        pose=replay.mirror.MirrorPose(args.reference/'fixed-base-model.xml',config)
        model,data=pose.model,pose.data
        assert model.nq==model.nv and not np.any(model.jnt_type==mujoco.mjtJoint.mjJNT_FREE)
        model.opt.jacobian=mujoco.mjtJacobian.mjJAC_DENSE
        data.qpos[:]=initial
        mq=np.array([model.joint(n).qposadr[0] for n in replay.mirror.MOTORS[:4]])
        mv=np.array([model.joint(n).dofadr[0] for n in replay.mirror.MOTORS[:4]])
        wheel=[model.joint(n).dofadr[0] for n in replay.mirror.MOTORS[4:]]
        passive=[i for i in range(model.nv) if i not in list(mv)+wheel]
        sq=[model.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
        sv=[model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
        springs=[model.actuator(s+'_gas_spring_motor').id for s in ('left','right')]
        source_model=mujoco.MjModel.from_xml_path(report['source_model'])
        source_mv=[source_model.joint(n).dofadr[0] for n in replay.mirror.MOTORS[:4]]
        # 只用原共享模型的名义负载，不把旧拟合的电机阻尼/反射惯量算进已知负载。
        model.dof_damping[mv]=source_model.dof_damping[source_mv]
        model.dof_armature[mv]=source_model.dof_armature[source_mv]
        model.dof_frictionloss[mv]=0.
        mujoco.mj_setConst(model,mujoco.MjData(model))
        count=round(report['duration_s']/.01)+1
        times=report['window_start_board_s']+np.arange(count)*.01
        measured_q=np.column_stack([np.interp(times,measured[:,0],measured[:,1+i]) for i in range(4)])
        # 零位换算沿现有映射；平滑仅用于离线求导，不改变原数据或自由回放输入。
        smoothed=savgol_filter((measured_q-pose.zero)*pose.sign[:4],11,3,axis=0)
        positions=[];closure=[]
        for q in smoothed:
            for side in range(2):
                assert pose._solve_leg(side,q[2*side:2*side+2]),'Measured pose cannot close'
            positions.append(data.qpos.copy());closure.append(max(pose.residual_m))
        positions=np.asarray(positions)
        velocity=savgol_filter(positions,11,3,deriv=1,delta=.01,axis=0)
        acceleration=savgol_filter(positions,11,3,deriv=2,delta=.01,axis=0)
        control_indices=np.minimum(np.arange(count)*10,len(requested)-1)
        drive=requested[control_indices,:4]
        holding=[];dynamic=[];gravity=[];spring=[];tangents=[];inertia=np.zeros(model.nv)
        tangent_error=[];velocity_error=[]
        for q,v,a in zip(positions,velocity,acceleration):
            data.qpos[:]=q;data.qvel[:]=v;data.ctrl[:]=0.
            data.ctrl[springs]=replay.training_spring.gas_spring_force(q[sq],v[sv])
            mujoco.mj_forward(model,data)
            mask=data.efc_type[:data.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY
            jac=data.efc_J.reshape(data.nefc,model.nv)[mask]
            tangent=np.zeros((model.nv,4));tangent[mv]=np.eye(4)
            tangent[passive],_,rank,_=np.linalg.lstsq(jac[:,passive],-jac[:,mv],rcond=None)
            assert rank==len(passive)
            tangent_error.append(np.max(np.abs(jac@tangent)));velocity_error.append(np.max(np.abs(jac@v)))
            mujoco.mj_mulM(model,data,inertia,a)
            holding.append(tangent.T@(data.qfrc_bias-data.qfrc_passive-data.qfrc_actuator))
            dynamic.append(tangent.T@(inertia+data.qfrc_bias-data.qfrc_passive-data.qfrc_actuator))
            gravity.append(tangent.T@data.qfrc_bias);spring.append(tangent.T@data.qfrc_actuator)
            tangents.append(tangent)
        holding=np.asarray(holding);dynamic=np.asarray(dynamic);residual=drive-dynamic
        assert max(closure)<1e-6 and max(tangent_error)<1e-6
        # 两个坐标分别描述两髋同向转动和反向收伸；此变换严格保持力×位移的功。
        transform=np.kron(np.eye(2),np.array([[.5,.5],[.5,-.5]]))
        coordinate_velocity=velocity[:,mv]@transform.T
        coordinate_residual=residual@np.linalg.inv(transform)
        assert np.allclose(np.sum(residual*velocity[:,mv],axis=1),np.sum(coordinate_residual*coordinate_velocity,axis=1))
        interior=slice(10,-10)
        spring_basis=-np.asarray(tangents)[:,sv,:].transpose(0,2,1)
        base_force=replay.training_spring.gas_spring_force(positions[:,sq],velocity[:,sv])
        elastic_force=np.clip(150.*np.maximum(.01-positions[:,sq],0.)/.09,0.,150.)
        motor_velocity=velocity[:,mv]
        fit_mask=(np.abs(motor_velocity)>.03)
        fit_mask[:10]=fit_mask[-10:]=False
        def load_prediction(parameters):
            # 仅诊断预载假设；保持150N上限、原斜率和50N·s/m阻尼。
            force=np.clip(elastic_force+parameters[:2]-50.*velocity[:,sv],0.,150.)
            extra=np.einsum('tij,tj->ti',spring_basis,force-base_force)
            return extra+np.sign(motor_velocity)*parameters[2:6]+motor_velocity*parameters[6:10]
        fitted=least_squares(lambda x:(load_prediction(x)-residual)[fit_mask],
                             np.r_[100.,100.,np.full(4,1.),np.full(4,.1)],
                             bounds=(np.zeros(10),np.r_[np.full(2,150.),np.full(4,15.),np.full(4,10.)]),
                             loss='soft_l1',f_scale=.5,max_nfev=100)
        extra_force=np.clip(elastic_force+fitted.x[:2]-50.*velocity[:,sv],0.,150.)
        compensated=residual-np.einsum('tij,tj->ti',spring_basis,extra_force-base_force)
        preload_hypothesis=dict(scope='diagnostic candidate only; not measured gas force or adopted physical calibration',
                                preload_n=fitted.x[:2].tolist(),moving_friction_nm=fitted.x[2:6].tolist(),
                                moving_viscosity_nms_rad=fitted.x[6:10].tolist(),physical_fit_evaluations=fitted.nfev,
                                residual_rmse_nm=[float(np.sqrt(np.mean((load_prediction(fitted.x)[fit_mask[:,i],i]-residual[fit_mask[:,i],i])**2))) for i in range(4)],
                                compensated_moving_fit=moving_fit(motor_velocity[interior],compensated[interior]))
        result=dict(scope='Measured-pose inverse-load diagnostic; no free simulation, physical calibration or hardware change',
                    stream_sha256=meta['stream_sha256'],reference=str(args.reference),dt_s=.01,smoothing_window_s=.11,
                    maximum_pose_closure_m=float(max(closure)),maximum_virtual_work_error=float(max(tangent_error)),
                    maximum_velocity_constraint_error=float(max(velocity_error)),
                    motor_order=list(replay.mirror.MOTORS[:4]),
                    independent_motor_fit=moving_fit(velocity[interior][:,mv],residual[interior]),
                    coordinate_order=['left_common','left_difference','right_common','right_difference'],
                    common_difference_fit=moving_fit(coordinate_velocity[interior],coordinate_residual[interior]),
                    preload_hypothesis=preload_hypothesis,
                    environment_steps=0,policy_optimizer_updates=0,
                    limitations=['Derivative estimates depend on smoothing and nominal inertia/mass',
                                 'Residuals also contain unmodelled support, load, transmission and torque error',
                                 'Negative instantaneous residual power can include release of stored elastic friction energy',
                                 'This is not identified independent motor friction or measured shaft torque'])
        args.output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(args.output/'inverse-loads.npz',time_s=times-times[0],qpos=positions,qvel=velocity,qacc=acceleration,
                            drive_torque_nm=drive,holding_torque_nm=holding,dynamic_torque_nm=dynamic,residual_nm=residual,
                            gravity_bias_nm=gravity,spring_torque_nm=spring,coordinate_velocity=coordinate_velocity,
                            coordinate_residual_nm=coordinate_residual,motor_indices=mq,
                            spring_basis_nm_per_n=spring_basis,base_spring_force_n=base_force,compensated_residual_nm=compensated)
        (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        import matplotlib
        matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
        for i,ax in enumerate(axes):
            ax.plot(times-times[0],drive[:,i],label='Recorded request')
            ax.plot(times-times[0],holding[:,i],label='Nominal bias/spring load')
            ax.plot(times-times[0],dynamic[:,i],label='Nominal load + estimated inertia')
            ax.set_ylabel(replay.mirror.MOTORS[i]+' (Nm)');ax.grid(alpha=.3)
        axes[0].legend();axes[-1].set_xlabel('Time in selected trajectory (s)')
        fig.tight_layout();fig.savefig(args.output/'inverse-loads.png',dpi=150);plt.close(fig)
        print(json.dumps(result,indent=2))

    main()


def diagnose_repaired_fit_balance():
    """Conditional force-balance check on existing measured paths; no integration or refitting."""

    import numpy as np

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse
    from scripts.agent.real2sim import report_leg_response_joint as audit

    parser = argparse.ArgumentParser(diagnose_repaired_fit_balance.__doc__); parser.add_argument('--parameters', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False); profile = json.loads(args.parameters.read_text())
    paths = dict(wide=Path('artifacts/real2sim/h7-joint-response-refit-20261104-01/inverse-preload-hypothesis'),
        original=Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original'),
        slow=Path('artifacts/real2sim/h7-joint-response-refit-20261104-01/inverse-near-slow'),
        fast=Path('artifacts/real2sim/h7-joint-response-refit-20261104-01/inverse-near-fast'))
    rows = {}
    for name, path in paths.items():
        data = inverse.load(name, path); velocity = data['velocity']; slide_velocity = data['qvel'][:, inverse.SLIDE_INDEX]
        spring = audit.spring_force(data['qpos'][:, inverse.SLIDE_INDEX], slide_velocity, profile)
        basis = data['spring_basis_nm_per_n']
        # basis=-滑杆位移对电机角的导数；干摩擦对滑杆施加与速度相反的力。
        motor_required = data['target']-np.einsum('tij,tj->ti', basis, spring)
        motor_required += np.einsum('tij,tj->ti', basis,
            np.sign(slide_velocity)*np.asarray(profile['spring_friction_n']))
        motor_required -= velocity*np.asarray(profile['damping_nms_rad'])
        capacity = audit.native_motor_friction(data['qpos'][:, inverse.SLIDE_INDEX], velocity, profile)
        prediction = capacity*np.sign(velocity); error = motor_required-prediction
        axes = []
        for j in range(4):
            side = j//2; knee = data['qpos'][:, [1, 6][side]]; low, high = [(-.97, .14), (-.16, 1.01)][side]
            # 避开端点反力与静止滑杆摩擦的未知区间，仅诊断明确运动中的片段。
            moving = (abs(velocity[:, j])>.03)&(abs(slide_velocity[:, side])>.001)&(knee>low+.02)&(knee<high-.02)
            moving[:10] = moving[-10:] = False
            count = int(moving.sum())
            axes.append(dict(moving_interior_samples=count,
                conditional_motor_balance_rmse_nm=float(np.sqrt(np.mean(error[moving, j]**2))) if count else None,
                required_coulomb_negative_power_fraction=float(np.mean((motor_required[:, j]*velocity[:, j])[moving]<-.01)) if count else None,
                required_coulomb_range_p05_p95_nm=np.percentile(motor_required[moving, j], [5, 95]).tolist() if count else None))
        rows[name] = dict(axes=axes, source_hashes={str(path/f):audit.digest(path/f) for f in ('report.json', 'inverse-loads.npz')})
    result = dict(scope='Conditional diagnostic of one frozen candidate, not a new physical parameter fit',
        parameters_sha256=audit.digest(args.parameters), motor_order=['lf0', 'lf00', 'rf0', 'rf00'], sessions=rows,
        physical_steps=0, future_positions_injected_into_gpu_replay=False,
        limitations=['Existing measured-path inverse dynamics uses nominal masses and 110ms derivative smoothing.',
                     'Negative required Coulomb power is inconsistent with this candidate memoryless friction model; it can also indicate stored energy release or other load/model errors.',
                     'This check does not prove all spring/friction candidates infeasible or identify a unique physical cause.'])
    (args.output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({name:row['axes'] for name,row in rows.items()}, indent=2), flush=True)
