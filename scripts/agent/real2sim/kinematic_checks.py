"""real2sim / kinematic checks. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def audit_training_policy_geometry():
    """Check loop gaps and limits on saved GPU policy trajectories; zero integration."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.check_training_loop_integration import digest, trajectory_metrics, write

    parser = argparse.ArgumentParser(audit_training_policy_geometry.__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    result = {}; sources = {}; ids = {}
    for branch in ('before', 'after'):
        directory = args.experiment/('policy-'+branch)
        model_path = directory/'fixtures/model.mjb'
        model = mujoco.MjModel.from_binary_path(str(model_path)); sources[str(model_path)] = digest(model_path)
        rows = {}
        for path in sorted((directory/'traces').glob('*.npz')):
            sources[str(path)] = digest(path)
            with np.load(path) as trace:
                assert np.isfinite(trace['qpos']).all() and np.isfinite(trace['motor_qvel_rad_s']).all()
                rows[path.stem] = trajectory_metrics(model, trace['qpos'][:, None], trace['motor_qvel_rad_s'][:, None])
                assert np.allclose(np.diff(trace['qpos_time']), .01)
        ids[branch] = sorted(rows); assert len(rows) == 20
        result[branch] = dict(samples=rows, max_pin_gap_mm=max(x['max_pin_gap_mm'] for x in rows.values()),
            max_joint_limit_excess_deg=max(x['max_joint_limit_excess_deg'] for x in rows.values()),
            original_assembly_branch=all(x['original_assembly_branch'] for x in rows.values()))
    assert ids['before'] == ids['after']
    after = result['after']
    passed = after['max_pin_gap_mm'] < .1 and after['max_joint_limit_excess_deg'] < .1 and after['original_assembly_branch']
    write(args.output/'verification.json', dict(results=result, thresholds=dict(pin_gap_mm=.1, limit_excess_deg=.1),
        sampled_policy_geometry_passed=passed, pose_sample_dt_s=.01, velocity_scope='motor velocities only',
        source_sha256=sources, new_physics_steps=0,
        limitations='Policy poses sampled every10ms; does not bound unrecorded2ms peaks or replace full987 acceptance'))
    print(json.dumps(dict(passed=passed, after_max_pin_gap_mm=after['max_pin_gap_mm'])), flush=True)


def check_fivebar_force_mapping():
    """Closed-chain coordinate/virtual-work check; CPU geometry only, no integration."""

    import mujoco
    import numpy as np

    from .replay_usb_pd_targets import PoseSolver,sha,write

    p=argparse.ArgumentParser(check_fivebar_force_mapping.__doc__);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);solver=PoseSolver();model=solver.model
    shutil.copy2(__file__,out/'check-source.py')
    with np.load(a.inputs) as f:current=f['current'].copy()
    rows=[]
    for index in (0,2500,5000,7500,10000):
        motor=current[index].copy();motor[[2,5]]=0.
        for prefix,motor_ids in (('lf',(0,1)),('rf',(3,4))):
            derivatives=[]
            # 较小步长会放大闭链位置求解的停止误差；用两档中心差分交叉核对解析约束导数。
            for eps in (1e-3,5e-4):
                joint=[];wheel=[]
                for j in motor_ids:
                    samples=[]
                    for direction in (1.,-1.):
                        trial=motor.copy();trial[j]+=direction*eps;pose,error=solver.solve(trial)
                        assert error<1e-7
                        samples.append((pose[[solver.qaddr[prefix+'0'],solver.qaddr[prefix+'1']]],
                            solver.data.body(prefix+'wheel').xpos[[0,2]].copy()))
                    joint.append((samples[0][0]-samples[1][0])/(2*eps))
                    wheel.append((samples[0][1]-samples[1][1])/(2*eps))
                derivatives.append((np.asarray(joint).T,np.asarray(wheel).T))
            # 对闭链有限差分，与主支链解析几何雅可比独立比较。
            q,error=solver.solve(motor);mujoco.mj_comPos(model,solver.data)
            jac=np.zeros((3,model.nv));mujoco.mj_jacBody(model,solver.data,jac,None,model.body(prefix+'wheel').id)
            tree_dofs=[int(model.joint(prefix+n).dofadr[0]) for n in ('0','1')]
            tree_jac=jac[np.ix_([0,2],tree_dofs)];wheel_jac=derivatives[1][1]
            dependent=[int(model.joint(prefix+n).dofadr[0]) for n in ('1','01','02','03')]
            active=[int(model.joint(prefix+n).dofadr[0]) for n in ('0','00')]
            side='left' if prefix=='lf' else 'right';constraints=[]
            for pin in (1,2):
                rear=np.zeros((3,model.nv));front=np.zeros_like(rear)
                mujoco.mj_jacSite(model,solver.data,rear,None,model.site(f'{side}_rear_pin{pin}').id)
                mujoco.mj_jacSite(model,solver.data,front,None,model.site(f'{side}_front_pin{pin}').id)
                constraints.append((rear-front)[[0,2]])
            constraint_jac=np.concatenate(constraints)
            passive_over_motor=np.linalg.solve(constraint_jac[:,dependent],-constraint_jac[:,active])
            coordinate_jac=np.vstack(([1.,0.],passive_over_motor[0]))
            chain_error=float(abs(tree_jac@coordinate_jac-wheel_jac).max())
            eps_error=float(max(abs(derivatives[k][0]-coordinate_jac).max() for k in (0,1)))
            force=np.asarray([10.,100.])
            direct=wheel_jac.T@force;mapped=coordinate_jac.T@(tree_jac.T@force)
            torque_error=float(abs(direct-mapped).max())
            if not (eps_error<1e-4 and chain_error<1e-5 and torque_error<.002):
                write(out/'failure.json',dict(time_s=index*.002,side=prefix,eps_error=eps_error,
                    chain_error=chain_error,torque_error=torque_error,coordinate_jac=coordinate_jac.tolist(),
                    tree_jac=tree_jac.tolist(),wheel_jac=wheel_jac.tolist()))
                raise AssertionError('Geometry/virtual-work check failed; see failure.json')
            actuators=[]
            for name in (prefix+'0',prefix+'00'):
                actuator=model.actuator(name+'_motor');joint=model.joint(name)
                assert model.actuator_trnid[actuator.id,0]==joint.id
                assert np.array_equal(model.actuator_gear[actuator.id],[1.,0.,0.,0.,0.,0.])
                actuators.append(dict(name=actuator.name,joint=joint.name,gear=1.))
            rows.append(dict(time_s=index*.002,side=prefix,coordinate_order=dict(motor=[prefix+'0',prefix+'00'],tree=[prefix+'0',prefix+'1']),
                coordinate_jacobian=coordinate_jac.tolist(),wheel_motor_jacobian_m_rad=wheel_jac.tolist(),
                finite_difference_epsilon_consistency=eps_error,chain_rule_error_m_rad=chain_error,
                test_force_XZ_N=force.tolist(),equivalent_motor_torque_Nm=direct.tolist(),virtual_work_torque_error_Nm=torque_error,
                actuator_transmissions=actuators,closure_m=float(error)))
    write(out/'result.json',dict(passed=True,rows=rows,input_sha256=sha(a.inputs),
        scope='Five sampled poses, CPU kinematics and virtual-work equivalence only. No physical integration, no GPU motion acceptance and no proof of real linkage dimensions.',
        physical_steps=0,training_updates=0))
    shutil.copy2(__file__,out/'check-source.py')
    print(json.dumps(dict(passed=True,samples=len(rows),maximum_chain_rule_error_m_rad=max(r['chain_rule_error_m_rad'] for r in rows),
        maximum_torque_equivalence_error_Nm=max(r['virtual_work_torque_error_Nm'] for r in rows)),indent=2))


def check_gas_spring_direction():
    """Check positive spring effort and leg-extension virtual work at observed poses; zero integration."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser = argparse.ArgumentParser(check_gas_spring_direction.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    source = Path('resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml')
    digest = hashlib.sha256(source.read_bytes()).hexdigest(); root = ET.parse(source).getroot()
    root.find('compiler').set('meshdir', str((source.parent/'../meshes').resolve()))
    base = root.find("worldbody/body[@name='base_link']"); base.remove(base.find('freejoint'))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')); model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    from wheel_response import prepare_wheel_response
    prepare_wheel_response(model)
    active = [model.joint(n).dofadr[0] for n in replay.mirror.MOTORS]
    passive = [i for i in range(model.nv) if i not in active]
    sliders = [model.joint(side+'_spring2_joint').dofadr[0] for side in ('left', 'right')]
    springs = [model.actuator(side+'_gas_spring_motor').id for side in ('left', 'right')]
    positions = []; provenance = []
    paths = [Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')/p/'inverse-loads.npz' for p in
             ['inverse-preload-hypothesis', 'inverse-near-slow', 'inverse-near-fast']]
    paths.append(Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original/inverse-loads.npz'))
    for path in paths:
        with np.load(path) as saved:
            for i in np.unique(np.linspace(0, len(saved['qpos'])-1, 21).astype(int)):
                positions.append((str(path), int(i), saved['qpos'][i].copy()))
        provenance.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    reference = Path('artifacts/real2sim/h7-joint-response-refit-20261104-01/input-wide'); r = json.loads((reference/'report.json').read_text())
    metadata = json.loads((Path(r['session'])/'meta.json').read_text())
    pose = replay.mirror.MirrorPose(reference/'fixed-base-model.xml', Path(metadata['machine_config']['path']))
    for path in sorted(Path('artifacts/real2sim/h7-joint-limits-20261104-01').glob('*endpoint-*/report.json')):
        endpoint = json.loads(path.read_text())['model_joints_rad']
        for name, value in endpoint.items(): pose.data.qpos[pose.model.joint(name).qposadr[0]] = value
        for side in (0, 1):
            names = replay.mirror.MOTORS[side*2:side*2+2]
            assert pose._solve_leg(side, [endpoint[n] for n in names])
        positions.append((str(path), 0, pose.data.qpos.copy()))
        provenance.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rows = []; maximum_tangent_error = 0.; maximum_effort_error = 0.
    for path, index, q in positions:
        data = mujoco.MjData(model); data.qpos[:] = q; data.qvel[:] = 0.; data.ctrl[springs] = 1.
        mujoco.mj_forward(model, data)
        equality = data.efc_type[:data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        jac = data.efc_J.reshape(data.nefc, model.nv)[equality]
        tangent = np.zeros((model.nv, 6)); tangent[active] = np.eye(6)
        tangent[passive], _, rank, _ = np.linalg.lstsq(jac[:, passive], -jac[:, active], rcond=None)
        assert rank == len(passive)
        maximum_tangent_error = max(maximum_tangent_error, float(np.max(abs(jac@tangent))))
        actual = tangent.T@data.qfrc_actuator
        expected = tangent[sliders].sum(0)
        maximum_effort_error = max(maximum_effort_error, float(np.max(abs(actual-expected))))
        jp = np.zeros((3, model.nv)); jr = np.zeros_like(jp)
        for side, prefix in enumerate(('lf', 'rf')):
            name = ['left', 'right'][side]; section = slice(side*2, side*2+2)
            foot = (data.body(prefix+'wheel').xpos-data.body(prefix+'0').xpos)[[0, 2]]
            mujoco.mj_jacBody(model, data, jp, jr, model.body(prefix+'wheel').id)
            length_jacobian = foot/np.linalg.norm(foot)@((jp@tangent)[[0, 2], section])
            spring_jacobian = tangent[sliders[side], section]
            equivalent_leg_force = float(spring_jacobian@length_jacobian/(length_jacobian@length_jacobian))
            jid = model.joint(name+'_spring2_joint').id
            delta = data.site(name+'_gas_spring_lower').xpos-data.site(name+'_gas_spring_upper').xpos
            axial = float(data.xaxis[jid]@delta)
            rows.append(dict(source=path, row=index, side=prefix, leg_length_m=float(np.linalg.norm(foot)),
                axial_eye_distance_m=axial, positive_slider_motion_increases_eye_distance=axial > 0.,
                actuator_gear=float(model.actuator_gear[springs[side], 0]),
                generalized_motor_torque_per_newton_spring_nm=spring_jacobian.tolist(),
                equivalent_outward_leg_force_per_newton_spring=equivalent_leg_force,
                assists_extension=equivalent_leg_force > 0.))
    assert maximum_tangent_error < 1e-6 and maximum_effort_error < 1e-9
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    result = dict(scope='Current model force-direction and virtual-work check at observed poses; no new physical calibration',
        environment_steps=0, source_model_sha256=digest, observed_pose_count=len(positions), evaluated_leg_poses=len(rows),
        positive_force_extends_spring_in_all_poses=all(r['positive_slider_motion_increases_eye_distance'] for r in rows),
        positive_force_assists_leg_extension_in_all_poses=all(r['assists_extension'] for r in rows),
        outward_leg_force_ratio_range=[min(r['equivalent_outward_leg_force_per_newton_spring'] for r in rows),
                                      max(r['equivalent_outward_leg_force_per_newton_spring'] for r in rows)],
        maximum_constraint_tangent_error=maximum_tangent_error, maximum_projected_actuator_effort_error_nm=maximum_effort_error,
        sources=provenance, rows=rows,
        limitations=['Direction correctness does not establish force magnitude, installation points, stroke endpoints or friction',
                     'Only observed poses and marked endpoints are checked, not every mathematically possible mechanism configuration'])
    (args.output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'sources')}, indent=2))


def check_joint_chirp():
    """Compare all120001 high-frequency small-amplitude C targets with an independent formula."""
    import ctypes
    import subprocess
    import tempfile

    import numpy as np

    parser=argparse.ArgumentParser(check_joint_chirp.__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert not args.output.exists()
    root=Path(__file__).resolve().parents[3]
    source=root/'deployment/H7_RL_ros/imcalib/Algorithm/joint_chirp.c'
    compiler=os.environ.get('CC') or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not compiler:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(passed=False,c_runtime_checked=False,
            reason='Host C compiler is unavailable; ARM build does not replace host numeric comparison',
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),hardware_access=False),indent=2)+'\n')
        raise SystemExit('Host C compiler unavailable; numeric comparison not run')
    with tempfile.TemporaryDirectory() as tmp:
        library=Path(tmp)/'chirp.so'
        subprocess.run([compiler,'-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC','-O2',str(source),'-lm','-o',str(library)],check=True)
        lib=ctypes.CDLL(str(library));function=lib.Joint_Chirp_Target
        floats=ctypes.c_float*4
        function.argtypes=[ctypes.c_uint32,ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_uint8),ctypes.POINTER(ctypes.c_uint8)]
        function.restype=ctypes.c_uint8
        center=floats(-.5,.4,.5,-.4);actual=floats();stage=ctypes.c_uint8();axis=ctypes.c_uint8()
        actual_trace=np.empty((120001,4));labels=np.empty((120001,2),dtype=int)
        for tick in range(120001):
            assert function(tick,center,actual,ctypes.byref(stage),ctypes.byref(axis))==1
            actual_trace[tick]=actual[:];labels[tick]=[stage.value,axis.value]
        expected=np.tile(np.array(center[:]),(120001,1))
        for segment in range(4):
            ticks=np.arange(30000);local=ticks/1000.-5.
            amplitude,f0,f1=.05,2.,5.
            envelope=np.clip(np.minimum(local,20-local)/2,0,1)
            envelope=10*envelope**3-15*envelope**4+6*envelope**5
            phase=2*np.pi*(f0*local+.5*(f1-f0)/20*local**2)
            expected[segment*30000+ticks,segment%4]+=amplitude*envelope*np.sin(phase)
            assert np.all(labels[segment*30000:(segment+1)*30000]==[2,segment%4])
        error=float(abs(expected-actual_trace).max());assert error<5e-5,error
        assert np.max(abs(actual_trace[::30000]-center[:]))==0
        assert labels[-1].tolist()==[3,0]
        bad=floats(float('nan'),0,0,0)
        assert function(1,bad,actual,ctypes.byref(stage),ctypes.byref(axis))==0
        assert function(4294967295,center,actual,ctypes.byref(stage),ctypes.byref(axis))==1 and stage.value==3
    result=dict(passed=True,samples=120001,target_max_error_rad=error,segment_boundary_jump_rad=0,
        nonfinite_rejected=True,completed_does_not_restart=True,hardware_access=False,new_physics_steps=0,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        limitation='Actual C trajectory check only; not hardware motion acceptance')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def check_leg_forward_parity():
    """Compare native/Warp force and acceleration evaluation at identical states; zero integration."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser=argparse.ArgumentParser(check_leg_forward_parity.__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--inverse',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_xml_path(str(args.reference/'fixed-base-model.xml'))
    model.opt.jacobian=mujoco.mjtJacobian.mjJAC_DENSE
    mv=[model.joint(n).dofadr[0] for n in replay.mirror.MOTORS[:4]]
    sq=[model.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
    sv=[model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
    motors=[model.actuator(n+'_motor').id for n in replay.mirror.MOTORS[:4]]
    springs=[model.actuator(s+'_gas_spring_motor').id for s in ('left','right')]
    model.dof_armature[mv]=.015795;model.dof_damping[mv]=.2;model.dof_frictionloss[mv]=1e-6
    model.dof_solref[mv]=[.002,1.];model.dof_solimp[mv]=[.999,.9999,.001,.5,2.]
    mujoco.mj_setConst(model,mujoco.MjData(model))
    source=np.load(args.inverse/'inverse-loads.npz');indices=np.unique(np.linspace(0,len(source['qpos'])-1,21).astype(int))
    q=np.tile(source['qpos'][indices],(3,1));v=np.tile(source['qvel'][indices],(3,1));n=len(q)
    controls=np.zeros((n,model.nu));controls[:,motors]=np.tile(source['drive_torque_nm'][indices],(3,1))
    controls[:,springs]=np.clip(150.-50.*v[:,sv],0,150)
    friction=np.tile(model.dof_frictionloss,(n,1));friction[:,mv]=np.repeat([0.,1.,8.],len(indices))[:,None]
    names=['qacc','qfrc_bias','qfrc_passive','qfrc_actuator','qfrc_constraint'];native={name:[] for name in names}
    from wheel_response import prepare_wheel_response
    prepare_wheel_response(model)
    for i in range(n):
        model.dof_frictionloss[:]=friction[i]
        data=mujoco.MjData(model);data.qpos[:]=q[i];data.qvel[:]=v[i];data.ctrl[:]=controls[i]
        mujoco.mj_forward(model,data)
        for name in names:native[name].append(getattr(data,name).copy())
    model.dof_frictionloss[mv]=1e-6
    import mujoco_warp as mw
    import warp as wp
    wp.init()
    with wp.ScopedDevice('cuda:0'):
        gm=mw.put_model(model,batch_sizes={'dof_frictionloss':n});gm.dof_frictionloss.assign(friction.astype(np.float32))
        data=mujoco.MjData(model);gd=mw.put_data(model,data,nworld=n,nconmax=128,njmax=256)
        gd.qpos.assign(q.astype(np.float32));gd.qvel.assign(v.astype(np.float32));gd.ctrl.assign(controls.astype(np.float32))
        mw.forward(gm,gd)
        assert not np.any(gd.time.numpy())
        gpu={name:getattr(gd,name).numpy().copy() for name in names}
    result={}
    for name in names:
        native[name]=np.asarray(native[name]);error=gpu[name]-native[name]
        result[name]=dict(max_abs_error=float(np.max(abs(error))),motor_rmse_error=np.sqrt(np.mean(error[:,mv]**2,axis=0)).tolist(),
                          motor_native_rms=np.sqrt(np.mean(native[name][:,mv]**2,axis=0)).tolist())
    report=dict(scope='identical-state force/acceleration parity diagnostic; not a trajectory or hardware acceptance',
                state_count=n,friction_cases_nm=[0.,1.,8.],environment_steps=0,source_sha256=hashlib.sha256((args.inverse/'inverse-loads.npz').read_bytes()).hexdigest(),
                results=result,versions=dict(mujoco=mujoco.__version__,warp=wp.__version__))
    np.savez_compressed(args.output/'comparison.npz',qpos=q,qvel=v,controls=controls,friction=friction,**{'native_'+k:z for k,z in native.items()},**{'gpu_'+k:z for k,z in gpu.items()})
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


def check_leg_pose_control():
    """Independently check a saved GPU leg-pose control run without further integration."""

    import mujoco
    import numpy as np

    parser = argparse.ArgumentParser(check_leg_pose_control.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run / 'report.json').read_text())
    params = json.loads((args.run / 'parameters.json').read_text())
    assert hashlib.sha256((args.run / 'parameters.json').read_bytes()).hexdigest() == report['frozen_parameters_sha256']
    for source, expected in report['source_sha256'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == expected, source
    model = mujoco.MjModel.from_xml_path(str(args.run / 'model.xml'))
    trace = np.load(args.run / 'traces.npz')
    assert all(np.isfinite(trace[key]).all() for key in trace.files)
    mq = [model.joint(n).qposadr[0] for n in ('lf0', 'lf00', 'rf0', 'rf00')]
    mv = [model.joint(n).dofadr[0] for n in ('lf0', 'lf00', 'rf0', 'rf00')]
    q, v = trace['qpos'][:, mq], trace['qvel'][:, mv]
    control = report['controller']
    error = trace['target_q'] - q
    raw = trace['feedforward_nm'] + control['kp'] * error + control['kd'] * (trace['target_v'] - v) + trace['integral_nm']
    request_error = float(abs(np.clip(raw, -40, 40) - trace['request_nm']).max())
    expected_integral = np.clip(trace['integral_nm'][:-1] + control['ki'] * error[:-1] * .002 * ((abs(raw[:-1]) < 40) | (raw[:-1] * error[:-1] < 0)), -8, 8)
    integral_error = float(abs(expected_integral - trace['integral_nm'][1:]).max())
    load = -(np.asarray(params['bias_nm']) + (q - params['reference_q_model_rad']) @ np.asarray(params['stiffness_nm_rad']).T)
    load_error = float(abs(load - trace['applied_load_nm']).max())
    # 轮轴与髋轴的真实模型坐标，独立核对关节角公式得到的长度/角度。
    geometry_length_error = float(abs(trace['measured_geometry'][:, 0] - trace['actual_length_m'][::5]).max() * 1000)
    geometry_angle_error = float(np.degrees(abs(trace['measured_geometry'][:, 1] - trace['actual_angle_rad'][::5])).max())
    settled = trace['time_s'] >= 13
    final_length_error = float(abs(trace['actual_length_m'][settled] * 1000 - report['target_length_mm']).max())
    final_angle_error = float(abs(np.degrees(trace['actual_angle_rad'][settled]) - report['target_angle_deg']).max())
    knee_margins = []
    for name in ('lf1', 'rf1'):
        joint = model.joint(name)
        values = trace['qpos'][:, joint.qposadr[0]]
        knee_margins.append(float(np.minimum(values - joint.range[0], joint.range[1] - values).min()))
    checks = dict(request_reconstruction_max_nm=request_error, integral_reconstruction_max_nm=integral_error,
                  load_reconstruction_max_nm=load_error, geometry_length_max_error_mm=geometry_length_error,
                  geometry_angle_max_error_deg=geometry_angle_error, last3s_max_length_error_mm=final_length_error,
                  last3s_max_angle_error_deg=final_angle_error, min_knee_margin_rad=knee_margins,
                  max_pin_gap_mm=report['max_pin_gap_mm'], new_physics_steps=0, hardware_access=False)
    checks['passed'] = bool(request_error < 1e-6 and integral_error < 1e-6 and load_error < 2e-6
                            and geometry_length_error < .01 and geometry_angle_error < .01
                            and final_length_error < 1 and final_angle_error < .2
                            and min(knee_margins) > 0 and report['max_pin_gap_mm'] < .1
                            and report['guard_stop_s'] is None)
    (args.run / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n')
    print(json.dumps(checks, indent=2))
    assert checks['passed']


def compare_huananhu_structure():
    """Compare a read-only reference USD extraction to the current MJCF; zero integration."""
    import xml.etree.ElementTree as ET

    import numpy as np


    from scripts.agent.shared.files import sha256 as digest


    def rotation(q):
        q = np.asarray(q, dtype=float); q = q/np.linalg.norm(q); w = q[0]; v = q[1:]
        skew = np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])
        return (w*w-v@v)*np.eye(3)+2*np.outer(v, v)+2*w*skew


    def rod_coordinates(direction, point):
        direction = np.asarray(direction)[[0, 2]]; direction = direction/np.linalg.norm(direction)
        point = np.asarray(point)[[0, 2]]
        return [float(direction@point), float(direction[0]*point[1]-direction[1]*point[0])]


    def reference_spring(joints, side):
        hinge = joints[side+'_spring1_joint']; slide = joints[side+'_spring2_joint']; loop = joints[side+'_s2r2_joint']
        assert loop['body0'].endswith(side+'_spring2_link'), 'Unexpected reference spring frames'
        a = slide['attributes']; axis = np.eye(3)[dict(X=0, Y=1, Z=2)[a['physics:axis']]]
        r0 = rotation(a['physics:localRot0']); r1 = rotation(a['physics:localRot1'])
        axis = r0@axis
        tip = np.asarray(a['physics:localPos0'])+r0@r1.T@(np.asarray(loop['attributes']['physics:localPos0'])-a['physics:localPos1'])
        tip -= np.asarray(hinge['attributes']['physics:localPos1'])
        zero_axial = float(tip@axis); lateral = float(np.linalg.norm(tip-zero_axial*axis))
        return dict(slide_axis_body0=axis.tolist(), zero_axial_mount_distance_m=zero_axial,
                    fixed_lateral_eye_offset_m=lateral, zero_compression_axial_mount_distance_m=zero_axial+.06076,
                    stroke_limits_joint_m=[a['physics:lowerLimit'], a['physics:upperLimit']],
                    axial_mount_distance_limits_m=[zero_axial+a['physics:lowerLimit'], zero_axial+a['physics:upperLimit']],
                    hinge_limits_deg=[hinge['attributes']['physics:lowerLimit'], hinge['attributes']['physics:upperLimit']])


    def main():
        parser = argparse.ArgumentParser(compare_huananhu_structure.__doc__); parser.add_argument('--usd-extract', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False); reference = json.loads(args.usd_extract.read_text())
        source = Path('resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'); tree = ET.parse(source).getroot()
        reference_joints = {j['name']: j for j in reference['joints']}
        reference_bodies = {b['name']: b for b in reference['bodies']}
        mapping = {'lf0':'left_rear1_link', 'lf1':'left_rear2_link', 'lf00':'left_front1_link',
                   'lf01':'left_front2_link', 'lf02':'left_front3_link', 'lf03':'left_front4_link',
                   'lfwheel':'left_wheel_link', 'rf0':'right_rear1_link', 'rf1':'right_rear2_link',
                   'rf00':'right_front1_link', 'rf01':'right_front2_link', 'rf02':'right_front3_link',
                   'rf03':'right_front4_link', 'rfwheel':'right_wheel_link'}
        masses = []
        for own, other in mapping.items():
            node = tree.find(f".//body[@name='{own}']/inertial"); item = reference_bodies[other]
            ours = float(node.get('mass')); theirs = float(item['attributes']['physics:mass'])
            masses.append(dict(current_body=own, reference_body=other, current_mass_kg=ours,
                               reference_mass_kg=theirs, current_to_reference_mass_ratio=ours/theirs))
        loops = []
        for prefix, side in [('lf', 'left'), ('rf', 'right')]:
            for own, other in [(prefix+'_loop1', side+'_f3r1_joint'), (prefix+'_loop2', side+'_f4r2_joint')]:
                node = tree.find(f"equality/connect[@name='{own}']"); joint = reference_joints[other]
                normalized = {mapping[node.get('body1')], mapping[node.get('body2')]}
                actual = {joint['body0'].split('/')[-1], joint['body1'].split('/')[-1]}
                assert normalized == actual
                loops.append(dict(current=own, reference=other, normalized_bodies=sorted(actual),
                                  current_type='MuJoCo connect: three translational constraints', reference_type=joint['type'],
                                  reference_excluded_from_articulation=joint['attributes'].get('physics:excludeFromArticulation')))
            joint = reference_joints[side+'_s2r2_joint']; assert joint['body1'].endswith(side+'_rear2_link')
            loops.append(dict(current=side+'_spring_loop', reference=side+'_s2r2_joint', normalized_bodies=[side+'_spring2_link', side+'_rear2_link'],
                              current_type='MuJoCo connect', reference_type=joint['type'], same_connectivity=True))
        springs = {}
        for side in ('left', 'right'):
            barrel = tree.find(f".//body[@name='{side}_spring1']"); rod = barrel.find(f"body[@name='{side}_spring2']")
            position = np.fromstring(rod.get('pos'), sep=' '); axial = float(position[2]); lateral = float(np.linalg.norm(position[:2]))
            ref = reference_spring(reference_joints, side)
            forces = []
            for length in (.20, .21, .22, .225):
                own_compression = max(0., axial+.010-length)
                ref_compression = max(0., ref['zero_compression_axial_mount_distance_m']-length)
                forces.append(dict(axial_mount_distance_m=length, current_elastic_force_n=float(np.clip(150./.09*own_compression, 0., 150.)),
                                   reference_elastic_force_n=float(400.+(600.-400.)/.07*ref_compression)))
            springs[side] = dict(current=dict(zero_axial_mount_distance_m=axial, fixed_lateral_eye_offset_m=lateral,
                                zero_compression_axial_mount_distance_m=axial+.010, slide_axis=rod.find('joint').get('axis'),
                                slide_limited=rod.find('joint').get('limited'), hinge_limited=barrel.find('joint').get('limited')),
                                reference=ref, static_force_at_same_axial_distance=forces)
        mounts = []
        for own, side in [('lf', 'left'), ('rf', 'right')]:
            for kind, current_direction, current_site, other_joint, other_point in [
                ('upper', own+'1', side+'_gas_spring_upper', side+'_rear2_joint', side+'_spring1_joint'),
                ('lower', own+'wheel', side+'_gas_spring_lower', side+'_wheel_joint', side+'_s2r2_joint')]:
                current = rod_coordinates(np.fromstring(tree.find(f".//body[@name='{current_direction}']").get('pos'), sep=' '),
                                          np.fromstring(tree.find(f".//site[@name='{current_site}']").get('pos'), sep=' '))
                other = rod_coordinates(reference_joints[other_joint]['attributes']['physics:localPos0'],
                                        reference_joints[other_point]['attributes']['physics:localPos0' if kind == 'upper' else 'physics:localPos1'])
                mounts.append(dict(side=side, mount=kind, coordinates='along rod / perpendicular in XZ plane, meters',
                                   current=current, reference=other,
                                   invariant_point_difference_m=float(np.linalg.norm(np.asarray(current)-other))))
        guides = [b for b in reference['bodies'] if '_guide_' in b['name']]
        result = dict(scope='Read-only source structure and parameter comparison; no physical or dynamic equivalence claim',
                      environment_steps=0, current_source=str(source.resolve()), current_source_sha256=digest(source),
                      usd_extraction=str(args.usd_extract), usd_extraction_sha256=digest(args.usd_extract),
                      reference_source_files=reference['source_files'], body_mapping=mapping, mass_comparison=masses,
                      closed_loop_comparison=loops, spring_comparison=springs, mounting_geometry_in_rod_coordinates=mounts,
                      extra_reference_guide_bodies=len(guides), extra_reference_guide_mass_kg=sum(float(b['attributes']['physics:mass']) for b in guides),
                      shared_motor_armature_kg_m2=.015795, current_source_modified=False,
                      limitations=['Matched topology does not imply identical dimensions, masses, joint limits or dynamics',
                                   'Reference front/rear naming is opposite to the corresponding long/short current-model branches',
                                   'USD prismatic X and MJCF slide Z are local axes; compare physical extension direction and mount distance',
                                   'Different zero poses prevent interpreting 60.76mm versus10mm as a direct physical preload ratio',
                                   'The reference400N baseline is not the user hardware manufacturer150N rating'])
        (args.output/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(dict(loop_connections_matched=len(loops), mass_comparison=masses[:7], spring_comparison=springs), indent=2))

    main()


def view_leg_pose_control():
    """Read-only 3D playback of a saved MuJoCo Warp leg-pose control experiment."""
    import time

    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    parser = argparse.ArgumentParser(view_leg_pose_control.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8779)
    parser.add_argument('--snapshot', type=Path, help='Save initial/final MuJoCo views and exit')
    args = parser.parse_args()
    report = json.loads((args.run / 'report.json').read_text())
    assert json.loads((args.run / 'verification.json').read_text())['passed']
    trace = np.load(args.run / 'traces.npz')
    model = mujoco.MjModel.from_xml_path(str(args.run / 'model.xml'))
    data = mujoco.MjData(model)
    if args.snapshot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        model.vis.global_.offwidth, model.vis.global_.offheight = 800, 600
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, .66]
        camera.azimuth, camera.elevation, camera.distance = 90, -8, 1.1
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        with mujoco.Renderer(model, width=800, height=600) as renderer:
            for ax, index, title in zip(axes, (0, -1), ('Initial pose', 'Controlled pose')):
                data.qpos[:] = trace['qpos'][index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                ax.imshow(renderer.render())
                length = trace['actual_length_m'][index] * 1000
                angle = np.degrees(trace['actual_angle_rad'][index])
                ax.set_title(f'{title}\nL/R: {length[0]:.2f}/{length[1]:.2f} mm; {angle[0]:.2f}/{angle[1]:.2f} deg')
                ax.axis('off')
        fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.84, wspace=.025)
        fig.savefig(args.snapshot, dpi=140, bbox_inches='tight', pad_inches=.15)
        plt.close(fig)
        return
    # 回放每10ms一帧；物理状态来自已完成的GPU积分。
    indices = np.arange(0, len(trace['time_s']), 5)
    positions, rotations = [], []
    for index in indices:
        data.qpos[:] = trace['qpos'][index]
        mujoco.mj_kinematics(model, data)
        positions.append(data.xpos.copy())
        rotations.append(data.xmat.reshape(-1, 3, 3).copy())
    for i in range(model.ngeom):
        if model.body(model.geom_bodyid[i]).name == 'base_link':
            model.geom_matid[i] = -1
            model.geom_rgba[i] = [.55, .60, .67, .3]
    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='MuJoCo · 腿长与腿角控制')
    scene = MjlabViserScene(server, model, 1)
    scene.camera_tracking_enabled = False
    scene.create_scene_gui(camera_distance=1.7, camera_azimuth=90., camera_elevation=8., show_debug_viz_control=False)
    server.scene.add_grid('/floor', width=4., height=4., cell_size=.1, section_size=1., plane='xy')
    server.gui.add_markdown(f'**目标：{report["target_length_mm"]:.0f} mm / {report["target_angle_deg"]:.0f}°**\n\n机身固定；腿角相对机身竖直方向。')
    playing = server.gui.add_checkbox('播放', initial_value=False)
    slider = server.gui.add_slider('仿真时间 / 秒', min=0., max=16., step=.01, initial_value=16.)
    restart = server.gui.add_button('从头播放')
    table = server.gui.add_markdown('')
    server.gui.add_markdown('使用冻结的局部负载/摩擦/阻尼参数，关节PID控制加静态负载补偿。\n\n**这是GPU动力学结果回放，未连接USB或驱动实机。** 190mm/30°超出参数已验证姿态范围，模型内到位不代表真机已验证。')

    @restart.on_click
    def reset(_):
        slider.value = 0.
        playing.value = True

    @server.on_client_connect
    def connect(client):
        client.camera.position = (.65, 1.65, .9)
        client.camera.look_at = (0., 0., .65)
        client.camera.up_direction = (0., 0., 1.)

    last = time.monotonic()
    print(json.dumps(dict(url=f'http://127.0.0.1:{server.get_port()}/', hardware_access=False, new_physics_steps=0)), flush=True)
    while True:
        now = time.monotonic()
        if playing.value and server.get_clients():
            slider.value = min(16., slider.value + min(now - last, .1))
            if slider.value >= 16.:
                playing.value = False
        last = now
        frame = min(round(slider.value / .01), len(indices) - 1)
        index = indices[frame]
        scene.update_from_arrays(np.asarray(positions[frame])[None], np.asarray(rotations[frame])[None],
                                 qpos=trace['qpos'][index][None], qvel=trace['qvel'][index][None],
                                 ctrl=np.zeros((1, model.nu)))
        length, angle = trace['actual_length_m'][index] * 1000, np.degrees(trace['actual_angle_rad'][index])
        target_l, target_a = trace['target_length_m'][index] * 1000, np.degrees(trace['target_angle_rad'][index])
        rows = ['| 项目 | 左腿 | 右腿 |', '|---|---:|---:|',
                f'| 当前长度 mm | {length[0]:.2f} | {length[1]:.2f} |',
                f'| 目标长度 mm | {target_l[0]:.2f} | {target_l[1]:.2f} |',
                f'| 当前腿角 ° | {angle[0]:.2f} | {angle[1]:.2f} |',
                f'| 目标腿角 ° | {target_a[0]:.2f} | {target_a[1]:.2f} |']
        torque = trace['request_nm'][index]
        rows += [f'| 前电机请求 N·m | {torque[0]:.2f} | {torque[2]:.2f} |',
                 f'| 后电机请求 N·m | {torque[1]:.2f} | {torque[3]:.2f} |']
        table.content = '\n'.join(rows)
        time.sleep(.03)
