"""real2sim / fit checks. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def check_leg_load_rollback():
    """Check the original plant on actual GPU training and native playback paths."""
    import inspect
    import sys

    import mujoco
    import numpy as np
    import torch

    from ct_mjlab.envs.chuanliantui.fitted_leg_load import PARAMETERS, parameter_record
    from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force
    from ct_mjlab.envs.chuanliantui.huananhu_env_cfg import make_huananhu_env_cfg
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv

    parser = argparse.ArgumentParser(check_leg_load_rollback.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checks, evidence = {}, {}

    def verify(name, value):
        checks[name] = bool(value)
        assert checks[name], name

    raw = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    # 按真实名称查索引，避免训练装配后的关节编号变化造成误判。
    names = ('lf0', 'lf00', 'rf0', 'rf00') + tuple(raw.joint(int(i)).name for i in range(raw.njnt)
        if raw.jnt_type[i] == mujoco.mjtJoint.mjJNT_SLIDE)
    raw_ids = [raw.joint(name).dofadr[0] for name in names]
    nominal = {field: np.array(getattr(raw, field)[raw_ids])
               for field in ('dof_frictionloss', 'dof_damping')}
    verify('common_training_default_off', not make_huananhu_env_cfg(play=False).actions['pd'].fitted_leg_load)
    try:
        for randomized in (False, True):
            label = 'training' if randomized else 'nominal_gpu'
            wrapper = FudanEnv(20, seed=30001, randomized=randomized)
            env, action = wrapper.env, wrapper.action
            try:
                verify(label + '_no_fitted_load', action.leg_load is None)
                ids = [env.sim.mj_model.joint('robot/' + name).dofadr[0] for name in names]
                for field, expected in nominal.items():
                    verify(label + '_' + field, torch.allclose(getattr(env.sim.model, field)[..., ids],
                        torch.as_tensor(expected, device=wrapper.device, dtype=torch.float32)))
                calls, spring_errors = [], []
                original_step = env.sim.step

                def observed_step(*a, **kw):
                    calls.append(1)
                    verify(label + '_no_extra_applied_load', (env.sim.data.qfrc_applied[:, ids] == 0).all())
                    expected = gas_spring_force(env.sim.data.qpos[:, action._spring_q_adr],
                        env.sim.data.qvel[:, action._spring_v_adr], action._spring_force_bias)
                    spring_errors.append(float((env.sim.data.ctrl[:, action._spring_ids] - expected).abs().max()))
                    return original_step(*a, **kw)

                env.sim.step = observed_step
                wrapper.reset()
                for _ in range(30):
                    wrapper.step(torch.zeros(20, 6, device=wrapper.device), auto_reset=False, resample=False)
                verify(label + '_original_spring_each_step', len(calls) >= 150 and max(spring_errors) < .0001)
                verify(label + '_finite', torch.isfinite(env.sim.data.qpos).all() and torch.isfinite(env.sim.data.qvel).all())
                evidence[label] = dict(physics_steps=len(calls), spring_max_error_n=max(spring_errors),
                    profile=parameter_record(action.leg_load is not None),
                    actual={field: getattr(env.sim.model, field)[..., ids].cpu().tolist() for field in nominal})
            finally:
                env.close()
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'sim2sim'))
        from mj_sim2sim_huananhu_multimode import Playback
        from mj_sim2sim_chuanliantui_stand_v2 import StandV2Playback
        verify('stand_playback_default_off', inspect.signature(StandV2Playback).parameters['fitted_leg_load'].default is False)
        playback = Playback('normal')
        verify('native_playback_no_fitted_load', playback.leg_load is None)
        native_ids = [playback.model.joint(name).dofadr[0] for name in names]
        for field, expected in nominal.items():
            verify('native_' + field, np.array_equal(getattr(playback.model, field)[native_ids], expected))
        evidence['preserved_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in (MODEL_XML, PARAMETERS)}
    finally:
        result = dict(passed=len(checks) >= 17 and all(checks.values()), checks=checks, evidence=evidence,
            physics_backend='mujoco_warp_gpu', policy_training_updates=0, hardware_commands=0,
            scope='Actual20-world nominal/training GPU forces and native construction; not full motion acceptance')
        (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)


def check_leg_response_validation():
    """Check continuous-window input gates against the original physical recording."""

    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay
    from scripts.agent.real2sim.validate_leg_response_gpu import motion_blocks

    parser=argparse.ArgumentParser(check_leg_response_validation.__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    session=Path('artifacts/real2sim/h7-leg-capture-20261104/leg-neutral-motion-05')
    decoded=Path('artifacts/real2sim/h7-leg-capture-20261104/leg-neutral-motion-05-output')
    original=replay.read_data(session,decoded)
    extended=replay.read_data(session,decoded,original[-2],23.)
    assert original[-2:]==(315.457,323.457)
    assert extended[-2:]==(315.457,338.457)
    assert np.array_equal(original[6],extended[6][:len(original[6])])
    for duration in (-1.,0.,float('nan'),.0005):
        try:replay.read_data(session,decoded,duration=duration)
        except ValueError:pass
        else:raise AssertionError('Invalid duration was accepted')
    try:replay.read_data(session,decoded,original[-2],10000.)
    except ValueError as error:assert 'cover' in str(error)
    else:raise AssertionError('Truncated recording was accepted')
    blocks,ratios=motion_blocks(original[4],original[5],original[-2],original[-1])
    assert len(blocks)==1 and min(ratios)==0.,'Old unidirectional fitting data cannot satisfy the new protocol'
    times=np.arange(0,12,.01);frames=np.zeros((len(times),160))
    for left,right,rate in ((1,2,-.01),(3,4,.01),(5,6,-.03),(7,8,.03)):
        frames[(times>=left)&(times<right),91]=rate
    blocks,ratios=motion_blocks(frames,times,0,12)
    assert len(blocks)==4 and np.allclose(ratios,3.)
    result=dict(passed=True,scope='recorded input parsing and new bidirectional protocol gates; no hardware or dynamics',
                original_8s_unchanged=True,continuous_23s_prefix_identical=True,
                invalid_duration_rejected=True,truncated_window_rejected=True,
                old_fitting_trajectory_rejected_by_motion_protocol=True,two_speed_reversal_detected=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:json.dump(result,file,indent=2)
    print(json.dumps(result,indent=2))


def check_length_fit_policy():
    """Check transferred load indices/parameters and paired GPU traces without integration."""

    import mujoco
    import numpy as np

    parser = argparse.ArgumentParser(check_length_fit_policy.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--branch', default='candidate-both')
    args = parser.parse_args()
    root, branch = args.recording, args.recording / args.branch
    output = branch / 'transfer-verification.json'
    assert not output.exists()
    protocol = json.loads((branch / 'protocol.json').read_text())
    baseline = json.loads((root / 'baseline/protocol.json').read_text())
    assert protocol['samples'] == baseline['samples']
    identity = protocol['response_parameters']
    bundle_path = Path(identity['path'])
    assert hashlib.sha256(bundle_path.read_bytes()).hexdigest() == identity['sha256']
    bundle = json.loads(bundle_path.read_text())
    for path, digest in bundle['source'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    p, sides = bundle['candidate'], bundle.get('sides', ['right'])
    model = mujoco.MjModel.from_binary_path(str(branch / 'fixtures/model.mjb'))
    reference = mujoco.MjModel.from_binary_path(str(root / 'baseline/fixtures/model.mjb'))
    assert np.array_equal(model.dof_armature, reference.dof_armature)
    assert np.array_equal(model.actuator_ctrlrange, reference.actuator_ctrlrange)
    qids, vids, sids = [], [], []
    for side in sides:
        prefix = 'lf' if side == 'left' else 'rf'
        joints = [model.joint('robot/' + prefix + suffix) for suffix in ('0', '00')]
        qids.append([j.qposadr[0] for j in joints])
        vids.append([j.dofadr[0] for j in joints])
        sids.append(model.joint('robot/' + side + '_spring2_joint').dofadr[0])
    with np.load(branch / 'response-batch-0/response-audit.npz') as source:
        a = source['audit'].astype(float)
        assert np.array_equal(source['motor_q'], qids)
        assert np.array_equal(source['motor_v'], vids)
        assert source['sides'].tolist() == sides
        friction = source['dof_frictionloss'].copy()
        damping = source['dof_damping'].copy()
        slider_q = source['slider_q'].copy()
    expected_friction = np.tile(model.dof_frictionloss, (len(protocol['samples']), 1))
    expected_damping = np.tile(model.dof_damping, (len(protocol['samples']), 1))
    expected_friction[:, np.asarray(vids)] = p['static_nm']
    expected_damping[:, np.asarray(vids)] = p['damping_nms_rad']
    expected_damping[:, sids] += p['seal_damping_ns_m']
    friction_error = float(abs(friction-expected_friction).max())
    damping_error = float(abs(damping-expected_damping).max())
    signs = np.array([-1. if s == 'left' else 1. for s in sides])
    parity = slider_parity = 0.
    for world, sample in enumerate(protocol['samples']):
        sid = sample['id']
        with np.load(branch / 'fixtures' / (sid + '_initial.npz')) as left, np.load(root / 'baseline/fixtures' / (sid + '_initial.npz')) as right:
            assert set(left.files) == set(right.files)
            for key in left.files:assert np.array_equal(left[key], right[key]), (sid, key)
        with np.load(branch / 'traces' / (sid + '.npz')) as trace:
            n = min(len(trace['qpos'])-1, len(a)//5)
            states = trace['qpos'][:n]
            parity = max(parity, float(abs(a[:n*5:5, world, :, :2] - states[:, qids]*signs[None,:,None]).max()))
            slider_parity = max(slider_parity, float(abs(a[:n*5:5, world, :, 4] - states[:, slider_q]).max()))
    force_check = json.loads((branch / 'response-batch-0/response-verification.json').read_text())
    selected = protocol['selected_policy']
    assert hashlib.sha256(Path(selected['checkpoint']).read_bytes()).hexdigest() == selected['checkpoint_sha256']
    result = dict(passed=bool(force_check['passed'] and parity<1e-7 and slider_parity<1e-7
        and friction_error<1e-6 and damping_error<1e-4), samples=len(protocol['samples']),
        sides=sides, mirrored_left='left' in sides, initial_parameters_identical=True,
        initial_memory_force_n=0., motor_pose_parity_rad=parity, slider_pose_parity_m=slider_parity,
        friction_parameter_error_nm=friction_error, damping_parameter_error=damping_error,
        actuator_ranges_and_armature_unchanged=True, selected_policy=selected,
        physics_steps=0, policy_training_updates=0, hardware_commands=0,
        scope='Transfer/state/force check, not physical identification or behavioral acceptance')
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    assert result['passed']


def check_ordered_leg_constraints():
    """Verify canonicalization is a within-world row permutation, preserving all equations and states."""

    import mujoco
    import numpy as np
    import warp as wp
    import mujoco_warp as mw

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit
    from scripts.agent.real2sim import ordered_leg_constraints as ordered

    parser=argparse.ArgumentParser(check_ordered_leg_constraints.__doc__);parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);wp.init()
    source=args.experiment/'final-original'; raw=np.load(source/'physics.npz')
    model=mujoco.MjModel.from_xml_path(str(source/'model.xml'))
    from wheel_response import prepare_wheel_response
    prepare_wheel_response(model);model.opt.jacobian=mujoco.mjtJacobian.mjJAC_DENSE
    model.opt.cone=mujoco.mjtCone.mjCONE_ELLIPTIC;model.geom_contype[:]=model.geom_conaffinity[:]=0
    profile=json.loads((source/'report.json').read_text())['results'][0]['parameters']
    mv=[model.joint(n).dofadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
    sv=[model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
    model.dof_frictionloss[mv+sv]=1e-6;model.dof_solref[mv+sv]=[.002,1.]
    model.dof_solimp[mv+sv]=[.999,.9999,.001,.5,2.]
    model.dof_damping[mv]=profile['damping_nms_rad']
    times=np.tile(np.array([0.,1.,2.9,3.,3.02,3.1]),8);ix=np.rint(times/.0002).astype(int)
    q=raw['qpos'][ix,0];v=raw['qvel'][ix,0];ctrl=raw['ctrl'][ix,0];count=len(ix)
    assert len(np.unique(q,axis=0))>1
    with wp.ScopedDevice('cuda:0'):
        gm=mw.put_model(model,batch_sizes={'dof_frictionloss':count})
        gm.dof_frictionloss.assign(raw['friction_capacity'][ix,0])
        gd=mw.put_data(model,mujoco.MjData(model),nworld=count,nconmax=128,njmax=256)
        gd.qpos.assign(q);gd.qvel.assign(v);gd.ctrl.assign(ctrl)
        mw.step1(gm,gd)
        names=['type','id','J','D','pos','margin','vel','aref','frictionloss']
        before={name:getattr(gd.efc,name).numpy() for name in names};n=gd.nefc.numpy()
        ordered.apply(gd,ordered.buffers(gm,gd))
        after={name:getattr(gd.efc,name).numpy() for name in names}
        assert np.array_equal(gd.qpos.numpy(),q) and np.array_equal(gd.qvel.numpy(),v)
        assert np.array_equal(gd.ctrl.numpy(),ctrl) and not np.any(gd.time.numpy())
        assert not np.any(gd.efc.jtdaj_nblock.numpy())
    errors=[];changed=0
    for w in range(count):
        length=int(n[w]);order=sorted(range(length),key=lambda r:(int(before['type'][w,r]),int(before['id'][w,r]),r))
        changed+=order!=list(range(length))
        for name in names: assert np.array_equal(after[name][w,:length],before[name][w,order]),name
        j=before['J'][w,:length].astype(float);d=before['D'][w,:length].astype(float)
        a=after['J'][w,:length].astype(float);b=after['D'][w,:length].astype(float)
        h=j.T@(d[:,None]*j);g=a.T@(b[:,None]*a)
        errors.append(float(abs(h-g).max()/max(1.,abs(h).max())))
    assert max(errors)<1e-12
    result=dict(equation_permutation_passed=True,worlds=count,distinct_input_states=len(np.unique(q,axis=0)),
        worlds_with_changed_constraint_order=changed,all_active_equation_fields_bitwise_preserved=names,
        positions_velocities_controls_bitwise_preserved=True,max_relative_normal_matrix_error=max(errors),
        physical_integration_steps=0,source_sha256=fit.audit.digest(Path(ordered.__file__)),
        no_global_library_modifications=True)
    fit.search.write_json(args.output/'report.json',result);print(json.dumps(result),flush=True)


def check_repaired_fit_repeatability():
    """Compare identical frozen-candidate GPU inputs across recording and batch sizes."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit

    parser = argparse.ArgumentParser(check_repaired_fit_repeatability.__doc__); parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False); fit.wp.init()
    profile = json.loads((args.experiment/'selected-parameters.json').read_text())
    inputs = fit.input_data('original'); model = mujoco.MjModel.from_xml_path(str(args.experiment/'final-original/model.xml'))
    baseline_report=json.loads((args.experiment/'final-original/report.json').read_text())
    mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
    with np.load(args.experiment/'final-original/trials.npz') as saved: baseline = saved['qpos'][::10].copy()
    rows = {}; total = 0
    for count in (1, 24):
        directory = args.output/f'clones-{count:02d}'
        _, report = fit.run([profile]*count, inputs, directory, full=False,
            solver_profile=baseline_report.get('solver_profile','incremental'),
            regularization=baseline_report.get('numerical_regularization','original'))
        total += report['new_gpu_environment_steps']
        with np.load(directory/'trials.npz') as saved:
            q = saved['qpos']; error = np.degrees(q[:, [0, count], :][:, :, mq]-baseline[:, :, mq])
            assert np.array_equal(q[0], np.broadcast_to(baseline[0, 0], q[0].shape))
            within = []
            for branch in (0, 1):
                states = q[:, branch*count:(branch+1)*count, :][:, :, mq]
                within.append(np.max(abs(np.degrees(states-states[:, :1])), axis=(0, 1)).tolist())
        rows[str(count)] = dict(max_difference_from_archived_single_deg=abs(error).max(0).tolist(),
                               max_difference_between_identical_clones_deg=within)
    result = dict(identical_parameters=True, identical_initial_state=True, identical_recorded_torque=True,
        recording='original8s', physics_dt_s=.0002, new_gpu_environment_steps=total, comparisons=rows,
        repeatability_tolerance_deg=.01, reproducible=bool(max(max(np.max(v['max_difference_from_archived_single_deg']),
            np.max(v['max_difference_between_identical_clones_deg'])) for v in rows.values())<.01),
        conclusion_scope='Distinguishes execution/recording/batch sensitivity; does not uniquely identify its solver-level cause',
        hardware_access=False, shared_model_modified=False)
    fit.search.write_json(args.output/'report.json', result); print(json.dumps(result, indent=2), flush=True)


def check_seal_coordinate_gpu():
    """GPU static-friction coordinate check; equal physical load, no real hardware or policy."""
    PROGRAM_SOURCE=Path(__file__).read_bytes()

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.control_leg_pose_gpu import gas_spring_force,leg_pose
    from scripts.agent.real2sim.elastic_joint_resistance import initial_preload

    parser=argparse.ArgumentParser(check_seal_coordinate_gpu.__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    a=np.load(args.inputs/'inputs.npz');m=mujoco.MjModel.from_xml_path(str(args.model));d=mujoco.MjData(m)
    mq,mv=a['mq'].astype(int),a['mv'].astype(int)
    slider=m.joint('right_spring2_joint').dofadr[0];span=m.tendon('right_seal_span').id
    m.dof_frictionloss[:]=0;m.dof_frictionloss[slider]=1e-6;m.tendon_frictionloss[:]=1e-6
    m.dof_solref[slider]=m.dof_solref[mv[2]];m.dof_solimp[slider]=m.dof_solimp[mv[2]]
    m.geom_contype[:]=m.geom_conaffinity[:]=0;m.opt.gravity[:]=a['gravity'][0]
    d.qpos[:]=a['initial_q'];d.qvel[:]=0
    residual,info=initial_preload(m,d,np.zeros(4),return_tangent=True);holding=-residual
    tangent=np.array(info['tangent']);mujoco.mj_forward(m,d)
    tendon_jac=np.zeros(m.nv);start=m.ten_J_rowadr[span];stop=start+m.ten_J_rownnz[span]
    tendon_jac[m.ten_J_colind[start:stop]]=d.ten_J[start:stop]
    axial=d.qpos[m.joint('right_spring2_joint').qposadr[0]]+m.body('right_spring2').pos[2]
    force_ratio=d.ten_length[span]/axial
    parity=float(abs(force_ratio*tendon_jac@tangent-tangent[slider]).max())
    motors=[m.actuator(n+'_motor').id for n in ('lf0','lf00','rf0','rf00')]
    spring=[m.actuator(s+'_gas_spring_motor').id for s in ('left','right')]
    sq=[m.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
    sv=[m.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
    sf=np.zeros((2,m.nv),dtype='f4');sf[0,slider]=100
    tf=np.zeros((2,m.ntendon),dtype='f4');tf[1,span]=100*force_ratio
    pressure=np.zeros((2,m.nv),dtype='f4');pressure[:,slider]=-80
    import warp as wp
    import mujoco_warp as mw
    from scripts.agent.real2sim import ordered_leg_constraints as ordered
    wp.init();positions=[];velocities=[]
    with wp.ScopedDevice('cuda:0'):
        gm=mw.put_model(m,batch_sizes={'dof_frictionloss':2,'tendon_frictionloss':2})
        gm.dof_frictionloss.assign(sf);gm.tendon_frictionloss.assign(tf)
        gd=mw.put_data(m,d,nworld=2,nconmax=128,njmax=256)
        gd.qpos.assign(np.tile(a['initial_q'],(2,1)).astype('f4'));gd.qvel.zero_()
        buffers=ordered.buffers(gm,gd)
        with wp.ScopedCapture() as capture:
            for _ in range(10):mw.step1(gm,gd);ordered.apply(gd,buffers);mw.step2(gm,gd)
        for i in range(501):
            q,v=gd.qpos.numpy(),gd.qvel.numpy();positions.append(q.copy());velocities.append(v.copy())
            if i==500:break
            control=np.zeros((2,m.nu),dtype='f4');control[:,motors]=holding
            control[:,spring]=gas_spring_force(q[:,sq],v[:,sv])
            axial=q[1,sq[1]]+m.body('right_spring2').pos[2]
            tf[1,span]=100*np.hypot(axial,m.body('right_spring2').pos[1])/abs(axial)
            gm.tendon_frictionloss.assign(tf)
            gd.ctrl.assign(control);gd.qfrc_applied.assign(pressure);wp.capture_launch(capture.graph)
    q=np.array(positions);v=np.array(velocities);length,angle,_=leg_pose(q[:,:,mq]*a['sign']+a['zero'])
    drift=abs(length[:,:,1]-length[0,:,1]).max(0)*1000
    report=dict(scope='synthetic static-friction coordinate check, not real-response validation',physics_backend='mujoco_warp_gpu',
                seconds=1.,new_gpu_environment_steps=10000,policy_training_updates=0,hardware_access=False,
                applied_constant_slider_load_n=-80.,friction_capacity_n=100.,motor_holding_nm=holding.tolist(),
                virtual_work_jacobian_max_error_m_rad=parity,slider_reference_inverse_weight=float(m.dof_invweight0[slider]),
                spatial_reference_inverse_weight=float(m.tendon_invweight0[span]),
                initial_axial_to_span_force_ratio=float(force_ratio),
                max_leg_drift_mm={'slider':float(drift[0]),'spatial':float(drift[1])},
                final_slider_velocity_m_s=v[-1,:,slider].tolist(),input_model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    report['program_sha256']=hashlib.sha256(PROGRAM_SOURCE).hexdigest()
    report['passed']=bool(parity<1e-5 and drift[1]<.5 and drift[0]>5*max(drift[1],.001))
    np.savez_compressed(args.output/'traces.npz',time_s=np.arange(501)*.002,qpos=q,qvel=v,length_m=length,angle_rad=angle)
    (args.output/'check_seal_coordinate_gpu.py').write_bytes(PROGRAM_SOURCE)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert report['passed']


def inspect_leg_gpu_constraints():
    """Inspect exact-clone GPU forward stages at frozen GPU states; no integration."""

    import mujoco
    import numpy as np
    import warp as wp
    import mujoco_warp as mw

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit

    parser = argparse.ArgumentParser(inspect_leg_gpu_constraints.__doc__); parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False); wp.init()
    root = args.experiment/'final-original'; report = json.loads((root/'report.json').read_text())
    profile = report['results'][0]['parameters']; recorded = np.load(root/'physics.npz')
    model = mujoco.MjModel.from_xml_path(str(root/'model.xml'))
    from wheel_response import prepare_wheel_response
    prepare_wheel_response(model); model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE; model.opt.iterations=100
    model.opt.tolerance=1e-10; model.opt.impratio=10; model.geom_contype[:]=model.geom_conaffinity[:]=0
    mv = [model.joint(n).dofadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
    sv = [model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
    sq = [model.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
    sid = [model.actuator(s+'_gas_spring_motor').id for s in ('left','right')]
    model.dof_frictionloss[mv+sv]=1e-6; model.dof_solref[mv+sv]=[.002,1.]
    model.dof_solimp[mv+sv]=[.999,.9999,.001,.5,2.]
    row=[]
    for j in range(4): row += [profile[k][j] for k in ('friction_nm','motor_dynamic_positive_nm','motor_dynamic_negative_nm','motor_velocity_scale_rad_s','damping_nms_rad')]
    for side in range(2): row += [profile[k][side] for k in ('spring_reference_force_n','spring_stiffness_n_m','spring_damping_ns_m','spring_friction_n')]
    count=48; results={}
    for seconds in (0.,2.9,3.0,3.02):
        k=round(seconds/.0002); data=mujoco.MjData(model)
        data.qpos[:]=recorded['qpos'][k,0];data.qvel[:]=recorded['qvel'][k,0];data.ctrl[:]=recorded['ctrl'][k,0]
        with wp.ScopedDevice('cuda:0'):
            gm=mw.put_model(model,batch_sizes={'dof_frictionloss':count,'dof_damping':count})
            damping=np.tile(model.dof_damping,(count,1)).astype(np.float32);damping[:,mv]=profile['damping_nms_rad']
            friction=np.tile(model.dof_frictionloss,(count,1)).astype(np.float32);friction[:,sv]=profile['spring_friction_n']
            gm.dof_damping.assign(damping);gm.dof_frictionloss.assign(friction)
            gd=mw.put_data(model,data,nworld=count,nconmax=128,njmax=256)
            ids=[wp.array(x,dtype=wp.int32) for x in (mv,sq,sv,sid)]
            wp.launch(fit.forces,dim=count,inputs=[gd.qpos,gd.qvel,wp.array(np.tile(row,(count,1)),dtype=wp.float32),*ids,gm.dof_frictionloss,gd.ctrl])
            mw.forward(gm,gd)
            assert not np.any(gd.time.numpy())
            values={name:getattr(gd,name).numpy() for name in ('qpos','qvel','M','qfrc_bias','qfrc_passive','qfrc_actuator','qfrc_smooth','qacc','solver_niter','nefc')}
            efc={name:getattr(gd.efc,name).numpy() for name in ('type','id','J','D','vel','aref','frictionloss','force','state')}
        assert np.array_equal(values['qpos'],np.broadcast_to(values['qpos'][0],values['qpos'].shape))
        assert np.array_equal(values['qvel'],np.broadcast_to(values['qvel'][0],values['qvel'].shape))
        n=int(values['nefc'][0]); assert np.all(values['nefc']==n)
        canonical={name:[] for name in efc}
        for world in range(count):
            order=sorted(range(n),key=lambda r:(int(efc['type'][world,r]),int(efc['id'][world,r]),r))
            for name in efc: canonical[name].append(efc[name][world,order])
        canonical={k:np.asarray(v) for k,v in canonical.items()}
        maximum=lambda a:float(np.max(abs(a.astype(float)-a[:1].astype(float))))
        result=dict(active_rows=n,raw_row_order_identical=bool(np.array_equal(efc['id'][:,:n],np.broadcast_to(efc['id'][0,:n],(count,n)))),
            stage_max_clone_difference={name:maximum(value) for name,value in values.items()},
            canonical_constraint_max_clone_difference={name:maximum(value) for name,value in canonical.items()})
        results[str(seconds)]=result
        np.savez_compressed(args.output/(f'state-{seconds:g}.npz'),**values,**{'efc_'+k:v for k,v in efc.items()})
        print(json.dumps(dict(seconds=seconds,**result)),flush=True)
    fit.search.write_json(args.output/'report.json',dict(results=results,physical_integration_steps=0,
        scope='Same frozen GPU state broadcast to48 worlds; row sorting is analysis only, not applied to dynamics'))


def view_length_fit_policy():
    """Read-only side-by-side playback of the8000 policy's original/fitted GPU traces."""
    import time

    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    parser = argparse.ArgumentParser(view_length_fit_policy.__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8781)
    parser.add_argument('--branch', default='candidate')
    parser.add_argument('--baseline', default='baseline')
    args = parser.parse_args()
    protocols = [json.loads((args.recording / name / 'protocol.json').read_text()) for name in (args.baseline, args.branch)]
    assert protocols[0]['samples'] == protocols[1]['samples']
    both = protocols[1].get('response_parameters',{}).get('sides')==['left','right'] or protocols[1].get('physical_leg_load',{}).get('mirrored_left',False)
    fitted_label = '双腿拟合' if both else '右腿拟合'
    model = mujoco.MjModel.from_binary_path(str(args.recording / args.baseline / 'fixtures/model.mjb'))
    data = mujoco.MjData(model)
    records = {}
    for sample in protocols[0]['samples']:
        case = sample['case']
        label = f'{sample["id"]} | {case["category"]} | {case["segments"][0]["command"]}'
        branches = []
        for name in (args.baseline, args.branch):
            with np.load(args.recording / name / 'traces' / (sample['id'] + '.npz')) as source:
                branches.append({k: source[k] for k in ('qpos', 'qpos_time', 'linear_body', 'roll_pitch_deg')})
        records[label] = (sample, branches)
    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='8000轮 · 拟合参数GPU对照')
    scene = MjlabViserScene(server, model, 2)
    scene.camera_tracking_enabled = False
    scene.create_scene_gui(camera_distance=2.5, camera_azimuth=110., camera_elevation=20., show_debug_viz_control=False)
    server.scene.add_grid('/ground', width=60., height=60., cell_size=.1, section_size=1., plane='xy')
    selector = server.gui.add_dropdown('工况', options=list(records))
    play = server.gui.add_checkbox('播放', initial_value=True)
    follow = server.gui.add_checkbox('镜头跟随', initial_value=True)
    slider = server.gui.add_slider('时间 / 秒', min=0., max=15., step=.01, initial_value=0.)
    status = server.gui.add_markdown('')
    server.gui.add_markdown(f'**蓝标：原模型；橙标：{fitted_label}参数。**\n\n8000-v2＋停车2°参考，保存的GPU轨迹1×回放。两组仅沿画面横向错开放置；实际运动保留。左腿如启用则为右腿参数镜像，尚未独立标定；无USB或实机控制，这20例诊断不代表完整验收。')
    @server.on_client_connect
    def connect(client):
        client.camera.position=(2.2, -2.2, 1.5)
        client.camera.look_at=(0., 0., .3)
        client.camera.up_direction=(0., 0., 1.)
    previous = None
    last = time.monotonic()
    old_center = None
    while True:
        now = time.monotonic()
        sample, branches = records[selector.value]
        if previous != selector.value:
            slider.max = float(min(t['qpos_time'][-1] for t in branches))
            slider.value = 0.
            previous = selector.value
            old_center = None
        elif play.value and server.get_clients():
            slider.value = (slider.value + min(now-last, .1)) % slider.max
        last = now
        pp, rr, qq, roots = [], [], [], []
        cells = []
        for side, trace in enumerate(branches):
            i = min(round(slider.value / .01), len(trace['qpos'])-1)
            data.qpos[:] = trace['qpos'][i]
            mujoco.mj_kinematics(model, data)
            positions = data.xpos.copy()
            positions[:, 1] += (-.65 if side == 0 else .65)
            pp.append(positions)
            rr.append(data.xmat.reshape(model.nbody,3,3).copy())
            qq.append(data.qpos.copy())
            roots.append(data.qpos[:3] + np.array([0., -.65 if side == 0 else .65, 0.]))
            j = min(i*5, len(trace['linear_body'])-1)
            cells.append([trace['linear_body'][j,0], trace['roll_pitch_deg'][j,1], data.qpos[2]])
        scene.update_from_arrays(np.array(pp), np.array(rr), qpos=np.array(qq), qvel=np.zeros((2,model.nv)), ctrl=np.zeros((2,model.nu)))
        center = np.mean(roots, axis=0)
        if follow.value and old_center is not None:
            delta = center - old_center
            for client in server.get_clients().values():
                client.camera.position = np.asarray(client.camera.position) + delta
                client.camera.look_at = np.asarray(client.camera.look_at) + delta
        old_center = center
        for side, label in enumerate(('原模型', fitted_label)):
            server.scene.add_label(f'/label{side}', ('🔵 ' if side==0 else '🟠 ') + label,
                position=tuple(roots[side]+[0,0,.4]), font_screen_scale=1.3)
        command = sample['case']['segments'][0]['command']
        for segment in sample['case']['segments']:
            if slider.value >= segment['start']:command = segment['command']
        status.content = '\n'.join([f'指令 vx/yaw/h：{command}', f'| 项目 | 原模型 | {fitted_label} |', '|---|---:|---:|',
            f'| 前向速度 m/s | {cells[0][0]:.3f} | {cells[1][0]:.3f} |',
            f'| 俯仰角 ° | {cells[0][1]:.2f} | {cells[1][1]:.2f} |',
            f'| 机身高度 m | {cells[0][2]:.3f} | {cells[1][2]:.3f} |'])
        time.sleep(.03)
