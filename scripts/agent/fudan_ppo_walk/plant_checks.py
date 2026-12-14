"""fudan_ppo_walk / plant checks. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def check_fitted_load_runtime():
    """GPU evidence for the explicitly enabled fitted load; no policy updates or behavior verdict."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from ct_mjlab.envs.chuanliantui.fitted_leg_load import parameters, parameter_record
    from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, section_dict
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config, from_sim2sim_config
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import snapshot


    def reference_load(q, bundle):
        # 独立按JSON展开保守负载，左右同时翻转角度和力矩，前后次序不换。
        p, b = bundle['candidate'], bundle['baseline']
        sign = np.array([-1., 1.])[:, None]
        delta = q * sign - np.array(b['reference_q_model_rad'][2:])
        u, w = np.array([-1., 1.]) / np.sqrt(2.), np.ones(2) / np.sqrt(2.)
        x, y = delta @ u, delta @ w
        force = -(np.array(b['bias_nm'][2:]) + delta @ np.array(b['stiffness_nm_rad'])[2:, 2:].T
                  + np.array(p['bias_delta_nm']))
        force -= (p['length_stiffness_delta_nm_rad'] * x
                  + p['length_quadratic_delta_nm_rad2'] * x * x)[..., None] * u
        force -= p['cross_stiffness_delta_nm_rad'] * (x[..., None] * w + y[..., None] * u)
        return force * sign


    def main():
        parser = argparse.ArgumentParser(check_fitted_load_runtime.__doc__)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(1)
        bundle = parameters()
        p = bundle['candidate']
        checks, evidence = {}, {}

        def verify(name, value):
            checks[name] = bool(value)
            assert checks[name], name

        verify('nominal_json', np.allclose(p['static_nm'], [.5, .5])
               and np.allclose(p['damping_nms_rad'], [.1436058254, .9722270164])
               and np.isclose(p['seal_damping_ns_m'], 2000.)
               and p['seal_static_n'] == 110. and p['seal_kinetic_n'] == 55.5
               and p['seal_velocity_scale_m_s'] == .0005
               and np.isclose(p['seal_bristle_stiffness_n_m'], 300000.))
        try:
            for randomized in (False, True):
                label = 'training' if randomized else 'nominal_gpu'
                task=FudanWalkCfg();task.sim=SimpleNamespace(**section_dict(task.sim));task.sim.fitted_leg_load=True
                wrapper = FudanEnv(20, seed=30001, randomized=randomized,
                                   disturbances=from_task_config() if randomized else from_sim2sim_config(),cfg=task)
                env, action = wrapper.env, wrapper.action
                load = action.leg_load
                try:
                    verify(label + '_active_profile', load is not None and load.record == parameter_record())
                    names = [[env.sim.mj_model.joint(int(env.sim.mj_model.dof_jntid[v])).name
                              for v in row] for row in load.vi.cpu().tolist()]
                    verify(label + '_motor_order', names == [['robot/lf0', 'robot/lf00'], ['robot/rf0', 'robot/rf00']])
                    verify(label + '_actual_friction', torch.allclose(env.sim.model.dof_frictionloss[:, load.vi],
                           torch.tensor(p['static_nm'], device=wrapper.device).expand(20, 2, 2)))
                    verify(label + '_actual_damping', torch.allclose(env.sim.model.dof_damping[:, load.vi],
                           torch.tensor(p['damping_nms_rad'], device=wrapper.device).expand(20, 2, 2)))
                    expected_damping = env.sim.get_default_field('dof_damping')[load.sv] + p['seal_damping_ns_m']
                    verify(label + '_slider_extra_damping', torch.allclose(env.sim.model.dof_damping[:, load.sv],
                           expected_damping.expand(20, 2)))
                    verify(label + '_initial_memory_zero', (load.force == 0).all() and load.pending.all())
                    # 直接跟踪实际施力和积分入口；不以配置开关代替运行证据。
                    calls = dict(apply=0, physics=0)
                    errors = dict(conservative_nm=0., memory_n=0., spring_n=0.)
                    non_target = torch.ones(env.sim.mj_model.nv, dtype=torch.bool, device=wrapper.device)
                    non_target[load.vi.flatten()] = False
                    non_target[load.sv] = False
                    original_apply, original_step = load.apply, env.sim.step

                    def observed_apply():
                        data = env.sim.data
                        q = data.qpos[:, load.qi].cpu().numpy().copy()
                        position = data.qpos[:, load.sq].cpu().numpy().copy()
                        velocity = data.qvel[:, load.sv].cpu().numpy().copy()
                        previous = load.previous.cpu().numpy().copy()
                        previous[load.pending.cpu().numpy()] = position[load.pending.cpu().numpy()]
                        before = data.qfrc_applied[:, non_target].clone()
                        cap = p['seal_kinetic_n'] + (p['seal_static_n'] - p['seal_kinetic_n']) * np.exp(
                            -(velocity / p['seal_velocity_scale_m_s']) ** 2)
                        delta = position - previous
                        target = np.sign(delta) * cap
                        expected_memory = target + (load.force.cpu().numpy() - target) * np.exp(
                            -p['seal_bristle_stiffness_n_m'] * abs(delta) / cap)
                        original_apply()
                        errors['conservative_nm'] = max(errors['conservative_nm'], float(np.max(abs(
                            data.qfrc_applied[:, load.vi].cpu().numpy() - reference_load(q, bundle)))))
                        errors['memory_n'] = max(errors['memory_n'], float(np.max(abs(
                            data.qfrc_applied[:, load.sv].cpu().numpy() - (p['seal_force_bias_n'] - expected_memory)))))
                        expected_spring = gas_spring_force(data.qpos[:, load.sq], data.qvel[:, load.sv], action._spring_force_bias)
                        errors['spring_n'] = max(errors['spring_n'], float((data.ctrl[:, action._spring_ids] - expected_spring).abs().max()))
                        assert torch.equal(before, data.qfrc_applied[:, non_target])
                        assert calls['apply'] == calls['physics']
                        calls['apply'] += 1

                    def observed_step(*a, **kw):
                        assert calls['apply'] == calls['physics'] + 1
                        result = original_step(*a, **kw)
                        calls['physics'] += 1
                        return result

                    load.apply, env.sim.step = observed_apply, observed_step
                    wrapper.reset()
                    for _ in range(30):
                        wrapper.step(torch.zeros(20, 6, device=wrapper.device), auto_reset=False, resample=False)
                    verify(label + '_one_load_per_physics_tick', calls == dict(apply=155, physics=155))
                    verify(label + '_actual_qfrc_matches_full_json', errors['conservative_nm'] < 2e-5 and errors['memory_n'] < .002)
                    verify(label + '_original_spring_still_present', errors['spring_n'] < .0001)
                    verify(label + '_memory_dynamically_nonzero', load.force.abs().max() > 1.)
                    verify(label + '_finite_gpu_state', torch.isfinite(env.sim.data.qpos).all()
                           and torch.isfinite(env.sim.data.qvel).all() and torch.isfinite(load.force).all())
                    load.apply, env.sim.step = original_apply, original_step
                    np.savez_compressed(args.output / (label + '-forces.npz'),
                        qpos=env.sim.data.qpos.cpu().numpy(), qvel=env.sim.data.qvel.cpu().numpy(),
                        qfrc_applied=env.sim.data.qfrc_applied.cpu().numpy(),
                        memory_force=load.force.cpu().numpy(), ctrl=env.sim.data.ctrl.cpu().numpy())
                    ids = torch.tensor([0, 3, 7], device=wrapper.device)
                    other = torch.tensor([i for i in range(20) if i not in [0, 3, 7]], device=wrapper.device)
                    saved = [v[other].clone() for v in (load.force, load.previous, load.pending,
                             env.sim.data.qpos, env.sim.data.qvel, env.sim.data.qfrc_applied)]
                    wrapper.reset_idx(ids)
                    verify(label + '_partial_reset_clears_memory', (load.force[ids] == 0).all() and load.pending[ids].all())
                    verify(label + '_partial_reset_clears_applied_force',
                           (env.sim.data.qfrc_applied[ids][:, load.vi] == 0).all()
                           and (env.sim.data.qfrc_applied[ids][:, load.sv] == 0).all())
                    verify(label + '_other_environments_unchanged', all(torch.equal(v[other], old) for v, old in zip(
                        (load.force, load.previous, load.pending, env.sim.data.qpos, env.sim.data.qvel,
                         env.sim.data.qfrc_applied), saved)))
                    original_apply()
                    verify(label + '_partial_reset_latches_pose_without_impulse', (load.force[ids] == 0).all())
                    wrapper.reset_idx(torch.arange(20, device=wrapper.device))
                    verify(label + '_all_reset_clears_memory', (load.force == 0).all() and load.pending.all())
                    original_apply()
                    verify(label + '_all_reset_latches_pose_without_impulse', (load.force == 0).all())
                    # 固定状态再次施力不得累加；零位移也不得制造记忆力。
                    force_before = env.sim.data.qfrc_applied.clone()
                    original_apply()
                    verify(label + '_no_force_accumulation', torch.equal(force_before, env.sim.data.qfrc_applied))
                    evidence[label] = dict(profile=load.record, motor_names=names, calls=calls, maximum_errors=errors,
                        dof_frictionloss=env.sim.model.dof_frictionloss[0, load.vi].cpu().tolist(),
                        dof_damping=env.sim.model.dof_damping[0, load.vi].cpu().tolist(),
                        slider_damping=env.sim.model.dof_damping[0, load.sv].cpu().tolist(),
                        randomization_events=list(env.cfg.events),
                        note='Fudan randomizes mass/contact/PD gains; joint friction/damping retain the fitted nominal values.')
                finally:
                    env.close()
            # 左右完全镜像输入须给相反力矩；非对称前后输入用于排除轴交换。
            q = np.array([[[-.71, .23], [.71, -.23]], [[-.55, .39], [.55, -.39]]])
            expected = reference_load(q, bundle)
            verify('mirror_direction_front_rear_not_swapped', np.allclose(expected[:, 0], -expected[:, 1])
                   and not np.allclose(expected[:, 0, 0], expected[:, 0, 1]))
            snapshot(args.output / 'snapshot')
            frozen = args.output / 'snapshot/source/resources/robots/chuanliantui_new_1/mjlab/fitted_leg_load.json'
            verify('snapshot_identity', hashlib.sha256(frozen.read_bytes()).hexdigest() == parameter_record()['sha256'])
        finally:
            result = dict(passed=bool(checks) and all(checks.values()) and 'snapshot_identity' in checks,
                          checks=checks, evidence=evidence, physical_leg_load=parameter_record(),
                          physics_backend='mujoco_warp_gpu', policy_training_updates=0,
                          scope='GPU actual-force/integration/reset/randomization/source checks; not motion acceptance')
            (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(result, indent=2), flush=True)

    main()


def check_mechanical_wheels():
    """Verify unit wheel torque, native mechanical fields and finite GPU integration."""
    from dataclasses import replace
    from unittest.mock import patch

    import numpy as np
    import torch

    from ct_mjlab.envs.chuanliantui.model import load_spec
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv,make_env_cfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import mechanical_spec,record

    p=argparse.ArgumentParser(check_mechanical_wheels.__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    old=load_spec().compile();new=mechanical_spec().compile();params=record('mechanical');checks={}
    def check(name,value):checks[name]=bool(value);assert checks[name],name
    w=np.array([new.joint(n).dofadr[0] for n in ('lfwheel','rfwheel')])
    actuators=np.array([new.actuator(n+'_motor').id for n in ('lfwheel','rfwheel')])
    for field in ('body_mass','body_inertia','body_ipos','jnt_axis','jnt_range','eq_data','actuator_ctrlrange','actuator_gear'):
        check('preserved_'+field,np.array_equal(getattr(old,field),getattr(new,field)))
    for field in ('armature','damping','frictionloss'):
        check('mechanical_'+field,np.allclose(getattr(new,'dof_'+field)[w],params[field],atol=1e-12,rtol=0))
        check('nonwheel_'+field,np.array_equal(np.delete(getattr(old,'dof_'+field),w,axis=0),np.delete(getattr(new,'dof_'+field),w,axis=0)))
    check('unit_native_gain',np.all(new.actuator_gainprm[actuators,0]==1.))
    cfg=FudanWalkCfg();cfg.sim.wheel_motor_gain=.45
    try:make_env_cfg(task_cfg=cfg)
    except ValueError:check('reject_output045',True)
    else:check('reject_output045',False)
    with patch.object(FudanWalkCfg.control,'leg_stiffness',60.),patch.object(FudanWalkCfg.control,'wheel_stiffness',.045):
        cfg=FudanWalkCfg()
        clean=replace(from_task_config(cfg),action_delay=False,sensor_delay=False,pushes=False,external_force_range=(0.,0.),external_torque_range=(0.,0.))
        env=FudanEnv(20,seed=30001,randomized=False,disturbances=clean,cfg=cfg)
    try:
        action=env.action;sim=env.env.sim;ids=action._wheel_action_ids;dofs=action._motor_v_adr[ids]
        acts=[sim.mj_model.actuator('robot/'+n+'_motor').id for n in ('lfwheel','rfwheel')]
        check('no_speed_curve',not action._wheel_speed_shaping)
        check('no_output_layer',not action.wheel_motor.enabled and action.wheel_motor.gain.eq(1).all())
        error=0.;forces=[]
        for speed in (-100.,-10.,0.,10.,100.):
            for requested in (-2.,0.,2.):
                sim.data.qvel[:,dofs]=speed
                raw=torch.zeros(20,6,device=env.device);raw[:,ids]=(speed+requested/.045)/10.
                action.process_actions(raw);action.apply_actions();env.env.scene.write_data_to_sim();sim.forward()
                control=sim.data.ctrl[:,acts];force=sim.data.actuator_force[:,acts]
                error=max(error,float(abs(control-requested).max()),float(abs(force-requested).max()))
                forces.append(dict(speed_rad_s=speed,requested_nm=requested,actual_nm=force[0].cpu().tolist()))
        check('unit_force_all_speeds_signs',error<1e-5)
        env.reset();action.reset(torch.tensor([0,3,7],device=env.device))
        check('mechanics_survive_reset',torch.allclose(sim.model.dof_armature[:,dofs],torch.tensor(params['armature'],device=env.device).expand_as(sim.model.dof_armature[:,dofs]),atol=1e-8,rtol=0))
        for _ in range(100):
            env.step(torch.zeros(20,6,device=env.device),auto_reset=True,resample=False)
            assert torch.isfinite(sim.data.qpos).all() and torch.isfinite(sim.data.qvel).all()
        check('finite_500_GPU_steps',True)
        result=dict(passed=all(checks.values()),checks=checks,parameters=params,force_probes=forces,max_force_error_nm=error,
            num_envs=20,explicit_forward_force_probes=15,explicit_physics_steps=500,policy_forwards=0,optimizer_updates=0,
            scope='Control/physics integration only; behavior scored separately')
        (a.output/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    finally:env.close()


def check_shared_base():
    """Exercise the three default Fudan plants and the real-handoff variant on Warp CUDA."""

    from unittest.mock import patch

    import numpy as np
    import torch

    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, timing_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import FITTED_G1_SYMMETRIC, record
    from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS, _SIDES


    def fixture(env):
        """Hold the clipped drive requests and inspect actual actuator force without stepping the fixture."""
        action, sim = env.action, env.env.sim
        motor = action.wheel_motor
        wheels = action._wheel_action_ids
        dofs = action._motor_v_adr[wheels]
        motors = [sim.mj_model.actuator(f'robot/{ACTUATED_JOINTS[i]}_motor').id for i in (2, 5)]
        knee, no_load = motor.rolloff
        middle = (knee + no_load) / 2
        rates = torch.tensor([0., middle, no_load + 2., -middle], device=env.device)
        requests = torch.tensor([[0., 0.], [3.9, -3.9], [-3.9, 3.9], [1.9, -1.9], [0., 0.],
                                 [0., 0.], [-3.9, 3.9], [0., 0.], [0., 0.], [0., 0.]], device=env.device)
        fraction = ((no_load - rates.abs()) / (no_load - knee)).clamp(0, 1)[:, None]
        # Compute the delayed requests independently at t = tick−2.7132669 ms on this 1 ms grid.
        delay = response_record(env.cfg)['delay_ms']
        grid = np.arange(-4, len(requests))
        tape = np.vstack((np.zeros((4, 2)), requests.cpu().numpy()))
        delayed = np.column_stack([np.interp(np.arange(len(requests)) - delay, grid, tape[:, side]) for side in (0, 1)])
        motor.reset(slice(None))
        maximum = 0.
        for i, request in enumerate(requests):
            sim.data.qvel[:4, dofs] = rates[:, None]
            action._pd_tick = 1
            action._torques[:, wheels] = request  # Hold an already limited request; normal stepping checks the PD path separately.
            action.apply_actions()
            env.env.scene.write_data_to_sim()
            sim.forward()
            base = torch.as_tensor(delayed[i], device=env.device, dtype=request.dtype).expand(4, 2)
            expected = base * torch.where(base * rates[:, None] > 0., fraction, 1.)
            actual = sim.data.actuator_force[:4, motors]
            torch.testing.assert_close(motor.last_delayed[:4], base, rtol=0., atol=3e-6)
            torch.testing.assert_close(actual, expected, rtol=0., atol=3e-6)
            maximum = max(maximum, float((actual - expected).abs().max()))
        return maximum


    def spring_fixture(env):
        action, sim = env.action, env.env.sim
        assert action._spring_force_bias.eq(0.).all() and action.spring_damping.eq(50.).all()
        position = torch.tensor([0., -.01, -.12, .02], device=env.device)
        velocity = torch.tensor([0., .20, -.40, .25], device=env.device)
        sim.data.qpos[:4, action._spring_q_adr] = position[:, None]
        sim.data.qvel[:4, action._spring_v_adr] = velocity[:, None]
        action._pd_tick = 1
        action.apply_actions()
        env.env.scene.write_data_to_sim()
        sim.forward()
        expected = (1666.666666666667 * (.01 - position).clamp(min=0.)).clamp(max=150.)
        expected = (expected - 50. * velocity).clamp(0., 150.)[:, None].expand(4, 2)
        actual = sim.data.actuator_force[:4, action._spring_ids]
        torch.testing.assert_close(actual, expected, rtol=0., atol=1e-5)
        return float((actual - expected).abs().max())


    @torch.inference_mode()
    def check(name, task, cfg, count, steps):
        env, _ = task_registry.make_env(task, env_cfg=cfg, num_envs=count, seed=30001, device='cuda:0')
        try:
            task_cfg, action, sim = env.cfg, env.action, env.env.sim
            timing = timing_record(task_cfg)
            assert timing == dict(physics_dt=.001, pd_dt=.005, policy_dt=.01)
            assert (env.env.physics_dt, action.cfg.pd_decimation, env.dt) == (.001, 5, .01)
            hip_pd = [action.cfg.leg_stiffness, action.cfg.leg_damping]
            wheel_pd = [action.cfg.wheel_stiffness, action.cfg.wheel_damping]
            assert hip_pd == [20., 1.] and wheel_pd == [.1, 0.]
            delays = env.disturbance_config
            assert delays.action_delay and delays.action_delay_ms == (5., 15.)
            assert delays.sensor_delay and delays.sensor_delay_ms == (0., 5.)
            assert ((action.disturbances.action_steps >= 5) & (action.disturbances.action_steps <= 15)).all()
            assert ((action.disturbances.sensor_steps >= 0) & (action.disturbances.sensor_steps <= 5)).all()
            wheel = record(FITTED_G1_SYMMETRIC)
            assert env.wheel_physics_profile == wheel and not action._wheel_speed_shaping
            for field, expected in (('armature', .003980075), ('damping', .001580271), ('frictionloss', .101290986)):
                np.testing.assert_allclose(wheel[field], [expected, expected], rtol=0., atol=1e-9)
            np.testing.assert_allclose(wheel['positive_power_rolloff_rad_s'], (55.768, 63.787), rtol=0., atol=.0005)
            assert not getattr(action, 'legacy_wheel_overlay', False)
            motor = action.wheel_motor
            assert motor.rolloff == wheel['positive_power_rolloff_rad_s'] and motor.enabled
            assert (motor.delay_steps == 2).all() and (motor.delay_fraction - .7132669228886384).abs().max() < 1e-6
            assert motor.gain.eq(1.).all()
            wheel_dofs = action._motor_v_adr[action._wheel_action_ids]
            hip_dofs = action._motor_v_adr[action._leg_action_ids]
            for field, k in (('dof_armature','armature'),('dof_damping','damping'),('dof_frictionloss','frictionloss')):
                actual = getattr(sim.model, field)
                torch.testing.assert_close(actual[:, wheel_dofs], actual.new_tensor(wheel[k]).expand_as(actual[:, wheel_dofs]))
                expected = .03159 if k == 'armature' else 0.
                torch.testing.assert_close(actual[:, hip_dofs], torch.full_like(actual[:, hip_dofs], expected))
            torch.testing.assert_close(action._effort_limits, action._effort_limits.new_tensor([40., 40., 3.9, 40., 40., 3.9]))

            pairs = [(a,b) for _,_,_,_,leg_pairs,_ in _SIDES for a,b in leg_pairs]
            pairs += [(f'{side}_spring_tip', f'{side}_gas_spring_lower') for side in ('left','right')]
            ids = torch.tensor([[sim.mj_model.site('robot/'+n).id for n in pair] for pair in pairs], device=env.device)
            env.reset()
            peak_gap = 0.
            actions = torch.zeros((count, 6), device=env.device)
            for i in range(steps):
                actions[:, action._wheel_action_ids] = actions.new_tensor([.06, -.06]) * (1 if (i//4)%2 == 0 else -1)
                obs, critic, reward, *_ = env.step(actions)
                for x in (obs, critic, reward, sim.data.qpos, sim.data.qvel):
                    assert torch.isfinite(x).all(), name
                assert not sim.wp_data.overflow.numpy().any(), name
                sites = sim.data.site_xpos[:, ids]
                peak_gap = max(peak_gap, float((sites[:, :, 0] - sites[:, :, 1]).norm(dim=-1).max()))
            assert peak_gap < .0005, (name, peak_gap)
            maximum = fixture(env)
            spring_error = spring_fixture(env)
            return dict(timing_s=timing, hip_PD=hip_pd, wheel_PD=wheel_pd, disturbances=delays.record(),
                        wheel=wheel, response=response_record(task_cfg), world_steps=count * steps * 10,
                        peak_closed_chain_gap_mm=peak_gap * 1000, actuator_error_nm=maximum,
                        spring_actuator_error_n=spring_error, capacity_overflows=0)
        finally:
            env.close()


    def main():
        parser = argparse.ArgumentParser(check_shared_base.__doc__)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--num-envs', type=int, default=20)
        parser.add_argument('--steps', type=int, default=24)
        args = parser.parse_args()
        if args.num_envs < 4 or args.steps < 1:
            parser.error('Use at least four worlds and one policy step')
        args.output.mkdir(parents=True, exist_ok=False)
        rows = {}
        with patch('torch.optim.Adam.step', side_effect=AssertionError('Validation cannot train')):
            for task in ('fudan_ppo_walk', 'fudan_ppo_step', 'fudan_ppo_jump', 'jump_real_handoff'):
                task_name = 'fudan_ppo_jump' if task == 'jump_real_handoff' else task
                if task == 'fudan_ppo_walk':
                    cfg = FudanWalkCfg()  # Compare the historical A0 evaluation plant.
                else:
                    cfg = jump_config(real_handoff=True) if task == 'jump_real_handoff' else task_registry.get_cfgs(task, play=True)[0]
                rows[task] = check(task, task_name, cfg, args.num_envs, args.steps)
        reference = rows['fudan_ppo_walk']
        for row in rows.values():
            for key in ('timing_s','hip_PD','wheel_PD','wheel','response'):
                assert row[key] == reference[key], key
            for key in ('action_delay', 'action_delay_ms', 'sensor_delay', 'sensor_delay_ms'):
                assert row['disturbances'][key] == reference['disturbances'][key], key
        result = dict(passed=True, backend='MuJoCo Warp CUDA', optimizer_updates=0, tasks=rows)
        (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))

    main()


def check_sim2sim_delays():
    """Check simulation-only delay selection and actual PD/sensor paths without physics."""
    from contextlib import ExitStack
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config,from_sim2sim_config,from_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import make_env_cfg,sample_substep
    from ct_mjlab.fudan_ppo_walk.contract import RESET_V2_CONTRACT
    from ct_mjlab.fudan_ppo_walk.selected_policy import selection_record,policy_inputs
    from .check_disturbances import control_fixture
    from . import evaluate

    parser=argparse.ArgumentParser(check_sim2sim_delays.__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    torch.set_num_threads(1);checks=[]
    def verify(name,condition):
        assert condition,name
        checks.append(name)
    def forbidden(*a,**kw):raise AssertionError('No real physics, network forward or optimizer updates')
    with ExitStack() as stack,tempfile.TemporaryDirectory() as directory:
        for name in ('mujoco.mj_step','mujoco.mj_step1','mujoco.mj_step2','mjlab.envs.ManagerBasedRlEnv.step','torch.nn.Linear.forward','torch.optim.Adam.step','torch.cuda._lazy_init'):
            stack.enter_context(patch(name,side_effect=forbidden))
        cfg=from_sim2sim_config();training=from_task_config()
        verify('sim2sim_action10ms_sensor4ms',cfg.action_delay and cfg.sensor_delay and cfg.action_delay_ms==(10.,10.) and cfg.sensor_delay_ms==(4.,4.))
        verify('training_action6to14ms_sensor2ms',training.action_delay and training.sensor_delay and training.action_delay_ms==(6.,14.) and training.sensor_delay_ms==(2.,2.))
        training_state=control_fixture(training).action.disturbances
        verify('training_runtime_action3to7_sensor1_ticks',training_state.action_steps.ge(3).all() and training_state.action_steps.le(7).all() and training_state.sensor_steps.eq(1).all())
        verify('small_pushes_enabled_in_shared_config',cfg.pushes and training.pushes and cfg.max_push_vel==training.max_push_vel==.3 and cfg.push_interval_s==training.push_interval_s==7.)
        verify('legacy_checkpoint_conditions_not_reinterpreted',not from_record().action_delay and not from_record().sensor_delay)
        for action,sensor in ((False,False),(True,False),(False,True),(True,True)):
            task=FudanWalkCfg()
            with patch.object(task.sim2sim,'randomize_action_delay',action),patch.object(task.sim2sim,'randomize_sensor_delay',sensor):
                sim=from_sim2sim_config(task)
                verify(f'independent_switches_{action}_{sensor}',sim.action_delay==action and sim.sensor_delay==sensor)
                verify(f'training_unchanged_{action}_{sensor}',from_task_config(task)==training)
        task=FudanWalkCfg()
        with patch.object(task.domain_rand,'delay_ms_range',[6.,6.]):
            verify('sim2sim_does_not_inherit_training_delay',from_sim2sim_config(task)==cfg)
        verify('physical_config_consumes_explicit_sim2sim_delays',make_env_cfg(disturbances=cfg).actions['pd'].disturbances==cfg)
        verify('training_physical_config_uses_training_only',make_env_cfg().actions['pd'].disturbances==training)
        env=control_fixture(cfg);state=env.action.disturbances
        verify('runtime_action5_sensor2_ticks',state.action_steps.eq(5).all() and state.sensor_steps.eq(2).all())
        env.action.process_actions(torch.full((3,6),.1));torques=[]
        for tick in range(8):
            env.action.apply_actions();torques.append(env.action.torques[:,0].clone())
        observed=torch.stack(torques)
        expected=torch.tensor([0.,0.,0.,0.,0.,3.,3.,3.])[:,None].expand(-1,3)
        verify('new_action_reaches_PD_after_five2ms_ticks',torch.allclose(observed,expected,atol=1e-4))
        for tick in range(1,6):
            theta=torch.tensor(tick*.01)
            env.env.sim.data.qpos[:,3:7]=torch.tensor([torch.cos(theta/2),0.,torch.sin(theta/2),0.])
            env.env.sim.data.qvel[:,3]=tick*4.
            sample_substep(env.env)
        env._update_state();env.commands[:]=torch.tensor([.7,.2,.26]);env.action._raw_actions.fill_(.3)
        obs,critic=env.observations();clean=env.frame()
        verify('gyro_delivered_from_two_ticks_ago',obs[:,0].eq(3.).all())
        verify('gravity_delivered_from_two_ticks_ago',torch.allclose(obs[:,3],torch.full((3,),torch.sin(torch.tensor(.03))),atol=1e-7))
        verify('commands_and_previous_action_are_current',torch.equal(obs[:,6:9],clean[:,6:9]) and torch.equal(obs[:,19:],clean[:,19:]))
        verify('critic_keeps_current_state',torch.equal(critic[:,3:28],clean))
        biased,_=policy_inputs(obs,obs.repeat(1,5),3.,torch.zeros(3),torch.full((3,),2*torch.pi/180.))
        verify('pitch2_reference_rotates_delivered_gravity',torch.allclose(biased[:,3],torch.full((3,),torch.sin(torch.tensor(.03-2*torch.pi/180.))),atol=1e-7))
        other=state.sensors[:,[0,2]].clone();env.action.reset(torch.tensor([1]))
        verify('reset_keeps_other_sensor_queues',torch.equal(other,state.sensors[:,[0,2]]))
        verify('reset_fills_fresh_sensor_values',torch.equal(state.sensors[:,1],env.action.sensor_frame()[1].expand(len(state.sensors),-1)))
        verify('reset_keeps_fixed_delays',state.action_steps.eq(5).all() and state.sensor_steps.eq(2).all())
        selected=selection_record();verify('selected8000_pitch2_integral_off',selected['parking_pitch_deg']==2 and not selected['integral_enabled'])
        class BeforePhysics(Exception):pass
        for selected_recipe in (None,selected):
            output=Path(directory)/('selected' if selected_recipe else 'explicit');received=[]
            def factory(*a,**kw):
                received.append(kw['disturbances']);raise BeforePhysics()
            arguments=SimpleNamespace(checkpoint=Path(selected['checkpoint']),selection=selected_recipe,diagnostic=True,
                diagnostic_height=None,output=output,batch_size=512,deadline=float('inf'))
            metadata=dict(reset_contract=RESET_V2_CONTRACT,disturbances=training.record())
            with patch.object(evaluate,'load_policy',return_value=(None,metadata)),patch('ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk.FudanEnv',side_effect=factory):
                try:evaluate.gpu(arguments)
                except BeforePhysics:pass
            mode='selected' if selected_recipe else 'explicit'
            protocol=json.loads((output/'protocol.json').read_text())
            verify(mode+'_GPU_entry_uses_sim2sim_delays',received==[cfg])
            verify(mode+'_records_actual_and_training_separately',protocol['disturbances']==cfg.record() and protocol['training_disturbances']==training.record())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result=dict(passed=True,count=len(checks),checks=checks,sim2sim=cfg.record(),training=training.record(),
        physics_steps=0,model_forwards=0,optimizer_updates=0,scope='Real PD/sensor methods on synthetic states and GPU entry before physical construction; not behavior validation')
    with args.output.open('x') as output:output.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))


def check_spring_curve():
    """Check the selected spring curve on real training/playback paths; no integration."""
    from contextlib import ExitStack
    import sys
    from unittest.mock import patch

    import mujoco
    import numpy as np
    import torch

    from ct_mjlab.envs.chuanliantui import gas_spring as spring
    from ct_mjlab.envs.chuanliantui.model import apply_gas_spring_forces, gas_spring_actuator_ids
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import make_env_cfg, PhysicalAction
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config, from_sim2sim_config
    from .check_disturbances import control_fixture

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import mj_sim2sim_huananhu_multimode as native

    parser = argparse.ArgumentParser(check_spring_curve.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checks = []

    def verify(name, condition):
        assert bool(condition), name
        checks.append(name)

    def forbidden(*args, **kwargs):
        raise AssertionError('Integration, network forward and optimizer updates are forbidden')

    # 包含伸长/压缩速度和两次夹紧，不能仅凭静止弹性值判定阻尼保持。
    positions = np.array([.010, 0., -.080, 0., 0., .100, -.100, -.080, .010])
    velocities = np.array([0., 0., 0., .1, -.1, 0., 0., -.1, .1])
    expected = np.array([0., 150/9, 150., 150/9-5, 150/9+5, 0., 150., 150., 0.])
    with ExitStack() as stack:
        for name in ('mujoco.mj_step', 'mujoco.mj_step1', 'mujoco.mj_step2',
                     'mjlab.envs.ManagerBasedRlEnv.step', 'torch.nn.Linear.forward',
                     'torch.optim.Adam.step'):
            stack.enter_context(patch(name, side_effect=forbidden))
        verify('parameters_90mm_10mm_150N_damping50',
               spring.SPRING_REFERENCE_STROKE == .090 and spring.SPRING_INITIAL_COMPRESSION == .010
               and spring.SPRING_FORCE_MIN == 0. and spring.SPRING_FORCE_LIMIT == 150.
               and spring.SPRING_DAMPING == 50. and native.SPRING_DAMPING == 50.)
        verify('numpy_training_curve_and_damping', np.allclose(spring.gas_spring_force(positions, velocities), expected))
        verify('native_playback_curve_and_damping', np.allclose(native.gas_spring_force(positions, velocities), expected))
        for device in ('cpu', 'cuda:0'):
            force = spring.gas_spring_force(torch.tensor(positions, device=device),
                                           torch.tensor(velocities, device=device))
            verify(f'torch_{device}_matches_independent_values', np.allclose(force.cpu().numpy(), expected))
        for play in (False, True):
            cfg = make_env_cfg(play=play).actions['pd']
            verify(f'actual_config_play_{play}_uses_physical_action', cfg.class_type is PhysicalAction)
            verify(f'actual_config_play_{play}_has_zero_spring_bias', cfg.spring_force_bias_range == (0., 0.))
        for label, disturbances in (('training', from_task_config()), ('sim2sim', from_sim2sim_config())):
            env = control_fixture(disturbances)
            action = env.action
            action._spring_force_bias.zero_()  # 名义对照按实际任务配置关闭弹簧偏置。
            verify(f'{label}_actual_action_keeps_damping50', action.spring_damping.eq(50.).all())
            action.process_actions(torch.zeros(3, 6))
            for offset in range(0, len(positions), 3):
                q = torch.tensor(positions[offset:offset+3], dtype=torch.float32)[:, None].expand(-1, 2)
                v = torch.tensor(velocities[offset:offset+3], dtype=torch.float32)[:, None].expand(-1, 2)
                env.env.sim.data.qpos[:, action._spring_q_adr] = q
                env.env.sim.data.qvel[:, action._spring_v_adr] = v
                action.apply_actions()
                applied = env.env.sim.data.ctrl[:, action._spring_ids].cpu().numpy()
                verify(f'{label}_actual_actuator_write_cases_{offset}',
                       np.allclose(applied, expected[offset:offset+3, None], atol=2e-5))
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'))
        data = mujoco.MjData(model)
        actuators = gas_spring_actuator_ids(model)
        joints = model.actuator_trnid[actuators, 0]
        for index, (q, v, target) in enumerate(zip(positions, velocities, expected)):
            data.qpos[model.jnt_qposadr[joints]] = q
            data.qvel[model.jnt_dofadr[joints]] = v
            force = apply_gas_spring_forces(model, data)
            verify(f'native_shared_actuator_write_case_{index}',
                   np.allclose(force, target) and np.allclose(data.ctrl[actuators], target))
    sources = [Path(spring.__file__), Path(native.__file__),
               ROOT / 'mjlab_training/src/ct_mjlab/envs/chuanliantui/huananhu_action.py',
               ROOT / 'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py',
               ROOT / 'mjlab_training/src/ct_mjlab/envs/chuanliantui/model.py']
    report = dict(passed=True, count=len(checks), checks=checks, stroke_mm=90.,
                  zero_pose_compression_mm=10., elastic_force_range_n=[0., 150.], damping_ns_m=50.,
                  physics_steps=0, network_forwards=0, optimizer_updates=0,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  scope='Real action/actuator methods on synthetic states plus NumPy/Torch CPU/CUDA; not behavior acceptance')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=2))


def check_wheel_response_range():
    """GPU writeback, step response and partial reset checks for episode wheel tau."""
    import math

    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record,configure_response

    p=argparse.ArgumentParser(check_wheel_response_range.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    cfg=FudanWalkCfg();cfg.control.leg_stiffness=60.;cfg.sim.wheel_motor_time_constant_range_ms=[25.,35.]
    cfg.sim.wheel_model='mechanical';cfg.sim.dt=.002
    cfg.control.decimation=5;cfg.control.pd_decimation=1
    record=response_record(cfg);restored=FudanWalkCfg();configure_response(restored,record)
    assert response_record(restored)==record
    configure_response(restored,None);assert restored.sim.wheel_motor_time_constant_range_ms is None
    env=FudanEnv(20,seed=30001,randomized=False,disturbances=DisturbanceConfig(),cfg=cfg)
    checks={}
    def check(name,value):checks[name]=bool(value);assert checks[name],name
    try:
        a=env.action;sim=env.env.sim;motor=a.wheel_motor;wheel=a._wheel_action_ids;legs=a._leg_action_ids
        acts=[sim.mj_model.actuator('robot/'+n+'_motor').id for n in ('lf0','lf00','lfwheel','rf0','rf00','rfwheel')]
        tau=motor.tau_s.clone();check('initial_tau_range',((tau>=.025)&(tau<=.035)).all())
        check('unit_gain_no_curve',motor.gain.eq(1).all() and not a._wheel_speed_shaping)
        sim.data.qvel.zero_();raw=torch.zeros(20,6,device=env.device);raw[:,wheel]=1.
        error=0.;leg_error=0.
        for tick in range(1,151):
            a.process_actions(raw);a.apply_actions();env.env.scene.write_data_to_sim();sim.forward()
            expected=1.-torch.exp(-tick*.002/tau)
            error=max(error,float(abs(sim.data.actuator_force[:,acts][:,wheel]-expected[:,None]).max()))
            leg_error=max(leg_error,float(abs(sim.data.ctrl[:,acts][:,legs]-a._torques[:,legs]).max()))
        check('independent_step_formula',error<2e-6)
        check('leg_writeback_unchanged',leg_error==0.)
        check('tau_fixed_during_episode',torch.equal(tau,motor.tau_s))
        keep=motor.state.clone();ids=torch.tensor([0,3,7],device=env.device);other=torch.tensor([i for i in range(20) if i not in (0,3,7)],device=env.device)
        a.reset(ids)
        check('reset_only_selected_tau',torch.equal(tau[other],motor.tau_s[other]) and not torch.equal(tau[ids],motor.tau_s[ids]))
        check('reset_only_selected_state',motor.state[ids].eq(0).all() and torch.equal(keep[other],motor.state[other]))
        check('resampled_bounds',((motor.tau_s>=.025)&(motor.tau_s<=.035)).all())
        for options in (dict(gain=.45),dict(torque_limit_nm=1.)):
            try:motor.configure(**options)
            except ValueError:pass
            else:raise AssertionError('Mechanical restriction removed: '+str(options))
        # 固定0ms必须精确旁路；固定30ms的阶跃无需纯延迟即可立即产生小力矩。
        motor.configure();check('old_zero_response_bypass',not motor.enabled)
        motor.configure(time_constant_ms=30.);result=motor.apply(torch.ones(20,2,device=env.device),torch.zeros(20,2,device=env.device))
        check('fixed_tau_first_tick',torch.allclose(result,torch.full_like(result,1-math.exp(-.002/.03)),atol=1e-7))
        check('metadata_roundtrip_and_legacy',response_record(restored)['time_constant_range_ms'] is None)
        report=dict(passed=True,checks=checks,step_response_max_error_Nm=error,leg_writeback_error_Nm=leg_error,
            wheel_response=record,num_envs=20,physics_steps=0,policy_forwards=0,optimizer_updates=0,
            scope='GPU production control/actuator forward writes and reset behavior, not integrated motion acceptance')
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:env.close()
