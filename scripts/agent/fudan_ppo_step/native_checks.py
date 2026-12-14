"""fudan_ppo_step / native checks. Run with python -m scripts.agent fudan_ppo_step <action>."""
import argparse
import hashlib
import json
import time
from pathlib import Path


def check_arena_replay():
    """Offline check of heading and delivered commands in a finite original-arena replay."""
    import numpy as np

    p=argparse.ArgumentParser(check_arena_replay.__doc__)
    p.add_argument('--recording',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    meta=json.loads((a.recording/'report.json').read_text())
    report=dict(passed=False,physics_steps=0,optimizer_updates=0,
                scope='Recorded heading/command delivery/finite states only; not climbing or GPU acceptance')
    try:
        assert meta['physics_engine']=='native_mujoco_cpu' and meta['error'] is None
        expected_geoms = {'clear_centre_flat_fenced': 33747, 'clear_centre_flat': 33743,
                          'clear_centre': 33752, 'no_power_rune': 44840}.get(meta.get('arena_variant'), 57187)
        assert meta['ngeom'] == expected_geoms
        schedule=meta['command_sequence'];assert schedule
        with np.load(a.recording/'trace.npz',allow_pickle=False) as data:
            state,qpos=data['state'],data['qpos']
            assert len(state)==len(qpos)==meta['policy_steps']==schedule[-1][0]
            assert np.isfinite(state).all() and np.isfinite(qpos).all()
            assert np.allclose(np.diff(state[:,0]),meta['timing']['policy_dt'],atol=1e-9,rtol=0)
            begin=0
            for end,command in schedule:
                assert np.allclose(state[begin:end,1:4],command,atol=1e-7,rtol=0)
                begin=end
            q=qpos[0,3:7]
            yaw=np.degrees(np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2)))
            error=(yaw-meta['spawn_yaw_deg']+180)%360-180
            assert abs(error)<1.
        report.update(passed=True,first_frame_yaw_deg=float(yaw),heading_error_deg=float(error),
            command_segments=len(schedule),recorded_policy_steps=meta['policy_steps'],
            checkpoint_sha256=meta['checkpoint_sha256'],
            trace_sha256=hashlib.sha256((a.recording/'trace.npz').read_bytes()).hexdigest())
    except BaseException as exc:
        report['error']=repr(exc);raise
    finally:
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))


def check_native_commands():
    """Check native CLI velocity commands and model-specific control ranges; no training."""
    import os
    import subprocess

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(check_native_commands.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [('walk_forward', ['--command', '3', '0', '.26'], (3., 0., .26), (3., 2.), 6838),
             ('walk_backward', ['--command', '-3', '0', '.26'], (-3., 0., .26), (3., 2.), 6838),
             ('walk_high_yaw', ['--command', '3', '10', '.26'], (0., 10., .26), (3., 2.), 6838),
             ('walk_spin', ['--spin'], (0., 10., .26), (3., 2.), 6838),
             ('step_defaults', ['--step-mode'], (0., 0., .35), (1., .5), 3200),
             ('step_upper', ['--step-mode', '--command', '2.5', '2', '.35'], (2.5, 2., .35), (1., .5), 3200)]
    results = []
    for name, flags, expected, keyboard, iteration in cases:
        folder = args.output / name
        command = [str(ROOT / 'scripts/rmuc2027.sh'), '--terrain', 'steps', '--viewer', 'none',
                   '--seconds', '.1', '--output', str(folder), *flags]
        with (args.output / (name + '.log')).open('x') as stream:
            subprocess.run(command, cwd=ROOT, env=dict(os.environ), stdout=stream,
                           stderr=subprocess.STDOUT, check=True, timeout=60)
        startup = json.loads((folder / 'startup.json').read_text())
        report = json.loads((folder / 'report.json').read_text())
        assert (startup['keyboard_speed'], startup['keyboard_yaw']) == keyboard
        assert startup['iterations'] == iteration and report['error'] is None
        with np.load(folder / 'trace.npz') as trace:
            assert len(trace['state']) == 10 and np.isfinite(trace['state']).all()
            np.testing.assert_allclose(trace['state'][:, 1:4], np.tile(expected, (10, 1)), atol=1e-7)
        results.append(dict(case=name, iterations=iteration, command=expected, keyboard=keyboard,
                            actual_command_verified=True, policy_steps=10, finite=True))
    bad = subprocess.run([str(ROOT / 'scripts/rmuc2027.sh'), '--terrain', 'steps', '--step-mode',
        '--spin', '--viewer', 'none', '--seconds', '.1'], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert bad.returncode != 0 and '--spin requires' in bad.stderr
    (args.output / 'step-spin-rejected.log').write_text(bad.stdout + bad.stderr)
    result = dict(passed=True, cases=results, step_spin_rejected=True, optimizer_updates=0,
        formal_acceptance=False, scope='Requested command routing and finite native CLI checks; not achieved-speed or stair acceptance')
    (args.output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(passed=True, cases=len(results), optimizer_updates=0)))


def check_native_policy_switch():
    """Verify manual walk/step handoff and bounded native playback; no training."""

    import mujoco
    import numpy as np
    import torch

    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from sim2sim.rmuc2027_arena import ArenaPlayback, REGIONAL_CHECKPOINT as WALK_CHECKPOINT
    from sim2sim.step_playground import CHECKPOINT, ManualStepPolicies, build_model, layout


    def snapshot(env):
        kind = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(env.model, kind))
        mujoco.mj_getState(env.model, env.data, state, kind)
        values = dict(integration=state, history=env.history.copy(), action=env.last_action.copy(),
            sampled_velocity=env.velocity.copy(), torque=env.torque.copy(), last_sample_q=env.last_sample_q.copy(),
            xy_command=env.command[:2].copy(), pd_tick=env.pd_tick, steps=env.steps,
            data_id=id(env.data), model_id=id(env.model),
            action_head=env.delays.action_head, sensor_head=env.delays.sensor_head)
        for key, value in vars(env.delays).items():
            if isinstance(value, torch.Tensor):
                values['delay_' + key] = value.cpu().numpy().copy()
        return values


    def main():
        parser = argparse.ArgumentParser(check_native_policy_switch.__doc__)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--walk-checkpoint', type=Path, default=WALK_CHECKPOINT)
        parser.add_argument('--step-checkpoint', type=Path, default=CHECKPOINT)
        parser.add_argument('--parking-checkpoint', type=Path)
        parser.add_argument('--expect-step-speed', type=float, default=1.)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(1)
        step_policy, saved = load_policy(args.step_checkpoint)
        switch = ManualStepPolicies(args.walk_checkpoint, args.step_checkpoint, step_policy, saved,
                                    parking_checkpoint=args.parking_checkpoint)
        assert switch.mode == 'walk' and not switch.metadata['walk']['partial_update']
        assert switch.checkpoints['walk']['checkpoint'] == str(args.walk_checkpoint.resolve())
        assert switch.checkpoints['step']['checkpoint'] == str(args.step_checkpoint.resolve())
        assert switch.keyboard_commands == (3., 2.)
        model = build_model(saved)
        env = ArenaPlayback(model, saved)
        spot = layout(saved)[0]
        env.command[:] = (0., 0., .28)
        env.reset((*spot['spawn'], 0.), yaw=0.)
        digests = {role: {key: value.clone() for key, value in policy.state_dict().items()}
                   for role, policy in switch.policies.items()}
        checks, rows, modes, maximum_torque = [], [], [], np.zeros(6)

        def select(mode):
            before = snapshot(env)
            changed = switch.select(mode, env)
            after = snapshot(env)
            for key in before:
                np.testing.assert_array_equal(before[key], after[key], err_msg=key)
            if changed:
                expected = .35 if mode == 'step' else .28
                assert abs(float(env.command[2]) - expected) < 1e-7
            keyboard = (args.expect_step_speed, 0. if args.parking_checkpoint else .5) if mode == 'step' else (3., 2.)
            assert switch.keyboard_commands == keyboard
            checks.append(dict(mode=mode, changed=changed, physical_fifo_history_exact=True, keyboard=keyboard))

        with torch.inference_mode():
            for tick in range(600):
                if tick == 100:
                    select('step')
                    select('step')  # 重复进入同模式不能重置任何状态。
                if tick == 300:
                    select('walk')
                if tick == 400:
                    for i in range(20):
                        select('step' if i % 2 == 0 else 'walk')
                if args.parking_checkpoint:
                    moving = 110 <= tick < 170 or 230 <= tick < 280
                else:
                    moving = 100 <= tick < 300
                env.command[0] = .5 if moving else 0.
                switch.apply_step_command(env.command)
                obs = env.observation()
                env.history[-19:-16] = obs[6:9]
                inputs = torch.from_numpy(obs[None]), torch.from_numpy(env.history[None])
                before = snapshot(env) if args.parking_checkpoint and tick in (100, 110, 170, 230, 280, 300) else None
                actual, _ = switch.act_inference(*inputs)
                if before is not None:
                    after = snapshot(env)
                    for key in before:
                        np.testing.assert_array_equal(before[key], after[key], err_msg=key)
                parking = args.parking_checkpoint is not None and switch.mode == 'step' and 170 <= tick < 300 and not moving
                role = 'parking' if parking else switch.mode
                assert switch.active_role == role
                if args.parking_checkpoint is not None and switch.mode == 'step':
                    np.testing.assert_array_equal(env.command[:2], [args.expect_step_speed if moving else 0., 0.])
                expected, _ = switch.policies[role].act_inference(*inputs)
                assert torch.equal(actual, expected)
                env.step(actual[0].numpy())
                maximum_torque = np.maximum(maximum_torque, abs(env.torque))
                rows.append([env.data.time, *env.command, *env.data.qpos[:3], *env.data.qvel[:6]])
                modes.append(role)
        # 原控制器以float32保存力矩，3.9的实际存储值为3.900000095。
        caps = np.array([40., 40., 3.9, 40., 40., 3.9], dtype=np.float32).astype(np.float64)
        assert np.all(maximum_torque <= caps), maximum_torque
        for role, policy in switch.policies.items():
            assert all(torch.equal(value, digests[role][key]) for key, value in policy.state_dict().items())
        if args.parking_checkpoint:
            select('step')
            env.command[:2] = (2., 0.)
            switch.act_inference(torch.from_numpy(env.observation()[None]), torch.from_numpy(env.history[None]))
            env.command[:2] = 0.
            switch.reset_parking()
            switch.act_inference(torch.from_numpy(env.observation()[None]), torch.from_numpy(env.history[None]))
            assert switch.active_role == 'step'
            select('walk')
        bad = dict(saved, control=dict(saved['control'], leg_stiffness=21.))
        try:
            ManualStepPolicies(args.walk_checkpoint, args.step_checkpoint, step_policy, bad)
        except ValueError as error:
            assert 'control' in str(error)
        else:
            raise AssertionError('Incompatible physical control was accepted')
        np.savez_compressed(args.output / 'trace.npz', state=np.asarray(rows), mode=np.asarray(modes))
        result = dict(passed=True, mode_switch=switch.record(), checks=checks,
            physical_state_fifo_pd_history_preserved=True, active_actor_output_exact=True,
            saved_walk_height_restored=True, incompatible_control_rejected=True,
            all_networks_unchanged=True, sampled_motor_torque_max_Nm=maximum_torque.tolist(),
            native_physics_steps=6010, policy_steps=600, optimizer_updates=0, formal_acceptance=False,
            source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                [Path('sim2sim/step_playground.py'), Path('sim2sim/rmuc2027_arena.py')]},
            scope='Manual switch continuity and finite native playback; not stair traversal or hardware acceptance')
        (args.output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(dict(passed=True, transitions=len(switch.transitions), policy_steps=600, optimizer_updates=0)))

    main()


def check_native_steps():
    """Check native platform geometry/spawns and finite controls; not GPU behavior acceptance."""

    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw
    import torch

    from sim2sim.rmuc2027_arena import ArenaPlayback, build_model as build_plane, ground_height
    from sim2sim.step_playground import CHECKPOINT, build_model, layout
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    parser = argparse.ArgumentParser(check_native_steps.__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    policy, metadata = load_policy(args.checkpoint)
    model, plane = build_model(metadata), build_plane(metadata, arena=None)
    spots = layout(metadata)
    step = metadata['training_recipe']['step']
    ray = lambda x, y: ground_height(model, x, y, regional=True)
    # 比较真实机器人参数，不把增加地形误作修改机器人控制或物理。
    for field in ('jnt_range', 'jnt_stiffness', 'dof_damping', 'dof_armature',
                  'actuator_gainprm', 'actuator_biasprm', 'actuator_ctrlrange', 'eq_data'):
        np.testing.assert_array_equal(getattr(model, field), getattr(plane, field))
    for i in range(1, plane.nbody):
        source = plane.body(i)
        target = model.body(source.name)
        for field in ('mass', 'inertia', 'ipos'):
            np.testing.assert_array_equal(getattr(target, field), getattr(source, field))
    geometry = []
    for spot in spots:
        assert abs(ray(*spot['spawn'])) < 1e-9
        if spot['height']:
            x, y = spot['edge']
            sampled = [ray(x + dx, y) for dx in (-.005, .005, step['depth'] - .005, step['depth'] + .005)]
            np.testing.assert_allclose(sampled, [0., spot['height'], spot['height'], 0.], atol=1e-9)
            np.testing.assert_allclose([ray(x + .5, y + dy) for dy in
                (-step['width']/2 + .005, step['width']/2 - .005, step['width']/2 + .005)],
                [spot['height'], spot['height'], 0.], atol=1e-9)
            platform = model.geom(f'step_{spot["key"]}_1')
            np.testing.assert_allclose(platform.size, [step['depth']/2, step['width']/2, spot['height']/2])
            assert platform.type == mujoco.mjtGeom.mjGEOM_BOX
        geometry.append(dict(key=spot['key'], height_m=spot['height'], spawn=spot['spawn'], ray_checked=True))
    assert np.all(model.geom_friction[:, 0] == .8)
    env = ArenaPlayback(model, metadata)
    terrain_id = model.body('terrain').id
    cases, traces = [], {}
    with torch.inference_mode():
        for spot in spots:
            env.command[:] = (0., 0., .35)
            env.reset((*spot['spawn'], 0.), yaw=0.)
            rows, contacts, friction_error = [], 0, 0.
            for tick in range(200):
                env.command[0] = .5 if 50 <= tick < 150 else 0.
                obs = env.observation()
                env.history[-19:-16] = obs[6:9]
                action, _ = policy.act_inference(torch.from_numpy(obs[None]), torch.from_numpy(env.history[None]))
                env.step(action[0].numpy())
                assert np.all(abs(env.torque) <= [40., 40., 3.9, 40., 40., 3.9])
                rows.append([env.data.time, *env.command, *env.data.qpos[:3], *env.data.qvel[:6]])
                for contact in env.data.contact:
                    if terrain_id in model.geom_bodyid[[contact.geom1, contact.geom2]]:
                        contacts += 1
                        friction_error = max(friction_error, abs(float(contact.friction[0]) - .8))
            assert contacts > 0 and friction_error < 1e-12
            traces['platform_' + spot['key']] = np.asarray(rows)
            cases.append(dict(key=spot['key'], policy_steps=200, finite=True, contacts=contacts,
                              contact_friction_error=friction_error))
    np.savez_compressed(args.output / 'traces.npz', **traces)
    selected = next(p for p in spots if p['height'] == .20)
    env.command[:] = (0., 0., .35)
    env.reset((*selected['spawn'], 0.), yaw=0.)
    model.vis.global_.offwidth, model.vis.global_.offheight = 1200, 800
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    with mujoco.Renderer(model, width=1200, height=800) as renderer:
        for name, point, distance, elevation, azimuth in (
            ('overview', (-5., 0., 0.), 47., -65., 90.),
            ('platform200', env.data.qpos[:3], 3.5, -25., 150.)):
            camera = mujoco.MjvCamera()
            camera.lookat[:], camera.distance, camera.elevation, camera.azimuth = point, distance, elevation, azimuth
            renderer.update_scene(env.data, camera=camera, scene_option=option)
            picture = Image.fromarray(renderer.render().copy())
            pen = ImageDraw.Draw(picture)
            pen.rectangle((0, 0, 1200, 30), fill='#18212b')
            pen.text((8, 8), '0 flat | 1:20 2:50 3:80 4:120 5:160 6:180 7:200 8:210 9:220 mm', fill='white')
            picture.save(args.output / (name + '.png'))
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == digest
    report = dict(passed=True, geometry=geometry, cases=cases, ngeom=model.ngeom,
        robot_parameters_unchanged=True, timing=metadata['control_timing'],
        checkpoint_sha256=digest, model_unchanged=True, optimizer_updates=0,
        physics_steps=len(spots) * 201 * env.decimation + env.decimation,
        formal_acceptance=False, scope='Native scene/finite-control smoke check, not stair success or GPU acceptance')
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


def diagnose_native_start():
    """Measure STEP startup in the native arena, with and without a WALK handoff."""

    import mujoco
    import numpy as np
    import torch

    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from sim2sim.rmuc2027_arena import ArenaPlayback, REGIONAL_CHECKPOINT
    from sim2sim.step_playground import ManualStepPolicies, build_model, layout


    def sample(checkpoint, mode, surface, output):
        actor, saved = load_policy(checkpoint)
        switch = ManualStepPolicies(REGIONAL_CHECKPOINT, checkpoint, actor, saved, start_step=mode != 'walk_then_step')
        model = build_model(saved)
        env = ArenaPlayback(model, saved)
        spots = layout(saved)
        spot = next(item for item in spots if item['height'] == (.2 if surface == 'stair' else 0.))
        env.command[:] = (0., 0., .26 if mode == 'walk_then_step' else .35)
        env.reset((*spot['spawn'], 0.), yaw=0.)
        wheel_ids = [model.body(name).id for name in ('lfwheel', 'rfwheel')]
        rows = []

        def step():
            obs = env.observation()
            env.history[-19:-16] = obs[6:9]
            action, _ = switch.act_inference(torch.from_numpy(obs[None]), torch.from_numpy(env.history[None]))
            env.step(action[0].numpy())

        with torch.inference_mode():
            for _ in range(0 if mode == 'cold_step' else 200):
                step()
            if mode == 'walk_then_step':
                switch.select('step', env)
            # Simulate holding Up without any lateral key after selecting STEP.
            env.command[0] = 2.
            start_h = float(env.data.qpos[2])
            start = time.perf_counter()
            for tick in range(180):
                step()
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, env.data.qpos[3:7])
                forward = float(rotation.reshape(3, 3)[:, 0] @ env.data.qvel[:3])
                rows.append([(tick+1)*env.policy_dt, forward, *env.data.qpos[:3],
                             *env.torque[[2, 5]], *env.data.xpos[wheel_ids, 0]])
            wall_s = time.perf_counter()-start
        data = np.asarray(rows)
        np.savez_compressed(output, data=data, columns=['time', 'vx', 'x', 'y', 'height',
                                                      'wheel_1_Nm', 'wheel_2_Nm', 'wheel_1_x', 'wheel_2_x'])

        def first_at(mask):
            return float(data[mask, 0][0]) if mask.any() else None

        before_edge = data[:, 7:].min(axis=1) < spot['edge'][0] if surface == 'stair' else np.ones(len(data), bool)
        approach = data[before_edge]
        return dict(model=saved['iterations'], surface=surface, start_mode=mode, requested_vx_m_s=2.,
            start_height_m=start_h, playback_step_wall_s=wall_s, simulated_s=1.8,
            action_delay_ms=int(env.delays.action_steps[0]), sensor_delay_ms=int(env.delays.sensor_steps[0]),
            first_0_5_m_s_s=first_at((data[:, 1]>=.5)&before_edge),
            first_1_m_s_s=first_at((data[:, 1]>=1.)&before_edge),
            first_1_9_m_s_s=first_at((data[:, 1]>=1.9)&before_edge),
            vx_at_s={str(t): float(data[np.abs(data[:, 0]-t).argmin(), 1]) for t in (.1, .25, .5, .75, 1., 1.25, 1.5)},
            approach_peak_m_s=float(approach[:, 1].max()),
            initial_wheel_torque_at_cap_fraction=float((abs(data[:50, 5:7])>=3.899).mean()),
            initial_wheel_torque_peak_Nm=float(abs(data[:50, 5:7]).max()),
            policy_switch=switch.record())

    parser = argparse.ArgumentParser(diagnose_native_start.__doc__)
    parser.add_argument('--step-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rows = []
    for surface in ('flat', 'stair'):
        for mode in ('cold_step', 'settled_step', 'walk_then_step'):
            rows.append(sample(args.step_checkpoint, mode, surface, args.output/f'{surface}-{mode}.npz'))
    (args.output/'summary.json').write_text(json.dumps(dict(cases=rows, optimizer_updates=0,
        scope='Native MuJoCo startup diagnosis', formal_acceptance=False), indent=2)+'\n')


def measure_arena_step():
    """Original-field grid/ray measurements, wheel mesh dimensions and static bounds; no mj_step."""
    import mujoco
    import numpy as np
    from scipy.ndimage import label
    import torch
    from sim2sim.rmuc2027_arena import ARENA, CHECKPOINT, model_cache

    p=argparse.ArgumentParser(measure_arena_step.__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rules',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    cache=model_cache(saved,ARENA)
    if not cache.exists():raise FileNotFoundError('Original arena cache missing; do not silently compile or simplify')
    model=mujoco.MjModel.from_binary_path(str(cache));data=mujoco.MjData(model)
    mujoco.mj_kinematics(model,data)
    field=[g for g in range(model.ngeom) if model.geom(g).name.startswith('arena/')]
    field_set=set(field)
    robot=[g for g in range(model.ngeom) if g not in field_set]
    model.geom_rgba[:,3]=0.;model.geom_rgba[field,3]=1.
    group=np.array([0,0,0,1,0,0],dtype=np.uint8)
    def height(x,y):
        d=mujoco.mj_ray(model,data,np.array([x,y,5.]),np.array([0.,0.,-1.]),group,True,-1,None)
        return 5.-d if d>=0 else np.nan
    xs=np.arange(-15.,15.0001,.2);ys=np.arange(-8.,8.0001,.2)
    H=np.array([[height(x,y) for x in xs] for y in ys])
    np.savez_compressed(a.output/'field_grid.npz',x=xs,y=ys,height=H)
    edges=[]
    for axis in (0,1):
        v=H if axis==0 else H.T;cross=xs if axis==0 else ys;along=ys if axis==0 else xs
        for i in range(2,v.shape[0]-3):
            delta=v[i+1]-v[i]
            valid=(abs(delta)>.12)&(abs(delta)<.4)&(abs(v[i]-v[i-1])<.012)&(abs(v[i-1]-v[i-2])<.012)&(abs(v[i+2]-v[i+1])<.012)&(abs(v[i+3]-v[i+2])<.012)
            groups,n=label(valid)
            for k in range(1,n+1):
                j=np.where(groups==k)[0]
                if len(j)>=3:edges.append(dict(axis='y' if axis==0 else 'x',edge=float((along[i]+along[i+1])/2),
                    span=[float(cross[j.min()]-.1),float(cross[j.max()]+.1)],coarse_height_jump=float(np.median(delta[j]))))
    candidates=[]
    for name,x,edge,sign in [('red',-5.76,-5.405,-1),('blue',5.76,5.405,1)]:
        profile_y=np.arange(-8.,8.0001,.005);profile_z=np.array([height(x,y) for y in profile_y])
        fine_y=edge+np.arange(-.02,.02001,.0001);fine_z=np.array([height(x,y) for y in fine_y])
        np.savez_compressed(a.output/f'{name}_profiles.npz',y=profile_y,z=profile_z,fine_y=fine_y,fine_z=fine_z)
        # 两侧平面的截距差；将场地1.5度坡度与真实台阶高度分开。
        top_y=edge+sign*np.linspace(.08,.3,45);low_y=edge-sign*np.linspace(.08,.3,45)
        slope=np.polyfit(top_y,np.array([height(x,y) for y in top_y]),1)[0]
        top=np.median([height(x,y)-slope*y for y in top_y]);low=np.median([height(x,y)-slope*y for y in low_y])
        width_x=x+np.arange(-.9,.9001,.001)
        width_ok=np.array([abs(height(xx,edge-sign*.15)-slope*(edge-sign*.15)-low)<.003 and
            abs(height(xx,edge+sign*.2)-slope*(edge+sign*.2)-top)<.003 for xx in width_x])
        wl,_=label(width_ok);chosen=np.where(wl==wl[np.argmin(abs(width_x-x))])[0]
        clear_width=float(width_x[chosen[-1]]-width_x[chosen[0]]+.001)
        depth_t=np.arange(.02,4.,.005)
        upper_ok=np.array([abs(height(x,edge+sign*t)-slope*(edge+sign*t)-top)<.003 for t in depth_t])
        back_t=float(depth_t[np.where(~upper_ok)[0][0]])
        refined=np.arange(back_t-.005,back_t+.00001,.0001)
        back_t=float(next(t for t in refined if abs(height(x,edge+sign*t)-slope*(edge+sign*t)-top)>.003))
        upper_front=(fine_y-edge)*sign
        front_t=float(upper_front[(abs(fine_z-slope*fine_y-top)<.001)&(upper_front>-.01)].min())
        depth=back_t-front_t
        approach=np.linspace(.02,5.4,540)
        approach_error=max(abs(height(x+dx,edge-sign*t)-slope*(edge-sign*t)-low)
                           for t in approach for dx in (-.3,0.,.3))
        assert approach_error<.006
        candidates.append(dict(name=name,edge_xy=[x,edge],height_vertical_m=float(top-low),
            height_normal_m=float((top-low)/np.sqrt(1+slope*slope)),slope_deg=float(np.degrees(np.arctan(slope))),
            platform_depth_m=depth,profile_width_with_3mm_tolerance_m=clear_width,
            dimension_source='0.1mm edge rays and narrow side-closure mesh bounds',
            approach_verified_length_m=5.4,approach_width_m=.6,approach_plane_max_error_m=float(approach_error),
            match='screenshot red boundary and adjacent corrugations' if name=='red' else 'blue symmetric alternative'))
    def vertices(g):
        m=model.geom_dataid[g];s=model.mesh_vertadr[m];n=model.mesh_vertnum[m]
        return model.mesh_vert[s:s+n]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
    closures=[g for g in field if 'side_closure_' in model.geom(g).name and
              (model.geom_contype[g] or model.geom_conaffinity[g])]
    for candidate in candidates:
        x,y=candidate['edge_xy'];matches=[]
        for g in closures:
            v=vertices(g);lo,hi=v.min(0),v.max(0)
            if lo[0]<=x<=hi[0] and .5<hi[0]-lo[0]<2. and abs((lo[1]+hi[1])/2-y)<.02:
                matches.append((abs((lo[1]+hi[1])/2-y),g,lo,hi))
        if not matches:raise ValueError('No narrow edge closure matching candidate; width needs review')
        _,g,lo,hi=min(matches,key=lambda row:row[0])
        candidate.update(clear_width_m=float(hi[0]-lo[0]),width_collision_geom=model.geom(g).name,
                         width_endpoints_x=[float(lo[0]),float(hi[0])])
    radii={}
    for name in ('lfwheel','rfwheel'):
        b=model.body(name).id;g=next(g for g in robot if model.geom_bodyid[g]==b and (model.geom_contype[g] or model.geom_conaffinity[g]))
        q=vertices(g)-data.xanchor[model.joint(name).id];axis=data.xaxis[model.joint(name).id]
        radii[name]=float(np.linalg.norm(q-np.outer(q@axis,axis),axis=1).max())
    bid=model.body('base_link').id
    verts=np.concatenate([vertices(g) for g in robot if model.geom_bodyid[g]==bid and (model.geom_contype[g] or model.geom_conaffinity[g])])
    local=(verts-data.xpos[bid])@data.xmat[bid].reshape(3,3)
    mass=float(sum(model.body_mass[b] for b in range(1,model.nbody) if not model.body(b).name.startswith('arena/')))
    report=dict(kind='static_step0_measurement',physics_steps=0,optimizer_updates=0,
        cache=str(cache),ngeom=model.ngeom,arena_revision='ffd1eb7d1d1a2d1654125d8f316fdb0fdac6d001',
        samples=int(H.size),valid_samples=int(np.isfinite(H).sum()),coarse_edges=edges,candidates=candidates,
        selected_candidate='red; user visual confirmation still applicable',wheel_radius_m=radii,mass_kg=mass,
        upright_clearance=[dict(assumed_root_height_m=h,base_clearance_m=h+float(local[:,2].min())) for h in (.22,.26,.30)],
        estimates=dict(height_radius_ratio=.2/np.mean(list(radii.values())),potential_energy_J=mass*9.81*.2,
            energy_equivalent_speed_m_s=float(np.sqrt(2*9.81*.2)),required_approach_speed=None,
            speed_note='Energy equivalence is not a minimum or recommended approach velocity',
            assumptions='Rigid wheels; upright chassis; nominal mass; no body support. Not dynamic feasibility'),
        action_std=saved['model_state_dict']['std'].tolist(),checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        elapsed_s=time.perf_counter()-start)
    if a.rules:
        report['rules']=dict(path=str(a.rules),sha256=hashlib.sha256(a.rules.read_bytes()).hexdigest(),
            printed_page=57,figure='4-35',height_mm=200,width_mm=1148,depth_mm=2090,
            tolerance_reference='printed page29: dimensions>=100mm ±5%')
    (a.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,6));im=ax.pcolormesh(xs,ys,H,vmin=-.2,vmax=.6,shading='auto')
    for row in candidates:
        x,y=row['edge_xy'];ax.plot(x,y,'rx');ax.annotate(row['name'],(x,y),xytext=(8,8),textcoords='offset points')
    ax.set(xlabel='World X (m)',ylabel='World Y (m)',aspect='equal',title='Original RMUC2027 collision heights (static rays)')
    fig.colorbar(im,ax=ax,label='World Z (m)');fig.savefig(a.output/'height_map.png',dpi=160);plt.close(fig)
    print(json.dumps(report,ensure_ascii=False),flush=True)
