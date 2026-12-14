"""fudan_ppo_walk / arena checks. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import json
from pathlib import Path


def check_arena_flat_collision():
    """Compare the original and merged RMUC field geometry and red-step replay."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np
    import torch

    from sim2sim.rmuc2027_arena import REGIONAL_CHECKPOINT, model_cache
    from sim2sim.rmuc2027_flat_collision import LAYERS, protected, world_vertices
    from .review_arena_four_policies import load


    def original_assets(source, candidate):
        groups = json.loads(candidate.with_name('merged.json').read_text())
        audit = {}
        for layer in LAYERS:
            mesh_name = f'{layer}_assets.xml'
            geom_name = f'{layer}_geoms.xml'
            old_meshes, new_meshes = [
                {n.get('name'): n for n in ET.parse(field.with_name(mesh_name)).iter('mesh')}
                for field in (source, candidate)]
            old_geoms, new_geoms = [
                {n.get('name'): n for n in ET.parse(field.with_name(geom_name)).iter('geom')}
                for field in (source, candidate)]
            consumed = {name for group in groups[layer] for name in group['replaces']}
            assert consumed == set(old_geoms)-set(new_geoms)
            assert {group['name'] for group in groups[layer]} == set(new_geoms)-set(old_geoms)
            for name in set(old_geoms)-consumed:
                old, new = old_geoms[name], new_geoms[name]
                assert old.attrib == new.attrib, name
                ref = old.get('mesh')
                if ref:
                    assert old_meshes[ref].attrib == new_meshes[ref].attrib, ref
            for name in consumed:
                vertices = world_vertices(old_geoms[name], old_meshes)
                assert len(np.unique(vertices[:, 2].round(6))) == 2
                assert not protected(vertices.min(axis=0), vertices.max(axis=0))
            audit[layer] = dict(merged_groups=len(groups[layer]), replaced=len(consumed),
                                original_geoms_retained=len(old_geoms)-len(consumed))
        for name in ('visual_assets.xml', 'visual_geoms.xml', 'closure_assets.xml', 'closure_geoms.xml'):
            assert source.with_name(name).read_bytes() == candidate.with_name(name).read_bytes()
        return audit


    def sample_geometry(checkpoint, arena):
        model = mujoco.MjModel.from_binary_path(str(model_cache(checkpoint, arena)))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        model.geom_rgba[:, 3] = [
            float(model.geom(i).name.startswith('arena/')) for i in range(model.ngeom)]
        groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        down = np.array([0., 0., -1.])
        forward = np.array([0., -1., 0.])
        gid = np.zeros(1, dtype=np.int32)
        def ray(x, y, z, direction):
            return mujoco.mj_ray(model, data, np.array([x,y,z]), direction, groups, True, -1, gid)
        queries = dict(
            field_grid=[ray(x,y,5.,down) for x in np.linspace(-14,14,113) for y in np.linspace(-8,8,65)],
            continuous_slope=[ray(x,y,5.,down) for x in (-5.97,-5.76,-5.55,-5.)
                              for y in np.linspace(-5.4,-1.5,781)],
            red_tread=[ray(x,y,5.,down) for x in (-5.97,-5.76,-5.55)
                       for y in np.linspace(-7.4,-4.2,641)],
            red_face=[ray(x,-4.9,z,forward) for x in (-5.97,-5.76,-5.55)
                      for z in np.linspace(-.14,.14,57)])
        return queries, dict(ngeom=model.ngeom, world_geoms=int(model.body_geomnum[0]),
                             compiled_bvh_visualization=bool(model.vis.global_.bvactive))


    def step_metrics(path):
        report, state, roles, contacts = load(path)
        assert report['spawn'][:2] == [-5.76,-4.2] and report['spawn_yaw_deg'] == -90.
        assert report['timing'] == {'physics_dt':.001,'pd_dt':.005,'policy_dt':.01}
        transitions = np.r_[0, np.flatnonzero(roles[1:] != roles[:-1])+1]
        assert roles[transitions].tolist() == ['walk','step','parking','step','walk']
        stop, restart, reset = transitions[2:]
        assert (state[stop:restart,1:3] == 0.).all() and (state[restart:reset,1] == 2.).all()
        parking_speed = float(np.linalg.norm(state[restart-100:restart,7:9], axis=1).max())
        loaded = bool((np.abs(contacts[(restart-100)*10:restart*10,:2])>1.).all())
        parked_y = float(state[restart-1,5])
        assert parked_y < -5.405 and parking_speed <= .05 and loaded
        return dict(parking_end_y_m=parked_y, last_parking_second_peak_m_s=parking_speed,
                    both_wheels_loaded=loaded, restart_end_speed_m_s=float(np.linalg.norm(state[reset-1,7:9])),
                    nonwheel_contact_during_approach_ms=int((contacts[transitions[1]*10:stop*10,2]>1.).sum()),
                    realtime_factor=report['simulated_seconds']/report['wall_seconds'])

    parser = argparse.ArgumentParser(check_arena_flat_collision.__doc__)
    for flag in ('source','candidate','baseline-step','optimized-step','output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    report = dict(xml_audit=original_assets(args.source, args.candidate))
    meta = torch.load(REGIONAL_CHECKPOINT, map_location='cpu', weights_only=False)
    before, report['baseline_model'] = sample_geometry(meta, args.source)
    after, report['optimized_model'] = sample_geometry(meta, args.candidate)
    report['rays'] = {}
    for name in before:
        difference = np.abs(np.asarray(before[name])-after[name])
        assert np.array_equal(np.asarray(before[name]) < 0, np.asarray(after[name]) < 0), name
        assert difference.max() < 1e-4, (name, float(difference.max()))
        report['rays'][name] = dict(count=len(difference), max_error_m=float(difference.max()))
    report['baseline_step'], report['optimized_step'] = (step_metrics(path)
        for path in (args.baseline_step,args.optimized_step))
    with np.load(args.baseline_step/'trace.npz') as old, np.load(args.optimized_step/'trace.npz') as new:
        report['step_qpos_max_error'] = float(np.abs(old['qpos']-new['qpos']).max())
    report['speedup'] = report['optimized_step']['realtime_factor']/report['baseline_step']['realtime_factor']
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(report)


def check_arena_floor():
    """Check continuous support against the source terrain and the rejected voxel floor."""

    import mujoco
    import numpy as np
    from scipy.spatial import ConvexHull
    import torch

    from sim2sim.rmuc2027_arena import ARENA, COARSE_ARENA, CHECKPOINT, ROOT
    from scripts.agent.fudan_ppo_walk.check_arena_coarse import load, ray_setup

    parser = argparse.ArgumentParser(check_arena_floor.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    paths = [ARENA, ROOT / 'artifacts/rmuc2027/voxel50-v2/arena.xml', COARSE_ARENA]
    models = [load(saved, path) for path in paths]
    data = [ray_setup(model) for model in models]
    minimum_width = float(abs(data[0].body('lfwheel').xpos[1] - data[0].body('rfwheel').xpos[1]))
    group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    direction = np.array([0., 0., -1.])
    def ray(index, point, hit=None):
        return mujoco.mj_ray(models[index], data[index], point, direction, group, True, -1, hit)
    preserved_names = {models[2].geom(i).name for i in range(models[2].ngeom)}
    profiles = {}
    for name, points in (
        ('spawn_cross_slope', np.array([[-5., y, 5.] for y in np.arange(-4.2, -1.499, .005)])),
        ('spawn_forward', np.array([[x, -3., 5.] for x in np.arange(-6., -2.999, .005)]))):
        heights, road = [], []
        for point in points:
            hit = np.array([-1], dtype=np.int32)
            original = ray(0, point, hit)
            heights.append([5. - original, 5. - ray(1, point), 5. - ray(2, point)])
            road.append(hit[0] >= 0 and models[0].geom(int(hit[0])).name in preserved_names)
        heights, road = np.array(heights).T, np.array(road)
        adjacent = road[1:] & road[:-1]
        profiles[name] = dict(samples=len(points), road_samples=int(road.sum()),
            coarse_detail_samples=int((~road).sum()),
            source_max_step_m=float(np.abs(np.diff(heights[0]))[adjacent].max()),
            rejected_voxel_max_step_m=float(np.abs(np.diff(heights[1]))[adjacent].max()),
            fixed_max_step_m=float(np.abs(np.diff(heights[2]))[adjacent].max()),
            fixed_max_source_error_m=float(np.abs(heights[2, road] - heights[0, road]).max()),
            all_geometry_max_source_error_m=float(np.abs(heights[2] - heights[0]).max()))
        np.savez_compressed(args.output / (name + '.npz'), points=points, height=heights, road=road)
    exposed = []
    exposed_count = 0
    for old in range(models[0].ngeom):
        name = models[0].geom(old).name
        if not name.startswith(('arena/rmuc2027_surface_', 'arena/rmuc2027_repaired_surface_')) or models[0].geom_type[old] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = models[0].geom_dataid[old]
        start, count = models[0].mesh_vertadr[mid], models[0].mesh_vertnum[mid]
        vertices = models[0].mesh_vert[start:start + count] @ data[0].geom_xmat[old].reshape(3, 3).T + data[0].geom_xpos[old]
        hull = ConvexHull(vertices)
        triangles = vertices[hull.simplices[hull.equations[:, 2] > .85]]
        area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) * .5
        if area.sum() < .01:
            continue
        for triangle in triangles:
            point = triangle.mean(0) + [0., 0., .02]
            original = ray(0, point)
            if original < 0 or abs(original - .02) > .001:
                continue  # 埋在其他几何体中的面不作为可行驶表面样本。
            exposed_count += 1
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            footprint = []
            for dx, dy in ((0., 0.), (-minimum_width / 2, -minimum_width / 2),
                           (-minimum_width / 2, minimum_width / 2),
                           (minimum_width / 2, -minimum_width / 2), (minimum_width / 2, minimum_width / 2)):
                height = point[2] - .02 - (normal[:2] @ [dx, dy]) / normal[2]
                footprint.append(np.array([point[0] + dx, point[1] + dy, height + .45]))
            original_hits = [ray(0, p) for p in footprint]
            if any(d < 0 or abs(d - .45) > .01 for d in original_hits):
                continue  # 由原版判定轮距范围内是否有连续支撑和机身净空。
            for p, original_hit in zip(footprint, original_hits):
                fixed = ray(2, p)
                exposed.append(dict(name=name, point=p.tolist(), source_distance_m=original_hit,
                    fixed_distance_m=fixed, error_m=abs(fixed - original_hit) if fixed >= 0 else None))
    missing = [r for r in exposed if r['fixed_distance_m'] < 0]
    errors = [r['error_m'] for r in exposed if r['error_m'] is not None]
    failures = [r for r in exposed if r['error_m'] is None or r['error_m'] > .001]
    passed = (not failures and all(p['fixed_max_source_error_m'] <= .001 and
        p['fixed_max_step_m'] <= p['source_max_step_m'] + .001 for p in profiles.values()))
    report = dict(passed=passed, profiles=profiles, sampled_exposed_support_faces=len(exposed),
        support_missing=len(missing), support_error_over_1mm=len(failures),
        source_exposed_face_centroids=exposed_count,
        sampled_navigable_footprints=len(exposed) // 5,
        support_max_source_error_m=max(errors, default=0.), failure_examples=failures[:20],
        scope='5mm local profiles plus original-source exposed faces screened by wheel-span footprint and45cm clearance; source-only screening independent of preserved mesh selection; not all field points or behavioral acceptance',
        optimizer_updates=0)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'support-samples.json').write_text(json.dumps(exposed) + '\n')
    print(json.dumps(report), flush=True)
    assert passed, report


def check_arena_floor_crossing():
    """Run matched slow crossings of the rejected stepped floor and continuous floor."""

    import mujoco
    import numpy as np
    import torch

    from sim2sim.rmuc2027_arena import ARENA, COARSE_ARENA, CHECKPOINT, ROOT, ArenaPlayback, ground_height
    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from scripts.agent.fudan_ppo_walk.check_arena_coarse import load


    def finalize(output, results):
        with np.load(output / 'source.npz') as a, np.load(output / 'fixed.npz') as b:
            difference = float(np.max(abs(a['qpos'] - b['qpos'])))
            exact = bool(np.array_equal(a['qpos'], b['qpos']))
        passed = difference <= 1e-8 and results['fixed']['bump_physics_ticks'] <= results['source']['bump_physics_ticks']
        report = dict(passed=passed,
            scope='One nominal yaw90deg crossing per terrain; bump means wheel/field contact with horizontal normal ratio>0.2 and normal force>1N; not whole-field behavior acceptance',
            command=dict(stand_s=2., drive_s=5., vx_m_s=.5, yaw_rad_s=0., height_m=.26),
            fixed_source_qpos_exact=exact, fixed_source_qpos_max_error=difference,
            results=results, optimizer_updates=0, formal_acceptance=False)
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
        assert passed, report


    def main():
        parser = argparse.ArgumentParser(check_arena_floor_crossing.__doc__)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(1)
        policy, saved = load_policy(CHECKPOINT)
        results = {}
        paths = [('source', ARENA), ('stepped', ROOT / 'artifacts/rmuc2027/voxel50-v2/arena.xml'), ('fixed', COARSE_ARENA)]
        for label, path in paths:
            model = load(saved, path)
            env = ArenaPlayback(model, saved)
            env.reset((-5., -4.2, ground_height(model, -5., -4.2)))
            # 朝+Y穿过已定位的两处人工台阶；同样清零速度并刷新延迟/历史。
            env.data.qpos[3:7] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
            env.data.qvel[:] = 0.
            env.velocity[:] = 0.
            mujoco.mj_forward(model, env.data)
            env.last_sample_q = env.data.qpos[env.q].copy()
            env.delays.reset(slice(None), torch.from_numpy(env.sensors()[None]))
            env.history = np.tile(env.observation(), 5)
            wheels = {model.body(n).id for n in ('lfwheel', 'rfwheel')}
            contact_ticks = [0]
            force_peak = [0.]
            impulse = [0.]
            original = env.apply_controls
            def controls(action):
                if env.steps >= 200:
                    bump = False
                    for i in range(env.data.ncon):
                        contact = env.data.contact[i]
                        a, b = int(contact.geom1), int(contact.geom2)
                        if not ((int(model.geom_bodyid[a]) in wheels and model.geom(b).name.startswith('arena/')) or
                                (int(model.geom_bodyid[b]) in wheels and model.geom(a).name.startswith('arena/'))):
                            continue
                        horizontal = float(np.linalg.norm(contact.frame[:2]))
                        if horizontal <= .2:
                            continue
                        force = np.empty(6)
                        mujoco.mj_contactForce(model, env.data, i, force)
                        if abs(force[0]) > 1.:
                            bump = True
                            force_peak[0] = max(force_peak[0], float(abs(force[0])))
                            impulse[0] += float(abs(force[0]) * horizontal * env.dt)
                    contact_ticks[0] += int(bump)
                original(action)
            env.apply_controls = controls
            poses = []
            with torch.inference_mode():
                for step in range(700):
                    env.command[:] = (.5 if step >= 200 else 0., 0., .26)
                    obs = env.observation()
                    env.history[-19:-16] = obs[6:9]
                    action, _ = policy.act_inference(torch.from_numpy(obs[None]), torch.from_numpy(env.history[None]))
                    env.step(action[0].numpy())
                    poses.append(env.data.qpos.copy())
            q = np.asarray(poses)
            w, x, y, z = q[:, 3:7].T
            roll = np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
            pitch = np.arcsin(np.clip(2 * (w*y - z*x), -1., 1.))
            results[label] = dict(completed=True, policy_steps=700, y_start_m=float(q[0, 1]), y_end_m=float(q[-1, 1]),
                bump_physics_ticks=contact_ticks[0], bump_peak_normal_force_N=force_peak[0],
                bump_horizontal_normal_impulse_Ns=impulse[0],
                peak_roll_pitch_deg=np.rad2deg(abs(np.array([roll, pitch])).max(axis=1)).tolist(),
                finite=bool(np.isfinite(q).all()), action_delay_steps=int(env.delays.action_steps[0]),
                sensor_delay_steps=int(env.delays.sensor_steps[0]))
            np.savez_compressed(args.output / (label + '.npz'), qpos=q, time=np.arange(1, 701) * .01)
            print(json.dumps({label: results[label]}), flush=True)
        finalize(args.output, results)

    main()


def check_arena_four_policies():
    """Same-state native/GPU parity across actual RMUC model switches, without training."""
    from contextlib import ExitStack
    from copy import deepcopy
    from types import SimpleNamespace

    import numpy as np
    import torch

    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from sim2sim.arena_policies import ArenaPolicies, FieldContacts
    from sim2sim.rmuc2027_arena import ArenaPlayback, REGIONAL_CHECKPOINT, build_model


    def sync_state(gpu, native):
        sim = gpu.env.sim
        sim.data.qpos[0] = torch.as_tensor(native.data.qpos, device=gpu.device)
        sim.data.qvel[0] = torch.as_tensor(native.data.qvel, device=gpu.device)
        gpu.action.sample_velocity[0] = torch.as_tensor(native.velocity, device=gpu.device)


    @torch.inference_mode()
    def check():
        policies = ArenaPolicies(REGIONAL_CHECKPOINT)
        meta = policies.metadata['walk']
        env = ArenaPlayback(build_model(meta, arena=None), meta)
        env.reset((0., 0., 0.))
        policies.reset(env)
        refs = {role: deepcopy(model).cuda() for role, model in policies.policies.items()}
        errors = dict(frame=0., history=0., policy=0., torque=0., action_queue=0.)
        def compare(key, actual, reference):
            delta = np.abs(np.asarray(actual) - reference.cpu().numpy())
            assert np.isfinite(delta).all(), key
            errors[key] = max(errors[key], float(delta.max()))

        with ExitStack() as stack:
            cfg = FudanWalkCfg()
            cfg.control = SimpleNamespace(**meta['control'])
            cfg.sim.dt = meta['control_timing']['physics_dt']
            walk = FudanEnv(1, randomized=False, cfg=cfg, disturbances=from_record(meta['disturbances']))
            stack.callback(walk.close)
            jump = JumpEnv(1, randomized=False, cfg=jump_config(preload=True))
            stack.callback(jump.close)
            fifo = walk.action.disturbances
            for name in ('action_steps', 'sensor_steps', 'actions', 'sensors'):
                getattr(fifo, name).copy_(getattr(env.delays, name))
            fifo.action_head, fifo.sensor_head = env.delays.action_head, env.delays.sensor_head
            for gpu in (walk, jump):
                gpu.action._pd_tick = env.pd_tick
            contacts = FieldContacts(env.model)
            reference_history = {}
            roles = []
            base_control = env.apply_controls

            def frames():
                result = {}
                for gpu in (walk, jump):
                    sync_state(gpu, env)
                    gpu.commands[0] = torch.as_tensor(env.command, device=gpu.device)
                    gpu.action._raw_actions[0] = torch.as_tensor(env.last_action, device=gpu.device)
                    gpu.env.sim.forward()
                    gpu.env.scene.update(dt=0.)
                    gpu._update_state()
                    result[gpu] = gpu.observations()[0]
                return result

            def paired_control(action, *, direct=False):
                # 两端都推进所有队列，逐毫秒比较实际生效控制器的力矩。
                base_control(action, direct=direct)
                for gpu in (walk, jump):
                    sync_state(gpu, env)
                    gpu.action.process_actions(torch.as_tensor(action[None], device=gpu.device))
                    gpu.action.apply_actions()
                chosen = jump if direct else walk
                compare('torque', env.torque, chosen.action.torques[0])
                assert env.pd_tick == chosen.action._pd_tick

            env.apply_controls = paired_control
            samples = []
            def sample():
                sync_state(walk, env)
                fifo.sample(walk.action.sensor_frame())
                samples.append(contacts.sample(env.model, env.data))

            for tick in range(195):
                if tick in (10, 35):
                    policies.select('step' if tick == 10 else 'walk', env)
                if tick == 50:
                    assert policies.start_jump(env)
                env.command[0] = 2. if 10 <= tick < 24 else .3 if 35 <= tick < 50 else 0.
                obs, history = policies.inputs(env)
                current = frames()
                for gpu, frame in current.items():
                    if tick == 0:
                        reference_history[gpu] = frame.repeat(1, 5)
                    # 复位填满五帧后，第一条指令只能改最后一帧。
                    reference_history[gpu][:, -19:-16] = frame[:, 6:9]
                chosen = jump if policies.gate is not None else walk
                compare('frame', obs, current[chosen][0])
                compare('history', history, reference_history[chosen][0])
                action, _ = policies.act_inference(torch.from_numpy(obs[None]), torch.from_numpy(history[None]))
                role = policies.active_role
                expected, _ = refs[role].act_inference(current[chosen], reference_history[chosen])
                compare('policy', action, expected)
                roles.append(role)
                samples.clear()
                env.step(action[0].numpy(), direct=chosen is jump, sample=sample)
                policies.after_step(env, samples)
                compare('action_queue', env.delays.actions.numpy(), fifo.actions)
                for gpu, frame in frames().items():
                    reference_history[gpu] = torch.cat((reference_history[gpu][:, 25:], frame), dim=1)
        assert set(roles) == set(refs) and roles[-1] == 'walk'
        transitions = [(i, role) for i, role in enumerate(roles) if not i or role != roles[i-1]]
        assert transitions[:5] == [(0, 'walk'), (10, 'step'), (24, 'parking'), (35, 'walk'), (50, 'jump')]
        assert len(transitions) == 6 and policies.transitions[-1]['reason'] == 'landed'
        # 持续轮地支撑而没有腾空时，验证另一条超时交接路径。
        from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import LANDING
        assert policies.start_jump(env)
        for _ in range(LANDING['max_jump_ticks']):
            assert policies.gate is not None
            env.steps += 1
            policies.after_step(env, [(65., 65., 0., 0.)] * 10)
        assert policies.gate is None and policies.transitions[-1]['reason'] == 'timeout'
        return dict(passed=max(errors.values()) < 3e-5, tolerance=3e-5, max_errors=errors,
                    transitions=transitions, jump_events=policies.transitions, policy_steps=len(roles),
                    native_physics_substeps=10*len(roles), synthetic_timeout_checked=True, optimizer_updates=0)

    parser = argparse.ArgumentParser(check_arena_four_policies.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    report = check()
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)
    assert report['passed'], report


def check_arena_native_interface():
    """Compare the arena controller against the existing GPU action and observation path.

Only robot interface parity is checked; this is not field traversal acceptance.
"""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from sim2sim.rmuc2027_arena import (ArenaPlayback, build_model, CHECKPOINT,
        build_regional_model, regional_metadata)
    from sim2sim.step_playground import build_model as build_step_model
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    parser = argparse.ArgumentParser(check_arena_native_interface.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--terrain', choices=('plane', 'regions', 'steps'), default='plane')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    policy, saved = load_policy(args.checkpoint)
    if args.terrain == 'regions':
        saved = regional_metadata(saved)
    model = (build_step_model(saved) if args.terrain == 'steps' else
             build_regional_model(saved) if args.terrain == 'regions' else build_model(saved, arena=None))
    native = ArenaPlayback(model, saved)
    native.reset((0., 0., 0.))
    cfg = FudanWalkCfg()
    cfg.control = SimpleNamespace(**saved['control'])
    cfg.sim = SimpleNamespace(**{k: v for k, v in vars(cfg.sim).items() if not k.startswith('_')})
    cfg.sim.dt = saved['control_timing']['physics_dt']
    gpu = FudanEnv(1, randomized=False, cfg=cfg, reset_contract=saved['reset_contract'],
                   disturbances=from_record(saved['disturbances']))
    errors = dict(observation=0., torque=0., spring=0., policy=0.)
    try:
        action = gpu.action
        # 相同延迟、位置、速度和采样值；只比较控制实现，避免引擎轨迹分叉混入误差。
        native.delays.action_steps[:] = action.disturbances.action_steps.cpu()
        native.delays.sensor_steps[:] = action.disturbances.sensor_steps.cpu()
        native.delays.actions.zero_(); action.disturbances.actions.zero_()
        native.delays.action_head = action.disturbances.action_head = 0
        native.delays.sensors.copy_(action.disturbances.sensors.cpu())
        native.delays.sensor_head = action.disturbances.sensor_head
        native.pd_tick = action._pd_tick = 0
        rng = np.random.default_rng(20261115)
        with torch.inference_mode():
            for i in range(100):
                q = native.data.qpos.copy()
                q[native.q] += rng.uniform(-.1, .1, 6)
                rotation = rng.normal(size=4)
                q[3:7] = rotation / np.linalg.norm(rotation)
                v = rng.uniform(-2., 2., native.model.nv)
                native.data.qpos[:] = q; native.data.qvel[:] = v
                native.velocity[:] = rng.uniform(-3., 3., 6)
                native.last_action[:] = rng.uniform(-1., 1., 6)
                native.command[:] = rng.uniform([-.5, -.5, .22], [.5, .5, .35 if args.terrain == 'steps' else .30])
                gpu.env.sim.data.qpos[0] = torch.as_tensor(q, device=gpu.device)
                gpu.env.sim.data.qvel[0] = torch.as_tensor(v, device=gpu.device)
                action.sample_velocity[0] = torch.as_tensor(native.velocity, device=gpu.device)
                action._raw_actions[0] = torch.as_tensor(native.last_action, device=gpu.device)
                gpu.commands[0] = torch.as_tensor(native.command, device=gpu.device)
                gpu.env.sim.forward(); gpu.env.scene.update(dt=0.); gpu._update_state()
                sensed = native.sensors()
                native.delays.sample(torch.from_numpy(sensed[None]))
                action.disturbances.sample(action.sensor_frame())
                expected, _ = gpu.observations()
                actual = native.observation()
                errors['observation'] = max(errors['observation'], float(np.max(np.abs(actual - expected[0].cpu().numpy()))))
                history = rng.uniform(-1., 1., (1, 125)).astype(np.float32)
                a, _ = policy.act_inference(torch.from_numpy(actual[None]), torch.from_numpy(history))
                b, _ = policy.act_inference(expected.cpu(), torch.from_numpy(history))
                errors['policy'] = max(errors['policy'], float((a - b).abs().max()))
                requested = rng.uniform(-150., 150., 6).astype(np.float32)
                native.apply_controls(requested.clip(-native.normalization.clip, native.normalization.clip))
                action.process_actions(torch.as_tensor(requested[None], device=gpu.device))
                action.apply_actions()
                errors['torque'] = max(errors['torque'], float(np.max(np.abs(native.torque - action.torques[0].cpu().numpy()))))
                spring = gpu.env.sim.data.ctrl[0, action._spring_ids].cpu().numpy()
                errors['spring'] = max(errors['spring'], float(np.max(np.abs(native.data.ctrl[native.spring_ids] - spring))))
                assert native.pd_tick == action._pd_tick
        passed = max(errors.values()) < 3e-5
        report = dict(passed=passed, comparisons=100, errors=errors, timing=saved['control_timing'],
            checkpoint=str(args.checkpoint.resolve()), native_terrain=args.terrain,
            gpu_action_delay_steps=action.disturbances.action_steps.cpu().tolist(),
            gpu_sensor_delay_steps=action.disturbances.sensor_steps.cpu().tolist(),
            physics_steps=0, optimizer_updates=0,
            scope='Same-state observation/action/PD-hold/delay/spring parity against actual GPU implementation; not trajectory or field acceptance')
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))
        assert passed, errors
    finally:
        gpu.close()


def check_arena_performance():
    """Measure full-field physics and native viewer synchronization without learning."""
    import time

    import mujoco
    import numpy as np
    import torch

    from sim2sim.rmuc2027_arena import ARENA, CHECKPOINT, ArenaPlayback, ground_height, model_cache
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    parser = argparse.ArgumentParser(check_arena_performance.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--arena', type=Path, default=ARENA)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    policy, metadata = load_policy(CHECKPOINT)
    model = mujoco.MjModel.from_binary_path(str(model_cache(metadata, args.arena)))
    env = ArenaPlayback(model, metadata)
    env.reset((-5., -3., ground_height(model, -5., -3.)))
    poses = []
    times = []
    with torch.inference_mode():
        for _ in range(200):
            tick = time.perf_counter()
            obs = env.observation()
            action, _ = policy.act_inference(torch.from_numpy(obs[None]), torch.from_numpy(env.history[None]))
            env.step(action[0].numpy())
            times.append(time.perf_counter() - tick)
            poses.append(env.data.qpos.copy())
    report = dict(scope='Finite performance diagnostic, not behavior acceptance',
        simulated_seconds=2., physics_wall_seconds=sum(times), realtime_factor=2. / sum(times),
        policy_step_median_ms=float(np.median(times) * 1000),
        policy_step_p95_ms=float(np.percentile(times, 95) * 1000),
        ngeom=model.ngeom, arena=str(args.arena), optimizer_updates=0)
    np.savez_compressed(args.output / 'poses.npz', qpos=np.asarray(poses))
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    if args.viewer:
        from mujoco import viewer
        handle = viewer.launch_passive(model, env.data)
        try:
            handle.sync()
            sync = {}
            for name, state_only in [('full', False), ('state_only', True)]:
                values = []
                for _ in range(20):
                    tick = time.perf_counter()
                    handle.sync(state_only=state_only)
                    values.append(time.perf_counter() - tick)
                sync[name] = dict(median_ms=float(np.median(values) * 1000),
                                  p95_ms=float(np.percentile(values, 95) * 1000))
            report['viewer_sync'] = sync
            report['sync_speedup'] = sync['full']['median_ms'] / sync['state_only']['median_ms']
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            time.sleep(.2)
        finally:
            handle.close()
            time.sleep(.2)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def check_regional_native():
    """Regional native playback geometry/material/finite-state smoke check; no acceptance or learning."""
    import hashlib
    from types import SimpleNamespace

    import mujoco
    import numpy as np
    from PIL import Image
    import torch

    from sim2sim.rmuc2027_arena import (ArenaPlayback, REGIONAL_CHECKPOINT,
        build_regional_model, ground_height, regional_metadata)
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import height_map
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, section_dict
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    p = argparse.ArgumentParser(check_regional_native.__doc__)
    p.add_argument('--checkpoint', type=Path, default=REGIONAL_CHECKPOINT)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    torch.set_num_threads(1)
    policy, saved = load_policy(a.checkpoint)
    model = build_regional_model(saved)
    env = ArenaPlayback(model, regional_metadata(saved))
    terrain = SimpleNamespace(**saved['terrain'])
    axis, heights, spawns = height_map(terrain)
    ray = lambda x, y: ground_height(model, x, y, regional=True)
    spawn_error = max(abs(ray(x, y)-z) for x, y, z in spawns)
    angles = []
    for x, y, _ in spawns[4:8]:
        angles.append([float(np.degrees(np.arctan(ray(x+dx, y+dy)-ray(x+2*dx, y+2*dy))))
                       for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))])
    np.testing.assert_allclose(angles, np.repeat(np.linspace(*terrain.slope_degrees, 4)[:, None], 4, 1), atol=1e-5)
    assert spawn_error < 1e-6
    # 同一高度场节点逐点核对，防止上下翻转或世界原点偏移。
    rough_error = max(abs(ray(x, y)-heights[i, j]) for i, y in enumerate(axis) if y <= 0.
                      for j, x in enumerate(axis) if x >= 0.)
    assert rough_error < 1e-6, rough_error
    assert np.max(np.abs(model.geom_friction[:, 0]-.8)) < 1e-12
    recipe = json.loads((a.checkpoint.parent/'effective-training-config.json').read_text())
    assert section_dict(FudanWalkCfg().normalization) == recipe['normalization']
    cases, traces = [], {}
    terrain_id = model.body('terrain').id
    with torch.inference_mode():
        for name, xy in (('flat', (-4., 4.)), ('slope5', (.25, 4.)), ('slope10', (8.25, 4.)),
                         ('slope15', (.25, 12.)), ('slope20', (8.25, 12.)), ('rough', (4., -4.))):
            env.command[:] = (0., 0., .26)
            env.reset((*xy, ray(*xy)), yaw=0.)
            contacts, friction_error, rows = 0, 0., []
            for tick in range(300):
                # 停车一秒、行驶一秒、再停车一秒，只检查入口和数值稳定性。
                env.command[0] = .5 if 100 <= tick < 200 else 0.
                obs = env.observation()
                env.history[-19:-16] = obs[6:9]
                action, _ = policy.act_inference(torch.from_numpy(obs[None]), torch.from_numpy(env.history[None]))
                env.step(action[0].numpy())
                rows.append([env.data.time, *env.command, *env.data.qpos[:3], *env.data.qvel[:6]])
                for contact in env.data.contact:
                    if model.geom_bodyid[contact.geom1] == terrain_id or model.geom_bodyid[contact.geom2] == terrain_id:
                        contacts += 1
                        friction_error = max(friction_error, abs(float(contact.friction[0])-.8))
            assert contacts > 0 and friction_error < 1e-12
            traces[name] = np.asarray(rows)
            cases.append(dict(region=name, policy_steps=300, finite=True,
                contacts=contacts, friction_max_error=friction_error,
                final_position=env.data.qpos[:3].tolist()))
    np.savez_compressed(a.output/'traces.npz', **traces)
    env.command[:] = (0., 0., .26)
    env.reset((8.25, 4., ray(8.25, 4.)), yaw=0.)
    model.vis.global_.offwidth, model.vis.global_.offheight = 1200, 800
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    with mujoco.Renderer(model, width=1200, height=800) as renderer:
        for name, lookat, distance, elevation, azimuth in (
                ('terrain-overview', (0., 0., 0.), 37., -65., 90.),
                ('slope10-start', env.data.qpos[:3], 3.5, -25., 150.)):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = lookat, distance, elevation, azimuth
            renderer.update_scene(env.data, camera=cam, scene_option=opt)
            Image.fromarray(renderer.render().copy()).save(a.output/f'{name}.png')
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() == digest
    report = dict(passed=True, checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=digest,
        iterations=saved['iterations'], ngeom=model.ngeom, pyramid_face_angles_deg=angles,
        spawn_height_max_error_m=spawn_error, rough_grid_max_error_m=rough_error,
        normalization_matches_training=True, timing=saved['control_timing'],
        training_disturbances=saved['disturbances'], playback_disturbances=env.conditions.record(),
        cases=cases, physics_steps=6*301*env.decimation+env.decimation,
        optimizer_updates=0, formal_acceptance=False,
        scope='Native interactive entry smoke check only; not tracking/parking/fall acceptance')
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))
