"""Freeze Walk and evaluate the measured RMUC central opening on GPU."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_down.config import FudanDownCfg, SOURCE, SOURCE_SHA
from ct_mjlab.envs.chuanliantui.fudan_ppo_down.env import DownEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import section_dict, timing_record
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from .check import weight_sha

CASES = tuple(product((.5, 1., 1.5, 2.), (.26, .30, .35)))
RENDER_FPS = 50


def render(path, model, frames, result):
    model.vis.global_.offwidth = 800
    model.vis.global_.offheight = 448
    model.vis.headlight.ambient[:] = (.34, .34, .34)
    model.vis.headlight.diffuse[:] = (.55, .55, .55)
    colors = {'ground': (.23, .25, .28, 1.), 'floor': (.23, .25, .28, 1.),
              'approach': (.34, .48, .62, 1.), 'lip': (.96, .48, .13, 1.),
              'landing': (.28, .62, .46, 1.)}
    for geom in range(model.ngeom):
        item = model.geom(geom)
        if item.name.startswith('down_'):
            label = item.name.rsplit('_', 1)[-1]
            if label in colors:
                item.matid[:] = -1
                item.rgba[:] = colors[label]
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 115., -18., 3.55
    camera.lookat[:] = (float(frames[0, 0] + .94), float(frames[0, 1]), .37)
    try:
        with mujoco.Renderer(model, width=800, height=448) as renderer:
            writer = imageio_ffmpeg.write_frames(str(path), (800, 448), fps=RENDER_FPS,
                                                 codec='libx264', macro_block_size=8)
            writer.send(None)
            try:
                for index, qpos in enumerate(frames):
                    data.qpos[:] = qpos
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera)
                    frame = Image.fromarray(renderer.render())
                    text = ImageDraw.Draw(frame)
                    text.rectangle((8, 8, 465, 56), fill=(20, 24, 32))
                    text.text((18, 14), f"{result['model']}  |  {result['command_m_s']:.1f} m/s  |  "
                              f"height {result['height_command_m']:.2f} m  |  {index/RENDER_FPS:.2f}s",
                              fill='white')
                    text.text((18, 34), f"{result['outcome']}  |  GPU physics replay at 1x",
                              fill='white')
                    writer.send(np.asarray(frame))
            finally:
                writer.close()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(path), '-f', 'null', '-'],
                       check=True)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@torch.inference_mode()
def probe(name, path, cfg, device, output, additional_video):
    fingerprint = sha(path)
    policy, saved = load_policy(path, device=device)
    policy.requires_grad_(False)
    if saved['control_timing'] != timing_record(cfg) or json.dumps(
            saved['control'], sort_keys=True) != json.dumps(section_dict(cfg.control), sort_keys=True):
        raise ValueError(f'{name} checkpoint does not have the shared execution interface')
    weight_before = weight_sha(policy)
    nominal = replace(from_task_config(cfg), action_delay_ms=(15., 15.), sensor_delay_ms=(2., 2.))
    env = DownEnv(num_envs=len(CASES), cfg=cfg, randomized=False, device=device,
                  reset_contract=saved['reset_contract'], disturbances=nominal)
    try:
        env.terrain.terrain_types.fill_(1)
        env.terrain.terrain_levels.fill_(len(cfg.down.levels())-1)
        obs, _, history = env.reset()
        conditions = obs.new_tensor(CASES)
        commands = torch.zeros_like(env.commands)
        commands[:, 2] = conditions[:, 1]
        env.commands[:] = commands
        active = torch.ones(len(CASES), device=device, dtype=torch.bool)
        crossed_edge = torch.zeros_like(active)
        touched_low = torch.zeros_like(active)
        touched_floor = torch.zeros_like(active)
        field_exit = torch.zeros_like(active)
        reached_lip = torch.zeros_like(active)
        lane_exit = torch.zeros_like(active)
        flipped = torch.zeros_like(active)
        bottom = torch.zeros_like(active)
        closest = obs.new_full((len(CASES),), -float('inf'))
        maximum_approach_speed = torch.zeros_like(closest)
        largest_nonwheel = torch.zeros_like(closest)
        best_handoff = torch.zeros_like(closest)
        result = ['pending'] * len(CASES)
        last_frame = np.full(len(CASES), 400)
        frames = []
        first = env.env.sim.data.qpos.clone()
        depth = cfg.down.profile['landing_depth_m']
        low = cfg.down.profile['low_platform_m']
        length = cfg.down.profile['lip_thickness_m']
        for tick in range(800):
            if not tick % 2:
                frames.append(env.env.sim.data.qpos.cpu().numpy().copy())
            if tick == 50:
                env.commands[:, 0] = torch.where(active, conditions[:, 0], 0.)
                # History keeps the past command; update the current Actor frame only.
                obs[:, 6:9] = env.commands * obs.new_tensor(cfg.normalization.command)
            action, _ = policy.act_inference(obs, history)
            obs, critic, reward, done, info, history = env.step(action, auto_reset=False)
            assert all(x.isfinite().all() for x in (obs, action, critic, history, reward, env.env.sim.data.qpos,
                                                   env.env.sim.data.qvel))
            x, _ = env.wheel_section()
            gap = x.min(-1).values
            reached_lip |= active & (x.amax(-1) >= -length - .060)
            lane_exit |= info['down_lane_exit'] & active
            field_exit |= info['down_field_exit'] & active
            closest = torch.where(active, torch.maximum(closest, gap), closest)
            before_lip = active & (x.max(-1).values < -length + .02)
            maximum_approach_speed = torch.where(before_lip,
                torch.maximum(maximum_approach_speed, env.robot.data.root_link_lin_vel_w[:, 0]), maximum_approach_speed)
            crossed_edge |= active & (gap > .015)
            dual = crossed_edge & env.contacts.supported.all(-1) & ~env.contacts.side_contact
            both_on_low = dual & ((env.support_height - low).abs() < .025).all(-1)
            both_on_floor = dual & (env.support_height.abs() < .025).all(-1)
            touched_low |= both_on_low & active
            touched_floor |= both_on_floor & active
            bottom |= info['down_bottom_out'] & active
            flipped |= (env.gravity[:, 2] >= -.1) & active
            largest_nonwheel = torch.where(active, torch.maximum(largest_nonwheel, env.contacts.peak.amax(-1)),
                                           largest_nonwheel)
            best_handoff = torch.where(active, torch.maximum(best_handoff, env.handoff_ticks.float()), best_handoff)
            assert not (active & ~info['terrain_valid']).any()
            for idx in (active & done).nonzero().flatten().tolist():
                last_frame[idx] = tick // 2 + 1
                if bool(info['down_success'][idx]):
                    result[idx] = 'passed'
                elif bool(bottom[idx]):
                    result[idx] = 'drop_bottom_out'
                elif bool(lane_exit[idx]) or bool(field_exit[idx]):
                    result[idx] = 'lane_exit' if bool(lane_exit[idx]) else 'field_exit'
                elif bool(crossed_edge[idx]):
                    result[idx] = 'drop_fall' if bool(flipped[idx]) else 'handoff_unstable'
                elif bool(reached_lip[idx]):
                    result[idx] = 'lip_flip' if bool(flipped[idx]) else 'lip_block'
                else:
                    result[idx] = 'approach_fall' if bool(flipped[idx]) else 'approach_stall'
                active[idx] = False
            if not active.any():
                # Keep a short physical tail for review; no reset or pose correction.
                for tail in range(30):
                    if not tail % 2:
                        frames.append(env.env.sim.data.qpos.cpu().numpy().copy())
                    obs, critic, reward, _, _, history = env.step(
                        policy.act_inference(obs, history)[0], auto_reset=False, resample=False)
                    assert all(x.isfinite().all() for x in (obs, critic, reward, history, env.env.sim.data.qpos))
                break
        rows = []
        for i, (speed, height) in enumerate(CASES):
            outcome = result[i]
            if outcome == 'pending':
                outcome = ('handoff_unstable' if bool(crossed_edge[i]) else
                           'lip_block' if bool(reached_lip[i]) else 'approach_stall')
            rows.append(dict(model=name, command_m_s=speed, height_command_m=height, outcome=outcome,
                crossed_bar_zone=None, bar_zone_reason='No measured bars in this collision profile',
                reached_lip=bool(reached_lip[i]), approach_lane_exit=bool(lane_exit[i]),
                both_wheels_cleared_edge=bool(crossed_edge[i]), both_wheels_touched_low=bool(touched_low[i]),
                both_wheels_touched_floor=bool(touched_floor[i]),
                best_handoff_s=float(best_handoff[i]) * env.dt, bottom_out=bool(bottom[i]),
                peak_nonwheel_contact_N=float(largest_nonwheel[i]),
                max_slower_wheel_edge_relative_x_m=float(closest[i]),
                peak_approach_velocity_m_s=float(maximum_approach_speed[i]),
                final_evaluation_time_s=last_frame[i] / RENDER_FPS))
        assert weight_before == weight_sha(policy) and fingerprint == sha(path)
        trace = np.array(frames)
        # Keep the deepest-reaching case for each model and optionally one failure with a different signature.
        order = sorted(range(len(rows)), key=lambda i: (
            rows[i]['outcome'] == 'passed', rows[i]['both_wheels_touched_low'],
            rows[i]['bottom_out'],
            rows[i]['both_wheels_cleared_edge'], rows[i]['max_slower_wheel_edge_relative_x_m']), reverse=True)
        indices = [order[0]]
        if additional_video:
            other = next((i for i in order if rows[i]['outcome'] != rows[order[0]]['outcome']), None)
            if len(order) > 1:
                indices.append(order[-1] if other is None else other)
        for index in indices:
            row = rows[index]
            destination = output / f"{name}-{row['command_m_s']:.1f}ms-h{row['height_command_m']:.2f}-{row['outcome']}.mp4"
            render(destination, env.env.sim.mj_model, trace[:last_frame[index]+12, index], row)
            row['video'] = str(destination)
        return dict(checkpoint=str(path), checkpoint_sha256=fingerprint,
            iteration=saved['iterations'], source_wheel_model=saved['physical_wheel_model'],
            source_disturbances=saved['disturbances'], evaluated_wheel_model=env.wheel_physics_profile,
            evaluated_disturbances=nominal.record(), state_dict_sha256_before=weight_before,
            state_dict_sha256_after=weight_sha(policy), tested=len(rows),
            successes=sum(r['outcome'] == 'passed' for r in rows),
            failure_counts=dict(Counter(r['outcome'] for r in rows if r['outcome'] != 'passed')),
            finite_trajectories=len(rows), physics_substeps=env.contacts.total_ticks,
            per_world_constraint_peak=int(env.contacts.constraint_peak),
            global_contact_peak=int(env.contacts.global_contact_peak),
            initial_qpos=first.cpu().tolist(), cases=rows)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_file = args.output / 'baseline_probe_center.json'
    if result_file.exists():
        raise FileExistsError(result_file)
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError('Unexpected Walk source SHA')
    torch.set_num_threads(1)
    torch.manual_seed(1)
    cfg = FudanDownCfg()
    walk = probe('walk', SOURCE, cfg, args.device, args.output, additional_video=True)
    print(walk['failure_counts'], flush=True)
    with result_file.open('x') as stream:
        json.dump(dict(kind='down_frozen_gpu_probe', optimizer_updates=0, profile=cfg.down.profile,
            protocol=dict(stance_s=.5, horizon_s=8., handoff_s=cfg.down.handoff_s, rendering_fps=RENDER_FPS,
                brake='After both wheels clear the curb, ramp down at 0.8 m/s² to at most 0.45 m/s',
                baseline_plant='Common nominal Down fitted wheel plant, 0.8 friction, 15/2ms action/sensor delay',
                grid='12 matched conditions per policy, one deterministic initial condition per grid cell'),
            models={'walk': walk}), stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
