"""Frozen GPU Down → Walk evaluation and v4 landing diagnostics (zero training)."""
import argparse
from dataclasses import replace
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
import warp as wp

from ct_mjlab.envs.chuanliantui.fudan_ppo_down.config import FudanDownCfg, RECIPE, V4_RECIPE, V5_RECIPE, V6_RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V4_SOURCE, V4_SOURCE_SHA
from ct_mjlab.envs.chuanliantui.fudan_ppo_down.env import DownEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import timing_record
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.fudan_ppo_down.check import sha, weight_sha
from scripts.agent.fudan_ppo_down.probe_baselines import CASES, SOURCE as WALK, SOURCE_SHA as WALK_SHA
from scripts.agent.motion.assess import metrics_verdict

DOWN = Path(V4_SOURCE)
DOWN_SHA = V4_SOURCE_SHA
FIXED = [(3, 1, *case) for case in CASES]
CORE = list(product((3,), (1, 2), (1.5, 1.8), (.30, .35)))
HIGH = list(product((3,), (1, 2), (1.5, 1.8), (.26, .30, .35)))
LEVEL2 = [(2, 1, .95, .30), (2, 2, .95, .30), (2, 2, .95, .35)]
WALK_TARGET = .45
POLICY_DT = .01
PHYSICS_DT = .001
DOWN_LIMIT = 800
CRUISE_TICKS = 100
PARK_TICKS = 200
HANDOFF_TICKS = 50
SMOKE_SETTLE_TICKS = 8
RAMP_TICKS = 50


def write_json(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


class LandingProbe:
    """Track actual GPU wheel support and the first loaded nonwheel contact each 1 ms."""

    def __init__(self, env, cases):
        self.env = env
        scene, sim = env.env.scene, env.env.sim
        self.wheels = scene['step_wheels']
        self.nonwheel = [scene[name] for name in ('step_base', 'step_legs')]
        self.names = [name for sensor in self.nonwheel for name in sensor.primary_names]
        self.origin = env.terrain.env_origins.clone()
        self.origin[:, 0] += env.edge_from_spawn
        self.origin[:, 2] = 0.
        self.depth = env.geometry[env.terrain.terrain_levels, 3, None]
        self.half_width = env.cfg.down.profile['width_m'] * .5
        self.index = torch.arange(len(cases), device=env.device)
        # Column 0 retains pre-lip scratches; column 1 follows Down's bottom-out definition.
        self.first_contact = torch.zeros((len(cases), 2, len(self.names)), device=env.device)
        self.contact_pos = torch.zeros((*self.first_contact.shape, 3), device=env.device)
        self.contact_state = torch.zeros((len(cases), 2, 5), device=env.device)
        self.contacts_seen = torch.zeros((len(cases), 2), dtype=torch.bool, device=env.device)
        self.active = torch.ones(len(cases), dtype=torch.bool, device=env.device)
        self.first_on_floor_x = torch.full((len(cases), 2), float('inf'), device=env.device)
        self.first_on_floor_tick = torch.zeros(len(cases), dtype=torch.long, device=env.device)
        self.floor_streak = torch.zeros_like(self.first_on_floor_tick)
        self.floor_ticks = torch.zeros_like(self.first_on_floor_tick)
        self.substep = 0

        data, model = sim.wp_data, sim.mj_model
        self.geom = wp.to_torch(data.contact.geom)
        self.world = wp.to_torch(data.contact.worldid)
        self.friction = wp.to_torch(data.contact.friction)
        self.count = wp.to_torch(data.nacon)
        self.geom_body = torch.as_tensor(model.geom_bodyid, device=env.device)
        self.terrain_body = model.body('terrain').id
        wheel_bodies = env.wheel_ids
        self.wheel_body = torch.isin(self.geom_body, wheel_bodies)
        self.mu_counts = torch.zeros_like(self.first_on_floor_tick)
        self.mu_range = [1., 0.]

    def wheel_edge(self, y):
        return self.env.second_edge_x(y)

    def update(self, original):
        force = original()
        env = self.env
        self.substep += 1
        qpos, qvel = env.env.sim.data.qpos, env.env.sim.data.qvel
        magnitudes = torch.cat([sensor.data.force.norm(dim=-1) for sensor in self.nonwheel], dim=1)
        positions = torch.cat([sensor.data.pos for sensor in self.nonwheel], dim=1)
        hot = magnitudes > env.cfg.down.contact_threshold_N
        observed = self.active & hot.any(-1)
        first = torch.stack((observed, observed & env.contacts.downstream_hit), dim=1) & ~self.contacts_seen
        self.first_contact.copy_(torch.where(first[:, :, None] & hot[:, None], magnitudes[:, None], self.first_contact))
        relative = positions - self.origin[:, None]
        self.contact_pos.copy_(torch.where(first[:, :, None, None], relative[:, None], self.contact_pos))
        w, x, y, z = qpos[:, 3:7].unbind(-1)
        pitch = (2 * (w * y - z * x)).clamp(-1, 1).asin().rad2deg()
        state = torch.stack((qpos[:, 0] - self.origin[:, 0], qpos[:, 2], pitch,
                             qvel[:, 2], torch.full_like(pitch, self.substep * PHYSICS_DT)), dim=1)
        self.contact_state.copy_(torch.where(first[:, :, None], state[:, None], self.contact_state))
        self.contacts_seen |= first

        wheels = self.wheels.data
        loaded = (wheels.found > 0) & (wheels.force.norm(dim=-1) > env.cfg.down.contact_threshold_N)
        top_floor = (loaded & (wheels.normal[..., 2].abs() > .7) &
                     (wheels.pos[..., 2].abs() <= .015)).reshape(len(self.index), 2, 4).any(-1)
        wx, wy = env.wheel_section()
        past = (wx > self.wheel_edge(wy) + .015) & (wy.abs() <= self.half_width)
        clean = (self.active & past.all(-1) & top_floor.all(-1) & ~env.contacts.side_contact &
                 ~(env.contacts.step_contact if env.stage1 else self.contacts_seen[:, 1]) & ~env.ray_failed)
        new_landing = clean & (self.first_on_floor_tick == 0)
        self.first_on_floor_x.copy_(torch.where(new_landing[:, None], wx, self.first_on_floor_x))
        self.first_on_floor_tick.copy_(torch.where(new_landing, self.substep, self.first_on_floor_tick))
        self.floor_streak.copy_(torch.where(clean, self.floor_streak + 1, 0))
        self.floor_ticks += clean
        return force

    def sample_friction(self):
        n = int(self.count.max())
        geom = self.geom[:n].long()
        terrain = self.geom_body[geom.clamp_min(0)] == self.terrain_body
        wheel = self.wheel_body[geom.clamp_min(0)]
        world = self.world[:n].long()
        keep = (geom >= 0).all(-1) & terrain.any(-1) & wheel.any(-1) & self.active[world]
        observed = self.friction[:n, :2][keep]
        if observed.numel():
            self.mu_counts += torch.bincount(world[keep], minlength=len(self.index))
            self.mu_range[0] = min(self.mu_range[0], float(observed.min()))
            self.mu_range[1] = max(self.mu_range[1], float(observed.max()))


def ground_gate(probe, wx, wy):
    env = probe.env
    # The entire 10 ms beat must have top-face support on both wheels.
    return ((probe.floor_ticks == round(POLICY_DT / PHYSICS_DT)) &
            (wx > probe.wheel_edge(wy) + .015).all(-1) &
            (env.support_height.abs() <= .005).all(-1) & ~env.ray_failed)


def step_fields(env, probe, applied, dual_floor, conditions, gate_ticks, walking):
    wx, wy = env.wheel_section()
    vel = env.robot.data.root_link_lin_vel_w
    pitch = env.gravity[:, 0].clamp(-1., 1.).asin().rad2deg()
    roll = torch.atan2(-env.gravity[:, 1], -env.gravity[:, 2]).rad2deg()
    root_x = env.position[:, 0] - probe.origin[:, 0]
    return dict(cmd_x=applied[:, 0], cmd_height=applied[:, 2], vx=vel[:, 0],
                err_x=vel[:, 0]-applied[:, 0], vx_body=env.linear[:, 0],
                horizontal_speed=vel[:, :2].norm(dim=-1), yaw_rate=env.angular[:, 2],
                root_x=root_x, root_z=env.position[:, 2], height=env.height,
                horizontal_speed_substep_peak=env.contacts.step_speed_peak,
                roll=roll, pitch=pitch, vz=vel[:, 2], wheel_x=wx, wheel_y=wy,
                second_edge_x=probe.wheel_edge(wy), support_height=env.support_height,
                wheel_supported=env.contacts.supported, floor=dual_floor,
                ground_substeps=probe.floor_ticks,
                v2_window_ticks=env.v2_handoff_ticks if env.final_floor_handoff else env.handoff_ticks,
                formal_window_ticks=gate_ticks, walk=walking,
                nonwheel_contact_seen=probe.contacts_seen[:, 0], bottom_out_seen=probe.contacts_seen[:, 1],
                **{f'gate_{key}': value for key, value in conditions.items()})


@torch.inference_mode()
def rollout(cfg, down, walk, resets, cases, mode, device, *, retain_frames=False, height_profiles=None,
            report_indices=None):
    torch.manual_seed(1)
    nominal = replace(from_task_config(cfg), action_delay_ms=(15., 15.), sensor_delay_ms=(2., 2.))
    env = DownEnv(num_envs=len(cases), cfg=cfg, randomized=False, device=device,
                  reset_contract=resets, disturbances=nominal)
    try:
        sim = env.env.sim
        env.env.cfg.auto_reset = False
        sim.model.geom_friction[..., 0] = .8
        sim.mj_model.geom_friction[:, 0] = .8
        assert torch.all(sim.model.geom_friction[..., 0] == .8)
        env.terrain.terrain_levels.copy_(env.episode_steps.new_tensor([c[0] for c in cases]))
        env.terrain.terrain_types.copy_(env.episode_steps.new_tensor([c[1] for c in cases]))
        env.reset_idx(torch.arange(len(cases), device=device))
        indices = list(range(len(cases))) if report_indices is None else report_indices
        selected = env.episode_steps.new_tensor(indices)
        if mode == 'forced':
            # The two .35 m routes use the original fixed-matrix row's warm-up command.
            env.commands[indices[1]] = env.commands[indices[0]]
        probe = LandingProbe(env, cases)
        fifo = env.action.disturbances
        assert (fifo.action_steps == 15).all() and (fifo.sensor_steps == 2).all()
        speed_height = env.commands.new_tensor([c[2:] for c in cases])
        scale = env.commands.new_tensor(cfg.normalization.command)
        first_edge = torch.zeros_like(probe.first_on_floor_tick)
        second_edge = torch.zeros_like(first_edge)
        historical = torch.zeros_like(first_edge)
        stop_tick = torch.zeros_like(first_edge)
        gate_ticks = torch.zeros_like(first_edge)
        best_gate = torch.zeros_like(first_edge)
        switch_tick = torch.zeros_like(first_edge)
        verified_switch = torch.zeros_like(probe.active)
        height_at_switch = torch.zeros_like(speed_height[:, 1])
        smoke_ramp = torch.zeros_like(probe.active)
        if height_profiles:
            smoke_ramp[selected[0]] = True
            probe.active[:] = False
            probe.active[selected] = True
        trace, frames = [], []
        conditions = {}
        historical_gate = None
        update_handoff = env.update_handoff
        contact_update = env.contacts.update

        def observe_handoff(clean, velocity, acceleration, terminated, **floor_kwargs):
            nonlocal conditions, historical_gate
            conditions = env.handoff_conditions(velocity, acceleration, cfg.down)
            result = update_handoff(clean, velocity, acceleration, terminated, **floor_kwargs)
            if env.final_floor_handoff:
                return result
            # Retain the v2 score while leaving all physical terminations in done.
            historical_gate = result
            return torch.zeros_like(historical_gate)

        def unexpected_reset(_ids):
            raise RuntimeError('Automatic reset would invalidate continuous handoff')

        with patch.object(env, 'update_handoff', side_effect=observe_handoff), \
             patch.object(env, 'reset_idx', side_effect=unexpected_reset), \
             patch.object(env.contacts, 'update', side_effect=lambda: probe.update(contact_update)):
            obs, _, _, warm_done, _, history = env.step(torch.zeros_like(env.action.raw_action),
                                                        auto_reset=False, resample=True)
            if warm_done.any():
                raise RuntimeError('Terminal during initial zero-action beat')
            initial_qpos = sim.data.qpos.cpu().tolist()
            env.commands[:, :2] = 0.
            env.commands[:, 2] = speed_height[:, 1]
            limit = DOWN_LIMIT if mode == 'diagnose' else DOWN_LIMIT + CRUISE_TICKS + PARK_TICKS
            for tick in range(limit):
                if retain_frames and tick % 2 == 0:
                    frames.append(sim.data.qpos.cpu().numpy().copy())
                walking = (switch_tick > 0) & probe.active
                first_walk = walking & (switch_tick == tick)
                if tick == 50:
                    env.commands[:, 0] = speed_height[:, 0]
                if walking.any():
                    elapsed = tick - switch_tick
                    env.commands[walking, 0] = torch.where(elapsed[walking] < CRUISE_TICKS, WALK_TARGET, 0.)
                    ramp = walking & (smoke_ramp if mode == 'forced' else (height_at_switch > .30))
                    fraction = (elapsed[ramp] / RAMP_TICKS).clamp(0., 1.)
                    smooth = fraction.square() * (3. - 2. * fraction)
                    env.commands[ramp, 2] = height_at_switch[ramp] + (.30 - height_at_switch[ramp]) * smooth
                    # Change only current command slots. Sensor observations and older frames survive.
                    obs[walking, 6:9] = env.commands[walking] * scale
                    history[walking, -19:-16] = obs[walking, 6:9]
                if tick == 50:
                    obs[:, 6:9] = env.commands * scale
                applied = env.commands.clone()
                env.observe_reflex(obs,history,enabled=probe.active & ~walking)
                action, _ = down.act_inference(obs, history)
                if walking.any():
                    action[walking], _ = walk.act_inference(obs[walking], history[walking])
                if first_walk.any():
                    old_history = history[first_walk, 25:].clone()
                    old_heads = fifo.action_head, fifo.sensor_head
                    old_ticks = env.episode_steps[first_walk].clone()
                    buffers = fifo.actions.data_ptr(), fifo.sensors.data_ptr()
                    # A 15 ms actuator delay exceeds this full policy beat.
                    old_pending = fifo.actions[(fifo.action_head - 5) % len(fifo.actions), first_walk].clone()
                probe.floor_ticks.zero_()
                obs, _, _, done, info, history = env.step(action.masked_fill(~probe.active[:, None], 0.),
                                                          auto_reset=False, resample=True)
                if first_walk.any():
                    substeps = round(POLICY_DT / PHYSICS_DT)
                    assert history.shape == (len(cases), 125)
                    assert torch.equal(history[first_walk, :100], old_history)
                    assert buffers == (fifo.actions.data_ptr(), fifo.sensors.data_ptr())
                    assert fifo.action_head == (old_heads[0] + substeps) % len(fifo.actions)
                    assert fifo.sensor_head == (old_heads[1] + substeps) % len(fifo.sensors)
                    assert torch.equal(env.episode_steps[first_walk], old_ticks + 1)
                    assert torch.equal(env.action._control_actions[first_walk], old_pending)
                    verified_switch |= first_walk
                if tick % 25 == 0:
                    probe.sample_friction()
                if not info['terrain_valid'][probe.active].all():
                    raise RuntimeError('Terrain ray missing in active rollout')
                wx, wy = env.wheel_section()
                first_edge = torch.where(probe.active & (first_edge == 0) & (wx > .015).all(-1),
                                         tick+1, first_edge)
                second_edge = torch.where(probe.active & (first_edge > 0) & (second_edge == 0) &
                                          (wx > probe.wheel_edge(wy) + .015).all(-1), tick+1, second_edge)
                floor = ground_gate(probe, wx, wy) & probe.active
                formal_success = info['down_success']
                if env.final_floor_handoff:
                    historical_gate = info['down_v2_reached']
                    # The training success ends Down only. Physical failure still ends this evaluation.
                    done = done & ~formal_success
                    gate_ticks = torch.where(walking, 0, info['down_handoff_ticks'])
                else:
                    stable = floor & ~done & ~walking & (second_edge > 0) & ~probe.contacts_seen[:, 1]
                    for allowed in conditions.values():
                        stable &= allowed
                    gate_ticks = torch.where(stable, gate_ticks + 1, 0)
                historical = torch.where(probe.active & ~walking & historical_gate & (historical == 0),
                                         tick+1, historical)
                best_gate = torch.maximum(best_gate, gate_ticks)
                if mode != 'diagnose':
                    ready = formal_success if env.final_floor_handoff else gate_ticks >= HANDOFF_TICKS
                    if mode == 'forced':
                        ready = (floor & conditions['upright'] & conditions['vertical_speed'] &
                                 (probe.floor_streak >= round(SMOKE_SETTLE_TICKS * POLICY_DT / PHYSICS_DT)))
                    switch = (probe.active & ready & (switch_tick == 0) & (tick+1 <= DOWN_LIMIT)
                              & ~done & (~probe.contacts_seen[:, 1] | env.stage1))
                    height_at_switch[switch] = applied[switch, 2]
                    switch_tick = torch.where(switch, tick+1, switch_tick)

                fields = step_fields(env, probe, applied, floor, conditions, gate_ticks, walking)
                fields['downstream_hit'] = info['down_bottom_out']
                fields['physical_done'] = done
                if env.final_floor_handoff:
                    fields['production_final_floor'] = info['down_on_final_floor']
                    fields['production_handoff_success'] = formal_success
                fields['lane_exit'] = info['down_lane_exit']
                fields['field_exit'] = info['down_field_exit']
                fields['timeout'] = info['time_outs']
                trace.append({name: value.cpu().numpy().copy() for name, value in fields.items()})
                deadline = ((switch_tick == 0) & (tick+1 >= DOWN_LIMIT)) | (
                    walking & (tick+1 - switch_tick >= CRUISE_TICKS + PARK_TICKS))
                ended = probe.active & (done | deadline)
                stop_tick[ended] = tick+1
                probe.active &= ~ended
                if not probe.active.any():
                    break
        assert (stop_tick[selected] > 0).all()
        assert ((switch_tick == 0) | verified_switch).all()
        assert (probe.mu_counts[selected] > 0).all() and np.allclose(probe.mu_range, .8, atol=1e-6, rtol=0)
        assert not env.contacts.capacity_overflow.any()

        rows = []
        for i in indices:
            level, spawn, speed, height = cases[i]
            steps = {key: np.stack([sample[key][i] for sample in trace[:int(stop_tick[i])]])
                     for key in trace[0]}
            assert all(np.isfinite(v).all() for v in steps.values())
            events = []
            for force, position, state in zip(probe.first_contact[i].tolist(), probe.contact_pos[i].tolist(),
                                              probe.contact_state[i].tolist(), strict=True):
                if not any(force):
                    events.append(None)
                    continue
                names = ('root_x_m', 'root_z_m', 'pitch_deg', 'vz_m_s', 'time_s')
                impact = dict(zip(names, state, strict=True))
                impact['drop_by_root_x'] = 1 if state[0] < .6 else 2
                impact['time_s'] = round(impact['time_s'] - POLICY_DT, 6)
                impact['contacts'] = [dict(body=name.split('/')[-1], force_N=f, point_m=pos)
                                      for name, f, pos in zip(probe.names, force, position, strict=True) if f > 0]
                events.append(impact)
            first_contact, impact = events
            landing_tick = int(probe.first_on_floor_tick[i])
            landing_x = probe.first_on_floor_x[i].tolist() if landing_tick else None
            row = dict(level=level, spawn='before' if spawn == 1 else 'middle', speed_m_s=speed,
                       height_m=height, generalization=speed == 2., first_edge_tick=int(first_edge[i]),
                       second_edge_tick=int(second_edge[i]), historical_v2_tick=int(historical[i]),
                       switch_tick=int(switch_tick[i]), queue_verified=bool(verified_switch[i]),
                       max_formal_window_ticks=int(best_gate[i]), stop_tick=int(stop_tick[i]),
                       first_nonwheel_contact=first_contact, impact=impact,
                       bottom_out=bool(steps['downstream_hit'].any()), stage1=env.stage1,
                       floor_landing_time_s=(landing_tick * PHYSICS_DT - POLICY_DT) if landing_tick else None,
                       floor_landing_tick_ms=landing_tick, floor_landing_wheel_x_m=landing_x,
                       floor_landing_from_second_edge_m=(min(landing_x) - float(probe.depth[i, 0]))
                       if landing_x else None,
                       floor_landing_wheels_from_second_edge_m=[x-float(probe.depth[i, 0]) for x in landing_x]
                       if landing_x else None)
            if mode == 'forced':
                row['height_profile'] = height_profiles[i]
            rows.append((row, steps))
        telemetry = dict(initial_qpos=[initial_qpos[i] for i in indices], worlds_in_batch=len(cases),
                         report_indices=indices, gpu_device=torch.cuda.get_device_name(device),
                         contact_friction_range=probe.mu_range,
                         wheel_ground_solver_samples=[int(probe.mu_counts[i]) for i in indices],
                         delays_ms=[15, 2], physics_dt_s=PHYSICS_DT, policy_dt_s=POLICY_DT,
                         optimizer_updates=0, auto_reset=False, contact_peak=int(env.contacts.global_contact_peak),
                         constraint_peak=int(env.contacts.constraint_peak))
        return rows, telemetry, np.asarray(frames), sim.mj_model
    finally:
        env.close()


def speed_stats(errors, oscillations):
    if not len(errors):
        return None
    fast = int((errors > .25).sum())
    slow = int((errors < -.25).sum())
    return dict(ticks=len(errors), too_fast_ticks=fast, too_slow_ticks=slow, too_fast_fraction=fast/len(errors),
                too_slow_fraction=slow/len(errors), rms_m_s=float(np.sqrt(np.mean(errors**2))),
                median_m_s=float(np.median(errors)), excursions=oscillations)


def excursions(errors):
    # Require 30 ms continuously outside the band and ignore neutral gaps.
    labels = np.where(errors > .25, 1, np.where(errors < -.25, -1, 0))
    starts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    polarity = [int(labels[a]) for a, b in zip(starts[:-1], starts[1:]) if b-a >= 3 and labels[a]]
    reversals = sum(a != b for a, b in zip(polarity[:-1], polarity[1:]))
    return dict(reversals=reversals, repeated_oscillation=reversals >= 2)


def diagnostic_details(row, trace):
    start = row['first_edge_tick']
    if start:
        errors = trace['err_x'][start-1:]
        row['post_lip_speed'] = speed_stats(errors, excursions(errors))
    else:
        row['post_lip_speed'] = None
    times = (np.arange(row['stop_tick'])+1) * POLICY_DT
    if row['impact']:
        event = row['impact']
        # Ten strictly preceding 100 Hz samples. Shift the 10 ms initialization beat.
        before = (times >= event['time_s']-.100-1e-7) & (times < event['time_s']-1e-7)
        event['previous_100_ms'] = dict(t_s=times[before].tolist(), **{
            key: trace[key][before].tolist() for key in
            ('root_x', 'root_z', 'height', 'pitch', 'vz', 'wheel_supported', 'support_height')})
    row['trace_100hz'] = dict(t_s=times.tolist(), **{key: v.tolist() for key, v in trace.items()})


def walk_score(row, trace):
    switch = row['switch_tick']
    if not switch:
        row.update(post_walk=None, passed=False)
        return
    last_down = switch - 1
    row['switch_evidence'] = dict(ground_substeps=int(trace['ground_substeps'][last_down]),
        support_height_m=trace['support_height'][last_down].tolist(),
        wheel_x_m=trace['wheel_x'][last_down].tolist(),
        second_edge_x_m=trace['second_edge_x'][last_down].tolist(),
        formal_window_ticks=int(trace['formal_window_ticks'][last_down]),
        nonwheel_contact_seen=bool(trace['nonwheel_contact_seen'][last_down]),
        bottom_out_seen=bool(trace['bottom_out_seen'][last_down]),
        previous_vx_world_m_s=float(trace['vx'][last_down]), previous_cmd_x_m_s=float(trace['cmd_x'][last_down]))
    end = switch + CRUISE_TICKS + PARK_TICKS
    cruise = slice(switch, switch + CRUISE_TICKS)
    park = slice(end-100, end)
    walk = slice(switch, end)
    complete = row['stop_tick'] == end and not trace['physical_done'][walk].any()
    def metric(values, window, reduce):
        samples = values[window]
        return float(reduce(samples)) if len(samples) else None

    # World x is the course diagnostic; use body-forward vx for the shared metric.
    vx_mae = metric(np.abs(trace['vx_body'] - WALK_TARGET), cruise, np.mean)
    yaw_mae = metric(np.abs(trace['yaw_rate']), cruise, np.mean)
    parking_peak = metric(trace['horizontal_speed'], park, np.max) if complete else None
    pitch_peak = metric(np.abs(trace['pitch']), walk, np.max)
    roll_peak = metric(np.abs(trace['roll']), walk, np.max)
    # Also enforce the substep speed peak in the parking window when provided.
    if complete:
        parking_peak = max(parking_peak, float(trace['horizontal_speed_substep_peak'][park].max()))
    verdict = metrics_verdict(vx_mae=vx_mae, yaw_mae=yaw_mae, horizontal_peak=parking_peak,
                              pitch_peak=pitch_peak, complete=complete, parking=True)
    posture_ok = roll_peak is not None and pitch_peak is not None and max(roll_peak, pitch_peak) <= 5.
    ground_ok = bool(complete and trace['floor'][park].all())
    command_ok = bool(complete and np.allclose(trace['cmd_x'][cruise], WALK_TARGET, rtol=0., atol=1e-6)
                      and (trace['cmd_x'][switch+CRUISE_TICKS:end] == 0).all())
    row['post_walk'] = dict(vx_mae_m_s=vx_mae, vx_world_x_mae_m_s=metric(
        np.abs(trace['vx']-WALK_TARGET), cruise, np.mean), yaw_mae_rad_s=yaw_mae,
        parking_last_1s_horizontal_peak_m_s=parking_peak, roll_peak_deg=roll_peak, pitch_peak_deg=pitch_peak,
        posture_ok=posture_ok, final_dual_support=ground_ok, complete=complete, command_ok=command_ok,
        cruise_ticks=len(trace['vx'][cruise]), parking_ticks=len(trace['vx'][switch+CRUISE_TICKS:end]),
        start_height_cmd_m=float(trace['cmd_height'][switch]), end_height_cmd_m=float(trace['cmd_height'][-1]),
        max_wheel_x_m=float(trace['wheel_x'][walk].max()),
        shared_criteria=verdict)
    row['passed'] = bool(verdict['passed'] and posture_ok and ground_ok and command_ok and row['queue_verified']
                         and row['first_edge_tick'] and row['second_edge_tick'] and (row['impact'] is None or row.get('stage1', False)))


def counts(rows):
    def total(key):
        return sum(bool(row[key]) for row in rows)
    n = len(rows)
    landed = sum(row['floor_landing_tick_ms'] > 0 and (row['impact'] is None or row.get('stage1', False)) for row in rows)
    result = dict(cases=n, first_edge=total('first_edge_tick'), second_edge=total('second_edge_tick'),
                  downstream_bottom_out=total('bottom_out'), any_nonwheel_contact=total('first_nonwheel_contact'),
                  v2_gate=total('historical_v2_tick'), clean_floor_landing=landed, clean_floor_landing_rate=landed/n)
    if 'passed' in rows[0]:
        result.update(switches=total('switch_tick'), completed_walk=sum(bool(row['post_walk'] and
                      row['post_walk']['complete']) for row in rows), passed=total('passed'), pass_rate=total('passed')/n)
    if 'passed_within_length' in rows[0]:
        result.update(passed_within_length=total('passed_within_length'),
                      pass_rate_within_length=total('passed_within_length')/n)
    return result


def plot_diagnostics(path, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    comparisons = [('Level 3 fixed: cleared, no bottom-out', [r for r in groups['level3_fixed']['cases']
                   if r['first_edge_tick'] and not r['bottom_out']]),
                   ('Level 3 fixed: bottom-out', [r for r in groups['level3_fixed']['cases'] if r['bottom_out']]),
                   ('Level 3 high speed', groups['level3_highspeed']['cases']),
                   ('Level 2 historical v2 gate then bottom-out', groups['level2_prior_v2']['cases'])]
    fig, axes = plt.subplots(4, 3, figsize=(15, 12))
    for axis, (title, rows) in zip(axes, comparisons, strict=True):
        for i, row in enumerate(rows):
            start = row['first_edge_tick']
            if not start:
                continue
            trace = row['trace_100hz']
            sl = slice(start-1, None)
            t = np.array(trace['t_s'][sl]) - start * POLICY_DT
            color = plt.cm.tab20(i % 20)
            label = f"{row['spawn'][0].upper()} {row['speed_m_s']:g}/{row['height_m']:.2f}"
            axis[0].plot(t, trace['vx'][sl], color=color, label=label, lw=1)
            axis[0].plot(t, trace['cmd_x'][sl], color=color, linestyle=':', lw=.85)
            axis[1].plot(t, trace['err_x'][sl], color=color, lw=1)
            axis[2].plot(t, trace['root_z'][sl], color=color, lw=1)
            if row['impact']:
                event = row['impact']
                axis[2].plot(event['time_s'] - start*POLICY_DT, event['root_z_m'], 'x', color=color)
        axis[0].legend(fontsize=6, ncol=2, loc='best')
        axis[0].set_ylabel(title, fontsize=9)
        axis[1].axhspan(-.25, .25, alpha=.12, color='teal')
        for ax, name in zip(axis, ('vx solid / command dotted (m/s)', 'Signed vx error (m/s)',
                                   'World base height (m), × first contact'), strict=True):
            ax.set_title(name, fontsize=10)
            ax.set_xlabel('Seconds from both wheels crossing first edge')
            ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render(path, model, frames, row):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    width, height = 960, 540
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 103., -17., 2.8
    fps = 50
    font = ImageFont.load_default(size=21)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec='libx264', macro_block_size=2)
        writer.send(None)
        try:
            for k, qpos in enumerate(frames[:math.ceil(row['stop_tick']/2)]):
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)  # Only renders recorded GPU poses, with no CPU integration.
                camera.lookat[:] = (qpos[0] + .20, qpos[1], .28)
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                walking = 2*k >= row['switch_tick']
                elapsed = 2*k - row['switch_tick']
                title = 'DOWN' if not walking else ('WALK  /  CRUISE' if elapsed < CRUISE_TICKS else 'WALK  /  STOP')
                draw.rectangle((14, 14, 495, 89), fill=(19, 23, 30))
                draw.text((25, 22), f'{title}   {k/fps:.2f} s', font=font, fill='white')
                draw.text((25, 53), f"Forced smoke  |  {row['height_profile']}", font=font, fill='white')
                writer.send(np.asarray(frame))
        finally:
            writer.close()
    check = subprocess.run([ffmpeg, '-nostdin', '-v', 'info', '-xerror', '-i', str(path), '-f', 'null', '-'],
                           capture_output=True, text=True, check=True)
    frames_decoded = [int(n) for n in re.findall(r'frame=\s*(\d+)', check.stderr)]
    if not frames_decoded or frames_decoded[-1] != math.ceil(row['stop_tick']/2) or '50 fps' not in check.stderr:
        raise RuntimeError(f'Video decode audit failed: {path}')
    return dict(name=path.name, fps=fps, decoded_frames=frames_decoded[-1], sha256=sha(path))


def frozen(path, expected, device):
    before = sha(path)
    if expected is not None and before != expected:
        raise ValueError(f'Unexpected SHA-256 for {path}')
    policy, saved = load_policy(path, device=device)
    policy.requires_grad_(False)
    return policy, saved, dict(path=str(path), checkpoint_sha256_before=before,
                               weights_sha256_before=weight_sha(policy))


def save_walk_trace(group, index, row, trace, trace_archive):
    walk_score(row, trace)
    prefix = f'{group}/{index:02d}'
    row['trace_prefix'] = prefix
    for name, samples in trace.items():
        trace_archive[f'{prefix}/{name}'] = samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--down-checkpoint', type=Path, default=DOWN)
    parser.add_argument('--walk-checkpoint', type=Path, default=WALK)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--matrix', choices=('fixed', 'core', 'both'), default='both')
    parser.add_argument('--group', choices=('both', 'real', 'forced'), default='both')
    parser.add_argument('--render', action='store_true', help='Write two height-comparison videos from forced smoke')
    parser.add_argument('--diagnose', action='store_true', help='Run the three historical v4 batches and plot instead')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    is_v4 = args.down_checkpoint.resolve() == DOWN.resolve()
    filename = 'diag_v4.json' if args.diagnose else ('handoff_v4_smoke.json' if is_v4 else 'handoff.json')
    if (args.output/filename).exists():
        parser.error(f'{args.output/filename} already exists')
    if args.render and (args.diagnose or args.group == 'real'):
        parser.error('--render requires the forced group')
    if args.diagnose and args.down_checkpoint.resolve() != DOWN.resolve():
        parser.error('--diagnose uses the frozen v4 checkpoint')
    torch.set_num_threads(1)

    down, down_saved, down_audit = frozen(args.down_checkpoint, DOWN_SHA if is_v4 else None, args.device)
    recipe = down_saved.get('training_recipe', {}).get('down', {}).get('version')
    if recipe not in (RECIPE, V4_RECIPE, V5_RECIPE, V6_RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE):
        raise ValueError(f'Unsupported Down evaluation recipe: {recipe}')
    cfg = FudanDownCfg(recipe=recipe)
    # Preserve v4's warm-up distribution and 8 s historical comparison horizon.
    cfg.down.approach_speed_min_m_s = .35
    cfg.commands.velocity_initial = cfg.commands.velocity_max = 1.3
    cfg.down.stall_timeout_s = 0.
    if recipe != V4_RECIPE:
        cfg.down.approach_height_range_m = (.24, .35)
    if down_saved.get('task') != 'fudan_ppo_down' or down_saved['control_timing'] != timing_record(cfg):
        raise ValueError('Down checkpoint task/control timing differs')
    walks = None
    audits = [(down, down_audit)]
    groups = {}
    traces = {}
    if args.diagnose:
        historical_high = list(product((2, 3), (1, 2), (1.5, 1.8), (.26, .30, .35)))
        historical_regular = list(product(range(4), (1, 2), (.35, .65, .95, 1.25), (.24, .27, .30, .35)))
        for name, batch, selected in (('level3_fixed', FIXED, FIXED), ('level3_highspeed', historical_high, HIGH),
                                      ('level2_prior_v2', historical_regular, LEVEL2)):
            samples, telemetry, _, _ = rollout(cfg, down, None, down_saved['reset_contract'], batch,
                                                'diagnose', args.device,
                                                report_indices=[batch.index(case) for case in selected])
            rows = []
            for row, trace in samples:
                diagnostic_details(row, trace)
                rows.append(row)
            post_lip = [(row, trace['err_x'][row['first_edge_tick']-1:]) for row, trace in samples
                        if row['first_edge_tick']]
            stats = speed_stats(np.concatenate([error for _, error in post_lip]),
                                dict(cases_repeated_oscillation=sum(row['post_lip_speed']['excursions']
                                     ['repeated_oscillation'] for row, _ in post_lip))) if post_lip else None
            groups[name] = dict(aggregate=counts(rows), post_lip_speed=stats, cases=rows, telemetry=telemetry)
            print(name, counts(rows), flush=True)
        plot_diagnostics(args.output/'v4_post_lip_curves.png', groups)
    else:
        walk, walks, walk_audit = frozen(args.walk_checkpoint, WALK_SHA if
                                        args.walk_checkpoint.resolve() == Path(WALK).resolve() else None, args.device)
        for key in ('reset_contract', 'contract', 'control_timing'):
            if walks[key] != down_saved[key]:
                raise ValueError(f'Incompatible Down/Walk {key}')
        audits.append((walk, walk_audit))
        cfg.env.episode_length_s = 12.
        if args.group in ('both', 'real'):
            groups['real'] = {}
            for name, cases in (('fixed', FIXED), ('core', CORE)):
                if args.matrix not in ('both', name):
                    continue
                samples, telemetry, _, _ = rollout(cfg, down, walk, down_saved['reset_contract'], cases,
                                                   'real', args.device)
                rows = []
                for i, (row, trace) in enumerate(samples):
                    save_walk_trace(name, i, row, trace, traces)
                    length = cfg.down.profile['measured_center_flat_length_m']
                    row['max_wheel_from_second_edge_m'] = float(trace['wheel_x'].max()) - cfg.down.levels()[3][3]
                    row['passed_within_length'] = row['passed'] and row['max_wheel_from_second_edge_m'] <= length
                    rows.append(row)
                nominal = [r for r in rows if not r['generalization']]
                generalization = [r for r in rows if r['generalization']]
                groups['real'][name] = dict(aggregate=counts(rows), nominal=counts(nominal),
                    generalization=counts(generalization) if generalization else None, cases=rows, telemetry=telemetry)
                print(name, counts(rows), flush=True)
        if args.group in ('both', 'forced'):
            # Reuse the original 12-world warm-up for the two archived clean landings.
            profiles = ('smooth_to_0.30', 'hold_0.35', 'hold_0.30')
            cases = list(FIXED)
            smoke_indices = [cases.index((3, 1, 2., .35)), cases.index((3, 1, 2., .30)),
                             cases.index((3, 1, 1.5, .30))]
            cases[smoke_indices[1]] = cases[smoke_indices[0]]
            samples, telemetry, frames, model = rollout(cfg, down, walk, down_saved['reset_contract'], cases,
                'forced', args.device, retain_frames=args.render, report_indices=smoke_indices,
                height_profiles=dict(zip(smoke_indices, profiles, strict=True)))
            rows = []
            for i, (row, trace) in enumerate(samples):
                save_walk_trace('forced', i, row, trace, traces)
                if args.render and i < 2 and row['queue_verified']:
                    row['video'] = render(args.output/f'forced-{profiles[i]}.mp4', model,
                                          frames[:, smoke_indices[i]], row)
                rows.append(row)
            groups['forced'] = dict(aggregate=counts(rows), cases=rows, telemetry=telemetry,
                                    v4_forced_settle_s=SMOKE_SETTLE_TICKS * POLICY_DT)
            first, second = samples[:2]
            boundary = first[0]['switch_tick']
            if boundary and boundary == second[0]['switch_tick']:
                paired_fields = ('root_x', 'root_z', 'pitch', 'roll', 'vx', 'cmd_x', 'cmd_height', 'wheel_x')
                groups['forced']['height_pair_max_abs_pre_switch_delta'] = {
                    k: float(np.max(np.abs(first[1][k][:boundary] - second[1][k][:boundary]))) for k in paired_fields}
            print('forced', counts(rows), flush=True)

    for policy, audit in audits:
        audit['weights_sha256_after'] = weight_sha(policy)
        audit['checkpoint_sha256_after'] = sha(audit['path'])
        assert audit['weights_sha256_before'] == audit['weights_sha256_after']
        assert audit['checkpoint_sha256_before'] == audit['checkpoint_sha256_after']
    trace_record = None
    if traces:
        trace_path = args.output/'handoff_traces.npz'
        with trace_path.open('xb') as stream:
            np.savez_compressed(stream, **traces)
        trace_record = dict(name=trace_path.name, sha256=sha(trace_path))
    source_files = [Path(__file__), Path('mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py')]
    source_files.extend(Path('mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_down')/name
                        for name in ('env.py', 'config.py', 'terrain.py', 'measured_profile.json'))
    write_json(args.output/filename, dict(protocol=dict(zero_training=True, optimizer_updates=0, seed=1,
        historical_warmup_s=.50, down_horizon_s=8., action_mode='deterministic',
        down_recipe=recipe, first_edge_margin_m=.015, second_edge_margin_m=.015, real_window_good_ticks=HANDOFF_TICKS,
        real_window_soft_glitch_ticks=cfg.down.handoff_soft_glitch_ticks if recipe != V4_RECIPE else 0,
        real_walk_height_above_0_30='smooth_to_0.30',
        historical_v2_soft_glitch_ticks=cfg.down.handoff_soft_glitch_ticks, physical_contact_threshold_N=1.,
        walk_ramp_s=RAMP_TICKS*POLICY_DT, cruise_s=1., parking_s=2., parking_scored_tail_s=1.,
        center_flat_measured_length_m=cfg.down.profile['measured_center_flat_length_m'],
        signed_error_axis='world x', signed_error_scope='first dual wheel clearance beat through terminal/deadline',
        course=cfg.down.levels()), checkpoints=[audit for _, audit in audits],
        source_sha256={str(path): sha(path) for path in source_files}, trace_archive=trace_record, groups=groups))


if __name__ == '__main__':
    main()
