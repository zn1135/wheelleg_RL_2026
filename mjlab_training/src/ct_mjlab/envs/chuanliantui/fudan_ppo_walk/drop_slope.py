"""Opt-in Walk course. All dimensions are in metres."""
import math
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from ct_mjlab.utils.reward_yaml import load_reward_section

GRADES = (5., 10., 15.)
SIZE = 96.


DROP_SPEED = (1.5, 2.5)
SLOPE_SPEED = (1.0, 2.5)


def configure(cfg, mode, gentle, *, fast=False, pitch_gate=False):
    if gentle and (fast or pitch_gate):
        raise ValueError('Fast approach and gated tracking cannot use --walk-gentle')
    trial = getattr(cfg, 'walk_slope_trial', False)
    if fast:
        if mode != 'drop_slope':
            raise ValueError('--walk-fast-approach requires --terrain drop_slope')
        cfg.walk_fast_approach = True
    if pitch_gate:
        cfg.walk_pitch_gate = dict(version='positive-only-v2', gate_lo_deg=5., gate_hi_deg=10., scope='all_terrain')

    if mode is not None:
        cfg.terrain.mode = mode
    if trial and cfg.terrain.mode != 'drop_slope':
        raise ValueError('walk_slope_trial requires the drop_slope course')
    if cfg.terrain.mode == 'drop_slope':
        cfg.terrain.size = SIZE
        if trial:
            cfg.terrain.slope_trial = True
            cfg.rewards.scales.update(load_reward_section('fudan_ppo_walk', 'slope_trial'))
    if gentle:
        if gentle not in ('gentle','gentle_contact'):
            raise ValueError('Unsupported gentle Walk profile')
        if not getattr(cfg, 'walk_pitch_step3', False):
            raise ValueError('Gentle Walk requires --walk-pitch-step3')
        weights = load_reward_section('fudan_ppo_walk', 'conditional_additions', 'gentle')
        if gentle == 'gentle_contact':
            if mode != 'drop_slope':
                raise ValueError('Drop contact profile requires --terrain drop_slope')
            weights.update(load_reward_section('fudan_ppo_walk', 'conditional_additions', gentle))
            cfg.walk_drop_contact = True
        cfg.rewards.pitch_soft_range_deg = [0., weights.pop('pitch_band')]
        cfg.rewards.pitch_inner_penalty_ratio = weights.pop('pitch_ratio')
        cfg.rewards.scales.update(weights)


def record(cfg=None):
    if cfg is not None and getattr(cfg, 'walk_slope_trial', False):
        return dict(version='walk-drop-slope-v1', mode='drop_slope', size=SIZE,
                    spawn_ratios=[.85,0.,.15], slope_cross_fraction=.5, teacher='A6400',
                    imitation_weight=1., lr_caps=[.00015,.00005], spin_threshold=2., spin_rate=10.,
                    slope_mix=[.35,.15,.15,.35], grade_mix=[.2,.4,.4], slope_degrees=list(GRADES),
                    approach_m=[.8,3.], ramp_run_m=1.5, approach_speed=[.5,2.5],
                    brake_speed=[.5,1.5], brake_entry=.4,
                    height_reference='vertical_clearance_above_current_ground', actor_terrain_input=False)
    return dict(version='walk-drop-slope-v1', mode='drop_slope', size=SIZE,
                spawn_ratios=[.5,.25,.25], drop_m=.2, slope_degrees=list(GRADES),
                approach_m=1.2, ramp_run_m=1.5, approach_speed=[.5,1.5],
                height_reference='vertical_clearance_above_current_ground', actor_terrain_input=False)


def spawn(kind, grade=5., down=False):
    if kind == 0:
        return (0., -12., 0.)
    if kind == 1:
        return (-1.2, 12., .2)
    y = 28. + GRADES.index(grade)*8
    return (2.7, y, 1.5*math.tan(math.radians(grade))) if down else (-1.2, y, 0.)


def build(spec, trial=False):
    body = spec.body('terrain')
    geoms = []
    def box(name, x, y, z, dx, dy, angle=0.):
        # Top face centre is (x,y,z); move the solid below that face.
        geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(dx/2, dy/2, .1), pos=(x+48+.1*math.sin(angle),y+48,z-.1*math.cos(angle)),
            quat=(math.cos(angle/2),0.,-math.sin(angle/2),0.), group=0, friction=(1.,.005,.0001))
        geoms.append(TerrainGeometry(geom=geom))
    if trial:
        # 平地保留 A6400 的无限平面接触求解，坡面和高台在其上。
        ground = body.add_geom(name='terrain', type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(0.,0.,.1), pos=(48.,48.,0.), group=0, friction=(1.,.005,.0001))
        geoms.append(TerrainGeometry(geom=ground))
    else:
        box('terrain',0,-24,0,96,48)
        box('walk_drop_upper',-24,12,.2,48,24)
        box('walk_drop_lower',24,12,0,48,24)
    for i, grade in enumerate(GRADES):
        a = math.radians(grade)
        z = 1.5 * math.tan(a)
        y = 28 + i*8
        if not trial:
            box(f'walk_foot_{i}',-24,y,0,48,8)
        box(f'walk_ramp_{i}',.75,y,z/2,1.5/math.cos(a),8,a)
        box(f'walk_top_{i}',24.75,y,z,46.5,8)
    return TerrainOutput(origin=np.array([48.,36.,0.]),geometries=geoms)


def centres(n):
    return np.array([spawn(0 if 4*i<2*n else 1 if 4*i<3*n else 2,
                           GRADES[i%3], bool(i%2)) for i in range(n)])


def approach(env, ids):
    # Aim normal episodes at the obstacle. Parking and reversal schedules stay intact.
    if getattr(env.cfg, 'walk_fast_approach', False):
        for region, bounds in ((1, DROP_SPEED), (2, SLOPE_SPEED)):
            chosen = ids[env.env._region_kind[ids] == region]
            sign = torch.where(env.env.scene.env_origins[chosen, 0] > 0, -1., 1.)
            env.commands[chosen, 0] = sign * torch.empty(len(chosen), device=env.device).uniform_(*bounds)
            env.commands[chosen, 1] = 0.
        return
    take = ids[(env.env._region_kind[ids]!=0) & (env.command_mode[ids]==0)]
    sign = torch.where(env.env.scene.env_origins[take,0]>0,-1.,1.)
    env.commands[take,0] = sign * torch.empty(len(take),device=env.device).uniform_(.5,1.5)
    env.commands[take,1] = 0.
    if getattr(env.cfg, 'walk_drop_contact', False):
        slow = take[env.env._region_kind[take] == 1]
        env.commands[slow,0] = torch.empty(len(slow), device=env.device).uniform_(.5,1.)
