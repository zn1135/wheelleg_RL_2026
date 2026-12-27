"""20-environment visible geometry/control gate, charged to the execution budget."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import mujoco
from contextlib import nullcontext
from unittest.mock import patch
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT,RESET_V2_CONTRACT
from ct_mjlab.fudan_ppo_walk.measurement import configure_samples,gpu_row,arrays
from ct_mjlab.fudan_ppo_walk.protocol import samples
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config, configure_demo, configure_height_range
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward, height_reward
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, configure_dr_scale, dr_record, section_dict, timing_record,
)


def ground_friction_check(env, bounds):
    sim = env.env.sim
    model = sim.mj_model
    bodies = env.robot.indexing.body_ids.cpu().numpy()
    robot = np.flatnonzero(np.isin(model.geom_bodyid, bodies))
    terrain = getattr(env.env, '_terrain_friction_ids', None)
    if terrain is None:
        terrain = [model.geom('terrain').id]
    # 检查编译后两侧实际滑动系数，避免机器人接触优先级覆盖地面设置。
    friction = sim.model.geom_friction[:, :, 0]
    assert friction.is_cuda and friction.shape[0] == env.num_envs
    values = friction[:, robot]
    ground = friction[:, terrain].reshape(env.num_envs, -1)
    lo, hi = bounds
    for side in (values, ground):
        assert ((side >= lo) & (side <= hi)).all()
        assert lo == hi or side.max() > side.min()
        assert (side == ground[:, :1]).all()
    samples = ground[:, 0].double()
    return dict(passed=True, range=bounds, robot_geoms=values.shape[1], terrain_geoms=ground.shape[1],
                min=float(samples.min()), mean=float(samples.mean()), max=float(samples.max()),
                per_env=samples.tolist(), robot_terrain_equal=True)


def initial_geometry(env,items):
    model=env.env.sim.mj_model;data=env.env.sim.data
    robot=env.robot.indexing.body_ids.cpu().numpy()
    geoms=np.flatnonzero(np.isin(model.geom_bodyid,robot) & ((model.geom_contype!=0)|(model.geom_conaffinity!=0)))
    position=data.geom_xpos.cpu().numpy();rotation=data.geom_xmat.cpu().numpy().reshape(env.num_envs,-1,3,3)
    clearance=np.full(env.num_envs,np.inf)
    for geom in geoms:
        assert model.geom_type[geom]==int(mujoco.mjtGeom.mjGEOM_MESH)
        mesh=int(model.geom_dataid[geom]);start=int(model.mesh_vertadr[mesh]);end=start+int(model.mesh_vertnum[mesh])
        # 从GPU当前几何位置重建网格最低点；不启动CPU物理仿真。
        vertices=model.mesh_vert[start:end][None]@rotation[:,geom].transpose(0,2,1)+position[:,geom,None]
        clearance=np.minimum(clearance,vertices[:,:,2].min(axis=1))
    assert np.isfinite(clearance).all()
    height=data.qpos[:,2].cpu().numpy()
    return [dict(id=item['id'],height=float(height[i]),minimum_collision_mesh_height_m=float(clearance[i]))
            for i,item in enumerate(items)]


def combined_wheels(env):
    sim=env.env.sim
    ids=[sim.mj_model.joint(f'robot/{name}').dofadr[0] for name in ('lfwheel','rfwheel')]
    wheel=sim.model.dof_frictionloss[:,ids]
    torch.testing.assert_close(wheel,env.env._fudan_parameters['wheel_friction_nm'],rtol=0.,atol=0.)
    lo,hi=env.cfg.domain_rand.wheel_friction_range
    assert wheel.min()>=lo and wheel.max()<=hi and (wheel[:,0]!=wheel[:,1]).any()
    assert all(side.unique().numel()>1 for side in wheel.T)
    return dict(min_nm=wheel.amin(0).tolist(),max_nm=wheel.amax(0).tolist(),
                left_right_correlation=float(torch.corrcoef(wheel.T)[0,1]))


@torch.inference_mode()
def reversal_probe(env,policy,deadline):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands, parking_fix
    env.action.record_substeps=False
    ids=torch.arange(env.num_envs,device=env.device)
    env.reset_idx(ids)
    # 仅分层抽取命令，保持实参和随机复位。每种模式使用训练采样器。
    target=ids.new_tensor([0]*12+[1]*3+[2]*3+[3]*2)
    for _ in range(200):
        pending=ids[env.command_mode!=target]
        if not len(pending):
            break
        commands.reset_modes(env,pending)
        env.resample(pending)
    assert torch.equal(env.command_mode,target)
    reverse=target==3
    # 两个反向环境各测一个满幅方向，抽样比例另用大样本核验。
    env.commands[reverse,0]=env.commands.new_tensor([-env.speed_limit,env.speed_limit])
    start=env.commands.clone()
    ticks=env.stop_command_step[reverse]
    assert ((ticks>=200)&(ticks<=400)).all()
    gyro=getattr(env,'_roll_antishake',None)
    if gyro is not None:
        band=(gyro.frequency>=9)&(gyro.frequency<=11)&(gyro.amplitude>0)
        assert band.any()
    obs,_,_,done,_,_=env.step(torch.zeros_like(env.action.raw_action),auto_reset=False)
    assert not done.any()
    totals={}
    stop=target==2
    has_parking=getattr(env.cfg,'walk_parking_fix',False)
    delay=round(env.cfg.rewards.parking_settle_delay_s/env.dt) if has_parking else 0
    if has_parking:
        assert delay==150
    steps_n=661 if has_parking else 421
    for step in range(2,steps_n):
        if time.time()>=deadline:
            raise TimeoutError('Reversal precheck quota reached')
        action=policy.act_inference(obs,env.history)[0]
        obs,critic,reward,done,info,_=env.step(action,auto_reset=False)
        if done.any() or env.env.sim.wp_data.overflow.numpy().any():
            raise RuntimeError(f'Reversal precheck termination or overflow at {step}')
        assert all(x.isfinite().all() for x in (obs,critic,reward))
        expected=torch.where(ticks<=step,-start[reverse,0],start[reverse,0])
        torch.testing.assert_close(env.commands[reverse,0],expected)
        terms=info['terms']
        if has_parking:
            active=parking_fix.parking_active(env)
            assert active[target==1].all() and not active[reverse].any()
            assert torch.equal(active[stop],step>=env.stop_command_step[stop]+delay)
            assert not terms['pitch_rate'][active].any()
            assert all(not terms[k][~active].any() for k in parking_fix.REWARD_SCALES)
        for name,value in terms.items():
            totals[name]=totals.get(name,0.)+value.mean()
    means={k:float(v/(steps_n-2)) for k,v in totals.items()}
    assert all(np.isfinite(list(means.values())))
    if has_parking:
        assert all(means[k]!=0 for k in (*parking_fix.REWARD_SCALES,'pitch_rate'))
        damping=abs(means['pitch_rate'])+abs(means['parking_pitch_rate'])
        assert damping<means['tracking_lin_vel']
    else:
        damping=0.
    total=sum(map(abs,means.values()))
    # 只对奖励函数注入测试角度，不推进物理或计入上面的均值。
    gravity=env.gravity.clone()
    cmd=env.commands.clone()
    gravity[:8,0]=torch.deg2rad(gravity.new_tensor([5.,10.,15.,25.]*2)).sin()
    cmd[:8,:2]=0.
    cmd[:4,0]=1.
    modes=env.command_mode.clone()
    modes[4:8]=1
    with patch.object(env,'gravity',gravity),patch.object(env,'commands',cmd),patch.object(env,'sums',env.sums.clone()),patch.object(env,'command_mode',modes):
        pitch=env.reward()[1]['pitch'][:8].view(2,4)
    assert (pitch.diff()<0).all() and pitch.min()>=-4*env.dt and pitch.max()<=0
    return dict(passed=True,pitch_move_zero=pitch.tolist(),speed_limit=env.speed_limit,mode_counts=target.bincount().tolist(),
                initial_commands=start.tolist(),reverse_ticks=ticks.tolist(),physics_steps=(steps_n-1)*10,
                parking_settle_steps=delay,stop_ticks=env.stop_command_step[stop].tolist(),
                parking_active_ticks=(env.stop_command_step[stop]+delay).tolist() if has_parking else [],
                gyro_9_11_active=int(band.sum()) if gyro else 0,gyro_hz=gyro.frequency.tolist() if gyro else [],nonfinite=0,early_done=0,
                reward_means=means,absolute_share={k:abs(v)/total for k,v in means.items()},
                damping_over_tracking=damping/means['tracking_lin_vel'])


@torch.inference_mode()
def damping_probe(env, policy, deadline):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import parking_damping
    from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
    ids = torch.arange(env.num_envs, device=env.device)
    env.action.record_substeps = False
    env.reset_idx(ids)
    cmd = torch.zeros_like(env.commands)
    cmd[:, 2] = cmd.new_tensor(env.cfg.commands.parking_heights)[ids % len(env.cfg.commands.parking_heights)]
    env.commands.copy_(cmd)
    if hasattr(env, 'target_vx'):
        env.target_vx.copy_(env.commands[:, 0])
    obs, _, _, done, _, _ = env.step(torch.zeros_like(env.action.raw_action), auto_reset=False, resample=False)
    assert not done.any() and not env.env.sim.wp_data.overflow.numpy().any()
    hip_hold = getattr(env.cfg, 'walk_parking_hip_hold', False)
    if hip_hold:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import parking_hip_hold
        assert 'parking_wheel_action_rate' not in env.cfg.rewards.scales
    masks, speeds = [], []
    consecutive = torch.zeros_like(ids)
    for step in range(600):
        if time.time() >= deadline:
            raise TimeoutError('Damping probe quota reached')
        cmd[:, 0] = env.speed_limit if step < 300 else 0.
        obs = update_evaluation_commands(env, cmd, obs)
        previous = env.previous[:, :, 0].clone()
        action = policy.act_inference(obs, env.history)[0]
        obs, critic, reward, done, info, _ = env.step(action, auto_reset=False, resample=False)
        if done.any() or env.env.sim.wp_data.overflow.numpy().any():
            raise RuntimeError(f'Damping termination or overflow at {step}')
        assert all(v.isfinite().all() for v in (obs, critic, reward))
        speed = env.linear[:, :2].norm(dim=1)
        mask = parking_damping.active(env)
        consecutive = torch.where((speed < .5) & (step >= 300), consecutive + 1, 0)
        assert torch.equal(mask, consecutive >= parking_damping.CONFIRM_STEPS)
        delta = env.action.raw_action - previous
        if hip_hold:
            hips = [0, 1, 3, 4]
            names = parking_hip_hold.NAMES
            primary = env.velocity[:, hips].square().sum(1)
            for name, value in [('action_rate', delta), ('dof_acc', env.acceleration)]:
                raw = torch.where(mask, value[:, hips].square().sum(1), value.square().sum(1))
                expected = (raw * env.cfg.rewards.scales[name] * env.dt).clamp(-env.dt, env.dt)
                torch.testing.assert_close(info['terms'][name], expected)
        else:
            names = parking_damping.NAMES
            primary = delta[:, [2, 5]].square().sum(1)
        for name, raw in zip(names, (primary, 1 - torch.exp(-(speed/.05)**2))):
            expected = mask * raw * env.cfg.rewards.scales[name] * env.dt
            if not hip_hold or name != 'parking_vel_fine':
                expected = expected.clamp(-env.dt, env.dt)
            torch.testing.assert_close(info['terms'][name], expected, atol=1e-7, rtol=1e-5)
        masks.append(mask)
        speeds.append(speed)
    active = torch.stack(masks)
    assert not active[:300].any() and active[500:].all()
    return dict(passed=not active[300:400].any().item(), moving_hits=int(active[:300].sum()),
                initial_hits=int(active[300].sum()), core_hits=int(active[300:400].sum()),
                first_120_hits=int(active[300:420].sum()), tail_hits=int(active[500:].sum()),
                speed_at_switch=torch.stack(speeds)[299].tolist(), early_done=0, nonfinite=0,
                core_hits_per_world=active[300:400].sum(0).tolist(),
                physics_steps=6010, reward_match=True)


def check_approach(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.drop_slope import DROP_SPEED, SLOPE_SPEED
    result = {}
    for name, region, (lo, hi) in [('drop', 1, DROP_SPEED), ('slope', 2, SLOPE_SPEED)]:
        ids = env.env._region_kind == region
        v = env.commands[ids, 0]
        assert ((v.abs() >= lo) & (v.abs() <= hi)).all()
        assert (v * env.env.scene.env_origins[ids, 0] < 0).all() and not env.commands[ids, 1].any()
        assert ((env.command_mode[ids] == 0) | (env.command_mode[ids] == 3)).all()
        result[name] = v.tolist()
    return dict(passed=True, **result)


@torch.inference_mode()
def check_gate(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import pitch_gate
    deg = env.gravity.new_tensor([0., 5., 7.5, 10., 15.])
    expected = deg.new_tensor([1., 1., .5, 0., 0.])
    torch.testing.assert_close(pitch_gate(deg), expected)
    version = env.cfg.walk_pitch_gate['version']
    assert version == 'positive-only-v2'
    errors = deg.new_tensor([0., .5, 1., 3.])
    # Hold each world's other reward inputs fixed while sweeping both pitch signs.
    commands, linear = env.commands.clone(), env.linear.clone()
    commands[:8, 0] = 0.
    linear[:8, 0] = errors.repeat(2)
    gravity = env.gravity.clone()
    gravity[:8, 1] = 0.
    samples = []
    with patch.object(env, 'commands', commands), patch.object(env, 'gravity', gravity), \
            patch.object(env, 'linear', linear), patch.object(env, 'sums', env.sums.clone()):
        for angle in deg.deg2rad():
            gravity[:4, 0], gravity[4:8, 0] = angle.sin(), -angle.sin()
            gravity[:8, 2] = -angle.cos()
            reward, terms = env.reward()
            assert torch.isfinite(reward).all() and all(x.isfinite().all() for x in terms.values())
            samples.append(torch.stack((terms['tracking_lin_vel'][:8],
                                        terms['tracking_lin_vel_enhance'][:8], reward[:8])))
    positive, enhance, total = torch.stack(samples, dim=-1)
    torch.testing.assert_close(positive, positive[:, :1] * expected, rtol=1.e-5, atol=0.)
    torch.testing.assert_close(enhance, enhance[:, :1].expand_as(enhance), rtol=0., atol=0.)
    assert (positive[:, 0] > 0).all() and (enhance[1:4] < 0).all()
    speed = positive + enhance
    for values in (positive, speed, total):
        assert (values.diff(dim=-1) <= 0).all() and (values <= values[:, :1]).all()
    return dict(passed=True, version=version, degrees=deg.tolist(), values=pitch_gate(deg).tolist(),
                errors_m_s=errors.tolist(), signed_rewards_checked=True, enhance_unchanged=True,
                monotone=True, reverse_gain_count=int((speed > speed[:, :1]).sum()),
                samples=speed.numel(), speed_reward=speed.tolist(), total_reward=total.tolist())


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--viewer',choices=['viser','headless'],required=True)
    p.add_argument('--seed',type=int,default=30001,help='Environment/randomization seed for this precheck')
    p.add_argument('--port',type=int,default=8768)
    p.add_argument('--history-version',choices=('v2','v3'),default='v3')
    p.add_argument('--training-resets',action='store_true',help='Use the actual training reset-on-done path')
    p.add_argument('--training-parameters',action='store_true',help='Keep this recipe startup randomization instead of legacy evaluation fixtures')
    p.add_argument('--dr-scale',type=float,default=1.)
    p.add_argument('--walk-fudan-rewards',action='store_true')
    p.add_argument('--walk-demo',action='store_true')
    p.add_argument('--walk-short-stop',action='store_true')
    p.add_argument('--walk-height-range',nargs=2,type=float,metavar=('MIN','MAX'))
    p.add_argument('--walk-antishake-10hz',action='store_true')
    p.add_argument('--walk-parking-fix',action='store_true')
    p.add_argument('--walk-low-height-wheel-dr',action='store_true')
    p.add_argument('--walk-parking-hip-hold',action='store_true')
    p.add_argument('--walk-parking-damping',action='store_true')
    p.add_argument('--walk-pitch-step3',action='store_true')
    p.add_argument('--walk-reversal-ratio', type=float, default=None)
    p.add_argument('--walk-vx-accel-limit', type=float, default=None,
                   help='Walk-only policy-step vx command acceleration limit in m/s^2')
    p.add_argument('--terrain', choices=('plane','drop_slope'))
    p.add_argument('--walk-gentle')
    p.add_argument('--walk-pitch-gated-tracking', action='store_true')
    p.add_argument('--walk-fast-approach', action='store_true')
    p.add_argument('--walk-push', action='store_true')
    p.add_argument('--walk-ground-friction-range', nargs=2, type=float, default=None, metavar=('LO', 'HI'))
    p.add_argument('--parking-checkpoint',type=Path,help='Frozen Walk policy for the low-height physical precheck')
    a=p.parse_args()
    if a.walk_reversal_ratio is not None:
        if not a.walk_pitch_step3:
            p.error('--walk-reversal-ratio requires --walk-pitch-step3')
        if not 0. < a.walk_reversal_ratio <= .5:
            p.error('--walk-reversal-ratio requires 0 < RATIO <= 0.5')
    if a.walk_parking_hip_hold and (a.walk_parking_fix or a.walk_parking_damping):
        raise ValueError('--walk-parking-hip-hold is mutually exclusive with parking fix and damping')
    use_training_parameters=a.walk_parking_hip_hold or a.training_parameters or a.dr_scale != 1. or a.walk_antishake_10hz or a.walk_parking_fix or a.walk_low_height_wheel_dr or a.walk_pitch_step3 or a.walk_parking_damping or a.walk_vx_accel_limit is not None
    ground = a.walk_ground_friction_range
    if ground is not None:
        lo, hi = ground
        if not 0 < lo <= hi < np.inf:
            p.error('--walk-ground-friction-range requires finite 0 < LO <= HI')
        use_training_parameters = True
    use_training_parameters = use_training_parameters or a.walk_push or a.walk_pitch_gated_tracking or a.walk_fast_approach or a.walk_fudan_rewards
    use_training_parameters = use_training_parameters or a.walk_height_range is not None or a.walk_demo
    cfg=FudanWalkCfg(hip_spring_dr=use_training_parameters);configure_dr_scale(cfg,a.dr_scale)
    if a.walk_vx_accel_limit is not None:
        if not np.isfinite(a.walk_vx_accel_limit) or a.walk_vx_accel_limit <= 0.:
            p.error('--walk-vx-accel-limit requires a finite positive value')
        cfg.commands.vx_accel_limit = a.walk_vx_accel_limit
    if a.walk_push:
        cfg.domain_rand.push_robots = True
    if ground is not None:
        cfg.domain_rand.ground_friction_range = ground
    if a.walk_antishake_10hz:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.roll_antishake import configure
        configure(cfg,True)
    if a.walk_parking_fix:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_fix import configure
        configure(cfg,True)
    if a.walk_low_height_wheel_dr:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.low_height_wheel_dr import configure
        configure(cfg,True)
    if a.walk_pitch_step3:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.pitch_step3 import configure
        configure(cfg,True)
        if a.walk_reversal_ratio is not None:
            if not getattr(cfg, 'walk_pitch_step3', False):
                p.error('--walk-reversal-ratio requires active --walk-pitch-step3')
            cfg.commands.reversal_env_ratio = a.walk_reversal_ratio
    if a.walk_parking_damping:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_damping import configure
        configure(cfg,True)
    if a.walk_parking_hip_hold:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_hip_hold import configure
        configure(cfg,True)
    hip_hold=getattr(cfg,'walk_parking_hip_hold',False)
    gate_key='parking_hip_hold' if hip_hold else 'parking_damping'
    damping=hip_hold or getattr(cfg,'walk_parking_damping',False)
    combined=getattr(cfg.commands,'reversal_env_ratio',0.) > 0.
    combined_parking=combined and getattr(cfg,'walk_parking_fix',False)
    three_heights=damping or getattr(cfg,'walk_parking_fix',False) or getattr(cfg,'walk_low_height_wheel_dr',False)
    if three_heights and a.parking_checkpoint is None:
        p.error('The three-height physical precheck requires --parking-checkpoint')
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.drop_slope import configure as course
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import record as terrain_record
    course(cfg, a.terrain, a.walk_gentle, fast=a.walk_fast_approach, pitch_gate=a.walk_pitch_gated_tracking)
    if a.walk_fudan_rewards:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_fudan_plane_rewards
        configure_fudan_plane_rewards(cfg)
    configure_height_range(cfg, a.walk_height_range)
    if a.walk_short_stop and not a.walk_demo:
        p.error('--walk-short-stop requires --walk-demo')
    if a.walk_demo:
        configure_demo(cfg, short_stop=a.walk_short_stop)
    disturbances=from_task_config(cfg);a.output.mkdir(parents=True,exist_ok=False)
    reset_contract=RESET_V2_CONTRACT if a.history_version=='v2' else RESET_CONTRACT
    started=time.time();env=None;server=None;report=dict(passed=False,kind='physical-visible-precheck',num_envs=20,reset_contract=reset_contract,optimizer_updates=0,physics_steps=0,precheck_seed=a.seed)
    report['disturbances']=disturbances.record()
    report['dr']=dr_record(cfg)
    report['command_sampling']=command_config(cfg)
    report['posture_reward']=posture_reward.from_task_config(cfg)
    report['height_reward']=height_reward.from_task_config(cfg)
    report['wheel_response']=response_record(cfg)
    report['auto_reset']=a.training_resets
    report['viewer']=a.viewer
    report['episode_completions']=0
    parking=None; parking_policy=None
    try:
        if time.time()>=a.deadline:raise TimeoutError('Precheck quota reached before initialization')
        env=FudanEnv(20,seed=a.seed,randomized=True,reset_contract=reset_contract,disturbances=disturbances,cfg=cfg)
        report['physical_wheel_model']=env.wheel_physics_profile
        report['control']=section_dict(env.cfg.control)
        report['control_timing']=timing_record(env.cfg)
        fixture=a.output/'fixtures'
        # 预检用独立种子，不提前使用正式留出初态。
        items=[]
        for i,s in enumerate(samples()[:20]):
            sample=dict(s);sample['seed']=a.seed+i;sample['id']=f'precheck_{i}';items.append(sample)
        if use_training_parameters:
            # 新配方预检保留实际训练随机参数，不被旧验收夹具覆盖。
            env.reset_idx(torch.arange(env.num_envs,device=env.device))
            if ground is not None:
                report['ground_friction'] = ground_friction_check(env, ground)
            if a.terrain == 'drop_slope':
                report['terrain'] = terrain_record(cfg)
                report['spawn_counts'] = env.env._region_kind.bincount().tolist()
                if getattr(cfg, 'walk_slope_trial', False):
                    assert report['spawn_counts'] == [17,0,3]
                else:
                    assert report['spawn_counts'] == [10,5,5]
                report['course_origins'] = env.env._region_spawns.tolist()
                if a.walk_fast_approach:
                    report['fast_approach'] = check_approach(env)
                    env.env._region_kind.zero_()
                if getattr(cfg, 'walk_slope_trial', False):
                    env.env._region_kind.zero_()
                    env.env._region_spawns[:] = env.env.scene.terrain._compute_env_origins_grid(env.num_envs,3.)
                    env.env.scene.env_origins.copy_(env.env._region_spawns)
                else:
                    # Isolate the standard parking, reversal and braking checks on the flat strip.
                    env.env._region_spawns[:] = env.commands.new_tensor([0.,-12.,0.])
                    env.env.scene.env_origins.copy_(env.env._region_spawns)
            if three_heights:
                from scripts.agent.fudan_ppo_walk import check_parking_fix as checks
                heights=cfg.commands.parking_heights if combined or damping else checks.HEIGHTS
                with patch.object(checks,'HEIGHTS',heights):
                    parking=checks.ParkingPhysics(env)
                if combined_parking:
                    env.command_mode.fill_(1)
                from ct_mjlab.fudan_ppo_walk.policy import load_policy
                from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
                parking_policy,meta=load_policy(a.parking_checkpoint,env.device)
                if meta['reset_contract']!=reset_contract or meta['control_timing']!=timing_record(cfg):
                    raise ValueError('Parking precheck policy timing/history differs from the tested environment')
                parking_policy.eval().requires_grad_(False)
                report['parking_checkpoint_sha256']=sha(a.parking_checkpoint)
            env.env.sim.forward();env.env.scene.update(dt=0.);env.env.sim.sense()
            env.action.last_sample_q.copy_(env.env.sim.data.qpos[:,env.action._motor_q_adr])
            env.action.sample_velocity.zero_();env._update_state()
            env.action.disturbances.reset(slice(None),env.action.sensor_frame())
            # 保存初态不能提前消耗零动作热步之后的观测噪声。
            with torch.random.fork_rng(devices=[env.device],enabled=combined):
                obs,critic=env.observations();env.history.copy_(obs.repeat(1,5))
            fixture.mkdir();mujoco.mj_saveModel(env.env.sim.mj_model,str(fixture/'model.mjb'))
            spring_bias=env.action._spring_force_bias
            hips=env.action._motor_v_adr[env.action._leg_action_ids]
            startup=dict(spring_bias_n=spring_bias.cpu().numpy(),
                         hip_friction_nm=env.env.sim.model.dof_frictionloss[:,hips].cpu().numpy())
            if hasattr(env.action,'_spring_force_common_bias'):
                common=env.action._spring_force_common_bias
                startup['spring_common_bias_n']=common.cpu().numpy()
                assert ((spring_bias-common).abs()<=cfg.domain_rand.spring_force_bias_diff_range[1]).all()
            lr=(spring_bias[:,0]-spring_bias[:,1]).abs()
            spring_ids=env.action._spring_ids.tolist()
            model=env.env.sim.mj_model
            assert np.equal(model.actuator_forcerange[spring_ids], [0.,env.action.cfg.spring_force_limit_n]).all()
            assert np.equal(model.actuator_ctrlrange[spring_ids], [0.,env.action.cfg.spring_force_limit_n]).all()
            np.savez_compressed(fixture/'training_initial.npz',qpos=env.env.sim.data.qpos.cpu().numpy(),
                qvel=env.env.sim.data.qvel.cpu().numpy(),kp=env.action.kp_scale.cpu().numpy(),
                kd=env.action.kd_scale.cpu().numpy(),strength=env.action.motor_strength.cpu().numpy(),
                nominal_offset=env.action.nominal_offset.cpu().numpy(),
                **startup,**{key:value.cpu().numpy() for key,value in env.env._fudan_parameters.items()})
            report.update(parameter_source='actual_training_startup',training_randomization=section_dict(env.cfg.domain_rand),
                noise_scales=env.cfg.normalization.noise_scales,reward_scales=dict(env.cfg.rewards.scales),
                spring_force_limit_n=env.action.cfg.spring_force_limit_n,spring_lr_abs_max_n=float(lr.max()))
        else:
            obs,critic=configure_samples(env,items,fixture)
        assert obs.shape==(20,25) and critic.shape==(20,141) and env.history.shape==(20,125)
        clean=env.frame().cpu().numpy();initial=initial_geometry(env,items)
        for row in initial:
            if row['minimum_collision_mesh_height_m']<-.0001:raise RuntimeError(f'Invalid reset penetration: {row}')
        np.savez_compressed(a.output/'initial_inputs.npz',clean=clean,obs=obs.cpu().numpy(),history=env.history.cpu().numpy())
        if a.viewer=='viser':
            import viser
            from mjlab.viewer.viser.scene import MjlabViserScene
            server=viser.ViserServer(host='127.0.0.1',port=a.port,label='Fudan PPO physical precheck')
            scene=MjlabViserScene(server,env.env.sim.mj_model,20,sim_model=env.env.sim.model,expanded_fields=env.env.sim.expanded_fields)
            scene.show_only_selected=False;scene.create_scene_gui(camera_distance=6.,show_debug_viz_control=False)
            server.gui.add_markdown('20 environments; geometric reset / zero-action physical check; no policy trained')
            scene.update(env.env.sim.data)
            print(f'20-environment viewer: http://127.0.0.1:{server.get_port()}',flush=True)
        env.action.record_substeps=True
        rows=[gpu_row(env.env).cpu().numpy()];poses=[env.env.sim.data.qpos.cpu().numpy().copy()]
        # 推扰后再观察一秒，覆盖平衡恢复过程。
        steps=int(np.ceil((disturbances.push_interval_s+1.)/env.dt)) if disturbances.pushes else 200
        actions=torch.zeros(20,6,device=env.device)
        if parking is None:
            observation=nullcontext()
        else:
            physical_step=env.env.sim.step
            def observe_step():
                if disturbances.pushes and parking.steps + 1 == env.action.disturbances.push_interval:
                    force = env.env.sim.data.xfrc_applied[:, env.action._base_id, :3]
                    assert torch.isfinite(force).all() and (force.norm(dim=1) > 0).all()
                    report['push_step'] = parking.steps + 1
                    report['push_force_n'] = force.cpu().tolist()
                physical_step()
                parking.observe()
            observation=patch.object(env.env.sim,'step',observe_step)
        with observation:
            for step in range(steps):
                if time.time()>=a.deadline:raise TimeoutError('Precheck quota reached')
                tick=time.time()
                # 训练预检按真实倒地/超时复位；非有限状态检查仍在复位前执行。
                if parking_policy is None:
                    result=env.step(actions,auto_reset=a.training_resets,resample=False)
                else:
                    with torch.inference_mode():
                        # v3 训练复位先推进一次零动作，再用首帧填满历史。
                        chosen=actions if combined and step==0 else parking_policy.act_inference(obs,env.history)[0]
                        result=env.step(chosen,auto_reset=a.training_resets,resample=False)
                    obs=result[0]
                if env.env.sim.wp_data.overflow.numpy().any():raise RuntimeError('Precheck GPU capacity overflow')
                if a.walk_push and not all(torch.isfinite(x).all() for x in result[:3]):
                    raise FloatingPointError('Non-finite observation or reward during push precheck')
                report['episode_completions']+=int(result[3].sum().item())
                rows.extend(torch.stack(env.action.substep_rows).cpu().numpy());poses.append(env.env.sim.data.qpos.cpu().numpy().copy())
                report['physics_steps']+=env.cfg.control.decimation
                if server is not None:
                    if step%3==0:scene.update(env.env.sim.data)
                    time.sleep(max(0.,.01-(time.time()-tick)))
        # 后续反向与急刹探针会复位并清空推扰计数。
        push_count = env.action.disturbances.push_count.cpu().tolist()
        if a.walk_push:
            assert disturbances.pushes and disturbances.push_interval_s == 7. and disturbances.max_push_vel == .3
            assert disturbances.external_force_range == disturbances.external_torque_range == (0., 0.)
            assert push_count == [1] * env.num_envs and not report['episode_completions']
        if parking is not None:
            with patch.object(checks,'HEIGHTS',heights):
                report['parking_physics']=parking.report(expected_steps=steps*env.cfg.control.decimation)
            if getattr(cfg,'walk_low_height_wheel_dr',False):
                from scripts.agent.fudan_ppo_walk.check_low_height_wheel_dr import wheel_friction_check
                report['parking_physics']['wheel_friction']=combined_wheels(env) if combined_parking else wheel_friction_check(env)
        if a.walk_pitch_gated_tracking:
            report['pitch_gate'] = check_gate(env)
        if combined or damping:
            env.speed_limit=min(meta['speed_limit'],cfg.commands.velocity_max)
        if combined:
            assert env.speed_limit==cfg.commands.velocity_max
            report['step3']=reversal_probe(env,parking_policy,a.deadline)
        if parking is not None:
            if report['episode_completions'] or not report['parking_physics']['passed']:
                raise RuntimeError('Parking physical precheck failed, see parking_physics and episode_completions')
        if damping:
            assert all(row['rollout_knee_margin_rad']>0 for row in report['parking_physics']['heights'])
            report[gate_key]=damping_probe(env,parking_policy,a.deadline)
        rows=np.asarray(rows);poses=np.asarray(poses);origins=env.env.scene.env_origins.cpu().numpy()
        for i in range(20):
            q=poses[:,i].copy();q[:,:3]-=origins[i]
            np.savez_compressed(a.output/f'precheck_{i}.npz',**arrays(rows[:,i],q,physics_dt=env.cfg.sim.dt,policy_dt=env.dt))
        report.update(passed=not damping or report[gate_key]['passed'],initial=initial,validation_engine='gpu',
            action_delay_steps=env.action.disturbances.action_steps.cpu().tolist(),
            sensor_delay_steps=(env.action.disturbances.ages if disturbances.direct_can else
                                env.action.disturbances.sensor_steps).cpu().tolist(),
            push_count=push_count,
            cuda_peak_memory_bytes=torch.cuda.max_memory_allocated(),
            scope=('Valid reset and finite zero-action dynamics; auto_reset is recorded explicitly; not behavioral acceptance'
                   if parking is None else 'Frozen policy from solved parking poses with training PD/randomization; not policy acceptance'))
    except BaseException as exc:
        report['error']=repr(exc)
        if env is not None:
            np.savez_compressed(a.output/'failure_state.npz',qpos=env.env.sim.data.qpos.cpu().numpy(),qvel=env.env.sim.data.qvel.cpu().numpy())
        raise
    finally:
        report['wall_s']=time.time()-started;(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if server is not None:server.stop()
        if env is not None:env.close()
    if not report['passed']:
        raise SystemExit('Parking gate activated in the first second of braking')

if __name__=='__main__':
    with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError) as guard:
        main()
        guard.assert_not_called()
