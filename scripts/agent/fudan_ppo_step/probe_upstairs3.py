"""直行上楼首条指令的 GPU 诊断。只量前进距离和偏航，不用几何进度替代承重验收。"""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import (
    FudanStepCfg, PLANE3000_SHA, TASK, UPSTAIRS3_RECIPES, UPSTAIRS3_STRAIGHT, UPSTAIRS3_SINGLE50, UPSTAIRS3_STOP50, recipe_record,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import validate_source
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from .check import source_fingerprint
from .remote_training import write


@torch.no_grad()
def probe(path, output, deadline, single50=False, seed=261226, record_poses=False, stop50=False):
    single50 = single50 or stop50
    version = UPSTAIRS3_SINGLE50 if single50 else UPSTAIRS3_STRAIGHT
    cfg = FudanStepCfg(UPSTAIRS3_STOP50 if stop50 else version, real_plant_training=True)
    net, saved = load_policy(path, device='cuda:0')
    validate_source(saved, cfg)
    assert saved['task'] == TASK and not saved['partial_update']
    assert saved['transfer']['sha256'] == PLANE3000_SHA
    assert saved['training_recipe']['step']['version'] in UPSTAIRS3_RECIPES
    assert saved['training_recipe']['rewards'] == recipe_record(cfg)['rewards']
    torch.manual_seed(seed)
    per_height = 200 if single50 else 20
    n = len(cfg.step.heights)*per_height
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, num_envs=n, seed=seed)
    try:
        ids = torch.arange(n, device=env.device)
        terrain = env.terrain
        if not single50:
            terrain.terrain_types.copy_(ids % (cfg.step.columns//2))
            terrain.terrain_levels.copy_(ids // per_height)
        env._set_origins(ids)
        env.reset_idx(ids)
        origin = terrain.env_origins.clone()
        commands = env.commands.clone()
        lo,hi = cfg.step.up_forward_speed
        assert commands[:,1].eq(0.).all() and commands[:,0].min() >= lo and commands[:,0].max() <= hi
        if single50:
            assert commands[:,2].eq(.33).all() and not terrain.terrain_levels.any() and not terrain.terrain_types.any()
        sim, act = env.env.sim, env.action
        initial = dict(qpos=sim.data.qpos, qvel=sim.data.qvel, commands=commands, origin=origin,
            mass=sim.model.body_mass, com=sim.model.body_ipos, inertia=sim.model.body_inertia,
            friction=env.env._fudan_parameters['friction'], kp=act.kp_scale, kd=act.kd_scale,
            strength=act.motor_strength, nominal=act.nominal_positions, spring=act._spring_force_bias,
            hip_delay=act.hip_torque_delays_ms, hip_tau=act.hip_torque_time_constants_ms,
            action_delay=act.disturbances.action_steps, sensor_delay=act.disturbances.sensor_steps)
        initial = {k:v.cpu().numpy().copy() for k,v in initial.items()}
        digest = hashlib.sha256()
        for k,v in sorted(initial.items()):
            digest.update(k.encode())
            digest.update(v.tobytes())
        np.savez_compressed(output/'initial.npz', **initial)
        obs, _, _, done, _, hist = env.step(torch.zeros_like(act.raw_action), resample=False)
        assert not done.any()
        alive = ~done
        trace = []
        stop_trace = []
        if record_poses:
            import mujoco
            mujoco.mj_saveModel(sim.mj_model, str(output/'model.mjb'))
            frames = []
        for _ in range(900 if stop50 else cfg.commands.resampling_steps):
            if time.time() > deadline:
                raise TimeoutError('Upstairs3 diagnostic deadline')
            if stop50:
                vx = env.commands[:,0].clone()
                assert torch.equal(vx*cfg.normalization.command[0],obs[:,6])
            actions, _ = net.act_inference(obs, hist)
            obs, _, _, done, _, hist = env.step(actions, resample=False)
            alive &= ~done
            if stop50:
                # 当前拍使用的指令和拍末事件分开记录，下一拍才应收到零速。
                stop_trace.append(torch.stack((vx,env.crossed.float(),env.landing_ticks.float(),
                    env.robot.data.root_link_lin_vel_w[:,:2].norm(dim=1),
                    env.gravity[:,0].clamp(-1.,1.).asin().rad2deg()),1))
            pos = env.position - origin
            w,x,y,z = env.robot.data.root_link_quat_w.unbind(-1)
            yaw = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            if record_poses:
                # 回放只读 GPU 轨迹，保留摔倒前的有效区间和同一时刻的双轮位置。
                frames.append(torch.cat((sim.data.qpos[:],sim.data.xpos[:,env.wheel_ids].flatten(1),
                                         env.linear, env.gravity), dim=1))
            wheels = sim.data.xpos[:,env.wheel_ids,0] - origin[:,:1]
            trace.append(torch.stack((pos[:,0],pos[:,1],pos[:,2],yaw,wheels.amin(1),alive.float()),1))
        data = torch.stack(trace).cpu().numpy()
        assert np.isfinite(data).all()
        np.savez_compressed(output/'trace.npz',root_xyz=data[:,:,:3],yaw_rad=data[:,:,3],
                            rear_wheel_x=data[:,:,4],valid=data[:,:,5].astype(bool))
        if record_poses:
            q, wheels, linear, gravity = np.split(torch.stack(frames).cpu().numpy(), [-12,-6,-3], axis=2)
            np.savez_compressed(output/'poses.npz',qpos=q,wheel_pos=wheels.reshape(len(q),n,2,3),
                                linear_body=linear,gravity=gravity)
        # 只计算失衡前 +X 方向进度，横向绕出和重置后的帧不计入。
        valid = data[:,:,5] > 0
        straight = np.logical_and.accumulate(np.abs(data[:,:,1]) < 1.6, axis=0)
        forward = np.where(valid & straight, data[:,:,4], -np.inf).max(0)
        tread = 0. if single50 else cfg.step.tread
        start = cfg.step.approach_distance if single50 else cfg.step.patch_size[0]/2 - tread*cfg.step.count
        near = valid & straight & (data[:,:,4] >= start-.2)
        angle = np.abs(np.rad2deg(data[near.argmax(0),np.arange(n),3]))
        levels = []
        for i,h in enumerate(cfg.step.heights):
            group = slice(i*per_height,(i+1)*per_height)
            above = [int((forward[group] > start+j*tread+.15).sum()) for j in range(cfg.step.count)]
            yaw_deg = angle[group][near[:,group].any(0)]
            levels.append(dict(height_mm=round(h*1000),n=per_height,wheels_past_edges=above,
                near_edge=len(yaw_deg), median_abs_yaw_deg=float(np.median(yaw_deg)) if len(yaw_deg) else None,
                falls=int((~valid[-1,group]).sum()),forward_4m=int((forward[group]>4.).sum())))
        report = dict(checkpoint=str(path),sha256=sha(path),iteration=saved['iterations'],task=TASK,
            seed=seed,backend='mujoco_warp_gpu',optimizer_updates=0,source=source_fingerprint(),
            initial_sha256=digest.hexdigest(),recipe=recipe_record(cfg),steps=len(data),dt=env.dt,
            levels=levels, scope='Forward geometric progress before a fall, no claim of stable wheel support')
        if stop50:
            signals = torch.stack(stop_trace).cpu().numpy()
            assert np.isfinite(signals).all()
            vx, crossed, ticks, speed, pitch = signals.transpose(2,0,1)
            triggered = (crossed > 0) & valid
            assert np.array_equal(triggered, np.maximum.accumulate((ticks >= 10) & valid,axis=0) & valid)
            assert np.array_equal((vx[1:]==0) & valid[1:], triggered[:-1] & valid[1:])
            held = valid[-200:].all(0) & (vx[-200:]==0.).all(0) & (data[-200:,:,4]>1.35).all(0)
            quiet = held & (speed[-200:].max(0)<=.05) & (np.abs(pitch[-200:]).max(0)<=5.)
            report.update(issued_zero=int(((vx==0) & valid).any(0).sum()),held=int(held.sum()),
                          quiet=int(quiet.sum()),scope='9 s diagnostic, last 2 s speed/pitch and edge position only')
            np.savez_compressed(output/'stop.npz',vx=vx,crossed=crossed,ticks=ticks,speed=speed,pitch=pitch)
        write(output/'report.json',report)
        print(saved['iterations'],digest.hexdigest(),levels,flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--stop50',action='store_true',help='Run 9 s with the fixed 50 mm landing stop')
    mode.add_argument('--single50',action='store_true',help='Run the fixed 50 mm training course for 5 s')
    parser.add_argument('--seed',type=int,default=261226)
    parser.add_argument('--record-poses',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    probe(args.checkpoint,args.output,args.deadline,args.single50,args.seed,args.record_poses,args.stop50)
