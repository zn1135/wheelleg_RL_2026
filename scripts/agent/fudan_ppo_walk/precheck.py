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
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward, height_reward
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, configure_dr_scale, dr_record, section_dict, timing_record,
)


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


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--viewer',choices=['viser','headless'],required=True)
    p.add_argument('--port',type=int,default=8768)
    p.add_argument('--history-version',choices=('v2','v3'),default='v3')
    p.add_argument('--training-resets',action='store_true',help='Use the actual training reset-on-done path')
    p.add_argument('--training-parameters',action='store_true',help='Keep this recipe startup randomization instead of legacy evaluation fixtures')
    p.add_argument('--dr-scale',type=float,default=1.)
    p.add_argument('--walk-antishake-10hz',action='store_true')
    recipe=p.add_mutually_exclusive_group()
    recipe.add_argument('--walk-parking-fix',action='store_true')
    recipe.add_argument('--walk-low-height-wheel-dr',action='store_true')
    p.add_argument('--parking-checkpoint',type=Path,help='Frozen Walk policy for the low-height physical precheck')
    a=p.parse_args()
    use_training_parameters=a.training_parameters or a.dr_scale != 1. or a.walk_antishake_10hz or a.walk_parking_fix or a.walk_low_height_wheel_dr
    cfg=FudanWalkCfg(hip_spring_dr=use_training_parameters);configure_dr_scale(cfg,a.dr_scale)
    if a.walk_antishake_10hz:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.roll_antishake import configure
        configure(cfg,True)
    if a.walk_parking_fix:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_fix import configure
        configure(cfg,True)
    if a.walk_low_height_wheel_dr:
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.low_height_wheel_dr import configure
        configure(cfg,True)
    three_heights=getattr(cfg,'walk_parking_fix',False) or getattr(cfg,'walk_low_height_wheel_dr',False)
    if three_heights and a.parking_checkpoint is None:
        p.error('The three-height physical precheck requires --parking-checkpoint')
    disturbances=from_task_config(cfg);a.output.mkdir(parents=True,exist_ok=False)
    reset_contract=RESET_V2_CONTRACT if a.history_version=='v2' else RESET_CONTRACT
    started=time.time();env=None;server=None;report=dict(passed=False,kind='physical-visible-precheck',num_envs=20,reset_contract=reset_contract,optimizer_updates=0,physics_steps=0)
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
        env=FudanEnv(20,seed=30001,randomized=True,reset_contract=reset_contract,disturbances=disturbances,cfg=cfg)
        report['physical_wheel_model']=env.wheel_physics_profile
        report['control']=section_dict(env.cfg.control)
        report['control_timing']=timing_record(env.cfg)
        fixture=a.output/'fixtures'
        # 预检用独立种子，不提前使用正式留出初态。
        items=[]
        for i,s in enumerate(samples()[:20]):
            sample=dict(s);sample['seed']=30001+i;sample['id']=f'precheck_{i}';items.append(sample)
        if use_training_parameters:
            # 新配方预检保留实际训练随机参数，不被旧验收夹具覆盖。
            env.reset_idx(torch.arange(env.num_envs,device=env.device))
            if three_heights:
                from scripts.agent.fudan_ppo_walk.check_parking_fix import ParkingPhysics
                parking=ParkingPhysics(env)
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
        steps=max(200,int(np.ceil(disturbances.push_interval_s/.01))+2) if disturbances.pushes else 200
        actions=torch.zeros(20,6,device=env.device)
        if parking is None:
            observation=nullcontext()
        else:
            physical_step=env.env.sim.step
            def observe_step():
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
                        chosen=parking_policy.act_inference(obs,env.history)[0]
                        result=env.step(chosen,auto_reset=a.training_resets,resample=False)
                    obs=result[0]
                if env.env.sim.wp_data.overflow.numpy().any():raise RuntimeError('Precheck GPU capacity overflow')
                report['episode_completions']+=int(result[3].sum().item())
                rows.extend(torch.stack(env.action.substep_rows).cpu().numpy());poses.append(env.env.sim.data.qpos.cpu().numpy().copy())
                report['physics_steps']+=env.cfg.control.decimation
                if server is not None:
                    if step%3==0:scene.update(env.env.sim.data)
                    time.sleep(max(0.,.01-(time.time()-tick)))
        if parking is not None:
            report['parking_physics']=parking.report()
            if getattr(cfg,'walk_low_height_wheel_dr',False):
                from scripts.agent.fudan_ppo_walk.check_low_height_wheel_dr import wheel_friction_check
                report['parking_physics']['wheel_friction']=wheel_friction_check(env)
            if report['episode_completions'] or not report['parking_physics']['passed']:
                raise RuntimeError(f'Low/high parking physical precheck failed: {report["parking_physics"]}')
        rows=np.asarray(rows);poses=np.asarray(poses);origins=env.env.scene.env_origins.cpu().numpy()
        for i in range(20):
            q=poses[:,i].copy();q[:,:3]-=origins[i]
            np.savez_compressed(a.output/f'precheck_{i}.npz',**arrays(rows[:,i],q,physics_dt=env.cfg.sim.dt,policy_dt=env.dt))
        report.update(passed=True,initial=initial,validation_engine='gpu',
            action_delay_steps=env.action.disturbances.action_steps.cpu().tolist(),
            sensor_delay_steps=env.action.disturbances.sensor_steps.cpu().tolist(),
            push_count=env.action.disturbances.push_count.cpu().tolist(),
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

if __name__=='__main__':main()
