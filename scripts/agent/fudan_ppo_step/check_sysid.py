"""Walk 4400 台阶配方的 20 环境专项与 4096 环境整轮反传，拦截全部 Adam 更新。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import PropertyMock, patch

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.direct_can import legacy, NOISE, source_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import (
    FudanStepCfg, FudanStepCfgPPO, SYSID_EXPLORE, SYSID_RECIPES, WALK4400, WALK4400_SHA, recipe_record,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import StepRunner
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, timing_record
from ct_mjlab.fudan_ppo_walk.contract import MOTORS, RESET_CONTRACT
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner, sha
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import SYSID_FULL, SYSID_FIXED, SYSID_HANDOFF
from .check import contact_friction, source_fingerprint, scoring_checks
from .prepare_symmetric_wait import check_symmetric
from .prepare_turn_friction import check_random_friction
from .remote_training import same_state, write


def weights_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def span(x):
    return [float(x.min()), float(x.max())]


def bounded(x, bounds):
    low, high = span(x)
    assert bounds[0]-1e-6 <= low <= high <= bounds[1]+1e-6, (low, high, bounds)
    return [low, high]


def physics(env):
    sim, action = env.env.sim, env.action
    d = env.cfg.domain_rand
    assert env.cfg.sim.wheel_model == 'fitted_g1_symmetric'
    assert tuple(MOTORS) == ('lf0','lf00','lfwheel','rf0','rf00','rfwheel')
    assert env.reset_contract == RESET_CONTRACT
    assert timing_record(env.cfg) == dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
    assert (action.cfg.leg_stiffness,action.cfg.leg_damping,action.cfg.wheel_stiffness,
            action.cfg.wheel_damping) == (20.,1.,.1,0.)
    model = sim.mj_model
    dofs = [model.joint('robot/'+name).dofadr[0] for name in ('lfwheel','rfwheel')]
    wheel = sim.model.dof_frictionloss[:,dofs]
    assert wheel.shape == (env.num_envs,2) and d.wheel_friction_range == [.08,.25]
    assert torch.equal(wheel,env.env._fudan_parameters['wheel_friction_nm'])
    assert (wheel[:,0] != wheel[:,1]).any()
    assert all(torch.unique(side).numel() > 1 for side in wheel.T)
    if env.num_envs == 4096:
        assert abs(torch.corrcoef(wheel.T)[0,1]) < .08
        assert (wheel.mean(0)-.165).abs().max() < .005
    base = action._base_id
    ids = env.robot.indexing.body_ids
    default = sim.get_default_field('body_mass')
    total = sim.model.body_mass[:,ids].sum(-1)
    assert abs(float(default[ids].sum())+3.7054-17.10)<1e-4
    local = env.robot.body_names.index('base_link')
    mass = default[ids].clone()
    bounds = []
    for i in (0,1):
        m = mass.clone()
        m[local] += d.added_mass_range[i]
        bounds.append(m*d.mass_scale_range[i])
    assert (sim.model.body_mass[:,ids]>=bounds[0]-1e-5).all()
    assert (sim.model.body_mass[:,ids]<=bounds[1]+1e-5).all()
    ratio = sim.model.body_mass[:,base]/default[base]
    torch.testing.assert_close(sim.model.body_inertia[:,base],sim.get_default_field('body_inertia')[base]*ratio[:,None])
    com = sim.model.body_ipos[:,base]-sim.get_default_field('body_ipos')[base]
    torch.testing.assert_close(com,env.env._fudan_parameters['com'])
    assert d.com_offset == [.021,0.,0.]
    bounded(com-com.new_tensor(d.com_offset),d.com_range)
    assert action.hip_torque_response_enabled and action.cfg.spring_force_limit_n == 250.
    for field in (model.actuator_forcerange,model.actuator_ctrlrange):
        np.testing.assert_equal(field[action._spring_ids.tolist()],[[0.,250.]]*2)
    groups = action._hip_response_groups
    return dict(total_mass_kg=span(total),com_x_mm=span(com[:,0]*1000),
        hip_delay_ms=[bounded(action.hip_torque_delays_ms[:,groups==i],d.hip_torque_delay_ms[i]) for i in (0,1)],
        hip_tau_ms=[bounded(action.hip_torque_time_constants_ms[:,groups==i],d.hip_torque_tau_ms[i]) for i in (0,1)],
        hip_friction_nm=bounded(sim.model.dof_frictionloss[:,action._motor_v_adr[action._leg_action_ids]],d.hip_friction_range),
        wheel_dofs=list(map(int,dofs)), wheel_friction_nm=[bounded(x,d.wheel_friction_range) for x in wheel.T],
        wheel_lr_correlation=float(torch.corrcoef(wheel.T)[0,1]),preview_nm=wheel[:20].tolist(),
        wheel_delay_ms=bounded(action.disturbances.action_steps,d.delay_ms_range),
        sensor_delay_ms=bounded(action.disturbances.sensor_steps,d.sensor_delay_ms_range),
        spring_limit_n=250.,spring_bias_n=span(action._spring_force_bias))


@torch.no_grad()
def command_checks(env, runner):
    ids = torch.arange(env.num_envs,device=env.device)
    flat = env.modes == 0
    assert flat.sum()==6 and (env.modes[~flat]==1).all()
    assert (env.terrain.terrain_levels[~flat]==1).all() and (env.terrain.terrain_levels[flat]==0).all()
    step = env.cfg.step
    commands, modes = [], []
    for _ in range(256):
        env.resample(ids)
        commands.append(env.commands.clone())
        modes.append(env.command_mode.clone())
    v,y,h = torch.stack(commands).unbind(-1)
    m = torch.stack(modes)
    wait = m == env.WAIT_TO_START
    assert (v[wait]==0).all() and (y[wait]==0).all()
    assert (h[:,~flat]==.35).all() and (y[:,~flat]==0).all()
    moving = ~flat & ~wait
    approach = bounded(v[moving],step.approach_speed)
    assert approach[0]<1.5<approach[1]
    assert all(((m==mode)&flat).any() for mode in (1,2,env.WAIT_TO_START))
    assert (v[flat & (v!=0.)]==1.5).all()
    turns = {}
    for name,speed,bounds in (('spin',0.,step.flat_spin_yaw_magnitude),('drive',1.5,step.flat_drive_turn_yaw_magnitude)):
        mask = flat & (v==speed) & (y!=0)
        turns[name] = bounded(y[mask].abs(),bounds)
        for sign in (-1,1):
            assert ((y[mask]*sign>0)&(h[mask]==.35)).any() and ((y[mask]*sign>0)&(h[mask]<=.30)).any()
    env.command_mode.fill_(env.WAIT_TO_START)
    env.command_elapsed.copy_(env.stop_command_step)
    env._advance_restart_commands()
    assert (env.commands[:,0]==1.5).all()
    for ticks, target in ((250,0.),(env.restart_pause_ticks,1.5),(300,0.)):
        env.command_elapsed[:] = ticks
        env._advance_restart_commands()
        assert (env.commands[flat,0]==target).all()
    # 教师过滤必须同时满足平地和低站姿。
    obs = torch.zeros(3,25,device=env.device)
    obs[:,8] = obs.new_tensor([.30,.35,.26])*5
    history = obs.repeat(1,5)
    assert runner.flat_preservation_loss(obs,history,obs.new_tensor([0,1,0]).bool()) is None
    assert runner.flat_preservation_loss(obs,history,obs.new_tensor([1,0,0]).bool()) is not None
    assert runner.flat_preservation_loss(obs,history,obs.new_zeros(3).bool()) is None
    if hasattr(step,'flat_stop_preservation_weight'):
        # 停车权重只作用于第一行。其余依次为转向、直行、高位停车、台阶停车。
        sample = obs.new_zeros(5,25)
        sample[:,8] = sample.new_tensor([.26,.26,.26,.35,.26])*5
        sample[1,7] = .125
        sample[2,6] = 3.
        hist = sample.repeat(1,5)
        low_flat = sample.new_tensor([1,1,1,1,0]).bool()
        reference,_ = runner.flat_teacher.act_inference(sample,hist)
        current,_ = runner.policy.act_inference(sample,hist)
        error = ((current-reference)/runner.flat_teacher.std).square().mean(1)
        expected = (error[:3]*error.new_tensor([.5,.1,.1])).mean()
        torch.testing.assert_close(runner.flat_preservation_loss(sample,hist,low_flat),expected)
        assert expected>0
    sub = ids[~flat][:2]
    env.finished[sub] = True
    env.crossed[sub] = torch.tensor([True,False],device=env.device)
    env.reset_idx(sub)
    assert env.terrain.terrain_levels[sub].tolist()==([2,1] if step.curriculum else [1,1])
    env.terrain.terrain_levels[~flat] = 1
    if hasattr(step,'settled_tracking_sigma'):
        check_parking(env)
    return dict(approach=approach,turns=turns,restart_vx=1.5,teacher_low_flat_only=True,
                parking_kernel_checked=hasattr(step,'settled_tracking_sigma'),
                curriculum=step.curriculum,zero_speed=check_symmetric(env,runner),scoring=scoring_checks())


def check_parking(env):
    """只检查零速奖励切换，真实 1 ms 物理和停车行为分别验证。"""
    env.reset()
    env.commands[:,:2] = 0.
    env.commands[4,1] = .5
    env.commands[5,0] = 1.5
    env.linear.zero_()
    env.zero_command_ticks.fill_(74)
    env.zero_command_ticks[3] = 73
    env.normal_support.fill_(True)
    env.normal_support[2] = False
    velocity = torch.zeros_like(env.robot.data.root_link_lin_vel_w)
    velocity[:,0] = .1
    velocity[0,0] = 0.
    velocity[1,:2] = velocity.new_tensor([.06,.08])
    with patch.object(type(env.robot.data),'root_link_lin_vel_w',new_callable=PropertyMock,return_value=velocity):
        _,terms = env.reward()
        sigma = vars(env.cfg.step).pop('settled_tracking_sigma')
        try:
            _,prior = env.reward()
        finally:
            env.cfg.step.settled_tracking_sigma = sigma
    for name in terms:
        if name!='tracking_lin_vel':
            torch.testing.assert_close(terms[name],prior[name],rtol=0.,atol=0.)
    reward = terms['tracking_lin_vel']
    torch.testing.assert_close(reward[:3],reward.new_tensor([1.,np.exp(-1.),0.])*env.dt)
    torch.testing.assert_close(reward[3:6],prior['tracking_lin_vel'][3:6],rtol=0.,atol=0.)
    assert torch.allclose(reward[6:],torch.full_like(reward[6:],np.exp(-1.)*env.dt))
    env.reset()


def full_randomization_check(env, teacher):
    d = env.cfg.domain_rand
    source = teacher['dr']
    before = legacy(env.cfg)
    assert before.normalization.noise_scales == source['noise_scales']
    assert env.cfg.normalization.noise_scales == NOISE and env.action.delay_legs
    assert d.ground_friction_range == d.friction_range == [.4,.95]
    for k, value in source['domain_rand'].items():
        if k not in ('ground_friction_range','friction_range'):
            assert getattr(before.domain_rand,k) == value,k
    fixed = FudanStepCfg(SYSID_FIXED)
    assert vars(fixed.commands)==vars(env.cfg.commands)
    handoff = env.cfg.step.version == SYSID_HANDOFF
    if handoff:
        old, new = recipe_record(FudanStepCfg(SYSID_FULL)), recipe_record(env.cfg)
        assert all(old[k]==new[k] for k in old if k not in ('step','rewards'))
        assert all(new['step'][k]==v for k,v in old['step'].items() if k not in ('version','zero_vx_nominal_state_scale'))
        assert all(new['rewards']['scales'][k]==v for k,v in old['rewards']['scales'].items())
    else:
        assert vars(fixed.rewards)==vars(env.cfg.rewards)
        assert vars(fixed.step) | {'version':SYSID_FULL} == vars(env.cfg.step)
    bands = {}
    for name,field in (('kp_scale','kp_range'),('kd_scale','kd_range'),
                       ('motor_strength','motor_strength_range'),('nominal_offset','nominal_offset_range')):
        limits = getattr(d,field)
        lo,hi = bounded(getattr(env.action,name),limits)
        assert hi-lo > .7*(limits[1]-limits[0])
        bands[name] = [lo,hi]
    gyro = env._roll_antishake
    bounded(gyro.frequency,[8.,12.])
    bounded(gyro.amplitude,[0.,1.8])
    assert (gyro.amplitude>0.).any()
    with torch.random.fork_rng(devices=[0]):
        a,_ = env.observations()
        b,_ = env.observations()
    scales = a.new_tensor(NOISE)
    delta = (b-a).abs().amax(0)
    assert (delta<=2*scales+1.e-5).all() and (delta[scales>0]>0).all()
    assert (delta[scales==0]==0).all()
    return dict(actual=bands,noise_delta=delta.tolist(),gyro_hz=span(gyro.frequency),
                gyro_amplitude=span(gyro.amplitude),walk_dr_verified=True,v16_commands_rewards_unchanged=not handoff)


def probe(version, source, n, dest, deadline):
    cfg = FudanStepCfg(version)
    configure_dr_scale(cfg,1.)
    assert cfg.inference.checkpoint == cfg.step.flat_teacher_path == WALK4400
    assert cfg.inference.checkpoint_sha256 == cfg.step.flat_teacher_sha256 == sha(WALK4400) == WALK4400_SHA
    ppo = FudanStepCfgPPO()
    torch.manual_seed(ppo.seed)
    saved = torch.load(source,map_location='cpu',weights_only=False)
    env = StepEnv(n,cfg=cfg,seed=ppo.seed,randomized=True)
    runner = None
    try:
        runner = StepRunner(env,train_cfg=ppo,log_dir=dest/'runner')
        resume = saved.get('task')=='fudan_ppo_step'
        if resume and n==4096:
            runner.load(source)
            assert same_state(saved['torch_rng'],torch.get_rng_state())
            assert same_state(saved['cuda_rng'],torch.cuda.get_rng_state_all())
            assert same_state(saved['terrain_levels'],env.terrain.terrain_levels)
            for opt,key in ((runner.alg.optimizer,'optimizer_state_dict'),(runner.alg.extra_optimizer,'encoder_optimizer_state_dict')):
                assert same_state(saved[key],opt.state_dict())
        elif resume:
            # 20 个世界仅验证同一组网络与物理，完整课程/优化器在 4096 世界核对。
            assert saved['training_recipe']==recipe_record(source_config(cfg,saved))
            runner.policy.load_state_dict(saved['model_state_dict'],strict=True)
            runner._load_flat_teacher()
        else:
            assert version == SYSID_EXPLORE and sha(source)==WALK4400_SHA
            runner.initialize_from_ppo(source)
        assert same_state(saved['model_state_dict'],runner.policy.state_dict())
        teacher = torch.load(WALK4400,map_location='cpu',weights_only=False)
        assert same_state(teacher['model_state_dict'],runner.flat_teacher.state_dict())
        before = weights_sha(runner.policy.state_dict())
        counts = (runner.primary_updates,runner.encoder_updates)
        checks = command_checks(env,runner) if n==20 else {}
        result = dict(num_envs=n,recipe=recipe_record(cfg),initialization_sha256=sha(source),
            teacher_sha256=WALK4400_SHA,weights_sha256_before=before,checks=checks,device=torch.cuda.get_device_name(),
            resume_learning_state=resume and n==4096,source_fingerprint=source_fingerprint(),optimizer_updates=0)
        if n==4096:
            runner.save('model_initial.pt')
        if cfg.step.curriculum:
            up = env.modes==1
            env.terrain.terrain_levels[up] = torch.arange(int(up.sum()),device=env.device)%(len(cfg.step.heights)-1)+1
        extra = 300 if n==20 else 0
        friction = []
        with torch.inference_mode():
            obs,critic,history = runner.initialize_rollout()
            assert torch.equal(history,obs.repeat(1,5))
            result['physical'] = physics(env)
            if version == SYSID_HANDOFF and n == 20:
                from .check_handoff_rewards import check_handoff_rewards
                result['handoff_rewards'] = check_handoff_rewards(env)
            if version in (SYSID_FULL, SYSID_HANDOFF):
                result['full_randomization'] = full_randomization_check(env,teacher)
            for tick in range(extra+runner.num_steps_per_env):
                if time.time()>deadline:
                    raise TimeoutError('Step SYSID precheck timed out')
                if tick < extra:
                    actions,_ = runner.policy.act_inference(obs,history)
                else:
                    actions = runner.alg.act(obs,history,critic)
                obs,critic,reward,done,info,history = env.step(actions)
                assert info['terrain_valid'].all() and set(info['terms'])==set(cfg.rewards.scales)
                assert all(torch.isfinite(t).all() for t in (obs,critic,reward,history))
                assert (obs.shape,critic.shape,history.shape,actions.shape)==((n,25),(n,141),(n,125),(n,6))
                assert torch.equal(obs,history[:,-25:]) and history.abs().max()<=100
                if tick>=extra:
                    runner.alg.process_env_step(reward,done,info,obs)
                if n==20:
                    friction.append(contact_friction(env,include_range=True))
            runner.alg.compute_returns(torch.cat((critic,runner.policy.encode(history)),-1))
        calls = dict(primary_updates=0,encoder_updates=0)

        def intercept(self, optimizer, counter):
            gradients = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            calls[counter] += 1

        # 保留 Step 自己的教师反传回调，仅在基类实际提交梯度之前拦截。
        with patch.object(FudanRunner,'optimizer_step',intercept):
            assert np.isfinite(runner.alg.update()).all()
        assert calls == dict(primary_updates=20,encoder_updates=20)
        assert counts==(runner.primary_updates,runner.encoder_updates)
        assert all(p.grad is None for p in runner.flat_teacher.parameters())
        assert same_state(saved['model_state_dict'],runner.policy.state_dict())
        assert not env.contacts.capacity_overflow.any()
        assert not any(row['ray_missed'] for row in env.episode_rows)
        if friction:
            result['contacts'] = check_random_friction(env,friction)
        result.update(passed=True,physics_steps=env.contacts.total_ticks,weights_sha256_after=weights_sha(runner.policy.state_dict()),
            backward=calls,capacity_overflow=False,ray_failure_worlds=0,contact_peak=int(env.contacts.global_contact_peak),
            constraint_peak=int(env.contacts.constraint_peak),free_memory_bytes=torch.cuda.mem_get_info()[0])
        write(dest/'report.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('physical','checks','recipe')}),flush=True)
        return result
    finally:
        if runner:
            runner.writer.close()
        env.close()


def smoke(checkpoint, output):
    import onnx
    subprocess.run(['bash','scripts/mjlab.sh','fudan-ppo-walk','export','--checkpoint',str(checkpoint),
                    '--output',str(output)],check=True)
    graph = onnx.load(output/'policy.onnx')
    onnx.checker.check_model(graph,full_check=True)
    interface = json.loads((output/'interface.json').read_text())
    assert interface['checkpoint_sha256']==sha(checkpoint) and interface['reset_contract']==RESET_CONTRACT
    assert interface['input']=={'obs':[1,25],'obs_history':[1,125]} and interface['output']=={'actions':[1,6]}
    assert interface['cpu_onnx_max_abs_error']<1e-4
    return dict(passed=True,onnx_sha256=sha(output/'policy.onnx'),checkpoint_sha256=sha(checkpoint),
                weights_sha256=weights_sha(torch.load(checkpoint,map_location='cpu',weights_only=False)['model_state_dict']),
                max_error=interface['cpu_onnx_max_abs_error'])


def verify_proof(proof, source, n):
    if n!=4096 or proof.get('kind')!='step_gpu_precheck' or proof.get('physics_steps',0)<2000:
        raise ValueError('Missing SYSID physics precheck')
    if proof['recipe']['step']['version'] == SYSID_HANDOFF and not proof.get('handoff_rewards',{}).get('passed'):
        raise ValueError('Missing v20 handoff reward checks')
    for item,count in ((proof,20),(proof['capacity'],4096)):
        if not (item['num_envs']==count and item['passed'] and not item['capacity_overflow']
                and item['ray_failure_worlds']==item['optimizer_updates']==0 and item['physics_steps']>=480
                and item['recipe']==proof['recipe'] and item['source_fingerprint']==source_fingerprint()
                and item['backward']==dict(primary_updates=20,encoder_updates=20)
                and item['teacher_sha256']==WALK4400_SHA and item['initialization_sha256']==sha(source)
                and item['weights_sha256_before']==item['weights_sha256_after']==proof['onnx']['weights_sha256']
                and proof['onnx']['passed'] and proof['onnx']['max_error']<1e-4):
            raise ValueError('Invalid SYSID physics/capacity/export evidence')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--version',choices=SYSID_RECIPES,default=SYSID_EXPLORE)
    p.add_argument('--source',type=Path,default=Path(WALK4400))
    p.add_argument('--local-proof',type=Path,help='Reuse the identical, locally exported frozen network on L40')
    p.add_argument('--deadline',type=float,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(parents=True,exist_ok=False)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('No Adam updates during preflight')):
        report = probe(a.version,a.source,20,a.output/'physics',a.deadline)
        torch.cuda.empty_cache()
        report['capacity'] = probe(a.version,a.source,4096,a.output/'capacity',a.deadline)
        if a.local_proof:
            prior = json.loads(a.local_proof.read_text())
            verify_proof(prior,a.source,4096)
            assert prior['recipe']==report['recipe']
            report['onnx'] = prior['onnx']
        else:
            report['onnx'] = smoke(a.output/'capacity/runner/model_initial.pt',a.output/'onnx')
        report['kind'] = 'step_gpu_precheck'
        verify_proof(report,a.source,4096)
        write(a.output/'report.json',report)


if __name__ == '__main__':
    main()
