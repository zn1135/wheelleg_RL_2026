"""Prepare and run bounded historical Walk mechanical or output-gain experiments."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from scripts.agent.fudan_ppo_walk.run_torque_ablation import run_command

ROOT=Path(__file__).resolve().parents[3]
PYTHON=ROOT/'mjlab_training/.venv/bin/python'
XML=ROOT/'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'
MODULE='scripts.agent.fudan_ppo_walk.train_walk_experiment'
BASE=ROOT/'mjlab_training/configs/fudan_walk_mechanical.json'
XML_SHA='ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')



def recipe_config(recipe):
    cfg=json.loads(BASE.read_text())
    # 旧版每个物理步更新 PD，未启用新车轮摩擦覆盖。
    cfg['control']['pd_decimation']=1
    cfg['domain_rand']['ground_friction_range']=None
    cfg['sim']['wheel_motor_time_constant_range_ms']=None
    if recipe in ('no-external','height-wide'):
        cfg['domain_rand'].update(push_robots=False,external_force_range=[0.,0.],external_torque_range=[0.,0.])
    if recipe=='height-wide':
        cfg['rewards']['scales']['base_height']=5.
        cfg['rewards']['height_sigma']=.01
    if recipe=='output-gain':
        cfg['sim'].update(wheel_model='legacy_curve',wheel_motor_gain=.45)
        cfg['control']['wheel_stiffness']=.045
    return cfg


def apply_recipe(stack,recipe):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg,section_dict
    expected=recipe_config(recipe)
    for section,values in expected.items():
        for key,value in values.items():
            stack.enter_context(patch.object(getattr(FudanWalkCfg,section),key,value))
    # 注册器与预检必须使用同一套旧实验参数，仅在当前子进程生效。
    original=FudanWalkCfg.__init__
    def init(cfg,*,hip_spring_dr=False):
        original(cfg,hip_spring_dr=False)
    stack.enter_context(patch.object(FudanWalkCfg,'__init__',init))
    cfg=FudanWalkCfg()
    if {k:section_dict(getattr(cfg,k)) for k in expected}!=expected:
        raise ValueError('Walk configuration differs from the selected recipe')
    return cfg


def prepare(output,args):
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward,wheel_physics,height_reward
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config
    from ct_mjlab.fudan_ppo_walk.contract import RESET_V2_CONTRACT
    log=args.log_dir.resolve()
    if log.exists() or output==log or log in output.parents:raise ValueError('Use a separate new log directory')
    if sha(XML)!=XML_SHA:raise ValueError('Historical XML mismatch')
    start=0
    extra={}
    resumed=args.recipe=='output-gain'
    if resumed:
        model=args.resume.resolve()
        if sha(model)!=args.sha256:raise ValueError('Checkpoint hash mismatch')
        parent=torch.load(model,map_location='cpu',weights_only=False)
        start=parent['iterations']
        if parent['reset_contract']!=RESET_V2_CONTRACT or parent['partial_update'] or not parent['primary_updates']==parent['encoder_updates']==start*20:
            raise ValueError('Expected a complete v2 parent')
        source=args.parent_log.resolve() if args.parent_log else model.parent
        if sha(source/'model_final.pt')!=args.sha256:raise ValueError('Parent log mismatch')
        previous=json.loads((source/'effective-training-config.json').read_text())
        expected=recipe_config(args.recipe)
        for section,key in [('control','pd_decimation'),('domain_rand','ground_friction_range'),
                            ('sim','wheel_motor_time_constant_range_ms'),('sim','wheel_model')]:
            previous[section].setdefault(key,expected[section][key])
        # 区分首次加入输出倍率和沿用已有倍率的续训。
        first='wheel_motor_gain' not in previous['sim']
        if first:
            previous['sim'].update(wheel_motor_gain=.45,wheel_motor_delay_ms=0.,
                wheel_motor_time_constant_ms=0.,wheel_motor_torque_limit_nm=None)
        else:
            manifest=json.loads((source/'source_sha256.json').read_text())
            for name,digest in manifest.items():
                if name.startswith('mjlab_training/src/ct_mjlab/') and (not (ROOT/name).is_file() or sha(ROOT/name)!=digest):
                    raise ValueError(f'Parent training source changed: {name}')
        if previous!=expected:raise ValueError('Parent recipe mismatch')
        extra=dict(resume_checkpoint_sha256=args.sha256,source_num_envs=parent['num_envs'],
            expected_reset_contract=parent['reset_contract'],first_gain=first,leg_armature_kg_m2=.03159,
            source_physics_xml_sha256=XML_SHA)
    with ExitStack() as stack:
        cfg=apply_recipe(stack,args.recipe)
        budget=dict(recipe=args.recipe,resume_checkpoint=str(model) if resumed else None,
            start_iteration=start,target_iteration=start+args.iterations,iteration_budget=args.iterations,
            additional_iterations=args.iterations,num_envs=4096,rollout_steps=48,seed=1,log_dir=str(log),
            history_version='v2' if resumed else 'v3',disturbances=from_task_config(cfg).record(),
            command_sampling=command_config(cfg),posture_reward=posture_reward.from_task_config(cfg),
            height_reward=height_reward.from_task_config(cfg),actual_config=recipe_config(args.recipe),
            physical_wheel_model=wheel_physics.record(cfg.sim.wheel_model),xml_sha256=XML_SHA,
            created_unix=time.time(),**extra)
    output.mkdir(parents=True,exist_ok=False)
    write(output/'budget.json',budget)
    shutil.copy2(__file__,output/'launcher.py')
    shutil.copy2(XML,output/'training-model.xml')
    if not resumed:shutil.copy2(wheel_physics.PARAMETERS,output/'wheel_mechanical.json')


def worker(output,stage,budget):
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg,section_dict
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import wheel_physics,height_reward
    torch.set_num_threads(1)
    LOG=Path(budget['log_dir'])
    resumed=budget['recipe']=='output-gain'
    no_external=budget['recipe'] in ('no-external','height-wide')
    assert sha(XML)==XML_SHA==budget['xml_sha256']
    assert wheel_physics.record(budget['actual_config']['sim']['wheel_model'])==budget['physical_wheel_model']
    if resumed:assert sha(budget['resume_checkpoint'])==budget['resume_checkpoint_sha256']
    original_init=FudanEnv.__init__
    force_records=[]
    def checked_init(env,*args,**kwargs):
        original_init(env,*args,**kwargs)
        a=env.action;sim=env.env.sim;ids=a._wheel_action_ids;dofs=a._motor_v_adr[ids]
        legs=sim.model.dof_armature[:,a._motor_v_adr[[0,1,3,4]]]
        assert torch.allclose(legs,torch.full_like(legs,.03159),atol=1e-8,rtol=0)
        if resumed:
            motor=a.wheel_motor
            assert (a.cfg.leg_stiffness,a.cfg.leg_damping,a.cfg.wheel_stiffness,a.cfg.wheel_damping)==(60.,2.,.045,0.)
            assert motor.enabled and motor.gain.eq(.45).all() and motor.delay_steps.eq(0).all() and motor.tau_s.eq(0).all()
            assert torch.isinf(motor.limit).all()
            write(output/(stage+'-actual-control.json'),dict(num_envs=env.num_envs,leg_p=60.,leg_d=2.,wheel_p=.045,wheel_d=0.,
                armature_unique=torch.unique(legs).cpu().tolist(),wheel_gain_unique=torch.unique(motor.gain).cpu().tolist(),
                motor_strength_minmax=[float(a.motor_strength.min()),float(a.motor_strength.max())],
                disturbances=env.disturbance_config.record(),posture_reward=env.posture_reward_profile,physics_xml_sha256=sha(XML),
                wheel_extra_delay_ms=0.,wheel_time_constant_ms=0.,wheel_extra_torque_limit_nm=None))
            return
        assert (a.cfg.leg_stiffness,a.cfg.leg_damping,a.cfg.wheel_stiffness,a.cfg.wheel_damping)==(60.,2.,.1,0.)
        assert not a._wheel_speed_shaping and not a.wheel_motor.enabled and a.wheel_motor.gain.eq(1.).all()
        assert env.wheel_physics_profile==budget['physical_wheel_model']
        assert height_reward.from_task_config(env.cfg)==budget['height_reward']
        if no_external:
            state=a.disturbances
            assert not env.disturbance_config.pushes and not state.has_episode_wrench
            assert state.episode_wrench.eq(0).all() and state.push_count.eq(0).all()
            assert env.disturbance_config.external_force_range==env.disturbance_config.external_torque_range==(0.,0.)
            if stage=='precheck':
                # 核对关闭推扰后，即使到达原触发边界也不会产生推力。
                ticks=state.ticks.clone();state.ticks.fill_(state.push_interval-1)
                pulse=state.force(sim.data.qpos[:,3:7],a.push_force_scale)
                assert pulse.eq(0).all() and state.push_count.eq(0).all();state.ticks.copy_(ticks)
                original_step=sim.step;maximum=torch.zeros(2,device=env.device);count=[0]
                def observed_step(*args,**kwargs):
                    nonlocal maximum
                    external=sim.data.xfrc_applied
                    maximum=torch.maximum(maximum,torch.stack((external[:,:,:3].abs().max(),external[:,:,3:].abs().max())))
                    count[0]+=1
                    return original_step(*args,**kwargs)
                sim.step=observed_step
                force_records.append(lambda:(maximum.cpu().tolist(),count[0]))
        for name in ('armature','damping','frictionloss'):
            values=getattr(sim.model,'dof_'+name)
            if values.ndim==1:values=values.unsqueeze(0)
            expected=torch.tensor(budget['physical_wheel_model'][name],device=env.device)
            assert torch.allclose(values[:,dofs],expected.expand_as(values[:,dofs]),atol=1e-7,rtol=0),name
        write(output/(stage+'-actual-control.json'),dict(num_envs=env.num_envs,leg_p=60.,leg_d=2.,wheel_p=.1,wheel_d=0.,
            leg_armature_unique=torch.unique(legs).cpu().tolist(),physical_wheel_model=env.wheel_physics_profile,
            speed_curve=False,extra_output_layer=False,disturbances=env.disturbance_config.record(),height_reward=height_reward.from_task_config(env.cfg)))
    with ExitStack() as stack:
        apply_recipe(stack,budget['recipe'])
        stack.enter_context(patch.object(FudanEnv,'__init__',checked_init))
        actual=json.loads(json.dumps({name:section_dict(getattr(FudanWalkCfg(),name)) for name in budget['actual_config']}))
        assert actual==budget['actual_config']
        if stage=='precheck':
            from scripts.agent.fudan_ppo_walk import precheck
            with patch.object(sys,'argv',['precheck','--output',str(output/'precheck'),'--deadline',str(time.time()+(120 if resumed else 180)),
                '--viewer','viser','--port','8798','--history-version',budget['history_version'],'--training-resets']):precheck.main()
            if not no_external:return
            maximum,count=force_records[0]()
            proof=json.loads((output/'precheck/report.json').read_text())
            assert maximum==[0.,0.] and count>=1000 and not any(proof['push_count'])
            write(output/'precheck-zero-external.json',dict(passed=True,observed_GPU_integration_steps=count,
                maximum_external_force_N=maximum[0],maximum_external_torque_Nm=maximum[1],
                push_count=proof['push_count'],disabled_push_boundary_probe_passed=True,optimizer_updates=0))
        else:
            from ct_mjlab.scripts import train
            from ct_mjlab.rsl_rl.runners import fudan_on_policy_runner as runner
            old_snapshot=runner.snapshot
            def snapshot(path):
                old_snapshot(path);path=Path(path)
                shutil.copy2(__file__,path/'continuation-launcher.py')
                write(path/'effective-training-config.json',actual)
                shutil.copy2(output/'budget.json',path/'authorized-budget.json')
                target=path/'source/resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'
                shutil.copy2(XML,target)
            with patch.object(runner,'snapshot',snapshot):
                extra=['--resume',budget['resume_checkpoint'],'--preserve-history-v2'] if resumed else []
                train.main(['--task','fudan_ppo_walk','--num-envs','4096','--iterations',str(budget['additional_iterations']),
                    '--seed','1',*extra,'--precheck',str(output/'precheck/report.json'),'--log-dir',str(LOG)])


def run(output,budget):
    LOG=Path(budget['log_dir'])
    py=str(PYTHON)
    try:
        if budget.get('first_gain'):
            run_command(output,'responsecheck',[py,'-m','scripts.agent.fudan_ppo_walk.check_wheel_motor_response','--output',str(output/'response-check')])
        for stage in ('precheck','train'):
            result=output/'process-result.json' if stage=='train' else None
            run_command(output,stage,[py,'-u','-m',MODULE,stage,'--output',str(output)],result)
        if budget['resume_checkpoint']:
            run_command(output,'audit',[py,'-m','scripts.agent.fudan_ppo_walk.audit_resume_run','--experiment',str(output),'--output',str(output/'resume-audit.json')])
            result=json.loads((output/'resume-audit.json').read_text())
            assert result['passed'] and result['final_iteration']==budget['target_iteration']
        else:
            audit(output)
        status=dict(status='training_complete',finished_unix=time.time(),iterations_added=budget['additional_iterations'],
            final_iteration=budget['target_iteration'],checkpoint=str(LOG/'model_final.pt'),
            checkpoint_sha256=sha(LOG/'model_final.pt'),behavior_accepted=False)
        write(output/'status.json',status)
        if budget['resume_checkpoint'] and not budget['first_gain']:
            run_command(output,'evaluation',[py,'-u','-m','scripts.agent.fudan_ppo_walk.evaluate_output_gain','--experiment',str(output)])
            write(output/'status.json',dict(status,status='complete',finished_unix=time.time(),evaluation=str(output/'evaluation')))
    except BaseException as exc:
        write(output/'status.json',dict(status='failed',error=repr(exc),finished_unix=time.time(),automatic_retry=False))
        raise


def audit(output):
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    budget=json.loads((output/'budget.json').read_text())
    LOG=Path(budget['log_dir']);iterations=budget['iteration_budget']
    assert json.loads((output/'process-result.json').read_text())['returncode']==0
    initial=torch.load(LOG/'model_initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(LOG/'model_final.pt',map_location='cpu',weights_only=False)
    report=json.loads((LOG/'training_report.json').read_text())
    assert initial['iterations']==initial['transitions']==initial['primary_updates']==initial['encoder_updates']==0
    assert initial['resume_from'] is None and final['resume_from'] is None
    assert initial['initialization']==final['initialization']=='random_from_scratch_seed_1'
    assert not initial['optimizer_state_dict']['state'] and not initial['encoder_optimizer_state_dict']['state']
    assert report['stopped_by']=='iteration_budget' and report['iterations']==report['iteration_budget']==iterations
    assert final['iterations']==iterations and final['transitions']==report['transitions']==iterations*4096*48
    assert final['primary_updates']==final['encoder_updates']==iterations*20 and not final['partial_update']
    assert initial['physical_wheel_model']==final['physical_wheel_model']==budget['physical_wheel_model']
    assert initial['height_reward']==final['height_reward']==report['height_reward']==budget['height_reward']
    assert initial['disturbances']==final['disturbances']==budget['disturbances']
    if budget['recipe']!='mechanical':
        assert not initial['disturbances']['pushes']
        assert final['disturbances']['external_force_range']==final['disturbances']['external_torque_range']==[0.,0.]
        assert json.loads((output/'precheck-zero-external.json').read_text())['passed']
    assert all(torch.isfinite(v).all() for v in final['model_state_dict'].values())
    for name in ('optimizer_state_dict','encoder_optimizer_state_dict'):
        assert {int(v['step']) for v in final[name]['state'].values()}=={iterations*20}
    events=EventAccumulator(str(LOG),size_guidance={'scalars':0}).Reload()
    for tag in ['Train/reward',*['Rewards/'+name for name in final['reward_names']]]:
        assert [v.step for v in events.Scalars(tag)]==list(range(1,budget['iteration_budget']+1)),tag
    manifest=json.loads((LOG/'source_sha256.json').read_text())
    for name,digest in manifest.items():
        if name.startswith('mjlab_training/src/ct_mjlab/'):
            assert sha(LOG/'source/ct_mjlab'/name.removeprefix('mjlab_training/src/ct_mjlab/'))==digest,name
    write(output/'training-audit.json',dict(passed=True,iterations=iterations,from_scratch=True,
        transitions=final['transitions'],updates_each=iterations*20,checkpoint_sha256=sha(LOG/'model_final.pt'),behavior_accepted=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='mode',required=True)
    for mode in ('prepare','run','precheck','train'):
        cmd=commands.add_parser(mode)
        cmd.add_argument('--output',type=Path,required=True)
        if mode=='prepare':
            cmd.add_argument('--recipe',choices=('mechanical','no-external','height-wide','output-gain'),required=True)
            cmd.add_argument('--iterations',type=int,required=True,help='New iterations only')
            cmd.add_argument('--log-dir',type=Path,required=True)
            cmd.add_argument('--resume',type=Path)
            cmd.add_argument('--sha256')
            cmd.add_argument('--parent-log',type=Path)
    args=p.parse_args();output=args.output.resolve()
    if args.mode=='prepare':
        if args.iterations<=0:p.error('A positive iteration budget is required')
        if args.recipe=='output-gain':
            if not args.resume or not args.sha256:p.error('Output gain requires --resume and --sha256')
        elif args.resume or args.sha256 or args.parent_log:p.error('Only output-gain resumes a model')
        return prepare(output,args)
    budget=json.loads((output/'budget.json').read_text())
    if sha(output/'launcher.py')!=sha(__file__) or budget['actual_config']!=recipe_config(budget['recipe']):
        raise ValueError('Prepared launcher or configuration changed')
    if budget['additional_iterations']<=0 or budget['target_iteration']-budget['start_iteration']!=budget['additional_iterations'] or budget['iteration_budget']!=budget['additional_iterations']:
        raise ValueError('Inconsistent iteration budget')
    if Path(budget['log_dir']).exists():raise FileExistsError(budget['log_dir'])
    if args.mode=='run':run(output,budget)
    else:worker(output,args.mode,budget)


if __name__=='__main__':main()
