"""Paired GPU parking/zero-command validation after the authorized output-gain continuation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.agent.fudan_ppo_walk.run_torque_ablation import ROOT, PYTHON, run_command


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def write_yaw(base,start,output,end):
    yaw_rows=[]
    for number,parent in ((start,base),(end,output)):
        folder=parent/f'zero{number}/no_external'
        protocol=json.loads((folder/'protocol.json').read_text())
        # 姿态与位置按不同周期记录，分别换算末五秒的起点。
        pose_start=-1-round(5/protocol['policy_dt'])
        position_start=-1-round(5/protocol['control_dt'])
        for sample in protocol['samples']:
            with np.load(folder/'traces'/f'{sample["id"]}.npz') as trace:
                w,x,y,z=trace['qpos'][:,3:7].T
                yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
                yaw_rows.append(dict(model=number,sample_id=sample['id'],
                    yaw_total_deg=float(np.rad2deg(yaw[-1]-yaw[0])),
                    yaw_last5s_deg=float(np.rad2deg(yaw[-1]-yaw[pose_start])),
                    last5s_horizontal_displacement_m=float(np.linalg.norm(trace['position'][-1,:2]-trace['position'][position_start,:2]))))
    write(output/'zero-yaw-comparison.json',dict(rows=yaw_rows,physics_steps=0,policy_forwards=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True,help='Directory containing budget.json')
    p.add_argument('--output',type=Path,help='New directory, default: EXPERIMENT/evaluation')
    p.add_argument('--checkpoint',type=Path,help='Complete intermediate checkpoint')
    p.add_argument('--baseline-evaluation',type=Path,help='Completed evaluation containing the parent model')
    a=p.parse_args()
    interim=a.checkpoint is not None
    if interim != (a.baseline_evaluation is not None) or (interim and not a.output):
        p.error('Interim evaluation requires --checkpoint, --baseline-evaluation and --output together')
    experiment=a.experiment.resolve()
    output=a.output.resolve() if a.output else experiment/'evaluation'
    if output.exists():raise FileExistsError(output)
    budget=json.loads((experiment/'budget.json').read_text())
    start=budget['start_iteration'];end=budget['target_iteration']
    log=Path(budget['log_dir']);parent=Path(budget['resume_checkpoint'])
    parent_sha=budget['resume_checkpoint_sha256']
    # 只复用相同控制配方，避免把其他实验套入固定的 0.45 对照。
    cfg=budget['actual_config'];control=cfg['control']
    sim=cfg['sim']
    if (control['leg_stiffness'],control['leg_damping'],control['wheel_stiffness'],sim['wheel_motor_gain'])!=(60.,2.,.045,.45):
        raise ValueError('Expected leg P60/D2, wheel P0.045 and output gain 0.45')
    if (budget['leg_armature_kg_m2'],sim['wheel_motor_delay_ms'],sim['wheel_motor_time_constant_ms'],
        sim['wheel_motor_torque_limit_nm'])!=(.03159,0.,0.,None):
        raise ValueError('Incompatible armature or wheel motor profile')
    if end<=start or end-start!=budget['additional_iterations'] or sha(parent)!=parent_sha:
        raise ValueError('Invalid iteration budget or parent checkpoint')
    manifest=json.loads((log/'source_sha256.json').read_text())
    if not any(name.startswith('mjlab_training/src/ct_mjlab/') for name in manifest):
        raise ValueError('Missing training source hashes')
    for name,expected in manifest.items():
        if name.startswith('mjlab_training/src/ct_mjlab/') or name.endswith('.xml'):
            if sha(ROOT/name)!=expected:raise ValueError(f'Training source changed: {name}')
    if interim:
        import torch
        torch.set_num_threads(1)
        base=a.baseline_evaluation.resolve()
        status=json.loads((base/'status.json').read_text())
        if status['status']!='complete' or status['model_sha256'][str(start)]!=parent_sha or sha(base/f'models/model{start}.pt')!=parent_sha:
            raise ValueError('Baseline does not match parent checkpoint')
        for folder in (base/f'model{start}',base/f'zero{start}'):
            run=json.loads((folder/'run.json').read_text())
            if (run['sha256'],run['leg_p'],run['leg_d'],run['wheel_p'],run['wheel_motor_gain'])!=(parent_sha,60.,2.,.045,.45):
                raise ValueError(f'Incompatible baseline recording: {folder}')
        checkpoint=a.checkpoint.resolve();digest=sha(checkpoint)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        number=saved['iterations']
        if not start<number<end or saved['partial_update'] or not saved['primary_updates']==saved['encoder_updates']==number*20:
            raise ValueError('Expected a complete intermediate iteration within the budget')
        if not all(torch.isfinite(v).all() for v in saved['model_state_dict'].values()):
            raise ValueError('Non-finite model weights')
        end=number
        sources=[(end,checkpoint,digest)]
    else:
        base=output
        audit=json.loads((experiment/'resume-audit.json').read_text())
        if not audit['passed'] or (audit['initial_iteration'],audit['final_iteration'],audit['additional_iterations'])!=(start,end,end-start):
            raise ValueError('Resume audit does not match budget')
        final=log/'model_final.pt'
        if sha(final)!=audit['model_sha256']:raise ValueError('Final checkpoint hash mismatch')
        sources=[(start,parent,parent_sha),(end,final,audit['model_sha256'])]
    output.mkdir(parents=True,exist_ok=False);(output/'models').mkdir()
    if interim:
        write(output/'checkpoint.json',dict(source=str(checkpoint),sha256=digest,iteration=end,
            start_iteration=start,iterations_since_start=end-start,partial_update=False,finite=True,optimizer_updates=0))
    shutil.copy2(__file__,output/'evaluation-launcher.py')
    helpers=[Path(__file__),*[ROOT/'scripts/agent'/name for name in (
        'fudan_ppo_walk/diagnose_parking_posture.py','fudan_ppo_walk/evaluate.py',
        'fudan_ppo_walk/compare_parking_runs.py','fudan_ppo_walk/render_parking_comparison.py',
        'fudan_ppo_walk/report_parking_leg_motion.py','fudan_ppo_walk/score_v2.py',
        'fudan_ppo_walk/run_torque_ablation.py',
        'real2sim/probe_video_leg_parameters.py','real2sim/report_wheel_motor_response.py',
        'real2sim/report_video_leg_reproduction.py','motion/acceptance.py','motion/assess.py')]]
    helper_hashes={}
    for source in helpers:
        relative=source.relative_to(ROOT);target=output/'source'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        helper_hashes[str(relative)]=sha(target)
    write(output/'source_sha256.json',helper_hashes)
    write(output/'profiles.json',[dict(name='output_gain045',armature_scale=2.,wheel_motor_gain=.45)])
    models=[]
    for number,source,expected_sha in sources:
        model=output/'models'/f'model{number}.pt';shutil.copy2(source,model)
        if sha(model)!=expected_sha:raise ValueError(f"Model changed during copy: {source}")
        models.append((number,model))
    py=str(PYTHON)
    for number,model in models:
        folder=output/f'model{number}'
        run_command(output,f'parking-{number}',[py,'-m','scripts.agent.fudan_ppo_walk.diagnose_parking_posture',
            '--checkpoint',str(model),'--output',str(folder),'--leg-p','60','--leg-d','2',
            '--wheel-p','.045','--wheel-motor-gain','.45','--seconds','600' if interim else '360'])
        for group in ('no_external','configured_external'):
            cmd=[str(ROOT/'scripts/mjlab.sh'),'accept','--task','fudan_ppo_walk',
                '--recording',str(folder/group),'--output',str(folder/(group+'-acceptance'))]
            if number==end:cmd.extend(['--baseline',str(base/f'model{start}'/(group+'-acceptance')/'acceptance.json')])
            run_command(output,f'accept-{number}-{group}',cmd)
        # 零指令30秒单独采集，防止把制动后的暂态当成持续站立表现。
        zero=output/f'zero{number}';zero.mkdir()
        run_command(output,f'zero-{number}',[py,'-m','scripts.agent.real2sim.probe_video_leg_parameters',
            '--checkpoint',str(model),'--output',str(zero/'no_external'),'--leg-p','60','--leg-d','2','--wheel-p','.045',
            '--standstill','--duration-seconds','30','--profiles-json',str(output/'profiles.json'),'--seconds','600' if interim else '240'])
        # 共用视频渲染器需要的模型来源；轨迹与物理夹具保留在原采集目录。
        write(zero/'run.json',dict(checkpoint=str(model),sha256=sha(model),leg_p=60.,leg_d=2.,wheel_p=.045,wheel_motor_gain=.45))
        cmd=[str(ROOT/'scripts/mjlab.sh'),'accept','--task','fudan_ppo_walk',
            '--recording',str(zero/'no_external'),'--output',str(zero/'no_external-acceptance')]
        if number==end:cmd.extend(['--baseline',str(base/f'zero{start}/no_external-acceptance/acceptance.json')])
        run_command(output,f'accept-zero-{number}',cmd)
    before=base/f'model{start}';after=output/f'model{end}'
    run_command(output,'leg-motion',[py,'-m','scripts.agent.fudan_ppo_walk.report_parking_leg_motion',
        '--recordings',str(before),str(after),'--output',str(output/'leg-motion')])
    run_command(output,'parking-comparison',[py,'-m','scripts.agent.fudan_ppo_walk.compare_parking_runs',
        '--before',str(before),'--after',str(after),'--leg-motion',str(output/'leg-motion/leg-motion.json'),
        '--output',str(output/'comparison')])
    run_command(output,'zero-response',[py,'-m','scripts.agent.real2sim.report_wheel_motor_response',
        '--recordings',str(base/f'zero{start}/no_external'),str(output/f'zero{end}/no_external'),'--output',str(output/'zero-response')])
    write_yaw(base,start,output,end)
    run_command(output,'parking-video',[py,'-m','scripts.agent.fudan_ppo_walk.render_parking_comparison',
        '--before',str(before),'--after',str(after),'--samples','parking_2','parking_5','parking_8','--output',str(output/'parking-videos')])
    run_command(output,'zero-video',[py,'-m','scripts.agent.fudan_ppo_walk.render_parking_comparison',
        '--before',str(base/f'zero{start}'),'--after',str(output/f'zero{end}'),
        '--samples','output_gain045_h22','output_gain045_h26','output_gain045_h30','--output',str(output/'zero-videos')])
    external=json.loads((after/'configured_external-acceptance/acceptance.json').read_text())
    fallen=[r['sample_id'] for r in external['samples'] if r.get('terminated') or 'tilt_over60deg' in r.get('failure_reasons',[])]
    if fallen:
        run_command(output,'external-failure-video',[py,'-m','scripts.agent.fudan_ppo_walk.render_parking_comparison',
            '--before',str(before),'--after',str(after),'--group','configured_external',
            '--samples',fallen[0],'--output',str(output/'external-failure-video')])
    if interim:
        write(output/'status.json',dict(status='complete',iteration=end,sha256=digest,new_GPU_trajectories=21,
            reused_baseline_trajectories=21,optimizer_updates=0,full_behavior_accepted=False))
    else:
        write(output/'status.json',dict(status='complete',model_sha256={str(n):sha(m) for n,m in models},
            GPU_trajectories=42,training_updates=0,full_behavior_accepted=False))


if __name__=='__main__':main()
