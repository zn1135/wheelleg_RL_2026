"""fudan_ppo_step / replay analysis. Run with python -m scripts.agent fudan_ppo_step <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def diagnose_rays():
    """Capture first real Warp ray miss under stochastic actions; no optimizer updates."""
    import time
    from unittest.mock import patch
    import numpy as np
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    p=argparse.ArgumentParser(diagnose_rays.__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--num-envs',type=int,default=128)
    p.add_argument('--restore-rng',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    report=dict(optimizer_updates=0,ray_miss_reproduced=False,steps=0);env=None
    torch.set_num_threads(1);torch.manual_seed(1)
    try:
        with patch('torch.optim.Adam.step',side_effect=AssertionError('No updates')):
            policy,saved=load_policy(a.checkpoint,device='cuda:0')
            env=StepEnv(a.num_envs,seed=1)
            if len(saved.get('terrain_levels',[]))==a.num_envs:
                env.terrain.terrain_levels.copy_(saved['terrain_levels'].to(env.device))
                env.terrain.terrain_types.copy_(saved['terrain_types'].to(env.device))
            if a.restore_rng:
                torch.set_rng_state(saved['torch_rng'].cpu())
                torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
            original=env._update_state
            def update(ids=None):
                try:return original(ids)
                except FloatingPointError:
                    scan=env.env.scene['step_scan'];support=env.env.scene['step_support']
                    bad=(scan.data.distances<0).any(-1)|(support.data.distances<0).any(-1)
                    q=env.env.sim.data.qpos;origin=env.env.scene.env_origins
                    relative=q[:,:3]-origin
                    rows=[]
                    for i in bad.nonzero().flatten().tolist():
                        rows.append(dict(env=i,mode=int(env.modes[i]),level=int(env.terrain.terrain_levels[i]),
                            relative_root=relative[i].cpu().tolist(),gravity=env.gravity[i].cpu().tolist(),
                            scan_misses=int((scan.data.distances[i]<0).sum()),
                            support_misses=int((support.data.distances[i]<0).sum()),
                            scan_origins_min=scan._cached_world_origins[i].amin(0).cpu().tolist(),
                            scan_origins_max=scan._cached_world_origins[i].amax(0).cpu().tolist()))
                    np.savez_compressed(a.output/'failure.npz',qpos=q.cpu().numpy(),qvel=env.env.sim.data.qvel.cpu().numpy(),
                        origin=origin.cpu().numpy(),scan_distance=scan.data.distances.cpu().numpy(),
                        scan_origins=scan._cached_world_origins.cpu().numpy(),
                        support_distance=support.data.distances.cpu().numpy())
                    report.update(ray_miss_reproduced=True,affected=rows)
                    report.update(constraint_peak=int(env.contacts.constraint_peak),
                        capacity_overflow=bool(env.contacts.capacity_overflow.any()))
                    raise
            env._update_state=update
            obs,_,history=env.reset()
            with torch.inference_mode():
                for i in range(a.steps):
                    if time.time()>=a.deadline:raise TimeoutError('Diagnostic deadline')
                    report['steps']=i
                    obs,_,_,_,_,history=env.step(policy.act(obs,history))
                    if (i+1)%200==0:print(json.dumps(dict(completed_steps=i+1,optimizer_updates=0)),flush=True)
    except FloatingPointError as exc:report['captured_error']=str(exc)
    finally:
        if env is not None:env.close()
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


def inspect_orientation():
    """Measure hip-to-knee direction in recorded standing poses; kinematics only, no simulation."""
    import mujoco
    import numpy as np


    from scripts.agent.shared.files import sha256 as sha

    p=argparse.ArgumentParser(inspect_orientation.__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    reference=Path('artifacts/fudan_reference_step/20261115-reverse-01/runs/matched200')
    local=Path('artifacts/fudan_ppo_step/20261115-effect500-01/candidate-h30')
    inputs=[('reference',reference,'forward_v0.30_a+00.npz','base_Link_del',
             [('lf0_Joint','lf1_Joint','l_wheel_Link'),('rf0_Joint','rf1_Joint','r_wheel_Link')]),
            ('local',local,'traces/forward_h0.200_v0.30_a+0.npz','robot/base_link',
             [('robot/lf0','robot/lf1','robot/lfwheel'),('robot/rf0','robot/rf1','robot/rfwheel')])]
    rows=[]
    for name,folder,file,base,sides in inputs:
        model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'));data=mujoco.MjData(model)
        with np.load(folder/file) as trace:
            data.qpos[:]=trace['initial'] if 'initial' in trace else trace['qpos'][0]
        mujoco.mj_kinematics(model,data)
        rotation=data.xmat[model.body(base).id].reshape(3,3)
        vectors=[]
        for hip,knee,wheel in sides:
            h=data.xanchor[model.joint(hip).id]
            vectors.append(dict(hip=hip,hip_to_knee_body_m=((data.xanchor[model.joint(knee).id]-h)@rotation).tolist(),
                                hip_to_wheel_body_m=((data.xpos[model.body(wheel).id]-h)@rotation).tolist()))
        rows.append(dict(model=name,model_sha256=sha(folder/'model.mjb'),trace=str(folder/file),
                         trace_sha256=sha(folder/file),vectors=vectors))
    opposite=all(a['hip_to_knee_body_m'][0]*b['hip_to_knee_body_m'][0]<0
                 for a,b in zip(rows[0]['vectors'],rows[1]['vectors']))
    assert opposite
    report=dict(standing_knee_fold_direction_opposite=True,rows=rows,physics_steps=0,optimizer_updates=0,
                scope='Recorded starting poses in each body frame; different poses/robots. No dynamical reachability proof.')
    with args.output.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False))


def inspect_traditional_tracks():
    """只读检查传统台阶CSV；完成标记与几何高度不作为登台成功证据。"""
    import csv
    import io
    from zipfile import ZipFile

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np


    def inspect(source, output):
        output.mkdir(parents=True, exist_ok=False)
        report = dict(source=str(source.resolve()),
                      source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      scope='Offline CSV inspection only; no simulation or learning', tracks=[])
        fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        with ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if not name.endswith('.csv'):
                    continue
                raw = archive.read(name)
                reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
                rows = list(reader)
                data = {key: np.array([float(row[key]) for row in rows]) for key in reader.fieldnames}
                phase = data['stair_phase'].astype(int)
                active = np.isin(phase, [1, 2, 5])
                indices = np.flatnonzero(active)
                if not len(indices):
                    raise ValueError(f'{name}: no active stair phase')
                start, last = indices[0], indices[-1]
                # 各次独立对齐动作触发，不拼接不同上电的板端时间。
                t = (data['h7_us']-data['h7_us'][start])*1e-6
                dt = np.diff(data['h7_us'])*1e-6
                phase_runs = []
                for first, stop in zip(np.r_[0, np.flatnonzero(np.diff(phase))+1],
                                       np.r_[np.flatnonzero(np.diff(phase))+1, len(phase)]):
                    phase_runs.append(dict(phase=int(phase[first]), start_s=float(t[first]),
                        duration_s=float(t[stop]-t[first]) if stop<len(t) else float(t[-1]-t[first]+np.median(dt))))
                torque = np.stack([data['request_nm_'+joint] for joint in ('lf','lr','rf','rr')], axis=-1)
                peaks = {}
                for side in ('left', 'right'):
                    values = np.abs(data[side+'_angle_rad'])
                    index = indices[np.argmax(values[active])]
                    peaks[side] = dict(angle_abs_peak_rad=float(values[index]), peak_time_s=float(t[index]),
                        length_min_m=float(data[side+'_length_m'][active].min()),
                        length_max_m=float(data[side+'_length_m'][active].max()))
                post = np.arange(len(t))>last
                item = dict(file=Path(name).name, sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows),
                    finite=bool(all(np.isfinite(x).all() for x in data.values())),
                    dt_min_s=float(dt.min()), dt_max_s=float(dt.max()), dt_median_s=float(np.median(dt)),
                    sequence_contiguous=bool((np.diff(data['sequence'])==1).all()),
                    board_drops_change=float(np.ptp(data['board_drops'])),
                    fault_codes=np.unique(data['fault']).astype(int).tolist(),
                    active_trial_ids=np.unique(data['trial'][active]).astype(int).tolist(),
                    phase_runs=phase_runs, duration_s=float(t[last+1]) if last+1<len(t) else None,
                    active_pitch_abs_peak_deg=float(np.rad2deg(np.abs(data['pitch_rad'][active]).max())),
                    post_pitch_abs_peak_deg=float(np.rad2deg(np.abs(data['pitch_rad'][post]).max())) if post.any() else None,
                    active_hip_request_abs_peak_Nm=float(np.abs(torque[active]).max()),
                    left_right_angle_abs_difference_peak_rad=float(np.abs(data['left_angle_rad'][active]-data['right_angle_rad'][active]).max()),
                    leg_peaks=peaks,
                    terminal_control_condition=int(data['control_condition'][-1]),
                    terminal_result=int(data['stair_result'][-1]),
                    terminal_exit_reason=int(data['stair_exit_reason'][-1]))
                report['tracks'].append(item)
                label=Path(name).stem
                axes[0].plot(t, data['left_angle_rad'], alpha=.5, label=label)
                axes[0].plot(t, data['right_angle_rad'], alpha=.5, linestyle='--')
                axes[1].plot(t, data['left_length_m'], alpha=.5)
                axes[1].plot(t, data['right_length_m'], alpha=.5, linestyle='--')
                axes[2].plot(t, np.rad2deg(data['pitch_rad']), alpha=.5)
                axes[3].plot(t, np.abs(torque).max(axis=-1), alpha=.5)
            notes = [dict(file=name, text=archive.read(name).decode('utf-8-sig'))
                     for name in archive.namelist() if name.endswith('.md')]
        report['attached_notes_unverified'] = notes
        report['limitations'] = ['Stair height and external success labels absent',
            'No wheel contacts or root translation recorded',
            'Requested torques are not executed PPO actions',
            'Hip-to-wheel height is geometry, not measured ground clearance',
            'Left/right angle curves alone cannot establish first wheel contact or unloading']
        for axis, label in zip(axes, ['Virtual leg angle [rad]', 'Virtual leg length [m]',
                                     'Pitch [deg]', 'Max hip torque request [Nm]']):
            axis.set_ylabel(label)
            axis.grid(alpha=.25)
        axes[0].legend(ncol=5, fontsize=8)
        axes[0].set_title('10 traditional stair records; solid=left, dashed=right; no learning')
        axes[-1].set_xlabel('Time from phase 1 start [s]')
        fig.tight_layout()
        fig.savefig(output/'tracks.png', dpi=150)
        plt.close(fig)
        (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('attached_notes_unverified',)}, ensure_ascii=False, indent=2))

    parser = argparse.ArgumentParser(description=inspect_traditional_tracks.__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inspect(args.source, args.output)


def report_step_replay():
    """Bind an audited bounded step replay to its checkpoint and fully decoded videos."""

    import imageio.v2 as imageio
    import numpy as np


    from scripts.agent.shared.files import sha256 as sha


    def main():
        p=argparse.ArgumentParser(report_step_replay.__doc__)
        p.add_argument('--recording',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True)
        a=p.parse_args();root=a.recording
        protocol=json.loads((root/'replay/protocol.json').read_text())
        audit=json.loads((root/'audit/audit.json').read_text())
        checkpoint=json.loads((root/'checkpoint-verification.json').read_text())
        receipt=json.loads((root/'input-receipt.json').read_text())
        rows=json.loads((root/'replay/metrics.json').read_text())
        assert audit['passed'] and checkpoint['passed'] and protocol['optimizer_updates']==0
        assert protocol['all_networks_unchanged'] and protocol['all_finite']
        assert sha(Path(protocol['source_checkpoint']))==protocol['source_sha256']==receipt['checkpoint_sha256']
        groups=[]
        for height in sorted({row['height'] for row in rows if row['height']>0}):
            selected=[row for row in rows if row['height']==height]
            groups.append(dict(height_m=height,total=len(selected),landed=sum(row['landed'] for row in selected),
                task_passed=sum(row['task_score']['passed'] for row in selected),
                strict_parked=sum(row['parked'] for row in selected)))
        videos=[]
        for folder in sorted(root.glob('video-*')):
            media=json.loads((folder/'media.json').read_text());path=folder/'replay-1x.mp4'
            assert sha(path)==media['video_sha256']
            with imageio.get_reader(path) as reader:
                assert reader.get_meta_data()['fps']==media['fps']
                frames=sum(1 for _ in reader)
            assert frames==media['frames']
            trace_path=root/'replay/traces'/(media['case']+'.npz')
            assert sha(trace_path)==media['trace_sha256']==protocol['trace_sha256'][media['case']]
            row=next(row for row in rows if row['id']==media['case'])
            with np.load(trace_path,allow_pickle=False) as trace:
                n=int(trace['valid'].sum());g=trace['gravity'][n-1]
                pitch=float(np.degrees(np.arcsin(np.clip(g[0],-1,1))))
                roll=float(np.degrees(np.arctan2(-g[1],-g[2])))
                stops=np.flatnonzero(abs(trace['command'][:n,:2]).max(-1)<1e-6)
                last=dict(wheel_x_relative_edge_m=(trace['wheel_pos'][n-1,:,0]-trace['origin'][0]-1.2).tolist(),
                    wheel_z_m=trace['wheel_pos'][n-1,:,2].tolist(),
                    wheel_ground_height_m=trace['support_height'][n-1].tolist(),
                    normal_support=bool(trace['normal_support'][n-1]),roll_deg=roll,pitch_deg=pitch,
                    horizontal_speed_m_s=float(np.linalg.norm(trace['linear_world'][n-1,:2])))
            videos.append(dict(directory=folder.name,case=media['case'],frames=frames,fps=media['fps'],
                duration_s=media['duration_s'],full_decode_passed=True,
                first_wheel_top_support_s=row['first_wheel_top_support_s'],
                stop_command_s=float(stops[0]*.01) if len(stops) else None,
                stable_stop_s=row['task_score']['stable_stop_s'],last=last))
        result=dict(evidence_verified=True,checkpoint_iteration=checkpoint['iteration'],
            checkpoint_sha256=receipt['checkpoint_sha256'],source_fingerprint=protocol['source_fingerprint'],
            backend=protocol['backend'],cases=len(rows),groups=groups,videos=videos,
            optimizer_updates=0,full_task_accepted=False,flat47_evaluated=False,
            scope='Bounded nominal forward replay at fixed friction/delay; not a full stair/flat regression or deployment acceptance.')
        with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
        print(json.dumps(dict(groups=groups,videos=len(videos),evidence_verified=True)))

    main()
