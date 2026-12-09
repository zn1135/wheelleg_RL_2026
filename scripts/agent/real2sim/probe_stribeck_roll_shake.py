"""Read-only four-way Stribeck and hip-drive ablation on MuJoCo Warp CUDA."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.signal import lfilter, welch
import torch

ROOT = Path(__file__).resolve().parents[3]
WALK = ROOT/'artifacts/fudan_ppo_walk'
REFERENCE = WALK/'20261207-walk-antishake-eval-01'
sys.path.insert(0, str(REFERENCE))
from replay import (RUNS, SHAS, audit_weights, batch_receipt, configure_delay, physics,
                    plant_context, plant_record, read, setup_fixtures, weight, write)
from score_pair import legs

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import configure_checkpoint_response
from ct_mjlab.fudan_ppo_walk.contract import MOTORS
from ct_mjlab.fudan_ppo_walk.measurement import gpu_row, update_evaluation_commands
from ct_mjlab.fudan_ppo_walk.policy import load_policy

OUTPUT = WALK/'20261207-walk-antishake-stribeck-probe-01'
PROFILES = {
    'P0': dict(stribeck=False, heights=(.22,.30), motor_lag=False),
    'P1': dict(stribeck=True, heights=(.22,.30), motor_lag=False),
    'P2': dict(stribeck=True, heights=(.15,.32), motor_lag=False),
    'P3': dict(stribeck=True, heights=(.15,.32), motor_lag=True),
}
SEEDS = (50001, 50002, *range(51001,51011))
TAU_S = (1.66,1.54,1.29,1.10)
VS, V_EPS = .12, .02
DT, POLICY_DT = .001, .01
TORQUE_DELAY, TORQUE_LAG = 3, .012
ALPHA = -math.expm1(-DT/TORQUE_LAG)
STARTS = (8.,13.,18.,23.)
DURATION = 28.
AXES = (0,1,3,4)
COLORS = ('#405382','#bb6330','#088365')
LABELS = {'a0-3000':'A0-3000','old-4000':'旧 4000','new-4000':'消抖 4000'}
PROTECTED = (
    'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml',
    'mjlab_training/src/ct_mjlab/envs/chuanliantui/gas_spring.py',
    'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk_config.py',
    'mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py',
)


def current_status():
    return subprocess.check_output(['git','status','--short'],cwd=ROOT)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def protocol():
    items=[]
    for speed in (0.,1.):
        for i,seed in enumerate(SEEDS):
            start=.22 if i%2==0 else .30
            case=dict(id=f'stribeck-initial-{start:.2f}',category='height-transition',duration=DURATION,
                      segments=[dict(start=0.,duration=DURATION,command=[speed,0.,start])])
            items.append(dict(id=f'vx{int(speed)}-{seed}',case=case,seed=seed,randomized=seed>=51000,
                              speed=speed,start=start,initial_high=bool(i%2)))
    return items


def command_tape(items, profile):
    time=np.arange(round(DURATION/POLICY_DT))*POLICY_DT
    tape=np.zeros((len(time),len(items),3),dtype=np.float32)
    for i,item in enumerate(items):
        start,end=profile['heights']
        if item['initial_high']:
            start,end=end,start
        h=item['start']+(start-item['start'])*np.clip((time-3.)/2.,0.,1.)
        for index,onset in enumerate(STARTS):
            h+=(end-start)*(-1)**index*np.clip((time-onset)/2.,0.,1.)
        tape[:,i,0]=item['speed']
        tape[:,i,2]=h
    return tape


def delay_tape(data, steps):
    return np.concatenate((np.zeros_like(data[:steps]),data[:-steps]),axis=0)


@torch.inference_mode()
def replay(folder, profile_name, name, checkpoint, items, commands):
    recipe=PROFILES[profile_name]
    plant=plant_record('refit180',15.,3.)
    tau_c=np.asarray(TAU_S,dtype=np.float32)*(.55 if recipe['stribeck'] else 1.)
    plant['hip_friction_nm']=tau_c.tolist()
    cfg=physics.FudanWalkCfg()
    cfg.control=SimpleNamespace(**checkpoint['control'])
    cfg.sim.dt=DT
    configure_checkpoint_response(cfg,checkpoint)
    cfg.normalization.noise_scales=list(checkpoint['dr']['noise_scales'])
    policy,_=load_policy(weight(name),'cuda:0')
    folder.mkdir(parents=True,exist_ok=False)
    sample_one=physics.sample_substep
    collected=[]
    actuator_ids,hip_dofs,other_dofs=(),None,None
    receipt=None

    def sample(env):
        result=sample_one(env)
        g=gpu_row(env)
        a=env.action_manager.get_term('pd')
        data=env.sim.data
        # 1 kHz physical motion, applied actuator loads, and pre-step audit channels.
        collected.append(torch.cat((g[:,[9,12,13]],data.actuator_force[:,actuator_ids],
            a._probe_request,a._probe_velocity,data.qfrc_applied[:,hip_dofs],a._control_actions,
            data.qfrc_applied[:,other_dofs].abs().amax(-1,keepdim=True)),dim=-1))
        return result

    with plant_context(plant), patch.object(physics,'sample_substep',sample):
        base_apply=physics.PhysicalAction.apply_actions

        def apply(a):
            base_apply(a)
            if a is not active:
                return
            data=a._env.sim.data
            v=data.qvel[:,hip_dofs]
            request=a._torques[:,a._leg_action_ids]
            a._probe_velocity=v
            a._probe_request=request
            if recipe['stribeck']:
                extra=-drop*torch.exp(-(v/VS).square())*torch.tanh(v/V_EPS)
                data.qfrc_applied[:,hip_dofs]=extra
            if recipe['motor_lag']:
                j=cursor[0] % len(ring)
                ring[j].copy_(request)
                delayed=ring[(j-TORQUE_DELAY)%len(ring)]
                lag_state.add_(ALPHA*(delayed-lag_state))
                a._entity.set_joint_effort_target(lag_state,joint_ids=a._physical_joint_ids[a._leg_action_ids])
                cursor[0]+=1

        with patch.object(physics.PhysicalAction,'apply_actions',apply):
            active=None
            env=physics.FudanEnv(len(items),seed=30001,randomized=True,cfg=cfg,
                reset_contract=checkpoint['reset_contract'],disturbances=configure_delay(cfg,plant))
            try:
                obs,critic=setup_fixtures(env,items,folder/'fixtures',plant)
                receipt=batch_receipt(env,obs,critic)
                active=env.action
                sim=env.env.sim
                hip_dofs=active._motor_v_adr[active._leg_action_ids]
                hip_q=active._motor_q_adr[active._leg_action_ids]
                other_dofs=torch.ones(sim.mj_model.nv,dtype=torch.bool,device=env.device)
                other_dofs[hip_dofs]=False
                actuator_ids=tuple(sim.mj_model.actuator(f'robot/{MOTORS[i]}_motor').id for i in AXES)
                assert np.equal(sim.mj_model.actuator_gainprm[list(actuator_ids),0],1.).all()
                assert active.action_delay_steps.eq(0).all() and not active.cfg.motor_response_time_constant_s
                assert not active.cfg.disturbances.pushes and not active.disturbances.has_episode_wrench
                assert sim.data.qfrc_applied.eq(0.).all()
                drop=sim.data.qvel.new_tensor(np.asarray(TAU_S,dtype=np.float32)-tau_c)
                if recipe['motor_lag']:
                    wheel_fifo=active.disturbances.action

                    def wheel_only_fifo(value):
                        sampled=wheel_fifo(value)
                        sampled[:,active._leg_action_ids]=value[:,active._leg_action_ids]
                        return sampled

                    active.disturbances.action=wheel_only_fifo
                    lag_state=sim.data.qvel.new_zeros((len(items),4))
                    ring=lag_state.new_zeros((TORQUE_DELAY+1,*lag_state.shape))
                    cursor=[0]
                frames=[]
                for tick,command in enumerate(commands):
                    obs=update_evaluation_commands(env,command,obs)
                    actor_gyro=obs[:,0].clone()
                    action,_=policy.act_inference(obs,env.history)
                    q=sim.data.qpos[:,hip_q].clone()
                    h=env.height.clone()
                    collected.clear()
                    obs,_,_,_,_,_=env.step(action,auto_reset=False,resample=False)
                    assert len(collected)==10
                    if sim.wp_data.overflow.numpy().any():
                        raise RuntimeError(f'Warp overflow {profile_name}/{name} at tick {tick}')
                    frames.append((torch.stack(collected).cpu().numpy(),
                                   torch.cat((q,h[:,None],actor_gyro[:,None],action.clamp(-100.,100.),
                                              (env.fail_ticks>100)[:,None]),dim=1).cpu().numpy()))
                    if tick%700==0:
                        print(profile_name,name,tick,'/',len(commands),flush=True)
            finally:
                env.close()
    raw=np.concatenate([frame[0] for frame in frames],axis=0)
    obs=np.stack([frame[1] for frame in frames])
    assert raw.shape==(round(DURATION/DT),len(items),26)
    assert np.isfinite(raw).all() and np.isfinite(obs).all()
    request,v,applied_extra,held_action,nonhip=raw[:,:,7:11],raw[:,:,11:15],raw[:,:,15:19],raw[:,:,19:25],raw[:,:,25]
    expected_extra=-(np.asarray(TAU_S)-tau_c)*np.exp(-(v/VS)**2)*np.tanh(v/V_EPS)
    extra_error=float(abs(applied_extra-expected_extra).max())
    assert extra_error<2e-6 and np.max(v*applied_extra)<=1e-8 and np.max(nonhip)==0.
    original_action=np.repeat(obs[:,:,6:12],10,axis=0)
    expected_action=delay_tape(original_action,15)
    if recipe['motor_lag']:
        expected_action[:,:,AXES]=original_action[:,:,AXES]
    fifo_error=float(abs(held_action-expected_action).max())
    assert fifo_error==0.
    expected_torque=lfilter([ALPHA],[1.,-(1.-ALPHA)],delay_tape(request,TORQUE_DELAY),axis=0) if recipe['motor_lag'] else request
    torque_error=float(abs(raw[:,:,3:7]-expected_torque).max())
    assert torque_error<5e-5,(profile_name,name,torque_error)
    np.savez_compressed(folder/'trajectory.npz',gyro_x=raw[:,:,0],roll_pitch=raw[:,:,1:3],
        hip_actual_nm=raw[:,:,3:7],hip_pos=obs[:,:,:4],height=obs[:,:,4],
        policy_gyro_x_after_fifo_and_noise=obs[:,:,5],action=obs[:,:,6:12],
        sustained_failure=obs[:,:,12].astype(bool))
    write(folder/'receipt.json',dict(initial=receipt,backend='mujoco_warp_gpu',optimizer_updates=0,
        checkpoint_sha256=SHAS[name],worlds=len(items),physics_steps_per_world=len(raw),overflow=0,
        model=plant,hip_static_upper_nm=TAU_S,hip_frictionloss_nm=tau_c.tolist(),
        hip_action_fifo_ms=0 if recipe['motor_lag'] else 15,wheel_action_fifo_ms=15,
        motor_pure_delay_ms=TORQUE_DELAY if recipe['motor_lag'] else 0,
        motor_torque_time_constant_ms=TORQUE_LAG*1000 if recipe['motor_lag'] else 0,
        actuator_force_max_error_nm=torque_error,extra_friction_max_formula_error_nm=extra_error,
        extra_friction_peak_by_hip_nm=abs(applied_extra).max(axis=(0,1)).tolist(),
        max_extra_mechanical_power_w=float((v*applied_extra).max()),
        nonhip_force_max_nm=float(nonhip.max()),action_fifo_max_error=fifo_error))
    print(profile_name,name,'torque error',torque_error,'extra force error',extra_error,flush=True)
    return receipt


def workspace_receipt():
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT)
    return dict(branch=git('branch','--show-current').decode().strip(),
        head=git('rev-parse','HEAD').decode().strip(),
        tracked_delta_sha256=hashlib.sha256(git('diff','--binary','HEAD')).hexdigest(),
        staged_delta_sha256=hashlib.sha256(git('diff','--binary','--cached')).hexdigest(),
        protected_sha256={p:sha(ROOT/p) for p in PROTECTED},
        checkpoint_sha256={n:sha(weight(n)) for n in RUNS})


def collect(output):
    state=workspace_receipt()
    assert state['branch']=='26_wheelleg' and state['checkpoint_sha256']==SHAS
    checkpoints=audit_weights()
    output.mkdir(parents=True,exist_ok=False)
    (output/'git-status-before.txt').write_bytes(current_status())
    write(output/'workspace-before.json',state)
    items=protocol()
    plan=dict(items=items,profiles=PROFILES,static_friction_upper_nm=TAU_S,vs_rad_s=VS,v_eps_rad_s=V_EPS,
        motor_torque_lag_ms=TORQUE_LAG*1000,motor_torque_delay_steps=TORQUE_DELAY,
        policy_dt_s=POLICY_DT,pd_dt_s=.005,physics_dt_s=DT,gyro_x_lowpass=False,actions_slew_bound=None,
        preconditioning=dict(start_s=3.,ramp_s=2.,first_main_ramp_s=STARTS[0]),
        ramp_onsets_s=STARTS,ramp_s=2.,duration_s=DURATION,transition_window_s=[0.,3.],
        separated_hold_window_s=[3.,5.],criterion=dict(peak_band_hz=[9.,11.],search_band_hz=[4.,20.],
            prominence_db=6.,matched_old_to_a0_power_ratio=2.,minimum_reproducing_seeds_at_one_speed=6,
            excludes_fallen_windows=True,both_transition_and_hold=True,physical_gyro_samples_per_s=1000))
    write(output/'plan.json',plan)
    reference=None
    for p,recipe in PROFILES.items():
        directory=output/p
        directory.mkdir()
        tape=command_tape(items,recipe)
        np.save(directory/'commands.npy',tape,allow_pickle=False)
        for name,model in checkpoints.items():
            initial=replay(directory/name,p,name,model,items,tape)
            if reference is None:
                reference=initial
            assert initial==reference,(p,name,{k for k in initial if initial[k]!=reference[k]})
    assert workspace_receipt()==state
    write(output/'collection-complete.json',dict(passed=True,trials=288,optimizer_updates=0,
        same_qpos_qvel_observation_history_rng_all_runs=True))
    print('All 12 groups complete, same GPU initialization hashes across P0–P3.',flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--phase',choices=('all','collect','report'),default='all')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.phase in ('all','collect'):
        collect(args.output)
    if args.phase in ('all','report'):
        report(args.output)


def spectrum(x):
    f,p=welch(x,fs=1./DT,nperseg=2000,noverlap=1000,detrend='constant')
    b=(f>=8.)&(f<=13.)
    target=(f>=9.)&(f<=11.)
    wide=(f>=4.)&(f<=20.)
    adjacent=((f>=7.)&(f<9.))|((f>11.)&(f<=13.))
    peak=f[wide][np.argmax(p[wide])]
    target_peak=f[target][np.argmax(p[target])]
    prominence=10.*np.log10(max(p[target].max(),1e-16)/max(np.median(p[adjacent]),1e-16))
    values=dict(power_8_13=float(np.trapezoid(p[b],f[b])),
        power_9_11=float(np.trapezoid(p[target],f[target])),
        peak_8_13_hz=float(f[b][np.argmax(p[b])]),dominant_4_20_hz=float(peak),
        target_peak_hz=float(target_peak),target_prominence_db=float(prominence),
        dominant_and_prominent=bool(9.<=peak<=11. and prominence>=6.))
    return values,f,p


def find_fall(roll_pitch,flag):
    raw=np.flatnonzero((abs(roll_pitch)>60.).any(axis=1))
    sustained=np.flatnonzero(flag)
    parts=[int(raw[0])] if len(raw) else []
    if len(sustained):
        parts.append(int(sustained[0])*10+9)
    return min(parts) if parts else None


def entries(folder,items,commands):
    with np.load(folder/'trajectory.npz',allow_pickle=False) as raw:
        d={k:v for k,v in raw.items()}
    rows=[];falls=[];psds={};raw_peaks=[]
    f=np.fft.rfftfreq(2000,DT)
    for j,item in enumerate(items):
        sid=item['id']
        fall=find_fall(d['roll_pitch'][:,j],d['sustained_failure'][:,j])
        fullmax=int(np.argmax(abs(d['gyro_x'][:,j])))
        if fall is not None:
            falls.append(dict(id=sid,speed=item['speed'],time_s=(fall+1)*DT))
        raw_peaks.append(dict(id=sid,abs_peak=float(abs(d['gyro_x'][fullmax,j])),
                              t_s=(fullmax+1)*DT,after_fall=bool(fall is not None and fullmax>=fall)))
        for index,start in enumerate(STARTS):
            a,b=(round(x/DT) for x in (start,start+3.))
            c=round((start+5.)/DT)
            lo,hi=(round(x/POLICY_DT) for x in (start,start+3.))
            key=f'{sid}/{index}'
            row=dict(key=key,id=sid,seed=item['seed'],speed=item['speed'],start_s=start,window=index,
                     target_height_m=float(commands[hi-1,j,2]),first_fall_s=(fall+1)*DT if fall is not None else None,
                     valid=bool(fall is None or fall>=b),hold_valid=bool(fall is None or fall>=c))
            if row['valid']:
                x=d['gyro_x'][a:b,j]
                anti=d['action'][lo:hi,j,AXES]
                anti=anti[:,:2]+anti[:,2:]
                _,dL=legs(d['hip_pos'][lo:hi,j])
                assert np.isfinite(dL).all(),key
                values,f,p=spectrum(x)
                psds[key]=p
                row.update(values,gyro_rms=float(np.sqrt(np.mean(x*x))),gyro_peak=float(abs(x).max()),
                    peak_time_s=float((a+int(abs(x).argmax())+1)*DT),
                    h_err_mm=float((abs(d['height'][lo:hi,j]-commands[lo:hi,j,2])*1000.).mean()),
                    dL_mm=float(dL.mean()),hip_peak_nm=float(abs(d['hip_actual_nm'][a:b,j]).max()),
                    front_rms=float(np.sqrt(np.mean(anti[:,0]**2))),rear_rms=float(np.sqrt(np.mean(anti[:,1]**2))),
                    front_p2p=float(np.ptp(anti[:,0])),rear_p2p=float(np.ptp(anti[:,1])))
                if row['hold_valid']:
                    hold,_,_=spectrum(d['gyro_x'][b:c,j])
                    row.update(hold_freq_hz=hold['dominant_4_20_hz'],hold_prominence_db=hold['target_prominence_db'],
                               hold_target_prominent=hold['dominant_and_prominent'],
                               hold_actual_height_m=float(d['height'][hi:round((start+5.)/POLICY_DT),j].mean()))
            rows.append(row)
    return rows,falls,raw_peaks,f,psds


FIELDS = ('gyro_rms','gyro_peak','power_8_13','power_9_11','peak_8_13_hz','dominant_4_20_hz',
          'front_rms','rear_rms','front_p2p','rear_p2p','h_err_mm','dL_mm')


def stats(rows,falls):
    valid=[r for r in rows if r['valid']]
    best=max(valid,key=lambda r:r['gyro_peak'],default=None)
    return dict(valid_windows=len(valid),total_windows=len(rows),falls=len(falls),
        median={key:float(np.median([r[key] for r in valid])) if valid else None for key in FIELDS},
        maxima=dict(peak_row=best,hip_peak_nm=max((r['hip_peak_nm'] for r in valid),default=None)),
        full_band_dominant_target=sum(r['dominant_and_prominent'] for r in valid),
        target_persistence_windows=sum(r['dominant_and_prominent'] and r.get('hold_target_prominent',False) for r in valid))


def fixed_pair(rows_a,rows_b,metric,speed=None,keys=None):
    a={r['key']:r for r in rows_a if r['valid']}
    b={r['key']:r for r in rows_b if r['valid']}
    common=sorted(a.keys()&b.keys())
    common=[key for key in common if (speed is None or a[key]['speed']==speed) and (keys is None or key in keys)]
    seeds=sorted({a[key]['seed'] for key in common})
    if not seeds:
        return dict(ratio=None,ci95=None,windows=0,seeds=0)
    values=np.array([np.median([np.log(max(b[key][metric],1e-14)/max(a[key][metric],1e-14))
                               for key in common if a[key]['seed']==seed]) for seed in seeds])
    rng=np.random.default_rng(20261207)
    bs=np.median(rng.choice(values,(10000,len(values))),axis=1)
    return dict(ratio=float(np.exp(np.median(values))),ci95=np.exp(np.quantile(bs,[.025,.975])).tolist(),
                windows=len(common),seeds=len(seeds))


def reproduction(rows,pair,speed):
    steady={r['seed'] for r in rows if r['speed']==speed and r['valid']
            and r['dominant_and_prominent'] and r.get('hold_target_prominent',False)}
    return dict(consistent_seeds=len(steady),matched_power_ratio=pair['ratio'],
                criterion_passed=bool(len(steady)>=6 and pair['ratio'] is not None and pair['ratio']>=2.))


def draw_psds(output,spectra,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(4,2,figsize=(10,11),sharex=True,sharey=True,layout='constrained')
    for i,stage in enumerate(PROFILES):
        for j,speed in enumerate((0.,1.)):
            ax=axes[i,j]
            # Plot the identical window keys for all three policies.
            common=set.intersection(*(set(spectra[stage,model][1]) for model in RUNS))
            ids=[r['key'] for r in rows[stage]['old-4000'] if r['speed']==speed and r['key'] in common]
            for name,color in zip(RUNS,COLORS,strict=True):
                f,all_p=spectra[stage,name]
                if ids:
                    p=np.median(np.stack([all_p[k] for k in ids]),axis=0)
                    use=(f>=4.)&(f<=20.)
                    ax.semilogy(f[use],np.maximum(p[use],1e-12),color=color,label=name)
            ax.axvspan(8.,13.,color='#dcdfe4',alpha=.5)
            ax.axvspan(9.,11.,color='#a6bed0',alpha=.4)
            ax.axvline(10.5,color='#586d79',ls=':',lw=1)
            ax.set_title(f'{stage}  |  vx command {speed:g} m/s  |  {len(ids)} matched windows')
            if j==0:ax.set_ylabel('Gyro X PSD (rad/s)²/Hz')
            if i==3:ax.set_xlabel('Frequency (Hz)')
    axes[0,0].legend(loc='upper right')
    fig.savefig(output/'stribeck_psd_comparison.png',dpi=150)
    plt.close(fig)


def pct(value):
    return '缺测' if value is None else f'{(1.-value)*100:+.1f}%'


def n(value,d=3):
    return '缺测' if value is None else f'{value:.{d}f}'


def power_text(value):
    return '缺测' if value is None else f'{value:.3e}'


def report(output):
    assert read(output/'collection-complete.json')['passed']
    plan=read(output/'plan.json')
    rows, data, spectra, uncut, audits={},{},{},{},{}
    keysets=[]
    for stage in PROFILES:
        commands=np.load(output/stage/'commands.npy',allow_pickle=False)
        data[stage]={};rows[stage]={};audits[stage]={}
        for policy in RUNS:
            folder=output/stage/policy
            rows[stage][policy], falls, uncut[stage,policy], f, p=entries(folder,plan['items'],commands)
            audits[stage][policy]=read(folder/'receipt.json')
            assert audits[stage][policy]['overflow']==audits[stage][policy]['optimizer_updates']==0
            spectra[stage,policy]=(f,p)
            data[stage][policy]=stats(rows[stage][policy],falls)
            data[stage][policy]['fall_entries']=falls
            keysets.append(set(p))
    all_common=set.intersection(*keysets)
    comparisons={}
    choices=[]
    for stage in PROFILES:
        groups={}
        base,old,new=[rows[stage][model] for model in RUNS]
        for speed in (0.,1.):
            contrast=fixed_pair(base,old,'power_9_11',speed)
            repro=reproduction(old,contrast,speed)
            same_common=fixed_pair(base,old,'power_9_11',speed,all_common)
            relevant=[r for r in old if r['valid'] and r['speed']==speed]
            new_full=data[stage]['new-4000']['fall_entries']
            x=dict(contrast=contrast,contrast_all_groups_common=same_common,reproduction=repro,
                new_falls=sum(r['speed']==speed for r in new_full))
            x['old_median_power9_11']=float(np.median([r['power_9_11'] for r in relevant])) if relevant else None
            x['candidate_vs_old']={field:fixed_pair(old,new,field,speed) for field in
                ('power_9_11','power_8_13','front_p2p','rear_p2p')}
            groups[f'{speed:g}']=x
            choices.append((repro['criterion_passed'],repro['consistent_seeds'],bool(contrast['ratio'] and contrast['ratio']>=2.),
                            x['old_median_power9_11'] or 0.,stage,speed))
        comparisons[stage]=groups
    _,_,_,_,best,speed=max(choices)
    best_case=comparisons[best][f'{speed:g}']
    reproduced=any(row['reproduction']['criterion_passed'] for cases in comparisons.values() for row in cases.values())
    biggest=max(((r['gyro_peak'],stage,policy,r) for stage,policies in rows.items()
                for policy,vec in policies.items() for r in vec if r['valid']),key=lambda v:v[0])
    biggest_old=max(((r['gyro_peak'],stage,r) for stage,policies in rows.items()
                    for r in policies['old-4000'] if r['valid']),key=lambda v:v[0])
    audit=dict(
        max_torque_formula_error_nm=max(v['actuator_force_max_error_nm'] for rr in audits.values() for v in rr.values()),
        max_stribeck_formula_error_nm=max(v['extra_friction_max_formula_error_nm'] for rr in audits.values() for v in rr.values()),
        maximum_nonhip_applied_nm=max(v['nonhip_force_max_nm'] for rr in audits.values() for v in rr.values()),
        max_action_fifo_error=max(v['action_fifo_max_error'] for rr in audits.values() for v in rr.values()))
    write(output/'summary.json',dict(reproduced=reproduced,best=dict(stage=best,speed=speed,**best_case),
        groups=data,comparisons=comparisons,gyro_max=dict(stage=biggest[1],policy=biggest[2],details=biggest[3]),
        gyro_max_old4000=dict(stage=biggest_old[1],details=biggest_old[2]),audit=audit,
        raw_max_peaks={f'{p}/{k}':max(v,key=lambda r:r['abs_peak']) for (p,k),v in uncut.items()},
        all_group_common_windows=len(all_common),policy_training_updates=0))
    entries_csv=[dict(profile=p,policy=k,**v) for p,rr in rows.items() for k,vec in rr.items() for v in vec]
    keys=list(dict.fromkeys(k for v in entries_csv for k in v))
    with (output/'per-window.csv').open('w',newline='') as file:
        wr=csv.DictWriter(file,keys)
        wr.writeheader();wr.writerows(entries_csv)
    draw_psds(output,spectra,rows)
    final_state=workspace_receipt()
    assert final_state==read(output/'workspace-before.json')
    assert current_status()==(output/'git-status-before.txt').read_bytes()
    write(output/'workspace-after.json',final_state)
    (output/'git-status-short.txt').write_bytes(current_status())
    lines=['# Walk Stribeck 横滚探针','']
    conclusion='达到预先设定的 GPU 自激判据。' if reproduced else 'P0–P3 均未复现稳定的 9–11 Hz 横滚自激。'
    lines+=[f'**{conclusion}**','',
        f"按持续谱峰、相对 A0 的差距和旧版绝对频带功率排序，最接近的是 {best}、{speed:g} m/s 指令。"
        f"旧 4000 在该组相对 A0 的 9–11 Hz 配对功率比为 {n(best_case['contrast']['ratio'],2)} 倍。"
        f"消抖 4000 的 8–13 Hz 功率降幅 {pct(best_case['candidate_vs_old']['power_8_13']['ratio'])}，"
        f"9–11 Hz 降幅 {pct(best_case['candidate_vs_old']['power_9_11']['ratio'])}，"
        f"前／后反相峰峰值降幅 {pct(best_case['candidate_vs_old']['front_p2p']['ratio'])}／"
        f"{pct(best_case['candidate_vs_old']['rear_p2p']['ratio'])}，摔倒 {best_case['new_falls']}/12。",
        '',
        '## GPU 探针口径','',
        '每档每策略 24 例（原地和 1 m/s 指令各 12 个相同种子）。所有档位的初态 qpos、qvel、预热状态、观测历史和 RNG 哈希一致。'
        '从相同 0.22／0.30 m 指令起步，3–5 秒用同斜坡预置本档端点，8、13、18、23 秒各做一次 2 秒慢拉，正反方向各两次。'
        '频谱用 1 kHz 原始机体角速度，过渡窗为起变后 0–3 s，后续独立保持窗为 3–5 s。'
        '只评价完整落在首次倒地前的窗。PSD 分辨率 0.5 Hz。机高 MAE 对齐高度指令，双腿差由四髋角闭链几何计算。',
        '',
        '复现门槛为同一速度下至少 6/12 旧版种子在同一次起变与保持中都出现 9–11 Hz 主峰，'
        '该峰高于相邻带中位功率 6 dB，并且旧版配对 9–11 Hz 功率至少为 A0 的 2 倍。'
        '倒地采用倾角绝对值超过 60°或原持续终止标记。'
        '变化百分比用同种子同过渡的比值，先按种子取中位数，再对种子取中位数。',
        '',
        'P0 为库仑摩擦和 0.22–0.30 m；P1 仅加入 Stribeck；P2 再把指令范围扩大到 0.15–0.32 m。'
        'P0–P2 的策略动作 FIFO 为 15 ms。P3 只把髋通道换成 PD 后 3 ms 纯力矩延迟与 12 ms 一阶滞后，'
        '轮通道仍走 15 ms 动作 FIFO及原轴端 2.713 ms 请求路径。观测统一为 3 ms，gyro X 直通。'
        'Stribeck 额外项严格在 v=0 时为零；靠近零速时总阻力达到该平滑曲线的峰值，再随速度接近 0.55 倍动摩擦。'
        '在 v=v_s 时额外项仍约为其包络的 e⁻¹，45% 是静动端点差。实际力矩和外力写入已逐 1 ms 验证。',
        '',
        '| 组别 | 策略 | 有效窗 /96 | 摔倒 /24 | gyro RMS／峰值中位 rad/s | 8–13／9–11 Hz 功率 | 8–13 带内主峰 Hz | 前／后反相 RMS | 前／后反相 P2P | 四髋峰矩 N·m | 机高 MAE mm | 左右腿长差 mm |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for stage,ds in data.items():
        for name,r in ds.items():
            m=r['median']
            lines.append(f"| {stage} | {LABELS[name]} | {r['valid_windows']}/96 | {r['falls']}/24 | "
                f"{n(m['gyro_rms'])}／{n(m['gyro_peak'])} | {power_text(m['power_8_13'])}／{power_text(m['power_9_11'])} | "
                f"{n(m['peak_8_13_hz'],1)} | {n(m['front_rms'])}／{n(m['rear_rms'])} | "
                f"{n(m['front_p2p'])}／{n(m['rear_p2p'])} | {n(r['maxima']['hip_peak_nm'],2)} | "
                f"{n(m['h_err_mm'],2)} | {n(m['dL_mm'],2)} |")
    lines+=['','## 递进对照','',
        '| 组别 | 指令 m/s | 旧／A0 9–11 Hz 功率比 | 四档三策略共有窗功率比 | 持续目标主峰种子 /12 | 消抖版相对旧版 9–11 Hz 降幅 |',
        '|---|---:|---:|---:|---:|---:|']
    for stage,rr in comparisons.items():
        for vx,r in rr.items():
            lines.append(f"| {stage} | {vx} | {n(r['contrast']['ratio'],2)} | "
                         f"{n(r['contrast_all_groups_common']['ratio'],2)} | {r['reproduction']['consistent_seeds']}/12 | "
                         f"{pct(r['candidate_vs_old']['power_9_11']['ratio'])} |")
    p3_walking=[r for r in rows['P3']['old-4000'] if r['speed']==1. and r['valid']]
    if p3_walking:
        peak=max(p3_walking,key=lambda r:r['gyro_peak'])
        delta=comparisons['P3']['1']['candidate_vs_old']
        lines+=['',f"P3 行进组的旧版最大陀螺峰值 {n(peak['gyro_peak'])} rad/s，"
                 f"该窗 8–13 Hz 带内谱峰 {n(peak['peak_8_13_hz'],1)} Hz，"
                 f"4–20 Hz 主峰 {n(peak['dominant_4_20_hz'],1)} Hz。"
                 f"这个工况下，新版的 9–11 Hz 功率降幅 {pct(delta['power_9_11']['ratio'])}，"
                 f"前／后反相峰峰值降幅 {pct(delta['front_p2p']['ratio'])}／{pct(delta['rear_p2p']['ratio'])}。"]
    row=biggest_old[2]
    all_row=biggest[3]
    lines+=['',f"旧 4000 的最大倒地前过渡窗 gyro X 峰值为 {biggest_old[0]:.3f} rad/s（{biggest_old[1]}、"
              f"{row['speed']:g} m/s、种子 {row['seed']}、该窗 4–20 Hz 主频 {row['dominant_4_20_hz']:.1f} Hz，"
              f"8–13 Hz 带内峰 {row['peak_8_13_hz']:.1f} Hz）。"
              f"三套策略全组最大值为 {biggest[0]:.3f} rad/s（{biggest[1]}、{LABELS[biggest[2]]}、"
              f"该窗 4–20 Hz 主频 {all_row['dominant_4_20_hz']:.1f} Hz）。",'',
        '| 满行程档 | 旧 4000 指令速度 m/s | 0.15 m 保持段实到中位 m | 0.32 m 保持段实到中位 m |',
        '|---|---:|---:|---:|']
    for stage in ('P2','P3'):
        for vx in (0.,1.):
            achieved=[]
            for target in (.15,.32):
                actual=[r['hold_actual_height_m'] for r in rows[stage]['old-4000'] if
                        r['speed']==vx and 'hold_actual_height_m' in r and np.isclose(r['target_height_m'],target)]
                achieved.append(n(float(np.median(actual)) if actual else None))
            lines.append(f"| {stage} | {vx:g} | {' | '.join(achieved)} |")
    lines+=['',
        f"GPU 核验最大外加摩擦误差 {audit['max_stribeck_formula_error_nm']:.2e} N·m，"
        f"最大施加髋力矩误差 {audit['max_torque_formula_error_nm']:.2e} N·m，"
        f"动作 FIFO 最大误差 {audit['max_action_fifo_error']:.1f}，非髋外加力最大值 {audit['maximum_nonhip_applied_nm']:.1f}。"
        '三份权重、保护文件和已有工作树差异前后相同。零训练更新，无 Git 提交或推送。',
        '',
        '`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python scripts/agent/real2sim/probe_stribeck_roll_shake.py --output <新目录>`。',
        '',
        '[对照频谱](stribeck_psd_comparison.png) · [逐窗数据](per-window.csv) · [汇总](summary.json) · '
        '[冻结方案](plan.json) · [git status --short](git-status-short.txt)']
    if not reproduced:
        lines+=['','后续优先把实机同一段变高的四髋请求、反馈力矩和 gyro X 时间对齐，'
                 '比较 10.5 Hz 的相位和相干性，并确认谱峰在高度保持窗仍存在。']
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Reproduced:',reproduced,'closest:',best,speed,'old max:',biggest_old[0],flush=True)


if __name__=='__main__':
    main()
