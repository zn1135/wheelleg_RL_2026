"""Link frozen Jump actor inputs, deployed PD targets, and logged/closed-loop motion."""
import argparse
import json
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
from .attribute_right_target import GROUPS
from .audit_jetson_jump10 import col, groups, nearest, read_csv, save_json
from .replay_jetson_jump10_gpu import CHECKPOINT, WHEEL_FORWARD_SIGN, frozen_artifacts
from .render_real_log import H7_PROJECT_CONFIGS, MODEL, MirrorPose

TRIALS = ('02','04','06','08')
HIP_ACTION = [0,1,3,4]
WHEEL_ACTION = [2,5]
FEATURE = (
    'gyro_x','gyro_y','gyro_z','gravity_x','gravity_y','gravity_z','cmd_vx','cmd_yaw','cmd_height',
    'hip_LF_pos','hip_LR_pos','hip_RF_pos','hip_RR_pos',
    'hip_LF_vel','hip_LR_vel','wheel_L_vel','hip_RF_vel','hip_RR_vel','wheel_R_vel',
    'previous_hip_LF','previous_hip_LR','previous_wheel_L','previous_hip_RF','previous_hip_RR','previous_wheel_R',
)


class Geometry:
    def __init__(self):
        self.solver = MirrorPose(MODEL,H7_PROJECT_CONFIGS['H7_ros'])
        self.model,self.data = self.solver.model,self.solver.data
        self.wheels = [self.model.body(n).id for n in ('lfwheel','rfwheel')]
        self.hips = [self.model.joint(n).id for n in ('lf0','rf0')]
        self.base = self.model.body('base_link').id
        hip_q = np.concatenate(self.solver.drive_q)
        self.reference = self.model.qpos0[hip_q]
        self.control = jump_config().control

    def target(self,actions):
        # Physical PD contract used in the frozen GPU rerun and checked against H7.
        hips = np.clip(np.asarray(self.control.nominal_leg_positions)
                       + self.control.leg_position_scale*actions[...,HIP_ACTION],
                       self.reference-3.14,self.reference+3.14)
        limit = self.control.max_wheel_velocity
        wheels = np.clip(self.control.wheel_velocity_scale*actions[...,WHEEL_ACTION],-limit,limit)
        return np.concatenate([hips,wheels],axis=-1)

    def pose(self, hips, initial):
        self.data.qpos[:] = initial
        ok = [self.solver._solve_leg(side,hips[2*side:2*side+2]) for side in (0,1)]
        xyz = (self.data.xpos[self.wheels]-self.data.xanchor[self.hips]) @ self.data.xmat[self.base].reshape(3,3)
        length = np.hypot(xyz[:,0],xyz[:,2])
        swing = np.degrees(np.arctan2(xyz[:,0],-xyz[:,2]))
        length[~np.array(ok)] = np.nan
        swing[~np.array(ok)] = np.nan
        warnings = [s=='MODEL RANGE WARNING' for s in self.solver.status[1:3]]
        return self.data.qpos.copy(), length, swing, warnings

    def project(self, targets, initial):
        states = [self.pose(row,pose) for row,pose in zip(targets,initial,strict=True)]
        return tuple(np.asarray([state[j] for state in states]) for j in (1,2,3))


def wheels(target):
    return target[...,4:6]*WHEEL_FORWARD_SIGN


def aligned_predictions(geometry, net, pd, sim, q, contacts):
    t = net['rel_s']*1000
    tp = pd['rel_s']*1000
    net_action = col(net,'action_',range(6))
    model_targets = geometry.target(net_action)
    pd_targets = col(pd,'target_',range(6))
    hip_error = pd_targets[:,:4]-col(pd,'current_',range(4))
    # Existing Landing.extension convention, applied to position errors instead of torques.
    pd_extension_request = np.column_stack((hip_error[:,1]-hip_error[:,0],hip_error[:,2]-hip_error[:,3]))
    # Compare target values over a causal 0–12 ms window. Nearest time alone often picks the prior action.
    net_use = (t>=-.001)&(t<=contacts[1]+110)&(net['model']==5200)
    delay = np.full(len(t),np.nan)
    error = np.full(len(t),np.nan)
    for i in np.flatnonzero(net_use):
        indices = np.flatnonzero((tp>=t[i])&(tp<=t[i]+12))
        diff = abs(pd_targets[indices]-model_targets[i]).max(axis=1)
        match = indices[diff<3e-5]
        if len(match):
            delay[i] = tp[match[0]]-t[i]
        if len(indices):
            error[i] = diff.min()
    model_pos, model_l, model_s = [],[],[]
    base = geometry.model.qpos0
    _, feedback_pose = q
    for state in feedback_pose:
        pose, length, angle, _ = geometry.pose(state,base)
        model_pos.append(pose)
        model_l.append(length)
        model_s.append(angle)
        base = pose
    model_pos = np.stack(model_pos)
    near_feedback = lambda tt: np.array([nearest(q[0],at) for at in tt])
    inferred_l, inferred_s, inferred_range = geometry.project(model_targets[:,:4],model_pos[near_feedback(t)])
    pd_l, pd_s, pd_range = geometry.project(pd_targets[:,:4],model_pos[near_feedback(tp)])
    gpu_target = geometry.target(sim['action'])
    gpu_l, gpu_s, gpu_range = geometry.project(gpu_target[:,:4],sim['q'])
    return dict(model_targets=model_targets, pd_targets=pd_targets, gpu_targets=gpu_target,
                net_t=t, pd_t=tp, delay=delay, target_error=error, net_use=net_use,
                pd_extension_request_rad=pd_extension_request,
                net_len=inferred_l, net_swing=inferred_s, net_range_warning=inferred_range,
                pd_len=pd_l, pd_swing=pd_s, pd_range_warning=pd_range,
                gpu_len=gpu_l,gpu_swing=gpu_s,gpu_range_warning=gpu_range,
                feedback_geom_length=np.array(model_l),feedback_geom_swing=np.array(model_s))


def subset_effects(geometry, predict, r, g, side):
    names = list(GROUPS)
    total_groups = len(names)
    masks = np.arange(1 << total_groups)
    batch = np.repeat(r[None],len(masks),axis=0)
    for i,key in enumerate(names):
        for col_id in GROUPS[key]:
            select = (masks & (1<<i)) != 0
            batch[select,:,col_id] = g[:,col_id]
    vals = wheels(geometry.target(predict(batch)))[:,side]
    effect = {}
    for i,key in enumerate(names):
        bit = 1<<i
        shapley = sum((vals[mask|bit]-vals[mask])/(total_groups*comb(total_groups-1,int(mask).bit_count()))
                      for mask in masks if not mask&bit)
        effect[key] = dict(single_swap_forward_rad_s=vals[bit],
                           reverse_single_swap_forward_rad_s=vals[(len(vals)-1)^bit],
                           shapley_delta_rad_s=shapley)
    assert abs(sum(e['shapley_delta_rad_s'] for e in effect.values())-(vals[-1]-vals[0]))<1e-5
    sign = np.sign(vals[-1])
    flips = [int(mask) for mask in masks[1:] if vals[mask]*sign>=10]
    min_width = min((mask.bit_count() for mask in flips),default=0)
    groups_flipping = [
        dict(groups=[k for i,k in enumerate(names) if mask&(1<<i)], forward_rad_s=vals[mask])
        for mask in flips if mask.bit_count()==min_width
    ]

    features = {}
    for history in (False, True):
        single = np.repeat(r[None],25,axis=0)
        backward = np.repeat(g[None],25,axis=0)
        affected = slice(None) if history else 0
        for i in range(25):
            single[i,affected,i] = g[affected,i]
            backward[i,affected,i] = r[affected,i]
        result = wheels(geometry.target(predict(np.concatenate([single,backward]))))[:,side]
        features['current_and_5_history' if history else 'current_only'] = sorted(
            (dict(index=i, name=FEATURE[i], real_current=r[0,i], gpu_current=g[0,i],
                  forward_if_swapped_rad_s=result[i], change_from_real_rad_s=result[i]-vals[0],
                  reverse_if_swapped_rad_s=result[25+i], reverses_to_gpu_direction=bool(result[i]*sign>=10))
             for i in range(25)), key=lambda x:abs(x['change_from_real_rad_s']),reverse=True)
    return dict(source_real_rad_s=vals[0], source_gpu_rad_s=vals[-1],
                grouped=effect, minimal_group_flips=groups_flipping, individual=features)


def direction_events(geometry,predict,net,sim,real_window,gpu_window):
    t = net['rel_s']*1000
    simulation_tick = np.rint(t/10).astype(int)
    select = ((t>=-.001)&(t<real_window[1])&(net['model']==5200)
              &(simulation_tick>=0)&(simulation_tick<len(sim['action'])))
    ix = np.flatnonzero(select)
    ticks = simulation_tick[ix]
    assert np.max(abs(t[ix]-ticks*10))<1
    robs = col(net,'obs_',range(25))
    rhist = col(net,'history_',range(125)).reshape(-1,5,25)
    real_inputs = np.concatenate([robs[:,None,:],rhist],axis=1)[ix]
    sim_inputs = sim['jump_actor_input'][ticks]
    target_real = wheels(geometry.target(col(net,'action_',range(6))[ix]))
    target_gpu = wheels(geometry.target(sim['action'][ticks]))
    first = {}
    both_air = ((t[ix]>=max(real_window[0],gpu_window[0])) &
                (t[ix]<min(real_window[1],gpu_window[1])))
    for side, label in enumerate(('left','right')):
        r,g = target_real[:,side],target_gpu[:,side]
        result = {}
        meaningful = (np.minimum(abs(r),abs(g))>=10)&(r*g<0)
        for key, criterion in [('first_opposite_from_trigger',meaningful),
                               ('first_opposite_in_shared_flight',meaningful & both_air)]:
            runs = groups(criterion)
            result[key] = None
            if runs:
                k = int(runs[0][0])
                result[key] = dict(tick_zero_based=int(ticks[k]), frame_one_based=int(ticks[k]+1),
                    t_ms=t[ix[k]], consecutive_opposite_ticks=len(runs[0]), network_sequence=int(net['sequence'][ix[k]]),
                    real_target_rad_s=r[k], gpu_target_rad_s=g[k],
                    intervention=subset_effects(geometry,predict,real_inputs[k],sim_inputs[k],side))
        persistent = [run for run in groups(meaningful & both_air) if len(run)>=3]
        result['first_3_consecutive_opposite_in_shared_flight'] = None
        if persistent:
            k = int(persistent[0][0])
            result['first_3_consecutive_opposite_in_shared_flight'] = dict(t_ms=t[ix[k]],tick_zero_based=int(ticks[k]),
                run_ticks=len(persistent[0]),real_target_rad_s=r[k],gpu_target_rad_s=g[k],
                intervention=subset_effects(geometry,predict,real_inputs[k],sim_inputs[k],side))
        first[label] = result
    rerr = abs(predict(real_inputs)-col(net,'action_',range(6))[ix]).max()
    gerr = abs(predict(sim_inputs)-sim['action'][ticks]).max()
    assert max(rerr,gerr)<1e-4, (rerr,gerr)
    return first,dict(real_max_abs_action_error=rerr,gpu_max_abs_action_error=gerr, paired_ticks=len(ix))


def by_side_median(x):
    return [float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else None for a in x.T]


def stats_length(values, t_feedback, real_length, t_touch, gpu_touch):
    tp = values['pd_t']
    tn = values['net_t']
    tg = np.arange(len(values['gpu_len']))*10
    windows = {}
    for lookback in (140,60):
        pd_select = (tp>=t_touch-lookback)&(tp<t_touch)
        net_select = (tn>=t_touch-lookback)&(tn<t_touch)
        feedback = real_length[[nearest(t_feedback,t) for t in tp[pd_select]]]
        h7_target = values['pd_len'][pd_select]
        diff = h7_target-feedback
        gpu_time = (tg>=t_touch-lookback)&(tg<t_touch)
        gpu_own = (tg>=gpu_touch-lookback)&(tg<gpu_touch)
        windows[str(lookback)] = dict(
            actual_median_m=by_side_median(feedback),net_goal_median_m=by_side_median(values['net_len'][net_select]),
            h7_goal_median_m=by_side_median(h7_target),h7_goal_minus_actual_median_m=by_side_median(diff),
            h7_extension_over_2cm_ticks=(diff>.02).sum(axis=0).tolist(),
            h7_longest_extension_over_2cm_pd_ticks=[
                max((len(run) for run in groups(side>.02)),default=0) for side in diff.T],
            h7_retraction_over_2cm_ticks=(diff<-.02).sum(axis=0).tolist(),
            h7_geometry_valid_ticks=np.isfinite(diff).sum(axis=0).tolist(),h7_window_ticks=int(pd_select.sum()),
            h7_projected_target_outside_model_knee_range_ticks=values['pd_range_warning'][pd_select].sum(axis=0).tolist(),
            h7_extension_position_error_median_rad=by_side_median(values['pd_extension_request_rad'][pd_select]),
            h7_positive_extension_position_error_ticks=(
                values['pd_extension_request_rad'][pd_select]>0).sum(axis=0).tolist(),
            h7_goal_at_least_29cm_ticks=(h7_target>=.29).sum(axis=0).tolist(),
            gpu_goal_same_clock_median_m=by_side_median(values['gpu_len'][gpu_time]),
            gpu_goal_before_own_touch_median_m=by_side_median(values['gpu_len'][gpu_own]))
    return windows


def plot(path, traces):
    fig,axes = plt.subplots(len(traces),6,figsize=(19,11),constrained_layout=True)
    labels = ('Left length (cm)','Right length (cm)','Left swing (deg)','Right swing (deg)',
              'Left wheel (rad/s)','Right wheel (rad/s)')
    series = [('net_len','pd_len','real_len','gpu_len','gpu_current_len',100),
              ('net_swing','pd_swing','real_swing','gpu_swing','gpu_current_swing',1),
              ('net_wheel','pd_wheel','real_wheel','gpu_wheel','gpu_current_wheel',1)]
    colors = {'Actor / real':'#c46524','H7 PD target':'#864491','H7 feedback':'#1d2427',
              'Actor / GPU':'#177a98','GPU state':'#547a50'}
    for i,(ident,d) in enumerate(traces.items()):
        gpu_t = np.arange(len(d['gpu_len']))*10
        for k,(a,b,c,e,f,scale) in enumerate(series):
            for side in (0,1):
                ax = axes[i,2*k+side]
                for name,time,key,ls,lw in (
                    ('Actor / real',d['net_t'],a,'--',1.1),('H7 PD target',d['pd_t'],b,':',1.4),
                    ('H7 feedback',d['feedback_t'],c,'-',1.55),('Actor / GPU',gpu_t,e,'--',1.2),
                    ('GPU state',gpu_t,f,'-',1.05)):
                    ax.plot(time,d[key][:,side]*scale,color=colors[name],ls=ls,lw=lw,label=name)
                if k in (0,1):
                    outside = d['pd_range_warning'][:,side]
                    ax.scatter(d['pd_t'][outside],d[b][outside,side]*scale,marker='x',s=7,
                               color='#958f91',alpha=.45,label='H7 target outside model knee range')
                ax.axvspan(*d['contact_bracket'],color='#ccc09a',alpha=.25)
                ax.axvline(d['real_flight_ms'],color='#999999',ls=':',lw=.7)
                ax.set_xlim(0,740)
                ax.grid(alpha=.2)
                if i==0: ax.set_title(labels[2*k+side])
                if i==len(traces)-1: ax.set_xlabel('ms from first JUMP action')
        axes[i,0].set_ylabel('Trial '+ident)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=6,frameon=False,
               title='Actor targets and measured motion | wheels: forward positive')
    fig.savefig(path,dpi=145,bbox_inches='tight')
    plt.close(fig)


@torch.inference_mode()
def run(handover, output):
    digest = frozen_artifacts()
    device = 'cuda:0'
    policy,_ = load_jump_policy(CHECKPOINT,device)
    def predict(x):
        tx = torch.as_tensor(x,dtype=torch.float32,device=device)
        action,_ = policy.act_inference(tx[:,0],tx[:,1:].flatten(1))
        return action.cpu().numpy()
    capture = json.loads((output/'phase15_gpu/gpu_capture.json').read_text())
    gpu_summary = json.loads((output/'phase15_gpu/gpu_replay_summary.json').read_text())
    analysis = json.loads((output/'analysis_summary.json').read_text())
    mapping = json.loads((handover/'03_溯源与校验/试次与原始日志映射.json').read_text())
    with np.load(output/'phase15_gpu/gpu_trajectories.npz') as raw:
        gdata = {key:raw[key] for key in ('q','fine','action','jump_actor_input','initial_q')}
    geom = Geometry()
    rows,traces = [],{}
    for ident in TRIALS:
        entry = next(t for t in mapping['trials'] if t['id']==ident)
        real_entry = next(t for t in analysis['trials'] if t['id']==ident)
        window = real_entry['first_contact_bracket_ms']
        n,c,s = (read_csv(handover/entry['files'][name]['file']) for name in ('model','control','sensors'))
        i = next(i for i,row in enumerate(capture['cases']) if row['trial']==ident and row['arm']=='reference')
        sim = {key:a[:,i] for key,a in gdata.items() if key!='initial_q'}
        rhip = col(s,'hip_pos_rad_',range(4))*geom.solver.sign[:4]
        rt = s['rel_s']*1000
        real_len = np.column_stack([s['left_leg_0'],s['right_leg_0']])
        real_swing = np.degrees(np.column_stack([s['left_leg_1'],s['right_leg_1']]))
        r = aligned_predictions(geom,n,c,sim,(rt,rhip),window)
        gpu_case = next(row for row in gpu_summary['results'] if row['trial']==ident and row['arm']=='reference')
        gt = gpu_case['first_wheel_touch_ms']
        events,verify = direction_events(geom,predict,n,sim,
            (real_entry['flight_debounce_ms'],window[0]),(gpu_case['first_wheel_unloaded_ms'],gt))
        rmask = (rt>=0)&(rt<window[0])
        length_resid = r['feedback_geom_length'][rmask]-real_len[rmask]
        angle_resid = r['feedback_geom_swing'][rmask]-real_swing[rmask]
        mask = r['net_use']
        delay = r['delay'][mask]
        valid_delay = delay[np.isfinite(delay)]
        prospective_air = (rt>=real_entry['flight_debounce_ms']) & (rt<window[0])
        gpu_air = (np.arange(len(sim['fine']))+1>=gpu_case['first_wheel_unloaded_ms']) & (np.arange(len(sim['fine']))+1<gt)
        real_w = col(s,'wheel_vel_rad_s_', (0,1))
        gpu_w = sim['fine'][:,7:9]*WHEEL_FORWARD_SIGN
        ticks = np.arange(max(real_entry['flight_debounce_ms'],gpu_case['first_wheel_unloaded_ms']),
                          min(window[0],gt),10)
        real_10ms = real_w[[nearest(rt,t) for t in ticks]]
        gpu_10ms = gpu_w[np.round(ticks).astype(int)-1]
        opposite_motion = [run for run in groups((real_10ms>=10).all(1)&(gpu_10ms<=-10).all(1)) if len(run)>=3]
        first_motion = None if not opposite_motion else float(ticks[opposite_motion[0][0]])
        sign_source = 'H7 feedback is forward-positive. H7 PD wheel targets and GPU native signals use [+1,-1].'
        rows.append(dict(trial=ident, first_contact_bracket_ms=window,gpu_contact_ms=gt,
            pose_feedback_length_residual_median_abs_m=by_side_median(abs(length_resid)),
            pose_feedback_swing_residual_median_abs_deg=by_side_median(abs(angle_resid)),
            real_wheel_air_forward_range_rad_s=[real_w[prospective_air].min(axis=0).tolist(),real_w[prospective_air].max(axis=0).tolist()],
            gpu_wheel_air_forward_range_rad_s=[gpu_w[gpu_air].min(axis=0).tolist(),gpu_w[gpu_air].max(axis=0).tolist()],
            first_3_samples_both_real_forward_gpu_reverse_ms=first_motion,
            replayed_action_check=verify, matches=dict(net_ticks=int(mask.sum()), pd_target_exact_matches=len(valid_delay),
                first_pd_adoption_delay_ms_min_med_max=[float(f(valid_delay)) for f in (min,np.median,max)],
                max_min_error_when_unmatched=float(np.nanmax(np.where(np.isnan(delay),r['target_error'][mask],0.)))),
            landing_intent=stats_length(r,rt,real_len,window[0],gt),wheel_direction_events=events))
        # Save all plotted data so that marking and bounds can be audited.
        gpu_tick = np.arange(len(sim['q']))*10
        gpu_indices = np.maximum(0,gpu_tick-1)
        current_swing = np.array([geom.pose(state,pose)[2] for state,pose in zip(
            sim['q'][:,np.concatenate(geom.solver.drive_q)],sim['q'],strict=True)])
        traces[ident] = dict(net_t=r['net_t'],pd_t=r['pd_t'],feedback_t=rt, net_target_native=r['model_targets'],
            pd_target_native=r['pd_targets'], gpu_target_native=r['gpu_targets'], pd_target_adoption_ms=r['delay'],
            net_len=r['net_len'],pd_len=r['pd_len'],gpu_len=r['gpu_len'],real_len=real_len,
            net_swing=r['net_swing'],pd_swing=r['pd_swing'],gpu_swing=r['gpu_swing'],real_swing=real_swing,
            net_wheel=wheels(r['model_targets']),pd_wheel=wheels(r['pd_targets']),gpu_wheel=wheels(r['gpu_targets']),
            real_wheel=real_w,gpu_current_wheel=gpu_w[gpu_indices],gpu_current_len=sim['fine'][gpu_indices,5:7],
            gpu_current_swing=current_swing,contact_bracket=np.array(window),real_flight_ms=real_entry['flight_debounce_ms'],
            net_range_warning=r['net_range_warning'],pd_range_warning=r['pd_range_warning'],gpu_range_warning=r['gpu_range_warning'])
    plot(output/'real_action_attribution.png',traces)
    np.savez_compressed(output/'real_action_attribution_series.npz',
                       **{f'{ident}_{key}':value for ident,d in traces.items() for key,value in d.items()})
    save_json(output/'real_action_attribution.json',dict(model_sha256=digest['5200'],optimizer_updates=0,
        method=dict(wheel_sign=sign_source, opposition='Both absolute wheel speed targets >=10 rad/s and opposite signs.',
            geometry='Apply model/native PD hip targets, close each leg on the branch seeded by measured or simulated pose; '
                     'use hip-to-wheel XZ length and atan2(x,-z). Closed geometric targets outside model knee range are '
                     'marked explicitly. Signed differential PD hip angle errors are recorded as a second indicator of '
                     'extension intent even when a geometric target goes outside the model range.',
            attribution='Replace actual 5200 inputs with same-clock GPU samples on current frame and five logged history frames. '
                        'The full 7-group power set supports Shapley decomposition and minimum sign-changing combinations. '
                        'Each feature is also swapped alone in both directions, with and without replacing history. '
                        'These are policy effects, not causal identification of the physical discrepancy.',
            feedback_swing='H7 feedback left_leg_1/right_leg_1 (model XZ), compared against closed-chain reconstruction.'),
        trials=rows))
    print('Completed target-to-PD matching, geometry, and frozen actor input replacements for',TRIALS,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('handover',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    run(args.handover,args.output)
