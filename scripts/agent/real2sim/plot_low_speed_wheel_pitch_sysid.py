"""Summarize and plot the two low-speed wheel/pitch GPU rehearsals."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.agent.real2sim.check_low_speed_wheel_pitch_capture import FREQ, h1


HEIGHTS = (.18648,.26)
AMPS = (.025,.05,.10,.15)


def read(out, name):
    return json.loads((out/f'{name}.json').read_text())


def summarize_ground(out):
    info = read(out,'ground')
    cold = read(out,'ground-cold')
    with np.load(out/'ground-traces.npz',allow_pickle=False) as z:
        tr, fields, t = z['trace'],z['fields'].tolist(),z['time_s']
    with np.load(out/'ground-cold-traces.npz',allow_pickle=False) as z:
        cold_trace = z['trace']
    ff = {name:i for i,name in enumerate(fields)}
    plateau = (t>=6)&(t<26)
    groups, iv_rows = [],[]
    names = ('roll_v_m_s','pitch_imu_deg','pitch_rate_rad_s','base_vx_m_s',
             *(k for k in ff if k.startswith('hip_') and k!='hip_height_m'))
    for h in HEIGHTS:
        for amp in AMPS:
            for f in FREQ:
                ids = [i for i,r in enumerate(info['rows']) if (r['height_m'],abs(r['amp']),r['hz'])==(h,amp,f)]
                positive,negative = sorted(ids,key=lambda i:-info['rows'][i]['amp'])
                rows = [info['rows'][i] for i in ids]
                x = (tr[plateau,positive]-tr[plateau,negative])/2
                e = x[:,ff['injection_m_s']]
                torque = (x[:,ff['wheel_applied_l_nm']]-x[:,ff['wheel_applied_r_nm']])/2
                p = h1(e,torque,f)
                result = {}
                for key in names:
                    response = h1(e,x[:,ff[key]],f)
                    if not p['gain'] or response['gain'] is None:
                        continue
                    phase = (response['phase_deg']-p['phase_deg']+180)%360-180
                    result[key] = dict(gain=response['gain']/p['gain'],phase_deg=phase,
                                       paired_injection_coherence=response['coherence'])
                group = dict(height_m=h,amp=amp,hz=f,safe=all(r['safe'] for r in rows),
                             min_polarity_coherence=min(r['min_coherence'] for r in rows),
                             pitch_peak_deg=max(r['pitch_peak_deg'] for r in rows),
                             wheel_request_peak_nm=max(r['wheel_preclip_peak_nm'] for r in rows),
                             min_knee_margin_deg=min(r['knee_min_margin_deg'] for r in rows),
                             max_travel_m=max(r['forward_abs_travel_from_start_m'] for r in rows))
                groups.append(group)
                iv_rows.append(dict(height_m=h,amp=amp,hz=f,paired_injection_to_applied=p,applied_to_outputs_ratio=result))
    zero = {str(r['height_m']):r for r in info['rows'] if not r['amp']}
    cold_zero = {str(r['height_m']):r for r in cold['rows'] if not r['amp']}
    fig, axes = plt.subplots(4,2,figsize=(14,11),layout='constrained')
    for col,h in enumerate(HEIGHTS):
        j = next(i for i,r in enumerate(info['rows']) if r['height_m']==h and r['amp']==.05 and r['hz']==.85)
        k = next(i for i,r in enumerate(info['rows']) if r['height_m']==h and not r['amp'])
        ax = axes[0,col]
        for key,label in [('roll_v_m_s','Wheel proxy'),('base_vx_m_s','Body forward'),('injection_m_s','Wheel target injection')]:
            ax.plot(t,tr[:,j,ff[key]],label=label,lw=.95)
        ax.set_title(f'{h:g} m model height command | +0.05 m/s at 0.85 Hz')
        ax.set_ylabel('m/s')
        ax.legend(loc='upper right',fontsize=8)
        ax = axes[1,col]
        ax.plot(t,tr[:,j,ff['pitch_imu_deg']],label='Excited pitch',lw=.95)
        ax.plot(t,tr[:,k,ff['pitch_imu_deg']],label='Zero-excitation pitch',lw=.7,alpha=.8)
        ax.axhline(5.,color='tab:red',ls=':')
        ax.axhline(-5.,color='tab:red',ls=':')
        ax.set_ylabel('Pitch, deg')
        ax.legend(loc='upper right',fontsize=8)
        ax = axes[2,col]
        select = t<.5
        for data,label in ((cold_trace,'Cold height step'),(tr,'Height ramp')):
            sides = abs(data[select,k][:,[ff['wheel_preclip_l_nm'],ff['wheel_preclip_r_nm']]])
            ax.plot(t[select],sides.max(axis=1),label=label)
        ax.axhline(3.9,color='tab:red',ls=':',label='Wheel torque limit')
        ax.set_xlabel('Startup time, s')
        ax.set_ylabel('Preclip peak, N·m')
        ax.legend(loc='upper right',fontsize=8)
        ax = axes[3,col]
        for a in AMPS:
            grid = [r for r in groups if r['height_m']==h and r['amp']==a]
            ax.plot([r['hz'] for r in grid],[r['min_polarity_coherence'] for r in grid],'o-',label=f'±{a:g} m/s')
        ax.axhline(.95,color='tab:red',ls=':')
        ax.set_ylim(.5,1.02)
        ax.set_ylabel('Min. coherence over both signs')
        ax.set_xlabel('Excitation frequency, Hz')
        ax.legend(loc='lower right',fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.savefig(out/'ground-safety-coherence.png',dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for col,key in enumerate(('roll_v_m_s','pitch_imu_deg')):
        for h in HEIGHTS:
            grid = [r for r in iv_rows if r['height_m']==h and r['amp']==.05]
            f = [r['hz'] for r in grid]
            axes[0,col].plot(f,[r['applied_to_outputs_ratio'][key]['gain'] for r in grid],'o-',label=f'{h:g} m')
            axes[1,col].plot(f,[r['applied_to_outputs_ratio'][key]['phase_deg'] for r in grid],'o-')
        axes[0,col].legend()
        axes[0,col].set_ylabel(('Wheel proxy gain (m/s)/N·m','Pitch gain deg/N·m')[col])
        axes[1,col].set_ylabel('Phase, deg')
        axes[1,col].set_xlabel('Excitation frequency, Hz')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.savefig(out/'ground-amplitude-phase.png',dpi=160)
    plt.close(fig)
    return dict(groups=groups,ratio=iv_rows,zero=zero,cold_zero=cold_zero,
                width_s=4, physical_steps=info['receipt']['physical_steps_total'],
                cold_steps=cold['receipt']['physical_steps_total'], closure_peak_mm=max(info['receipt']['closure_peak_mm']),
                primary_amp=.05, pilot_amp=.025)


def summarize_bench(out):
    info = read(out,'bench')
    initial = read(out,'bench-initial013')
    mid = [r for r in info['rows'] if r['axis']=='pair' and r['side']==0]
    with np.load(out/'bench-traces.npz',allow_pickle=False) as z:
        t,tr = z['time_s'],z['trace']
    stats = {}
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for v in info['variants']:
        k = info['settings'].index(['ramp',0.,'pair',v])
        axes[0,0].plot(t,tr[:,k,0],alpha=.7,lw=1.)
        axes[0,1].plot(t,tr[:,k,2],label=v)
        grid = [r for r in mid if r['mode']=='reversing' and r['variant']==v]
        axes[1,0].plot([r['hz'] for r in grid],[r['wheel_peak_rad_s'] for r in grid],'o-',label=v)
        keep=(t>=6)&(t<26)
        trial = info['settings'].index(['one_direction',.5,'pair',v])
        # At one polarity Coulomb friction is DC, so the in-phase impedance estimates viscous drag.
        req, torque, velocity = tr[keep,trial,:3].T
        z = h1(velocity,torque,.5)
        b = z['gain']*np.cos(np.deg2rad(z['phase_deg']))
        dry = float(np.mean(torque-b*velocity))
        g = h1(req,torque,.5)
        stats[v] = dict(ramp_breakaway=next(r['first_exit_request_nm'] for r in mid if r['mode']=='ramp' and r['variant']==v),
                        median_drive_gain=g['gain'],drive_phase_deg=g['phase_deg'],drive_coherence=g['coherence'],
                        one_direction_effective_damping=float(b),one_direction_effective_coulomb_nm=dry,
                        reversals={str(r['hz']):r['reversals'] for r in grid})
        axes[1,1].plot(velocity, torque,lw=.8,label=v)
    for col,label in enumerate(('Request, N·m','Speed, rad/s')):
        axes[0,col].set_ylabel(label)
        axes[0,col].set_xlabel('Time, s')
        axes[0,col].set_xlim(0,13)
    axes[1,0].set_ylabel('Peak speed, rad/s')
    axes[1,0].set_xlabel('Reversal excitation, Hz')
    axes[1,1].set_xlabel('Speed, rad/s')
    axes[1,1].set_ylabel('Applied torque, N·m at 0.5 Hz')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    axes[0,1].legend(fontsize=8)
    axes[1,0].legend(fontsize=8)
    fig.savefig(out/'bench-identifiability.png',dpi=160)
    plt.close(fig)
    return dict(variant=stats, worlds=info['worlds'],physical_steps=info['physical_steps_total'],
                initial_steps=initial['physical_steps_total'],
                guards_triggered=sum(r['guard_hit'] for r in info['rows']),
                request_peak_nm=max(r['request_peak_nm'] for r in info['rows']),
                speed_peak_rad_s=max(r['wheel_peak_rad_s'] for r in info['rows']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    out=parser.parse_args().output
    result = dict(policy_training_updates=0,ground=summarize_ground(out),bench=summarize_bench(out))
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
