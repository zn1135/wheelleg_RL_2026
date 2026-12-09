"""Chirp-synchronous motion gates and independent torque telemetry transfer estimates."""

import argparse

import numpy as np
from scipy import optimize, signal

from scripts.agent.real2sim.pace2_16seg_common import AXES, BANDS, OUT, chirp, load_json, segments, sha, write_json


GATE = dict(min_snr_db=6.,min_coherence=.70,min_fundamental_pp_deg=.20,min_cycles=1.)


def harmonic(t,phase,env,y):
    trend = (t-t.mean())/max(np.ptp(t),1e-9)
    matrix = np.column_stack((np.ones(len(t)),trend,env*np.cos(phase),env*np.sin(phase)))
    beta = np.linalg.lstsq(matrix,y,rcond=None)[0]
    return beta[2]-1j*beta[3], y-matrix@beta, matrix[:,2:]@beta[2:]


def window(seg,lo,hi):
    f,p,e = chirp(seg)
    return (f>=lo)&(f<=hi)&(e>=.4)&(seg['t']>=5)&(seg['t']<25),p,e


def motion(seg):
    t = seg['t']; sweep=(t>=5)&(t<25)
    quiet = t<4.8
    rows=[]
    for j,axis in enumerate(AXES):
        q=seg['q_model'][:,j]
        quiet_floor=float(np.std(signal.detrend(q[quiet])))
        for lo,hi in BANDS[seg['group'].split('_')[-1]]:
            mask,p,e=window(seg,lo,hi)
            z,residual,fundamental=harmonic(t[mask],p[mask],e[mask],q[mask])
            cycles=float(np.ptp(p[mask])/(2*np.pi))
            target=seg['target_model'][:,j]
            pieces=np.array_split(np.flatnonzero(mask),max(2,min(6,int(cycles))))
            # Magnitude-squared coherence between local complex chirp projections.
            cols=[tuple(harmonic(t[i],p[i],e[i],v[i])[0] for v in (target,q)) for i in pieces]
            x,y=np.array(cols).T
            denom=float(np.vdot(x,x).real*np.vdot(y,y).real)
            coherence=float(np.clip(abs(np.vdot(x,y))**2/denom,0.,1.)) if np.ptp(target[mask])>1e-9 and denom>0 else None
            snr=float(20*np.log10(max(np.std(fundamental),1e-12)/max(np.std(residual),quiet_floor,1e-12)))
            pp=float(np.degrees(2*abs(z)))
            valid=bool(j==seg['axis_id'] and cycles>=GATE['min_cycles'] and snr>=GATE['min_snr_db']
                       and coherence is not None and coherence>=GATE['min_coherence'] and pp>=GATE['min_fundamental_pp_deg'])
            rows.append(dict(axis=axis,driven=j==seg['axis_id'],freq_hz=[lo,hi],cycles=cycles,
                             angle_sweep_pp_deg=float(np.degrees(np.ptp(q[sweep]))),
                             angle_band_pp_deg=float(np.degrees(np.ptp(q[mask]))),fundamental_peak_deg=pp/2,
                             quiet_detrended_rms_deg=float(np.degrees(quiet_floor)),snr_db=snr,coherence=coherence,
                             status='IDENTIFIABLE_MOTION' if valid else 'INSUFFICIENT_MOTION_SNR'))
    return rows


def spectral(seg):
    t=(seg['control_ns']-seg['control_ns'][0])*1e-9
    axis=seg['axis_id']
    times=np.arange(5.,25.,.002)
    x=np.interp(times,t,seg['request_model'][:,axis]); y=np.interp(times,t,seg['feedback_model'][:,axis])
    c=signal.correlate(signal.detrend(y),signal.detrend(x)); shifts=signal.correlation_lags(len(y),len(x))
    keep=abs(shifts)<=25
    lag=int(shifts[keep][np.argmax(c[keep])])*2
    f,xx=signal.welch(x,fs=500.,nperseg=4096,noverlap=3072,detrend='linear')
    _,yy=signal.welch(y,fs=500.,nperseg=4096,noverlap=3072,detrend='linear')
    _,xy=signal.csd(x,y,fs=500.,nperseg=4096,noverlap=3072,detrend='linear')
    coh=abs(xy)**2/np.maximum(xx*yy,1e-25)
    lo,hi=(1.5,5.) if seg['group'].endswith('_high') else (.1,1.5)
    band=(f>=lo)&(f<=hi)
    good=band&(xx>=max(xx[band])*.015)&(coh>=.90)
    assert good.sum()>=3,(seg['name'],int(good.sum()))
    return dict(name=seg['name'],axis=AXES[axis],group=seg['group'],xcorr_delay_ms=lag,
                frequency_hz=f[good].tolist(),h_real=(xy[good]/xx[good]).real.tolist(),
                h_imag=(xy[good]/xx[good]).imag.tolist(),coherence=coh[good].tolist(),
                request_excursion_pp_nm=float(np.ptp(x)),feedback_excursion_pp_nm=float(np.ptp(y)))


def fit_delay(rows):
    f=np.concatenate([r['frequency_hz'] for r in rows]); w=2*np.pi*f
    actual=np.concatenate([np.array(r['h_real'])+1j*np.array(r['h_imag']) for r in rows])
    scale=np.sqrt(np.concatenate([np.array(r['coherence'])/len(r['coherence']) for r in rows]))
    def residual(p):
        g,d,l=p
        delta=(g*np.exp(-1j*w*d/1000)/(1+1j*w*l/1000)-actual)*scale
        return np.r_[delta.real,delta.imag]
    fit=min((optimize.least_squares(residual,[.98,d,l],bounds=([.5,0,0],[1.5,50,70]),x_scale=[1.,10.,10.])
             for d,l in ((2,8),(8,2),(5,5))),key=lambda r:r.cost)
    g,d,l=fit.x
    total=d+l
    # Linearized correlation and conditioning are sensitivity diagnostics, not independent confidence intervals.
    cov=np.linalg.pinv(fit.jac.T@fit.jac)
    corr=cov[1,2]/max(float(np.sqrt(cov[1,1]*cov[2,2])),1e-20)
    profile=[]
    for held in np.arange(0.,25.01,1.):
        trial=optimize.least_squares(lambda p:residual([p[0],held,p[1]]),[g,l],bounds=([.5,0],[1.5,70]))
        profile.append([float(held),float(trial.x[1]),float(np.linalg.norm(trial.fun))])
    norms=np.array(profile)[:,2]
    viable=np.array(profile)[norms<=np.linalg.norm(fit.fun)*1.10]
    if not len(viable):
        viable=np.array([[d,l,np.linalg.norm(fit.fun)]])
    equivalent=viable[:,:2].sum(axis=1)
    eq=(float(min(total,equivalent.min())),float(max(total,equivalent.max())))
    return dict(gain=float(g),pure_delay_ms=float(d),first_order_ms=float(l),equivalent_low_frequency_ms=float(total),
                equivalent_profile_10pct_ms=eq,delay_lag_correlation=float(corr),
                weighted_complex_residual=float(np.linalg.norm(fit.fun)),profile=profile,
                rl5ms_extra_if_preserving_bench_equivalent_ms=[max(0.,x-1.5) for x in eq],
                explicit_physical_chain_ms=[float(d),float(l)],
                rl5ms_total_with_same_physical_chain_ms=[v+1.5 for v in eq])


def clock_stats(v):
    return dict(min=float(v.min()),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(v.max()))


def main():
    parser=argparse.ArgumentParser(__doc__); parser.add_argument('--output',type=type(OUT),default=OUT)
    out=parser.parse_args().output
    assert load_json(out/'stage0_audit.json')['passed']
    logs=segments(out); traced=[spectral(seg) for seg in logs]
    descriptions={s['name']:motion(s) for s in logs}
    fits={source:{axis:fit_delay([r for r in traced if r['axis']==axis and (source=='all' or r['group'].startswith('fit'))])
                  for axis in AXES} for source in ('all','fit_only')}
    write_json(out/'stage1_snr_delay.json',dict(passed=True,stage0_sha256=sha(out/'stage0_audit.json'),motion_gate=GATE,
               low_dynamic_reference='0–4.8 s linear detrend RMS; coherent harmonics weighted by recorded chirp envelope',
               coherence_method='Magnitude-squared coherence of local complex chirp projections',motion=descriptions,
               active_trace_delay=traced,delay_by_scope=fits,
               feedback_age_ms_by_axis=[clock_stats(np.concatenate([(s['control_ns']-s['feedback_rx_ns'][:,j])*1e-6 for s in logs])) for j in range(4)],
               submit_duration_ms_by_axis=[clock_stats(np.concatenate([(s['submit_end_ns'][:,j]-s['submit_begin_ns'][:,j])*1e-6 for s in logs])) for j in range(4)],
               convention='All estimates use control-clock sample pairs; HAL submit is not CAN execution. Difference in half-hold delays is 1.5 ms. Stage 3 uses fit-only delay/refits.',
               policy_training_updates=0))
    for name,rows in descriptions.items():
        active=[row for row in rows if row['driven']]; print(name,[(round(r['snr_db'],2),r['status']) for r in active],flush=True)
    print('Fit-only delays',[(axis,round(fits['fit_only'][axis]['equivalent_low_frequency_ms'],3)) for axis in AXES])


if __name__=='__main__':
    main()
