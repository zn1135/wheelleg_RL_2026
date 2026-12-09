"""Fixed-split, unit-gain, causal hip actuator identification."""
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from scripts.agent.real2sim import validate_three_real_logs_closed_loop as ref

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/real2sim/20261207-mass1710-com-contact-sysid-01'
IN=ref.OUTPUT
FIT={'log1':('raise','fast_drive'),'log2':('height_early','height_main','steady_forward_yaw_switch')}
HOLD={'log1':('lower','steady'),'log2':('height_late',),
      'log3':('height_early','height_middle','height_main','height_other','steady')}
DT=.001
FREQUENCIES=np.array([8.8,9.3,9.8])


def load(log,stage):
    split={'fit':FIT,'holdout':HOLD}
    assert stage in split and log in split[stage],(stage,log)
    index=ref.read(IN/'stage0_windows.json')
    ids=split[stage][log]
    windows={key:next(w for w in index[log]['windows'] if w['id']==key) for key in ids}
    with np.load(IN/(log+'-normalized.npz'),allow_pickle=False) as f:
        d=dict(f)
    return d,windows


def h1(t,x,y,hz,window_s=1.25):
    x,y=np.asarray(x),np.asarray(y)
    assert x.shape==y.shape and x.ndim==1 and len(x)==len(t)
    spec=ref.spectral_coefficients(t,np.column_stack((x,y)),hz,window_s)
    a,b=spec.T
    xx=np.mean(abs(a)**2); yy=np.mean(abs(b)**2)
    if xx<1e-18 or yy<1e-18:
        return dict(gain=0.,phase_deg=0.,coherence=0.,input_energy=float(xx),segments=len(a))
    c=np.mean(a.conj()*b)
    d=c/xx
    return dict(gain=float(abs(d)),phase_deg=float(np.angle(d,deg=True)),coherence=float(abs(c)**2/(xx*yy)),
                input_energy=float(xx),segments=len(a))


def data_pairs(d,w,hz):
    t=np.arange(w['start_board_us'],w['end_board_us'],5000)
    c=ref.nearest(d['control_us'],t)
    f=ref.nearest(d['feedback_us'],t)
    a=d['request'][c,:4]*ref.SIGN[:4]
    b=d['hip_feedback'][f]*ref.SIGN[:4]
    return [h1(t,a[:,i]+a[:,i+2],b[:,i]+b[:,i+2],hz) for i in (0,1)]


def transfer(tau,hz):
    d,t=np.asarray(tau)*1e-3
    freq=2*np.pi*np.asarray(hz)*DT
    z=np.exp(-1j*freq)
    k=int(np.floor(d/DT))
    frac=d/DT-k
    gain=-np.expm1(-DT/t)
    return z**k*((1-frac)+frac*z)*gain/(1-(1-gain)*z)


def metrics(p,hz,obs):
    val=transfer(p,hz)
    expected=np.angle(val,deg=True)
    return dict(observed=obs,predicted_gain=float(abs(val)),predicted_phase_deg=float(expected),
                gain_absolute_error=abs(float(abs(val))-obs['gain']),
                phase_absolute_error_deg=abs(ref.wrap(expected-obs['phase_deg'])))


def fit_drive():
    d,ws=load('log2','fit')
    raw={name:[[float(hz),data_pairs(d,w,hz)] for hz in FREQUENCIES] for name,w in ws.items()}
    out=[]
    for branch in (0,1):
        h=[];f=[];scale=[]
        main=raw['height_main'][1][1][branch]['input_energy']
        for name,points in raw.items():
            for i,(hz,row) in enumerate(points):
                obs=row[branch]
                f.append(hz)
                h.append(obs['gain']*np.exp(1j*np.deg2rad(obs['phase_deg'])))
                weight=min(1.,obs['input_energy']/main)*obs['coherence']**2
                if name=='height_main' and i==1:
                    weight=100.
                scale.append(np.sqrt(weight))
        f=np.array(f); h=np.array(h); scale=np.array(scale)
        def residual(p):
            c=(transfer(p,f)-h)*scale
            return np.r_[c.real,c.imag]
        result=least_squares(residual,[8.,12.],bounds=([0.,.1],[24.,35.]),xtol=1e-11,ftol=1e-11,gtol=1e-11)
        assert result.success
        out.append(result.x.tolist())
    evidence={name:[metrics(t,9.3,data_pairs(d,w,9.3)[i]) for i,t in enumerate(out)] for name,w in ws.items()}
    return dict(front_rear_params_ms=out,unit_dc_gain=True,primary_hz=9.3,fit_evidence=evidence,
        fit_signals='H7 request and feedback in common model sign; LF+RF / LR+RR',
        discretization='1 ms fractional interpolation plus exact exponential recurrence',
        frozen_before_holdout_read=True,
        target_main_matches=all(-71.<=x['predicted_phase_deg']<=-60. and .79<=x['predicted_gain']<=.83
                                for x in evidence['height_main']),
        primary_weighting='100 for main 9.3 Hz point; other FIT 8.8/9.3/9.8 Hz points weighted by log2 input energy and coherence')


def validate_drive(frozen):
    p=frozen['front_rear_params_ms']
    test={}
    for log,hz in [('log1',9.3),('log2',9.3),('log3',10.5)]:
        d,windows=load(log,'holdout')
        test[log]={name:[metrics(x,hz,data_pairs(d,w,hz)[i]) for i,x in enumerate(p)] for name,w in windows.items()}
    return test


if __name__=='__main__':
    assert OUT.is_dir()
    q=fit_drive()
    ref.write_json(OUT/'actuator-fit-frozen.json',q)
    print(q['front_rear_params_ms'],q['fit_evidence']['height_main'],flush=True)
