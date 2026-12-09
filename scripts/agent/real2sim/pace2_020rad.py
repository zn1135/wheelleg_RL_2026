"""PACE2 v5/v6 evidence audit and unmodified fixed-base replay baselines."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation

from scripts.agent.real2sim import pace2_16seg_0_audit as audit
from scripts.agent.real2sim import pace2_16seg_1_snr_and_delay as spectral
from scripts.agent.real2sim.pace2_16seg_common import AXES, BANDS, chirp, load_json, sha, write_json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'artifacts/real2sim/20261206-pace2-020rad-sysid-01'
ARCHIVE = Path('/home/zn/桌面/交接包/旧车PACE2高频补采交接_20261206_020rad_8段.zip')
DIGEST = '4b426253b4141fdfa044aeddfdf8e40ae0318ca2f0cf9fae07cf04724f125612'
OLD = ROOT/'artifacts/real2sim/20261206-pace2-16seg-sysid-01'
GROUPS = {'fit_low':60002, 'fit_high':60002, 'validation_low':60001, 'validation_high':60001}
GATE = dict(min_snr_db=6., min_welch_coherence=.70, min_cycles=1., low_pp_deg=.20, high_pp_deg=.30)


def extract(archive, out):
    assert sha(archive)==DIGEST
    handoff=out/'handoff'
    with ZipFile(archive) as z:
        listing,=[p for p in z.namelist() if p.endswith('/SHA256SUMS')]
        root=PurePosixPath(listing).parent
        sums=z.read(listing)
        hashes={p.removeprefix('./'):h for h,p in (line.split(maxsplit=1) for line in sums.decode('utf-8-sig').splitlines())}
        files={str(PurePosixPath(i.filename).relative_to(root)):i for i in z.infolist() if not i.is_dir()}
        assert set(files)==set(hashes)|{'SHA256SUMS'}, (set(files)-set(hashes),set(hashes)-set(files))
        for name,entry in files.items():
            relative=PurePosixPath(name)
            assert not relative.is_absolute() and '..' not in relative.parts and chr(92) not in name
            assert ((entry.external_attr>>16)&0o170000)!=0o120000
            target=handoff/name
            if not target.exists():
                target.parent.mkdir(exist_ok=True,parents=True)
                with z.open(entry) as src,target.open('xb') as dst: shutil.copyfileobj(src,dst)
            if name=='SHA256SUMS':
                assert target.read_bytes()==sums
            else:
                assert sha(target)==hashes[name],name
    return hashes


def load(out, split=None, old=False):
    handoff=out/'handoff'
    root=handoff/('对照_旧高频/paired' if old else 'paired')
    selected=load_json(handoff/'组合数据清单.json')['selected_segments']
    result=[]
    for group,length in GROUPS.items():
        if split is not None and not group.startswith(split+'_'): continue
        if old and not group.endswith('high'): continue
        band=group.split('_')[-1]
        scope=group.split('_')[0]
        path=root/group
        schema=load_json(path/'schema.json')
        with np.load(path/'paired-inputs.npz',allow_pickle=False) as f:
            assert set(f.files)==set(schema)
            data={k:f[k] for k in f.files}
        expected=({'fit_high':60000,'validation_high':60002}[group] if old else length)
        for k,a in data.items():
            assert list(a.shape)==schema[k]['shape'] and str(a.dtype)==schema[k]['dtype'] and len(a)==expected
            assert np.isfinite(a).all(),(group,k)
        for axis in range(4):
            log={k:v[data['axis']==axis] for k,v in data.items()}
            sid,=np.unique(log['segment']);trial,=np.unique(log['trial'])
            layout=2026120605 if old or band=='low' else 2026120606
            if old:
                meta=dict(amplitude_rad=.06 if scope=='fit' else .05)
            else:
                meta,=[r for r in selected if r['layout']==layout and r['source_segment']==sid and r['trial']==trial and r['dataset']==scope]
            assert len(log['elapsed_us']) in (14999,15000,15001)
            assert log['elapsed_us'][0]==0 and log['elapsed_us'][-1]<30_000_000
            for k in ('elapsed_us','control_ns','sequence'): assert (np.diff(log[k].astype(np.int64))>0).all(),(group,k)
            assert np.all(np.diff(log['sequence'])==1)
            assert np.array_equal(log['control_ns'],log['board_ns'])
            log.update(name=f'{"old_" if old else ""}{group}_{AXES[axis]}',group=group,axis_id=axis,
                       t=log['elapsed_us']*1e-6,meta=meta,layout=layout,old=old)
            result.append(log)
    return result


def stage0(archive,out):
    hashes=extract(archive,out);raw=out/'handoff'
    high=load_json(raw/'manifest.json');low=load_json(raw/'低频来源/manifest.json')
    assert high['complete_8_segments'] and low['complete_16_segments']
    assert sha(raw/'records.bin')==high['source_sha256']
    assert sha(raw/'CtrBoard-H7_ALL.hex')==high['firmware_sha256']
    source=raw/'控制与解码源码/imcalib'
    process=(source/'Algorithm/process/pace2_process.c').read_text()
    geometry=(source/'Algorithm/estimation/leg_solver.c').read_text()
    config=(source/'config/machine_config.c').read_text()
    assert 'amplitude=PACE2_AMPLITUDE_RAD' in process and 'Leg_Solve_Geometry_z' in geometry
    assert 'Leg_Force_Map_Forward' in geometry and '.kp = 2200.0f' in config and '.kd = 25000.0f' in config
    results=[]
    for log in load(out):
        assert sha(raw/log['meta']['file'])==log['meta']['sha256']
        log['meta']['segment']=int(log['segment'][0])
        if log['layout']==2026120606: np.testing.assert_allclose(log['amplitude_rad'],.20,atol=1e-7)
        row=audit.check(log,raw)
        rot=Rotation.from_quat(log['quat_wxyz'][:,[1,2,3,0]])
        gravity=rot.apply([0.,0.,-1.],inverse=True)
        row.update(layout=log['layout'],amplitude_rad=log['meta']['amplitude_rad'],
                   body_rotation_peak_deg=float(np.degrees((rot[0].inv()*rot).magnitude().max())),
                   gravity_rotation_peak_deg=float(np.degrees(np.arccos(np.clip(gravity@gravity[0],-1.,1.))).max()))
        results.append(row)
    keys=('tau_joint_nm','tau_len_nm','tau_request_nm','closed_circle_m','length_reconstruction_m','target_waveform_rad')
    maxima={k:max(r[k] for r in results) for k in keys}
    assert len(results)==16 and sum(r['samples'] for r in results)==sum(GROUPS.values())
    assert all(maxima[k]<1e-4 for k in keys) and maxima['closed_circle_m']<1e-7,maxima
    write_json(out/'stage0_audit.json',dict(passed=True,archive_sha256=DIGEST,members_verified=len(hashes),groups=GROUPS,
               frames=sum(GROUPS.values()),maxima=maxima,cases=results,nonfinite=0,saturation=0,faults=0,
               provenance='v5 low and v6 high indexed by group and axis',policy_training_updates=0))
    print(maxima,flush=True)


def motion(seg):
    q=seg['q_model'][:,seg['axis_id']]
    goal=seg['target_model'][:,seg['axis_id']]
    t=seg['t']; f,phase,env=chirp(seg)
    sweep=(t>=5)&(t<25)
    high=seg['group'].endswith('high')
    rows=[]
    for lo,hi in BANDS['high' if high else 'low']:
        take=sweep&(f>=lo)&(f<=hi)
        z,res,fit=spectral.harmonic(t[take],phase[take],env[take],q[take])
        db=10*np.log10(max(np.mean(fit**2),1e-24)/max(np.mean(res**2),1e-24))
        freq,px=signal.welch(goal[take],fs=1/np.median(np.diff(t[take])),nperseg=1024,detrend='linear')
        _,c=signal.coherence(goal[take],q[take],fs=1/np.median(np.diff(t[take])),nperseg=1024,detrend='linear')
        # Include the nearest resolvable ordinate if this narrow band lies between FFT bins.
        band=(freq>=lo)&(freq<=hi)
        if not band.any(): band[np.argmin(abs(freq-(lo+hi)/2))]=True
        coherence=np.average(c[band],weights=px[band])
        pp=float(np.degrees(2*abs(z))); cycles=float(np.ptp(phase[take])/(2*np.pi))
        good=pp>=GATE['high_pp_deg' if high else 'low_pp_deg'] and db>=GATE['min_snr_db'] and coherence>=GATE['min_welch_coherence'] and cycles>=GATE['min_cycles']
        rows.append(dict(axis=AXES[seg['axis_id']],driven=True,freq_hz=[lo,hi],cycles=cycles,coherence=float(coherence),
                         snr_db=float(db),fundamental_pp_deg=pp,angle_sweep_pp_deg=float(np.degrees(np.ptp(q[sweep]))),
                         status='IDENTIFIABLE_MOTION' if good else 'INSUFFICIENT_MOTION_SNR'))
    return rows


def stage1(out):
    assert load_json(out/'stage0_audit.json')['passed']
    current=load(out)
    observations={s['name']:motion(s) for s in current}
    traces=[spectral.spectral(s) for s in current if s['group'].endswith('high')]
    fit_delay={scope:{axis:spectral.fit_delay([r for r in traces if r['axis']==axis and (scope=='all' or r['group']=='fit_high')])
                      for axis in AXES} for scope in ('all','fit_only')}
    old=load_json(OLD/'stage1_snr_delay.json')['delay_by_scope']['all']
    old_totals={a:old[a]['equivalent_low_frequency_ms'] for a in AXES}
    counts={g:sum(r['status']=='IDENTIFIABLE_MOTION' for k,v in observations.items() if k.startswith(g+'_') for r in v)
            for g in GROUPS}
    write_json(out/'stage1_snr_delay.json',dict(passed=True,gate=GATE,usable_bands=counts,motion=observations,
               all_high_delay_traces=traces,delay_by_scope=fit_delay,previous_2ms_equivalent_ms=old_totals,
               clock_metrics={g:{'feedback_age_ms':spectral.clock_stats(np.concatenate([(s['control_ns'][:,None]-s['feedback_rx_ns']).ravel()*1e-6 for s in current if s['group']==g])),
               'hal_submit_ms':spectral.clock_stats(np.concatenate([(s['submit_end_ns']-s['submit_begin_ns']).ravel()*1e-6 for s in current if s['group']==g]))} for g in GROUPS},
               method='Hann Welch 1024, 50% overlap, linear detrend, input-power weighted coherence. Report nearest FFT bin at low-frequency resolution limit. Torque delay fit high only; fit_only excludes reverse sweeps.',policy_training_updates=0))
    print(counts,flush=True)


def stage2(out):
    from scripts.agent.real2sim import pace2_16seg_2_baseline as gpu
    stage1=load_json(out/'stage1_snr_delay.json');assert stage1['passed']
    logs=load(out);model=gpu.setup(out,logs)
    cfgs=gpu.baselines(model,stage1,include_open=False)
    cfgs[-1]['name']='refit180_link'
    traces,ticks=gpu.replay(model,logs,cfgs,substep_checks=True)
    rows=gpu.save(out,'baselines',logs,cfgs,traces,stage1)
    ok=all(map(gpu.strictly_valid,rows))
    pose={s['name']:{'clock_rounding_us':s['max_clock_rounding_us']} for s in logs}
    write_json(out/'stage2_baseline.json',dict(passed=ok,configs=cfgs,cases=rows,clock=pose,gpu_world_steps=ticks,
              dt_s=.0002,control_s=.002,body='fixed, measured inverse-rotated gravity per control tick',policy_training_updates=0))
    assert ok,[r for r in rows if not gpu.strictly_valid(r)]


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',type=int,choices=(0,1,2))
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    parser.add_argument('--output',type=Path,default=OUT)
    a=parser.parse_args()
    if a.stage==0: stage0(a.archive,a.output)
    else: (stage1 if a.stage==1 else stage2)(a.output)


if __name__=='__main__':
    main()
