"""Read-only preflight for a low-speed wheel/pitch SYSID handoff ZIP."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np
from scipy import signal


SCHEMA = 'low-speed-wheel-pitch-v1'
WEIGHT = '81becccf64d36ae317de064e8310c3e60608c81abf402a2735d1c992d10b9269'
FREQ = (.5,.85,1.2,1.65)
HIP = ('lf','lr','rf','rr')
WHEEL = ('lw','rw')
COMMON = ('h7_us','seq','board_drops','fault','protection','saturated','valid','injection',
          *(f'{key}_{axis}' for axis in WHEEL for key in ('pos_rad','vel_rad_s','target_rad_s','req_nm','fb_current_raw',
                                                          'fb_rx_us','submit_us','cmd_current_raw')))
ROBOT = ('pitch_deg','roll_deg','height_m','imu_rx_us',
         *(f'quat_{a}' for a in 'wxyz'),*(f'{key}_{a}' for key in ('gyro_rad_s','acc_m_s2') for a in 'xyz'),
         *(f'{key}_{axis}' for axis in HIP for key in ('pos_rad','vel_rad_s','req_nm','fb_nm','fb_rx_us')))
GROUND = ('ground_x_m','ground_v_m_s','ground_sync_us','obs_seq','action_seq',
          'cmd_vx_m_s','cmd_yaw_rad_s','cmd_leg_length_m','model_height_cmd_m',
          *(f'obs_{i}' for i in range(25)),*(f'action_{i}' for i in range(6)))


def h1(x, y, f, fs=200):
    """Welch H1 using repeated 4 s Hann segments and 50% overlap."""
    n = round(fs*4)
    if len(x)<2*n:
        raise ValueError('At least 8 s of steady excitation required')
    options = dict(fs=fs,nperseg=n,noverlap=n//2,nfft=round(fs*20))
    hz,xx = signal.welch(x,**options)
    _,yy = signal.welch(y,**options)
    _,xy = signal.csd(x,y,**options)
    i = np.argmin(abs(hz-f))
    if xx[i]<=1e-16 or yy[i]<=1e-20:
        return dict(gain=None,phase_deg=None,coherence=0.,input_asd=float(np.sqrt(xx[i])),output_asd=float(np.sqrt(yy[i])))
    response = xy[i]/xx[i]
    return dict(gain=float(abs(response)),phase_deg=float(np.angle(response,deg=True)),
                coherence=float(np.clip(abs(xy[i])**2/(xx[i]*yy[i]),0,1)),
                input_asd=float(np.sqrt(xx[i])),output_asd=float(np.sqrt(yy[i])))


def reversal_count(x, dead):
    polarity = np.sign(x[np.abs(x)>dead])
    return int(np.count_nonzero(np.diff(polarity)))


def sha_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024*1024),b''):
        digest.update(chunk)
    return digest.hexdigest()


def table(z, path, required):
    with z.open(path) as f:
        rows = csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'))
        if missing := set(required)-set(rows.fieldnames or []):
            raise ValueError(f'{path} missing {sorted(missing)}')
        a = np.array([[float(row[k]) for k in required] for row in rows],dtype=float)
    if len(a)<2 or not np.isfinite(a).all():
        raise ValueError(f'{path} empty, too short or nonfinite')
    return dict(zip(required,a.T,strict=True))


def examine(z, trial):
    ground = trial['experiment']=='B'
    mode = trial['mode']
    if trial['experiment'] not in ('A','B') or mode not in (('tone','zero') if ground else ('ramp','reversing','one_direction')):
        raise ValueError('Invalid experiment or mode')
    if ground and trial['axis']!='pair':
        raise ValueError('B requires symmetric pair')
    frequency = float(trial.get('hz',0))
    if mode not in ('ramp','zero') and frequency not in (FREQ if ground else (*FREQ,2.5)):
        raise ValueError('Invalid excitation frequency')
    if trial['axis'] not in ('left','right','pair'):
        raise ValueError('Invalid axis')
    measured_torque = bool(trial.get('calibrated_wheel_torque',False))
    columns = COMMON + ROBOT + (GROUND if ground else ()) + (('fb_nm_lw','fb_nm_rw') if measured_torque else ())
    a = table(z,trial['csv'],columns)
    t = (a['h7_us']-a['h7_us'][0])*1e-6
    dt, seq = np.diff(t),np.diff(a['seq'])
    if np.min(dt)<=0 or np.min(seq)<1 or np.any(seq!=np.round(seq)):
        raise ValueError('Nonmonotonic H7 clock or sequence')
    lost = int(np.sum(seq-1))
    fs = 1/float(np.median(dt))
    errors = []
    if not (198<=fs<=202 and np.max(dt)<=.015001 and lost/(len(t)+lost)<=.005 and np.ptp(a['board_drops'])==0):
        errors.append('sample_rate_or_drops')
    # Gate active runs even outside the FFT window.
    if np.any(a['fault']!=0) or np.any(a['protection']!=0) or np.any(a['saturated']!=0) or np.any(a['valid']!=1):
        errors.append('fault_protection_saturation_or_invalid')
    lo,hi = map(float,trial['score_s'])
    if not (0<=lo<hi<=t[-1]+.005001):
        raise ValueError('Scoring window outside captured samples')
    if mode not in ('ramp','zero') and hi-lo<19.999:
        errors.append('steady_tone_shorter_than_20_s')
    keep = (t>=lo)&(t<hi)
    grid = lo+np.arange(round((hi-lo)*200))/200
    if len(grid)<2 or grid[-1]>t[-1]+1e-8 or np.count_nonzero(keep)<2:
        raise ValueError('Scoring window not covered by samples')
    row = dict(trial=trial['id'],fs_hz=fs,seq_missing=lost,max_gap_ms=float(np.max(dt)*1000),
               calibration=measured_torque, wheels={},response={},errors=errors)
    for field in ('imu_rx_us',*(f'fb_rx_us_{axis}' for axis in HIP)):
        age = a['h7_us']-a[field]
        if np.any(a[field]<=0) or np.any(age<0) or np.any(np.diff(a[field])<0) or np.percentile(age[keep],99)>10000:
            errors.append(f'{field}_invalid_or_stale')
    quat_norm = np.linalg.norm(np.stack([a[f'quat_{k}'] for k in 'wxyz']),axis=0)
    if np.max(abs(quat_norm-1.))>.02:
        errors.append('imu_quat_norm')
    if ground:
        if np.max(abs(a['ground_sync_us']))>5000 or np.ptp(a['ground_x_m'])<1e-6 and mode=='tone':
            errors.append('independent_motion_or_external_clock_alignment')
        if np.max(np.abs([a['pitch_deg'],a['roll_deg']]))>5. or np.max(np.abs([a['req_nm_lw'],a['req_nm_rw']]))>=3.9:
            errors.append('attitude_or_wheel_request_limit')
        if (np.max(abs(a['cmd_vx_m_s'][keep]))>.005 or np.max(abs(a['cmd_yaw_rad_s'][keep]))>.01
                or np.max(abs(a['model_height_cmd_m'][keep]-float(trial['height_m'])))>.002):
            errors.append('base_command_or_model_height_mismatch')
        if np.any(np.diff(a['obs_seq'])<0) or np.any(np.diff(a['action_seq'])<0):
            errors.append('observation_or_action_tick_reversed')
    elif np.max(np.abs([a['vel_rad_s_lw'],a['vel_rad_s_rw']]))>=8. or np.max(np.abs([a['req_nm_lw'],a['req_nm_rw']]))>.18001:
        errors.append('bench_speed_or_request_limit')
    interpolation = lambda key: np.interp(grid,t,a[key])
    def feedback(key,axis):
        # Collapse repeated snapshots by H7 reception time before interpolation.
        stamp = a[f'fb_rx_us_{axis}']
        unique,first = np.unique(stamp,return_index=True)
        return np.interp(grid,(unique-a['h7_us'][0])*1e-6,a[f'{key}_{axis}'][first])
    active = WHEEL if trial['axis']=='pair' else (WHEEL[trial['axis']=='right'],)
    for axis in WHEEL:
        field = a[f'fb_current_raw_{axis}']
        stamp = a[f'fb_rx_us_{axis}']
        age = a['h7_us']-stamp
        updates = int(np.count_nonzero(np.diff(stamp[keep])>0))
        current_codes = len(np.unique(field[keep]))
        submit_age = a['h7_us']-a[f'submit_us_{axis}']
        crossings = reversal_count(a[f'vel_rad_s_{axis}'][keep],.4)
        row['wheels'][axis] = dict(current_codes=current_codes,rx_updates=updates,
                                  p99_age_us=float(np.percentile(age[keep],99)),reversals=crossings)
        if np.any(stamp<=0) or np.any(np.diff(stamp)<0) or np.any(age<0) or np.percentile(age[keep],99)>10000 or updates/(hi-lo)<100:
            errors.append(f'{axis}_feedback_stale_or_invalid')
        if np.any(a[f'submit_us_{axis}'][keep]<=0) or np.any(np.abs(submit_age[keep])>5000):
            errors.append(f'{axis}_request_not_aligned')
        if axis in active and mode!='zero' and current_codes<3:
            errors.append(f'{axis}_current_frozen')
        if axis in active and mode=='reversing' and crossings<max(2,int(.7*2*frequency*(hi-lo))):
            errors.append(f'{axis}_too_few_reversals')
        if axis in active and mode=='ramp' and (np.min(a[f'vel_rad_s_{axis}'][keep])>=-.4 or np.max(a[f'vel_rad_s_{axis}'][keep])<=.4):
            errors.append(f'{axis}_no_bilateral_breakaway')
        if axis in active and mode=='one_direction' and (crossings>0 or np.min(abs(a[f'vel_rad_s_{axis}'][keep]))<=.4):
            errors.append(f'{axis}_not_one_direction')
    x = interpolation('injection')
    if mode not in ('ramp','zero') and len(grid)>=1600:
        cycles = 2*np.pi*frequency*grid
        design = np.column_stack((np.ones(len(grid)),np.sin(cycles),np.cos(cycles)))
        _, sine, cosine = np.linalg.lstsq(design,x,rcond=None)[0]
        amplitude = float(np.hypot(sine,cosine))
        row['injection_fundamental_peak'] = amplitude
        nominal_amp = abs(float(trial['amplitude']))
        if not nominal_amp>0 or abs(amplitude-nominal_amp)>.05*nominal_amp:
            errors.append('injection_amplitude_mismatch')
        if ground:
            expected = int(trial.get('polarity',0))*np.sin(2*np.pi*frequency*(grid-float(trial['injection_start_s'])))
            if np.std(x)==0. or not np.any(expected) or np.corrcoef(x,expected)[0,1]<.995:
                errors.append('injection_phase_or_polarity_mismatch')
            v = .0525*(interpolation('vel_rad_s_lw')-interpolation('vel_rad_s_rw'))/2
            outs = dict(wheel_m_s=v,pitch_deg=interpolation('pitch_deg'),pitch_rate=interpolation('gyro_rad_s_y'),
                        ground_v_m_s=interpolation('ground_v_m_s'))
            unit = 'fb_nm' if measured_torque else 'fb_current_raw'
            outs[unit] = (feedback(unit,'lw')-feedback(unit,'rw'))/2
            outs.update({f'hip_{k}_{ax}':interpolation(f'{k}_{ax}') for ax in HIP for k in ('pos_rad','req_nm','fb_nm')})
            row['response'] = {key:h1(x,y,frequency) for key,y in outs.items()}
            if min(row['response'][k]['coherence'] for k in ('wheel_m_s','pitch_deg','pitch_rate',unit))<.90:
                errors.append('closed_loop_coherence_below_0.90')
        else:
            for axis in active:
                unit = 'fb_nm' if measured_torque else 'fb_current_raw'
                submit = a[f'submit_us_{axis}']
                unique,first = np.unique(submit,return_index=True)
                request = np.interp(grid,(unique-a['h7_us'][0])*1e-6,a[f'req_nm_{axis}'][first])
                estimate = h1(request,feedback(unit,axis),frequency)
                row['response'][axis] = estimate
                if estimate['coherence']<.90:
                    errors.append(f'{axis}_request_feedback_coherence_below_0.90')
    return row,(grid,x)


def check(archive, expected_sha):
    with archive.open('rb') as f:
        actual = sha_stream(f)
    result = dict(archive_sha256=actual,schema=SCHEMA,policy_training_updates=0,errors=[],trials=[],pairs=[],passed=False)
    if actual!=expected_sha.lower():
        result['errors'].append('archive_sha256_mismatch')
        return result
    with ZipFile(archive) as z:
        if len(set(z.namelist()))!=len(z.namelist()) or z.testzip() is not None:
            result['errors'].append('duplicate_paths_or_zip_crc_failure')
            return result
        result['zip_crc_pass'] = True
        manifest = json.loads(z.read('manifest.json'))
        if manifest['schema']!=SCHEMA or manifest.get('h7_frame_crc_errors')!=0:
            raise ValueError('Unrecognized schema or H7 frame CRC errors')
        files = manifest['files']
        for path,entry in files.items():
            if z.getinfo(path).file_size!=entry['bytes']:
                raise ValueError(f'{path}: byte count mismatch')
            with z.open(path) as f:
                if sha_stream(f)!=entry['sha256']:
                    raise ValueError(f'{path}: member SHA mismatch')
        pairs = defaultdict(dict)
        seen = set()
        trials = manifest['trials']
        if not trials:
            raise ValueError('No trials')
        for tr in trials:
            if tr['id'] in seen or tr['csv'] not in files or not set(tr['raw_files']) or not set(tr['raw_files'])<=files.keys():
                raise ValueError('Duplicate ID or missing hashed raw/CSV file')
            seen.add(tr['id'])
            if tr.get('calibrated_wheel_torque') and tr.get('torque_calibration_file') not in files:
                raise ValueError('Missing calibration file')
            if tr['experiment']=='B':
                if manifest.get('checkpoint_sha256')!=WEIGHT or not all(tr.get(k) in files for k in ('video','tracking_file','sync_file')):
                    raise ValueError('Frozen checkpoint or independent tracking records missing')
            try:
                row,data = examine(z,tr)
            except (ValueError,KeyError) as exc:
                result['trials'].append(dict(trial=tr['id'],errors=[str(exc)]))
                continue
            result['trials'].append(row)
            if tr['experiment']=='B' and tr['mode']=='tone':
                key = (tr['pair_id'],float(tr['height_m']),float(tr['hz']),abs(float(tr['amplitude'])))
                polarity = int(tr['polarity'])
                if polarity not in (-1,1) or polarity in pairs[key]:
                    raise ValueError('Invalid or duplicate pair polarity')
                pairs[key][polarity] = data
        for key, partners in pairs.items():
            aligned, rms, lag_ms = False,None,None
            if set(partners)=={-1,1}:
                tn,xn = partners[-1]
                tp,xp = partners[1]
                aligned = len(tn)==len(tp) and abs(tn[0]-tp[0])<=.005001
                if aligned:
                    samples = max(float(np.sqrt(np.mean(xp*xp))),1e-12)
                    rms = float(np.sqrt(np.mean((xp+xn)**2))/samples)
                    lags = signal.correlation_lags(len(xp),len(xn))
                    local = abs(lags)<=4
                    lag_ms = int(lags[local][np.argmax(signal.correlate(xp,-xn)[local])])*5
                    aligned = rms<=.05 and abs(lag_ms)<=5
            result['pairs'].append(dict(key=key,aligned=aligned,relative_residual_rms=rms,lag_ms=lag_ms))
        result['passed'] = not any(t['errors'] for t in result['trials']) and all(p['aligned'] for p in result['pairs'])
        result['coverage'] = dict(trials=len(trials), B_pairs=len(pairs),
                                  independent_torque_calibration_all=all(t.get('calibration',False) for t in result['trials']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--output',type=Path,help='New optional JSON report outside the input ZIP')
    args = parser.parse_args()
    try:
        result = check(args.archive,args.sha256)
    except (ValueError,KeyError,OSError,TypeError,RuntimeError,BadZipFile,EOFError,ZlibError) as exc:
        result = dict(passed=False,errors=[str(exc)],policy_training_updates=0)
    text = json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as file:
            file.write(text)
    print(text,end='')
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
