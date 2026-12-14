"""real2sim / capture audit. Run with python -m scripts.agent real2sim <action>."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def analyze_leg_step_capture():
    """Measure a recorded wheel-step gesture from a bounded live-journal slice; no hardware commands."""
    import struct

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_huananhu as mirror
    from h7_output_capture import CaptureParser

    parser = argparse.ArgumentParser(analyze_leg_step_capture.__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--marker', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    marker = json.loads(args.marker.read_text())
    path = args.session / 'stream.jsonl'
    bound = path.stat().st_size
    frames, outputs = mirror.FrameParser(), CaptureParser()
    dials, geometries, controls = [], [], []
    digest = hashlib.sha256()
    with path.open('rb') as source:
        start = marker['source_byte_begin']
        if start:
            source.seek(start - 1)
            if source.read(1) != b'\n':
                source.readline()
        begin = source.tell()
        while source.tell() < bound:
            position = source.tell()
            raw = source.readline(bound - source.tell())
            if not raw.endswith(b'\n'):
                source.seek(position)
                break
            digest.update(raw)
            event = json.loads(raw)
            if event['type'] != 'data':
                continue
            chunk = bytes.fromhex(event['data_hex'])
            for frame in frames.feed(chunk):
                t = mirror.read_u32(frame[8:10]) / 1000
                if t >= marker['before_board_s']:
                    dials.append([t, float(frame[91]), int(frame[152]), int(frame[2])])
            for packet in outputs.feed(chunk):
                for row in packet['records']:
                    t = row[3] / 1e9
                    if t < marker['before_board_s']:
                        continue
                    if row[1] == 4:
                        targets = struct.unpack('<2f', struct.pack('<4h', *row[16:20]))
                        geometries.append([t, *row[11:13], *targets, row[20], row[5]])
                    elif row[1] == 1:
                        controls.append([t, *row[6:12], row[5]])
        end = source.tell()
    dials, g, c = map(np.asarray, (dials, geometries, controls))
    assert len(dials) and len(g) and len(c)
    moving = np.flatnonzero(abs(dials[:, 1]) > 1e-7)
    assert len(moving), 'No observed dial gesture in this slice'
    groups = np.split(moving, np.flatnonzero((np.diff(moving) != 1) | (np.diff(dials[moving, 0]) > .03)) + 1)
    neutral_after = dials[(dials[:, 0] > dials[moving[-1], 0]) & (dials[:, 1] == 0)]
    before = np.array(marker['before_targets_m'])
    after = np.median(g[g[:, 0] >= g[-1, 0] - 1., 3:5], axis=0)
    before_actual = g[0, 1:3]
    after_actual = np.median(g[g[:, 0] >= g[-1, 0] - 1., 1:3], axis=0)
    delta = (after - before) * 1000
    report = dict(session=str(args.session), byte_begin=begin, byte_end=end, source_slice_sha256=digest.hexdigest(),
                  marker=marker, geometry_records=len(g), mirror_frames=len(dials),
                  gestures=[dict(start_board_s=float(dials[i[0], 0]), end_board_s=float(dials[i[-1], 0]),
                                 observed_duration_s=float(np.ptp(dials[i, 0])), direction='contract' if np.median(dials[i, 1]) < 0 else 'extend') for i in groups],
                  targets_before_m=before.tolist(), targets_after_m=after.tolist(), target_change_mm=delta.tolist(),
                  actual_before_m=before_actual.tolist(), actual_after_m=after_actual.tolist(),
                  actual_change_mm=((after_actual - before_actual) * 1000).tolist(),
                  single_contract_step_observed=bool(len(groups) == 1 and np.median(dials[moving, 1]) < 0 and np.max(abs(delta + 10)) < .02),
                  post_gesture_neutral_span_s=float(np.ptp(neutral_after[:, 0])) if len(neutral_after) else 0.,
                  maximum_abs_requested_torque_nm=np.max(abs(c[:, 1:7]), axis=0).tolist(),
                  zero_wheel_requests=bool(np.all(c[:, 5:7] == 0)),
                  faults_observed=bool(np.any(c[:, -1]) or np.any(g[:, -1]) or np.any(dials[:, -1])),
                  step_version_observed=bool(np.all(g[:, 5].astype(int) & 128)),
                  latest_recovering=bool(int(g[-1, 5]) & 32),
                  parser_candidate_rejections=dict(mirror=frames.rejected, output=outputs.rejected),
                  limitation='Observed gesture/targets only; not exact actual-length increment, complete CAN delivery or whole-run acceptance. Mirror candidate rejections in a mixed binary stream are not themselves lost-frame counts')
    np.savez_compressed(args.output / 'step-traces.npz', dials=dials, geometry=g, control=c)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'analyze_leg_step_capture.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(report, indent=2))


def audit_joint_recording_data():
    """Audit actual selected H7 joint-recording windows, independent of simulation fitting."""

    import numpy as np
    from scipy.signal import savgol_filter

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit


    DECODED={
        'original':Path('artifacts/real2sim/h7-leg-capture-20261104/leg-neutral-motion-05-output'),
        'wide':Path('artifacts/real2sim/h7-response-validation-20261104-01/trial-01-output'),
        'slow':Path('artifacts/real2sim/h7-leg-soft-boundary-20261104-01/powered-01-output'),
        'fast':Path('artifacts/real2sim/h7-leg-soft-boundary-20261104-01/powered-01-output')}


    def metrics(reference, rows, archive_path):
        start=reference['window_start_board_s'];end=start+reference['duration_s']
        sequence=np.array([int(r['sequence']) for r in rows])
        controls={};states={};geometry={};faults=[];gated=[];can_failed=[]
        for row in rows:
            t=int(row['begin_ns'])/1e9;identifier=int(row['id']);kind=row['kind']
            if kind=='can':
                if row['flags_or_hal']!='0':can_failed.append(t)
                continue
            if row['fault']!='0' or row['strategy']!='6':faults.append([t,row['strategy'],row['fault']])
            if kind=='control':
                if int(row['flags_or_hal'])&62!=60:gated.append(t)
                controls[identifier]=[t,*[float(row[f'request_{j}_firmware_nm']) for j in range(6)]]
            elif kind=='leg_state':
                states[identifier]=[t,*[float(row[f'leg_{j}_position_rad']) for j in range(4)],
                    *[float(row[f'leg_{j}_velocity_rad_s']) for j in range(4)],*[float(row[f'leg_{j}_rx_age_us']) for j in range(4)]]
            elif kind=='leg_geometry':
                geometry[identifier]=[t,*[float(row[f'leg_{j}_feedback_torque_nm']) for j in range(4)],int(row['leg_valid_flags'])]
        all_controls=np.array([r for r in controls.values() if start<=r[0]<=end])
        ids=[i for i,r in controls.items() if start<=r[0]<=end and i in states and i in geometry]
        c=np.array([controls[i] for i in ids]);s=np.array([states[i] for i in ids]);g=np.array([geometry[i] for i in ids])
        u=c[:,1:5];q=s[:,1:5];v=s[:,5:9];feedback=g[:,1:5]
        dt=np.diff(all_controls[:,0]);state_dt=np.diff(s[:,0])
        assert len(c)>100 and not faults and not gated and not can_failed
        assert np.all(np.diff(sequence)==1),'Missing output event in selected window including50ms margins'
        assert dt.max()<=.002 and state_dt.min()>0
        assert s[:,9:].max()<5000 and np.max(abs(all_controls[:,5:7]))==0.
        assert max(abs(all_controls[0,0]-start),abs(all_controls[-1,0]-end))<=.002
        # 位置记录节流到最多500Hz；使用窗外原始点确认插值覆盖，而非误当1kHz控制缺帧。
        state_times=np.array([r[0] for r in states.values()])
        assert state_times.min()<=start and state_times.max()>=end
        # 核对真正送入拟合器的1ms零阶保持力矩及未平滑位置来自这些原始记录。
        metadata=json.loads((Path(reference['session'])/'meta.json').read_text())
        config=Path(metadata['machine_config']['path'])
        assert fit.audit.digest(config)==reference['config_sha256']
        sign,_=fit.prior.replay.mirror.load_mapping(config)
        control_source=np.array(list(controls.values()))
        state_source=np.array(list(states.values()))
        with np.load(archive_path) as saved:
            times=start+saved['time_s'][:-1]
            indices=np.searchsorted(control_source[:,0],times,side='right')-1
            assert indices.min()>=0
            torque_input_error=float(abs(control_source[indices,1:7]*sign-saved['submitted_model_torque'][:,0]).max())
            assert torque_input_error<1e-8
            measured=saved['real_motor_state']
            keep=(measured[:,0]>=start+.01)&(measured[:,0]<=end-.01)
            indices=np.searchsorted(state_source[:,0],measured[keep,0])
            assert abs(state_source[indices,0]-measured[keep,0]).max()<1e-8
            pose_input_error=float(abs(state_source[indices,1:9]-measured[keep,1:9]).max())
            assert pose_input_error<1e-10
        rank=[]
        for side in (0,1):
            a=all_controls[:,1+2*side:3+2*side];sv=np.linalg.svd(a,compute_uv=False)
            rank.append(dict(side=('left','right')[side],second_to_first_singular_ratio=float(sv[1]/sv[0]),
                             effective_rank_relative_1e_5=int(np.sum(sv>sv[0]*1e-5)),
                             front_plus_rear_max_abs_nm=float(abs(a.sum(1)).max()),
                             front_minus_rear_rms_nm=float(np.sqrt(np.mean((a[:,0]-a[:,1])**2)))))
        grid=np.arange(s[0,0],s[-1,0],.001)
        position=np.column_stack([np.interp(grid,s[:,0],q[:,j]) for j in range(4)])
        speed=np.column_stack([np.interp(grid,s[:,0],v[:,j]) for j in range(4)])
        derivative=savgol_filter(position,31,3,deriv=1,delta=.001,axis=0)
        velocity=[]
        for j in range(4):
            moving=abs(derivative[:,j])>.05;moving[:100]=moving[-100:]=False
            quiet=(grid<=start+.2)
            if moving.sum()>20:
                corr=float(np.corrcoef(derivative[moving,j],speed[moving,j])[0,1])
                gain=float(derivative[moving,j]@speed[moving,j]/(derivative[moving,j]@derivative[moving,j]))
            else:corr=gain=None
            dq=abs(np.diff(q[:,j]));resolution=float(np.percentile(dq[dq>1e-7],5)) if np.any(dq>1e-7) else None
            velocity.append(dict(joint=('LF','LR','RF','RR')[j],position_span_deg=float(np.degrees(np.ptp(q[:,j]))),
                position_resolution_p5_rad=resolution,max_sample_position_jump_deg=float(np.degrees(dq.max())),
                initial_200ms_position_span_deg=float(np.degrees(np.ptp(position[quiet,j]))),
                initial_200ms_feedback_speed_range_rad_s=[float(speed[quiet,j].min()),float(speed[quiet,j].max())],
                moving_samples=int(moving.sum()),position_derivative_vs_feedback_correlation=corr,
                feedback_over_position_derivative_gain=gain,
                derivative_feedback_rmse_rad_s=float(np.sqrt(np.mean((speed[100:-100,j]-derivative[100:-100,j])**2)))))
        torque=[]
        for j in range(4):
            error=feedback[:,j]-u[:,j]
            # 此处只比较两种板端数值，不把驱动器反馈当作独立实测轴矩。
            quiet=(c[:,0]<=start+.2)
            torque.append(dict(joint=('LF','LR','RF','RR')[j],request_peak_nm=float(abs(u[:,j]).max()),
                feedback_minus_request_rmse_nm=float(np.sqrt(np.mean(error**2))),
                feedback_minus_request_peak_nm=float(abs(error).max()),
                signed_gain_no_intercept=float(u[:,j]@feedback[:,j]/(u[:,j]@u[:,j])),
                correlation=float(np.corrcoef(u[:,j],feedback[:,j])[0,1]),
                initial_mean_request_nm=float(u[quiet,j].mean()),initial_mean_feedback_nm=float(feedback[quiet,j].mean())))
        return dict(window_board_s=[start,end],samples_controls=len(all_controls),samples_paired=len(c),event_sequence_contiguous=True,
            faults=faults,gated_outputs=gated,failed_can_enqueues=can_failed,
            control_period_ms=[float(np.min(dt)*1000),float(np.median(dt)*1000),float(np.max(dt)*1000)],
            state_period_ms=[float(np.min(state_dt)*1000),float(np.median(state_dt)*1000),float(np.max(state_dt)*1000)],
            state_record_rate_hz=float((len(s)-1)/(s[-1,0]-s[0,0])),
            position_interpolation_brackets_cover_window=True,
            fitter_input_torque_max_difference_nm=torque_input_error,
            fitter_measured_state_max_difference=pose_input_error,
            max_motor_feedback_age_us=float(s[:,9:].max()),wheel_requests_zero=True,
            state_minus_control_timestamp_us=[float((s[:,0]-c[:,0]).min()*1e6),float((s[:,0]-c[:,0]).max()*1e6)],
            geometry_minus_control_timestamp_us=[float((g[:,0]-c[:,0]).min()*1e6),float((g[:,0]-c[:,0]).max()*1e6)],
            rank=rank,velocity=velocity,torque=torque,matched_id_count=len(ids))


    def main():
        parser=argparse.ArgumentParser(audit_joint_recording_data.__doc__);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        references={n:json.loads((Path('artifacts/real2sim/h7-static-constrained-joint-refit-20261105-02/inputs')/n/'report.json').read_text()) for n in DECODED}
        results={};sources=[]
        for decoded in dict.fromkeys(DECODED.values()):
            names=[n for n,p in DECODED.items() if p==decoded]
            source_report=json.loads((decoded/'report.json').read_text())
            first=references[names[0]];session=Path(first['session'])
            metadata=json.loads((session/'meta.json').read_text())
            assert metadata['complete'] and fit.audit.digest(session/'stream.jsonl')==metadata['stream_sha256']==source_report['stream_sha256']
            windows={n:[] for n in names}
            for row in csv.DictReader((decoded/'outputs.csv').open()):
                t=int(row['begin_ns'])/1e9
                for name in names:
                    r=references[name];start=r['window_start_board_s'];end=start+r['duration_s']
                    if start-.05<=t<=end+.05:windows[name].append(row)
            for n in names:
                archive=Path('artifacts/real2sim/h7-static-constrained-joint-refit-20261105-02/inputs')/n/'replay.npz'
                results[n]=metrics(references[n],windows[n],archive)
                print('Audited '+n,flush=True)
            sources.append(dict(decoded=str(decoded),decoded_report_sha256=fit.audit.digest(decoded/'report.json'),
                decoded_csv_sha256=fit.audit.digest(decoded/'outputs.csv'),
                session=str(session),stream_sha256=metadata['stream_sha256'],whole_stream_complete=source_report['complete_observed_span'],
                whole_stream_event_gaps=source_report['event_sequence_gaps'],whole_stream_drop_increase=source_report['queue_drop_increase']))
        report=dict(scope='Original selected dynamic-data quality and identification coverage; no simulation or calibration changes',
            sources=sources,results=results,new_environment_steps=0,hardware_access=False,
            limitations=['Numeric feedback/request agreement does not establish true shaft torque',
                'Rank-deficient input coverage does not prove that fitting the observed trajectories is impossible',
                '31ms offline derivative smoothing is only a consistency diagnostic, not a measured acceleration',
                'No independently measured fixture translation, contact force or shaft torque'])
        fit.search.write_json(args.output/'report.json',report)
        shutil_source=Path(__file__)
        (args.output/shutil_source.name).write_bytes(shutil_source.read_bytes())

    main()


def audit_length_held_commands():
    """Verify every1kHz gated output between the paired500Hz joint-controller updates."""

    import numpy as np

    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'sim2sim'))
    from h7_output_capture import CaptureParser

    parser=argparse.ArgumentParser(audit_length_held_commands.__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--paired',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    source=json.loads((args.paired/'report.json').read_text())
    with np.load(args.paired/'paired-records.npz') as a:paired=a['kind1']
    first,last=int(paired[0,4]),int(paired[-1,4]);decoder=CaptureParser();digest=hashlib.sha256();rows=[]
    with (args.session/'stream.jsonl').open('rb') as file:
        file.seek(source['stream_window_start_byte'])
        while file.tell()<source['stream_window_end_byte']:
            line=file.readline();assert file.tell()<=source['stream_window_end_byte'];digest.update(line)
            event=json.loads(line)
            if event['type']!='data':continue
            for packet in decoder.feed(bytes.fromhex(event['data_hex'])):
                for row in packet['records']:
                    if row[1]==1 and first<=row[4]<=last:
                        rows.append([row[2],row[4],*row[6:12],row[20],row[5],row[21]])
    assert digest.hexdigest()==source['stream_window_sha256']
    raw=np.array(rows);assert np.all(np.diff(raw[:,1])==1)
    indices=np.searchsorted(paired[:,4],raw[:,1],side='right')-1
    error=raw[:,2:8]-paired[indices,6:12];wrong=np.any(error!=0,axis=1)
    flags,counts=np.unique(raw[:,8],return_counts=True)
    report=dict(scope='all gated dispatches checked; no hardware commands or physics',source_window_sha256=digest.hexdigest(),
                dispatches=len(raw),paired_updates=len(paired),all_ids_contiguous=True,
                max_held_request_error_nm=float(abs(error).max()),unexpected_request_count=int(wrong.sum()),
                fault_count=int(np.count_nonzero(raw[:,9])),non_strategy7_count=int(np.count_nonzero(raw[:,10]!=7)),
                dm_hal_failure_count=int(np.count_nonzero((raw[:,8].astype(int)&4)==0)),
                flags_histogram={str(int(f)):int(c) for f,c in zip(flags,counts)},
                period_us_range=(np.array([np.diff(raw[:,0]).min(),np.diff(raw[:,0]).max()])/1000).tolist(),
                mismatch_examples=raw[np.flatnonzero(wrong)[:10]].tolist())
    report['passed']=bool(not wrong.any() and not report['fault_count'] and not report['non_strategy7_count'] and not report['dm_hal_failure_count'])
    np.savez_compressed(args.output/'dispatches.npz',columns=np.array(['begin_ns','id','lf0','lf00','rf0','rf00','lfwheel','rfwheel','flags','fault','strategy']),values=raw)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert report['passed']


def audit_right_pose_attempt():
    """Freeze a raw-byte window and inspect actual right-pose state/lock events; no hardware."""
    from collections import Counter
    import struct

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    from h7_output_capture import CaptureParser
    from scripts.agent.real2sim.inspect_pose_rc_transition import first_control_time

    parser = argparse.ArgumentParser(audit_right_pose_attempt.__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--after-observation', type=Path)
    parser.add_argument('--start-board-s', type=float)
    parser.add_argument('--end-board-s', type=float)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    stream = args.session / 'stream.jsonl'
    end = stream.stat().st_size
    if args.start_board_s is not None:
        low, high = 0, end
        while high-low>1048576:
            middle=(low+high)//2; value=first_control_time(stream,middle)
            if value is None: raise ValueError('Cannot locate start time')
            if value<args.start_board_s: low=middle
            else: high=middle
        start=max(0,low-1048576)
    elif args.after_observation is not None:
        start = max(0, json.loads(args.after_observation.read_text())['stream_bytes'] - 4194304)
    else: raise ValueError('Specify a start board time or observation')
    decoder, digest = CaptureParser(), hashlib.sha256()
    bundles, transitions = {}, []
    gaps, previous_seq, dropped = [], None, []
    latest_control = None
    with stream.open('rb') as file:
        file.seek(start)
        if start: file.readline()
        start = file.tell(); used_end = start
        while file.tell() < end:
            line = file.readline()
            if file.tell() > end or not line.endswith(b'\n'): break
            digest.update(line); used_end = file.tell()
            event = json.loads(line)
            if event['type'] != 'data': continue
            for packet in decoder.feed(bytes.fromhex(event['data_hex'])):
                dropped.append(packet['dropped'])
                for row in packet['records']:
                    if previous_seq is not None and (row[0] - previous_seq) & 0xffffffff != 1:
                        gaps.append([previous_seq, row[0]])
                    previous_seq = row[0]
                    if row[1] == 1:
                        latest_control = row
                        marker = (row[21], row[5], bool(row[20] & 2))
                        if not transitions or tuple(transitions[-1]['marker']) != marker:
                            transitions.append(dict(board_s=row[2] / 1e9, marker=marker, request_nm=list(row[6:12])))
                    if row[1] in (1, 3, 4, 5) and row[21] == 7:
                        bundles.setdefault(row[4], {})[row[1]] = row
            if args.end_board_s is not None and latest_control and latest_control[2]/1e9>args.end_board_s: break
    attempts = [group for group in bundles.values() if 5 in group]
    attempts.sort(key=lambda group: group[5][2])
    runs=[]
    for group in attempts:
        target=group[5]
        if not runs or target[14]<runs[-1][-1][5][14] or target[2]-runs[-1][-1][5][2]>10000000:
            runs.append([])
        runs[-1].append(group)

    def describe(group):
        target = group[5]
        result = dict(board_s=target[2] / 1e9, elapsed_ms=target[14], stage=target[22], flags=target[20],
                      running=bool(target[20] & 1), locked=bool(target[20] & 2), saturated_mask=(target[20] >> 8) & 15,
                      target_firmware_rad=list(target[6:10]), fault=target[5])
        if 1 in group:
            row = group[1]; result.update(request_nm=list(row[6:12]), control_flags=row[20], drive_permit=bool(row[20] & 32))
        if 3 in group:
            row = group[3]
            age = [row[14], row[15], *struct.unpack('<2I', struct.pack('<4h', *row[16:20]))]
            result.update(q_firmware_rad=list(row[6:10]), v_firmware_rad_s=list(row[10:14]), feedback_age_us=age)
            a, b = row[8] + np.pi, row[9]
            ax, ay, bx, by = .21 * np.cos(a), .21 * np.sin(a), .21 * np.cos(b), .21 * np.sin(b)
            dx, dy = bx - ax, by - ay; distance = np.hypot(dx, dy)
            height = np.sqrt(.25 ** 2 - distance ** 2 / 4)
            px, py = (ax + bx) / 2 - height * dy / distance, (ay + by) / 2 + height * dx / distance
            knee = -((np.arctan2(py - ay, px - ax) - a + np.pi) % (2 * np.pi) - np.pi + 1.6260029368)
            result.update(right_length_mm=float(np.hypot(px, py) * 1000), right_angle_deg=float(np.degrees(np.pi / 2 - np.arctan2(py, px))),
                          right_knee_model_rad=float(knee), age_over5ms=[i for i, value in enumerate(age) if value > 5000])
        if 4 in group: result['geometry_flags'] = group[4][20]
        return result

    locks = [i for i, group in enumerate(attempts) if group[5][20] & 2]
    selected = {0, max(0, len(attempts) - 1)}
    if locks: selected.update(range(max(0, locks[0] - 3), min(len(attempts), locks[0] + 3)))
    report = dict(stream_window_start_byte=start, stream_window_end_byte=used_end, stream_window_sha256=digest.hexdigest(),
                  strategy7_target_count=len(attempts), first_pose=describe(attempts[0]) if attempts else None,
                  last_pose=describe(attempts[-1]) if attempts else None,
                  first_lock=describe(attempts[locks[0]]) if locks else None,
                  around_first_lock=[describe(attempts[i]) for i in sorted(selected)] if attempts else [],
                  flags_histogram=dict(Counter(str(group[5][20]) for group in attempts)), transitions=transitions,
                  runs=[dict(start=describe(run[0]),end=describe(run[-1]),target_records=len(run),
                             reached_stage3=any(group[5][22]==3 for group in run),
                             any_locked=any(group[5][20]&2 for group in run)) for run in runs],
                  crc_rejected=decoder.rejected, sequence_gaps=gaps[:20], sequence_gap_count=len(gaps),
                  queue_drop_range=[min(dropped), max(dropped)] if dropped else None,
                  latest_control=dict(board_s=latest_control[2] / 1e9, strategy=latest_control[21], fault=latest_control[5], request_nm=list(latest_control[6:12])) if latest_control else None,
                  hardware_commands=False, new_physics_steps=0,
                  limitation='Lock reason is not transmitted explicitly; infer candidates only from paired state and actual source checks')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(args.output / 'paired-records.npz', **{f'kind{kind}': np.array([group[kind] for group in attempts if kind in group]) for kind in (1, 3, 4, 5)})
    print(json.dumps({key: report[key] for key in ('strategy7_target_count', 'first_pose', 'first_lock', 'last_pose', 'flags_histogram', 'transitions', 'sequence_gap_count')}, indent=2), flush=True)


def report_leg_test_trial():
    """Read recorded RC/leg-test inputs and outputs; no port or physics access."""

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_huananhu as mirror

    p = argparse.ArgumentParser(report_leg_test_trial.__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--decoded', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    meta, _, _ = mirror.load_session(a.session)
    report = json.loads((a.decoded / 'report.json').read_text())
    if report['stream_sha256'] != meta['stream_sha256']:
        raise ValueError('Decoded report does not belong to the input stream')
    parser = mirror.FrameParser(); rc = []
    for e in mirror.iter_session_events(a.session):
        if e['type'] == 'data':
            for frame in parser.feed(bytes.fromhex(e['data_hex'])):
                if int(frame[152]) == 6:
                    rc.append((mirror.read_u32(frame[8:10]) / 1000., float(frame[91])))
    rc = np.asarray(rc)
    geometry = []; control = []
    with (a.decoded / 'outputs.csv').open() as f:
        for row in csv.DictReader(f):
            if row['strategy'] != '6':
                continue
            if row['kind'] == 'leg_geometry' and int(row['leg_valid_flags']) & 8:
                geometry.append([int(row['begin_ns']) / 1e9] + [float(row[k]) for k in (
                    'left_leg_length_m', 'right_leg_length_m',
                    'left_leg_test_target_m', 'right_leg_test_target_m')])
            elif row['kind'] == 'control':
                control.append([int(row['begin_ns']) / 1e9] + [float(row[f'request_{i}_firmware_nm']) for i in range(6)])
    geometry = np.asarray(geometry); control = np.asarray(control)
    if len(rc) < 2 or len(geometry) < 2 or len(control) < 2:
        raise ValueError('Insufficient active test records')
    moving = np.flatnonzero(np.abs(rc[:, 1]) > 1e-6)
    if not len(moving):
        raise ValueError('No nonzero dial input')
    origin = rc[moving[0], 0]
    active = rc[moving[-1], 0] - origin
    # Sampled RC snapshots provide an approximate integral, not exact1kHz command reconstruction.
    integral = float(np.sum(np.minimum(rc[:-1, 1], 0) * np.diff(rc[:, 0])))
    final_error = (geometry[-1, 1:3] - geometry[-1, 3:5]).tolist()
    result = dict(input_stream_sha256=meta['stream_sha256'],
        whole_stream_complete=report['complete_observed_span'],
        crc_errors=report['crc_or_schema_rejections'],
        queue_drop_increase=report['queue_drop_increase'],
        sequence_gap_count=len(report['event_sequence_gaps']),
        rc_nonzero_span_s=float(active), rc_peak_speed_m_s=float(np.max(np.abs(rc[:, 1]))),
        sampled_negative_rc_integral_m=integral,
        initial_targets_m=geometry[0, 3:5].tolist(), final_targets_m=geometry[-1, 3:5].tolist(),
        target_change_m=(geometry[-1, 3:5] - geometry[0, 3:5]).tolist(),
        final_lengths_m=geometry[-1, 1:3].tolist(), final_error_m=final_error,
        max_abs_requested_torque_Nm=np.max(np.abs(control[:, 1:]), axis=0).tolist(),
        post_dial_target_span_m=np.ptp(geometry[geometry[:, 0] > rc[moving[-1], 0] + .2, 3:5], axis=0).tolist(),
        scope='Recorded controller response; received motor values are not independent geometry or shaft-torque measurements; no causal fit or physics')
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(rc[:, 0] - origin, rc[:, 1] * 1000.)
    axes[0].set_ylabel('Dial target rate (mm/s)')
    for i, side in enumerate(('Left', 'Right')):
        axes[1].plot(geometry[:, 0] - origin, geometry[:, 1+i] * 1000., label=side + ' measured')
        axes[1].plot(geometry[:, 0] - origin, geometry[:, 3+i] * 1000., '--', label=side + ' target')
    axes[1].set_ylabel('Leg length (mm)'); axes[1].legend()
    for i in range(4):axes[2].plot(control[:, 0] - origin, control[:, 1+i], label='Motor ' + str(i))
    axes[2].set_ylabel('Requested torque (Nm)'); axes[2].legend(ncol=4)
    axes[2].set_xlabel('Board time from first nonzero dial sample (s)')
    for ax in axes:ax.set_xlim(-1., 10.); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(a.output / 'response.png', dpi=150); plt.close(fig)
    print(json.dumps(result, indent=2))


def report_leg_validation_trial():
    """Report actual validation inputs and locate the first leg-test lockout."""

    import numpy as np
    import mujoco

    from scripts.agent.real2sim import replay_leg_test_gpu as replay
    from scripts.agent.real2sim.validate_leg_response_gpu import motion_blocks

    parser=argparse.ArgumentParser(report_leg_validation_trial.__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--decoded',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--window-start-board-s',type=float,help='Explicit stationary start after preparation; excludes the initial recovery inputs')
    args=parser.parse_args()
    meta,_,_=replay.mirror.load_session(args.session)
    decode=json.loads((args.decoded/'report.json').read_text())
    assert decode['stream_sha256']==meta['stream_sha256']
    frames=[];reader=replay.mirror.FrameParser()
    for event in replay.mirror.iter_session_events(args.session):
        if event['type']=='data':frames.extend(f for f in reader.feed(bytes.fromhex(event['data_hex'])) if int(f[152])==6)
    frames=np.asarray(frames);ft=np.array([replay.mirror.read_u32(f[8:10])/1000 for f in frames])
    geometry=[];control=[];previous=None;first_lock=None;normal_start=None
    with (args.decoded/'outputs.csv').open() as file:
        for row in csv.DictReader(file):
            if row['strategy']!='6':continue
            time=int(row['begin_ns'])/1e9
            if row['kind']=='control':control.append([time,*[float(row[f'request_{i}_firmware_nm']) for i in range(6)]])
            if row['kind']!='leg_geometry':continue
            flags=int(row['leg_valid_flags'])
            current=dict(board_s=time,lengths_m=[float(row[f'{s}_leg_length_m']) for s in ('left','right')],
                         targets_m=[float(row[f'{s}_leg_test_target_m']) for s in ('left','right')] if flags&8 else None,
                         flags=flags,fault=int(row['fault']))
            if flags&15==15 and not flags&(16|32) and normal_start is None:normal_start=time
            if flags&16 and first_lock is None:first_lock=dict(current=current,previous=previous)
            geometry.append([time,*current['lengths_m'],*(current['targets_m'] or [np.nan,np.nan]),flags])
            previous=current
    geometry=np.asarray(geometry);control=np.asarray(control)
    after=normal_start+1 if args.window_start_board_s is None else args.window_start_board_s
    moved=np.flatnonzero((ft>after)&(np.abs(frames[:,91])>1e-6))
    if not len(moved):raise ValueError('No new normal-phase input')
    origin=ft[moved[0]];start=round(origin-.5,3) if args.window_start_board_s is None else args.window_start_board_s
    end=first_lock['current']['board_s']-.12 if first_lock else ft[-1]-.12
    duration=np.floor((end-start)*1000)/1000
    blocks,ratios=motion_blocks(frames,ft,start,end)
    selected=frames[(ft>=start)&(ft<=start+duration)]
    orientations=selected[:,22:26];gravity=[];rotation=np.empty(9)
    for quat in orientations:
        mujoco.mju_quat2Mat(rotation,quat/np.linalg.norm(quat))
        gravity.append(rotation.reshape(3,3)[2].copy())
    gravity=np.asarray(gravity)
    tilt=np.degrees(np.arccos(np.clip(gravity@gravity[0],-1,1)))
    gyro=np.linalg.norm(selected[:,26:29],axis=1)
    imu=dict(max_gravity_direction_change_deg=float(tilt.max()),
             rms_gravity_direction_change_deg=float(np.sqrt(np.mean(tilt**2))),
             peak_gyro_rad_s=float(gyro.max()),rms_gyro_rad_s=float(np.sqrt(np.mean(gyro**2))),
             max_received_age_ms=float(selected[:,144].max()),
             world_translation='not measured; fixed suspended base remains an assumption')
    result=dict(stream_sha256=meta['stream_sha256'],first_lock=first_lock,
                normal_phase_start_board_s=normal_start,first_new_dial_board_s=origin,
                normal_input_blocks=blocks,two_speed_ratios=ratios,
                imu_motion=imu,
                requested_protocol_completed=bool(min(ratios)>=1.5 and first_lock is None),
                whole_stream_complete=decode['complete_observed_span'],
                scope='Actual recording and lockout report only; not GPU acceptance or parameter fitting',
                partial_replay_window=dict(start_board_s=start,duration_s=float(duration),
                                           limitation='ends before lockout; does not satisfy complete independent protocol'))
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
    axes[0].plot(ft-origin,frames[:,91]*1000);axes[0].set_ylabel('Actual dial rate (mm/s)')
    for side,name in enumerate(('Left','Right')):
        axes[1].plot(geometry[:,0]-origin,geometry[:,1+side]*1000,label=name+' measured')
        axes[1].plot(geometry[:,0]-origin,geometry[:,3+side]*1000,'--',label=name+' target')
    axes[1].axhline(330,color='red',linestyle=':',label='Existing protection')
    axes[1].set_ylabel('Length (mm)');axes[1].legend(ncol=2)
    for i,name in enumerate(replay.mirror.MOTORS[:4]):axes[2].plot(control[:,0]-origin,control[:,1+i],label=name)
    axes[2].set_ylabel('Requested torque (Nm)');axes[2].legend(ncol=4)
    for ax in axes:
        ax.set_xlim(-1,end-origin+2);ax.grid(alpha=.3)
        if first_lock:ax.axvline(first_lock['current']['board_s']-origin,color='red',linestyle=':')
    axes[-1].set_xlabel('Time from new normal-phase input (s)')
    fig.tight_layout();fig.savefig(args.output/'recorded-inputs.png',dpi=150);plt.close(fig)
    print(json.dumps(result,indent=2))


def report_small_high_validation():
    """Report fresh small/high free replay without refitting the frozen local-load model."""

    import numpy as np
    from scipy.spatial.transform import Rotation


    def load_npz(path):
        with np.load(path) as source:
            return {key: source[key] for key in source.files}


    def main():
        parser = argparse.ArgumentParser(report_small_high_validation.__doc__)
        parser.add_argument('--run', type=Path, required=True)
        parser.add_argument('--paired', type=Path, required=True)
        parser.add_argument('--frozen-fit', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        report = json.loads((args.run / 'report.json').read_text())
        quality = json.loads((args.paired / 'report.json').read_text())
        frozen = json.loads((args.frozen_fit / 'gpu-replay/report.json').read_text())
        params = json.loads((args.frozen_fit / 'parameters.json').read_text())
        expected_hash = hashlib.sha256((args.frozen_fit / 'parameters.json').read_bytes()).hexdigest()
        if report['effective_load_parameters_sha256'] != expected_hash or frozen['effective_load_parameters_sha256'] != expected_hash:
            raise ValueError('Parameters changed or wrong candidate selected')
        if not quality['complete_independent_sequence'] or quality['profile'] != 'small-high-v1':
            raise ValueError('Need complete fresh independent small/high data')
        saved = load_npz(args.run / 'replay.npz')
        paired = load_npz(args.paired / 'paired-inputs.npz')
        if hashlib.sha256((args.paired / 'paired-inputs.npz').read_bytes()).hexdigest() != report['paired_npz_sha256']:
            raise ValueError('Paired data changed')
        old_range = load_npz(args.frozen_fit / 'inverse.npz')['q']
        fixture = load_npz(args.run / 'fixture.npz')
        times = saved['time_s']
        active = (times >= 5) & (times < 25)
        hold = (times >= 2) & (times < 4)
        frequency = 2 + (times - 5) * 3 / 20
        chirp_time = times - 5
        ramp = np.clip(np.minimum(chirp_time, 20 - chirp_time) / 2, 0, 1)
        envelope = ramp ** 3 * (10 - 15 * ramp + 6 * ramp ** 2)
        phase = 2 * np.pi * (2 * chirp_time + 3 * chirp_time ** 2 / 40)
        error = np.degrees(saved['simulated'] - saved['real'])
        q0 = saved['real'][0]
        qref = np.asarray(params['reference_q_model_rad'])
        fit_range = np.stack((old_range.min(0), old_range.max(0)))
        rows = []
        for world, label in enumerate(('LF', 'LR', 'RF', 'RR')):
            segment = report['segments'][world]
            ix = np.flatnonzero((paired['stage'] == 2) & (paired['axis'] == world))
            if len(ix) != 15000 or segment['axis'] != world or segment['stage'] != 2:
                raise ValueError('Wrong independently captured segment')
            begin, end = paired['board_ns'][ix[[0, -1]]] / 1e9
            mask = (fixture['board_s'] >= begin) & (fixture['board_s'] <= end)
            orientation = fixture['quaternion_wxyz'][mask].astype(float)
            orientation /= np.linalg.norm(orientation, axis=1, keepdims=True)
            g = Rotation.from_quat(orientation[:, [1, 2, 3, 0]]).inv().apply([0., 0., -1.])
            span = np.degrees(np.arccos(np.clip(g @ g[0], -1., 1.)))
            bins = []
            for low, high in ((2, 3), (3, 4), (4, 5)):
                selected = active & (frequency >= low) & (frequency < high)
                # 常量和慢漂移只用于提取基频振幅；不改变原始角误差或仿真状态。
                design = np.column_stack((np.ones(selected.sum()), times[selected] - times[selected].mean(),
                                          envelope[selected] * np.sin(phase[selected]), envelope[selected] * np.cos(phase[selected])))
                measured, simulated = [np.linalg.lstsq(design, saved[key][selected, world, world], rcond=None)[0]
                                       for key in ('real', 'simulated')]
                measured_amplitude = float(np.hypot(*measured[2:]))
                simulated_amplitude = float(np.hypot(*simulated[2:]))
                phase_error = float(np.degrees(np.arctan2(simulated[3], simulated[2]) - np.arctan2(measured[3], measured[2])))
                phase_error = (phase_error + 180) % 360 - 180
                bins.append(dict(frequency_hz=[low, high], samples=int(selected.sum()),
                                 rmse_deg=np.sqrt(np.mean(error[selected, world] ** 2, axis=0)).tolist(),
                                 actual_fundamental_amplitude_deg=float(np.degrees(measured_amplitude)),
                                 simulated_fundamental_amplitude_deg=float(np.degrees(simulated_amplitude)),
                                 simulated_over_actual_amplitude=simulated_amplitude / measured_amplitude,
                                 simulated_minus_actual_phase_deg=phase_error))
            rows.append(dict(joint=label, full30s_rmse_deg=float(np.sqrt(np.mean(error[:, world, world] ** 2))),
                             moving20s_rmse_deg=float(np.sqrt(np.mean(error[active, world, world] ** 2))),
                             max_abs_error_deg=float(abs(error[:, world, world]).max()),
                             hold_bias_deg=np.median(error[hold, world], axis=0).tolist(),
                             coupled_joint_full_rmse_deg=np.sqrt(np.mean(error[:, world] ** 2, axis=0)).tolist(),
                             actual_peak_to_peak_deg=float(np.degrees(np.ptp(saved['real'][active, world, world]))),
                             initial_q_minus_reference_deg=np.degrees(q0[world] - qref).tolist(),
                             initial_outside_observed_lowfreq_range_deg=np.degrees(np.maximum(np.maximum(fit_range[0] - q0[world], q0[world] - fit_range[1]), 0.)).tolist(),
                             gravity_direction_span_deg=float(span.max()),
                             gyro_peak_rad_s=np.max(abs(fixture['gyro_rad_s'][mask]), axis=0).tolist(),
                             max_mirror_gap_s=float(np.diff(fixture['board_s'][mask]).max()), frequency_bins=bins))
        summary = dict(scope='Fresh independent small/high record; original local-load parameters frozen, no optimization',
                       parameter_sha256=expected_hash, original_fitted_parameters_unchanged=True,
                       data_quality_passed=True, model_guard_stop_s=report['first_model_guard_stop_s'],
                       joints=rows, balanced_full_rmse_deg=float(np.sqrt(np.mean([r['full30s_rmse_deg'] ** 2 for r in rows]))),
                       balanced_moving_rmse_deg=float(np.sqrt(np.mean([r['moving20s_rmse_deg'] ** 2 for r in rows]))),
                       actual_peak_speed_rad_s=np.max(abs(paired['v_firmware']), axis=0).tolist(),
                       peak_request_nm=np.max(abs(paired['request_firmware']), axis=0).tolist(),
                       new_gpu_environment_steps=0, policy_training_updates=0,
                       limitations=['Right-leg start differs from fitted posture; pose and frequency effects must be separated',
                                    'Base translation unmeasured; fixed-base replay is conditional on fixture stability',
                                    'No automatic claim of global fit or all-posture acceptance'])
        (args.output / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        for world, row in enumerate(rows):
            ax = axes[world]
            ax.plot(times, np.degrees(saved['real'][:, world, world]), color='black', label='Real')
            ax.plot(times, np.degrees(saved['simulated'][:, world, world]), color='tab:blue', label='Frozen local-load model')
            ax.axvspan(5, 25, color='gray', alpha=.04)
            ax.set_ylabel(row['joint'] + ' (deg)')
            ax.set_title('Full/moving RMSE %.3f / %.3f deg; base gravity span %.2f deg' %
                         (row['full30s_rmse_deg'], row['moving20s_rmse_deg'], row['gravity_direction_span_deg']), fontsize=10)
            ax.grid(alpha=.2)
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel('Segment time (s)')
        fig.suptitle('New +/-0.05rad, 2 to5Hz: independent validation, no refitting or angle shifting')
        fig.tight_layout()
        fig.savefig(args.output / 'comparison.png', dpi=140)
        plt.close(fig)
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for row in rows:
            axes[0].plot([2.5, 3.5, 4.5], [b['simulated_over_actual_amplitude'] for b in row['frequency_bins']], 'o-', label=row['joint'])
            axes[1].plot([2.5, 3.5, 4.5], [b['simulated_minus_actual_phase_deg'] for b in row['frequency_bins']], 'o-', label=row['joint'])
        axes[0].axhline(1, color='black', ls='--')
        axes[1].axhline(0, color='black', ls='--')
        axes[0].set_ylabel('Simulated / real oscillation amplitude')
        axes[1].set_ylabel('Simulated - real phase (deg)')
        axes[1].set_xlabel('Command frequency band center (Hz)')
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(ncol=4, fontsize=8)
        fig.suptitle('Frequency-band fundamental estimates; offsets removed only for this diagnostic')
        fig.tight_layout()
        fig.savefig(args.output / 'amplitude-and-phase.png', dpi=145)
        print(json.dumps(summary, indent=2))

    main()
