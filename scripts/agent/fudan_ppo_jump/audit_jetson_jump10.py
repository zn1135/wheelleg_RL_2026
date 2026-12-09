"""Verify a Jetson handover, decode all sessions, and replay landing switches."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

from .decode_real_jump_bin import NET_COLUMNS, ROOT

WIRE = ROOT / 'deployment/H7_RL/tools/jetson/export_pd.py'
NET = struct.Struct('<4IQ158f')


def read_csv(path):
    with path.open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def col(data, prefix, indices):
    return np.column_stack([data[f'{prefix}{i}'] for i in indices])


def nearest(times, point):
    return int(np.argmin(abs(times - point)))


def groups(mask):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if indices.size else []


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.item()) + '\n')


def load_fields():
    import importlib.util
    spec = importlib.util.spec_from_file_location('h7_export_pd', WIRE)
    fields = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fields)
    return fields


def decode(bin_path, fields):
    blob = bin_path.read_bytes()
    rx = bytearray()
    tx = bytearray()
    events, net, counts, sizes = [], [], Counter(), Counter()
    offset = 0
    while offset + fields.LOG_HEADER.size <= len(blob):
        kind, size, host = fields.LOG_HEADER.unpack_from(blob, offset)
        start = offset + fields.LOG_HEADER.size
        if start + size > len(blob):
            break
        data = blob[start:start + size]
        offset = start + size
        counts[kind] += 1
        sizes[(kind, size)] += 1
        if kind == 1:
            rx.extend(data)
        elif kind == 2:
            tx.extend(data)
        elif kind == 4:
            events.append(dict(host_us=host, text=data.decode('utf-8', 'replace')))
        elif kind == 15:
            net.append((host, *NET.unpack(data)))

    def frames(stream):
        idx, skips, errors = 0, 0, 0
        frames_by_kind = Counter()
        pd, feedback, notes, inputs = [], [], [], []
        while idx + 36 <= len(stream):
            marker = stream.find(b'JRL2', idx)
            if marker < 0:
                break
            skips += marker - idx
            idx = marker
            if idx + 36 > len(stream):
                break
            _, version, kind, size, session, reset, seq, board = fields.FRAME_HEADER.unpack_from(stream, idx)
            end = idx + fields.FRAME_HEADER.size + size + 4
            if version != 2 or size > 348:
                errors += 1
                idx += 1
                continue
            if end > len(stream):
                break
            if zlib.crc32(stream[idx:end-4]) != struct.unpack_from('<I', stream, end-4)[0]:
                errors += 1
                idx += 1
                continue
            payload = stream[idx+32:end-4]
            frames_by_kind[(kind, size)] += 1
            if kind == 5 and size == fields.PAYLOAD.size:
                pd.append((board, *fields.PAYLOAD.unpack(payload)))
            elif kind == 14 and size == fields.STAIR_PAYLOAD.size:
                feedback.append((board, *fields.STAIR_PAYLOAD.unpack(payload)))
            elif kind in (6, 7):
                inputs.append((board, kind, size, seq, session, reset, bytes(payload)))
            elif kind in (1, 4, 8, 9, 10, 11, 12, 16):
                notes.append(dict(board_us=board, kind=kind, size=size, sequence=seq,
                                  session=session, reset=reset, payload_prefix=payload[:40].hex()))
            idx = end
        stats = dict(counts={f'{k}:{s}': v for (k, s), v in frames_by_kind.items()},
                     skipped_bytes=skips, errors=errors, trailing_bytes=len(stream)-idx)
        return pd, feedback, notes, inputs, stats

    pd, feedback, notes, inputs, rx_stats = frames(rx)
    _, _, tx_notes, _, tx_stats = frames(tx)
    pnames = ('board_us flags fault drops obs_seq obs_ms'.split()
              + [f'obs_{i}' for i in range(25)]
              + [f'{p}_{i}' for p in ('target', 'current', 'velocity', 'pd_Nm', 'request_Nm') for i in range(6)])
    snames = ('board_us flags drops fault stair_phase event condition'.split()
              + [f'{p}_{i}' for p, n in (('quat', 4), ('euler_rad', 3), ('gyro_rad_s', 3),
                 ('acc_g', 3), ('hip_pos_rad', 4), ('hip_vel_rad_s', 4), ('hip_feedback_Nm', 4),
                 ('wheel_vel_rad_s', 2), ('request_Nm', 6), ('left_leg', 4), ('right_leg', 4)) for i in range(n)]
              + 'hip_to_wheel_m cmd_vx_m_s cmd_yaw_rad_s cmd_leg_m'.split())
    nnames = ['host_us', 'sequence', 'phase', 'model', 'flags', 'board_us',
              *NET_COLUMNS[6:-2], 'support_N', 'mean_leg_m']

    def columns(names, rows):
        values = np.asarray(rows, dtype=float).reshape(-1, len(names))
        return dict(zip(names, values.T))

    audit = dict(records=dict(counts), record_sizes={f'{k}:{s}': v for (k, s), v in sizes.items()},
                 outer_trailing_bytes=len(blob)-offset, rx=rx_stats, tx=tx_stats, events=events)
    sensor_data = columns(snames, feedback)
    sensor_data['stair_result'] = sensor_data['event'].astype(int) & 255
    return columns(nnames, net), columns(pnames, pd), sensor_data, notes, inputs, tx_notes, audit


def csv_equal(csv_data, raw, start):
    shared = csv_data.keys() & raw.keys() - {'rel_s'}
    time = raw['board_us']
    ix = np.searchsorted(time, csv_data['board_us'])
    if (ix >= len(time)).any() or not np.array_equal(time[ix], csv_data['board_us']):
        raise ValueError('CSV board timestamps do not match raw capture')
    failures = sorted(key for key in shared if not np.array_equal(
        csv_data[key], raw[key][ix], equal_nan=True))
    unmatched = sorted(csv_data.keys() - shared - {'rel_s'})
    rel_error = abs(csv_data['rel_s']-(csv_data['board_us']-start)/1e6).max()
    return dict(rows=len(ix), shared_columns=len(shared), remaining_columns=unmatched,
                max_relative_time_error_us=rel_error*1e6, differing_columns=failures)


def verify(handover):
    verified = {}
    for line in (handover / 'SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split(None, 1)
        name = name.removeprefix('*')
        actual = hashlib.sha256((handover / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f'SHA256 mismatch: {name}')
        verified[name] = actual
    present = {str(p.relative_to(handover)) for p in handover.rglob('*') if p.is_file()}
    if present - verified.keys() != {'SHA256SUMS.txt'}:
        raise ValueError('Files outside manifest')
    return verified


def sessions(handover):
    mapping = json.loads((handover / '03_溯源与校验/试次与原始日志映射.json').read_text())
    fields = load_fields()
    return mapping, {item['id']: decode(handover / item['file'], fields) for item in mapping['sources']}


def inspect(handover):
    mapping, decoded = sessions(handover)
    for name, (n, c, s, notes, inputs, tx, audit) in decoded.items():
        print(name, {k:v for k,v in audit.items() if k != 'events'})
        print('events', audit['events'][:30], 'total:', len(audit['events']))
        if len(n['board_us']):
            for ix in groups(np.isin(n['phase'], (2, 3, 4, 5))):
                a, b = ix[[0, -1]]
                start = n['board_us'][a]
                cutoff = n['board_us'][b]
                win = (c['board_us'] >= start) & (c['board_us'] <= cutoff + 60000)
                print('jump', int(start), int(cutoff), n['phase'][a], n['phase'][b],
                      'next', [(k, n[k][b+1:b+4].tolist()) for k in ('board_us','phase','flags')],
                      'faults', np.unique(c['fault'][win]).tolist(), 'last host', n['host_us'][b])
        print('notes', [x for x in notes if x['kind']==12 or x['board_us']==0][:30])
        if inputs:
            print('inputs example', [(*r[:-1], r[-1][:24].hex()) for r in inputs[:3]])
        print('tx notes head/tail', tx[:1], tx[-1:])


# Manual telemetry annotation at 200 Hz: pre-impact wheel braking, acceleration
# transient, and subsequent wheel or leg response. These are uncertainty intervals.
CONTACT_MS = {
    '01': (678, 688), '02': (633, 643), '03': (592, 602), '04': (592, 602),
    '05': (570, 580), '06': (625, 645), '07': (575, 590), '08': (620, 630),
    '09': (612, 622), '10': (667, 689), 'R01-X01': (568, 583),
}
LOAD_MS = {'01': 690, '02': 650, '03': 600, '04': 630, '05': 580, '06': 690,
           '07': 630, '08': 630, '09': 620, '10': 680, 'R01-X01': 570}
METHODS = {
    'old_50ms_reset': (0, 35., 1, 50, False),
    'patch_1x35_lock': (0, 35., 1, 0, True),
    'lock_50ms': (0, 35., 1, 50, True),
    'flight120_2x35': (120, 35., 2, 0, True),
    'flight100_3x45': (100, 45., 3, 0, True),
    'flight80_2x40': (80, 40., 2, 0, True),
    'lock_4x35': (0, 35., 4, 0, True),
    'lock_4x35_guard_only': (100, 35., 4, 0, True),
    'lock_4x35_hardened': (100, 35., 4, 30, True),
    'lock_3x55': (0, 55., 3, 0, True),
}


def replay(board, flags, force, start, cutoff, spec, *, timeout_first=False, max_gap_us=None):
    min_flight, threshold, count, duration, latch = spec
    airborne = pending = landed = None
    phase, streak = 2, 0
    confirmed, resets, trace = [], [], []
    terminal = handoff = fault = None
    last = None
    for now, flag, support in zip(board, flags, force):
        if now < start:
            continue
        if cutoff is not None and now >= cutoff:
            terminal = 'external_rl_exit'
            break
        t = round((now-start)/1000, 3)
        if max_gap_us is not None and last is not None and now-last > max_gap_us and phase == 3:
            pending, streak = None, 0
        last = now
        flag = int(flag)
        if not flag & 1:
            terminal = 'external_rl_exit'
            break
        valid = bool(flag & 4) and np.isfinite(support)
        if timeout_first and (not valid or now-start >= 1_400_000):
            fault, terminal = t, 'invalid_feedback' if not valid else 'timeout'
            break
        if phase == 2:
            if valid and support < 35:
                pending = now if pending is None else pending
                if now-pending >= 30_000:
                    airborne, phase, pending = now, 3, None
            else:
                pending = None
        elif phase == 3:
            if valid and support > threshold and now-airborne >= min_flight*1000:
                pending = now if pending is None else pending
                streak += 1
                if streak >= count and now-pending >= duration*1000:
                    confirmed.append(t)
                    landed, phase = now, 4
            else:
                pending, streak = None, 0
        elif phase == 4:
            if not valid:
                if latch:
                    fault, terminal = t, 'invalid_feedback'
                    break
                phase, pending, streak = 3, None, 0
                resets.append(t)
            elif not latch and support <= 35:
                phase, pending, streak = 3, None, 0
                resets.append(t)
            elif now-landed >= 80_000:
                phase = 1
                handoff, terminal = t, 'walk'
        if phase >= 2 and (not valid or now-start >= 1_400_000):
            fault, terminal = t, 'invalid_feedback' if not valid else 'timeout'
        trace.append((t, phase))
        if terminal:
            break
    if terminal is None and cutoff is not None:
        terminal = 'external_rl_exit'
    return dict(flight_ms=None if airborne is None else round((airborne-start)/1000, 3),
                landing_lock_ms=confirmed, resets_ms=resets, handoff_ms=handoff, fault_ms=fault,
                terminal=terminal or 'capture_ended', phase_trace=trace)


def wire_ticks(inputs, net):
    # 316 B = contract + 75 float inputs + flags/support/mean length in each half.
    pairs = {}
    for board, kind, size, seq, session, reset, payload in inputs:
        if size == 316:
            pairs.setdefault((board, seq, session, reset), {})[kind] = payload[-12:]
    result = []
    for (board, _, _, _), tails in pairs.items():
        if tails.get(6) is None or tails.get(7) is None or tails[6] != tails[7]:
            continue
        result.append((board, *struct.unpack('<Iff', tails[6])))
    raw = np.array(result)
    for i, board in enumerate(net['board_us']):
        j = np.searchsorted(raw[:, 0], board)
        if j >= len(raw) or not np.array_equal(raw[j], [board, net['flags'][i],
                                   net['support_N'][i], net['mean_leg_m'][i]], equal_nan=True):
            raise ValueError(f'Wire support telemetry differs from kind15 at {board}')
    return raw


def episode_metrics(ident, n, c, s, start, end, walk, states):
    t, ct, st = ((d['board_us']-start)/1000 for d in (n, c, s))
    force, flag = n['support_N'], n['flags'].astype(int)
    left, right = CONTACT_MS[ident]
    mid = (left+right)/2
    support_low = (flag & 4 != 0) & np.isfinite(force) & (force < 35.)
    flight = states['old_50ms_reset']['flight_ms']
    onset = next((t[g[0]] for g in groups(support_low & (t >= 0))
                  if t[g[0]] <= flight <= t[g[-1]]), None)
    air = (st >= onset) & (st < left)
    load = (st >= mid) & (st < mid+180)
    armed = (st >= walk) & (st <= walk+500) if walk is not None else np.zeros(len(st), bool)
    # Canonical X roll / Y pitch from the measured quaternion. The exporter
    # labels its first two Euler slots in the opposite order.
    ro, pi, _ = Rotation.from_quat(col(s,'quat_',(1,2,3,0))).as_euler('xyz',degrees=True).T
    lens = col(s, 'left_leg_', [0, 2])
    rens = col(s, 'right_leg_', [0, 2])
    lengths = np.column_stack([lens[:, 0], rens[:, 0]])
    wheels = col(s, 'wheel_vel_rad_s_', (0, 1))
    hips = col(s, 'hip_feedback_Nm_', range(4))
    request = col(c, 'request_Nm_', range(4))
    pd = col(c, 'pd_Nm_', range(4))
    jaw = (t >= 0) & (t <= end) & (n['model'] == 5200)
    valid_force = (flag & 4 != 0) & np.isfinite(force)
    def capture(i):
        return dict(time_ms=round(st[i], 3), pitch_deg=pi[i], roll_deg=ro[i],
                    gyro_y_rad_s=s['gyro_rad_s_1'][i], wheel_rad_s=wheels[i].tolist(),
                    leg_m=lengths[i].tolist(), left_right_gap_m=abs(np.diff(lengths[i])[0]),
                    dleg_m_s=[lens[i, 1], rens[i, 1]], acc_g_2=s['acc_g_2'][i],
                    hip_feedback_Nm=hips[i].tolist())
    spikes = []
    for group in groups((t > flight) & (t < LOAD_MS[ident]) & valid_force & (force > 35)):
        samples = []
        for j in group:
            i = nearest(st, t[j])
            samples.append(dict(capture(i), policy_ms=round(t[j], 3),
                                support_N=force[j], flags=int(flag[j]),
                                category='before_contact_window' if t[j] < left else
                                'within_contact_window' if t[j] <= right else 'after_first_possible_contact'))
        spikes.append(dict(first_ms=round(t[group[0]], 3), count=len(group),
                           max_force_N=force[group].max(), samples=samples))
    rebounds = [round(t[g[0]], 3) for g in groups((t > right) & (t < end) & valid_force & (force <= 35))
                if len(g) >= 2 and g[-1]+1 < len(t) and t[g[-1]+1] <= end and force[g[-1]+1] > 35]
    phase_changes = np.flatnonzero(np.diff(n['phase'], prepend=-1) != 0)
    move = n['obs_6'][jaw]/3
    # Feedback rail encoding quantizes just below 40. Count both exact and near-rail.
    end_window = (st >= 0) & (st <= end)
    if armed.any():
        peak_p, peak_r = pi[armed], ro[armed]
        p500 = dict(pitch_abs_deg=abs(peak_p).max(), pitch_signed_deg=peak_p[np.argmax(abs(peak_p))],
                    roll_abs_deg=abs(peak_r).max(), roll_signed_deg=peak_r[np.argmax(abs(peak_r))],
                    pitch_peak_ms_after_walk=round(st[armed][np.argmax(abs(peak_p))]-walk, 3),
                    sample_span_ms=float(st[armed][-1]-walk))
    else:
        p500 = None
    return dict(id=ident, takeoff_ms=0., inferred_unload_onset_ms=onset,
        flight_debounce_ms=flight, first_contact_bracket_ms=[left,right],
        contact_reference_ms=mid, sustained_load_reference_ms=LOAD_MS[ident],
        end_ms=end, real_walk_ms=walk, real_phase_changes=[
            dict(t_ms=round(t[i],3), phase=int(n['phase'][i]), flags=int(flag[i]))
            for i in phase_changes if 0<=t[i]<=end],
        forward_cmd_initial_m_s=float(move[0]), forward_cmd_abs_max_m_s=abs(move).max(),
        forward_cmd_median_m_s=float(np.median(move)), forward_cmd_mean_m_s=float(np.mean(move)),
        support_spikes_before_load=spikes,
        rebound_proxy_count=len(rebounds), rebound_proxy_ms=rebounds,
        wheel_air_min_rad_s=wheels[air].min(axis=0).tolist(), wheel_air_max_rad_s=wheels[air].max(axis=0).tolist(),
        touchdown=capture(nearest(st,mid)), minimum_leg_first_180ms_m=lengths[load].min(axis=0).tolist(),
        maximum_leg_gap_first_180ms_m=abs(np.diff(lengths[load],axis=1)).max(),
        peak_leg_gap_air_m=abs(np.diff(lengths[air],axis=1)).max(),
        hip_saturation=dict(pd_40_ticks=(abs(pd[(ct>=0)&(ct<=end)])>=39.999).sum(axis=0).tolist(),
                            request_40_ticks=(abs(request[(ct>=0)&(ct<=end)])>=39.999).sum(axis=0).tolist(),
                            feedback_40_ticks=(abs(hips[end_window])>=39.999).sum(axis=0).tolist(),
                            feedback_near_40_ticks=(abs(hips[end_window])>=39.95).sum(axis=0).tolist()),
        transition_state=capture(nearest(st, end if walk is None else walk)),
        post_walk_500ms=p500, nonwheel_contact_ms=None)


def replay_row(ident, source, mode, result):
    lo, hi = CONTACT_MS[ident]
    landing = result['landing_lock_ms']
    handoff = result['handoff_ms']
    midpoint = (lo+hi)/2
    return dict(trial=ident, input=source, scheme=mode, terminal=result['terminal'],
                flight_ms=result['flight_ms'], first_lock_ms=landing[0] if landing else None,
                all_locks_ms=landing, lock_before_first_contact_window=sum(t < lo for t in landing),
                lock_in_first_contact_window=sum(lo <= t <= hi for t in landing),
                lock_before_sustained_load=sum(t < LOAD_MS[ident]-.01 for t in landing),
                lock_delay_ms=round(landing[0]-midpoint, 3) if landing else None,
                handoff_ms=handoff, handoff_delay_ms=round(handoff-midpoint,3) if handoff is not None else None,
                handoff_before_contact=handoff is not None and handoff < lo,
                reset_count=len(result['resets_ms']), reset_times_ms=result['resets_ms'], fault_ms=result['fault_ms'])


def replay_table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k:json.dumps(v,default=lambda x:x.item()) if isinstance(v,list) else v
                          for k,v in row.items()} for row in rows)


def timing_09(decoded, start):
    n, c, s, notes, inputs, tx, audit = decoded['R03']
    n2, c2, s2, notes2, inputs2, tx2, audit2 = decoded['R04']
    last = int(n['board_us'][-1])
    exit_i = np.flatnonzero((c['board_us'] > last) & ((c['flags'].astype(int) & 1) == 0))[0]
    exit_us = int(c['board_us'][exit_i])
    def rows(data, selection, fields):
        return [{f: float(data[f][i]) for f in fields} for i in np.flatnonzero(selection)]
    flags, force, ell = struct.unpack('<Iff', inputs[-1][-1][-12:])
    final_window = (s['board_us'] >= start) & (s['board_us'] <= exit_us)
    events = [e for e in audit['events'] if e['host_us'] >= int(n['host_us'][np.searchsorted(n['board_us'],start)])-500]
    return dict(exit_us=exit_us, exit_ms=(exit_us-start)/1000, last_jump_input_us=last,
        last_jump_host_us=int(n['host_us'][-1]), last_jump_flags=flags, last_jump_support_N=force,
        last_input_reset=inputs[-1][5], latest_landing_us=int(n['board_us'][np.flatnonzero((n['phase']==4)&(np.diff(n['phase'],prepend=-1)!=0))[-1]]),
        control_before_after=rows(c, abs(c['board_us']-exit_us)<=26000, ('board_us','flags','fault','obs_seq','obs_ms')),
        sensor_cmd_before_after=rows(s, abs(s['board_us']-exit_us)<=26000,
                                      ('board_us','flags','fault','condition','cmd_vx_m_s','cmd_yaw_rad_s','cmd_leg_m')),
        sensor_fault_codes=np.unique(s['fault'][final_window]).astype(int).tolist(),
        kind4=events, kind12=[x for x in notes if x['kind']==12],
        next_session=dict(R04_first_feedback_us=int(s2['board_us'][0]), R04_first_PD_us=int(c2['board_us'][0]),
                          R04_first_input_us=int(n2['board_us'][0]), R04_first_input_reset=inputs2[0][5],
                          R04_session=inputs2[0][4]),
        raw_receiver_channels_logged=False,
        evidence='H7 PD RL selection, engagement and action-ready bits fall before the kind=12 cold restart; fault=0. '
                 'Receiver switch positions are unrecorded, so the physical operator action cannot be established.')


def scan_specs(records):
    candidates = []
    for min_ms in (0, 80, 100, 120, 150, 180, 200):
        for threshold in (35., 40., 45., 50., 55., 60., 65.):
            for ticks in (2, 3, 4, 5):
                spec = (min_ms, threshold, ticks, 0, True)
                rows = [replay_row(ident,'bin','scan',replay(*args,spec,timeout_first=True))
                        for ident,args in records.items()]
                delays = [x['lock_delay_ms'] for x in rows if x['lock_delay_ms'] is not None]
                candidates.append(dict(min_flight_ms=min_ms, threshold_N=threshold, ticks=ticks,
                    false_before_bracket=sum(x['lock_before_first_contact_window'] for x in rows),
                    ambiguous_in_bracket=sum(x['lock_in_first_contact_window'] for x in rows),
                    false_walks=sum(x['handoff_before_contact'] for x in rows),
                    no_walk=sum(x['handoff_ms'] is None for x in rows),
                    median_lock_delay_ms=float(np.median(delays)), max_lock_delay_ms=max(delays),
                    negative_delay_ms=sum(min(0,d) for d in delays)))
    candidates.sort(key=lambda x: (x['false_before_bracket'], x['false_walks'], x['no_walk'],
        x['max_lock_delay_ms'], x['median_lock_delay_ms'], x['min_flight_ms'], x['ticks'], x['threshold_N']))
    return candidates


def plot_trials(path, profiles):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 3, figsize=(15, 10), constrained_layout=True)
    for ax, (ident, n, s, start, walk) in zip(axes.flat, profiles):
        ts = (s['board_us']-start)/1e3
        tn = (n['board_us']-start)/1e3
        ax.plot(tn,n['support_N'],color='#20506a',lw=1.2,label='Estimated support N')
        ax.axhline(35,color='#ae5e00',ls='--',lw=.8)
        ax.axvspan(*CONTACT_MS[ident],color='#da9a27',alpha=.25,label='First contact bracket')
        if walk is not None:
            ax.axvline(walk,color='#216338',lw=1,label='Observed WALK')
        ax2 = ax.twinx()
        ax2.plot(ts,s['left_leg_0']*100,color='#c45034',lw=.7,label='Left leg cm')
        ax2.plot(ts,s['right_leg_0']*100,color='#8e59aa',lw=.7,label='Right leg cm')
        ax2.set_ylim(8,40)
        ax.set_xlim(0,1450)
        ax.set_title(ident)
    ax = axes.flat[-1]
    ax.set_axis_off()
    ax.text(.08,.8,'Left axis: support (N)\nRight axis: leg length (cm)\nOrange band: estimated first contact\nGreen line: logged WALK\nX axis: ms since first 5200 inference',
            fontsize=11,va='top',transform=ax.transAxes)
    assert len(profiles) == 11 and all(panel.get_xlim() == (0.,1450.) for panel in fig.axes if panel is not ax)
    fig.savefig(path,dpi=155)
    plt.close(fig)


def run(handover, output):
    output.mkdir(exist_ok=True, parents=True)
    hashes = verify(handover)
    mapping, decoded = sessions(handover)
    by_start = {t['start_us']: t for t in mapping['trials']}
    inventory, results, comparisons, all_records, profiles, tick_table = [], [], [], {}, [], []
    exit_09 = timing_09(decoded, next(t['start_us'] for t in mapping['trials'] if t['id']=='09'))
    session_audits = {}
    def add_tick_rows(ident, source, args, methods):
        board, flags, force, start, _ = args
        samples = {round((t-start)/1000,3):(int(flag),value)
                   for t,flag,value in zip(board,flags,force)}
        for name,result in methods.items():
            for time_ms,phase in result['phase_trace']:
                flag,value = samples[time_ms]
                tick_table.append(dict(trial=ident,input=source,scheme=name,time_ms=time_ms,
                                       flags=flag,support_N=value,phase=phase))

    for source, (n, c, s, notes, inputs, tx, audit) in decoded.items():
        if audit['outer_trailing_bytes'] or audit['rx']['errors'] or audit['tx']['errors']:
            raise ValueError(f'Record corruption in {source}')
        raw = wire_ticks(inputs,n)
        starts = groups(np.isin(n['phase'], (2,3,4,5)))
        takeoff_events = [event for event in audit['events'] if event['text'].startswith('jump_phase=2 ')]
        if len(takeoff_events) != len(starts):
            raise ValueError(f'Kind4 and kind15 takeoff counts differ in {source}')
        session_audits[source] = dict(audit, file=next(f['file'] for f in mapping['sources'] if f['id']==source),
                                     matched_wire_input_pairs=len(raw), kind15_pairs_verified=len(n['phase']),
                                     takeoff_events=len(takeoff_events),
                                     restart_frames=[x for x in notes if x['kind']==12])
        for interval in starts:
            a, b = interval[[0,-1]]
            start = int(n['board_us'][a])
            item = by_start.get(start)
            ident = item['id'] if item else f'{source}-X01'
            walk = None
            if b+1 < len(n['phase']) and n['model'][b+1] == 6838:
                walk = round((n['board_us'][b+1]-start)/1000,3)
            cutoff = exit_09['exit_us'] if ident=='09' else None
            end = walk if walk is not None else (cutoff-start)/1000 if cutoff else (raw[-1,0]-start)/1000
            check = (raw[:,0] >= start) & (raw[:,0] <= start+1_450_000)
            args = (*raw[check][:, [0,1,2]].T, start, cutoff)
            all_records[ident] = args
            methods = {name: replay(*args,spec,timeout_first=name not in ('old_50ms_reset','patch_1x35_lock'),
                                    max_gap_us=15000 if name.startswith('lock_4x35') else None)
                       for name,spec in METHODS.items()}
            terminal = methods['old_50ms_reset']['terminal']
            old = methods['old_50ms_reset']
            if terminal=='timeout':
                end = old['fault_ms']
            logs = {str(k): int(v) for k,v in Counter(c['fault'][(c['board_us']>=start)&(c['board_us']<=start+end*1000)].astype(int)).items()}
            logged = {round((n['board_us'][i]-start)/1000,3): int(n['phase'][i]) for i in interval}
            mismatch = [[t,p,logged[t]] for t,p in old['phase_trace'] if t in logged and logged[t]!=p]
            inventory.append(dict(trial=ident, source=source, start_us=start, last_jump_us=int(n['board_us'][b]),
                                  end_ms=end, real_walk_ms=walk, original_outcome=terminal,
                                  fault_codes=logs, old_phase_mismatches=mismatch))
            comparisons.extend(replay_row(ident,source,name,res) for name,res in methods.items())
            add_tick_rows(ident,source,args,methods)
            if item:
                nc, cc, sc = (read_csv(handover/item['files'][name]['file']) for name in ('model','control','sensors'))
                if item['context_sources']:
                    n2,c2,s2,*_ = decoded[item['context_sources'][0]]
                    combined = [
                        {key: np.r_[first[key], second[key]] for key in first}
                        for first,second in ((n,n2),(c,c2),(s,s2))]
                else:
                    combined = (n,c,s)
                checks = {k: csv_equal(a,b,start) for k,a,b in zip(('model','control','feedback'),(nc,cc,sc),combined)}
                if any(v['differing_columns'] or v['remaining_columns'] or v['max_relative_time_error_us']>1.
                       for v in checks.values()):
                    raise ValueError(f'Raw/CSV mismatch {ident}: {checks}')
                csv_methods = {name: replay(nc['board_us'],nc['flags'],nc['support_N'],start,cutoff,
                                    spec,timeout_first=name not in ('old_50ms_reset','patch_1x35_lock'),
                                    max_gap_us=15000 if name.startswith('lock_4x35') else None)
                               for name,spec in METHODS.items()}
                comparisons.extend(replay_row(ident,'csv',name,res) for name,res in csv_methods.items())
                add_tick_rows(ident,'csv',(nc['board_us'],nc['flags'],nc['support_N'],start,cutoff),csv_methods)
                profile = episode_metrics(ident,nc,cc,sc,start,end,walk,csv_methods)
                profile['csv_binary_checks'] = checks
                profiles.append((ident,nc,sc,start,walk))
            else:
                profile = episode_metrics(ident,n,c,s,start,end,walk,methods)
                profiles.append((ident,n,s,start,walk))
            results.append(profile)
    scan = scan_specs(all_records)
    replay_table(output/'landing_replay.csv',comparisons)
    replay_table(output/'landing_replay_ticks.csv',tick_table)
    replay_table(output/'landing_parameter_scan.csv',scan)
    candidate_dir = output/'landing_switch_candidate'
    candidate_dir.mkdir(exist_ok=True)
    with (candidate_dir/'replay_fixture.tsv').open('w') as stream:
        for ident, args in all_records.items():
            board, flags, force, start, _ = args
            result = replay(*args,METHODS['lock_4x35_hardened'],timeout_first=True,max_gap_us=15000)
            phases = dict(result['phase_trace'])
            for now,flag,support in zip(board,flags,force):
                rel = round((now-start)/1000,3)
                if rel in phases:
                    stream.write(f'{ident}\t{int(now)}\t{int(flag)}\t{float(support):.9g}\t{phases[rel]}\n')
    plot_trials(output/'real_support_leg_overview.png',sorted(profiles,key=lambda x:x[0]))
    save_json(output/'analysis_summary.json',dict(manifest=hashes, session_audits=session_audits,
        inventory=inventory, trials=sorted(results,key=lambda x:x['id']), early_exit_09=exit_09,
        scheme_parameters=METHODS, landing_replay=comparisons, best_grid_entries=scan[:10]))
    print('Counts by session', Counter(x['source'] for x in inventory), flush=True)
    print('Top scanned configurations', scan[:5], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('handover', type=Path)
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    if args.output is None:
        verify(args.handover)
        inspect(args.handover)
    else:
        run(args.handover,args.output)
