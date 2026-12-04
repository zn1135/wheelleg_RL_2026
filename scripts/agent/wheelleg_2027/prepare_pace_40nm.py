"""Verify the 2026-11-29 6120 handoff and freeze PACE step-replay windows."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np

from scripts.agent.wheelleg_2027.closed_loop_hold import leg_terms


HIPS = ('lf', 'lr', 'rf', 'rr')
SIDES = ('left', 'right')
DURATION_MS = 1300
TAIL = b'\x00\x00\x80\x7f'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(raw):
    positions = []
    records = []
    cursor = 0
    while (end := raw.find(TAIL, cursor)) >= 0:
        cursor = end + 1
        if end < 160:
            continue
        frame = raw[end - 160:end]
        values = np.frombuffer(frame, dtype='<f4')
        if values[38] != 6120 or not np.isfinite(values).all():
            continue
        if zlib.crc32(frame[:144] + bytes(8) + frame[152:]) != (int(values[36]) | (int(values[37]) << 16)):
            continue
        positions.append(end - 160)
        records.append(frame)
        cursor = end + 4
    return np.frombuffer(b''.join(records), dtype='<f4').reshape(-1, 40), len(raw) - 164 * len(positions)


def controller_audit(frame, derived):
    phase = frame[:, 31].astype(int)
    sequence = frame[:, 3].astype(int)
    flags = frame[:, 25].astype(int)
    active = ((frame[:, 24] == 5) & (frame[:, 32] == 0) & ((flags & 15) == 15)
              & (frame[:, 20:24] >= 0).all(1) & (frame[:, 20:24] <= 5000).all(1)
              & np.isin(phase, (3, 5, 7, 8)))
    consecutive = (np.diff(sequence, prepend=-1) % (1 << 24) == 1)
    mask = (active & np.roll(active, 1) & np.roll(active, 2) & consecutive & np.roll(consecutive, 1))
    mask[:2] = False
    angles = frame[:, 4:20:4].reshape(-1, 2, 2)
    velocity = frame[:, 5:20:4].reshape(-1, 2, 2)
    fields = {name + '_angle_rad': angles.reshape(-1, 4)[:, i].astype(float) for i, name in enumerate(HIPS)}
    fields.update({name + '_speed_rad_s': velocity.reshape(-1, 4)[:, i].astype(float) for i, name in enumerate(HIPS)})
    fields.update({name + '_requested_torque_Nm': frame[:, 7 + 4*i] for i, name in enumerate(HIPS)})
    history, errors, integral_errors = [], [], []
    for s, side in enumerate(SIDES):
        length, rate, _, jac, request = leg_terms(fields, side)
        np.testing.assert_allclose(length[mask], derived[mask, 7*s], atol=2e-7, rtol=0)
        phi = derived[:, 7*s + 2]
        rate_phi = (jac[:, :, 1] * velocity[:, s]).sum(1)
        e = -phi
        e_v = np.clip(22.5 * e + 7.5 * (e - np.roll(e, 1)), -10, 10) - rate_phi
        swing = np.clip(2.5 * e_v + 2.5 * (e_v - np.roll(e_v, 1)), -40, 40)
        length_error = frame[:, 28+s] - length
        pd = 20000 * length_error - 75 * rate
        integral = frame[:, 34+s]
        old_integral = np.roll(integral, 1)
        delta_i = np.where(np.isin(phase, (3, 5, 8)), 40 * length_error, 0.)
        radial, angular = jac.transpose(2, 0, 1)
        draft = radial * (pd + old_integral + delta_i)[:, None] + angular * swing[:, None]
        accepted = ~((abs(draft) > 40) & (draft * radial * delta_i[:, None] > 0)).any(1)
        rebuilt_i = old_integral + accepted * delta_i
        rebuilt = (radial * (pd + rebuilt_i)[:, None] + angular * swing[:, None]).clip(-40, 40)
        errors.append(rebuilt[mask] - request[mask])
        integral_errors.append(rebuilt_i[mask] - integral[mask])
        history.append(np.column_stack((e, e_v)))
    errors = np.concatenate(errors, axis=1)
    result = dict(samples=int(mask.sum()),
                  request_rmse_Nm=np.sqrt(np.mean(errors**2, axis=0)).tolist(),
                  request_abs_p99_Nm=np.quantile(abs(errors), .99, axis=0).tolist(),
                  integral_rmse_N=np.sqrt(np.mean(np.square(integral_errors), axis=1)).tolist())
    return active, np.stack(history, axis=1), result


def case_windows(frame, derived, active, histories, direction, tags):
    phase, point, trial = frame[:, [31, 26, 33]].T.astype(int)
    sequence = frame[:, 3].astype(int)
    ages = frame[:, 20:24]
    records = []
    selected = []
    travel = np.mean(frame[:, 28:30], axis=1)
    for trial_id in sorted(set(trial[active])):
        for point_id in range(10):
            scope = (point == point_id) & (trial == trial_id) & (frame[:, 24] == 5)
            first_phase = 9 if point_id == 0 else 7
            transition = np.flatnonzero(scope & (phase == first_phase))
            hold = np.flatnonzero(scope & (phase == 3))
            if not len(transition) or not len(hold):
                continue
            start = int(transition[0])
            length_mm = int(round(float(np.median(travel[hold])) * 1000))
            qual = ((frame[hold, 25].astype(int) & 0x6f) == 0x2f)
            info = dict(**tags, direction=direction, trial=int(trial_id), point=point_id, target_mm=length_mm,
                        transition_ms=int(sequence[hold[0]] - sequence[start]),
                        transition_travel_mm=float((travel[hold[0]] - travel[start]) * 1000),
                        qualified_hold_rows=int(qual.sum()), hold_rows=len(hold),
                        peak_speed_rad_s=np.max(abs(frame[transition, 5:20:4]), axis=0).tolist())
            records.append(info)
            if point_id == 0 or not 150 <= length_mm <= 320:
                info['excluded'] = 'initial approach or endpoint outside the previously validated CAD interval'
                continue
            ticks = sequence[start] + np.arange(DURATION_MS + 1)
            stop = np.searchsorted(sequence, ticks[-1], side='right')
            local = sequence[start:stop]
            held = start + np.searchsorted(local, ticks, side='right') - 1
            observed = (sequence[held] == ticks) & active[held]
            if (not observed[0] or not active[start-2:start].all()
                    or not np.array_equal(sequence[start-2:start], ticks[0] + np.array([-2, -1]))
                    or observed.mean() < .9 or not np.isin(phase[held], (3, 7)).all()
                    or not qual.any()):
                info['excluded'] = 'insufficient contiguous controller history, transition or hold coverage'
                continue
            info['sample_fraction'] = float(observed.mean())
            info['role'] = 'fit' if length_mm % 20 == 0 else 'held'
            data = dict(angle=frame[held, 4:20:4], velocity=frame[held, 5:20:4],
                        request=frame[held, 7:20:4], feedback=frame[held, 6:20:4],
                        target=frame[held, 28:30], phases=phase[held], observed=observed,
                        pose=derived[held][:, [0, 2, 7, 9]], ages=ages[held],
                        initial_i=frame[start-1, 34:36], history=histories[start-1],
                        initial_torque=frame[start-1, 7:20:4], valid=active[held])
            selected.append((info, data))
    return records, selected


def prepare(path, output):
    output.mkdir(parents=True, exist_ok=False)
    records, cases, archives = [], [], []
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        listing, = (name for name in members if name.endswith('SHA256校验清单.txt'))
        root = listing.rsplit('/', 1)[0]
        hashes = {}
        for row in archive.read(listing).decode('utf-8-sig').splitlines():
            expected, relative = row.split(maxsplit=1)
            name = root + '/' + relative.replace('\\', '/')
            if sha(archive.read(name)) != expected.lower():
                raise ValueError(f'Handoff checksum failed: {name}')
            hashes[name] = expected.lower()
        for name in sorted(n for n in members if n.endswith('.bin')):
            folder, filename = name.rsplit('/', 1)
            frame, skipped_bytes = decode(archive.read(name))
            csv_name = folder + '/完整记录.csv'
            stream = io.BytesIO(archive.read(csv_name))
            header = stream.readline().decode('utf-8-sig').strip().split(',')
            table = np.loadtxt(stream, delimiter=',', dtype=np.float64)
            assert header[34:36] == ['left_integral_force_N', 'right_integral_force_N']
            assert header[43] == 'left_swing_rad' and header[50] == 'right_swing_rad'
            np.testing.assert_array_equal(frame, table[:, :40].astype('<f4'))
            capture = json.loads(archive.read(name[:-4] + '.capture.json').decode('utf-8-sig'))
            assert capture['valid_frames'] == len(frame) and capture['layout'] == 6120
            assert (np.diff(frame[:, 3]) > 0).all()
            direction = 'extend' if '/伸腿_' in folder else 'retract'
            flags = frame[:, 25].astype(int)
            assert (((flags >> 7) & 1)[(frame[:, 24] == 5) & (frame[:, 31] == 3)] == (direction == 'extend')).all()
            derived = table[:, 41:55]
            active, histories, audit = controller_audit(frame, derived)
            item = dict(file=filename, direction=direction, frame_count=len(frame), ignored_bytes=skipped_bytes,
                        missing_sequence_ticks=int(np.sum(np.diff(frame[:, 3]) - 1)), controller=audit,
                        bin_sha256=hashes[name], csv_sha256=hashes[csv_name],
                        source_sha256={f: hashes[folder+'/'+f] for f in ('joint_sysid.c', 'machine_config.c', 'machine_config.h', 'firmware.hex')})
            archives.append(item)
            new_records, new_cases = case_windows(frame, derived, active, histories, direction, dict(file=filename))
            records.extend(new_records)
            cases.extend(new_cases)
            print(filename, len(frame), audit, len(new_cases), flush=True)

    report = dict(archive_sha256=sha(path.read_bytes()), verified_manifest_files=len(hashes), logs=archives,
                  windows=records, selected=[info for info, _ in cases],
                  sample_window_ms=DURATION_MS, length_pid=[20000, 40000, 75], torque_limit_Nm=40)
    (output / 'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    if len(archives) != 4 or not cases or max(max(a['controller']['request_rmse_Nm']) for a in archives) > .15:
        raise ValueError('Incomplete handoff or controller torque reconstruction exceeded 0.15 Nm')
    np.savez_compressed(output / 'inputs.npz', **{k: np.stack([c[k] for _, c in cases]) for k in cases[0][1]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    prepare(options.archive, options.output)
