"""Verify the WALK 6838 handoff and align the recorded streams on the board clock."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/real2sim/20261205-walk6838-pace-sysid-01'
ZIP = Path('/home/zn/.gemini/antigravity/brain/541343b6-ee49-4067-8146-20a0efa2d38e/'
           '.user_uploaded/media_1796403693779_f994b719.zip')
RUN = ROOT / 'logs/mjlab/fudan_ppo_walk/20261116_scan_slope5to20_mu08_resume5838_to6838_01'
MODEL = RUN / 'model_final.pt'
SHA = '8a42776d8acb0bfdbbc922375d19b594964432f4fb065b23fef3a1384c3d96ad'
ORIGIN_US = 2018146117
H7_ORDER = ('lf0', 'lf00', 'rf0', 'rf00', 'lfwheel', 'rfwheel')
NET_ORDER = [0, 1, 4, 2, 3, 5]
SIGN = np.array([1, 1, -1, -1, 1, -1])
LIMIT = np.array([40, 40, 40, 40, 3.9, 3.9])
CENTER = np.array([-.664720554, .667594582, .664720554, -.667594582])
ALPHA = 1 - np.exp(-2 * np.pi * 8 * .005)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument('--output', type=Path, default=OUT)
    return p


def load_frozen(device='cpu'):
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    assert sha(MODEL.read_bytes()) == SHA
    config = json.loads((RUN / 'effective-training-config.json').read_text())
    sim, control = config['sim'], config['control']
    assert (sim['dt'], sim['wheel_model'], sim['fitted_leg_load']) == (.001, 'mechanical', False)
    assert [control[key] for key in ('pd_decimation', 'decimation', 'leg_stiffness',
                                    'leg_damping', 'wheel_stiffness')] == [5, 10, 20, 1, .1]
    policy, checkpoint = load_policy(MODEL, device)
    assert checkpoint['control'] == control
    policy.requires_grad_(False)
    return policy, control, {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}


def audit_frozen(policy, before, guard):
    assert sha(MODEL.read_bytes()) == SHA
    assert guard.call_count == 0
    assert all(torch.equal(value.detach().cpu(), before[key]) for key, value in policy.state_dict().items())
    return dict(checkpoint_sha256=SHA, weight_tensors_unchanged=True, adam_step_calls=0)


def fields(table, prefix, count):
    return np.column_stack([table[f'{prefix}_{i}'] for i in range(count)])


def unpack_checked(zip_path, out):
    with ZipFile(zip_path) as archive:
        manifest, = [name for name in archive.namelist() if name.endswith('/SHA256SUMS.txt')]
        base = PurePosixPath(manifest).parent
        sums = archive.read(manifest)
        entries = [line.split(maxsplit=1) for line in sums.decode('utf-8-sig').splitlines()]
        assert set(archive.namelist()) == {manifest} | {str(base / name) for _, name in entries}
        raw = out / 'handoff'
        for digest, name in entries:
            relative = PurePosixPath(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            data = archive.read(str(base / relative))
            assert sha(data) == digest, name
            target = raw.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert sha(target.read_bytes()) == digest, target
            else:
                target.write_bytes(data)
        (raw / 'SHA256SUMS.txt').write_bytes(sums)
    return raw, len(entries)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = csv.reader(handle)
        keys = next(rows)
        values = np.array(list(rows), dtype=np.float64)
    assert values.ndim == 2 and np.isfinite(values).all()
    table = dict(zip(keys, values.T, strict=True))
    table['board_us'] = table['board_us'].astype(np.int64)
    assert np.all(np.diff(table['board_us']) > 0)
    return table


def previous(stamps, query):
    return np.searchsorted(stamps, query, side='right') - 1


def nearest(stamps, query):
    right = np.searchsorted(stamps, query).clip(0, len(stamps) - 1)
    left = (right - 1).clip(min=0)
    return np.where(abs(stamps[right] - query) < abs(stamps[left] - query), right, left)


def gravity(quat):
    w, x, y, z = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).T
    return np.column_stack((2 * (w*y - x*z), -2 * (w*x + y*z), 2 * (x*x + y*y) - 1))


def rotate_gravity(g, degrees=-2.):
    co, si = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    x, y, z = g.T
    return np.column_stack((co*x + si*z, y, co*z - si*x))


def pd_torque(target, current, velocity):
    hip = 20 * (target[..., :4] - current[..., :4]) - velocity[..., :4]
    wheel = np.float32(.1) * (target[..., 4:] - velocity[..., 4:])
    return np.clip(np.concatenate((hip, wheel), axis=-1), -LIMIT, LIMIT)


def error(delta):
    return dict(max_abs=float(np.max(np.abs(delta))), rmse=float(np.sqrt(np.mean(delta**2))),
                rmse_per_channel=np.sqrt(np.mean(delta**2, axis=0)).tolist())


def load_prepared(out):
    with np.load(out / 'prepared_dataset.npz') as data:
        return {key: data[key] for key in data.files}


def main():
    p = parser(__doc__)
    p.add_argument('--zip', type=Path, default=ZIP)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    raw, verified = unpack_checked(args.zip, out)
    assert dict(line.split('=', 1) for line in (raw / '原始日志/engine.meta').read_text().splitlines()
                )['checkpoint_sha256'] == SHA
    model, control, feedback = [read_csv(raw / '数据' / name) for name in
                                ('模型输入动作.csv', 'H7控制.csv', 'H7反馈.csv')]
    m_us, c_us, f_us = [table['board_us'] for table in (model, control, feedback)]
    assert (len(m_us), len(c_us), len(f_us)) == (4550, 9102, 9102)
    assert c_us[0] == ORIGIN_US and c_us[-1] == 2063654131
    assert np.all(model['phase'] == 0)
    assert all(np.all(table['reset_count'] == 26) for table in (model, control))
    assert np.all(feedback['reset_count'] == 0)
    for table in (control, feedback):
        assert np.all(table['fault'] == 0) and np.ptp(table['drops']) == 0
    warmup = (control['flags'].astype(int) & 64) != 0
    assert np.flatnonzero(warmup).tolist() == [1, 2]
    active = (control['flags'].astype(int) & 4) != 0
    valid = active & ~warmup
    f_at_c = nearest(f_us, c_us)
    f_before_m = previous(f_us, m_us)
    assert f_before_m.min() >= 0 and np.max(abs(f_us[f_at_c] - c_us)) <= 10
    rows = json.loads((raw / '核验/时延与动作请求对应.json').read_text())
    latency = dict(zip(rows['columns'], np.array(rows['rows'], dtype=np.int64).T, strict=True))
    m_to_latency = np.searchsorted(latency['input_board_us'], m_us)
    assert np.array_equal(latency['input_board_us'][m_to_latency], m_us)
    assert np.array_equal(latency['request_sequence'][m_to_latency], model['sequence'])
    adopt_us = m_us + latency['input_to_first_pd_us'][m_to_latency]
    m_at_c = previous(adopt_us, c_us)
    safe_index = m_at_c.clip(min=0)
    c_for_adopt = nearest(c_us, adopt_us)
    assert np.max(abs(c_us[c_for_adopt] - adopt_us)) <= 30
    obs = fields(model, 'obs', 25)
    c_obs = fields(control, 'obs', 25)
    history = fields(model, 'history', 125)
    actions = fields(model, 'action', 6)
    target, current, vel, torque, request = [fields(control, key, 6) for key in
                                             ('target', 'current', 'velocity', 'pd_Nm', 'request_Nm')]
    recomputed = pd_torque(target.astype('f'), current.astype('f'), vel.astype('f'))
    pd = error(recomputed[valid] - torque[valid])
    assert pd['max_abs'] < 1e-5, pd
    assert np.max(abs(torque[valid] * SIGN - request[valid])) < 1e-5
    torch.set_num_threads(1)
    policy, cfg, before = load_frozen()
    with torch.inference_mode(), patch('torch.optim.Adam.step', side_effect=AssertionError('Frozen policy')) as guard:
        predicted, _ = policy.act_inference(torch.tensor(obs, dtype=torch.float32),
                                            torch.tensor(history, dtype=torch.float32))
        inference = error(predicted.numpy() - actions)
        frozen = audit_frozen(policy, before, guard)
    assert inference['max_abs'] < 1e-4, inference
    from_action = np.concatenate((
        np.clip(np.array(cfg['nominal_leg_positions']) + .5 * actions[:, [0, 1, 3, 4]].clip(-100, 100),
                CENTER - 3.14, CENTER + 3.14),
        (10 * actions[:, [2, 5]].clip(-100, 100)).clip(-150, 150)), axis=1)
    target_audit = error(target[valid] - from_action[safe_index[valid]])
    assert np.all(m_at_c[valid] >= 0) and target_audit['max_abs'] < 2e-5, target_audit

    quat = fields(feedback, 'quat', 4)
    gyro = fields(feedback, 'gyro_rad_s', 3)
    filt = gyro.copy()
    for i in range(1, len(filt)):
        filt[i, 0] = filt[i - 1, 0] + ALPHA * (gyro[i, 0] - filt[i - 1, 0])
    g = gravity(quat[f_before_m])
    # The first inferred LPF state predates the cropped feedback. Exclude its settling time from the audit.
    settled = m_us > m_us[0] + 500_000
    gyro_audit = error((.25 * filt[f_before_m] - obs[:, :3])[settled])
    gravity_audit = error(rotate_gravity(g) - obs[:, 3:6])
    assert gravity_audit['max_abs'] < 1e-4, gravity_audit
    assert gyro_audit['rmse_per_channel'][0] < .005, gyro_audit
    feedback_commands = np.column_stack([feedback[key][f_at_c] for key in
                                        ('cmd_vx_m_s', 'cmd_yaw_rad_s', 'cmd_leg_m')])
    aligned = dict(control_us=c_us, feedback_us=f_us, model_us=m_us, feedback_at_control=f_at_c,
                   model_at_control=m_at_c, feedback_before_model=f_before_m,
                   action_publish_us=m_us + latency['input_to_publish_us'][m_to_latency],
                   action_first_pd_us=adopt_us, publish_delay_us=latency['input_to_publish_us'][m_to_latency],
                   first_pd_delay_us=latency['input_to_first_pd_us'][m_to_latency],
                   control_s=(c_us - ORIGIN_US) * 1e-6, model_s=(m_us - ORIGIN_US) * 1e-6,
                   feedback_s=(f_us - ORIGIN_US) * 1e-6, warmup=warmup, valid=valid,
                   height_clamped=feedback_commands[:, 2] + .03648 >= .30 - 1e-6,
                   yaw_clamped=abs(feedback_commands[:, 1]) > 2,
                   wheel_sat_l=abs(request[:, 4]) >= 3.9 - 1e-6,
                   wheel_sat_r=abs(request[:, 5]) >= 3.9 - 1e-6,
                   high_osc_regime=(c_us >= ORIGIN_US + 15_000_000) & (c_us < ORIGIN_US + 30_000_000),
                   obs=obs, history=history, action=actions, target=target, current=current,
                   velocity=vel, pd=torque, request=request, control_obs=c_obs,
                   quat=quat, gyro=gyro, filtered_gyro_x=filt[:, 0],
                   euler=fields(feedback, 'euler_rad', 3), acc=fields(feedback, 'acc_g', 3),
                   hip_feedback=fields(feedback, 'hip_feedback_Nm', 4),
                   leg=np.stack((fields(feedback, 'left_leg', 4), fields(feedback, 'right_leg', 4)), axis=1),
                   hip_to_wheel=feedback['hip_to_wheel_m'], rc=feedback_commands)
    np.savez_compressed(out / 'prepared_dataset.npz', **aligned)
    audit = dict(**frozen, zip=str(args.zip), zip_sha256=sha(args.zip.read_bytes()),
                 package_members_sha_verified=verified, rows=dict(model=len(m_us), control=len(c_us),
                 feedback=len(f_us), scoreable_control=int(valid.sum())), model_phase=0, reset_count=26,
                 feedback_reset_count_column=0, fault=0, telemetry_drops_increment=0, warmup_indices=np.flatnonzero(warmup).tolist(),
                 inactive_indices=np.flatnonzero(~active).tolist(),
                 control_feedback_max_skew_us=int(np.max(abs(f_us[f_at_c] - c_us))),
                 adoption_max_skew_us=int(np.max(abs(c_us[c_for_adopt] - adopt_us))),
                 inference_action_error=inference, pd_error_nm=pd, target_from_adopted_action_error=target_audit,
                 lpf_alpha=float(ALPHA), gyro_obs_error_after_settling=gyro_audit,
                 gyro_obs_error_without_lpf=error((.25 * gyro[f_before_m] - obs[:, :3])[settled]),
                 gravity_error_pitch_minus2deg=gravity_audit, gravity_error_without_offset=error(g - obs[:, 3:6]),
                 command_height_upper_clip_frames=int(np.count_nonzero(obs[:, 8] >= 1.5 - 1e-6)),
                 publish_p50_us=float(np.median(aligned['publish_delay_us'])),
                 first_pd_p50_us=float(np.median(aligned['first_pd_delay_us'])),
                 first_pd_max_us=int(aligned['first_pd_delay_us'].max()))
    write_json(out / 'stage0_audit.json', audit)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
