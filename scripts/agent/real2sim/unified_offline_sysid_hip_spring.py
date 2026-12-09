"""Offline PACE motor timing, closed-chain inverse loads and optional Warp CUDA validation."""
from pathlib import Path
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter, savgol_filter
from scipy.spatial.transform import Rotation

from scripts.agent.real2sim import refit_pace_gas_spring as refit
from scripts.agent.real2sim.id_walk6838_pace_1_precheck import Geometry, SIGN, WHEELS
from scripts.agent.real2sim.replay_pace_capture_gpu import gas_spring_force, leg_pose
from scripts.agent.real2sim.unified_offline_sysid_wheel import OUT_DEFAULT, ROOT, XML_PATH

PACE = ROOT / 'artifacts/pace-joint-capture'
WALK = ROOT / 'artifacts/real2sim/20261205-walk6838-pace-sysid-01'
LOW = PACE / '20261108-live-mapping-01/first-sweep-audit/paired-inputs.npz'
HIGH = PACE / '20261109-small-high-validation-01/paired/paired-inputs.npz'
HIGH_FIXTURE = HIGH.parents[1] / 'gpu-replay/fixture.npz'
ARCHIVE = PACE / '20261109-gas-gravity-refit-02'
RIGHT = PACE / '20261109-right-length-fullhold-01'
RIGHT_STREAM = PACE / '20261109-right-length-usb-02/stream.jsonl'
STATIC = ROOT / 'artifacts/real2sim/h7-static-calibration-restart-20261105-01/static-loads'
ASSET = STATIC / 'source' / XML_PATH.relative_to(ROOT)
CONFIG = STATIC / 'source/deployment/H7_RL_ros/imcalib/config/machine_config.c'
HIPS = ('lf0', 'lf00', 'rf0', 'rf00')
MIRROR = refit.replay.mirror
CONTROL_DT = .002
PHYSICS_DT = .0002


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, result):
    with path.open('x') as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')


def npz(path):
    with np.load(path) as f:
        return dict(f)


def segment(data, stage, axis):
    indices = np.flatnonzero((data['stage'] == stage) & (data['axis'] == axis))
    elapsed = data['elapsed_ms'][indices]
    if len(indices) != 15000 or not np.all(np.diff(elapsed) == 2):
        raise ValueError(f'Expected 30 s at 2 ms for stage {stage}, axis {axis}')
    return indices


def filter_torque(t, request, delay_ms, tau_ms):
    shifted = np.interp(t - delay_ms * .001, t, request)
    alpha = -np.expm1(-2 / max(tau_ms, 1e-9))
    return lfilter([alpha], [1, alpha - 1], shifted, zi=[(1 - alpha) * shifted[0]])[0]


def torque_fit(series):
    def residual(x):
        delay, tau, gain, offset = x
        return np.concatenate([gain * filter_torque(t, request, delay, tau)[keep] + offset - feedback[keep]
                               for t, request, feedback, keep in series])

    solution = least_squares(residual, [8, 7, 1, 0], bounds=([0, 0, .25, -5], [40, 60, 2, 5]),
                             x_scale=[10, 10, 1, 1])
    result = dict(zip(('delay_ms', 'tau_ms', 'gain', 'offset_nm'), solution.x.tolist()))
    result.update(low_frequency_group_delay_ms=float(sum(solution.x[:2])),
                  rmse_nm=float(np.sqrt(np.mean(solution.fun**2))), samples=len(solution.fun),
                  converged=bool(solution.success))
    return result


def timing(low, high):
    results = {}
    t = np.arange(15000) * CONTROL_DT
    for axis, name in enumerate(HIPS):
        runs, velocity = {}, {}
        for key, data, stage in [('low', low, 0), ('high', high, 2)]:
            ix = segment(data, stage, axis)
            keep = (t >= 5) & (t < 25)
            q = data['q_firmware'][ix, axis]
            v = data['v_firmware'][ix, axis]
            diff = savgol_filter(q, 21, 3, deriv=1, delta=CONTROL_DT)
            smooth_v = savgol_filter(v, 21, 3)
            offsets = np.arange(-30, 31) * .001
            correlation = [np.corrcoef(smooth_v[keep], np.interp(t[keep] - dt, t, diff))[0, 1]
                           for dt in offsets]
            best = int(np.argmax(correlation))
            velocity[key] = dict(v_firmware_minus_dq_dt_delay_ms=float(offsets[best] * 1000),
                                 correlation=float(correlation[best]), smoothing_ms=42)
            runs[key] = (t, data['request_firmware'][ix, axis], data['feedback_firmware'][ix, axis], keep)
        results[name] = dict(low=torque_fit([runs['low']]), high=torque_fit([runs['high']]),
                             pooled=torque_fit(list(runs.values())), velocity=velocity)
    return results


def model_tree(asset):
    tree = ET.parse(asset)
    compiler = tree.find('compiler')
    # Archived XML verifies against the recording, with the repo's common CAD meshes.
    compiler.set('meshdir', str((XML_PATH.parent / '../meshes').resolve()))
    return tree


def quaternion_at(t, frames_t, frames_q):
    quat = refit.normalized(frames_q)
    if min(t) < frames_t[0] or max(t) > frames_t[-1]:
        raise ValueError('Recorded orientation does not cover the requested time')
    return refit.normalized(np.column_stack([np.interp(t, frames_t, col) for col in quat.T]))


def inverse_rows(loads, q_fw, quat, target, dt, time_s, wheel=None):
    q = savgol_filter(loads.pose.sign[:4] * (q_fw - loads.pose.zero), 11, 3, axis=0)
    quat = refit.normalized(savgol_filter(quat, 11, 3, axis=0))
    wheels = [None] * len(q) if wheel is None else wheel
    positions = np.asarray([loads.position(qj, rj, wj) for qj, rj, wj in zip(q, quat, wheels)])
    velocity = np.zeros((len(q), loads.model.nv))
    for i in range(len(q)):
        lo, hi = max(0, i - 1), min(len(q) - 1, i + 1)
        mujoco.mj_differentiatePos(loads.model, velocity[i], (hi - lo) * dt, positions[lo], positions[hi])
    velocity = savgol_filter(velocity, 11, 3, axis=0)
    acc = savgol_filter(velocity, 11, 3, deriv=1, delta=dt, axis=0)
    result = [loads.evaluate(p, v, a, quat[0]) for p, v, a in zip(positions, velocity, acc)]
    return dict(time=time_s, v=velocity[:, loads.mv], a=acc[:, loads.mv], nominal=np.stack([r[0] for r in result]),
                compression=np.maximum(.01 - positions[:, loads.sq], 0.), slide_v=velocity[:, loads.sv],
                basis=np.stack([r[3] for r in result]),
                **{key: savgol_filter(value * loads.pose.sign[:4], 11, 3, axis=0)
                   for key, value in target.items()})


def static_rows(loads, identities):
    rows = []
    for path in map(Path, read_json(STATIC / 'summary.json')['reports']):
        r = read_json(path)
        data = Path(r['source_frame_file'])
        if (r['model_sha256'] != identities[str(ASSET)] or r['config_sha256'] != identities[str(CONFIG)]
                or sha(data) != r['source_frames_sha256']):
            raise ValueError(f'Static source identity mismatch at {path}')
        identities[str(path)] = sha(path)
        identities[str(data)] = r['source_frames_sha256']
        frames = npz(data)['frames']
        positions, gravity, bases = [], [], []
        zero = np.zeros(loads.model.nv)
        for frame in frames:
            quat = refit.normalized(frame[None, 22:26])[0]
            q = loads.pose.sign[:4] * (frame[10:14] - loads.pose.zero)
            p = loads.position(q, quat, frame[18:20] * loads.pose.sign[4:])
            _, g, _, basis = loads.evaluate(p, zero, zero, quat)
            positions.append(np.maximum(.01 - p[loads.sq], 0.))
            gravity.append(g)
            bases.append(basis)
        rows.append(dict(compression=np.mean(positions, axis=0), basis=np.mean(bases, axis=0),
                         nominal=np.mean(gravity, axis=0),
                         feedback=np.mean(frames[:, 146:150], axis=0) * loads.pose.sign[:4],
                         sides=np.repeat([s in r['fit_sides'] for s in ('left', 'right')], 2)))
    result = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    result.update(v=np.zeros((len(rows), 4)), a=np.zeros((len(rows), 4)),
                  slide_v=np.zeros((len(rows), 2)))
    return result


def torque(parameters, data, armature_reference, static=False):
    correction, force = refit.predict(parameters, data['compression'], data['slide_v'], data['basis'],
                                       data['v'], friction=not static)
    added_armature = np.asarray(parameters.get('armature_kg_m2', armature_reference)) - armature_reference
    return data['nominal'] + correction + data['a'] * added_armature, force


def axis_rmse(error, mask):
    return [float(np.sqrt(np.mean(error[mask[:, j], j]**2))) if mask[:, j].any() else None for j in range(4)]


def identify(d, stat, reference, source, symmetric):
    n = 1 if symmetric else 2
    train = ((d['time'] >= 5.5) & (d['time'] < 14.5))[:, None] & (abs(d['v']) > .03)
    static_train = stat['sides'] & (np.arange(len(stat['v']))[:, None] % 2 == 0)

    def unpack(x):
        f, k, c = x[:3*n].reshape(3, n)
        xhip = x[3*n:].reshape(3, 4)
        return dict(model='gas_spring_linear_with_joint_resistance', spring_reference_compression_m=.005,
                    spring_reference_force_n=np.broadcast_to(f * 150, (2,)).tolist(),
                    spring_stiffness_n_m=np.broadcast_to(k * 1000, (2,)).tolist(),
                    spring_damping_ns_m=np.broadcast_to(c * 100, (2,)).tolist(),
                    spring_force_limit_n=[600., 600.], friction_nm=xhip[0].tolist(),
                    damping_nms_rad=xhip[1].tolist(), armature_kg_m2=(xhip[2] * .01).tolist())

    def residual(x):
        p = unpack(x)
        dyn, _ = torque(p, d, reference)
        static, _ = torque(p, stat, reference, static=True)
        outside = np.maximum(abs(static - stat['feedback']) - p['friction_nm'], 0.)
        return np.r_[((dyn - d[source]) / np.sqrt(train.sum(0)))[train],
                     (.5 * outside / np.sqrt(static_train.sum(0)))[static_train]]

    initial = np.r_[np.repeat([.85, 2., 5.], n), np.ones(4), np.full(4, .05), reference * 100]
    upper = np.r_[np.repeat([4., 20., 15.], n), np.tile([10.], 8), np.full(4, 15.)]
    solution = least_squares(residual, initial, bounds=(np.zeros(len(initial)), upper),
                             loss='soft_l1', f_scale=.025, max_nfev=150)
    p = unpack(solution.x)
    return dict(parameters=p, scipy_nfev=solution.nfev, converged=bool(solution.success),
                fit_cost=float(solution.cost), active_bounds=solution.active_mask.tolist(),
                jacobian_condition=float(np.linalg.cond(solution.jac)))


def inverse_metrics(p, data, static, reference):
    modeled, force = torque(p, data, reference)
    static_modeled, _ = torque(p, static, reference, static=True)
    static_error = static_modeled - static['feedback']
    motion = abs(data['v']) > .03
    result = {}
    for label, start, end in [('fit', 5.5, 14.5), ('heldout', 15.5, 24.5)]:
        mask = ((data['time'] >= start) & (data['time'] < end))[:, None] & motion
        result[label] = {key + '_rmse_nm': axis_rmse(modeled - data[key], mask) for key in ('feedback', 'request')}
    for label, offset in [('static_fit', 0), ('static_heldout', 1)]:
        mask = static['sides'] & (np.arange(len(static['v']))[:, None] % 2 == offset)
        result[label] = dict(raw_rmse_nm=axis_rmse(static_error, mask),
                             outside_friction_interval_rmse_nm=axis_rmse(
                                 np.maximum(abs(static_error) - p['friction_nm'], 0.), mask))
    result['force_range_n'] = [force.min(0).tolist(), force.max(0).tolist()]
    return result


def right_orientation(report):
    parser, digest, frames = MIRROR.FrameParser(), hashlib.sha256(), []
    start, stop = (report[f'stream_window_{key}_byte'] for key in ('start', 'end'))
    with RIGHT_STREAM.open('rb') as source:
        source.seek(start)
        while source.tell() < stop:
            line = source.readline(stop - source.tell())
            digest.update(line)
            event = json.loads(line)
            if event['type'] == 'data':
                frames.extend(parser.feed(bytes.fromhex(event['data_hex'])))
    if digest.hexdigest() != report['stream_window_sha256']:
        raise ValueError('Right-length stream window digest mismatch')
    frames = np.asarray(frames)
    return np.array([MIRROR.read_u32(f[8:10]) / 1000. for f in frames]), frames[:, 22:26]


def right_validation(loads, models, reference, identities):
    path = RIGHT / 'paired-records.npz'
    report = read_json(RIGHT / 'report.json')
    identities[str(path)] = sha(path)
    identities[str(RIGHT / 'report.json')] = sha(RIGHT / 'report.json')
    records = npz(path)
    frame_t, frame_q = right_orientation(report)
    state = records['kind3'][::10]
    t = state[:, 2] * 1e-9
    keep = (t >= frame_t[0]) & (t <= frame_t[-1])
    t = t[keep]
    data = inverse_rows(loads, state[keep, 6:10], quaternion_at(t, frame_t, frame_q),
                        {key: records[field][::10][keep, 6:10] for key, field in
                         [('feedback', 'kind4'), ('request', 'kind1')]}, .02,
                        (state[keep, 2] - records['kind3'][0, 2]) * 1e-9)
    fitted = {}
    for key, item in models.items():
        pred, _ = torque(item['parameters'], data, reference)
        err = pred - data['feedback']
        fitted[key] = {}
        for label, window in [('motion_5_25_s', (data['time'] >= 5) & (data['time'] < 25)),
                              ('full_capture', np.ones(len(t), dtype=bool)),
                              ('last_15_s', data['time'] >= data['time'][-1] - 15)]:
            fitted[key][label] = dict(samples=int(window.sum()),
                                      rmse_nm=np.sqrt(np.mean(err[window]**2, axis=0)).tolist(),
                                      mean_error_nm=err[window].mean(0).tolist(),
                                      moving_rmse_nm=axis_rmse(err, window[:, None] & (abs(data['v']) > .03)))
    return dict(models=fitted, sample_interval_s=.02, stream_window_sha256=report['stream_window_sha256'],
                stream_window_bytes=[report['stream_window_start_byte'], report['stream_window_end_byte']])


def walk_residual(p, identities):
    source = WALK / 'prepared_dataset.npz'
    identities[str(source)] = sha(source)
    d = npz(source)
    geom = Geometry()
    m, x = geom.model, geom.data
    base_id = m.body('base_link').id
    wheel_ids = [m.body(n).id for n in WHEELS]
    mass = m.body_mass[base_id]
    total = m.body_mass.sum()
    gravity = -m.opt.gravity[2]
    af, time = d['feedback_at_control'], d['control_s']
    accel = np.abs(np.linalg.norm(d['acc'][af], axis=1) - 1.)
    wheel_accel = abs(np.gradient(d['velocity'][:, 4:], time, axis=0)).max(axis=1)
    mask = (d['valid'] & (accel < .14) & (np.linalg.norm(d['gyro'][af], axis=1) < .65)
            & (abs(d['velocity'][:, :4]).max(axis=1) < 3.) & (wheel_accel < 35))
    plateaus, xs, ys = [], [], []
    for h in (.176, .186, .292, .300):
        at_height = abs(d['control_obs'][:, 8] / 5 - h) <= (.001 if h == .300 else .004)
        indices = np.flatnonzero(mask & at_height)
        subset = []
        for i in indices:
            if not subset or time[i] - time[subset[-1]] >= .1:
                subset.append(i)
        measured, modeled, pitch, jac, gaps = [], [], [], [], []
        for i in subset:
            _, gap = geom.pose(d['current'][i, :4], d['quat'][af[i]])
            _, bare, _, slider, moment = geom.static_torque()
            tangent = geom.tangent()
            force = np.clip(np.asarray(p['spring_reference_force_n']) +
                            (np.maximum(.01 - slider, 0.) - .005) * p['spring_stiffness_n_m'],
                            0., p['spring_force_limit_n'])
            wheel = x.xpos[wheel_ids]
            center = x.xipos[base_id]
            forward = x.xmat[base_id].reshape(3, 3)[:, 0]
            lat = wheel[0, 1] - wheel[1, 1]
            # Unknowns are relative base mass delta and added base-local x first moment / nominal base mass.
            reactions = gravity * mass * np.array([[(center[1] - wheel[1, 1]) / lat, forward[1] / lat],
                                                   [(wheel[0, 1] - center[1]) / lat, -forward[1] / lat]])
            unit = []
            for body in wheel_ids:
                external = np.zeros(m.nv)
                mujoco.mj_applyFT(m, x, np.array([0., 0., 1.]), np.zeros(3), x.xpos[body], body, external)
                unit.append(external @ tangent)
            dz = wheel[:, 0] @ reactions - gravity * mass * np.array([center[0], forward[0]])
            jac.append(np.vstack((-np.asarray(unit).T @ reactions, dz)))
            measured.append(d['hip_feedback'][af[i]] * SIGN[:4])
            modeled.append(bare - force @ tangent[geom.springs])
            pitch.append(moment)
            gaps.append(gap)
        if not subset:
            plateaus.append(dict(height_m=h, samples=0))
            continue
        y = np.column_stack([np.asarray(measured) - modeled, -np.asarray(pitch)])
        a = np.asarray(jac)
        xs.append(a)
        ys.append(y)
        plateaus.append(dict(height_m=h, samples=len(subset), low_dynamic_frames=len(indices),
                             nominal_torque_residual_rmse_nm=np.sqrt(np.mean(y[:, :4]**2, axis=0)).tolist(),
                             nominal_torque_residual_mean_nm=y[:, :4].mean(0).tolist(),
                             nominal_pitch_residual_rmse_nm=float(np.sqrt(np.mean(y[:, 4]**2))),
                             max_closure_m=max(gaps), median_wheel_speed_rad_s=float(
                                 np.median(abs(d['velocity'][subset, 4:]).max(1)))))
    design = np.concatenate([a / np.sqrt(len(a)) for a in xs]).reshape(-1, 2)
    target = np.concatenate([y / np.sqrt(len(y)) for y in ys]).ravel()
    solution = least_squares(lambda delta: design @ delta - target, [0., 0.],
                             bounds=([-.75, -.25], [1., .25]), loss='soft_l1', f_scale=.4)
    for row, a, y in zip([row for row in plateaus if row['samples']], xs, ys):
        e = a @ solution.x - y
        row.update(adjusted_torque_residual_rmse_nm=np.sqrt(np.mean(e[:, :4]**2, axis=0)).tolist(),
                   adjusted_pitch_residual_rmse_nm=float(np.sqrt(np.mean(e[:, 4]**2))))
    scale = 1. + solution.x[0]
    return dict(body_mass_scale=float(scale), body_com_x_m=float(m.body_ipos[base_id, 0] + solution.x[1] / scale),
                nominal_body_mass_kg=float(mass), nominal_body_com_x_m=float(m.body_ipos[base_id, 0]),
                mass_com_jacobian_condition=float(np.linalg.cond(design)), active_bounds=solution.active_mask.tolist(),
                plateaus=plateaus, limitations='WALK 6838 is loaded walking. Vertical supports from nominal wheel centers and lateral COM, no measured support split, contact traction, or acceleration torque. Effective residual estimate only.')


def replay_inputs(data, stage, frame_t, frame_q, pose):
    ix = np.stack([segment(data, stage, j) for j in range(4)], axis=1)
    shape = ix.shape
    orientation = quaternion_at(data['board_ns'][ix].ravel() * 1e-9, frame_t, frame_q).reshape(*shape, 4)
    q = pose.sign[:4] * (data['q_firmware'][ix] - pose.zero)
    target = pose.sign[:4] * (data['target_firmware'][ix] - pose.zero)
    speed = pose.sign[:4] * data['v_firmware'][ix]
    limit = data['limit'][ix]
    if not (np.all(data['kp'][ix] == 60.) and np.all(data['kd'][ix] == 2.)):
        raise ValueError('Recorded PD gains differ from 60/2')
    reconstructed = np.clip(60. * (target - q) - 2. * speed, -limit[..., None], limit[..., None])
    pd_error = float(np.max(abs(reconstructed - data['request_firmware'][ix] * pose.sign[:4])))
    if pd_error > .001:
        raise ValueError(f'Recorded PD request mismatch: {pd_error:.6f} Nm')
    return q, target, speed, limit, orientation, pd_error


def fixed_model(asset, p, quat):
    root = model_tree(asset).getroot()
    base = root.find("worldbody/body[@name='base_link']")
    base.remove(base.find('freejoint'))
    base.set('pos', '0 0 .8')
    base.set('quat', ' '.join(map(str, quat)))
    if p is not None:
        for side, maximum in zip(('left', 'right'), p['spring_force_limit_n']):
            actuator = root.find(f"actuator/motor[@name='{side}_gas_spring_motor']")
            actuator.set('ctrlrange', f'0 {maximum}')
            actuator.set('forcerange', f'0 {maximum}')
    option = root.find('option')
    if option is None:
        option = ET.SubElement(root, 'option')
    option.attrib.update(timestep=str(PHYSICS_DT), integrator='implicitfast', jacobian='dense',
                         solver='Newton', iterations='100', tolerance='1e-10',
                         ls_iterations='100', ls_tolerance='.0001')
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    from wheel_response import prepare_wheel_response
    prepare_wheel_response(m)
    m.geom_contype[:] = m.geom_conaffinity[:] = 0
    if p is not None:
        mv = [m.joint(n).dofadr[0] for n in HIPS]
        m.dof_frictionloss[mv] = p['friction_nm']
        m.dof_damping[mv] += p['damping_nms_rad']
        if 'armature_kg_m2' in p:
            m.dof_armature[mv] = p['armature_kg_m2']
        m.dof_solref[mv] = [.002, 1.]
        m.dof_solimp[mv] = [.999, .9999, .001, .5, 2.]
    return m


def frequency_metrics(sim, real, t):
    active = (t >= 5) & (t < 25)
    sweep = t - 5
    frequency = 2 + sweep * 3 / 20
    ramp = np.clip(np.minimum(sweep, 20 - sweep) / 2, 0, 1)
    envelope = ramp ** 3 * (10 - 15 * ramp + 6 * ramp ** 2)
    phase = 2 * np.pi * (2 * sweep + 3 * sweep ** 2 / 40)
    rows = {}
    for j, joint in enumerate(HIPS):
        rows[joint] = []
        for low, high in ((2, 3), (3, 4), (4, 5)):
            k = active & (frequency >= low) & (frequency < high)
            measured, synthetic = real[k, j, j], sim[k, j, j]
            if not np.isfinite(synthetic).all():
                rows[joint].append(dict(hz=[low, high], amplitude_ratio=None, phase_deg=None))
                continue
            design = np.column_stack([np.ones(k.sum()), t[k] - np.mean(t[k]),
                                      envelope[k] * np.sin(phase[k]), envelope[k] * np.cos(phase[k])])
            coeff = np.linalg.lstsq(design, np.column_stack([measured, synthetic]), rcond=None)[0]
            m, s = coeff[2] + 1j * coeff[3]
            rows[joint].append(dict(hz=[low, high], amplitude_ratio=float(abs(s) / abs(m)),
                                    phase_deg=float((np.angle(s / m, deg=True) + 180) % 360 - 180)))
    return rows


def gpu_replay(wp, mw, pose, m, p, source, stage, ft, fq, response, proportion):
    from scripts.agent.real2sim import ordered_leg_constraints as ordered
    real, target, speed, limit, orientation, pd_error = replay_inputs(source, stage, ft, fq, pose)
    quat = orientation[0, 0]
    d = mujoco.MjData(m)
    mq = [m.joint(n).qposadr[0] for n in HIPS]
    mv = [m.joint(n).dofadr[0] for n in HIPS]
    sq = [m.joint(s + '_spring2_joint').qposadr[0] for s in ('left', 'right')]
    sv = [m.joint(s + '_spring2_joint').dofadr[0] for s in ('left', 'right')]
    motors = [m.actuator(n + '_motor').id for n in HIPS]
    spring = [m.actuator(s + '_gas_spring_motor').id for s in ('left', 'right')]
    knees = [m.joint(n).id for n in ('lf1', 'rf1')]
    pairs = [pair for group in MIRROR.PIN_PAIRS for pair in group]
    pairs += [(s + '_spring_tip', s + '_gas_spring_lower') for s in ('left', 'right')]

    def solve(angles):
        for side in (0, 1):
            if not pose._solve_leg(side, angles[2*side:2*side+2]):
                raise ValueError('Replay initial closed-chain solve failed')
        return pose.data.qpos.copy()

    initial_q, initial_v = [], []
    for world in range(4):
        pose.data.qpos[:] = pose.model.qpos0
        pose.data.qpos[3:7] = quat
        q = solve(real[0, world])
        after = solve(real[0, world] + 1e-5 * speed[0, world])
        v = np.zeros(pose.model.nv)
        mujoco.mj_differentiatePos(pose.model, v, 1e-5, q, after)
        joint_ids = [pose.model.joint(m.joint(j).name).id for j in range(m.njnt)]
        initial_q.append(q[pose.model.jnt_qposadr[joint_ids]])
        initial_v.append(v[pose.model.jnt_dofadr[joint_ids]])

    r0 = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    rot = Rotation.from_quat(orientation.reshape(-1, 4)[:, [1, 2, 3, 0]])
    gravity = (rot.inv().apply(m.opt.gravity) @ r0.T).reshape(*orientation.shape[:2], 3).astype(np.float32)
    nsteps = len(real)
    t = np.arange(nsteps) * CONTROL_DT
    simulated = np.empty_like(real)
    delays = np.array([response[n]['pooled']['delay_ms'] for n in HIPS]) * proportion / 2.
    tau = np.array([response[n]['pooled']['tau_ms'] for n in HIPS]) * proportion
    alpha = -np.expm1(-2 / np.maximum(tau, 1e-9))
    oldest = np.floor(delays).astype(int)
    fraction = delays - oldest
    history = np.empty_like(real)
    closure_max = np.zeros(4)
    nan_samples = np.zeros(4, dtype=int)
    guard_times = [None] * 4
    applied = np.zeros((4, 4))
    with wp.ScopedDevice('cuda:0'):
        model = mw.put_model(m)
        model.opt.gravity = wp.array(gravity[0], dtype=wp.vec3)
        data = mw.put_data(m, d, nworld=4, nconmax=128, njmax=256)
        data.qpos.assign(np.asarray(initial_q, dtype=np.float32))
        data.qvel.assign(np.asarray(initial_v, dtype=np.float32))
        storage = ordered.buffers(model, data)
        with wp.ScopedCapture() as capture:
            for _ in range(round(CONTROL_DT / PHYSICS_DT)):
                mw.step1(model, data)
                ordered.apply(data, storage)
                mw.step2(model, data)
        if np.any(data.time.numpy()):
            raise ValueError('CUDA graph capture advanced the initial state')
        for i in range(nsteps):
            q, v = data.qpos.numpy(), data.qvel.numpy()
            simulated[i] = q[:, mq]
            finite = np.isfinite(q).all(1) & np.isfinite(v).all(1)
            nan_samples += ~finite
            lengths = leg_pose(q[:, mq] * pose.sign[:4] + pose.zero)[0]
            knee_q = q[:, m.jnt_qposadr[knees]]
            bad = ~finite | (lengths.min(1) < .14) | (lengths.max(1) > .33)
            bad |= ((knee_q < m.jnt_range[knees, 0]) | (knee_q > m.jnt_range[knees, 1])).any(1)
            for j in np.flatnonzero(bad):
                if guard_times[j] is None:
                    guard_times[j] = float(t[i])
            stopped = np.array([x is not None for x in guard_times])
            command = np.clip(60. * (target[i] - q[:, mq]) - 2. * v[:, mv], -limit[i, :, None], limit[i, :, None])
            history[i] = command
            for j in range(4):
                u = history[max(0, i - oldest[j]), :, j] * (1 - fraction[j])
                u += history[max(0, i - oldest[j] - 1), :, j] * fraction[j]
                applied[:, j] = u if i == 0 else applied[:, j] + alpha[j] * (u - applied[:, j])
            ctrl = np.zeros((4, m.nu), dtype=np.float32)
            ctrl[:, motors] = applied
            ctrl[np.ix_(stopped, motors)] = 0.
            if p is None:
                ctrl[:, spring] = gas_spring_force(q[:, sq], v[:, sv])
            else:
                ctrl[:, spring] = np.clip(np.asarray(p['spring_reference_force_n']) +
                                          (np.maximum(.01 - q[:, sq], 0.) - .005) * p['spring_stiffness_n_m']
                                          - v[:, sv] * p['spring_damping_ns_m'], 0., p['spring_force_limit_n'])
            for world in np.flatnonzero(finite):
                d.qpos[:] = q[world]
                mujoco.mj_kinematics(m, d)
                closure_max[world] = max(closure_max[world],
                                         max(np.linalg.norm(d.site(x).xpos - d.site(y).xpos) for x, y in pairs))
            model.opt.gravity.assign(gravity[i])
            data.ctrl.assign(ctrl)
            wp.capture_launch(capture.graph)
        q_end, v_end = data.qpos.numpy(), data.qvel.numpy()
        nan_samples += ~(np.isfinite(q_end).all(1) & np.isfinite(v_end).all(1))

    active = (t >= (5 if stage == 2 else 15.5)) & (t < (25 if stage == 2 else 24.5))
    error = np.degrees(simulated[active] - real[active])
    by_axis = axis_rmse(error.reshape(-1, 4), np.isfinite(error).reshape(-1, 4))
    driven = [float(np.sqrt(np.mean(error[:, j, j]**2))) if np.isfinite(error[:, j, j]).all() else None for j in range(4)]
    result = dict(rmse_deg_by_axis_all_segments=by_axis, rmse_deg_driven_axis=driven,
                  closure_max_mm=(closure_max * 1000).tolist(), closure_sample_interval_ms=2,
                  guard_first_stop_s=guard_times, nonfinite_state_samples=nan_samples.tolist(),
                  recorded_pd_max_error_nm=pd_error, physics_steps=4 * nsteps * round(CONTROL_DT / PHYSICS_DT),
                  numerical_pass=bool(max(closure_max) < .0005 and not nan_samples.any() and not any(
                      x is not None for x in guard_times)))
    if stage == 2:
        result['frequency_response'] = frequency_metrics(simulated, real, t)
    return result


def gpu_validate(output, asset, pose, response, models, low, high, low_t, low_q, high_t, high_q):
    import warp as wp
    import mujoco_warp as mw
    wp.config.kernel_cache_dir = str(output / 'warp-cache')
    wp.init()
    cases = {'A_nominal': (XML_PATH, None, 0.), 'B_archived': (asset, models['archived']['parameters'], 0.)}
    cases.update({f'C_feedback_symmetric_lag_{pct}pct':
                  (asset, models['feedback_symmetric']['parameters'], pct / 100.)
                  for pct in (0, 50, 100)})
    datasets = [('low_heldout_15p5_24p5_s', low, 0, low_t, low_q),
                ('high_5_25_s', high, 2, high_t, high_q)]
    results = {}
    devices = wp.get_cuda_devices()
    for name, (xml, params, fraction) in cases.items():
        results[name] = {}
        for label, data, stage, frame_t, frame_q in datasets:
            _, _, _, _, orientation, _ = replay_inputs(data, stage, frame_t, frame_q, pose)
            model = fixed_model(xml, params, orientation[0, 0])
            if not devices:
                results[name][label] = dict(status='blocked_no_cuda_device')
                continue
            results[name][label] = gpu_replay(wp, mw, pose, model, params, data, stage, frame_t, frame_q, response, fraction)
            print('GPU', name, label, results[name][label]['rmse_deg_driven_axis'], flush=True)
    return dict(status='executed' if devices else 'blocked_no_cuda_device',
                backend='MuJoCo Warp CUDA', devices=[str(d) for d in devices], cases=results,
                physics_dt_s=PHYSICS_DT, control_dt_s=CONTROL_DT,
                detail=None if devices else 'Warp CUDA error 100: no CUDA-capable device is detected. No CPU rollout substituted.',
                high_frequency_independence='Independent capture for spring/hip mechanics. Pooled actuator timing includes this capture.')


def plot_response(path, timing_result, gpu):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout='constrained')
    f = np.linspace(.1, 5, 300)
    for joint, item in timing_result.items():
        p = item['pooled']
        transfer = p['gain'] * np.exp(-2j*np.pi*f*p['delay_ms']*.001) / (1 + 2j*np.pi*f*p['tau_ms']*.001)
        axes[0].plot(f, np.angle(transfer, deg=True), label=joint)
    axes[0].set(xlabel='Frequency (Hz)', ylabel='Request → feedback phase (deg)', title='Measured motor response fit')
    axes[0].legend()
    for ax, title, field in zip(axes[1:], ('High-frequency swing amplitude', 'High-frequency fundamental phase'),
                                ('amplitude_ratio', 'phase_deg')):
        ax.set(title=title, xlabel='Band center (Hz)', ylabel='Sim / real' if field == 'amplitude_ratio' else 'Sim − real (deg)')
        for name, case in gpu['cases'].items():
            bands = case['high_5_25_s'].get('frequency_response')
            if bands is None:
                continue
            for j, joint in enumerate(HIPS):
                ax.plot([2.5, 3.5, 4.5], [b[field] for b in bands[joint]], '.-', alpha=.65,
                        label=name if j == 0 else None)
        if gpu['status'] == 'executed':
            ax.axhline(1 if field == 'amplitude_ratio' else 0, color='gray', linewidth=1)
            ax.legend(fontsize=6)
        else:
            ax.text(.5, .5, 'CUDA unavailable\nGPU replay not measured', ha='center', va='center', transform=ax.transAxes)
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for filename in ('hip_spring_sysid.json', 'hip_spring_freq_response.png', 'hip_inverse_archived_xml_mesh_paths.xml'):
        if (out / filename).exists():
            raise FileExistsError(out / filename)

    verified_path = ARCHIVE / 'verified-inputs.npz'
    archived_params = ARCHIVE / 'parameters.json'
    low_audit, high_audit = LOW.with_name('report.json'), HIGH.with_name('report.json')
    config_meta = [LOW.parents[1] / 'meta.json', PACE / '20261109-small-high-usb-01/meta.json']
    inputs = {str(path): sha(path) for path in [LOW, HIGH, HIGH_FIXTURE, STATIC / 'summary.json',
                                               ASSET, CONFIG, XML_PATH, verified_path, archived_params,
                                               low_audit, high_audit, *config_meta]}
    for meta_path in config_meta:
        metadata = read_json(meta_path)
        for key, source in [('model', ASSET), ('machine_config', CONFIG)]:
            if metadata[key]['sha256'] != inputs[str(source)]:
                raise ValueError(f'{meta_path}: archived {key} does not match recorded identity')
    for mesh in ET.parse(ASSET).findall('./asset/mesh'):
        path = XML_PATH.parent.parent / 'meshes' / mesh.get('file')
        inputs[str(path)] = sha(path)
    low, high, verified, fixture = map(npz, (LOW, HIGH, verified_path, HIGH_FIXTURE))
    if any(not np.array_equal(values, verified[key]) for key, values in low.items()):
        raise ValueError('Low-frequency pairs differ from archived raw-verified samples')
    high_report = read_json(HIGH.parents[1] / 'gpu-replay/report.json')
    if high_report['paired_npz_sha256'] != inputs[str(HIGH)] or not read_json(high_audit)['complete_independent_sequence']:
        raise ValueError('High-frequency data differs from the archived verified capture')
    inputs[str(HIGH.parents[1] / 'gpu-replay/report.json')] = sha(HIGH.parents[1] / 'gpu-replay/report.json')
    timed = timing(low, high)
    print('Hip motor timing fitted', flush=True)
    asset = out / 'hip_inverse_archived_xml_mesh_paths.xml'
    model_tree(ASSET).write(asset, encoding='unicode')
    loads = refit.Loads(asset, CONFIG)
    reference = loads.model.dof_armature[loads.mv].copy()
    dynamic = []
    for axis, joint in enumerate(HIPS):
        ix = segment(low, 0, axis)[::5]
        bt = low['board_ns'][ix] * 1e-9
        frames, ft = verified['frames'], verified['ft']
        wheel = np.column_stack([np.interp(bt, ft, col) for col in frames[:, 18:20].T]) * loads.pose.sign[4:]
        dynamic.append(inverse_rows(loads, low['q_firmware'][ix], quaternion_at(bt, ft, frames[:, 22:26]),
                                    {key: low[key + '_firmware'][ix] for key in ('request', 'feedback')},
                                    .01, np.arange(len(ix)) * .01, wheel))
        print('Low-frequency inverse loads', joint, flush=True)
    d = {key: np.concatenate([x[key] for x in dynamic]) for key in dynamic[0]}
    static = static_rows(loads, inputs)
    models = {'archived': {'parameters': read_json(archived_params)}}
    for source in ('request', 'feedback'):
        for symmetric in (False, True):
            label = source + ('_symmetric' if symmetric else '_per_side')
            models[label] = identify(d, static, reference, source, symmetric)
            print(label, models[label]['parameters'], flush=True)
    for model in models.values():
        model['inverse_metrics'] = inverse_metrics(model['parameters'], d, static, reference)
    right = right_validation(loads, models, reference, inputs)
    walk = walk_residual(models['feedback_symmetric']['parameters'], inputs)
    gpu = gpu_validate(out, asset, loads.pose, timed, models, low, high, verified['ft'], verified['frames'][:, 22:26],
                       fixture['board_s'], fixture['quaternion_wxyz'])
    result = dict(hip_order=list(HIPS), motor_timing=timed, inverse_models=models, right_length_holdout=right,
                  walk6838_static=walk, gpu_validation=gpu, inputs_sha256=inputs,
                  inverse_nominal_armature_kg_m2=reference.tolist(), inverse_static_points=len(static['v']),
                  inverse_motion_fit_window_s=[5.5, 14.5], inverse_motion_holdout_window_s=[15.5, 24.5],
                  inverse_max_closure_m=loads.max_closure, inverse_max_virtual_work_error=loads.max_virtual_work,
                  spring_compression_range_mm=[(1000*d['compression'].min(0)).tolist(),
                                               (1000*d['compression'].max(0)).tolist()],
                  caveats=['Feedback is driver telemetry on the state clock and already follows the request. No second 12–15 ms shift was applied.',
                           'Delay + tau is low-frequency group delay, not a separated forward plant/sensor measurement.',
                           'F5 is force at 5 mm compression; 600 N is a fit bound, not a hardware measurement.',
                           'The fitted absolute hip armature is conditional on CAD inertia, numerical differentiation and the fitting window.',
                           'Static points constrain torque outside the fitted stiction interval, with every second pose held out.'],
                  rl_training_runs=0, optimizer_updates=0)
    write_json(out / 'hip_spring_sysid.json', result)
    plot_response(out / 'hip_spring_freq_response.png', timed, gpu)


if __name__ == '__main__':
    main()
