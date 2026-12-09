"""Audit the static closed-chain load and measured request-to-feedback response."""
import mujoco
import numpy as np
from scipy import signal
from scipy.optimize import least_squares

from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force
from ct_mjlab.envs.chuanliantui.model import _SIDES, closed_chain_residual
from scripts.agent.real2sim.replay_usb_pd_targets import PoseSolver
from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    H7_ORDER, NET_ORDER, SIGN, load_prepared, parser, write_json,
)

FIT = [(1.5, 4.5), (7.5, 11.), (14., 17.), (17., 20.5), (20.5, 23.5), (31., 34.5)]
HOLDOUT = [(4.5, 7.5), (11., 14.), (23.5, 26.5), (26.5, 30.5), (35.5, 39.), (40., 43.5)]
STRESS = [(43.5, 45.4)]
WHEELS = ('lfwheel', 'rfwheel')
SPRINGS = ('left_spring2_joint', 'right_spring2_joint')


def dof(model, names):
    return [int(model.joint(name).dofadr[0]) for name in names]


class Geometry:
    def __init__(self):
        self.solver = PoseSolver()
        self.model = self.solver.model
        self.data = self.solver.data
        self.hips = dof(self.model, H7_ORDER[:4])
        self.springs = dof(self.model, SPRINGS)
        self.spring_positions = [self.solver.qaddr[name] for name in SPRINGS]
        self.passive = [i for i in range(6, self.model.nv) if i not in dof(self.model, H7_ORDER)]
        pairs = [pair for _, _, _, _, links, _ in _SIDES for pair in links]
        pairs.extend((side + '_spring_tip', side + '_gas_spring_lower') for side in ('left', 'right'))
        self.closure_sites = [(self.model.site(a).id, self.model.site(b).id) for a, b in pairs]

    def pose(self, hips, quat):
        pos, gap = self.solver.solve(np.r_[hips, 0., 0.][NET_ORDER])
        assert gap < 1e-8, (hips, gap)
        self.data.qpos[:] = pos
        self.data.qpos[3:7] = quat / np.linalg.norm(quat)
        self.data.qvel[:] = 0.
        mujoco.mj_forward(self.model, self.data)
        return self.data.qpos.copy(), gap

    def tangent(self):
        model, data = self.model, self.data
        a = np.empty((3, model.nv))
        b = np.empty_like(a)
        rows = []
        for first, second in self.closure_sites:
            mujoco.mj_jacSite(model, data, a, None, first)
            mujoco.mj_jacSite(model, data, b, None, second)
            rows.append(a - b)
        jac = np.concatenate(rows)
        tangent = np.zeros((model.nv, 4))
        tangent[self.hips] = np.eye(4)
        x, _, rank, singular = np.linalg.lstsq(jac[:, self.passive], -jac[:, self.hips], rcond=None)
        tangent[self.passive] = x
        err = float(abs(jac @ tangent).max())
        assert rank == len(self.passive) and err < 1e-8, (rank, err, singular)
        return tangent

    def static_torque(self):
        model, data = self.model, self.data
        tangent = self.tangent()
        body = model.body('base_link').id
        front = [model.body(name).id for name in WHEELS]
        wheel = data.xpos[front]
        mass = model.body_mass.sum()
        com = data.subtree_com[body]
        weight = mass * -model.opt.gravity[2]
        left_fraction = (com[1] - wheel[1, 1]) / (wheel[0, 1] - wheel[1, 1])
        normal = weight * np.array([left_fraction, 1 - left_fraction]).clip(0, 1)
        external = np.zeros(model.nv)
        for index, force in zip(front, normal, strict=True):
            mujoco.mj_applyFT(model, data, np.array([0., 0., force]), np.zeros(3),
                              data.xpos[index], index, external)
        compression = data.qpos[self.spring_positions].copy()
        spring = gas_spring_force(compression, np.zeros(2))
        spring_tau = spring @ tangent[self.springs]
        no_spring = (data.qfrc_bias - external) @ tangent
        pitch_balance = normal @ wheel[:, 0] - weight * com[0]
        return no_spring - spring_tau, no_spring, spring, compression, pitch_balance


def interval_mask(time, intervals):
    return np.logical_or.reduce([(time >= a) & (time < b) for a, b in intervals])


def static_audit(d, part, geom):
    af = d['feedback_at_control']
    height = d['control_obs'][:, 8] / 5
    time = d['control_s']
    acc_error = abs(np.linalg.norm(d['acc'][af], axis=1) - 1.)
    rate = np.linalg.norm(d['gyro'][af], axis=1)
    hip_speed = abs(d['velocity'][:, :4]).max(axis=1)
    wheel_speed = abs(d['velocity'][:, 4:]).max(axis=1)
    acc_wheel = abs(np.gradient(d['velocity'][:, 4:], time, axis=0)).max(axis=1)
    eligible = d['valid'] & part
    quality = (acc_error < .14) & (rate < .65) & (hip_speed < 3.) & (acc_wheel < 35.)
    rows = []
    for h in (.17648, .18648, .292, .300):
        plateau = eligible & (abs(height - h) <= (.001 if h == .300 else .004))
        candidates = np.flatnonzero(plateau & quality)
        # Limit oversampling of individual holds to at most one sample per 100 ms.
        selected = []
        for i in candidates:
            if not selected or time[i] - time[selected[-1]] >= .1:
                selected.append(i)
        modeled, without, measured, force, slider, pitch, gaps, indices = [], [], [], [], [], [], [], []
        for i in selected:
            _, gap = geom.pose(d['current'][i, :4], d['quat'][af[i]])
            torque, bare, spring, position, moment = geom.static_torque()
            measured.append(d['hip_feedback'][af[i]] * SIGN[:4])
            modeled.append(torque)
            without.append(bare)
            force.append(spring)
            slider.append(position)
            pitch.append(moment)
            gaps.append(gap)
            indices.append(i)
        row = dict(h_cmd_m=h, plateau_frames=int(plateau.sum()), low_motion_frames=len(candidates),
                   independent_samples=len(indices), time_s=time[indices].tolist())
        if indices:
            delta = np.asarray(measured) - modeled
            bare_delta = np.asarray(measured) - without
            row.update(mean_feedback_nm=np.mean(measured, axis=0).tolist(),
                       mean_nominal_nm=np.mean(modeled, axis=0).tolist(),
                       residual_mean_nm=delta.mean(axis=0).tolist(),
                       residual_rmse_nm=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                       rmse_without_spring_nm=np.sqrt(np.mean(bare_delta**2, axis=0)).tolist(),
                       mean_spring_force_N=np.mean(force, axis=0).tolist(),
                       mean_slider_displacement_m=np.mean(slider, axis=0).tolist(),
                       remaining_pitch_moment_rmse_Nm=float(np.sqrt(np.mean(np.square(pitch)))),
                       median_max_wheel_speed_rad_s=float(np.median(wheel_speed[indices])),
                       closure_max_m=max(gaps))
        rows.append(row)
    return rows


def uniform(time, values, start, stop, fs=200.):
    grid = np.arange(start, stop, 1 / fs)
    return np.column_stack([np.interp(grid, time, col) for col in values.T])


def band_response(x, y, bands, fs=200., nperseg=400):
    nperseg = min(nperseg, len(x))
    freq, pxx = signal.welch(x, fs, axis=0, nperseg=nperseg)
    _, pyy = signal.welch(y, fs, axis=0, nperseg=nperseg)
    _, pxy = signal.csd(x, y, fs, axis=0, nperseg=nperseg)
    result = {}
    for lo, hi in bands:
        take = (freq >= lo) & (freq <= hi)
        a, b = pxx[take].sum(axis=0), pyy[take].sum(axis=0)
        reliable = a > 1e-12
        phase = np.angle(pxy[take].sum(axis=0), deg=True)
        coherence = np.abs(pxy[take].sum(axis=0))**2 / np.maximum(a * b, 1e-24)
        result[f'{lo:g}-{hi:g}Hz'] = dict(
            amplitude_ratio=[float(np.sqrt(yv / xv)) if ok else None for xv, yv, ok in zip(a, b, reliable)],
            phase_sim_or_feedback_minus_reference_deg=[float(v) if ok else None for v, ok in zip(phase, reliable)],
            band_coherence=coherence.clip(0, 1).tolist())
    return result


def lag_audit(d, intervals):
    take = d['valid']
    x = np.concatenate((d['request'][take, :4], d['hip_feedback'][d['feedback_at_control'][take]]), axis=1)
    # Preserve contiguous segments so the filter never bridges a cut in the record.
    parts = [uniform(d['control_s'][take], x, lo, hi) for lo, hi in intervals]
    summary = []
    for axis in range(4):
        def pairs(delay, tau):
            for part in parts:
                t = np.arange(len(part)) * .005
                command = np.interp(t - delay, t, part[:, axis])
                if tau > 1e-8:
                    alpha = -np.expm1(-.005/tau)
                    command, _ = signal.lfilter([alpha], [1, alpha - 1], command, zi=[(1-alpha)*command[0]])
                yield command[30:], part[30:, axis + 4]

        def residual(p):
            delay, tau, gain, offset = p
            return np.concatenate([gain*u+offset-y for u, y in pairs(delay, tau)])

        hypotheses = [least_squares(residual, [d0, .004, .9, 0.],
                                    bounds=([0., 0., 0., -10.], [.040, .040, 2., 10.]))
                      for d0 in (.005, .015, .025)]
        fit = min(hypotheses, key=lambda p: p.cost)
        delay, tau, gain, offset = fit.x
        scan = []
        for lag_ms in range(0, 41, 5):
            a, b = map(np.concatenate, zip(*pairs(lag_ms * .001, 0.)))
            scan.append(dict(delay_ms=lag_ms, rmse_nm=float(np.sqrt(np.mean((a-b)**2))),
                             corr=float(np.corrcoef(a, b)[0, 1]), amplitude_ratio=float(b.std()/a.std())))
        summary.append(dict(hip=H7_ORDER[axis], delay_ms=1e3*delay, time_constant_ms=1e3*tau, gain=gain,
                            offset_nm=offset, fitted_rmse_nm=float(np.sqrt(np.mean(fit.fun**2))),
                            best_raw_lag=min(scan, key=lambda p: p['rmse_nm']), raw_lag_scan=scan))
    reports = [band_response(x[:, :4], x[:, 4:], [(8, 14)]) for x in parts]
    return dict(segments_s=intervals, axis=summary, empirical_8to14_hz_per_segment=reports)


def coverage(d, intervals):
    time = d['control_s']
    gyro = d['gyro'][d['feedback_at_control'], :1]
    features = np.column_stack((d['current'][:, :4], d['velocity'], gyro))
    rows = []
    for lo, hi in intervals:
        x = uniform(time, features, lo, hi)
        rates = np.gradient(x[:, 4:8], .005, axis=0)
        x = np.column_stack((x, rates))
        freq, power = signal.welch(x, 200., axis=0, nperseg=min(400, len(x)))
        total = power[1:].sum(axis=0)
        rows.append(dict(interval_s=[lo, hi], signal_order=['hip_angle x4', 'hip_speed x4',
                         'wheel_speed x2', 'gyro_x', 'hip_acceleration x4'],
                         peak_to_peak=np.ptp(x, axis=0).tolist(),
                         spectrum_fraction={f'{a:g}-{b:g}Hz': (power[(freq >= a) & (freq <= b)].sum(axis=0)
                             / np.maximum(total, 1e-20)).tolist() for a, b in ((.5, 3), (3, 8), (8, 14), (14, 40))},
                         gyro_x_8to14_rms_rad_s=float(np.sqrt(power[(freq >= 8) & (freq <= 14), 10].sum() * (freq[1]-freq[0]))),
                         gyro_x_8to14_peak_hz=float(freq[(freq >= 8) & (freq <= 14)][np.argmax(power[(freq >= 8) & (freq <= 14), 10])])))
    return rows


def main():
    out = parser(__doc__).parse_args().output
    assert (out / 'stage0_audit.json').exists()
    d = load_prepared(out)
    geom = Geometry()
    fit = interval_mask(d['control_s'], FIT)
    write_json(out / 'stage1_precheck.json', dict(
        static_selection=dict(acceleration_norm_error_g=.14, gyro_norm_rad_s=.65,
                              max_hip_speed_rad_s=3., max_wheel_accel_rad_s2=35., sample_spacing_s=.1),
        static_hypotheses='Nominal weight, quasi-static vertical support split from the lateral COM and wheel centers. No measured wheel loads or tangential force. Remaining pitch moment identifies violations of equilibrium.',
        static_fit_only=static_audit(d, fit, geom),
        static_full_record_descriptive=static_audit(d, np.ones(len(fit), dtype=bool), geom),
        round_trip='Request-to-feedback delay includes outbound execution, motor response, feedback sampling and transport. Treat observed lag as an upper-bound reference for forward latency.',
        fit_only_latency=lag_audit(d, FIT),
        full_record_latency=lag_audit(d, [(0.05, 45.45)]),
        low_regime_latency=lag_audit(d, [(.05, 15.), (30., 43.5)]),
        high_regime_latency=lag_audit(d, [(15., 30.)]),
        fit_only_coverage=coverage(d, FIT),
        regimes_description=coverage(d, [(.05, 15.), (15., 30.), (30., 43.5)])))
    print(out / 'stage1_precheck.json', flush=True)


if __name__ == '__main__':
    main()
