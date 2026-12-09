"""Fit and freeze PACE candidates on the six Fit windows only."""
import copy
import json
from unittest.mock import patch

import numpy as np
import torch

from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    H7_ORDER, audit_frozen, load_frozen, parser, sha, write_json,
)
from scripts.agent.real2sim.id_walk6838_pace_2_baseline import (
    PARAMETERS_P1, PARAMETERS_P2, Replay, TRACE, Windows, make_model,
    nominal_parameters, summarize, window_split,
)

P1_BOUNDS = np.array([[.008, .095]] * 4 + [[0., .9]] * 4 + [[0., 1.4]] * 4
                     + [[-.07, .07]] * 4 + [[0., 20.]])
P2_BOUNDS = np.array([[-40., 40.], [.6, 1.5], [.5, 1.6], [.8, 1.2],
                      [-.035, .035], [-.03, .03], [.8, 1.2]])
P1_NAMES = [f'{axis}.{kind}' for kind in PARAMETERS_P1 for axis in H7_ORDER[:4]] + ['delay_ms']
P2_NAMES = list(PARAMETERS_P2)
SEEDS = (6838, 20261205)


def read_json(path):
    return json.loads(path.read_text())


def reflect(x):
    return 1. - abs(1. - x % 2.)


class CMA:
    """Bounded, full covariance CMA-ES in normalized coordinates."""
    def __init__(self, start, population, sigma, seed):
        self.rng = np.random.default_rng(seed)
        self.mean = start.copy()
        self.sigma = sigma
        self.d = n = len(start)
        self.pop = population
        self.mu = population // 2
        self.w = np.log(self.mu + .5) - np.log(np.arange(1, self.mu+1))
        self.w /= self.w.sum()
        effective = 1. / (self.w @ self.w)
        self.cc = (4. + effective/n) / (n + 4. + 2.*effective/n)
        self.cs = (effective + 2.) / (n + effective + 5.)
        self.c1 = 2. / ((n + 1.3)**2 + effective)
        self.cmu = min(1.-self.c1, 2.*(effective-2.+1./effective) / ((n+2.)**2+effective))
        self.damps = 1. + 2. * max(0., np.sqrt((effective - 1.) / (n + 1.))-1.) + self.cs
        self.expected_norm = np.sqrt(n) * (1.-1./(4.*n)+1./(21.*n*n))
        self.effective = effective
        self.c = np.eye(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.gen = 0

    def ask(self):
        values, vectors = np.linalg.eigh(self.c)
        self.roots = np.sqrt(values.clip(1e-12))
        self.axes = vectors
        z = self.rng.normal(size=(self.pop, self.d))
        candidates = reflect(self.mean + self.sigma * (z * self.roots) @ vectors.T)
        candidates[0] = self.mean.clip(0, 1)
        return candidates

    def tell(self, candidates, scores):
        elite = candidates[np.argsort(scores, kind='stable')[:self.mu]]
        steps = (elite - self.mean) / self.sigma
        move = self.w @ steps
        self.mean += self.sigma * move
        inverse = (self.axes / self.roots) @ self.axes.T
        self.ps = (1.-self.cs)*self.ps + np.sqrt(self.cs*(2.-self.cs)*self.effective) * (inverse @ move)
        norm = np.linalg.norm(self.ps)
        self.gen += 1
        correct = np.sqrt(1.-(1.-self.cs)**(2*self.gen))
        hsig = norm / correct / self.expected_norm < 1.4 + 2./(self.d+1.)
        self.pc = (1.-self.cc) * self.pc + hsig * np.sqrt(self.cc*(2.-self.cc)*self.effective) * move
        stale = (1.-hsig)*self.cc*(2.-self.cc)
        self.c = ((1.-self.c1-self.cmu+self.c1*stale)*self.c +
                  self.c1*np.outer(self.pc, self.pc) + self.cmu * (steps.T * self.w) @ steps)
        self.c = .5 * (self.c + self.c.T)
        self.sigma *= np.exp(self.cs/self.damps * (norm/self.expected_norm - 1.))


def decode(x, base, delay_mode, extension=False):
    params = copy.deepcopy(base)
    if extension:
        params['extra'] = dict(zip(PARAMETERS_P2, x.tolist(), strict=True))
    else:
        params.update({name: x[i*4:i*4+4].tolist() for i, name in enumerate(PARAMETERS_P1)})
        tick = 5. if delay_mode == 'command' else 1.
        params.update(delay_mode=delay_mode, delay_ms=tick * round(x[-1] / tick))
    return params


def encode(params, extension):
    if extension:
        return np.array([params['extra'][key] for key in PARAMETERS_P2])
    return np.concatenate([*(params[key] for key in PARAMETERS_P1), [params['delay_ms']]])


def objective(inputs, trace, rejected):
    # Time-weighted PACE angle loss, four axes. Added terms are scaled in radians.
    mask = inputs.valid[:, None, :]
    hip = trace[..., TRACE['hip']] - inputs.real['hip'][:, None]
    raw_tilt = trace[..., TRACE['roll_pitch']] - inputs.real['roll_pitch'][:, None]
    tilt = (raw_tilt + np.pi) % (2*np.pi) - np.pi
    wheel = trace[..., 8:10] - inputs.real['velocity'][:, None, :, 4:]
    linear = .025 * np.square(tilt).sum(axis=-1) + .0000125 * np.where(
        inputs.wheel_sat[:, None], 0., wheel**2).sum(axis=-1)
    angle_loss = np.sum(np.where(mask, np.square(hip).sum(axis=-1), 0.), axis=(0, 2)) / mask.sum()
    tilt_wheel_loss = np.sum(np.where(mask, linear, 0.), axis=(0, 2)) / mask.sum()
    fall = (np.abs(trace[..., TRACE['roll_pitch']]).max(axis=-1) > np.pi/3.) | (trace[..., 37] < .09)
    knee = (trace[..., 39] > .010)
    closure = (trace[..., 38] > .02)
    failed = ((fall | knee | closure) & mask).any(axis=0) | rejected
    constraints = dict(failed_windows=failed.sum(axis=1), falls=(fall & mask).any(axis=0).sum(axis=1),
                       knee=(knee & mask).any(axis=0).sum(axis=1),
                       closure=(closure & mask).any(axis=0).sum(axis=1), rejected=rejected.sum(axis=1))
    score = angle_loss + tilt_wheel_loss + 10. * constraints['failed_windows']
    return score, dict(pace_rad2=angle_loss, regularizer_rad2=tilt_wheel_loss, **constraints)


def fitted_run(replay, base, delay_mode, generations, seed, extension, nominal_cost, progress, out, resume_key):
    bounds = P2_BOUNDS if extension else P1_BOUNDS
    low, high = bounds.T
    width = high - low
    start = (encode(base, extension)-low) / width
    if not extension:
        start[-1] = .25 if seed == SEEDS[0] else .65
        start[4:12] = .12 if seed == SEEDS[0] else .26
    opt = CMA(start, replay.population, .22 if extension else .24, seed)
    best = dict(score=None)
    log = []
    audit = {}
    first = 0
    if resume_key in progress:
        past = progress[resume_key]
        assert past['generations_requested'] == generations and past['population'] == replay.population
        best, log, audit = past['best'], past['generations'], past['audit']
        first = len(log)
        opt.rng.bit_generator.state = past['rng']
        for field in ('mean', 'c', 'ps', 'pc'):
            setattr(opt, field, np.asarray(past['opt'][field]))
        opt.sigma, opt.gen = past['opt']['sigma'], first
    for generation in range(first, generations):
        x = opt.ask()
        candidates = [decode(low + row*width, base, delay_mode, extension) for row in x]
        if generation == 0:
            # Compare the parent in the same GPU batch, and keep it when the extension fails.
            x[-1] = (encode(base, extension)-low) / width
            candidates[-1] = base
        modes = ('A', 'B') if extension else ('A',)
        scores, components = {}, {}
        for mode in modes:
            t, rejected, check = replay.simulate(candidates, mode)
            scores[mode], components[mode] = objective(replay.inputs, t, rejected)
            audit[mode] = dict(pd_max_recompute_error_Nm=max(check['pd_max_recompute_error_Nm'],
                audit.get(mode, {}).get('pd_max_recompute_error_Nm', 0.)), no_warp_overflow=True,
                no_nonfinite_state=True)
        if extension:
            total = .5 * (scores['A'] / nominal_cost['A'] + scores['B'] / nominal_cost['B'])
        else:
            total = scores['A']
        index = int(np.argmin(total))
        item = dict(score=float(total[index]), parameters=candidates[index],
                    costs={mode: float(scores[mode][index]) for mode in modes},
                    metrics={mode: {key: value[index].item() for key, value in components[mode].items()}
                             for mode in modes})
        if best['score'] is None or item['score'] < best['score']:
            best = item
        opt.tell(x, total)
        log.append(dict(generation=generation+1, best_batch=item['score'], best_total=best['score'],
                        median=float(np.median(total)), sigma=float(opt.sigma)))
        progress[resume_key] = dict(best=best, generations=log, audit=audit, generations_requested=generations,
                                    population=replay.population, rng=opt.rng.bit_generator.state,
                                    opt={key: getattr(opt, key).tolist() for key in ('mean', 'c', 'ps', 'pc')}
                                    | {'sigma': opt.sigma})
        temp = out / 'fit_progress.tmp'
        write_json(temp, progress)
        temp.replace(out / 'fit_progress.json')
        print(f'{resume_key} {generation+1}/{generations} best={best["score"]:.5f}', flush=True)
    return dict(seed=seed, best=best, generations=log, audit=audit)


def local_residual(inputs, trace):
    hip = trace[..., TRACE['hip']] - inputs.real['hip'][:, None]
    tilt = (trace[..., TRACE['roll_pitch']] - inputs.real['roll_pitch'][:, None] + np.pi) % (2*np.pi) - np.pi
    wheel = np.where(inputs.wheel_sat[:, None], 0., trace[..., 8:10] - inputs.real['velocity'][:, None, :, 4:])
    residual = np.concatenate((hip, np.sqrt(.025)*tilt, np.sqrt(.0000125)*wheel), axis=-1)
    return residual.swapaxes(1, 2)[inputs.valid].transpose(1, 0, 2).reshape(trace.shape[1], -1)


def assess_local(replay, params, extension=False, seeds=(), modes=('A',)):
    bounds = P2_BOUNDS if extension else P1_BOUNDS
    names = P2_NAMES if extension else P1_NAMES
    low, high = bounds.T
    width = high - low
    x = encode(params, extension)
    nominal = encode(nominal_parameters(replay.model), extension)
    # Relative perturbation about the current value, using 5% of the range near zero.
    nominal_step = np.where(abs(x) >= .05*width, .05*abs(x), .05*width)
    discrete_tick = 5. if params['delay_mode'] == 'command' else 1.
    if not extension:
        nominal_step[-1] = max(nominal_step[-1], discrete_tick)
    values = [params]
    pairs = []
    for i in range(len(x)):
        positions = []
        for sign in (-1, 1):
            trial = x.copy()
            trial[i] = np.clip(x[i]+sign*nominal_step[i], low[i], high[i])
            item = decode(trial, params, params['delay_mode'], extension)
            positions.append(encode(item, extension)[i])
            values.append(item)
        pairs.append(positions)
    results, rejections, failures = {mode: [] for mode in modes}, {mode: [] for mode in modes}, {mode: [] for mode in modes}
    for start in range(0, len(values), replay.population):
        batch = values[start:start+replay.population]
        count = len(batch)
        batch = batch + [params] * (replay.population - count)
        for mode in modes:
            trace, rejected, _ = replay.simulate(batch, mode)
            results[mode].extend(local_residual(replay.inputs, trace)[:count])
            rejections[mode].extend(rejected.any(axis=1)[:count])
            _, components = objective(replay.inputs, trace, rejected)
            failures[mode].extend(components['failed_windows'][:count])
    residual = np.concatenate([np.asarray(results[mode]) for mode in modes], axis=1)
    pairs = np.asarray(pairs)
    span = (pairs[:, 1] - pairs[:, 0])
    assert np.all(span > 0.)
    jac = (residual[2::2] - residual[1::2]) / (span / width)[:, None]
    fim = jac @ jac.T / residual.shape[1]
    eig, vectors = np.linalg.eigh(fim)
    eig = eig.clip(0.)
    diag = np.diag(fim).clip(1e-30)
    correlation = (fim / np.sqrt(diag[:, None]*diag[None, :])).clip(-1, 1)
    weak_indices = np.where(eig < eig[-1] * 1e-3)[0]
    spread = np.ptp(np.array([encode(seed['best']['parameters'], extension) for seed in seeds]), axis=0) / width
    stats = []
    for i, name in enumerate(names):
        related = np.argsort(abs(correlation[i]))[::-1]
        related = [j for j in related if j != i]
        weak_loading = float(np.sum(vectors[i, weak_indices]**2))
        changed_fail = any(failures[mode][2*i+j] != failures[mode][0] for mode in modes for j in (1, 2))
        bad = any(rejections[mode][2*i+j] for mode in modes for j in (1, 2))
        max_pair_corr = abs(correlation[i, related[0]])
        at_bound = min((x[i]-low[i])/width[i], (high[i]-x[i])/width[i]) < .03
        classification = 'locally sensitive with consistent seeds'
        if bad or changed_fail:
            classification = 'nonsmooth near failure or invalid initialization'
        elif not extension and i == len(x)-1:
            classification = 'discrete delay profile; timing path and value confounded'
        elif spread[i] > .20 or weak_loading > .25 or max_pair_corr > .85 or at_bound:
            classification = 'weakly constrained or coupled'
        stats.append(dict(parameter=name, nominal=float(nominal[i]), candidate=float(x[i]),
                          perturbation_minus=float(pairs[i, 0]), perturbation_plus=float(pairs[i, 1]),
                          scaled_sensitivity_rms=float(np.sqrt(diag[i])),
                          seed_spread_fraction_of_bounds=float(spread[i]), at_bound=bool(at_bound),
                          weak_subspace_loading=weak_loading, classification=classification,
                          most_correlated=names[related[0]], correlation=float(correlation[i, related[0]])))
    return dict(method='Residual Jacobian in normalized bounds units. J^T J divided by number of scalar residuals; no noise model. Delay uses one resolvable step. Contact or failure transitions are flagged.',
                modes=list(modes), eigenvalues=eig.tolist(), numerical_rank_relative_1e3=int((eig >= eig[-1] * 1e-3).sum()),
                dimension=len(names), condition_number=float(eig[-1]/eig[0]) if eig[0] > 0. else None,
                parameters=stats, weakest_directions=[dict(zip(names, vectors[:, j].tolist())) for j in range(min(3, len(names)))])


def main():
    p = parser(__doc__)
    p.add_argument('--population', type=int, default=14)
    p.add_argument('--p1-generations', type=int, default=10)
    p.add_argument('--p2-generations', type=int, default=8)
    args = p.parse_args()
    out = args.output
    assert args.population >= 6 and min(args.p1_generations, args.p2_generations) >= 2
    baseline = read_json(out / 'stage2_baseline.json')
    assert baseline['weight_tensors_unchanged'] and not baseline['fit_only']
    windows = read_json(out / 'window_split.json')['windows']
    assert windows == window_split()
    inputs = Windows(out, [w for w in windows if w['part'] == 'fit'])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    policy, control, before = load_frozen('cuda:0')
    progress_path = out / 'fit_progress.json'
    progress = read_json(progress_path) if progress_path.exists() else {}
    nominal = nominal_parameters(make_model(.001))
    p1 = {}
    assert nominal == baseline['baseline_parameters']
    with patch('torch.optim.Adam.step', side_effect=AssertionError('Frozen policy')) as guard:
        replay = Replay(inputs, args.population, .001, policy, control)
        for mode in ('command', 'torque'):
            seeds = [fitted_run(replay, nominal, mode, args.p1_generations, seed, False, None, progress,
                                out, f'P1_{mode}_{seed}') for seed in SEEDS]
            p1[mode] = dict(seeds=seeds, chosen=min(seeds, key=lambda item: item['best']['score'])['best'])
        p1_option = min(p1, key=lambda key: p1[key]['chosen']['score'])
        parent = p1[p1_option]['chosen']['parameters']
        p1_path = out / 'p1_frozen.json'
        freeze = dict(parameters={key: p1[key]['chosen']['parameters'] for key in p1},
                      fit_scores={key: p1[key]['chosen']['score'] for key in p1}, parent_for_p2=p1_option)
        if p1_path.exists():
            assert read_json(p1_path) == freeze
        else:
            write_json(p1_path, freeze)
        frozen_sha = sha(p1_path.read_bytes())
        scores_parent = {'A': p1[p1_option]['chosen']['score']}
        trace, rejected, _ = replay.simulate([parent] * replay.population, 'B')
        scores_parent['B'] = float(objective(inputs, trace, rejected)[0][0])
        seeds = [fitted_run(replay, parent, p1_option, args.p2_generations, seed, True, scores_parent,
                            progress, out, f'P2_{seed}') for seed in SEEDS]
        p2 = dict(seeds=seeds, chosen=min(seeds, key=lambda item: item['best']['score'])['best'],
                  parent=p1_option, parent_costs=scores_parent)
        assert sha(p1_path.read_bytes()) == frozen_sha
        choices = {f'P1_{key}': value['chosen']['parameters'] for key, value in p1.items()}
        choices['P2'] = p2['chosen']['parameters']
        write_json(out / 'candidates_frozen.json', dict(nominal=nominal, **choices, p1_sha256=frozen_sha))
        print('Candidates frozen. Running Fit-only local sensitivity.', flush=True)
        for mode in p1:
            p1[mode]['local_sensitivity'] = assess_local(replay, choices[f'P1_{mode}'], seeds=p1[mode]['seeds'])
        p2['local_sensitivity'] = assess_local(replay, choices['P2'], True, p2['seeds'], ('A', 'B'))
        results = {}
        for mode in ('A', 'B'):
            names = ['nominal', *choices]
            trace, rejected, audit = replay.simulate([nominal, *choices.values()]
                                                     + [nominal] * (replay.population-len(names)), mode)
            results[mode] = {name: dict(windows=summarize(inputs, trace[:, i], rejected[i]),
                                        objective=float(objective(inputs, trace[:, i:i+1], rejected[i:i+1])[0][0]))
                             for i, name in enumerate(names)}
            results[mode]['invariants'] = audit
        invariant = audit_frozen(policy, before, guard)
    write_json(out / 'stage3_fit.json', dict(
        **invariant, seeds=list(SEEDS), population=args.population, p1_generations=args.p1_generations,
        p2_generations=args.p2_generations, fitted_windows=[w['id'] for w in inputs.windows],
        pd_gains=[20, 1, .1], p1_parameter_names=P1_NAMES, p1_bounds=P1_BOUNDS.tolist(),
        p2_parameter_names=P2_NAMES, p2_bounds=P2_BOUNDS.tolist(), p1=p1, p2=p2, fit_results=results,
        p1_frozen_sha256=frozen_sha, delay_scopes='Shared across four hips only. Wheels retain their mech and torque timing. Command delays snap to 5 ms PD ticks; torque delays use 1 ms integration ticks.',
        scoring='PACE four-hip mean squared encoder angle sum in radians. Add .025 times roll/pitch squared rad error, .0000125 times unsaturated wheel velocity squared, and 10 per divergent/invalid window. P2 averages A/B loss ratios to its frozen P1 parent.',
        p2_improves_both_modes=all(p2['chosen']['costs'][mode] < scores_parent[mode] for mode in ('A', 'B'))))


if __name__ == '__main__':
    main()
