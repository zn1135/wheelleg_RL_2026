"""Fit spring-assist corrections to 6120 joint angles with fixed SYSID feedback."""
import argparse
import importlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.closed_loop_hold import physical_state
from scripts.agent.wheelleg_2027.compare_spring_resistance import interp, make_fixture
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_pace_40nm import SIDES, sha
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission


JOINTS = ('lf0', 'lf00', 'rf0', 'rf00')
DIRECTIONS = ('retract', 'extend')
DT = .001
DELTA_BOUND_N = 100.
LENGTH_BOUND_M = (.15, .32)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def geometry(model, cases, inputs):
    solver = StaticGeometry()
    grid = np.linspace(.135, .355, 45)
    transforms = []
    for length in grid:
        angles = angles_at(length, 0.)
        row = []
        for side in SIDES:
            solver.solve(side, angles)
            row.append(transmission(solver.model, solver.data, side, angles))
        transforms.append(row)
    q_addresses = [int(solver.model.joint(model.joint(j).name).qposadr[0]) for j in range(model.njnt)]
    positions, velocities, keep, excluded = [], [], [], []
    for i, case in enumerate(cases):
        qpos = solver.baseline.copy()
        qvel = np.zeros(solver.model.nq)
        limits = []
        for side, hip, angles, omega in zip(SIDES, ('lf', 'rf'), inputs['angle'][i, 0].reshape(2, 2),
                                             inputs['velocity'][i, 0].reshape(2, 2)):
            solved = solver.solve(side, angles)
            limits.extend(solved['limits'])
            names = [hip+n for n in ('0', '00', '1', '01', '02', '03')] + [side+n for n in ('_spring1_joint', '_spring2_joint')]
            ids = [int(solver.model.joint(n).qposadr[0]) for n in names]
            qpos[ids] = solver.data.qpos[ids]
            eps = 1e-4
            solver.solve(side, angles + eps * omega, solved['q'])
            ahead = solver.data.qpos[ids].copy()
            solver.solve(side, angles - eps * omega, solved['q'])
            qvel[ids] = (ahead - solver.data.qpos[ids]) / (2 * eps)
        if limits:
            excluded.append(dict(case, limits=limits))
            continue
        keep.append(i)
        positions.append(qpos[q_addresses])
        velocities.append(qvel[q_addresses])
    for name, values in inputs.items():
        inputs[name] = values[keep]
    inputs.update(qpos=np.array(positions), qvel=np.array(velocities))
    return [cases[i] for i in keep], excluded, grid, np.array(transforms)


def controller(angle, velocity, swing_history, history_valid, length_target, integrate, integral, valid, last):
    # 理想五连杆在 14～33 cm 使用对称支路。长度和摆角均由模拟编码器反馈计算。
    alpha = .5 * (angle[:, :, 0] - angle[:, :, 1] + np.pi)
    along = .21 * alpha.cos()
    triangle = (.25**2 - (.21 * alpha.sin()).square()).clamp_min(1e-10).sqrt()
    length = along + triangle
    half_arm = -.105 * alpha.sin() * (1 + along / triangle)
    radial = torch.stack((half_arm, -half_arm), dim=-1)
    e = (.5 * angle.sum(2) + np.pi) % (2 * np.pi) - np.pi
    e_v = (22.5 * e + torch.where(history_valid[:, None], 7.5 * (e - swing_history[0]), 0.)).clamp(-10, 10)
    e_v = e_v + .5 * velocity.sum(2)
    swing = (2.5 * e_v + torch.where(history_valid[:, None], 2.5 * (e_v - swing_history[1]), 0.)).clamp(-40, 40)
    error = length_target - length
    pd = 20000 * error - 75 * (radial * velocity).sum(2)
    delta = torch.where(integrate[:, None], 40 * error, 0.)
    draft = radial * (pd + integral + delta)[:, :, None] - .5 * swing[:, :, None]
    accept = ~((draft.abs() > 40) & (draft * radial * delta[:, :, None] > 0)).any(2)
    integral = torch.where(valid[:, None] & accept, integral + delta, integral)
    request = (radial * (pd + integral)[:, :, None] - .5 * swing[:, :, None]).clamp(-40, 40)
    return torch.where(valid[:, None, None], request, last), integral, (e, e_v)


class Replay:
    def __init__(self, model, inputs, cases, grid, mapping, population, substeps, spring, resistance):
        import mujoco_warp as mw
        import warp as wp

        self.wp, self.mw = wp, mw
        self.model, self.substeps = model, substeps
        self.population, self.count = population, len(cases)
        self.worlds = population * self.count
        self.gm = mw.put_model(model)
        self.gd = mw.put_data(model, mujoco.MjData(model), nworld=self.worlds, nconmax=16, njmax=128)
        self.q, self.v, self.ctrl = [wp.to_torch(field) for field in (self.gd.qpos, self.gd.qvel, self.gd.ctrl)]
        self.external = wp.to_torch(self.gd.qfrc_applied)
        self.actuator_force = wp.to_torch(self.gd.actuator_force)
        self.lookup = spring.GasSpringLookup(model, self.q.device, prefix='', with_extensions=True)
        self.resistance = resistance.LeftHipResistance(model, self.q.device, self.worlds, prefix='')
        self.spring_limit = spring.FORCE_LIMIT_N
        self.active = [int(model.joint(name).dofadr[0]) for name in JOINTS]
        self.hip_q = [int(model.joint(name).qposadr[0]) for name in JOINTS[::2]]
        self.knee_v = [int(model.joint(name).dofadr[0]) for name in ('lf1', 'rf1')]
        self.knee_limits = self.tensor(np.stack([model.joint(name).range for name in ('lf1', 'rf1')]))
        self.motors = [model.actuator(name+'_motor').id for name in JOINTS]
        self.spring_ids = [model.actuator(side+'_gas_spring_motor').id for side in SIDES]
        self.grid, self.mapping = self.tensor(grid), self.tensor(mapping)
        self.initial_q, self.initial_v = [self.tile(inputs[key]) for key in ('qpos', 'qvel')]
        self.initial_i = self.tile(inputs['initial_i'])
        self.initial_history = self.tile(inputs['history']).unbind(2)
        self.initial_angle = self.tile(inputs['angle'][:, 0]).reshape(self.worlds, 2, 2)
        self.initial_torque = self.tile(inputs['initial_torque']).reshape(self.worlds, 2, 2)
        self.initial_direction = self.tile([c['direction'] == 'extend' for c in cases], torch.bool)
        self.data = {key: self.tile(np.swapaxes(inputs[key], 0, 1), kind, axis=1) for key, kind in
                     (('target', torch.float32), ('phases', torch.int64), ('ages', torch.float32),
                      ('valid', torch.bool), ('angle', torch.float32), ('observed', torch.bool))}
        self.ages = torch.round(self.data['ages'] / 1000).long().reshape(-1, self.worlds, 2, 2).clamp(0, 5)
        self.world_index = torch.arange(self.worlds, device=self.q.device)[:, None, None]
        self.side_index = torch.arange(2, device=self.q.device)[None, :, None]
        self.hip_index = torch.arange(2, device=self.q.device)[None, None, :]
        self.site_ids = [model.site(f'{side}_{name}').id for side in SIDES for name in
                         ('rear_pin1', 'front_pin1', 'rear_pin2', 'front_pin2', 'spring_tip', 'gas_spring_lower')]
        self.q.copy_(self.initial_q)
        mw.forward(self.gm, self.gd)
        with wp.ScopedCapture() as capture:
            mw.step(self.gm, self.gd)
        self.graph = capture.graph

    def tensor(self, value, kind=torch.float32):
        return torch.as_tensor(value, dtype=kind, device=self.q.device)

    def tile(self, value, kind=torch.float32, axis=0):
        return self.tensor(np.repeat(value, self.population, axis=axis), kind)

    def simulate(self, candidate, save=False):
        wc = self.worlds
        self.q.copy_(self.initial_q)
        self.v.copy_(self.initial_v)
        self.gd.time.zero_()
        self.gd.qacc_warmstart.zero_()
        self.ctrl.zero_()
        self.external.zero_()
        self.mw.forward(self.gm, self.gd)
        lookup, resistance = self.lookup, self.resistance
        resistance.extending.copy_(self.initial_direction)
        right = self.initial_direction.clone()
        position_history = self.initial_angle.repeat(6, 1, 1, 1)
        velocity = physical_state(self.q, self.v, lookup, self.hip_q, self.active[::2], self.knee_v)[4]
        velocity_history = velocity.repeat(6, 1, 1, 1)
        integral, swing_history = self.initial_i, self.initial_history
        history_valid = torch.ones_like(right)
        last = self.initial_torque
        adjustment = self.tensor(np.tile(np.reshape(candidate, (-1, 2, 2, 2)), (self.count, 1, 1, 1)))
        trace = []
        scores = self.tensor(np.zeros(wc))
        count = self.tensor(np.zeros(wc))
        saturation = self.tensor(np.zeros(wc))
        knee_violation = self.tensor(np.zeros(wc))
        closure = self.tensor(np.zeros(wc))
        torque_error = self.tensor(0.)
        spring_error = self.tensor(0.)
        init_error = self.tensor(0.)
        for tick in range(len(self.data['target'])):
            length, rate, phi, angle, velocity = physical_state(self.q, self.v, lookup, self.hip_q, self.active[::2], self.knee_v)
            slot = tick % 6
            position_history[slot] = angle
            velocity_history[slot] = velocity
            read = (slot - self.ages[tick]) % 6
            indices = (read, self.world_index, self.side_index, self.hip_index)
            resolution = 2 * np.pi / 65535
            sensed_q = self.initial_angle + torch.round((position_history[indices] - self.initial_angle) / resolution) * resolution
            sensed_v = torch.floor((velocity_history[indices] + 45) * (4095 / 90)).clamp(0, 4095) * (90 / 4095) - 45
            valid = self.data['valid'][tick]
            request, integral, swing_history = controller(sensed_q, sensed_v, swing_history, history_valid,
                                                          self.data['target'][tick], self.data['phases'][tick] == 3,
                                                          integral, valid, last)
            history_valid, last = valid, request

            left_friction = resistance.force(length[:, 0], rate[:, 0], self.v[:, self.active[:2]])
            right = (rate[:, 1] > resistance.deadband) | ((rate[:, 1] >= -resistance.deadband) & right)
            extending = torch.stack((resistance.extending, right), dim=1)
            radial = lookup.radial_force(length, extending)
            delta_end = adjustment[self.world_index.squeeze(2), extending.long(), self.side_index.squeeze(2)]
            length_fraction = ((length - LENGTH_BOUND_M[0]) / (LENGTH_BOUND_M[1] - LENGTH_BOUND_M[0])).clamp(0, 1)
            delta = torch.lerp(delta_end[:, :, 0], delta_end[:, :, 1], length_fraction)
            _, ds_leg, ds_slider = lookup.geometry(self.q[:, lookup.knee_addresses])
            slider = ((radial + delta).clamp_min(0.) * ds_leg / ds_slider.clamp_min(1e-6)).clamp(0, self.spring_limit)
            # ±40 N·m MIT 指令量化后作为理想执行器的目标。真实反馈力矩只用于报告。
            motor = torch.floor((request + 40) * (4095 / 80)).clamp(0, 4095) * (80 / 4095) - 40
            motor_map = torch.stack([interp(self.grid, self.mapping[:, side], length[:, side]) for side in range(2)], dim=1)
            cad = (motor_map @ motor.unsqueeze(3)).squeeze(3).reshape(wc, 4)
            error = angle.reshape(wc, 4) - self.data['angle'][tick]
            if tick == 0:
                init_error = error.abs().max()
            observed = self.data['observed'][tick]
            scores += error.square().mean(1) * observed
            count += observed
            saturation += ((request.abs() >= 40).any((1, 2)) | (cad.abs() > 40).any(1)).float()
            knees = self.q[:, lookup.knee_addresses]
            violation = torch.maximum(self.knee_limits[:, 0] - knees, knees - self.knee_limits[:, 1]).clamp_min(0.)
            knee_violation = torch.maximum(knee_violation, violation.amax(1))
            if save:
                coords = self.wp.to_torch(self.gd.site_xpos)[:, self.site_ids]
                closure = torch.maximum(closure, torch.linalg.vector_norm(coords[:, ::2] - coords[:, 1::2], dim=2).amax(1))
                trace.append(torch.cat((angle.reshape(wc, 4), length, phi, request.reshape(wc, 4), slider), dim=1))
            if tick + 1 == len(self.data['target']):
                break
            self.external[:, self.active[:2]] = left_friction
            self.ctrl[:, self.motors] = cad
            self.ctrl[:, self.spring_ids] = slider
            for _ in range(self.substeps):
                self.wp.capture_launch(self.graph)
            if save:
                torque_error = torch.maximum(torque_error, (self.actuator_force[:, self.motors] - cad.clamp(-40, 40)).abs().max())
                spring_error = torch.maximum(spring_error, (self.actuator_force[:, self.spring_ids] - slider).abs().max())
        matrix = (scores / count).reshape(self.count, self.population).cpu().numpy()
        if not np.isfinite(matrix).all() or float(init_error.cpu()) > 5e-5:
            raise ValueError(f'Invalid angle trace or initial pose mismatch: {float(init_error.cpu())}')
        checks = dict(knee_limit_max_deg=torch.rad2deg(knee_violation).cpu().numpy().reshape(self.count, self.population).tolist(),
                      saturated_ticks=saturation.cpu().numpy().reshape(self.count, self.population).astype(int).tolist(),
                      max_closure_mm=(closure * 1000).cpu().numpy().reshape(self.count, self.population).tolist(),
                      max_torque_apply_error_Nm=float(torque_error.cpu()), max_spring_apply_error_N=float(spring_error.cpu()),
                      initial_angle_error_deg=float(torch.rad2deg(init_error).cpu()))
        return matrix, checks, torch.stack(trace).cpu().numpy().reshape(-1, self.count, self.population, 14) if save else None


def subsets(inputs, mask):
    return {key: value[mask] for key, value in inputs.items()}


def metrics(cases, inputs, trace):
    mask = inputs['observed'].T[:, :, None, None]
    phases = inputs['phases'].T[:, :, None, None]
    angle_error = np.rad2deg(trace[..., :4] - inputs['angle'].transpose(1, 0, 2)[:, :, None])
    pose = inputs['pose'].transpose(1, 0, 2)[:, :, None]
    length_error = 1000 * (trace[..., 4:6] - pose[..., [0, 2]])
    swing_error = np.rad2deg(trace[..., 6:8] - pose[..., [1, 3]])
    request_error = trace[..., 8:12] - inputs['request'].transpose(1, 0, 2)[:, :, None]
    feedback_error = trace[..., 8:12] - inputs['feedback'].transpose(1, 0, 2)[:, :, None]
    outputs = {}
    fields = dict(angle_deg=angle_error, length_mm=length_error, swing_deg=swing_error,
                  request_Nm=request_error, feedback_vs_sim_request_Nm=feedback_error)
    for phase_name, phase_mask in (('full', mask), ('transition', mask & (phases == 7)), ('hold', mask & (phases == 3))):
        rms = {key: np.sqrt(np.nanmean(np.where(phase_mask, delta**2, np.nan), axis=0)) for key, delta in fields.items()}
        role_summary = {}
        for role in ('fit', 'held'):
            for direction in ('all', *DIRECTIONS):
                selected = [i for i, c in enumerate(cases) if c['role'] == role and direction in ('all', c['direction'])]
                role_summary[f'{role}_{direction}'] = dict(cases=len(selected), **{
                    key: np.sqrt(np.mean(value[selected]**2, axis=0)).tolist() for key, value in rms.items()})
        outputs[phase_name] = dict(groups=role_summary, cases={key: value.tolist() for key, value in rms.items()})
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generations', type=int, default=12)
    parser.add_argument('--candidate', type=Path, help='Verify a frozen candidate at half the identification timestep')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    import warp as wp

    robot = importlib.import_module('ct_mjlab.envs.2027_wheelleg.model')
    spring = importlib.import_module('ct_mjlab.envs.2027_wheelleg.gas_spring')
    resistance = importlib.import_module('ct_mjlab.envs.2027_wheelleg.hip_resistance')
    identities = dict(xml_sha256=sha(robot.MODEL_XML.read_bytes()), spring=spring.parameter_record(),
                      extensions=spring.extension_parameter_record(), resistance=resistance.parameter_record(),
                      audit_sha256=sha((args.inputs / 'audit.json').read_bytes()),
                      inputs_sha256=sha((args.inputs / 'inputs.npz').read_bytes()))
    audit = json.loads((args.inputs / 'audit.json').read_text())
    with np.load(args.inputs / 'inputs.npz') as bundle:
        inputs = {key: bundle[key] for key in bundle.files}
    substeps = 4 if args.candidate else 2
    model = make_fixture(args.output, robot, substeps)
    cases, excluded, grid, mapping = geometry(model, audit['selected'], inputs)
    fit_mask = np.array([c['role'] == 'fit' for c in cases])
    print('Fit / held windows:', int(fit_mask.sum()), int((~fit_mask).sum()), 'CAD exclusions:', excluded, flush=True)
    trajectory = []
    baseline = np.zeros(8)
    with wp.ScopedDevice('cuda:0'):
        if args.candidate:
            frozen = json.loads(args.candidate.read_text())
            if frozen['identity'] != identities:
                raise ValueError('Frozen candidate source identity changed')
            best = np.array(frozen['delta_assist_N']).ravel()
        else:
            from cmaes import CMA

            optimizer = CMA(mean=baseline, sigma=.35, bounds=np.tile([-1., 1.], (8, 1)), seed=20261129)
            runner = Replay(model, subsets(inputs, fit_mask), [c for c, take in zip(cases, fit_mask) if take],
                            grid, mapping, optimizer.population_size, substeps, spring, resistance)
            best, best_score = baseline.copy(), np.inf
            for generation in range(args.generations):
                draws = [optimizer.ask() for _ in range(optimizer.population_size)]
                physical = np.array(draws) * DELTA_BOUND_N
                if generation == 0:
                    physical[0] = baseline
                    draws[0] = baseline
                mse, _, _ = runner.simulate(physical)
                score = mse.mean(0)
                winner = int(np.argmin(score))
                if score[winner] < best_score:
                    best, best_score = physical[winner].copy(), float(score[winner])
                trajectory.append(dict(delta_assist_N=physical.tolist(), angle_mse_rad2=score.tolist()))
                optimizer.tell(list(zip(draws, score)))
                print('CMA-ES generation', generation + 1, 'best angle RMSE deg', np.rad2deg(np.sqrt(best_score)), flush=True)
            del runner
            frozen = dict(identity=identities, length_knots_m=list(LENGTH_BOUND_M), directions=list(DIRECTIONS),
                          sides=list(SIDES), delta_assist_N=best.reshape(2, 2, 2).tolist(),
                          fit_mse_rad2=best_score, generations=args.generations, population=optimizer.population_size,
                          seed=20261129, observations='four logged joint angles, only fit-role cases')
            write_json(args.output / 'candidate.json', frozen)
        runner = Replay(model, inputs, cases, grid, mapping, 2, substeps, spring, resistance)
        _, checks, trace = runner.simulate(np.stack((baseline, best)), save=True)
    if max(checks['max_torque_apply_error_Nm'], checks['max_spring_apply_error_N']) > .001:
        raise ValueError(f'Actuator application mismatch: {checks}')
    report = dict(identity=identities, fit_history=trajectory, frozen_candidate=frozen, cases=cases, excluded=excluded,
                  metrics=metrics(cases, inputs, trace), checks=checks, substeps=substeps, physics_dt_s=DT/substeps,
                  control_dt_s=DT, training_updates=0, real_torque_feedforward=False,
                  elapsed_s=time.monotonic() - started)
    np.savez_compressed(args.output / 'trace.npz', virtual=trace, **{k: inputs[k] for k in
                        ('angle', 'pose', 'request', 'feedback', 'target', 'observed', 'phases')})
    write_json(args.output / 'report.json', report)
    print(json.dumps(report['metrics']['full']['groups'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
