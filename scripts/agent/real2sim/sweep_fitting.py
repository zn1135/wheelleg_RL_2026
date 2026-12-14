"""real2sim / sweep fitting. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def fit_static_spring_unbounded():
    """Fit uncapped gas-spring hypotheses to frozen static torque reports; no physics or model edits."""

    import numpy as np
    from scipy.optimize import lsq_linear


    from scripts.agent.shared.files import sha256 as digest


    def main():
        parser = argparse.ArgumentParser(fit_static_spring_unbounded.__doc__)
        parser.add_argument('--reports', nargs='+', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        samples, sources = [], []
        model_hash = config_hash = None
        for path in args.reports:
            report = json.loads(path.read_text())
            if model_hash is None:
                model_hash, config_hash = report['model_sha256'], report['config_sha256']
            assert (model_hash, config_hash) == (report['model_sha256'], report['config_sha256'])
            sources.append(dict(path=str(path.resolve()), sha256=digest(path)))
            g = np.array(report['gravity_required_nm']) + report['passive_required_nm']
            tau = np.array(report['feedback_mean_nm'])
            for side, leg in enumerate(report['legs']):
                if 'fit_sides' in report and leg['side'] not in report['fit_sides']:
                    continue
                section = slice(2 * side, 2 * side + 2)
                b = np.array(leg['spring_required_nm_per_n'])
                y = (tau - g)[section]
                # 两电机共同约束一个弹簧推力，F>=0，不设置推力上限。
                force = max(0., float(b @ y / (b @ b)))
                oracle = np.linalg.lstsq(b[:, None], y, rcond=None)[0][0]
                assert abs(force - max(0., oracle)) < 1e-9
                residual = b * force - y
                samples.append(dict(report=str(path.resolve()), side=leg['side'], length_mm=leg['length_m'] * 1000,
                                    compression_mm=leg['spring_compression_m'] * 1000,
                                    gravity_nm=g[section].tolist(), feedback_nm=tau[section].tolist(),
                                    spring_arm_nm_per_n=b.tolist(), net_required_nm=y.tolist(),
                                    shared_model_force_n=leg['model_spring_force_n'], best_uncapped_force_n=force,
                                    independent_remaining_error_nm=residual.tolist(),
                                    spring_plus_required_rank=int(np.linalg.matrix_rank(np.column_stack((b, y)))),
                                    residual_orthogonality_error=float(abs(b @ residual))))
        b = np.array([s['spring_arm_nm_per_n'] for s in samples])
        y = np.array([s['net_required_nm'] for s in samples])
        x = np.array([s['compression_mm'] for s in samples])
        x0 = float(x.min())
        # 以已测最小压缩量为参考，推力及压缩增力斜率非负；只解释已测区间。
        design = np.stack((b, b * (x - x0)[:, None]), axis=-1).reshape(-1, 2)
        line = lsq_linear(design, y.ravel(), bounds=(0., np.inf), tol=1e-12)
        assert line.success
        linear_force = line.x[0] + line.x[1] * (x - x0)
        constant = max(0., float(np.sum(b * y) / np.sum(b * b)))
        independent = np.array([s['best_uncapped_force_n'] for s in samples])
        cases = dict(current_shared_model=np.array([s['shared_model_force_n'] for s in samples]),
                     best_per_pose_with_150n_cap=np.minimum(independent, 150.),
                     independent_uncapped_per_pose=independent,
                     shared_uncapped_constant=np.full(len(x), constant),
                     shared_uncapped_linear=linear_force)
        results = {}
        for name, force in cases.items():
            residual = b * force[:, None] - y
            results[name] = dict(forces_n=force.tolist(), residual_nm=residual.tolist(),
                                 max_abs_torque_error_nm=float(abs(residual).max()),
                                 torque_rmse_nm=float(np.sqrt(np.mean(residual ** 2))))
        report = dict(scope='Uncapped static spring hypotheses from frozen same-pose gravity/torque projections',
                      sources=sources, model_sha256=model_hash, config_sha256=config_hash,
                      samples=samples, results=results, shared_constant_n=constant,
                      shared_linear=dict(reference_compression_mm=x0, force_at_reference_n=float(line.x[0]),
                                         stiffness_n_per_mm=float(line.x[1]),
                                         observed_compression_range_mm=[float(x.min()), float(x.max())],
                                         design_rank=int(np.linalg.matrix_rank(design))),
                      verification=dict(independent_force_matches_lstsq=True,
                                        residual_orthogonality_error_max=max(s['residual_orthogonality_error'] for s in samples)),
                      physics_steps=0, model_modified=False, force_upper_bound_n=None,
                      limitations=['Forces absorb unmodeled friction, nominal mass/COM and drive-torque bias; not measured spring forces',
                                   'Independent per-pose forces are a diagnostic best case, not one identified spring curve',
                                   'Fit and score use the same samples; no held-out validation or extrapolation beyond observed compression'])
        np.savez_compressed(args.output / 'static-fit-inputs.npz', compression_mm=x, spring_arm_nm_per_n=b, net_required_nm=y)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        shutil.copy2(__file__, args.output / 'fit_static_spring_unbounded.py')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for side, color in [('left', 'tab:blue'), ('right', 'tab:orange')]:
            indices = np.array([s['side'] == side for s in samples])
            axes[0].scatter(x[indices], independent[indices], color=color, label=side + ' per-pose best')
        grid = np.linspace(x.min(), x.max(), 100)
        axes[0].plot(grid, line.x[0] + line.x[1] * (grid - x0), color='black', label='Shared linear fit')
        axes[0].axhline(150, ls='--', color='gray', label='150N reference')
        axes[0].set_xlabel('Model spring compression (mm)')
        axes[0].set_ylabel('Conditional fitted spring force (N)')
        axes[0].legend(fontsize=8)
        labels = ['Current\nmodel', '150N cap\nper pose', 'Uncapped\nper pose', 'Shared\nconstant', 'Shared\nlinear']
        axes[1].bar(labels, [r['max_abs_torque_error_nm'] for r in results.values()])
        axes[1].set_ylabel('Maximum torque mismatch (Nm)')
        for ax in axes:
            ax.grid(axis='y', alpha=.2)
        fig.suptitle('Uncapped static hypotheses: fitted and scored on the same recorded poses', fontsize=11)
        fig.tight_layout()
        fig.savefig(args.output / 'uncapped-static-spring.png', dpi=150)
        print(json.dumps(dict(samples=[{k: s[k] for k in ('side', 'length_mm', 'best_uncapped_force_n')} for s in samples],
                              results={k: v['max_abs_torque_error_nm'] for k, v in results.items()},
                              shared_linear=report['shared_linear']), indent=2))

    main()


def fit_static_sweep_directions():
    """Compare direction-dependent static load fits; never edit model or command hardware."""

    import numpy as np
    from scipy.optimize import lsq_linear


    def metrics(residual):
        return dict(torque_rmse_nm=float(np.sqrt(np.mean(residual ** 2))),
                    max_abs_torque_error_nm=float(abs(residual).max()))


    def main():
        parser = argparse.ArgumentParser(fit_static_sweep_directions.__doc__)
        parser.add_argument('--fit', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        fit = json.loads(args.fit.read_text())
        samples, excluded = [], []
        for item in fit['samples']:
            pose = json.loads(Path(item['report']).read_text())
            point, = [p for p in pose['source_points'] if p['side'] == item['side']]
            row = dict(item, direction=point['direction'], board_time_s=point['board_time_s'],
                       angle_deg=point['angle_deg'])
            (samples if row['direction'] in ('extend', 'contract') else excluded).append(row)
        x = np.array([s['compression_mm'] for s in samples])
        b = np.array([s['spring_arm_nm_per_n'] for s in samples])
        y = np.array([s['net_required_nm'] for s in samples])
        x0 = float(x.min())
        groups = [(side, direction) for side in ('left', 'right') for direction in ('extend', 'contract')]
        train = np.zeros(len(samples), dtype=bool)
        # 每侧、每方向按板时交错留出，评分点不参与该次参数求解；仍属同一轮采集。
        for side, direction in groups:
            indices = [i for i, s in enumerate(samples) if (s['side'], s['direction']) == (side, direction)]
            indices.sort(key=lambda i: samples[i]['board_time_s'][0])
            train[indices[::2]] = True
        assert train.any() and (~train).any()
        results = {}
        for name, count in (('shared_linear', 1), ('direction_linear', 2), ('side_direction_linear', 4)):
            features = np.zeros((len(samples), 2 * count))
            for i, s in enumerate(samples):
                group = 0 if count == 1 else (('extend', 'contract').index(s['direction']) if count == 2
                                              else groups.index((s['side'], s['direction'])))
                features[i, 2 * group:2 * group + 2] = [1., x[i] - x0]
            design = (b[:, :, None] * features[:, None, :]).reshape(-1, 2 * count)

            def solve(mask):
                a = design[np.repeat(mask, 2)]
                target = y[mask].ravel()
                result = lsq_linear(a, target, bounds=(0., np.inf), tol=1e-12)
                assert result.success and np.linalg.matrix_rank(a) == 2 * count
                # 与独立的无约束解对照；若无约束解可行，两种解应一致。
                unconstrained = np.linalg.lstsq(a, target, rcond=None)[0]
                check = None
                if unconstrained.min() >= 0:
                    check = float(abs(unconstrained - result.x).max())
                    assert check < 1e-7
                force = features @ result.x
                residual = b * force[:, None] - y
                return dict(parameters=result.x.tolist(), force_n=force.tolist(), residual_nm=residual.tolist(),
                            train=metrics(residual[mask]), heldout=metrics(residual[~mask]) if (~mask).any() else None,
                            independent_lstsq_max_parameter_difference=check)

            results[name] = dict(full_fit=solve(np.ones(len(samples), dtype=bool)),
                                 interleaved_validation=solve(train), parameters_per_group=2)
        gaps = []
        for side in ('left', 'right'):
            branches = []
            for direction in ('extend', 'contract'):
                selected = sorted((s for s in samples if s['side'] == side and s['direction'] == direction),
                                  key=lambda s: s['compression_mm'])
                branches.append((np.array([s['compression_mm'] for s in selected]),
                                 np.array([s['best_uncapped_force_n'] for s in selected])))
            lo, hi = max(a[0].min() for a in branches), min(a[0].max() for a in branches)
            grid = np.linspace(lo, hi, 100)
            # 同压缩量插值对照；两方向腿倾角可能不同，不能把差值全部命名为弹簧摩擦。
            delta = np.interp(grid, *branches[1]) - np.interp(grid, *branches[0])
            gaps.append(dict(side=side, compression_range_mm=[float(lo), float(hi)],
                             median_contract_minus_extend_n=float(np.median(delta)),
                             range_contract_minus_extend_n=[float(delta.min()), float(delta.max())]))
        report = dict(source=str(args.fit.resolve()), source_sha256=hashlib.sha256(args.fit.read_bytes()).hexdigest(),
                      samples=samples, excluded_initial_samples=excluded, train_mask=train.tolist(),
                      reference_compression_mm=x0, group_order=dict(direction=['extend', 'contract'], side_direction=groups),
                      force_formula='F_ref + k_N_per_mm * (compression_mm - reference_compression_mm), both coefficients >= 0',
                      results=results, interpolated_direction_gaps=gaps, physics_steps=0, model_modified=False,
                      limitations=['Interleaved points from one sweep are not independent repeat-run or dynamic validation',
                                   'Direction gaps also include angle-dependent load, friction and torque bias; not isolated gas-spring friction',
                                   'Fits use nominal gravity/mass/geometry; conditional equivalent force is not a measured spring force'])
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        shutil.copy2(__file__, args.output / 'fit_static_sweep_directions.py')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for side, ax in zip(('left', 'right'), axes[:2]):
            for direction, color in (('extend', 'tab:blue'), ('contract', 'tab:red')):
                indices = [i for i, s in enumerate(samples) if s['side'] == side and s['direction'] == direction]
                indices.sort(key=lambda i: x[i])
                ax.plot(x[indices], [samples[i]['best_uncapped_force_n'] for i in indices], 'o', color=color,
                        label=direction + ' per-pose projection', markersize=4)
                forces = np.array(results['side_direction_linear']['full_fit']['force_n'])
                ax.plot(x[indices], forces[indices], color=color, label=direction + ' fitted line')
            ax.axhline(150, ls='--', color='gray', label='150N nominal reference')
            ax.set_title(side)
            ax.set_xlabel('Spring compression in model (mm)')
            ax.set_ylabel('Conditional equivalent force (N)')
            ax.legend(fontsize=7)
        labels = ['Single\ncurve', 'Direction\ncurves', 'Side + direction\ncurves']
        axes[2].bar(labels, [v['interleaved_validation']['heldout']['torque_rmse_nm'] for v in results.values()])
        axes[2].set_ylabel('Held-out static torque RMSE (Nm)')
        for ax in axes:
            ax.grid(axis='y', alpha=.2)
        fig.suptitle('One static sweep: direction-dependent effective load; no dynamic validation')
        fig.tight_layout()
        fig.savefig(args.output / 'static-direction-fits.png', dpi=150)
        print(json.dumps(dict(samples=len(samples), gaps=gaps,
                              results={k: dict(full=v['full_fit']['train'], validation=v['interleaved_validation']['heldout'])
                                       for k, v in results.items()}), indent=2))

    main()


def report_static_constrained_joint_refit():
    """Independently verify/plot the frozen old-recording static-constrained GPU refit; no integration."""

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit


    def close(actual, expected, tolerance):
        discrepancy = float(np.max(abs(np.asarray(actual)-np.asarray(expected))))
        assert discrepancy <= tolerance, (discrepancy, tolerance)
        return discrepancy


    def main():
        parser = argparse.ArgumentParser(report_static_constrained_joint_refit.__doc__)
        parser.add_argument('--experiment', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        summary = json.loads((args.experiment/'report.json').read_text())
        all_results, plot_data = {}, {}
        max_curve_error = max_capacity_error = max_controller_error = 0.
        for name in ('original', 'wide', 'slow', 'fast'):
            reference = args.experiment/'inputs'/name
            fit.REFERENCES[name] = (str(reference), str(reference/'rc-inputs.npz'))
            inputs = fit.input_data(name)
            plot_data[name] = {}
            all_results[name] = {}
            for prefix in ('final', 'baseline'):
                directory = args.experiment/(prefix+'-'+name)
                report = json.loads((directory/'report.json').read_text())
                model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
                assert fit.audit.digest(directory/'model.xml') == report['model_sha256']
                for path, digest in report['input_sha256'].items():
                    assert fit.audit.digest(Path(path)) == digest
                assert fit.audit.digest(Path(report['rc_path'])) == report['rc_sha256']
                profile = report['results'][0]['parameters']
                mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
                mv = [model.joint(n).dofadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
                sq = [model.joint(s+'_spring2_joint').qposadr[0] for s in ('left', 'right')]
                sv = [model.joint(s+'_spring2_joint').dofadr[0] for s in ('left', 'right')]
                aid = [model.actuator(n+'_motor').id for n in fit.prior.replay.mirror.MOTORS]
                sid = [model.actuator(s+'_gas_spring_motor').id for s in ('left', 'right')]
                with np.load(directory/'physics.npz') as raw:
                    q, v, ctrl, friction = [raw[k] for k in ('qpos','qvel','ctrl','friction_capacity')]
                    endq = raw['final_qpos']
                # 提交的滑杆压力和原生阻力容量按每个0.2ms步前仿真状态独立复算。
                x = np.maximum(0., .010-q[:,:,sq])
                pressure = (np.array(profile['spring_reference_force_n'])
                            +np.array(profile['spring_stiffness_n_m'])*(x-.005)
                            -np.array(profile['spring_damping_ns_m'])*v[:,:,sv])
                expected_force = np.clip(pressure, 0., 600.)
                expected_capacity = np.maximum(0., np.array(profile['spring_friction_n'])
                    +np.array(profile.get('spring_friction_stiffness_n_m',[0.,0.]))*(x-.005))
                max_curve_error = max(max_curve_error, close(ctrl[:,:,sid], expected_force, 2e-4))
                max_capacity_error = max(max_capacity_error, close(friction[:,:,sv], expected_capacity, 2e-5))
                expected_control = np.repeat(inputs['saved']['submitted_model_torque'][:,0], 5, axis=0)
                close(ctrl[:,0,aid], expected_control, 1e-7)
                close(ctrl[:,:,aid[4:]], 0., 1e-7)
                recovering, blocked = np.array([inputs['recovering']]), np.array([False])
                for k in range(len(expected_control)//5):
                    target_control = fit.controller(q[5*k,1:2], v[5*k,1:2], mq, mv, inputs, k, recovering, blocked)
                    max_controller_error = max(max_controller_error,
                        close(ctrl[5*k:5*k+5,1,aid[:4]], np.broadcast_to(target_control,(5,4)), 2e-4))
                state = np.concatenate((q[::5],endq[None]),axis=0)
                times = np.arange(len(state))*.001
                measured = inputs['saved']['real_motor_state']
                absolute = inputs['report']['window_start_board_s']+times
                real = np.column_stack([np.interp(absolute,measured[:,0],measured[:,i+1]) for i in range(4)])
                predicted = state[:,:,mq]*inputs['sign'][:4]+inputs['zero']
                error = np.degrees(predicted-real[:,None,:])
                rows = []
                data = mujoco.MjData(model)
                peak_pin = np.zeros(2)
                # 逐1ms保存状态检查销点闭合；不能称所有0.2ms子步最大值。
                for states in state:
                    for branch, pose in enumerate(states):
                        data.qpos[:] = pose; mujoco.mj_kinematics(model,data)
                        for pairs in fit.prior.replay.mirror.PIN_PAIRS:
                            for a,b in pairs:
                                peak_pin[branch] = max(peak_pin[branch],np.linalg.norm(data.site(a).xpos-data.site(b).xpos))
                for branch, key in enumerate(('recorded_torque','recorded_target')):
                    row = report['results'][0][key]
                    computed = dict(rmse_deg=np.sqrt(np.mean(error[:,branch]**2,axis=0)).tolist(),
                                    peak_deg=abs(error[:,branch]).max(0).tolist(), terminal_deg=abs(error[-1,branch]).tolist())
                    for metric, values in computed.items():
                        close(values,row[metric],1e-6)
                    joint_pass = ((np.array(computed['rmse_deg'])<3.) & (np.array(computed['peak_deg'])<5.)
                                  & (np.array(computed['terminal_deg'])<1.))
                    computed.update(pin_error_max_m=float(peak_pin[branch]), joint_thresholds_passed=joint_pass.tolist(),
                        accepted=bool(joint_pass.all() and peak_pin[branch]<1e-4 and row['original_assembly_branch']
                                      and row['limit_excess_deg']<=.1 and not report['results'][0]['feedback_blocked']))
                    rows.append(computed)
                all_results[name][prefix] = dict(zip(('recorded_torque','recorded_target'),rows))
                plot_data[name][prefix] = dict(time=times, real=real, predicted=predicted)
                print(f'Verified {prefix}-{name}',flush=True)
        composition = []
        selected = summary['selected_parameters']
        for name in ('original','wide'):
            model = mujoco.MjModel.from_xml_path(str(args.experiment/('final-'+name)/'model.xml'))
            mq = [model.joint(n).qposadr[0] for n in fit.prior.replay.mirror.MOTORS[:4]]
            with np.load(args.experiment/('final-'+name)/'trials.npz') as saved:
                final_q = saved['qpos'][::10].copy()
            for side in (0,1):
                found = False
                for generation in range(len(summary['history'])):
                    directory = args.experiment/f'generation-{generation:02d}'/name
                    report = json.loads((directory/'report.json').read_text())
                    for index,row in enumerate(report['results']):
                        profile = row['parameters']
                        same = all((profile[key][2*side:2*side+2] if len(values)==4 else profile[key][side:side+1])
                                   == (values[2*side:2*side+2] if len(values)==4 else values[side:side+1])
                                   for key,values in selected.items())
                        if not same:continue
                        with np.load(directory/'trials.npz') as saved:
                            batch = saved['qpos'][:,[index,index+len(report['results'])]]
                        joint_ids = mq[2*side:2*side+2]
                        delta = abs(np.degrees(final_q[:,:,joint_ids]-batch[:,:,joint_ids])).max((0,1)).tolist()
                        composition.append(dict(trajectory=name,side=side,generation=generation,index=index,
                                                max_joint_difference_deg=delta))
                        found = True;break
                    if found:break
                assert found,'Selected side did not match any evaluated candidate'
        expected = json.loads(Path('artifacts/real2sim/h7-static-calibration-restart-20261105-01/usb/meta.json').read_text())['firmware_manifest']['expected_build']['sources']
        assert all(fit.audit.digest(Path(p))==h for p,h in expected.items())
        assert all(fit.audit.digest(Path(p))==h for p,h in summary['protected_sources'].items())
        regression = []
        for name, records in all_results.items():
            for branch in ('recorded_torque','recorded_target'):
                regression.append(dict(trajectory=name,branch=branch,
                    baseline_joint_pass=records['baseline'][branch]['joint_thresholds_passed'],
                    new_joint_pass=records['final'][branch]['joint_thresholds_passed']))
        result = dict(integrity_passed=True, results=all_results,
            all_response_thresholds_passed=all(r['final'][b]['accepted'] for r in all_results.values() for b in ('recorded_torque','recorded_target')),
            submission_formula_max_errors=dict(spring_force_n=max_curve_error,slider_friction_capacity_n=max_capacity_error,
                                               target_controller_nm=max_controller_error),
            joint_pass_comparison=regression, unchanged_firmware_source_count=len(expected),
            selected_combination_vs_batch_comparisons=composition,
            new_environment_steps=0, fitted_run_gpu_environment_steps=summary['new_gpu_environment_steps'],
            policy_training_updates=0, independent_hardware_validation=False, shared_model_modified=False)
        fit.search.write_json(args.output/'report.json',result)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(4,4,figsize=(16,11),sharex='col')
        for column,name in enumerate(('original','wide','slow','fast')):
            a=plot_data[name]['final'];b=plot_data[name]['baseline']
            for joint in range(4):
                ax=axes[joint,column]
                ax.plot(a['time'],np.degrees(a['real'][:,joint]),color='black',label='Measured')
                ax.plot(a['time'],np.degrees(a['predicted'][:,0,joint]),color='tab:red',label='New static-constrained fit')
                ax.plot(b['time'],np.degrees(b['predicted'][:,0,joint]),color='tab:blue',alpha=.6,ls='--',label='Previous candidate')
                if joint==0:ax.set_title(name)
                if column==0:ax.set_ylabel(('LF','LR','RF','RR')[joint]+' angle (deg)')
                if joint==3:ax.set_xlabel('Time (s)')
                ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7)
        fig.suptitle('Recorded-torque GPU response on the original four dynamic recordings')
        fig.tight_layout();fig.savefig(args.output/'joint-response-comparison.png',dpi=140)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
        a,b=plot_data['wide']['final'],plot_data['wide']['baseline']
        for joint,ax in enumerate(axes.flat):
            ax.plot(a['time'],np.degrees(a['real'][:,joint]),color='black',label='Measured')
            ax.plot(a['time'],np.degrees(a['predicted'][:,0,joint]),color='tab:red',label='New fit')
            ax.plot(b['time'],np.degrees(b['predicted'][:,0,joint]),color='tab:blue',ls='--',label='Previous candidate')
            ax.set_title(('Left front','Left rear','Right front','Right rear')[joint])
            ax.set_ylabel('Motor position (deg)');ax.set_xlabel('Time (s)');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle('Wide round trip, identical recorded torque inputs')
        fig.tight_layout();fig.savefig(args.output/'wide-joint-response-comparison.png',dpi=140)
        print(json.dumps({k:{b:round(float(np.sqrt(np.mean(np.array(v['final'][b]['rmse_deg'])**2))),3)
            for b in ('recorded_torque','recorded_target')} for k,v in all_results.items()},indent=2))

    main()
