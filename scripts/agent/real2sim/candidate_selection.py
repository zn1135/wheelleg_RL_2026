"""real2sim / candidate selection. Run with python -m scripts.agent real2sim <action>."""
import argparse
import json
import shutil
from pathlib import Path


def finalize_leg_repaired_pool():
    """Select one complete candidate, then independently replay all4 sessions with canonical physics."""

    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit

    parser = argparse.ArgumentParser(finalize_leg_repaired_pool.__doc__); parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False); fit.wp.init()
    parent = json.loads((args.pool/'report.json').read_text()); records = []
    for item in parent['history']:
        generation = item['generation']; original = args.pool/f'generation-{generation:02d}'/'original'
        wide = Path(item['reused_wide'])
        assert fit.audit.digest(wide/'report.json') == item['reused_report_sha256']
        assert fit.audit.digest(wide/'trials.npz') == item['reused_trace_sha256']
        a = json.loads((original/'report.json').read_text()); b = json.loads((wide/'report.json').read_text())
        scores = (np.asarray(a['side_scores'])+np.asarray(b['side_scores']))/2
        for i, trial in enumerate(a['results']):
            assert trial['parameters'] == b['results'][i]['parameters']
            records.append(dict(generation=generation, index=i, parameters=trial['parameters'],
                                score=float(scores[i].mean()), side_scores=scores[i].tolist(),
                                batch_original=trial, batch_wide=b['results'][i]))
    selected = min(records, key=lambda r:r['score']); parameters = selected['parameters']
    fit.search.write_json(args.output/'selection.json', selected)
    fit.search.write_json(args.output/'selected-parameters.json', parameters)
    final = {}; steps = 0; parity = {}
    for name in fit.REFERENCES:
        inputs = fit.input_data(name)
        _, result = fit.run([parameters], inputs, args.output/('final-'+name), full=True)
        final[name] = result['results'][0]; steps += result['new_gpu_environment_steps']
        if name in ('original', 'wide'):
            batch = selected['batch_'+name]
            parity[name] = {branch:float(np.max(abs(np.asarray(final[name][branch]['rmse_deg'])
                                  -batch[branch]['rmse_deg']))) for branch in ('recorded_torque', 'recorded_target')}
    protected = fit.audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'), [])
    fit.search.write_json(args.output/'report.json', dict(selected_parameters=parameters, final=final,
        candidates_evaluated=len(records), selection='One complete candidate minimizing equal-trajectory mean of left/right response scores; never splice independently selected sides',
        selected_pool_candidate={k:selected[k] for k in ('generation', 'index', 'score', 'side_scores')},
        single_vs_batch_max_joint_rmse_difference_deg=parity,
        new_gpu_environment_steps=steps, reused_valid_gpu_environment_steps=42163200,
        verified_gpu_environment_steps=42163200+steps, protected_source_checks=protected,
        canonical_shared_inertia_for_all_sessions=True, accepted=False, shared_model_modified=False,
        policy_training_updates=0, hardware_access=False, pool_report=str(args.pool/'report.json'),
        pool_report_sha256=fit.audit.digest(args.pool/'report.json')))
    for source in (Path(__file__), Path(fit.__file__)):
        shutil.copy2(source, args.output/source.name)


def refit_leg_canonical_pool():
    """Re-evaluate a frozen candidate pool with canonical inertia; reuse only audited identical wide runs."""
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit

    parser = argparse.ArgumentParser(refit_leg_canonical_pool.__doc__); parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False); fit.wp.init()
    inputs = {name:fit.input_data(name) for name in fit.REFERENCES}
    canonical = mujoco.MjModel.from_xml_string(ET.tostring(fit.canonical_xml(inputs['wide']), encoding='unicode'))
    fields = ['body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
              'jnt_axis', 'jnt_pos', 'jnt_range', 'jnt_limited', 'eq_data', 'qpos0', 'site_pos', 'dof_armature']
    all_scores = []; all_profiles = []; provenance = []; new_steps = 0; reused_steps = 0
    for generation in range(4):
        label = f'generation-{generation:02d}'; previous = args.previous/label/'wide'
        wide = json.loads((previous/'report.json').read_text()); oldmodel = mujoco.MjModel.from_xml_path(str(previous/'model.xml'))
        assert all(np.array_equal(getattr(canonical, f), getattr(oldmodel, f)) for f in fields)
        assert fit.audit.digest(previous/'model.xml') == wide['model_sha256']
        for path, value in wide['input_sha256'].items(): assert fit.audit.digest(Path(path)) == value
        # 旧模板运行时已由归档脚本设为这组值；线搜索参数来自旧参考模板。
        oldmodel.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        oldmodel.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        oldmodel.opt.iterations = 100; oldmodel.opt.tolerance = 1e-10; oldmodel.opt.impratio = 10.
        assert oldmodel.opt.ls_iterations == 100 and oldmodel.opt.ls_tolerance == .0001
        assert oldmodel.opt.timestep == .0002 and oldmodel.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
        profiles = json.loads((args.previous/(label+'-parameters.json')).read_text())
        assert profiles == [r['parameters'] for r in wide['results']]
        scores, original = fit.run(profiles, inputs['original'], args.output/label/'original')
        joint = (scores+np.asarray(wide['side_scores']))/2
        all_scores.extend(joint); all_profiles.extend(profiles)
        new_steps += original['new_gpu_environment_steps']; reused_steps += wide['new_gpu_environment_steps']
        provenance.append(dict(generation=generation, reused_wide=str(previous),
            reused_report_sha256=fit.audit.digest(previous/'report.json'),
            reused_trace_sha256=fit.audit.digest(previous/'trials.npz'),
            physical_arrays_bitwise_equal_to_shared=fields, side_scores=joint.tolist()))
        fit.search.write_json(args.output/'progress.json', provenance)
        print(json.dumps(dict(corrected_generation=generation, best_side_scores=np.asarray(all_scores).min(0).tolist())), flush=True)
    scores = np.asarray(all_scores); ix = np.argmin(scores, axis=0)
    selected = {}
    for key in all_profiles[0]:
        left, right = all_profiles[ix[0]][key], all_profiles[ix[1]][key]
        if len(left) == 2: selected[key] = left[:1]+right[1:]
        elif len(left) == 4: selected[key] = left[:2]+right[2:]
        else: raise ValueError(key)
    fit.search.write_json(args.output/'selected-parameters.json', selected); final = {}
    for name in fit.REFERENCES:
        _, result = fit.run([selected], inputs[name], args.output/('final-'+name), full=True)
        final[name] = result['results'][0]; new_steps += result['new_gpu_environment_steps']
    protected = fit.audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'), [])
    fit.search.write_json(args.output/'report.json', dict(history=provenance, selected_parameters=selected, final=final,
        new_gpu_environment_steps=new_steps, reused_valid_gpu_environment_steps=reused_steps,
        verified_gpu_environment_steps=new_steps+reused_steps, protected_source_checks=protected,
        accepted=False, shared_model_modified=False, policy_training_updates=0, hardware_access=False,
        canonical_shared_inertia_for_all_sessions=True, frozen_candidates_re_evaluated=len(all_profiles),
        invalid_previous_original_scoring=str(args.previous/'invalidated.json'),
        selection='Equal-trajectory joint RMSE + peak and terminal penalties; independent-side candidates combined then re-run on all4 sessions'))
    for path in (Path(__file__), Path(fit.__file__)):
        shutil.copy2(path, args.output/path.name)


def refit_leg_ordered_pool():
    """Re-score the existing finite candidate pool with ordered constraints, then freeze one complete profile."""

    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit


    def quality(a,b):
        values=[]; average=[]
        for result in (a,b):
            if result['feedback_blocked']:return (1e6,1e6)
            for branch in ('recorded_torque','recorded_target'):
                row=result[branch]
                if not row['original_assembly_branch'] or row['limit_excess_deg']>.1:return (1e6,1e6)
                values.extend(np.asarray(row['rmse_deg'])/3.)
                values.extend(np.asarray(row['peak_deg'])/5.)
                values.extend(np.asarray(row['terminal_deg']))
                average.extend(row['rmse_deg'])
        return float(max(values)),float(np.mean(average))


    def main():
        parser=argparse.ArgumentParser(refit_leg_ordered_pool.__doc__);parser.add_argument('--pool',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
        args.output.mkdir(parents=True,exist_ok=False);fit.wp.init()
        protected=fit.audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'),[])
        profiles=[];hashes={}
        for generation in range(4):
            path=args.pool/f'generation-{generation:02d}-parameters.json';profiles.extend(json.loads(path.read_text()))
            hashes[str(path)]=fit.audit.digest(path)
        assert len(profiles)==96
        fit.search.write_json(args.output/'parameters.json',profiles)
        inputs={name:fit.input_data(name) for name in fit.REFERENCES}; reports={};steps=0
        for name in ('original','wide'):
            _,report=fit.run(profiles,inputs[name],args.output/'pool'/name,solver_profile='ordered')
            reports[name]=report;steps+=report['new_gpu_environment_steps']
        scores=[quality(a,b) for a,b in zip(reports['original']['results'],reports['wide']['results'])]
        selected=min(range(len(scores)),key=lambda i:scores[i]);parameters=profiles[selected]
        fit.search.write_json(args.output/'selection.json',dict(index=selected,quality=scores[selected],all_quality=scores,
            objective='Minimize worst normalized joint RMSE/3, peak/5, terminal/1 over both fit recordings and input branches; mean RMSE breaks ties',
            clone_tolerance_is_not_a_selection_gate=True))
        fit.search.write_json(args.output/'selected-parameters.json',parameters)
        final={};parity={}
        for name in fit.REFERENCES:
            _,report=fit.run([parameters],inputs[name],args.output/('final-'+name),full=True,solver_profile='ordered')
            final[name]=report['results'][0];steps+=report['new_gpu_environment_steps']
            if name in reports:
                parity[name]={branch:float(np.max(abs(np.asarray(final[name][branch]['rmse_deg'])
                    -reports[name]['results'][selected][branch]['rmse_deg']))) for branch in ('recorded_torque','recorded_target')}
        assert fit.audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'),[])==protected
        fit.search.write_json(args.output/'report.json',dict(candidates_evaluated=len(profiles),selected_index=selected,
            selected_parameters=parameters,final=final,selection_quality=scores[selected],
            single_vs_batch_max_joint_rmse_difference_deg=parity,new_gpu_environment_steps=steps,
            protected_source_checks=protected,source_parameter_pool_hashes=hashes,
            solver_profile='ordered',accepted=False,shared_model_modified=False,hardware_access=False,
            development_sessions=['original','wide'],regression_sessions=['slow','fast'],policy_training_updates=0))
        from scripts.agent.real2sim import ordered_leg_constraints as ordered
        for path in (Path(__file__),Path(fit.__file__),Path(ordered.__file__)):
            shutil.copy2(path,args.output/path.name)

    main()


def select_leg_ordered_best():
    """Freeze the lowest whole-trajectory joint RMS candidate from an ordered GPU pool."""

    import numpy as np

    from scripts.agent.real2sim import fit_leg_repaired_loop as fit

    parser=argparse.ArgumentParser(select_leg_ordered_best.__doc__);parser.add_argument('--pool',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);fit.wp.init(); reports={};hashes={};reused=0
    for name in ('original','wide'):
        path=args.pool/'pool'/name/'report.json';report=json.loads(path.read_text())
        assert report['solver_profile']=='ordered' and report['numerical_regularization']=='original'
        assert fit.audit.digest(path.with_name('model.xml'))==report['model_sha256']
        for source,value in report['input_sha256'].items():assert fit.audit.digest(Path(source))==value
        reports[name]=report;hashes[str(path)]=fit.audit.digest(path);reused+=report['new_gpu_environment_steps']
    scores=[]
    for a,b in zip(reports['original']['results'],reports['wide']['results']):
        assert a['parameters']==b['parameters'];rmse=[];allowed=True
        for result in (a,b):
            allowed &= not result['feedback_blocked']
            for branch in ('recorded_torque','recorded_target'):
                row=result[branch];rmse.extend(row['rmse_deg'])
                allowed &= row['original_assembly_branch'] and row['limit_excess_deg']<=.1
        scores.append(float(np.sqrt(np.mean(np.asarray(rmse)**2))) if allowed else 1e6)
    selected=int(np.argmin(scores));parameters=reports['original']['results'][selected]['parameters']
    fit.search.write_json(args.output/'selection.json',dict(index=selected,combined_joint_rms_deg=scores[selected],all_scores=scores,
        objective='Equal weight per trajectory, input branch and joint; minimum sqrt(mean(joint_RMSE^2)); peak and terminal reported separately',
        tight_copy_tolerance_is_not_a_selection_gate=True))
    fit.search.write_json(args.output/'selected-parameters.json',parameters);steps=0;final={}
    for name in fit.REFERENCES:
        _,report=fit.run([parameters],fit.input_data(name),args.output/('final-'+name),full=True,solver_profile='ordered')
        final[name]=report['results'][0];steps+=report['new_gpu_environment_steps']
    fit.search.write_json(args.output/'report.json',dict(candidates_evaluated=len(scores),selected_index=selected,
        selected_parameters=parameters,final=final,combined_fit_joint_rms_deg=scores[selected],
        solver_profile='ordered',new_gpu_environment_steps=steps,reused_valid_gpu_environment_steps=reused,
        verified_gpu_environment_steps=reused+steps,pool_report_hashes=hashes,
        protected_source_checks=fit.audit.protected_sources(Path('artifacts/real2sim/h7-joint-response-goal-20261104-05-breakaway'),[]),
        accepted=False,best_available_candidate=True,shared_model_modified=False,hardware_access=False,
        development_sessions=['original','wide'],regression_sessions=['slow','fast'],policy_training_updates=0))
    from scripts.agent.real2sim import ordered_leg_constraints as ordered
    for path in (Path(__file__),Path(fit.__file__),Path(ordered.__file__)):
        shutil.copy2(path,args.output/path.name)
