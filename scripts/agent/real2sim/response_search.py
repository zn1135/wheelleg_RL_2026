"""real2sim / response search. Run with python -m scripts.agent real2sim <action>."""
import argparse
import json
import sys
from pathlib import Path


def refine_leg_response():
    """Finite, seeded candidate refinement on one development trajectory; no policy training."""
    import subprocess

    import numpy as np


    def logarithm(value,low,high):
        return np.log(np.clip(value,low,high)/low)/np.log(high/low)


    def encode(profile,side):
        c=profile['coordinate_friction_nm'];k=profile.get('coordinate_stiffness_nm_rad',[0.]*4)
        return np.array([profile.get('spring_bias_n',[0.,0.])[side]/150,
                         logarithm(c[2*side],.1,2.),0. if k[2*side]==0 else .25+.75*logarithm(k[2*side],.1,10.),
                         logarithm(c[2*side+1],4.,30.),logarithm(k[2*side+1],20.,1000.),
                         logarithm(profile['damping_nms_rad'][2*side],.1,3.)])


    def decode(left,right):
        profile=dict(friction_nm=[.02]*4,damping_nms_rad=[],armature_kg_m2=[.015795]*4,
                     spring_bias_n=[],coordinate_friction_nm=[],coordinate_stiffness_nm_rad=[])
        for x in (left,right):
            common=.1*20**x[1];kc=0. if x[2]<.25 else .1*100**((x[2]-.25)/.75)
            difference=4.*7.5**x[3];kd=20.*50**x[4]
            damping=max(.1*30**x[5],kd*.00025+.05)
            profile['spring_bias_n'].append(float(x[0]*150.))
            profile['coordinate_friction_nm'].extend([float(common),float(difference)])
            profile['coordinate_stiffness_nm_rad'].extend([float(kc),float(kd)])
            profile['damping_nms_rad'].extend([float(damping)]*2)
        return profile


    def score(trial,side):
        indices=slice(side*2,side*2+2)
        rmse=np.r_[trial['all_motor_rmse_deg'][indices],trial['feedback_motor_rmse_deg'][indices]]
        peak=max(*trial['peak_error_deg'][indices],*trial['feedback_peak_error_deg'][indices])
        final=max(*np.abs(trial['final_error_deg'][indices]),*np.abs(trial['feedback_final_error_deg'][indices]))
        if trial['feedback_blocked'] or trial.get('minimum_discrete_dissipation_j',[0.,0.])[side]<-1e-7:return np.inf
        return float(np.sqrt(np.mean(rmse**2))+.05*peak+.1*final)


    def main():
        parser=argparse.ArgumentParser(refine_leg_response.__doc__)
        parser.add_argument('--reference',type=Path,required=True)
        parser.add_argument('--seed-report',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--generations',type=int,default=4)
        parser.add_argument('--population',type=int,default=32)
        args=parser.parse_args();assert 1<=args.generations<=6 and 8<=args.population<=64
        args.output.mkdir(parents=True,exist_ok=False)
        seed=json.loads(args.seed_report.read_text())['best']['parameters']
        report=json.loads((args.reference/'report.json').read_text())
        rng=np.random.default_rng(20261104)
        centers=np.array([encode(seed,side) for side in (0,1)])
        deviation=np.full((2,6),.2)
        populations=[]
        for side in range(2):
            population=np.clip(rng.normal(centers[side],deviation[side],size=(args.population,6)),0,1)
            population[args.population//2:]=rng.uniform(0,1,size=(args.population-args.population//2,6))
            population[0]=centers[side];populations.append(population)
        best_scores=np.full(2,np.inf);best_vectors=centers.copy();best_sources=[None,None];history=[];stagnation=0
        for generation in range(args.generations):
            parameters=[decode(populations[0][i],populations[1][i]) for i in range(args.population)]
            source=args.output/f'parameters-{generation:02d}.json';source.write_text(json.dumps(parameters,indent=2)+'\n')
            out=args.output/f'generation-{generation:02d}'
            command=[sys.executable,'-m','scripts.agent.real2sim.fit_leg_response_gpu','--reference',str(args.reference),
                     '--parameters',str(source),'--fit-until-s',str(report['duration_s']),'--feedback-validation',
                     '--rc-inputs',str(args.reference/'rc-inputs.npz'),'--output',str(out)]
            with (args.output/f'generation-{generation:02d}.log').open('w') as log:
                subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            trials=json.loads((out/'report.json').read_text())['trials']
            improved=False
            for side in range(2):
                scores=np.array([score(trial,side) for trial in trials]);order=np.argsort(scores)
                if scores[order[0]]<best_scores[side]:
                    best_scores[side]=scores[order[0]];best_vectors[side]=populations[side][order[0]]
                    best_sources[side]=dict(generation=generation,index=int(order[0]));improved=True
                elite=populations[side][order[:max(4,args.population//6)]]
                centers[side]=elite.mean(0);deviation[side]=np.maximum(elite.std(0),.05)*.9
                populations[side]=np.clip(rng.normal(centers[side],deviation[side],size=(args.population,6)),0,1)
                populations[side][0]=best_vectors[side]
                populations[side][-4:]=rng.uniform(0,1,size=(4,6))
            history.append(dict(generation=generation,best_side_scores_deg=best_scores.tolist(),sources=list(best_sources)))
            (args.output/'progress.json').write_text(json.dumps(history,indent=2)+'\n')
            print(json.dumps(history[-1]),flush=True)
            stagnation=0 if improved else stagnation+1
            if stagnation>=2:break
        selected=decode(*best_vectors)
        (args.output/'selected-parameters.json').write_text(json.dumps(selected,indent=2)+'\n')
        (args.output/'report.json').write_text(json.dumps(dict(scope='fixed-base development fit; no independent acceptance',
             seed=20261104,objective='per-side both-input RMSE +0.05peak +0.1terminal; reject negative discrete dissipation',
             histories=history,selected=selected,side_composition=best_sources,
             reason='two legs independent only in this fixed-base, no-contact diagnostic',
             maximum_generations=args.generations,population=args.population,network_forwards=0,policy_optimizer_updates=0),indent=2)+'\n')

    main()


def refine_leg_response_elastic():
    """Bounded full-trajectory Dahl resistance search; no policy training or hardware access."""
    import shutil
    import subprocess

    import numpy as np

    from scripts.agent.real2sim import refine_leg_response_joint as joint


    DIMENSIONS = 15


    def encode(profile, side):
        reference = joint.values(profile, 'spring_reference_force_n', 2, [150.] * 2)
        slope = joint.values(profile, 'spring_stiffness_n_m', 2, [0.] * 2)
        spring_damping = joint.values(profile, 'spring_damping_ns_m', 2, [50.] * 2)
        static = joint.values(profile, 'friction_nm', 4, [8.] * 4)
        positive = joint.values(profile, 'motor_dynamic_positive_nm', 4, static)
        negative = joint.values(profile, 'motor_dynamic_negative_nm', 4, static)
        velocity = joint.values(profile, 'motor_velocity_scale_rad_s', 4, [.02] * 4)
        stiffness = joint.values(profile, 'stiffness_nm_rad', 4, [250.] * 4)
        damping = joint.values(profile, 'damping_nms_rad', 4, [1.] * 4)
        vector = [(reference[side] - 50.) / 200., slope[side] / 5000., spring_damping[side] / 500.]
        for index in (2 * side, 2 * side + 1):
            capacity = max(static[index], 1e-12)
            vector.extend([joint.logarithm(capacity, .5, 30.),
                           (positive[index] / capacity - .02) / .98,
                           (negative[index] / capacity - .02) / .98,
                           joint.logarithm(velocity[index], .002, 1.),
                           joint.logarithm(stiffness[index], 20., 3000.),
                           joint.logarithm(damping[index], .01, 8.)])
        return np.clip(vector, 0., 1.)


    def decode(left, right, force_limits=(600., 600.)):
        profile = dict(friction_nm=[], damping_nms_rad=[], stiffness_nm_rad=[],
                       motor_dynamic_positive_nm=[], motor_dynamic_negative_nm=[],
                       motor_velocity_scale_rad_s=[], armature_kg_m2=[joint.ARMATURE] * 4,
                       spring_reference_force_n=[], spring_stiffness_n_m=[],
                       spring_damping_ns_m=[], spring_force_limit_n=list(force_limits))
        for vector in (left, right):
            x = np.asarray(vector, dtype=float)
            if x.shape != (DIMENSIONS,) or not np.isfinite(x).all() or np.any((x < 0.) | (x > 1.)):
                raise ValueError('Each side requires 15 finite normalized parameters in [0,1]')
            profile['spring_reference_force_n'].append(float(50. + 200. * x[0]))
            profile['spring_stiffness_n_m'].append(float(5000. * x[1]))
            profile['spring_damping_ns_m'].append(float(500. * x[2]))
            for offset in (3, 9):
                static = .5 * 60. ** x[offset]
                stiffness = 20. * 150. ** x[offset + 4]
                # 离散储能的下限与K相关；B仍可在下限以上拟合，不调力矩倍率或零点。
                damping = max(.0005 * stiffness + .05, .01 * 800. ** x[offset + 5])
                profile['friction_nm'].append(float(static))
                profile['motor_dynamic_positive_nm'].append(float(static * (.02 + .98 * x[offset + 1])))
                profile['motor_dynamic_negative_nm'].append(float(static * (.02 + .98 * x[offset + 2])))
                profile['motor_velocity_scale_rad_s'].append(float(.002 * 500. ** x[offset + 3]))
                profile['stiffness_nm_rad'].append(float(stiffness))
                profile['damping_nms_rad'].append(float(damping))
        return profile


    def run_candidates(parameters, output, references):
        output.mkdir(parents=True, exist_ok=False)
        source = output / 'parameters.json'
        joint.write_json(source, parameters)
        reports = []; report_paths = []
        for index, reference in enumerate(references):
            directory = output / f'trajectory-{index:02d}'
            command = [sys.executable, '-m', 'scripts.agent.real2sim.fit_leg_response_gpu',
                       '--reference', reference['reference'], '--parameters', str(source),
                       '--fit-until-s', str(reference['duration_s']), '--feedback-validation',
                       '--rc-inputs', reference['rc_inputs'], '--friction-law', 'elastic', '--output', str(directory)]
            joint.write_json(output / f'trajectory-{index:02d}-command.json', dict(argv=command,
                             inputs_sha256={str(source.resolve()): joint.sha256(source),
                                            reference['rc_inputs']: reference['rc_inputs_sha256']}))
            with (output / f'trajectory-{index:02d}.log').open('w') as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            path = directory / 'report.json'
            report = json.loads(path.read_text())
            if (report['physics_backend'] != 'mujoco_warp_gpu' or report['friction_law'] != 'elastic'
                    or report['objective_branches'] != ['recorded_torque', 'recorded_target_feedback']
                    or len(report['trials']) != len(parameters)
                    or report['fit_window_from_start_s'] != [0., reference['duration_s']]):
                raise ValueError(f'Incomplete full-trajectory dual-branch Dahl report: {path}')
            for candidate, trial in zip(parameters, report['trials']):
                if trial['parameters'] != candidate:
                    raise ValueError(f'Candidate order mismatch: {path}')
            reports.append(report); report_paths.append(str(path.resolve()))
            print(json.dumps(dict(completed_trajectory=index, report=str(path))), flush=True)
        scores = np.asarray([[joint.score([report['trials'][index] for report in reports], side)
                              for side in range(2)] for index in range(len(parameters))])
        joint.write_json(output / 'scores.json', dict(report_paths=report_paths,
                         candidate_side_scores_deg=[joint.finite_scores(row) for row in scores],
                         rejected_candidate_sides=np.argwhere(~np.isfinite(scores)).tolist()))
        return scores, report_paths


    def selfcheck():
        rng = np.random.default_rng(joint.SEED)
        for _ in range(60):
            profile = decode(*rng.uniform(0., 1., (2, DIMENSIONS)))
            encoded = [encode(profile, side) for side in range(2)]
            reconstructed = decode(*encoded)
            for key in profile:
                assert np.allclose(profile[key], reconstructed[key], rtol=1e-12, atol=1e-12), key
            static = np.asarray(profile['friction_nm'])
            assert np.all(np.asarray(profile['motor_dynamic_positive_nm']) <= static)
            assert np.all(np.asarray(profile['motor_dynamic_negative_nm']) <= static)
            assert np.all(np.asarray(profile['damping_nms_rad']) >= .0005 * np.asarray(profile['stiffness_nm_rad']) + .05)
            assert profile['armature_kg_m2'] == [joint.ARMATURE] * 4
        joint.selfcheck()
        print(json.dumps(dict(elastic_selfcheck='passed', dimensions_per_side=DIMENSIONS,
                             semantic_encoding_trials=60, physics_steps=0)))


    def main():
        parser = argparse.ArgumentParser(refine_leg_response_elastic.__doc__)
        parser.add_argument('--references', type=Path, nargs='+', action='append')
        parser.add_argument('--rc-inputs', type=Path, nargs='+', action='append')
        parser.add_argument('--seed-parameters', type=Path, nargs='+', action='append')
        parser.add_argument('--output', type=Path)
        parser.add_argument('--generations', type=int, default=3)
        parser.add_argument('--population', type=int, default=32)
        parser.add_argument('--selfcheck', action='store_true')
        args = parser.parse_args()
        if args.selfcheck:
            selfcheck(); return
        if not args.references or not args.seed_parameters or args.output is None:
            parser.error('--references, --seed-parameters and --output are required')
        if not 1 <= args.generations <= 4 or not 8 <= args.population <= 32:
            parser.error('Use 1..4 generations and 8..32 candidates')
        paths = [path for group in args.references for path in group]
        rc_paths = ([path for group in args.rc_inputs for path in group] if args.rc_inputs
                    else [path / 'rc-inputs.npz' for path in paths])
        if len(paths) != len(rc_paths) or len(set(path.resolve() for path in paths)) != len(paths):
            parser.error('References must be unique and have one corresponding RC cache each')
        references = [joint.reference_info(path, rc) for path, rc in zip(paths, rc_paths)]
        seed_paths = [path for group in args.seed_parameters for path in group]
        seeds = []
        for path in seed_paths:
            saved = json.loads(path.read_text())
            seeds.extend(saved if isinstance(saved, list) else [saved])
        if not seeds or len(seeds) > args.population:
            parser.error('Combined seed files must contain 1..population parameter profiles')
        force_limits = np.maximum(600., np.max([joint.values(seed, 'spring_force_limit_n', 2, [600.] * 2)
                                              for seed in seeds], axis=0)).tolist()
        args.output.mkdir(parents=True, exist_ok=False)
        shutil.copy2(Path(__file__), args.output / 'refine_leg_response_elastic.py')
        for index, path in enumerate(seed_paths):
            shutil.copy2(path, args.output / f'seed-parameters-{index:02d}.json')
        manifest = dict(scope='Fixed-base no-contact full-trajectory Dahl development fit', accepted=False,
                        seed=joint.SEED, family='independent_motor_elastic', references=references,
                        dimensions_per_side=DIMENSIONS, generations_limit=args.generations, population=args.population,
                        objective='Equal-weight trajectory/branch/joint RMS +0.05 worst peak +0.1 worst terminal (degrees)',
                        rejection='Feedback blocked or per-side minimum discrete dissipation below -1e-7 J',
                        initial_preload='Backend uses only initial pose/velocity and first recorded request',
                        fixed_armature_kg_m2=joint.ARMATURE, torque_gains_changed=False, joint_offsets_changed=False,
                        spring_force_limit_n=force_limits, source_sha256=joint.sha256(Path(__file__)),
                        network_forwards=0, policy_optimizer_updates=0)
        joint.write_json(args.output / 'manifest.json', manifest)
        rng = np.random.default_rng(joint.SEED)
        populations = []
        for side in range(2):
            encoded = np.asarray([encode(seed, side) for seed in seeds])
            population = np.clip(rng.normal(encoded[np.arange(args.population) % len(encoded)], .18), 0., 1.)
            population[:len(encoded)] = encoded
            explore = min(max(2, args.population // 8), args.population - len(encoded))
            if explore:
                population[-explore:] = rng.uniform(0., 1., (explore, DIMENSIONS))
            populations.append(population)
        best_scores = np.full(2, np.inf); best_vectors = np.zeros((2, DIMENSIONS))
        best_sources = [None, None]; history = []; stagnation = 0
        for generation in range(args.generations):
            parameters = [decode(populations[0][index], populations[1][index], force_limits)
                          for index in range(args.population)]
            scores, report_paths = run_candidates(parameters, args.output / f'generation-{generation:02d}', references)
            improved = False
            for side in range(2):
                order = np.argsort(scores[:, side]); finite = order[np.isfinite(scores[order, side])]
                if len(finite) and scores[finite[0], side] < best_scores[side] - 1e-9:
                    best_scores[side] = scores[finite[0], side]
                    best_vectors[side] = populations[side][finite[0]].copy()
                    best_sources[side] = dict(generation=generation, candidate_index=int(finite[0]), report_paths=report_paths)
                    improved = True
                if len(finite):
                    elite = populations[side][finite[:max(4, args.population // 6)]]
                    center = elite.mean(axis=0); deviation = np.maximum(elite.std(axis=0), .055) * .9
                    populations[side] = np.clip(rng.normal(center, deviation, (args.population, DIMENSIONS)), 0., 1.)
                else:
                    populations[side] = rng.uniform(0., 1., (args.population, DIMENSIONS))
                if np.isfinite(best_scores[side]):
                    populations[side][0] = best_vectors[side]
                explore = max(2, args.population // 8)
                populations[side][-explore:] = rng.uniform(0., 1., (explore, DIMENSIONS))
            stagnation = 0 if improved else stagnation + 1
            history.append(dict(generation=generation, report_paths=report_paths,
                                best_side_scores_deg=joint.finite_scores(best_scores), sources=list(best_sources),
                                stagnant_generations=stagnation))
            joint.write_json(args.output / 'progress.json', history)
            print(json.dumps(history[-1]), flush=True)
            if stagnation >= 2:
                break
        if not np.isfinite(best_scores).all():
            joint.write_json(args.output / 'report.json', dict(manifest, status='no_valid_candidate', history=history))
            raise RuntimeError('No passive unblocked candidate for both sides; see saved rejection scores')
        selected = decode(*best_vectors, force_limits)
        joint.write_json(args.output / 'selected-parameters.json', selected)
        combined, report_paths = run_candidates([selected], args.output / 'combined-verification', references)
        difference = np.abs(combined[0] - best_scores)
        matches = bool(np.isfinite(combined).all() and np.all(difference <= .02))
        joint.write_json(args.output / 'report.json', dict(manifest, status='completed_unaccepted', history=history,
                         selected_parameters=selected, side_composition=best_sources,
                         source_side_scores_deg=joint.finite_scores(best_scores),
                         combined_side_scores_deg=joint.finite_scores(combined[0]), combined_verification_reports=report_paths,
                         composition_score_difference_deg=joint.finite_scores(difference),
                         composition_replay_matches_within_0_02_deg=matches,
                         stop_reason='two stagnant generations' if stagnation >= 2 else 'generation budget reached',
                         limitations=['Effective fitted dynamics; not separately measured friction or spring properties',
                                      'All search references are development data, not independent hardware acceptance',
                                      'Leg composition applies only to this fixed-base no-contact model']))
        if not matches:
            raise RuntimeError('Combined single-candidate replay differs from side selection by more than .02 degrees')

    main()


def refine_length_response_fit():
    """Finite seeded search of effective plant parameters; frozen control, no policy training."""
    import subprocess
    import hashlib

    PROGRAM_SOURCE=Path(__file__).read_bytes()

    import numpy as np


    def encode(p):
        values=np.r_[p['static_nm'],p['kinetic_nm'],np.log(np.maximum(p['damping_nms_rad'],.1)),
                     p['bias_delta_nm'],p['length_stiffness_delta_nm_rad'],p.get('cross_stiffness_delta_nm_rad',0),
                     p.get('length_quadratic_delta_nm_rad2',0),np.log(np.maximum(np.broadcast_to(p.get('friction_recovery_s',0),(2,)),.01))]
        if p.get('seal_friction_route')=='dahl':
            fk=p['seal_kinetic_n']
            values=np.r_[values,p.get('seal_force_bias_n',0)+fk,fk,p['seal_static_n']-fk,
                         np.log(p['seal_bristle_stiffness_n_m']),np.log(max(p['seal_damping_ns_m'],1))]
        return values


    def decode(x,seed):
        p=dict(seed)
        p.update(static_nm=x[:2].tolist(),kinetic_nm=np.minimum(x[2:4],x[:2]).tolist(),
                 damping_nms_rad=np.exp(x[4:6]).tolist(),bias_delta_nm=x[6:8].tolist(),
                 length_stiffness_delta_nm_rad=float(x[8]),cross_stiffness_delta_nm_rad=float(x[9]),
                 length_quadratic_delta_nm_rad2=float(x[10]),friction_recovery_s=np.exp(x[11:13]).tolist())
        if len(x)>13:
            p.update(seal_force_bias_n=float(np.clip(x[13]-x[14],-100,150)),seal_kinetic_n=float(x[14]),
                     seal_static_n=float(x[14]+x[15]),seal_bristle_stiffness_n_m=float(np.exp(x[16])),
                     seal_damping_ns_m=float(np.exp(x[17])))
        return p


    def search_score(trial):
        values=[]
        for branch in trial['branches'].values():
            score=np.hypot(branch['length_rmse_mm'],branch['angle_rmse_deg']/.2)
            score+=.1*(branch['length_max_error_mm']/3+branch['angle_max_error_deg']/.5)
            values.append(float(score)+(1000 if branch['guard_stop_s'] is not None else 0))
        return max(values)


    def main():
        parser=argparse.ArgumentParser(refine_length_response_fit.__doc__)
        parser.add_argument('--inputs',type=Path,required=True)
        parser.add_argument('--seed-run',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--rounds',type=int,default=4)
        parser.add_argument('--population',type=int,default=40)
        parser.add_argument('--seconds',type=float,default=35.)
        args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        source=json.loads((args.seed_run/'report.json').read_text())
        for trial in source['trials']:trial['search_score']=search_score(trial)
        best=min(source['trials'],key=lambda p:p['search_score']);seed=best['parameters'];center=encode(seed)
        spread=np.array([.25,.25,.2,.2,.3,.3,.2,.2,2,1.5,7,.5,.5])
        if seed.get('seal_friction_route')=='dahl':
            spread[:4]=0.;spread[11:13]=0.  # Keep the constant motor-bearing resistance and inactive aging terms fixed.
        low=np.array([.1,.1,0,0,np.log(.1),np.log(.1),-5,-5,-10,-10,-10,np.log(.05),np.log(.05)])
        high=np.array([8,8,6,6,np.log(30),np.log(30),5,5,20,10,80,np.log(30),np.log(30)])
        if seed.get('seal_friction_route')=='dahl':
            spread=np.r_[spread,12,12,12,.5,.5]
            low=np.r_[low,-100,1,0,np.log(20000),np.log(1)]
            high=np.r_[high,400,200,150,np.log(1000000),np.log(15000)]
        active=np.flatnonzero(spread>0);covariance=np.diag(spread[active]**2)
        worker=Path(__file__).with_name('replay_length_response_gpu.py');worker_source=worker.read_bytes()
        (args.output/'refine_length_response_fit.py').write_bytes(PROGRAM_SOURCE)
        (args.output/'worker-source.py').write_bytes(worker_source)
        rng=np.random.default_rng(20261109);history=[];total=0
        for generation in range(args.rounds):
            vectors=np.tile(center,(args.population,1))
            vectors[:,active]+=rng.multivariate_normal(np.zeros(len(active)),covariance,size=args.population)
            vectors=np.clip(vectors,low,high)
            vectors[0]=encode(best['parameters'])
            ps=[decode(v,seed) for v in vectors]
            parameters=args.output/f'parameters-{generation:02d}.json';parameters.write_text(json.dumps(ps,indent=2)+'\n')
            run=args.output/f'round-{generation:02d}'
            assert worker.read_bytes()==worker_source,'Replay source changed during search'
            with (args.output/f'round-{generation:02d}.log').open('w') as log:
                subprocess.run([sys.executable,'-m','scripts.agent.real2sim.replay_length_response_gpu','--inputs',str(args.inputs),
                                '--parameters',str(parameters),'--seconds',str(args.seconds),'--output',str(run)],stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((run/'report.json').read_text());total+=result['new_gpu_environment_steps']
            assert result.get('program_sha256')==hashlib.sha256(worker_source).hexdigest()
            for trial in result['trials']:trial['search_score']=search_score(trial)
            ranked=sorted(result['trials'],key=lambda p:p['search_score'])
            if generation==0 or ranked[0]['search_score']<best['search_score']:best=ranked[0]
            elite=np.array([encode(v['parameters']) for v in ranked[:max(4,args.population//6)]])
            center=.5*encode(best['parameters'])+.5*elite.mean(0)
            empirical=np.cov(elite[:,active],rowvar=False,bias=True)
            covariance=.65*covariance+.35*empirical
            summary=dict(generation=generation,best=best,round_best_search_score=ranked[0]['search_score'],
                         score_definition='worst branch: hypot(length_RMSE_mm,angle_RMSE_deg/.2)+.1*(length_max_mm/3+angle_max_deg/.5)',
                         seconds=args.seconds,new_gpu_environment_steps=total)
            history.append(summary)
            (args.output/'progress.json').write_text(json.dumps(history,indent=2)+'\n')
            (args.output/'best-parameters.json').write_text(json.dumps([best['parameters']],indent=2)+'\n')
            print(json.dumps(summary),flush=True)

    main()


def select_leg_response_candidate():
    """Select one fixed diagnostic profile across paired development trajectories; no integration."""

    import numpy as np

    from scripts.agent.real2sim.refine_leg_response_joint import score

    parser=argparse.ArgumentParser(select_leg_response_candidate.__doc__)
    parser.add_argument('--report-pairs',type=Path,required=True,help='JSON list of [wide-report, original-report] paths')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    pairs=json.loads(args.report_pairs.read_text());rows=[];identities=None
    for paths in pairs:
        assert len(paths)==2
        reports=[json.loads(Path(p).read_text()) for p in paths]
        current=[(r['stream_sha256'],r['source_model_sha256'],r['steps_per_world']) for r in reports]
        if identities is None:identities=current
        assert current==identities,'Selection must use the same two complete input trajectories'
        assert all(r['physics_backend']=='mujoco_warp_gpu' for r in reports)
        assert len(reports[0]['trials'])==len(reports[1]['trials'])
        for index,trial in enumerate(reports[0]['trials']):
            assert trial['parameters']==reports[1]['trials'][index]['parameters']
            assert np.allclose(trial['parameters']['armature_kg_m2'],.015795),'Keep physical inertia fixed'
            values=[score([r['trials'][index] for r in reports],side) for side in (0,1)]
            rows.append(dict(reports=paths,index=index,side_scores_deg=[float(x) if np.isfinite(x) else None for x in values],
                             objective_deg=float(np.mean(values)) if np.isfinite(values).all() else None,
                             parameters=trial['parameters']))
    eligible=[r for r in rows if r['objective_deg'] is not None]
    assert eligible,'No candidate passed data/passivity/feedback eligibility'
    selected=min(eligible,key=lambda r:r['objective_deg'])
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(scope='one fixed profile chosen using two development recordings; not independent acceptance',
                objective='mean of per-side equal trajectory/branch/joint RMS + .05 worst peak + .1 worst terminal',
                candidate_comparisons=len(rows),eligible_comparisons=len(eligible),selected=selected,trials=rows,
                new_environment_steps=0,policy_training_updates=0)
    (args.output/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.output/'selected-parameters.json').write_text(json.dumps(selected['parameters'],indent=2)+'\n')
    (args.output/'single-candidate.json').write_text(json.dumps([selected['parameters']],indent=2)+'\n')
    print(json.dumps({k:v for k,v in selected.items() if k!='parameters'},indent=2))
