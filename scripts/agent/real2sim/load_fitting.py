"""real2sim / load fitting. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def fit_leg_inverse_load_friction():
    """Finite compression-dependent resistance inverse fits; CPU only and no free replay."""

    import numpy as np
    from scipy.optimize import lsq_linear

    from scripts.agent.real2sim import fit_leg_inverse_curve as curve


    def design(data,side,length):
        sl=slice(side*2,side*2+2);v=data['velocity'][:,sl];basis=data['spring_basis_nm_per_n'][:,sl,side]
        compression=data['compression'][:,side]
        scale=np.ones(len(v)) if length is None else np.exp(-compression/length)
        columns=[basis,basis*((compression-.005)/.09)[:,None],basis*(-data['qvel'][:,curve.SLIDE_INDEX[side]]/.1)[:,None]]
        for component in ((v>0)*scale[:,None],-(v<0).astype(float)*scale[:,None],v):
            for i in range(2):
                c=np.zeros_like(v);c[:,i]=component[:,i];columns.append(c)
        matrix=np.stack(columns,axis=-1);target=data['target'][:,sl]
        mask=abs(v)>.03;mask[:10]=mask[-10:]=False
        weight=np.broadcast_to(1./np.sqrt(np.maximum(mask.sum(0),1))[None,:],mask.shape)
        return matrix,target,mask,weight


    def decode(x,length):
        return dict(spring_reference_force_n=float(x[0]),spring_stiffness_n_m=float(x[1]/.09),spring_damping_ns_m=float(x[2]*10.),
                    dynamic_positive_at_zero_compression_nm=x[3:5].tolist(),dynamic_negative_at_zero_compression_nm=x[5:7].tolist(),
                    damping_nms_rad=x[7:9].tolist(),compression_decay_length_m=length)


    def evaluate(data,side,x,length):
        matrix,target,mask,_=design(data,side,length);prediction=matrix@x;error=prediction-target;sl=slice(side*2,side*2+2)
        force=x[0]+x[1]/.09*(data['compression'][:,side]-.005)-x[2]*10.*data['qvel'][:,curve.SLIDE_INDEX[side]]
        resistance=target-data['spring_basis_nm_per_n'][:,sl,side]*force[:,None];power=resistance*data['velocity'][:,sl]
        total=np.zeros_like(mask,bool);total[10:-10]=True
        scale=np.ones(len(mask)) if length is None else np.exp(-data['compression'][:,side]/length)
        return dict(moving_rmse_nm=[float(np.sqrt(np.mean(error[mask[:,i],i]**2))) for i in range(2)],
                    moving_p95_error_nm=[float(np.percentile(abs(error[mask[:,i],i]),95)) for i in range(2)],
                    negative_resistance_work_j=np.trapezoid(np.minimum(power,0),data['time_s'],axis=0).tolist(),
                    negative_power_fraction=[float(np.mean(power[mask[:,i],i]<-.01)) for i in range(2)],
                    spring_force_range_n=[float(force.min()),float(force.max())],
                    compression_range_m=[float(data['compression'][:,side].min()),float(data['compression'][:,side].max())],
                    friction_scale_range=[float(scale.min()),float(scale.max())])


    def fit(datasets,all_data,side,length):
        matrices=[];targets=[]
        for data in datasets:
            a,b,mask,w=design(data,side,length);matrices.append(a[mask]*w[mask,None]);targets.append(b[mask]*w[mask])
        a=np.concatenate(matrices);b=np.concatenate(targets);weights=np.ones(len(b));iterations=6
        # The grid changes only the geometric decay, never gain, sign, zero or mass.
        low=np.zeros(9);high=np.r_[300.,450.,100.,np.full(4,150.),np.full(2,30.)]
        for _ in range(iterations):
            result=lsq_linear(a*weights[:,None],b*weights,bounds=(low,high),tol=1e-11,max_iter=200)
            residual=a@result.x-b;scale=max(.5*np.median(abs(residual))/.6745,1e-4)
            weights=np.sqrt(np.minimum(1.,2.*scale/np.maximum(abs(residual),1e-12)))
        x=result.x;metrics={d['name']:evaluate(d,side,x,length) for d in all_data}
        train_score=float(np.sqrt(np.mean(np.concatenate([np.asarray(metrics[d['name']]['moving_rmse_nm'])**2 for d in datasets]))))
        return dict(parameters=decode(x,length),metrics=metrics,balanced_train_rmse_nm=train_score,
                    normalized_design_condition=float(np.linalg.cond(a)),irls_iterations=iterations,
                    optimizer_iterations=result.nit,active_bounds=result.active_mask.tolist(),
                    minimum_spring_force_n=min(m['spring_force_range_n'][0] for m in metrics.values()),
                    maximum_spring_force_n=max(m['spring_force_range_n'][1] for m in metrics.values()))


    def profile(left,right):
        p=dict(spring_reference_force_n=[],spring_stiffness_n_m=[],spring_damping_ns_m=[],spring_force_limit_n=[400.,400.],
               friction_nm=[],motor_dynamic_positive_nm=[],motor_dynamic_negative_nm=[],damping_nms_rad=[],
               armature_kg_m2=[.015795]*4,motor_velocity_scale_rad_s=[.03]*4,motor_compression_decay_length_m=[])
        for r in (left,right):
            x=r['parameters'];positive=x['dynamic_positive_at_zero_compression_nm'];negative=x['dynamic_negative_at_zero_compression_nm']
            for key in ('spring_reference_force_n','spring_stiffness_n_m','spring_damping_ns_m'):p[key].append(x[key])
            p['motor_compression_decay_length_m'].append(x['compression_decay_length_m'] or 1e6)
            p['motor_dynamic_positive_nm'].extend(np.maximum(positive,.02).tolist());p['motor_dynamic_negative_nm'].extend(np.maximum(negative,.02).tolist())
            p['friction_nm'].extend((1.1*np.maximum(np.maximum(positive,negative),.02)).tolist());p['damping_nms_rad'].extend(x['damping_nms_rad'])
        return p


    def main():
        parser=argparse.ArgumentParser(fit_leg_inverse_load_friction.__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--original',type=Path,required=True)
        args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        datasets=[curve.load('wide',curve.ROOT/'inverse-preload-hypothesis'),curve.load('original',args.original),curve.load('slow',curve.ROOT/'inverse-near-slow'),curve.load('fast',curve.ROOT/'inverse-near-fast')]
        grid=[None,.005,.01,.02,.04,.08];runs={};selected=[]
        for side in range(2):
            side_runs=[]
            for length in grid:
                key=f'side{side}-lambda{length}';runs[key]=fit(datasets[:2],datasets,side,length);side_runs.append((key,runs[key]));print(key,runs[key]['balanced_train_rmse_nm'],flush=True)
            ordered=sorted(side_runs[1:],key=lambda item:item[1]['balanced_train_rmse_nm']);selected.append(ordered)
        candidates=[profile(selected[0][rank][1],selected[1][rank][1]) for rank in range(2)]
        candidates.append(profile(runs['side0-lambdaNone'],runs['side1-lambdaNone']))
        labels=[dict(left=selected[0][rank][0],right=selected[1][rank][0]) for rank in range(2)]+[dict(left='side0-lambdaNone',right='side1-lambdaNone')]
        (args.output/'parameters.json').write_text(json.dumps(candidates,indent=2)+'\n');(args.output/'seed-sources.json').write_text(json.dumps(labels,indent=2)+'\n')
        result=dict(scope='conditional measured-path inverse fit seeds; no free simulation or physical parameter acceptance',
          formula='F=Fref+k*(x-.005)-C*v_slide; dry resistance=Fd_direction_at_x0*exp(-x/lambda); plus B*v_motor',
          initial_static_friction='unknown; moving samples only, GPU Fs0=1.1*max(Fd0 positive,Fd0 negative)',
          fitting_datasets=['wide','original'],fixed_development_crosschecks=['slow','fast'],lambda_grid_m=grid,
          environment_steps=0,policy_optimizer_updates=0,runtime_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runs=runs,
          caveats=['Resistance depends on leg geometry; this is an effective coupled approximation, not isolated motor friction',
                   'Zero-compression resistance is extrapolated below the observed minimum of about3.6mm',
                   'Spring curves and direction-dependent resistance remain correlated in inverse dynamics'])
        (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        for p in candidates:
            assert np.all(np.array(p['motor_dynamic_positive_nm'])<=p['friction_nm']) and np.all(np.array(p['motor_dynamic_negative_nm'])<=p['friction_nm'])
        verification=[]
        for side in range(2):
            for length in grid:
                run=runs[f'side{side}-lambda{length}'];p=run['parameters'];x=np.r_[p['spring_reference_force_n'],p['spring_stiffness_n_m']*.09,p['spring_damping_ns_m']/10,p['dynamic_positive_at_zero_compression_nm'],p['dynamic_negative_at_zero_compression_nm'],p['damping_nms_rad']]
                for data in datasets:
                    a,_,_,_=design(data,side,length);sl=slice(side*2,side*2+2);v=data['velocity'][:,sl];s=np.ones(len(v)) if length is None else np.exp(-data['compression'][:,side]/length)
                    force=x[0]+x[1]/.09*(data['compression'][:,side]-.005)-x[2]*10*data['qvel'][:,curve.SLIDE_INDEX[side]]
                    direct=data['spring_basis_nm_per_n'][:,sl,side]*force[:,None]+np.where(v>0,x[3:5],-x[5:7])*s[:,None]+v*x[7:9]
                    difference=float(np.max(abs(a@x-direct)));assert difference<1e-12;verification.append(difference)
        (args.output/'verification.json').write_text(json.dumps(dict(scope='load-model algebra only',maximum_reconstruction_error_nm=max(verification),checks=len(verification),environment_steps=0),indent=2)+'\n')

    main()


def fit_leg_load_potential():
    """Fit a bounded state-dependent conservative load plus nonnegative resistance; no integration."""

    import numpy as np
    from scipy.optimize import least_squares,lsq_linear

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse
    from scripts.agent.real2sim import leg_load_potential as potential

    parser=argparse.ArgumentParser(fit_leg_load_potential.__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    sources=[('wide',root/'inverse-preload-hypothesis'),('original',Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original')),
             ('slow',root/'inverse-near-slow'),('fast',root/'inverse-near-fast')]
    datasets=[inverse.load(name,path) for name,path in sources]
    designs=[]
    for data in datasets:
        q=data['qpos'][:,inverse.MOTOR_INDEX];v=data['velocity'];basis=data['spring_basis_nm_per_n']
        spring=150.-50.*data['qvel'][:,inverse.SLIDE_INDEX]
        target=data['target']-np.einsum('tij,tj->ti',basis,spring)
        matrix=np.zeros((len(q),4,24))
        for column in range(16):
            coefficients=np.zeros((2,8));coefficients.flat[column]=1.
            matrix[:,:,column]=potential.evaluate(q,coefficients)[1]
        for j in range(4):
            matrix[:,j,16+j]=np.sign(v[:,j]);matrix[:,j,20+j]=v[:,j]
        moving=abs(v)>.03;moving[:10]=moving[-10:]=False
        quiet=abs(v)<.005;quiet[:10]=quiet[-10:]=False
        designs.append((data,matrix,target,moving,quiet))
    low=np.r_[np.full(16,-20.),np.full(4,.05),np.full(4,.05)]
    high=np.r_[np.full(16,20.),np.full(4,10.),np.full(4,10.)]
    results=[];profiles=[]
    for regularization in (.01,.03,.1):
        # 只用移动样本初始化；静止负载是摩擦区间，不能强行等于零。
        aa=[];bb=[]
        for _,matrix,target,moving,_ in designs:
            w=np.broadcast_to(1./np.sqrt(moving.sum(0)),moving.shape)
            aa.append(matrix[moving]*w[moving,None]);bb.append(target[moving]*w[moving])
        a=np.concatenate(aa);b=np.concatenate(bb)
        initial=lsq_linear(a,b,bounds=(low,high)).x
        def residual(x):
            values=[]
            for _,matrix,target,moving,quiet in designs:
                error=matrix@x-target
                values.append(error[moving]*np.broadcast_to(1./np.sqrt(moving.sum(0)),moving.shape)[moving])
                passive=matrix[:,:,:16]@x[:16]-target
                excess=np.maximum(abs(passive)-x[16:20],0.)
                values.append(.5*excess[quiet]*np.broadcast_to(1./np.sqrt(quiet.sum(0)),quiet.shape)[quiet])
            return np.r_[np.concatenate(values),regularization*x[:16]]
        fit=least_squares(residual,initial,bounds=(low,high),max_nfev=150)
        x=fit.x;metrics={}
        for data,matrix,target,moving,quiet in designs:
            error=matrix@x-target
            metrics[data['name']]=dict(moving_rmse_nm=[float(np.sqrt(np.mean(error[moving[:,j],j]**2))) for j in range(4)])
        base=dict(load_potential_coefficients_nm=x[:16].reshape(2,8).tolist(),friction_nm=x[16:20].tolist(),
                  damping_nms_rad=x[20:24].tolist(),armature_kg_m2=[.015795]*4,
                  spring_reference_force_n=[150.]*2,spring_stiffness_n_m=[0.]*2,spring_damping_ns_m=[50.]*2,spring_force_limit_n=[600.]*2)
        for static_ratio in (1.,1.5,2.5):
            profile=dict(base);profile['friction_nm']=(x[16:20]*static_ratio).tolist()
            profile.update(motor_dynamic_positive_nm=x[16:20].tolist(),motor_dynamic_negative_nm=x[16:20].tolist(),motor_velocity_scale_rad_s=[.02]*4)
            profiles.append(profile)
        results.append(dict(regularization=regularization,parameters=base,metrics=metrics,nfev=fit.nfev))
    rng=np.random.default_rng(7);q=rng.normal(size=(100,4));c=np.asarray(results[0]['parameters']['load_potential_coefficients_nm']);_,force=potential.evaluate(q,c)
    errors=[]
    for j in range(4):
        step=np.zeros(4);step[j]=1e-6
        derivative=(potential.evaluate(q+step,c)[0]-potential.evaluate(q-step,c)[0])/2e-6
        errors.append(float(np.max(abs(derivative-force[:,j]))))
    assert max(errors)<1e-7
    (args.output/'parameters.json').write_text(json.dumps(profiles,indent=2)+'\n')
    report=dict(scope='effective conservative-load correction fitted from current state; not physical component calibration or autonomous replay acceptance',
                force_uses_time=False,force_uses_future_reference=False,all_data_are_development=True,environment_steps=0,
                source_hashes={str(path/'inverse-loads.npz'):hashlib.sha256((path/'inverse-loads.npz').read_bytes()).hexdigest() for _,path in sources},
                gradient_check_max_error_nm=max(errors),results=results)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(gradient_error=max(errors),fits=[r['metrics'] for r in results]),indent=2))


def fit_leg_mass_load():
    """Conditional rigid-body load sensitivity, without physics integration or source-model edits."""

    import mujoco
    import numpy as np
    from scipy.optimize import lsq_linear

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse


    GROUPS=[['lf0'],['lf1'],['lfwheel'],['lf00','lf01','lf02','lf03'],
            ['rf0'],['rf1'],['rfwheel'],['rf00','rf01','rf02','rf03']]

    parser=argparse.ArgumentParser(fit_leg_mass_load.__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    sources=[('wide',root/'inverse-preload-hypothesis'),('original',Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original')),
             ('slow',root/'inverse-near-slow'),('fast',root/'inverse-near-fast')]
    models=[]
    for group in [None]+GROUPS:
        model=mujoco.MjModel.from_xml_path(str(root/'input-wide/fixed-base-model.xml'))
        model.dof_armature[[0,10,5,14]]=.015795
        if group:
            ids=[model.body(name).id for name in group]
            model.body_mass[ids]*=2.;model.body_inertia[ids]*=2.
        mujoco.mj_setConst(model,mujoco.MjData(model));models.append((model,mujoco.MjData(model)))
    all_data=[]
    for name,path in sources:
        dataset=inverse.load(name,path);indices=np.arange(10,len(dataset['qpos'])-10,3);basis=[]
        model,data=models[0];mv=inverse.MOTOR_INDEX;wheel=[model.joint(n).dofadr[0] for n in ('lfwheel','rfwheel')]
        passive=[i for i in range(model.nv) if i not in list(mv)+wheel]
        for index in indices:
            q=dataset['qpos'][index];v=dataset['qvel'][index];a=dataset['qacc'][index]
            data.qpos[:]=q;data.qvel[:]=v;mujoco.mj_forward(model,data)
            mask=data.efc_type[:data.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY
            jac=data.efc_J.reshape(data.nefc,model.nv)[mask]
            tangent=np.zeros((model.nv,4));tangent[mv]=np.eye(4)
            tangent[passive]=np.linalg.lstsq(jac[:,passive],-jac[:,mv],rcond=None)[0]
            forces=[]
            for altered,work in models:
                work.qpos[:]=q;work.qvel[:]=v;work.ctrl[:]=0.;mujoco.mj_forward(altered,work)
                inertia=np.empty(altered.nv);mujoco.mj_mulM(altered,work,inertia,a)
                forces.append(tangent.T@(inertia+work.qfrc_bias))
            basis.append((np.asarray(forces)[1:]-forces[0]).T)
        a,b,moving,labels,low,high=inverse.design(dataset,fit_damping=True)
        a=a[indices];b=b[indices];moving=moving[indices];basis=np.asarray(basis)
        # 基线已含名义质量，额外列拟合质量相对名义值的差。
        a=np.concatenate((a,basis),axis=-1);low=np.r_[low,np.full(8,-.75)];high=np.r_[high,np.full(8,3.)]
        all_data.append(dict(name=name,a=a,b=b,mask=moving,labels=labels,low=low,high=high))
        np.savez_compressed(args.output/(name+'-regressor.npz'),a=a,b=b,mask=moving,indices=indices,mass_basis=basis)
    runs=[];profiles=[]
    for regularization in (.1,.5,2.):
        aa=[];bb=[]
        for d in all_data:
            w=np.broadcast_to(1./np.sqrt(np.maximum(d['mask'].sum(0),1)),d['mask'].shape)
            aa.append(d['a'][d['mask']]*w[d['mask'],None]);bb.append(d['b'][d['mask']]*w[d['mask']])
        a=np.concatenate(aa);b=np.concatenate(bb);prior=np.zeros((8,a.shape[1]));prior[:,-8:]=regularization*np.eye(8)
        result=lsq_linear(np.r_[a,prior],np.r_[b,np.zeros(8)],bounds=(all_data[0]['low'],all_data[0]['high']))
        x=result.x;profile=inverse.decode(x[:-8],all_data[0]['labels'],fit_damping=True)
        profile.update(friction_nm=np.maximum(profile['motor_dynamic_positive_nm'],profile['motor_dynamic_negative_nm']).tolist(),motor_velocity_scale_rad_s=[.02]*4,armature_kg_m2=[.015795]*4,spring_force_limit_n=[600.]*2,
                       diagnostic_body_mass_scales={body:float(1+x[-8+j]) for j,group in enumerate(GROUPS) for body in group})
        metrics={}
        for d in all_data:
            error=d['a']@x-d['b'];metrics[d['name']]=[float(np.sqrt(np.mean(error[d['mask'][:,j],j]**2))) for j in range(4)]
        runs.append(dict(regularization=regularization,parameters=profile,moving_rmse_nm=metrics));profiles.append(profile)
    (args.output/'parameters.json').write_text(json.dumps(profiles,indent=2)+'\n')
    report=dict(scope='conditional mass-load sensitivity only; masses are not measured or adopted',environment_steps=0,groups=GROUPS,runs=runs)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


def fit_leg_static_capacity():
    """Separate moving directional loss from configuration-dependent breakaway capacity; no integration."""

    import numpy as np
    from scipy.optimize import nnls

    from scripts.agent.real2sim import fit_leg_inverse_curve as inverse

    parser=argparse.ArgumentParser(fit_leg_static_capacity.__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path('artifacts/real2sim/h7-joint-response-refit-20261104-01')
    data=[inverse.load('wide',root/'inverse-preload-hypothesis'),inverse.load('original',Path('artifacts/real2sim/h7-joint-response-fit-20261104-02/inverse-seeds/inverse-original')),
          inverse.load('slow',root/'inverse-near-slow'),inverse.load('fast',root/'inverse-near-fast')]
    candidates=[]
    for reference in (100.,130.,160.,190.):
        for slope in (1000.,2000.,3000.,4000.):
            base=dict(friction_nm=[],motor_friction_bias_nm=[],damping_nms_rad=[],armature_kg_m2=[.015795]*4,
                      spring_reference_force_n=[reference]*2,spring_stiffness_n_m=[slope]*2,spring_damping_ns_m=[50.]*2,spring_force_limit_n=[600.]*2,
                      spring_extension_stop_m=[.007]*2,spring_extension_margin_m=[.001]*2)
            residuals=[];scores=[]
            for j in range(4):
                aa=[];bb=[];observations=[]
                for d in data:
                    force=reference+slope*(d['compression']-.005)-50.*d['qvel'][:,inverse.SLIDE_INDEX]
                    load=d['target']-np.einsum('tij,tj->ti',d['spring_basis_nm_per_n'],force)
                    v=d['velocity'][:,j];mask=(abs(v)>.03)&(d['compression'][:,j//2]>.008);mask[:10]=mask[-10:]=False
                    design=np.column_stack((v>0,-(v<0).astype(float),v))
                    aa.append(design[mask]/np.sqrt(max(mask.sum(),1)));bb.append(load[mask,j]/np.sqrt(max(mask.sum(),1)))
                    observations.append((d,load[:,j],mask))
                a=np.concatenate(aa);b=np.concatenate(bb);coeff=nnls(a,b)[0]
                positive=max(float(coeff[0]),.02);negative=max(float(coeff[1]),.02)
                base['friction_nm'].append((positive+negative)/2);base['motor_friction_bias_nm'].append((positive-negative)/2);base['damping_nms_rad'].append(max(float(coeff[2]),.1))
                scores.append(float(np.mean((a@coeff-b)**2)))
                residuals.append(observations)
            for decay in (.008,.02,.05):
                extra=[];quiet_violations=[]
                for j,observations in enumerate(residuals):
                    required=[]
                    for d,load,_ in observations:
                        mask=(abs(d['velocity'][:,j])<.005)&(d['compression'][:,j//2]>.008);mask[:10]=mask[-10:]=False
                        excess=np.maximum(abs(load-base['motor_friction_bias_nm'][j])-base['friction_nm'][j],0.)
                        required.extend((excess[mask]*np.exp(d['compression'][mask,j//2]/decay)).tolist())
                    amplitude=min(max(float(np.percentile(required,95)),.1),40.) if required else .1
                    extra.append(amplitude)
                    for d,load,_ in observations:
                        mask=(abs(d['velocity'][:,j])<.005)&(d['compression'][:,j//2]>.008)
                        capacity=base['friction_nm'][j]+amplitude*np.exp(-d['compression'][:,j//2]/decay)
                        quiet_violations.append(float(np.mean(np.maximum(abs(load[mask]-base['motor_friction_bias_nm'][j])-capacity[mask],0.)**2)))
                profile=dict(base,motor_static_excess_nm=extra,motor_static_decay_m=[decay]*2,motor_static_velocity_scale_rad_s=[.02]*4)
                score=float(np.sqrt(np.mean(scores))+.3*np.sqrt(np.mean(quiet_violations)))
                candidates.append(dict(parameters=profile,inverse_selection_score=score,moving_loss_mse=scores,quiet_violation_mse=quiet_violations))
    selected=sorted(candidates,key=lambda x:x['inverse_selection_score'])[:12]
    profiles=[]
    for c in selected:
        for scale in (.5,1.,1.5):
            p=dict(c['parameters']);p['motor_static_excess_nm']=(np.asarray(p['motor_static_excess_nm'])*scale).tolist();profiles.append(p)
    (args.output/'parameters.json').write_text(json.dumps(profiles,indent=2)+'\n')
    (args.output/'report.json').write_text(json.dumps(dict(scope='inverse-load development seeds only; extension-end samples excluded only from seed regression, never from GPU replay scoring',environment_steps=0,candidates=candidates,selected=selected),indent=2)+'\n')
    print(json.dumps(dict(candidates=len(profiles),best_inverse_score=selected[0]['inverse_selection_score'],best=selected[0]['parameters']),indent=2))


def identify_length_response_load():
    """Estimate right-leg load corrections from observed motion; no physics integration."""

    import mujoco
    import numpy as np
    from scipy.optimize import lsq_linear
    from scipy.signal import savgol_filter

    from scripts.agent.real2sim.control_leg_pose_gpu import mirror, gas_spring_force

    parser=argparse.ArgumentParser(identify_length_response_load.__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    identity=json.loads((args.inputs/'report.json').read_text())
    assert hashlib.sha256((args.inputs/'inputs.npz').read_bytes()).hexdigest()==identity['input_npz_sha256']
    config=next(Path(p) for p in identity['protected_sources'] if p.endswith('machine_config.c'))
    with np.load(args.inputs/'inputs.npz') as source:a={k:source[k] for k in source.files}
    baseline=json.loads((args.inputs/'baseline-parameters.json').read_text())
    pose=mirror.MirrorPose(args.inputs/'model.xml',config)
    model,data=pose.model,pose.data
    mq,mv=a['mq'].astype(int),a['mv'].astype(int)
    model.dof_damping[mv]=0
    wheels=[model.joint(n).dofadr[0] for n in mirror.MOTORS[4:]]
    passive=[i for i in range(model.nv) if i not in list(mv)+wheels]
    sq=[model.joint(s+'_spring2_joint').qposadr[0] for s in ('left','right')]
    sv=[model.joint(s+'_spring2_joint').dofadr[0] for s in ('left','right')]
    springs=[model.actuator(s+'_gas_spring_motor').id for s in ('left','right')]
    ix=np.arange(0,17501,5);time=a['time_s'][ix];dt=.01
    q=savgol_filter(a['real_q'][ix],11,3,axis=0)
    positions=[];closure=0
    for angles in q:
        for side in (0,1):assert pose._solve_leg(side,angles[side*2:side*2+2])
        closure=max(closure,max(pose.residual_m));positions.append(data.qpos.copy())
    positions=np.array(positions)
    velocity=savgol_filter(positions,11,3,deriv=1,delta=dt,axis=0)
    acceleration=savgol_filter(positions,11,3,deriv=2,delta=dt,axis=0)
    nominal=[];inertia=np.zeros(model.nv);tangent_error=0
    for i,(qfull,vfull,afull) in enumerate(zip(positions,velocity,acceleration)):
        data.qpos[:]=qfull;data.qvel[:]=vfull;data.ctrl[:]=0
        model.opt.gravity[:]=a['gravity'][ix[i]]
        data.ctrl[springs]=gas_spring_force(qfull[sq],vfull[sv])
        mujoco.mj_forward(model,data)
        mask=data.efc_type[:data.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY
        jac=data.efc_J.reshape(data.nefc,model.nv)[mask]
        tangent=np.zeros((model.nv,4));tangent[mv]=np.eye(4)
        tangent[passive],_,rank,_=np.linalg.lstsq(jac[:,passive],-jac[:,mv],rcond=None)
        assert rank==len(passive)
        tangent_error=max(tangent_error,float(abs(jac@tangent).max()))
        mujoco.mj_mulM(model,data,inertia,afull)
        nominal.append(tangent.T@(inertia+data.qfrc_bias-data.qfrc_passive-data.qfrc_actuator))
    nominal=np.array(nominal)
    known=np.array(baseline['bias_nm'])+(q-np.array(baseline['reference_q_model_rad']))@np.array(baseline['stiffness_nm_rad']).T
    residual=a['recorded_tau'][ix]-nominal-known
    u=np.array([-1.,1.])/np.sqrt(2);w=np.array([1.,1.])/np.sqrt(2)
    dq=q[:,2:]-np.array(baseline['reference_q_model_rad'])[2:]
    x,y=dq@u,dq@w
    v=velocity[:,mv[2:]]
    design=np.zeros((len(q),2,8))
    design[:,0,0]=1;design[:,1,1]=1
    design[:,:,2]=x[:,None]*u
    design[:,:,3]=x[:,None]*w+y[:,None]*u
    for j in (0,1):
        design[:,j,4+j]=np.tanh(v[:,j]/.01)
        design[:,j,6+j]=v[:,j]
    moving=(time[:,None]>5)&(time[:,None]<30)&(abs(v)>.03)
    matrix,target=design[moving],residual[:,2:][moving]
    low=[-10,-10,-40,-40,0,0,0,0];high=[10,10,40,40,10,10,30,30]
    weight=np.ones(len(target));regularizer=np.diag([.005,.005,.01,.01,.01,.01,.02,.02])
    for _ in range(6):
        fit=lsq_linear(np.vstack((matrix*weight[:,None],regularizer)),np.r_[target*weight,np.zeros(8)],bounds=(low,high),tol=1e-11)
        error=matrix@fit.x-target;weight=np.sqrt(np.minimum(1,.15/np.maximum(abs(error),1e-12)))
    b0,b1,kl,kc,f0,f1,d0,d1=fit.x
    unexplained=residual[:,2:]-(design[:,:,:4]@fit.x[:4])
    still=(time[:,None]>1)&(abs(v)<.01)
    capacity=[max(fit.x[4+j],np.percentile(abs(unexplained[still[:,j],j]),99)) for j in (0,1)]
    candidate=dict(static_nm=capacity,kinetic_nm=[f0,f1],velocity_scale_rad_s=[.02,.02],damping_nms_rad=[d0,d1],bias_delta_nm=[b0,b1],length_stiffness_delta_nm_rad=kl,cross_stiffness_delta_nm_rad=kc)
    report=dict(scope='inverse-motion seed, not free-running simulation validation',samples=len(q),input_identity=identity['input_npz_sha256'],new_physics_steps=0,
                closure_max_m=closure,tangent_max_error=tangent_error,moving_points=moving.sum(0).tolist(),moving_residual_rmse_nm=float(np.sqrt(np.mean(error**2))),candidate=candidate)
    np.savez_compressed(args.output/'inverse.npz',time_s=time,q=q,v=v,residual_nm=residual,design=design,moving=moving,parameters=fit.x)
    (args.output/'parameters.json').write_text(json.dumps([candidate],indent=2)+'\n')
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def refine_leg_static_capacity():
    """Finite full-trajectory differential evolution of directional breakaway resistance."""

    import numpy as np

    from scripts.agent.real2sim import refine_leg_response_joint as joint


    DIM=12


    def encode(p,side):
        f=np.asarray(p['friction_nm']);bias=np.asarray(p.get('motor_friction_bias_nm',[0.]*4))
        extra=p.get('motor_static_excess_nm',[1.]*4);decay=p.get('motor_static_decay_m',[.02]*2)
        values=[(p['spring_reference_force_n'][side]-50.)/200.,p['spring_stiffness_n_m'][side]/7000.,
                joint.logarithm(p.get('spring_damping_ns_m',[50.]*2)[side],10.,500.),joint.logarithm(decay[side],.005,.1)]
        for j in (side*2,side*2+1):
            values.extend([joint.logarithm(f[j]+bias[j],.02,8.),joint.logarithm(f[j]-bias[j],.02,8.),
                           joint.logarithm(p['damping_nms_rad'][j],.05,5.),joint.logarithm(extra[j],.1,40.)])
        return np.clip(values,0.,1.)


    def decode(left,right):
        p=dict(friction_nm=[],motor_friction_bias_nm=[],damping_nms_rad=[],motor_static_excess_nm=[],motor_static_decay_m=[],
               motor_static_velocity_scale_rad_s=[.02]*4,armature_kg_m2=[.015795]*4,spring_reference_force_n=[],spring_stiffness_n_m=[],
               spring_damping_ns_m=[],spring_force_limit_n=[600.]*2,spring_extension_stop_m=[.007]*2,spring_extension_margin_m=[.001]*2)
        for x in (left,right):
            p['spring_reference_force_n'].append(float(50.+200.*x[0]));p['spring_stiffness_n_m'].append(float(7000.*x[1]))
            p['spring_damping_ns_m'].append(float(10.*50.**x[2]));p['motor_static_decay_m'].append(float(.005*20.**x[3]))
            for offset in (4,8):
                positive=.02*400.**x[offset];negative=.02*400.**x[offset+1]
                p['friction_nm'].append(float((positive+negative)/2));p['motor_friction_bias_nm'].append(float((positive-negative)/2))
                p['damping_nms_rad'].append(float(.05*100.**x[offset+2]));p['motor_static_excess_nm'].append(float(.1*400.**x[offset+3]))
        return p


    def score(reports,side):
        section=slice(2*side,2*side+2)
        base=joint.score(reports,side)
        if not np.isfinite(base):return base
        span=[]
        for r in reports:
            real=np.asarray(r['real_motor_span_deg'])[section]
            for key in ('all_motor_span_deg','feedback_motor_span_deg'):
                span.extend(abs(np.asarray(r[key])[section]-real))
        return base+.08*float(np.sqrt(np.mean(np.square(span))))


    def evaluate(parameters,output,references):
        _,paths=joint.run_candidates(parameters,output,references)
        reports=[json.loads(Path(path).read_text()) for path in paths]
        values=np.asarray([[score([r['trials'][i] for r in reports],side) for side in (0,1)] for i in range(len(parameters))])
        joint.write_json(output/'selection-scores.json',dict(scores=[joint.finite_scores(row) for row in values],reports=paths))
        return values,paths


    def main():
        parser=argparse.ArgumentParser(refine_leg_static_capacity.__doc__);parser.add_argument('--references',nargs='+',type=Path,required=True)
        parser.add_argument('--rc-inputs',nargs='+',type=Path,required=True);parser.add_argument('--seeds',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True);parser.add_argument('--population',type=int,default=48)
        parser.add_argument('--generations',type=int,default=8)
        args=parser.parse_args();assert len(args.references)==len(args.rc_inputs) and 12<=args.population<=64 and 1<=args.generations<=12
        refs=[joint.reference_info(p,rc) for p,rc in zip(args.references,args.rc_inputs)]
        seeds=json.loads(args.seeds.read_text());assert len(seeds)<=args.population
        args.output.mkdir(parents=True,exist_ok=False)
        joint.write_json(args.output/'manifest.json',dict(scope='fixed-base full-trajectory development fit only',references=refs,population=args.population,generations=args.generations,
                         objective='joint both-input RMSE/peak/terminal score +0.08 activity-span RMSE; original final gates unchanged',seed=20261104,accepted=False,physics_source='fit_leg_response_gpu',policy_training_updates=0))
        rng=np.random.default_rng(20261104);population=[]
        for side in (0,1):
            seed=np.asarray([encode(p,side) for p in seeds]);x=np.clip(rng.normal(seed[np.arange(args.population)%len(seed)],.15),0,1)
            x[:len(seed)]=seed;x[-4:]=rng.uniform(0,1,(4,DIM));population.append(x)
        profiles=[decode(population[0][i],population[1][i]) for i in range(args.population)]
        values,paths=evaluate(profiles,args.output/'generation-00',refs);history=[]
        for generation in range(args.generations):
            best=np.argmin(values,axis=0);entry=dict(generation=generation,best_side_scores=[float(values[best[s],s]) for s in (0,1)],reports=paths)
            history.append(entry);joint.write_json(args.output/'progress.json',history);print(json.dumps(entry),flush=True)
            selected=decode(population[0][best[0]],population[1][best[1]])
            joint.write_json(args.output/'selected-parameters.json',selected)
            if generation==args.generations-1:break
            trials=[]
            for side in (0,1):
                x=population[side];proposed=[]
                for i in range(args.population):
                    pool=[j for j in range(args.population) if j!=i];a,b,c=rng.choice(pool,3,replace=False)
                    if i%3==0:mutant=x[best[side]]+.6*(x[a]-x[b])
                    else:mutant=x[a]+.8*(x[b]-x[c])
                    cross=rng.random(DIM)<.8;cross[rng.integers(DIM)]=True
                    proposed.append(np.clip(np.where(cross,mutant,x[i]),0,1))
                trials.append(np.asarray(proposed))
            profiles=[decode(trials[0][i],trials[1][i]) for i in range(args.population)]
            candidate_scores,paths=evaluate(profiles,args.output/f'generation-{generation+1:02d}',refs)
            for side in (0,1):
                improve=candidate_scores[:,side]<values[:,side]
                population[side][improve]=trials[side][improve];values[improve,side]=candidate_scores[improve,side]
        final_scores,final_paths=evaluate([selected],args.output/'combined-verification',refs)
        joint.write_json(args.output/'report.json',dict(status='candidate_unaccepted',selected=selected,history=history,combined_scores=joint.finite_scores(final_scores[0]),
                         combined_reports=final_paths,source_scores=history[-1]['best_side_scores'],new_policy_training_updates=0,
                         limitations=['All selection traces are development data','Composite-side selection is valid only for fixed-base contact-disabled model','Full four-trace gates remain required']))

    main()


def seed_total_length_load():
    """Build smooth empirical two-motor load tables versus length after nominal inverse dynamics."""

    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from scripts.agent.real2sim.control_leg_pose_gpu import leg_pose

    parser=argparse.ArgumentParser(seed_total_length_load.__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(exist_ok=False)
    with np.load('artifacts/length-response-fit/20261110-nonlinear-axial-seed-01/inverse.npz') as a:
        time=a['time_s'];q=a['qpos'];v=a['qvel'];required=a['required_motor_nm'];mask=time>1
    with np.load('artifacts/length-response-fit/20261109-inputs-02/inputs.npz') as a:
        mq=a['mq'].astype(int);mv=a['mv'].astype(int);sign=a['sign'];zero=a['zero']
    length=leg_pose(q[:,mq]*sign+zero)[0][:,1];knots=np.linspace(.187,.252,23)
    old=json.loads(Path('artifacts/length-response-fit/20261109-bristle-final-full-01/parameters.json').read_text())[0]
    profiles=[old]
    for dry in (.1,.5,1.):
        for damp in (0.,.5,2.):
            target=-required+dry*np.tanh(v[:,mv[2:]]/.01)+damp*v[:,mv[2:]]
            values=[]
            for x in knots:
                distance=abs(length-x);chosen=mask&(distance<.003)
                if chosen.sum()<3:
                    selected=np.argsort(np.where(mask,distance,np.inf))[:5]
                    chosen=np.zeros(len(length),dtype=bool);chosen[selected]=True
                values.append(np.median(target[chosen],axis=0))
            values=gaussian_filter1d(np.array(values),.7,axis=0,mode='nearest')
            profiles.append(dict(old,remove_baseline_right_load=True,bias_delta_nm=[0.,0.],
                length_stiffness_delta_nm_rad=0.,cross_stiffness_delta_nm_rad=0.,length_quadratic_delta_nm_rad2=0.,
                static_nm=[dry,dry],kinetic_nm=[dry,dry],damping_nms_rad=[damp,damp],seal_static_n=0.,seal_kinetic_n=0.,
                seal_damping_ns_m=0.,seal_friction_route='slider',right_total_length_knots_m=knots.tolist(),right_total_length_load_nm=values.tolist()))
    (args.output/'parameters.json').write_text(json.dumps(profiles,indent=2)+'\n')
