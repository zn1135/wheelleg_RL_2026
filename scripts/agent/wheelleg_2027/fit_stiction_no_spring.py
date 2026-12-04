"""Fit CAD-coordinate kinetic/static friction from training motion and sticking bands."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission

OBS=Path("artifacts/2027_wheelleg/20261127-no-spring-motion-diagnostic-v3")
PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with np.load(OBS/"observations.npz") as z:d={k:z[k].copy() for k in z.files}
    report=json.loads((OBS/"report.json").read_text());cases=report["cases"];shared=json.loads((PRIOR/"position-friction-fit.json").read_text())
    solver=StaticGeometry();knots=np.arange(.16,.310001,.005);transforms=[];errors=[]
    for length in knots:
        angles=angles_at(length,.03);solver.solve("left",angles);transforms.append(transmission(solver.model,solver.data,"left",angles))
    transforms=np.array(transforms)
    # 核对固定基座平面旋转是否改变映射，不能直接假设只依赖腿长。
    for length in (.17,.205,.245,.30):
        for phi in (0.,.06):
            angles=angles_at(length,phi);solver.solve("left",angles);actual=transmission(solver.model,solver.data,"left",angles)
            expected=np.array([[np.interp(length,knots,transforms[:,i,j]) for j in range(2)] for i in range(2)]);errors.append(float(abs(actual-expected).max()))
    if max(errors)>2e-4:raise ValueError("Length-only CAD friction conversion is inaccurate")
    matrices=np.stack([np.column_stack([np.interp(d["length"],knots,transforms[:,i,j]) for j in range(2)]) for i in range(2)],axis=1)
    velocity=np.linalg.solve(matrices.transpose(0,2,1),d["velocity"][:,:,None]).squeeze(2)
    moving_velocity=np.linalg.solve(matrices.transpose(0,2,1),d["velocity_200ms"][:,:,None]).squeeze(2)
    load=(matrices@d["raw_load"][:,:,None]).squeeze(2)
    train=np.array([cases[i]["role"]=="fit" for i in d["case"]]);direction=np.array([int(cases[i]["direction"]=="伸腿") for i in d["case"]])
    folds=np.array([cases[i]["dataset"]+"/"+str(cases[i]["round"]) for i in d["case"]]);weights=np.ones(len(train))
    for i in np.unique(d["case"][train]):weights[d["case"]==i]=1/np.sqrt(np.sum(d["case"]==i))
    n=len(knots);hi=np.searchsorted(knots,d["length"]).clip(1,n-1);lo=hi-1;fraction=((d["length"]-knots[lo])/(knots[hi]-knots[lo])).clip(0,1)
    interpolation=np.zeros((len(train),n));interpolation[np.arange(len(train)),lo]=1-fraction;interpolation[np.arange(len(train)),hi]=fraction
    smooth=np.diff(np.eye(n),n=2,axis=0);static=np.abs(velocity)<.003;moving=d["stable_moving"]&(abs(moving_velocity)>.015)
    def estimate(mask,vs,motor,di):
        base=mask&(direction==di);static_mask=base&static[:,motor]&(np.abs(d["acceleration"]).max(1)<.5)
        quantiles=[];locations=[];counts=[]
        for length in knots:
            selected=static_mask&(abs(d["length"]-length)<.005)
            if selected.sum()>=8:quantiles.append(np.quantile(abs(load[selected,motor]),.9));locations.append(length);counts.append(selected.sum())
        if len(locations)<3:raise ValueError("Insufficient observable static-load bins")
        # 90百分位是有效静止保持带候选，不作为直接测得的起动力矩。
        target=np.interp(knots,locations,quantiles);cs=lsq_linear(np.vstack((np.eye(n),np.sqrt(.1)*smooth)),np.r_[target,np.zeros(n-2)],bounds=(.05,np.inf),tol=1e-10).x
        selected=base&moving[:,motor];v=moving_velocity[selected,motor];decay=np.exp(-(v/vs)**2);w=weights[selected]
        a=interpolation[selected]*(1-decay)[:,None]*np.sign(v)[:,None]
        b=load[selected,motor]-np.sign(v)*decay*(interpolation[selected]@cs)
        solution=lsq_linear(np.vstack((a*w[:,None],np.sqrt(.1)*smooth)),np.r_[b*w,np.zeros(n-2)],bounds=(0,np.inf),tol=1e-10)
        if not solution.success:raise ValueError("Bounded kinetic-friction fit failed")
        return solution.x,np.maximum(cs,solution.x),dict(static_samples=int(static_mask.sum()),moving_samples=int(selected.sum()),static_bin_counts=counts)
    tables=[];selection=[]
    for motor in range(2):
        candidates=[]
        for vs in (.004,.008,.016,.032):
            losses=[]
            for fold in np.unique(folds[train]):
                error=[]
                for di in range(2):
                    ck,cs,_=estimate(train&(folds!=fold),vs,motor,di);mask=train&(folds==fold)&(direction==di)&moving[:,motor]
                    e=np.exp(-(moving_velocity[mask,motor]/vs)**2);pred=np.sign(moving_velocity[mask,motor])*((interpolation[mask]@ck)*(1-e)+(interpolation[mask]@cs)*e)
                    error.extend((pred-load[mask,motor])**2)
                losses.append(float(np.mean(error)))
            candidates.append(dict(velocity_scale_rad_s=vs,fold_mse=losses,cv_mse=float(np.mean(losses))))
        best=min(candidates,key=lambda c:c["cv_mse"]);threshold=best["cv_mse"]+np.std(best["fold_mse"],ddof=1)/2
        selected=min((c for c in candidates if c["cv_mse"]<=threshold),key=lambda c:c["velocity_scale_rad_s"])
        tables.append([estimate(train,selected["velocity_scale_rad_s"],motor,di) for di in range(2)]);selection.append(dict(selected=selected,candidates=candidates))
    result=dict(length_m=knots.tolist(),frame="actual CAD active joint axes; feedback load and speeds work-converted before fitting",effective_gravity_coefficients=shared["effective_gravity_coefficients"],
        directions={key:dict(kinetic_cad_Nm=np.column_stack([tables[m][di][0] for m in range(2)]).tolist(),static_cad_Nm=np.column_stack([tables[m][di][1] for m in range(2)]).tolist()) for di,key in enumerate(("retract","extend"))},
        velocity_scale_rad_s=[s["selected"]["velocity_scale_rad_s"] for s in selection],velocity_selection=selection,transform_length_m=knots.tolist(),transforms=transforms.tolist(),
        maximum_rotation_mapping_check_error=max(errors),scope="native MuJoCo friction constraint supports a stationary torque band; velocity-weakening bound uses simulated CAD velocity",
        kinetic_sample_definition="200ms position slope; original wire-midpoint speed/direction and low-acceleration checks; static candidates remain40ms spans",
        caveats=["static90percentile is a candidate holding band, not independently measured breakaway friction","no new inertia/COM fit","driver ranges unverified","source checks already inspected in development"],adopted=False,learning_updates=0)
    (args.output/"stiction-fit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(dict(velocity_scale_rad_s=result["velocity_scale_rad_s"],maximum_rotation_mapping_check_error=max(errors),coefficients=result["directions"]),indent=2))


if __name__=="__main__":main()
