"""Separate retract/extend moving-resistance tables with shared frozen gravity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    old=json.loads((PRIOR/"position-friction-fit.json").read_text())
    with np.load(PRIOR/"inverse-fit-inputs.npz") as z:d={k:z[k].copy() for k in z.files}
    x=d["design"];y=d["feedback_torque_Nm"];length=d["length_m"];motor=d["motor"];groups=d["group"];roles=d["split"];train=roles=="fit"
    direction=np.array([0 if "收腿" in g else 1 for g in groups]);knots=np.array(old["length_m"]);n=len(knots)
    # 重力和粘性项沿用上一版，只改变收、伸各自的非负运动阻力。
    gravity=x[:,:3]@old["effective_gravity_coefficients"]
    velocity=np.where(motor==0,x[:,5],x[:,6]);sign=np.sign(velocity)
    fixed=gravity+velocity*np.array(old["viscous_Nms_rad"])[motor];target=y-fixed
    hi=np.searchsorted(knots,length).clip(1,n-1);lo=hi-1;fraction=((length-knots[lo])/(knots[hi]-knots[lo])).clip(0,1)
    offset=(2*direction+motor)*n;rows=np.repeat(np.arange(len(y)),2)
    design=sparse.csr_matrix((np.column_stack((sign*(1-fraction),sign*fraction)).ravel(),(rows,np.column_stack((offset+lo,offset+hi)).ravel())),shape=(len(y),4*n))
    second=sparse.diags((np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)),(0,1,2),shape=(n-2,n));penalty=sparse.block_diag([second]*4,format="csr")
    weights=np.ones(len(y));folds=np.array(["/".join(g.split("/")[:3]) for g in groups])
    for group in np.unique(groups[train]):weights[(groups==group)&train]=1/np.sqrt(np.sum((groups==group)&train))
    def estimate(mask,strength):
        a=sparse.vstack((design[mask].multiply(weights[mask,None]),np.sqrt(strength)*penalty),format="csr")
        b=np.r_[target[mask]*weights[mask],np.zeros(penalty.shape[0])]
        solution=lsq_linear(a,b,bounds=(0,np.inf),tol=1e-9,lsmr_tol=1e-11,max_iter=100)
        if not solution.success:raise ValueError("Directional constrained fit did not converge")
        return solution.x
    candidates=[]
    for strength in (.0001,.001,.01,.1,1.):
        errors=[]
        for fold in np.unique(folds[train]):
            beta=estimate(train&(folds!=fold),strength);mask=train&(folds==fold)
            prediction=fixed+design@beta
            errors.append(float(np.mean((prediction[mask]-y[mask])**2)))
        candidates.append(dict(smoothing_lambda=strength,fold_mse=errors,cv_mse=float(np.mean(errors))))
    best=min(candidates,key=lambda c:c["cv_mse"]);threshold=best["cv_mse"]+np.std(best["fold_mse"],ddof=1)/np.sqrt(len(best["fold_mse"]))
    selected=max((c for c in candidates if c["cv_mse"]<=threshold),key=lambda c:c["smoothing_lambda"])
    beta=estimate(train,selected["smoothing_lambda"]);prediction=fixed+design@beta
    old_c=np.array([np.interp(l,knots,old["front_coulomb_Nm"] if m==0 else old["rear_coulomb_Nm"]) for l,m in zip(length,motor)])
    baseline=fixed+old_c*sign;metrics={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        metrics[role]={}
        for direction_id,label in enumerate(("retract","extend")):
            metrics[role][label]={}
            for m,name in enumerate(("front","rear")):
                mask=(roles==role)&(motor==m)&(direction==direction_id)
                def rmse(values):
                    return float(np.sqrt(np.mean([np.mean((values[mask&(groups==g)]-y[mask&(groups==g)])**2) for g in np.unique(groups[mask])])))
                metrics[role][label][name]=dict(shared_rmse_Nm=rmse(baseline),directional_rmse_Nm=rmse(prediction),samples=int(mask.sum()))
    result=dict(length_m=knots.tolist(),effective_gravity_coefficients=old["effective_gravity_coefficients"],viscous_Nms_rad=old["viscous_Nms_rad"],
        directions={label:dict(front_coulomb_Nm=beta[2*i*n:(2*i+1)*n].tolist(),rear_coulomb_Nm=beta[(2*i+1)*n:(2*i+2)*n].tolist()) for i,label in enumerate(("retract","extend"))},
        selected_smoothing=selected,cv_candidates=candidates,rmse_Nm=metrics,source_shared_fit_sha256=hashlib.sha256((PRIOR/"position-friction-fit.json").read_bytes()).hexdigest(),
        plan=json.loads((PRIOR/"identification-plan.json").read_text()),fixed_parameters=["gravity","viscous coefficients","CAD mass/COM/inertia","source sample filters and split"],
        switching="actual simulated leg velocity, not future source phase; +/-0.1mm/s deadband retains last direction",
        scope="left no-spring moving friction; direction changes resistance amplitude, joint friction still opposes actual joint velocity",
        limitations="direction-dependent magnitude may absorb unmodeled load; low-speed data do not independently identify static friction or inertia",adopted=False,learning_updates=0)
    (args.output/"directional-friction-fit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    np.savez_compressed(args.output/"inverse-predictions.npz",predicted_torque_Nm=prediction,shared_torque_Nm=baseline,direction=direction)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    for direction_id,(key,label,color) in enumerate((("retract","收腿","#2675b5"),("extend","伸腿","#d97d29"))):
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for m,name in enumerate(("左前髋","左后髋")):
            mask=(roles=="speed_check")&(direction==direction_id)&(motor==m);order=np.argsort(length[mask])
            axes[0,m].scatter(length[mask]*1000,y[mask],s=7,alpha=.35,label="10mm/s实测",color="#777777")
            axes[0,m].scatter(length[mask]*1000,prediction[mask],s=7,alpha=.6,label="分方向预测",color=color)
            axes[0,m].set(title=name,xlabel="实际腿长 / mm",ylabel="反馈/预测力矩 / 协议N·m")
            axes[1,m].plot(knots*1000,beta[(2*direction_id+m)*n:(2*direction_id+m+1)*n],color=color,label=label+"独立阻力表")
            axes[1,m].plot(knots*1000,old["front_coulomb_Nm" if m==0 else "rear_coulomb_Nm"],color="#888888",ls="--",label="原收伸共用表")
            axes[1,m].set(xlabel="实际腿长 / mm",ylabel="运动阻力幅值 / 协议N·m")
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.suptitle(label+"单独拟合 · 重力和惯量保持不变\n只用5/7.5mm/s前两轮选参；10mm/s为已查看的开发检查",fontsize=12)
        fig.tight_layout();fig.savefig(args.output/(key+"_fit.png"),dpi=160);plt.close(fig)
    print(json.dumps(dict(smoothing=selected["smoothing_lambda"],rmse=metrics),indent=2,ensure_ascii=False))


if __name__=="__main__":main()
