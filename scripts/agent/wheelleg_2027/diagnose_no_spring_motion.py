"""Inspect complete no-spring motion residuals and observable sticking intervals."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from scripts.agent.wheelleg_2027.analyze_no_spring import local_slope

PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")
REPLAY=Path("artifacts/2027_wheelleg/20261127-no-spring-directional-free")


def local_range(time,value,window=.04):
    lower=deque();upper=deque();result=np.zeros(len(value));right=0
    for i,t in enumerate(time):
        while right<len(time) and time[right]<=t+window/2:
            while lower and value[lower[-1]]>=value[right]:lower.pop()
            while upper and value[upper[-1]]<=value[right]:upper.pop()
            lower.append(right);upper.append(right);right+=1
        while lower and time[lower[0]]<t-window/2:lower.popleft()
        while upper and time[upper[0]]<t-window/2:upper.popleft()
        result[i]=value[upper[0]]-value[lower[0]]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((REPLAY/"manifest.json").read_text());fit=json.loads((REPLAY/"directional-friction-fit.json").read_text());arrays=[];records=[]
    segments=json.loads((PRIOR/"analysis-report.json").read_text())["segments"]
    for dataset in dict.fromkeys(c["dataset"] for c in manifest["cases"]):
        with np.load(PRIOR/(dataset+".npz")) as z:d={k:z[k].copy() for k in z.files}
        raw=d["raw40"]
        for case in (c for c in manifest["cases"] if c["dataset"]==dataset):
            start,end=case["source_window_s"];time=raw[:,30].astype(float)/1000
            segment=next(s for s in segments if s["dataset"]==dataset and s["round"]==case["round"] and s["direction"]==case["direction"])
            mask=(raw[:,24]==5)&(raw[:,31]==3)&(raw[:,33]==segment["trial"])&(d["epoch"]==segment["epoch"])&(time>=start-.15)&(time<=end+.15)&(raw[:,26]==segment["half"])
            ids=np.flatnonzero(mask);t=time[ids];r=raw[ids];q=r[:,[4,8]].astype(float);v=local_slope(t,q,.04);a=local_slope(t,v,.12)
            slow_velocity=local_slope(t,q,.2);wire_velocity=r[:,[5,9]].astype(float)+45/4095;wire_acceleration=local_slope(t,wire_velocity,.04)
            position_range=np.column_stack([local_range(t,q[:,j]) for j in range(2)])
            length=d["length_m"][ids];phi=d["swing_rad"][ids];jac=d["jacobian"][ids]
            basis=np.zeros((len(ids),2,3));basis[:,0,0]=-9.81*.21*np.cos(q[:,0]+np.pi);basis[:,1,1]=-9.81*.21*np.cos(q[:,1]);basis[:,:,2]=-9.81*(np.cos(phi)[:,None]*jac[:,:,0]-length[:,None]*np.sin(phi)[:,None]*jac[:,:,1])
            gravity=basis@fit["effective_gravity_coefficients"];key="retract" if case["direction"]=="收腿" else "extend"
            resistance=np.column_stack([np.interp(length,fit["length_m"],fit["directions"][key][name]) for name in ("front_coulomb_Nm","rear_coulomb_Nm")])
            feedback=r[:,[6,10]].astype(float);raw_load=feedback-gravity;residual=raw_load-resistance*np.sign(v)
            # 用实际观测快照；静止判据同时看40ms角度范围及位置斜率，避开速度负半格。
            static=(position_range<=2*2*np.pi/65535)&(abs(v)<.003)&(abs(a).max(1)[:,None]<.5)
            moving=(abs(v)>.015)&(abs(a).max(1)[:,None]<.5)
            leg_rate=(jac[:,:,0]*slow_velocity).sum(1)
            stable_moving=(abs(slow_velocity)>.015)&(abs(wire_velocity)>.011)&(slow_velocity*wire_velocity>0)&(abs(wire_acceleration).max(1)[:,None]<=1.)
            stable_moving&=((leg_rate*np.sign(case["speed_mm_s"] if case["direction"]=="伸腿" else -case["speed_mm_s"])>0)&(abs(leg_rate)>.0005*case["speed_mm_s"])&(abs(leg_rate)<.0015*case["speed_mm_s"]))[:,None]
            valid=(t>=start+.12)&(t<=end-.12)&((r[:,25].astype(np.int64)&7)==7)&(r[:,20:22].max(1)<=5000)
            buckets=np.floor((t-start)/.02).astype(int);observed=np.r_[True,np.diff(buckets)>0]&valid
            index=len(records);records.append(dict(case,observed_snapshots=int(observed.sum()),static_fraction_of_motor_snapshots=float(static[valid].mean()),
                moving_fraction_of_motor_snapshots=float(moving[valid].mean()),all_motion_residual_rmse_Nm=np.sqrt(np.mean(residual[observed]**2,axis=0)).tolist()))
            arrays.append(dict(case=np.full(observed.sum(),index),length=length[observed],phi=phi[observed],velocity=v[observed],acceleration=a[observed],
                feedback=feedback[observed],gravity=gravity[observed],resistance=resistance[observed],raw_load=raw_load[observed],residual=residual[observed],
                static=static[observed],moving=moving[observed],velocity_200ms=slow_velocity[observed],stable_moving=stable_moving[observed],time=t[observed]-start))
    saved={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]};np.savez_compressed(args.output/"observations.npz",**saved)
    summaries=[];regressions=[]
    for key,label in (("retract","收腿"),("extend","伸腿")):
        ids=[c["index"] for c in records if c["role"]=="fit" and c["direction"]==label];scope=np.isin(saved["case"],ids)
        for motor in range(2):
            for centre in np.arange(.165,.311,.01):
                mask=scope&(abs(saved["length"]-centre)<.005);stat=mask&saved["static"][:,motor];mov=mask&saved["moving"][:,motor]
                static_values=abs(saved["raw_load"][stat,motor]);moving_values=abs(saved["raw_load"][mov,motor])
                summaries.append(dict(direction=key,motor=motor,length_m=float(centre),static_samples=int(stat.sum()),moving_samples=int(mov.sum()),
                    static_abs_load_p10_p50_p90_Nm=np.quantile(static_values,[.1,.5,.9]).tolist() if len(static_values)>10 else None,
                    moving_abs_load_p10_p50_p90_Nm=np.quantile(moving_values,[.1,.5,.9]).tolist() if len(moving_values)>10 else None))
            mask=scope&(abs(saved["velocity"][:,motor])>.008)
            design=np.column_stack((saved["acceleration"][mask],saved["velocity"][mask],np.ones(mask.sum())))
            target=saved["residual"][mask,motor];coef=np.linalg.lstsq(design,target,rcond=None)[0];pred=design@coef
            regressions.append(dict(direction=key,motor=motor,coefficients_accel2_velocity2_bias=coef.tolist(),rmse_before_Nm=float(np.sqrt(np.mean(target**2))),
                rmse_after_Nm=float(np.sqrt(np.mean((target-pred)**2))),scope="unconstrained diagnostic correlations only, not adopted inertias/damping; differentiated encoder data are noisy"))
    report=dict(cases=records,training_static_motion_bins=summaries,training_regressions=regressions,
        static_observation_definition="40ms encoder span<=2 position codes, |40ms position slope|<0.003rad/s, both smoothed accelerations<0.5rad/s2",
        caveats=["stationary joint while the other moves still has coupled inertial load","static load quantiles are not breakaway friction limits","effective gravity and protocol torque calibration uncertain","no free simulation or new physical parameter adoption in this diagnostic"],learning_updates=0)
    (args.output/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for di,(key,label) in enumerate((("retract","收腿"),("extend","伸腿"))):
        for motor in range(2):
            ax=axes[di,motor];rows=[r for r in summaries if r["direction"]==key and r["motor"]==motor]
            for field,color,name in (("static_abs_load_p10_p50_p90_Nm","#d97d29","低速停滞样本"),("moving_abs_load_p10_p50_p90_Nm","#2675b5","持续运动样本")):
                available=[r for r in rows if r[field] is not None]
                if available:
                    ls=np.array([r["length_m"] for r in available])*1000;values=np.array([r[field] for r in available]);ax.plot(ls,values[:,1],color=color,label=name);ax.fill_between(ls,values[:,0],values[:,2],color=color,alpha=.15)
            ax.plot(np.array(fit["length_m"])*1000,fit["directions"][key]["front_coulomb_Nm" if motor==0 else "rear_coulomb_Nm"],"--",color="#666666",label="现运动阻力表")
            ax.set(title=label+(" · 左前髋" if motor==0 else " · 左后髋"),xlabel="腿长 / mm",ylabel="去除等效重力后的力矩幅值 / 协议N·m");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("完整运动段中的停滞与运动负载\n仅训练轮，阴影10～90百分位；停滞负载范围不等于已测静摩擦上限",fontsize=12)
    fig.tight_layout();fig.savefig(args.output/"sticking_loads.png",dpi=160);plt.close(fig)
    print(json.dumps(dict(static_fraction=float(saved["static"].mean()),moving_fraction=float(saved["moving"].mean()),training_regressions=regressions),indent=2))


if __name__=="__main__":main()
