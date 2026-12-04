"""Save the paired holding-load profile and validate it on an earlier, frozen time window."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import mujoco
import numpy as np

from scripts.agent.wheelleg_2027.closed_loop_hold import prepare as prepare_controller

ROOT=Path("resources/robots/2027_wheelleg/mjlab")
PRIOR=Path("artifacts/2027_wheelleg/20261127-hip-friction-hold")
CONTROL=Path("artifacts/2027_wheelleg/20261127-closed-loop-hold/final")
LOOKUP=Path("artifacts/2027_wheelleg/20261126-smooth-joint-lookup/lookup.json")
STATISTICS=Path("artifacts/2027_wheelleg/20261126-real-parameter-load/report.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(args):
    source=json.loads(LOOKUP.read_text())
    selected=json.loads((PRIOR/"firm-sweep-parameters.json").read_text())["candidates"][-1]
    data=dict(profile="2027-wheelleg-calibrated-holding-load-v1",status="user_saved_holding_candidate",
              robot="2027_wheelleg",joint_order=["lf0","lf00","rf0","rf00"],
              coordinate_system="CAD hip generalized torques, Nm; damping in Nm*s/rad",
              hip_resistance=dict(frictionloss_Nm=selected["frictionloss_Nm"],damping_Nms_rad=selected["damping_Nms_rad"]),
              friction_constraint=dict(solref=[.002,1.],solimp=[.999,.9999,.001,.5,2.]),
              passive_joint_load=dict(profile=source["profile"],interpolation="linear, clamp outside each side's recorded length range",
                  sides={side:{key:source["sides"][side][key] for key in ("length_m","passive_cad_torque_Nm")} for side in ("left","right")},
                  application="add the four interpolated torques to hip qfrc_applied; original slider spring controls stay zero; native gravity remains enabled",
                  meaning="assembled-leg equivalent passive load, not independently measured pure gas-spring force"),
              provenance=dict(source_lookup_sha256=sha(LOOKUP),source_archive_sha256=source["source_archive_sha256"],
                  resistance_selection_sha256=sha(PRIOR/"firm-sweep-parameters.json"),
                  reference_fixed_model_sha256=sha(CONTROL/"current_knee_limits/fixed.mjb")),
              use_scope="fixed level chassis, recorded holding domain; force-history and moving-trajectory validation incomplete",
              training_default=False,
              limitations=["same-side front/rear share equivalent resistance; four independent motor parameters are not identifiable from these holds",
                           "holding torque retains about 1Nm-scale residuals and some cases regress",
                           "14cm and 33cm conflict with current model knee limits",
                           "do not stack this joint-load table with the separate radial-slider load implementation"])
    with args.profile.open("x") as f:f.write(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    print(args.profile,"sha256",sha(args.profile),flush=True)


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=False)
    inputs=args.output/"inputs";inputs.mkdir()
    shutil.copyfile(CONTROL/"controller-audit.json",inputs/"controller-audit.json")
    for setting in ("current_knee_limits","recorded_knee_range"):
        (inputs/setting).mkdir();os.link(CONTROL/setting/"fixed.mjb",inputs/setting/"fixed.mjb")
    prepare_controller(SimpleNamespace(statistics=STATISTICS,lookup=LOOKUP,output=inputs,hold_start_s=3.6,duration_s=1.8))
    original=json.loads((CONTROL/"controller.json").read_text())
    new=json.loads((inputs/"controller.json").read_text())
    stats=json.loads(STATISTICS.read_text())
    model=mujoco.MjModel.from_binary_path(str(inputs/"current_knee_limits/fixed.mjb"))
    knees=[model.joint(n).id for n in ("lf1","rf1")]
    with np.load(inputs/"controller-inputs.npz") as z:cache={k:z[k].copy() for k in z.files}
    with np.load(CONTROL/"controller-inputs.npz") as z:old_gains={k:z[k].copy() for k in z.files if k.endswith("_gains")}
    cases=[]
    for i,(case,old) in enumerate(zip(new["cases"],original["cases"])):
        assert case["target_mm"]==old["target_mm"]
        np.testing.assert_array_equal(cache[f"c{i}_gains"],old_gains[f"c{i}_gains"])
        # Conservative fit-window bound includes every original 2s subwindow.
        earliest_load_fit=old["log_window_s"][1]-8.003
        assert case["log_window_s"][1]<earliest_load_fit<old["log_window_s"][0]
        q=cache[f"c{i}_reference_qpos"][:,model.jnt_qposadr[knees]]
        conflict=bool(((q<model.jnt_range[knees,0])|(q>model.jnt_range[knees,1])).any())
        sources=[dict(side=p["side"],csv=p["source_csv"],sha256=p["source_sha256"]) for p in stats["points"] if round(p["target_m"]*1000)==case["target_mm"]]
        cases.append(dict(target_mm=case["target_mm"],source_window_s=case["log_window_s"],csv_sources=sources,
                          previous_resistance_window_s=old["log_window_s"],earliest_possible_load_fit_s=earliest_load_fit,
                          overlaps_load_fit=False,overlaps_resistance_fit=False,model_knee_limit_conflict=conflict))
    manifest=dict(name="early_hold_time_holdout_v1",profile_sha256=sha(args.profile),cases=cases,
                  start_s=3.6,end_s=5.4,duration_s=1.8,samples_per_case=91,controller_dt_s=.001,
                  no_parameter_selection=True,parameter_source=str(args.profile),
                  limit_conflict_rule="any reference pose in the complete validation window exceeds current knee limits",
                  reference_limits=dict(length_rmse_mm=.5,swing_rmse_deg=.5,each_hip_torque_rmse_Nm=3.),
                  limits_are_formal_robot_acceptance=False,learning_updates=0,
                  limitations="time-disjoint samples from the same trials, not independent robot sessions; controller law was reconstructed from these same logs")
    (args.output/"validation-set.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    shutil.copyfile(args.profile,args.output/args.profile.name)
    print("Frozen 20 validation windows; profile",manifest["profile_sha256"],flush=True)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    manifest=json.loads((args.output/"validation-set.json").read_text())
    report=json.loads((args.output/"replay/report.json").read_text())
    assert sha(args.profile)==manifest["profile_sha256"]==report["saved_profile_sha256"]
    rows=[];initial_error=0.;friction_excess=0.
    profile=json.loads(args.profile.read_text())
    source=json.loads(LOOKUP.read_text())
    for side in ("left","right"):
        for key in ("length_m","passive_cad_torque_Nm"):
            np.testing.assert_array_equal(profile["passive_joint_load"]["sides"][side][key],source["sides"][side][key])
    caps=np.array([[0.]*4,profile["hip_resistance"]["frictionloss_Nm"]])
    for case,spec in zip(report["cases"],manifest["cases"]):
        assert case["target_mm"]==spec["target_mm"]
        item=dict(**case,model_knee_limit_conflict=spec["model_knee_limit_conflict"])
        limits=manifest["reference_limits"]
        item["within_reference"]=dict(length=bool(np.max(case["length_rmse_mm"][1])<=limits["length_rmse_mm"]),
                                      swing=bool(np.max(case["swing_rmse_deg"][1])<=limits["swing_rmse_deg"]),
                                      torque=bool(np.max(case["torque_rmse_Nm"][1])<=limits["each_hip_torque_rmse_Nm"]))
        rows.append(item)
        with np.load(args.output/"replay"/f"target_{case['target_mm']}mm.npz") as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            assert len(z["elapsed_s"])==91 and z["poses"].shape[1]==2
            np.testing.assert_allclose(z["poses"][0],np.tile(z["reference_qpos"][0],(2,1)),atol=1e-7)
            initial_error=max(initial_error,float(abs(z["poses"][0]-z["reference_qpos"][0]).max()))
            friction_excess=max(friction_excess,float((abs(z["native_friction_reaction_Nm"])-caps[None]).max()))
            if case["target_mm"] in (220,230):
                fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
                for side in range(2):
                    axes[0,side].plot(z["elapsed_s"],z["log_measurements"][:,side,0]*1000,color="#2675b5",label="实机日志")
                    axes[1,side].plot(z["elapsed_s"],np.rad2deg(z["log_measurements"][:,side,1]),color="#2675b5",label="实机日志")
                    for j in range(2):axes[j+2,side].plot(z["elapsed_s"],z["real_torque_feedback_Nm"][:,side*2+j],color="#2675b5",label="实机反馈")
                    for branch,color,label in ((0,"#989fa7","零摩擦/零阻尼对照"),(1,"#db6538","冻结完整参数")):
                        axes[0,side].plot(z["elapsed_s"],z["model_measurements"][:,branch,side,0]*1000,color=color,label=label)
                        axes[1,side].plot(z["elapsed_s"],np.rad2deg(z["model_measurements"][:,branch,side,1]),color=color,label=label)
                        for j in range(2):axes[j+2,side].plot(z["elapsed_s"],z["model_torque_log_Nm"][:,branch,side*2+j],color=color,label=label)
                    axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="腿长 / mm")
                    axes[1,side].set(ylabel="摆角 / °");axes[2,side].set(ylabel="前髋保持矩 / N·m")
                    axes[3,side].set(ylabel="后髋保持矩 / N·m",xlabel="验证窗口内时间 / s")
                for ax in axes.flat:ax.grid(alpha=.2)
                axes[0,0].legend(fontsize=8);axes[2,0].legend(fontsize=8)
                fig.suptitle(f"{case['target_mm']/10:g}cm · 3.60～5.40s 时间留出验证 · 负载表/摩擦/阻尼全部冻结",fontsize=13)
                fig.tight_layout();fig.savefig(args.output/f"validation_{case['target_mm']}mm.png",dpi=170);plt.close(fig)
    valid=[r for r in rows if not r["model_knee_limit_conflict"]]
    summary=dict(profile_sha256=sha(args.profile),time_holdout_samples_per_case=91,cases=rows,
                 in_range_cases=len(valid),limit_conflict_targets_mm=[c["target_mm"] for c in rows if c["model_knee_limit_conflict"]],
                 length_rmse_mm=np.sqrt(np.mean(np.array([c["length_rmse_mm"] for c in valid])**2,axis=0)).tolist(),
                 swing_rmse_deg=np.sqrt(np.mean(np.array([c["swing_rmse_deg"] for c in valid])**2,axis=0)).tolist(),
                 torque_rmse_Nm=np.sqrt(np.mean(np.array([c["torque_rmse_Nm"] for c in valid]).reshape(len(valid),2,2,2)**2,axis=(0,3))).tolist(),
                 reference_pass_counts={k:sum(c["within_reference"][k] for c in valid) for k in ("length","swing","torque")},
                 initial_qpos_max_difference_rad=initial_error,finite=True,maximum_friction_capacity_excess_Nm=friction_excess,
                 source_request_peak_Nm=report["source_request_peak_Nm"],cad_request_peak_Nm=report["cad_request_peak_Nm"],
                 physical_backend=report["physics_backend"],learning_updates=0,parameters_changed_after_validation=False,
                 saved_load_table_matches_source=True,
                 formal_robot_acceptance=False,limitations=manifest["limitations"])
    assert friction_excess<1e-4 and report["source_request_peak_Nm"]<=54.000001 and report["cad_request_peak_Nm"]<80
    (args.output/"validation-report.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
    valid=sorted(valid,key=lambda c:c["target_mm"])
    for side in range(2):
        for branch,color,label in ((0,"#989fa7","零摩擦/零阻尼"),(1,"#db6538","冻结完整参数")):
            for row,key in enumerate(("length_rmse_mm","swing_rmse_deg","torque_rmse_Nm")):
                y=[c[key][branch][side] if row<2 else np.sqrt(np.mean(np.array(c[key][branch])[side*2:side*2+2]**2)) for c in valid]
                axes[row,side].plot([c["target_mm"] for c in valid],y,"o-",color=color,label=label)
        axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="腿长RMSE / mm")
        axes[1,side].set(ylabel="摆角RMSE / °");axes[2,side].set(ylabel="双髋力矩RMSE / N·m",xlabel="腿长目标 / mm")
    for ax in axes.flat:ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    conflicts="/".join(f"{t/10:g}" for t in sorted(summary["limit_conflict_targets_mm"]))
    fig.suptitle(f"冻结负载+摩擦+阻尼 · 3.60～5.40s 时间留出检查 · {conflicts}cm限位冲突单列",fontsize=13)
    fig.tight_layout();fig.savefig(args.output/"validation_summary.png",dpi=170);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!="cases"},indent=2,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("save","prepare","report"))
    p.add_argument("--profile",type=Path,default=ROOT/"calibrated_holding_profile.json")
    p.add_argument("--output",type=Path,default=Path("artifacts/2027_wheelleg/20261127-holding-profile-validation"))
    args=p.parse_args();{"save":save,"prepare":prepare,"report":report}[args.mode](args)


if __name__=="__main__":main()
