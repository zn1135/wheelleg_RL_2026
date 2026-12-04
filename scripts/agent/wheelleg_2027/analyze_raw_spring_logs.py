"""Describe all raw 6117 trials with plots, without a simulation or load fit."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.agent.wheelleg_2027.analyze_spring_handoff import analyze

MOTORS = ("lf", "lr", "rf", "rr")
MOTOR_NAMES = ("左前", "左后", "右前", "右后")
COLORS = ("#2875bc", "#df8227")


def finish(fig, path, footer=None):
    for axis in fig.axes:
        if axis.get_label() != "<colorbar>":
            axis.grid(alpha=.2)
    if footer:
        fig.text(.5,.01,footer,ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.035 if footer else 0,1,1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = json.loads(args.statistics.read_text())
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 10, "axes.unicode_minus": False})
    cases, points, windows, heatmaps = [], [], [], [[], []]
    traces = []
    total_rows, total_gaps = 0, 0
    with zipfile.ZipFile(previous["archive"]) as archive:
        manifest_name = next(n for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        root = manifest_name.rsplit("/", 1)[0]
        manifest = list(csv.DictReader(io.StringIO(archive.read(manifest_name).decode("utf-8-sig"))))
        targets = sorted({float(e["target_m"]) for e in manifest})
        for target in targets:
            pair = []
            entries = [next(e for e in manifest if e["side"] == side and float(e["target_m"]) == target)
                       for side in ("left", "right")]
            for entry in entries:
                raw = archive.read(root + "/" + entry["relative_csv"])
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError("CSV source hash mismatch")
                data = np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True)
                if len(data) != int(entry["rows"]):
                    raise ValueError("CSV row count mismatch")
                pair.append(data)
            left, right = pair
            if not all(np.array_equal(left[n], right[n]) for n in left.dtype.names[:40]):
                raise ValueError("Paired raw channels differ")
            t = left["elapsed_ms"] / 1000
            hold = (left["strategy"] == 5) & (left["phase"] == 3)
            hold_start, hold_end = float(t[hold].min()), float(t[hold].max())
            gaps = int(left["sequence_gap_before"].sum())
            total_rows += len(left)
            total_gaps += gaps
            recovery = (left["online_can_state_mask"].astype(int) & 4) != 0
            recoveries = int(np.count_nonzero(recovery & ~np.r_[False, recovery[:-1]]))
            age = np.column_stack([left[p + "_feedback_age_us"] for p in MOTORS])
            request = np.column_stack([left[p + "_requested_torque_Nm"] for p in MOTORS])
            feedback = np.column_stack([left[p + "_feedback_torque_Nm"] for p in MOTORS])
            saturated = np.any(abs(request) >= 53.9, axis=1)
            case = dict(target_m=target, rows=len(left), duration_s=float(t[-1]-t[0]),
                        hold_window_s=[hold_start, hold_end], gap_samples=gaps,
                        sequence_gap_percent=100*gaps/(len(left)+gaps),
                        recovery_mark_segments=recoveries,
                        any_fault_percent=100*float(np.mean(left["fault_mask"] != 0)),
                        invalid_feedback_percent=100*float(np.mean((left["valid_mask"].astype(int) & 15) != 15)),
                        stale_feedback_percent=(100*np.mean((age > 5000) | (age < 0), axis=0)).tolist(),
                        feedback_age_p95_us=np.quantile(age, .95, axis=0).tolist(),
                        request_peak_Nm=np.max(abs(request), axis=0).tolist(),
                        feedback_peak_Nm=np.max(abs(feedback), axis=0).tolist(),
                        saturation_records=int(saturated.sum()),
                        saturation_span_s=[float(t[saturated].min()), float(t[saturated].max())] if saturated.any() else None,
                        source_csv=[e["relative_csv"] for e in entries], source_sha256=[e["sha256"] for e in entries])
            cases.append(case)
            curves = dict(target=target, time=t[::10], phase=left["phase"][::10],
                          target_left=left["left_target_m"][::10], target_right=left["right_target_m"][::10],
                          length_left=left["left_length_m"][::10], length_right=right["right_length_m"][::10],
                          force_left=left["left_axial_N"][::10], force_right=right["right_axial_N"][::10],
                          integral_left=left["left_integral_N"][::10], integral_right=left["right_integral_N"][::10],
                          request=request[::10], feedback=feedback[::10],
                          recovery_time=t[recovery], gap_time=t[left["sequence_gap_before"] > 0])
            traces.append(curves)
            for side_index, (side, data) in enumerate(zip(("left", "right"), pair)):
                side_windows = []
                # Four non-overlapping two-second windows near the end of the hold.
                for offset in (6003, 4002, 2001, 0):
                    value, mask = analyze(data, side, target, .05, hold_end*1000-offset)
                    if not value["selected_rows"]:
                        raise ValueError("A hold window has no eligible samples")
                    value["integral_output_N_mean"] = float(np.mean(data[side+"_integral_N"][mask]))
                    side_windows.append(value)
                final = side_windows[-1]
                points.append(final)
                windows.append(dict(side=side, target_m=target,
                                    end_ms=[v["window_end_ms"] for v in side_windows],
                                    mean_error_mm=[v["error_mm_mean"] for v in side_windows],
                                    contraction_load_N=[-v["axial_N_mean"] for v in side_windows],
                                    integral_output_N=[v["integral_output_N_mean"] for v in side_windows],
                                    eligible_rows=[v["selected_rows"] for v in side_windows],
                                    last_minus_previous_load_N=-final["axial_N_mean"]+side_windows[-2]["axial_N_mean"]))
                bits = 7 if side == "left" else 11
                valid = hold & ((data["valid_mask"].astype(int) & bits) == bits)
                front, rear = ("lf", "lr") if side == "left" else ("rf", "rr")
                for motor in (front, rear):
                    valid &= (data[motor+"_feedback_age_us"] >= 0) & (data[motor+"_feedback_age_us"] <= 5000)
                bins = np.floor((t-hold_start)/.1).astype(int)
                heatmaps[side_index].append([float(np.mean(data[side+"_error_mm"][valid & (bins == b)]))
                                            if np.any(valid & (bins == b)) else np.nan for b in range(100)])
            print(f"Analyzed raw trial {round(target*100)} cm", flush=True)
    report = dict(scope="original CSV channels and H7-derived loads; no CAD gravity correction or simulation",
                  trials=20, source_csv_files=40, unique_snapshot_rows=total_rows,
                  duration_s=sum(c["duration_s"] for c in cases), gap_samples=total_gaps,
                  sequence_gap_percent=100*total_gaps/(total_rows+total_gaps),
                  source_archive_sha256=previous["archive_sha256"],
                  final_window_selection="last 2s of phase3, <=0.05rad/s, feedback age <=5ms, valid/enabled; exclude fault/recovery/gap +/-20ms and requests >=53.9Nm",
                  percentile_scope="within-window sample distribution; independent repeats unavailable",
                  motor_order=list(MOTORS), cases=cases, final_points=points, hold_windows=windows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    x = np.array(targets) * 100
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, name in enumerate(("左腿", "右腿")):
        image = axes[0, column].imshow(heatmaps[column], origin="lower", aspect="auto", extent=[0, 10, 13.5, 33.5], cmap="RdBu_r", vmin=-2, vmax=2)
        axes[0, column].set(title=name+"目标保持阶段", xlabel="进入目标保持后的时间 / s", ylabel="目标腿长 / cm", yticks=np.arange(14,34,2))
        fig.colorbar(image, ax=axes[0, column], label="腿长误差 / mm（色标截于±2）", extend="both")
    for side_index, side in enumerate(("left", "right")):
        values = [p for p in points if p["side"] == side]
        name = "左腿" if side_index == 0 else "右腿"
        error = np.array([p["error_mm_mean"] for p in values])
        axes[1, 0].plot(x, error, "o-", color=COLORS[side_index], label=name)
        axes[1, 0].fill_between(x,[p["error_mm_p05"] for p in values],[p["error_mm_p95"] for p in values], color=COLORS[side_index], alpha=.15)
        axes[1, 1].plot(x,[np.rad2deg(p["phi_rad_mean"]) for p in values], "o-", color=COLORS[side_index], label=name)
    axes[1, 0].axhline(0,color="gray",linewidth=1)
    axes[1, 0].set(title="保持末两秒的腿长误差",xlabel="目标腿长 / cm",ylabel="实际减目标 / mm")
    axes[1, 1].set(title="保持末两秒的实际摆角",xlabel="目标腿长 / cm",ylabel="摆角 / °")
    for axis in axes[1]: axis.legend()
    finish(fig,args.output/"tracking.png", "末两秒汇总采用反馈有效、速度≤0.05 rad/s及通信筛选；阴影为窗口内5～95百分位。")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for index,side in enumerate(("left","right")):
        values=[p for p in points if p["side"]==side]
        holds=[p for p in windows if p["side"]==side]
        name="左腿" if index==0 else "右腿"
        force=-np.array([p["axial_N_mean"] for p in values])
        axes[0,0].plot(x,force,"o-",color=COLORS[index],label=name)
        axes[0,0].fill_between(x,[-p["axial_N_p95"] for p in values],[-p["axial_N_p05"] for p in values],color=COLORS[index],alpha=.15)
        axes[0,1].plot(x,[p["last_minus_previous_load_N"] for p in holds],"o-",color=COLORS[index],label=name)
        for k in range(4):
            axes[1,index].plot(x,[p["contraction_load_N"][k] for p in holds],"o-",label=f"倒数第{4-k}个2秒窗口",alpha=.85)
        axes[1,index].set(title=name+"保持后段的负载变化",xlabel="目标腿长 / cm",ylabel="收腿方向电机等效力 / N")
    axes[0,0].set(title="末两秒维持姿态所需的电机等效力",xlabel="目标腿长 / cm",ylabel="收腿方向电机等效力 / N")
    axes[0,1].axhline(0,color="gray",linewidth=1)
    axes[0,1].set(title="最后窗口减前一个窗口的负载",xlabel="目标腿长 / cm",ylabel="力的变化 / N")
    for axis in axes.flat: axis.legend(fontsize=8)
    finish(fig,args.output/"loads.png", "收腿方向等效力取日志轴向力的相反数，包含装配重力、摩擦与协议反馈估计影响；阴影为窗口内5～95百分位。")
    fig, axes = plt.subplots(2, 2, figsize=(12,8))
    for axis,key,title in zip(axes[0],("request_peak_Nm","feedback_peak_Nm"),("全程请求力矩绝对峰值","全程反馈力矩绝对峰值")):
        image=axis.imshow([c[key] for c in cases],origin="lower",aspect="auto",extent=[-.5,3.5,13.5,33.5],vmin=0,vmax=54,cmap="YlOrRd")
        axis.set(title=title,xticks=range(4),xticklabels=MOTOR_NAMES,ylabel="目标腿长 / cm",yticks=np.arange(14,34,2))
        fig.colorbar(image,ax=axis,label="力矩 / N·m")
    for i,name in enumerate(MOTOR_NAMES):
        axes[1,0].plot(x,[c["stale_feedback_percent"][i] for c in cases],"o-",label=name)
    axes[1,0].set(title="反馈年龄不在0～5ms的记录比例",xlabel="目标腿长 / cm",ylabel="占全部记录 / %")
    axes[1,0].legend(fontsize=8)
    axes[1,1].bar(x,[c["recovery_mark_segments"] for c in cases],color="#74a3c9",label="CAN恢复标记段数")
    axes[1,1].set(title="通信恢复与记录序号缺口",xlabel="目标腿长 / cm",ylabel="恢复标记段数")
    twin=axes[1,1].twinx();twin.plot(x,[c["sequence_gap_percent"] for c in cases],"o-",color="#c55435",label="序号缺口占比")
    twin.set_ylabel("序号缺口占比 / %")
    axes[1,1].legend(loc="upper left",fontsize=8);twin.legend(loc="upper right",fontsize=8)
    finish(fig,args.output/"quality.png")
    fig, axes = plt.subplots(5,4,figsize=(16,13),sharey=True)
    for axis,curve in zip(axes.flat,reversed(traces)):
        t=curve["time"]
        axis.plot(t,curve["target_left"]*1000,"--",color="black",linewidth=.8)
        axis.plot(t,curve["target_right"]*1000,":",color="gray",linewidth=.8)
        axis.plot(t,curve["length_left"]*1000,color=COLORS[0],linewidth=1)
        axis.plot(t,curve["length_right"]*1000,color=COLORS[1],linewidth=1)
        axis.set(title=f"{curve['target']*100:g} cm",xlabel="日志时间 / s",ylabel="腿长 / mm")
        hold=curve["phase"]==3
        axis.axvspan(t[hold].min(),t[hold].max(),color="#8fbf98",alpha=.1)
    fig.suptitle("20次完整原始试验 · 黑/灰虚线为左右目标，蓝/橙为左右实际腿长，浅绿为目标保持",fontsize=13)
    finish(fig,args.output/"all_trials.png")
    curve=next(c for c in traces if round(c["target"]*100)==22)
    fig, axes=plt.subplots(4,1,figsize=(12,10),sharex=True)
    t=curve["time"]
    axes[0].plot(t,curve["target_left"]*1000,"--",color="black",label="左目标")
    axes[0].plot(t,curve["target_right"]*1000,":",color="gray",label="右目标")
    for i,side in enumerate(("left","right")):
        name="左腿" if i==0 else "右腿"
        axes[0].plot(t,curve["length_"+side]*1000,color=COLORS[i],label=name)
        axes[1].plot(t,curve["force_"+side],color=COLORS[i],label=name+"反馈等效力")
        axes[1].plot(t,curve["integral_"+side],"--",color=COLORS[i],linewidth=1,label=name+"积分输出")
    for i,name in enumerate(MOTOR_NAMES):
        line=axes[2].plot(t,curve["feedback"][:,i],label=name+"反馈")[0]
        axes[2].plot(t,curve["request"][:,i],"--",color=line.get_color(),linewidth=.6,alpha=.6)
    for phase,name in ((1,"预备"),(2,"初始保持"),(7,"收腿过渡"),(3,"目标保持"),(8,"返回"),(5,"返回后保持")):
        mask=curve["phase"]==phase
        if mask.any():
            axes[3].plot(t[mask],np.full(mask.sum(),phase),".",markersize=2,label=name)
    axes[3].vlines(curve["recovery_time"],0,8,color="#e37e28",linewidth=.7,alpha=.4)
    axes[0].set(ylabel="腿长 / mm",title="22 cm试次完整原日志")
    axes[1].set(ylabel="轴向力 / N",title="反馈等效力与控制器积分输出，负值为收腿方向")
    axes[2].set(ylabel="力矩 / N·m",title="实线为反馈力矩，虚线为请求力矩")
    axes[3].set(ylabel="阶段编号",xlabel="原日志时间 / s",title="橙色竖线标出CAN恢复状态记录")
    for axis in axes:axis.legend(ncol=4,fontsize=8)
    finish(fig,args.output/"trial_220mm.png", "积分输出为控制器累计修正项；完整时序按100Hz显示，统计使用原始采样行。")
    print(json.dumps(dict(trials=20,duration_s=report["duration_s"],unique_rows=total_rows,
                          sequence_gap_percent=report["sequence_gap_percent"],
                          saturation_targets_cm=[round(c["target_m"]*100) for c in cases if c["saturation_records"]]),ensure_ascii=False))


if __name__=="__main__":
    main()
