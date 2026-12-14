"""wheelleg_2027 / spring measurements. Run with python -m scripts.agent wheelleg_2027 <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze_raw_spring_logs():
    """Describe all raw 6117 trials with plots, without a simulation or load fit."""
    import csv
    import io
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
        parser = argparse.ArgumentParser(description=analyze_raw_spring_logs.__doc__)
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

    main()


def plot_length_torque():
    """Plot complete original leg-length and motor-torque traces for all trials."""
    import io
    import zipfile

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    MOTORS = ("lf", "lr", "rf", "rr")
    NAMES = ("左前", "左后", "右前", "右后")
    COLORS = ("#2563eb", "#0891b2", "#f59e0b", "#dc2626")


    def length_plot(axis, data):
        t = data["time"]
        axis.plot(t, data["target"][:, 0], "--", color="black", linewidth=.8)
        axis.plot(t, data["target"][:, 1], ":", color="gray", linewidth=.8)
        axis.plot(t, data["length"][:, 0], color="#2875bc", linewidth=1)
        axis.plot(t, data["length"][:, 1], color="#df8227", linewidth=1)
        axis.set_ylabel("腿长 / mm")


    def torque_plot(axis, data):
        for i, color in enumerate(COLORS):
            axis.plot(data["time"], data["feedback"][:, i], color=color, linewidth=1)
            axis.plot(data["time"], data["request"][:, i], "--", color=color, linewidth=.7, alpha=.6)
        axis.axhline(0, color="gray", linewidth=.5)
        axis.set(ylabel="关节力矩 / N·m", ylim=(-58, 58))


    def plot_relationship(source, output):
        fig, axes = plt.subplots(1,2,figsize=(12,4.6),sharey=True)
        for i, side in enumerate(("left","right")):
            points = sorted([p for p in source["points"] if p["side"]==side],key=lambda p:p["length_m_mean"])
            length = np.array([p["length_m_mean"] for p in points])*100
            for motor, color, name in (("front",COLORS[2*i],"前髋"),("rear",COLORS[2*i+1],"后髋")):
                key=motor+"_torque_Nm"
                axes[i].plot(length,[p[key+"_mean"] for p in points],"o-",color=color,label=name+"反馈力矩")
                axes[i].fill_between(length,[p[key+"_p05"] for p in points],[p[key+"_p95"] for p in points],color=color,alpha=.15)
            axes[i].axhline(0,color="gray",linewidth=.6)
            axes[i].set(title="左腿" if i==0 else "右腿",xlabel="实际腿长 / cm",ylabel="反馈关节力矩 / N·m")
            axes[i].legend(fontsize=9)
            axes[i].grid(alpha=.2)
        fig.suptitle("全部20次原日志 · 腿长与关节力矩关系",fontsize=14)
        fig.text(.5,.01,"节点为目标保持末两秒筛选样本的均值，阴影为5～95百分位；保留日志力矩方向符号。",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.96))
        fig.savefig(output/"length_vs_torque.png",dpi=180)
        plt.close(fig)


    def main():
        parser = argparse.ArgumentParser(description=plot_length_torque.__doc__)
        parser.add_argument("--statistics", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        source = json.loads(args.statistics.read_text())
        curves, identities = [], []
        with zipfile.ZipFile(source["archive"]) as archive:
            root = next(n.rsplit("/", 1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
            for target in sorted({p["target_m"] for p in source["points"]}, reverse=True):
                pair = []
                for side in ("left", "right"):
                    entry = next(p for p in source["points"] if p["side"] == side and p["target_m"] == target)
                    raw = archive.read(root + "/" + entry["source_csv"])
                    if hashlib.sha256(raw).hexdigest() != entry["source_sha256"]:
                        raise ValueError("CSV source mismatch")
                    data = np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True)
                    assert len(data) == entry["rows"]
                    pair.append(data)
                    identities.append(dict(csv=entry["source_csv"], sha256=entry["source_sha256"]))
                left, right = pair
                assert all(np.array_equal(left[n], right[n]) for n in left.dtype.names[:40])
                # Display at 100 Hz, retaining the final original sample of every trial.
                indices = np.unique(np.r_[np.arange(0, len(left), 10), len(left)-1])
                curves.append(dict(target_cm=round(target*100), time=left["elapsed_ms"][indices]/1000,
                                   target=np.column_stack([left[s+"_target_m"][indices] for s in ("left","right")])*1000,
                                   length=np.column_stack([left["left_length_m"][indices], right["right_length_m"][indices]])*1000,
                                   feedback=np.column_stack([left[m+"_feedback_torque_Nm"][indices] for m in MOTORS]),
                                   request=np.column_stack([left[m+"_requested_torque_Nm"][indices] for m in MOTORS])))
        plt.rcParams.update({"font.family":"Noto Sans CJK SC", "font.size":10, "axes.unicode_minus":False})
        length_legend = [Line2D([], [], color="#2875bc", label="左腿实际"),
                         Line2D([], [], color="#df8227", label="右腿实际"),
                         Line2D([], [], color="black", linestyle="--", label="左腿目标"),
                         Line2D([], [], color="gray", linestyle=":", label="右腿目标")]
        torque_legend = [Line2D([], [], color=c, label=n) for c,n in zip(COLORS,NAMES)]
        torque_legend += [Line2D([], [], color="black", label="实线反馈"),
                          Line2D([], [], color="black", linestyle="--", label="虚线请求")]
        for kind, plot, legend, title in (("length",length_plot,length_legend,"全部20次原日志 · 腿长"),
                                         ("torque",torque_plot,torque_legend,"全部20次原日志 · 四髋关节力矩")):
            fig, axes = plt.subplots(5,4,figsize=(16,13),sharey=True)
            for axis, data in zip(axes.flat,curves):
                plot(axis,data)
                axis.set(title=f"{data['target_cm']} cm",xlabel="日志时间 / s")
                axis.grid(alpha=.2)
            fig.suptitle(title,fontsize=15,y=.995)
            fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.975),ncol=len(legend),frameon=False)
            fig.tight_layout(rect=(0,0,1,.95))
            fig.savefig(args.output/f"all_{kind}.png",dpi=180)
            plt.close(fig)
        data = next(d for d in curves if d["target_cm"] == 22)
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
        length_plot(axes[0],data)
        torque_plot(axes[1],data)
        axes[0].set_title("22 cm原日志 · 腿长和关节力矩")
        axes[0].legend(handles=length_legend,ncol=4,fontsize=9)
        axes[1].legend(handles=torque_legend,ncol=6,fontsize=9)
        axes[1].set_xlabel("原日志时间 / s")
        for axis in axes:axis.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(args.output/"length_torque_220mm.png",dpi=180)
        plt.close(fig)
        plot_relationship(source,args.output)
        report=dict(trials=len(curves),source_csv_files=len(identities),source_identities=identities,
                    scope="original decoded leg length and motor feedback/request torque channels",
                    display_sampling="every tenth original record plus final sample, approximately 100Hz",
                    filtering="none",torque_order=list(MOTORS))
        (args.output/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        print("Plotted all 20 complete trials, 40 source CSVs")

    main()


def report_pace_40nm():
    """Verify the saved replay score and plot held-out 6120 joint angles."""

    import matplotlib
    import numpy as np

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt


    def report(run):
        summary = json.loads((run / 'report.json').read_text())
        cases = summary['cases']
        with np.load(run / 'trace.npz') as bundle:
            actual = np.rad2deg(bundle['angle'])
            simulated = np.rad2deg(bundle['virtual'][..., :4].transpose(1, 0, 2, 3))
            observed = bundle['observed']
        delta = np.where(observed[:, :, None, None], simulated - actual[:, :, None], np.nan)
        by_case = np.sqrt(np.nanmean(delta**2, axis=1))
        np.testing.assert_allclose(by_case, summary['metrics']['full']['cases']['angle_deg'], atol=2e-5, rtol=0)
        if summary['fit_history']:
            scores = np.array([g['angle_mse_rad2'] for g in summary['fit_history']])
            fit = [i for i, case in enumerate(cases) if case['role'] == 'fit']
            from_trace = np.deg2rad(by_case[fit, 1])
            np.testing.assert_allclose(np.mean(from_trace**2), scores.min(), rtol=.002, atol=1e-8)

        plt.rcParams.update({'font.family': 'Noto Sans CJK SC', 'axes.unicode_minus': False})
        fig, axes = plt.subplots(4, 2, figsize=(11.2, 8.4), sharex=True, layout='constrained')
        t = np.arange(actual.shape[1]) / 1000
        for column, (direction, label) in enumerate((('extend', '伸腿'), ('retract', '收腿'))):
            options = [i for i, case in enumerate(cases) if case['role'] == 'held' and case['direction'] == direction]
            match = min(options, key=lambda i: abs(cases[i]['target_mm'] - 210))
            axes[0, column].set_title(f'{label}到 {cases[match]["target_mm"]} mm · 留出段')
            for motor, (axis, hip) in enumerate(zip(axes[:, column], ('左前', '左后', '右前', '右后'))):
                good = observed[match]
                axis.plot(t[good], actual[match, good, motor], color='#24292f', lw=1.3, label='实机')
                axis.plot(t, simulated[match, :, 0, motor], color='#8095b6', lw=1.2, label='原模型')
                axis.plot(t, simulated[match, :, 1, motor], color='#bc5036', lw=1.2, label='冻结候选')
                axis.axvline(cases[match]['transition_ms'] / 1000, color='#a0a0a0', linestyle=':', lw=.9)
                axis.set_ylabel(f'{hip} / °')
                axis.grid(alpha=.19)
            axes[-1, column].set_xlabel('回放时间 / s')
        axes[0, 0].legend(loc='best', ncols=3, fontsize=8)
        fig.savefig(run / 'held_angles.png', dpi=150)
        plt.close(fig)
        print(f'Verified four-axis RMSE for {len(cases)} saved windows')

    parser = argparse.ArgumentParser(description=report_pace_40nm.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    report(parser.parse_args().run)
