"""Plot complete original leg-length and motor-torque traces for all trials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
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
    parser = argparse.ArgumentParser(description=__doc__)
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


if __name__=="__main__":
    main()
