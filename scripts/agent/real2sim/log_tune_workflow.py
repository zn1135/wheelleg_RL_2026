#!/usr/bin/env python3
"""Automated read-only log -> tuning brief generator for Wheel-Legged-Gym.

Connects:
  1. Single-source-of-truth models_and_tasks.yaml + SHA256 check (anti-stale-param gate)
  2. Real log directory / zip / summary file inspection (CSV/JSON/BIN/MD)
  3. Live reward weights loaded from configs/rewards/{common,<task>}.yaml
  4. Existing diagnostic scripts under scripts/agent/<task>/
  5. Distilled checklist from docs/ai/training-lessons.md (C01-C06)

Does NOT modify models, reward YAMLs, or start training. Outputs a structured
TUNING_BRIEF.md ready for human/AI review and next-step YAML tuning.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import zipfile

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "mjlab_training" / "configs" / "models_and_tasks.yaml"
REWARDS_DIR = REPO_ROOT / "mjlab_training" / "configs" / "rewards"
LESSONS_PATH = REPO_ROOT / "docs" / "ai" / "training-lessons.md"

DATA_EXTS = {".csv", ".json", ".jsonl", ".bin", ".npz", ".txt", ".md", ".log"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_reward_scales(task: str) -> dict[str, float]:
    common = load_yaml(REWARDS_DIR / "common.yaml")
    task_path = REWARDS_DIR / f"{task}.yaml"
    if not task_path.is_file():
        return {}
    tdata = load_yaml(task_path)
    out: dict[str, float] = {}
    for src in (
        common.get("shared_all_tasks") or {},
        (common.get("shared_walk_and_step") or {}) if tdata.get("include_shared_walk_and_step") else {},
        tdata.get("overrides") or {},
        tdata.get("task_specific") or {},
    ):
        for k, v in src.items():
            if isinstance(v, (int, float)):
                out[str(k)] = float(v)
    return out


def check_robot_models(manifest: dict, robot_id: str) -> tuple[bool, list[str]]:
    rcfg = manifest.get("robots", {}).get(robot_id, {})
    ok = True
    lines: list[str] = []
    for slot in ("source_urdf", "train_urdf", "active_mjcf"):
        entry = rcfg.get(slot) or {}
        rel = entry.get("path")
        expected = entry.get("sha256")
        if not rel:
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            lines.append(f"- `[MISSING]` `{slot}`: `{rel}`")
            ok = False
            continue
        actual = sha256_file(p)
        if expected and actual != expected:
            lines.append(f"- `[MISMATCH]` `{slot}`: `{rel}` (yaml `{expected[:12]}`, disk `{actual[:12]}`)")
            ok = False
        else:
            lines.append(f"- `[OK]` `{slot}`: `{rel}` (`{actual[:12]}...`)")
    cand = rcfg.get("candidate")
    if cand:
        lines.append(
            f"- `[CANDIDATE]` A/B 对比期: slot=`{cand.get('slot')}`, path=`{cand.get('path')}`, "
            f"sha=`{str(cand.get('sha256', ''))[:12]}...`"
        )
    return ok, lines


def inspect_csv_header(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            nrows = sum(1 for _ in reader)
        cols = ", ".join(header[:10]) + (" ..." if len(header) > 10 else "")
        return f"rows={nrows}, cols=[{cols}]"
    except Exception as exc:
        return f"csv_read_error={exc}"


def inspect_log_source(log_path: Path | None) -> list[str]:
    if log_path is None:
        return ["- 未指定 `--log`，本次仅生成当前配置快照与诊断入口。"]
    if not log_path.exists():
        return [f"- `[MISSING]` 日志路径不存在：`{log_path}`"]

    lines: list[str] = [f"- 输入来源：`{log_path}`"]
    if log_path.is_file() and log_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(log_path, "r") as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
        lines.append(f"- 类型：ZIP 归档，共 {len(infos)} 个文件")
        for info in infos[:20]:
            lines.append(f"  - `{info.filename}` ({info.file_size:,} B)")
        if len(infos) > 20:
            lines.append(f"  - ... 其余 {len(infos) - 20} 个文件已省略")
        return lines

    if log_path.is_file():
        detail = f"{log_path.stat().st_size:,} B"
        if log_path.suffix.lower() == ".csv":
            detail += f" | {inspect_csv_header(log_path)}"
        lines.append(f"- 单文件：{detail}")
        return lines

    # Directory
    files = sorted(
        (p for p in log_path.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXTS),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    lines.append(f"- 目录共匹配 {len(files)} 个数据/说明文件（按修改时间倒序显示前 20 个）：")
    for p in files[:20]:
        rel = p.relative_to(log_path)
        extra = f" | {inspect_csv_header(p)}" if p.suffix.lower() == ".csv" else ""
        lines.append(f"  - `{rel}` ({p.stat().st_size:,} B){extra}")
    if len(files) > 20:
        lines.append(f"  - ... 其余 {len(files) - 20} 个文件已省略")
    return lines


def find_diag_scripts(task: str) -> list[str]:
    d = REPO_ROOT / "scripts" / "agent" / task
    if not d.is_dir():
        return []
    return sorted(
        str(p.relative_to(REPO_ROOT))
        for p in d.glob("*.py")
        if p.name != "__init__.py" and any(k in p.name for k in ("analyze", "diagnose", "eval", "check", "report", "audit", "compare"))
    )


def build_brief(task: str, log_path: Path | None, note: str | None) -> tuple[str, bool]:
    manifest = load_yaml(MANIFEST_PATH)
    tasks = manifest.get("tasks", {})
    if task not in tasks:
        raise SystemExit(f"Unknown task '{task}'. Choices: {', '.join(tasks)}")
    tcfg = tasks[task]
    robot_id = tcfg["robot"]
    model_ok, model_lines = check_robot_models(manifest, robot_id)
    log_lines = inspect_log_source(log_path)
    rewards = load_reward_scales(task)
    scripts = find_diag_scripts(task)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    md: list[str] = [
        f"# {task} 读日志调优工单",
        "",
        f"- 生成时间：{ts}",
        f"- 机器人：`{robot_id}`",
        f"- 当前导出模型：`{tcfg.get('current_export') or '(未登记)'}`",
        f"- 回退包：`{tcfg.get('fallback_export') or '(未登记)'}`",
        f"- 物理底座：`{tcfg.get('plant_profile') or '(见任务 config.py)'}`",
        f"- 状态：{tcfg.get('status') or '(未标注)'}",
    ]
    if note:
        md.append(f"- 本次备注：{note}")

    md += [
        "",
        "## 1. 模型防旧参数体检（`promote_model.py` 口径）",
        *model_lines,
        "",
        "## 2. 当前开关与应避开旧口径",
    ]
    for s in tcfg.get("active_switches") or []:
        md.append(f"- `[ACTIVE]` {s}")
    for s in tcfg.get("legacy_switches_avoid") or []:
        md.append(f"- `[AVOID]` {s}")

    md += [
        "",
        "## 3. 日志摘要",
        *log_lines,
        "",
        "## 4. 现成诊断脚本（`scripts/agent/`）",
    ]
    if scripts:
        for s in scripts[:15]:
            md.append(f"- `{s}`")
    else:
        md.append("- （未找到匹配脚本）")

    md += [
        "",
        "## 5. 当前奖励权重快照（实时读取自 YAML）",
    ]
    if rewards:
        md.append("| 奖励项 | 当前权重 |")
        md.append("| :--- | ---: |")
        for k in sorted(rewards):
            md.append(f"| `{k}` | `{rewards[k]}` |")
    else:
        md.append("- （该任务暂无对应 `configs/rewards/<task>.yaml`）")

    md += [
        "",
        "## 6. 调优前防坑核对（源自 `docs/ai/training-lessons.md`）",
        "- [ ] `C01` 观测噪声 / DR 有变化时，是否用同一套新口径配对重跑前后权重？",
        "- [ ] `C02` 是否单列核对名义样本零退化与停车子项，而不是只看总分？",
        "- [ ] `C03` 若涉及 Step/Jump，是否单独冻结验证与目标 Walk 的交接？",
        "- [ ] `C04` 若改了延迟下界或专项权重，是否回归了旧成功样本？",
        "- [ ] `C05` 若疑似物理参数退化，是否先做了单变量拆分（静态曲线 vs 阻尼/限幅）？",
        "- [ ] `C06` 若做了辨识拟合，是否先测最简偏置并在留出帧上评分？",
        "",
        "## 7. 调优提案（待人工确认后执行）",
        "- 根因判断：（填写证据与对应日志段）",
        "- 拟改参数／奖励 YAML：（只改 `configs/rewards/common.yaml` 或 `configs/rewards/" + task + ".yaml`，或 `--stage` 新辨识模型）",
        "- 回归与验收命令：（跑前先执行 `--assert-active`）",
        "- 若确认新模型/参数正确：执行 `promote_model.py --robot " + robot_id + " --from-candidate --apply`",
        "",
    ]
    return "\n".join(md), model_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a structured log-to-tuning brief from real logs and YAML configs.")
    parser.add_argument("--task", required=True, help="Task name in models_and_tasks.yaml (e.g. fudan_ppo_walk, fudan_ppo_step, fudan_ppo_jump).")
    parser.add_argument("--log", default=None, help="Path to a real log directory, CSV, JSON, or handoff ZIP file.")
    parser.add_argument("--note", default=None, help="Short note describing the test or issue.")
    parser.add_argument("--out", default=None, help="Optional output markdown path (defaults to artifacts/<task>/log_tune_<ts>/TUNING_BRIEF.md).")
    args = parser.parse_args()

    log_path = Path(args.log).expanduser().resolve() if args.log else None
    content, model_ok = build_brief(args.task, log_path, args.note)

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = REPO_ROOT / "artifacts" / args.task / f"log_tune_{ts}" / "TUNING_BRIEF.md"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"TUNING_BRIEF written: {out_path}")
    print(f"Model SHA256 gate:    {'PASS' if model_ok else 'BLOCK (check mismatches above!)'}")
    return 0 if model_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
