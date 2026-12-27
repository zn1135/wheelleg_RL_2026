#!/usr/bin/env python3
"""Safely inspect, verify, and promote identified URDF/MJCF robot models.

Defaults to read-only dry-run. With --apply:
  1. Validates the candidate XML parses cleanly (and compiles via mujoco if available).
  2. Backs up the existing target model to artifacts/model_promotions/<timestamp>_<robot>/.
  3. Atomically replaces the target file (train_urdf or active_mjcf).
  4. Updates mjlab_training/configs/models_and_tasks.yaml (SHA256, source, history).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "mjlab_training" / "configs" / "models_and_tasks.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_manifest(data: dict) -> None:
    tmp_fd, tmp_name = tempfile.mkstemp(dir=MANIFEST_PATH.parent, suffix=".yaml.tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, width=120)
        os.replace(tmp_name, MANIFEST_PATH)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def affected_tasks(manifest: dict, robot_id: str) -> list[str]:
    return [name for name, cfg in manifest.get("tasks", {}).items() if cfg.get("robot") == robot_id]


def validate_xml(candidate: Path, slot: str) -> str:
    try:
        tree = ET.parse(candidate)
    except ET.ParseError as exc:
        raise ValueError(f"XML parse error in {candidate}: {exc}") from exc
    root_tag = tree.getroot().tag
    if slot == "train_urdf" and root_tag != "robot":
        raise ValueError(f"Expected <robot> root tag for URDF, got <{root_tag}>")
    if slot == "active_mjcf" and root_tag != "mujoco":
        raise ValueError(f"Expected <mujoco> root tag for MJCF, got <{root_tag}>")
    note = f"XML root=<{root_tag}> ok"
    if slot == "active_mjcf":
        try:
            import mujoco  # type: ignore
            model = mujoco.MjModel.from_xml_path(str(candidate))
            note += f"; MuJoCo compile ok (njnt={model.njnt}, nu={model.nu}, nbody={model.nbody})"
        except ImportError:
            note += "; MuJoCo not installed in current Python (skipped compile check)"
    return note


def cmd_check(manifest: dict) -> int:
    ok = True
    for robot_id, rcfg in manifest.get("robots", {}).items():
        print(f"[robot] {robot_id} ({rcfg.get('display_name', '')})")
        print(f"  identification: {rcfg.get('identification', {}).get('status')}")
        print(f"  tasks: {', '.join(affected_tasks(manifest, robot_id)) or '(none)'}")
        for slot in ("source_urdf", "train_urdf", "active_mjcf", "evaluation_plant"):
            entry = rcfg.get(slot) or {}
            rel = entry.get("path")
            expected = entry.get("sha256")
            if not rel:
                continue
            p = REPO_ROOT / rel
            if not p.is_file():
                print(f"  [MISSING] {slot}: {rel}")
                ok = False
                continue
            actual = sha256_file(p)
            if expected and actual != expected:
                print(f"  [MISMATCH] {slot}: {rel}\n    yaml={expected}\n    disk={actual}")
                ok = False
            else:
                print(f"  [OK] {slot}: {rel} ({actual[:12]}...)")
        cand = rcfg.get("candidate")
        if cand:
            print(f"  [CANDIDATE] slot={cand.get('slot')} path={cand.get('path')} sha={str(cand.get('sha256', ''))[:12]}...")
            print("    (A/B 对比期；确认新参数正确后请用 --apply --from-candidate 转正并清空候选)")
    return 0 if ok else 1


def cmd_assert_active(manifest: dict, args: argparse.Namespace) -> int:
    """Fail fast if a validation/acceptance/training run points to a stale model file."""
    robots = manifest.get("robots", {})
    if args.robot not in robots:
        print(f"Unknown robot '{args.robot}'. Choices: {', '.join(robots)}", file=sys.stderr)
        return 2
    rcfg = robots[args.robot]
    slot = args.slot
    expected_sha = (rcfg.get(slot) or {}).get("sha256")
    expected_path = (rcfg.get(slot) or {}).get("path")
    target = Path(args.assert_active).expanduser().resolve()
    if not target.is_file():
        print(f"[BLOCK] 模型文件不存在: {target}", file=sys.stderr)
        return 2
    actual_sha = sha256_file(target)
    if actual_sha == expected_sha:
        print(f"[OK] 当前使用 active {slot}: {expected_path} ({actual_sha[:12]}...)")
        return 0
    cand = rcfg.get("candidate") or {}
    if cand and actual_sha == cand.get("sha256") and args.allow_candidate:
        print(f"[OK-CANDIDATE] 允许用于 A/B 对比的 candidate {slot}: {target} ({actual_sha[:12]}...)")
        return 0
    print(f"[BLOCK] 检测到正在使用非当前 active 的 {slot} 模型（可能是旧参数）！", file=sys.stderr)
    print(f"  传入文件: {target} (sha256={actual_sha[:16]}...)", file=sys.stderr)
    print(f"  当前生效: {expected_path} (sha256={str(expected_sha)[:16]}...)", file=sys.stderr)
    if cand and actual_sha == cand.get("sha256"):
        print("  提示: 该文件是已登记的 candidate，若本次是有意做 A/B 对比，请加 --allow-candidate。", file=sys.stderr)
    return 1


def cmd_stage(manifest: dict, args: argparse.Namespace) -> int:
    robots = manifest.get("robots", {})
    if args.robot not in robots:
        print(f"Unknown robot '{args.robot}'. Choices: {', '.join(robots)}", file=sys.stderr)
        return 2
    rcfg = robots[args.robot]
    candidate = Path(args.candidate).expanduser().resolve()
    if not candidate.is_file():
        print(f"Candidate file not found: {candidate}", file=sys.stderr)
        return 2
    check_note = validate_xml(candidate, args.slot)
    new_sha = sha256_file(candidate)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rel_or_abs = str(candidate.relative_to(REPO_ROOT)) if candidate.is_relative_to(REPO_ROOT) else str(candidate)
    rcfg["candidate"] = {
        "slot": args.slot,
        "path": rel_or_abs,
        "sha256": new_sha,
        "source_artifact": args.source,
        "note": args.note,
        "validation": check_note,
        "created_at": ts,
    }
    manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d")
    save_manifest(manifest)
    print(f"STAGED candidate for {args.robot} ({args.slot}): {rel_or_abs} ({new_sha[:12]}...)")
    print("Now run A/B comparison with --assert-active ... --allow-candidate.")
    print("Once verified correct, promote with: --robot", args.robot, "--from-candidate --apply")
    return 0


def cmd_promote(manifest: dict, args: argparse.Namespace) -> int:
    robots = manifest.get("robots", {})
    if args.robot not in robots:
        print(f"Unknown robot '{args.robot}'. Choices: {', '.join(robots)}", file=sys.stderr)
        return 2
    rcfg = robots[args.robot]
    slot = args.slot
    if slot not in ("train_urdf", "active_mjcf"):
        print(f"Refusing to overwrite slot '{slot}'. Use train_urdf or active_mjcf.", file=sys.stderr)
        return 2
    candidate = Path(args.candidate).expanduser().resolve()
    if not candidate.is_file():
        print(f"Candidate file not found: {candidate}", file=sys.stderr)
        return 2

    target_rel = rcfg[slot]["path"]
    target = REPO_ROOT / target_rel
    if not target.is_file():
        print(f"Target file not found: {target}", file=sys.stderr)
        return 2

    check_note = validate_xml(candidate, slot)
    old_sha = sha256_file(target)
    new_sha = sha256_file(candidate)
    tasks = affected_tasks(manifest, args.robot)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = REPO_ROOT / "artifacts" / "model_promotions" / f"{ts}_{args.robot}"

    print(f"Robot:          {args.robot}")
    print(f"Slot:           {slot}")
    print(f"Target:         {target_rel}")
    print(f"Candidate:      {candidate}")
    print(f"Validation:     {check_note}")
    print(f"SHA256:         {old_sha[:16]}... -> {new_sha[:16]}...")
    print(f"Source report:  {args.source or '(not provided)'}")
    print(f"Backup dir:     {backup_dir.relative_to(REPO_ROOT)}")
    print(f"Affected tasks: {', '.join(tasks)}")

    if old_sha == new_sha:
        print("Candidate is byte-identical to current target; nothing to replace.")
        return 0

    if not args.apply:
        print("\nDRY-RUN ONLY. Re-run with --apply to back up, replace, and update models_and_tasks.yaml.")
        return 0

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_file = backup_dir / f"{slot}_{target.name}"
    shutil.copy2(target, backup_file)
    meta = {
        "timestamp_utc": ts,
        "robot": args.robot,
        "slot": slot,
        "target_path": target_rel,
        "old_sha256": old_sha,
        "new_sha256": new_sha,
        "candidate_path": str(candidate),
        "source_artifact": args.source,
        "note": args.note,
        "validation": check_note,
        "backup_file": str(backup_file.relative_to(REPO_ROOT)),
        "affected_tasks": tasks,
    }
    (backup_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Atomic replace inside target directory
    tmp_fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=f".{target.suffix}.tmp")
    os.close(tmp_fd)
    try:
        shutil.copy2(candidate, tmp_name)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    # Update YAML manifest
    rcfg[slot]["sha256"] = new_sha
    id_block = rcfg.setdefault("identification", {})
    id_block["status"] = "identified"
    id_block["source_artifact"] = args.source
    id_block["updated_at"] = ts
    if args.note:
        id_block["notes"] = args.note
    rcfg.setdefault("history", []).append({
        "timestamp_utc": ts,
        "slot": slot,
        "old_sha256": old_sha,
        "new_sha256": new_sha,
        "source_artifact": args.source,
        "backup_dir": str(backup_dir.relative_to(REPO_ROOT)),
        "note": args.note,
    })
    rcfg["candidate"] = None
    manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d")
    save_manifest(manifest)

    print(f"\nPROMOTED successfully. Backup saved to {backup_dir.relative_to(REPO_ROOT)}")
    print(f"Manifest updated: {MANIFEST_PATH.relative_to(REPO_ROOT)} (candidate cleared)")
    print("Next: run regression/acceptance checks for affected tasks before training or deployment.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Check or promote identified URDF/MJCF models with YAML tracking.")
    parser.add_argument("--check", action="store_true", help="Verify manifest paths and SHA256 hashes against disk.")
    parser.add_argument("--robot", help="Robot id in models_and_tasks.yaml (e.g. chuanliantui_new_1, 2027_wheelleg).")
    parser.add_argument("--slot", choices=("train_urdf", "active_mjcf"), default="train_urdf",
                        help="Target model slot to replace (never overwrites source_urdf).")
    parser.add_argument("--candidate", help="Path to the newly identified URDF/MJCF file.")
    parser.add_argument("--from-candidate", action="store_true",
                        help="Promote the currently staged candidate recorded in models_and_tasks.yaml.")
    parser.add_argument("--stage", action="store_true",
                        help="Stage a newly identified model as candidate for A/B comparison without replacing active.")
    parser.add_argument("--assert-active", metavar="PATH",
                        help="Fail fast (exit 1) if PATH does not match the active model SHA256 in YAML.")
    parser.add_argument("--allow-candidate", action="store_true",
                        help="With --assert-active, also allow the staged candidate SHA256 for A/B comparison.")
    parser.add_argument("--source", default=None, help="Path or ID of the identification report/artifact.")
    parser.add_argument("--note", default=None, help="Short human-readable reason/summary for this replacement.")
    parser.add_argument("--apply", action="store_true", help="Actually back up, replace, and update the YAML manifest.")
    args = parser.parse_args()

    manifest = load_manifest()
    if args.check or not args.robot:
        return cmd_check(manifest)
    if args.assert_active:
        return cmd_assert_active(manifest, args)
    if args.stage:
        if not args.candidate:
            parser.error("--candidate is required with --stage.")
        return cmd_stage(manifest, args)
    if args.from_candidate:
        cand = (manifest.get("robots", {}).get(args.robot) or {}).get("candidate")
        if not cand:
            print(f"No staged candidate found for '{args.robot}'.", file=sys.stderr)
            return 2
        cand_path = Path(cand["path"])
        args.candidate = str(cand_path if cand_path.is_absolute() else REPO_ROOT / cand_path)
        args.slot = cand.get("slot", args.slot)
        args.source = args.source or cand.get("source_artifact")
        args.note = args.note or cand.get("note")
    if not args.candidate:
        parser.error("--candidate (or --from-candidate) is required when promoting a model.")
    return cmd_promote(manifest, args)


if __name__ == "__main__":
    raise SystemExit(main())
