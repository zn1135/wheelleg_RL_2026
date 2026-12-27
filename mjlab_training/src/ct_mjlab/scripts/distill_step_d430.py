"""fudan_ppo_step D430 视觉蒸馏（Stage 2, Extreme Parkour 路线）一步到位入口。

特点：
1. 冻结已有特权/盲 Step Teacher（仅用其 encode(history) 与 actor）；
2. 在 GPU 并行 StepEnv 上开启 D430 射线 + 实测退化 + 异步延迟 + 外参随机化；
3. 训练轻量 CNN+GRU 编码器 (D430DepthEncoder) 同时对齐 Teacher 隐向量与动作；
4. 装车标定完成后只需传入 --extrinsics-json / --profile-json 即可直接开训。

示例：
  # 快速自检（4 环境 2 轮，不写大日志）
  mjlab_training/.venv/bin/python -m ct_mjlab.scripts.distill_step_d430 \
    --teacher logs/mjlab/fudan_ppo_step/20261216-155939_sysid4400_1p5_v18_500_l40/model_final.pt \
    --selfcheck

  # 预训练/正式蒸馏（示例 256 环境 200 轮）
  mjlab_training/.venv/bin/python -m ct_mjlab.scripts.distill_step_d430 \
    --teacher <step_teacher.pt> --num-envs 256 --iterations 200 \
    --log-dir logs/mjlab/fudan_ppo_step_d430/pretrain_01

  # 装车标定完成后直接替换真实外参与噪声档案
  mjlab_training/.venv/bin/python -m ct_mjlab.scripts.distill_step_d430 \
    --teacher <step_teacher.pt> \
    --extrinsics-json artifacts/d430_calibration/extrinsics.json \
    --profile-json artifacts/d430_calibration/d430_profile.json \
    --num-envs 1024 --iterations 500
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg, SYSID_FULL
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.sensors import D430DepthEncoder, D430MountCfg


def resolve_mount(args) -> D430MountCfg:
    if args.extrinsics_json:
        return D430MountCfg.from_extrinsics_json(args.extrinsics_json).with_randomization()
    return D430MountCfg.from_profile_preset(args.mount, path=args.profile_json).with_randomization()


def main():
    p = argparse.ArgumentParser(description="Stage-2 D430 Depth Distillation for fudan_ppo_step")
    p.add_argument("--teacher", type=Path, required=True, help="已有 Step Teacher 权重 (.pt)")
    p.add_argument("--recipe", type=str, default=SYSID_FULL, help=f"Step 配方 (默认 {SYSID_FULL})")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--rollout-steps", type=int, default=24, help="每轮 rollout 步数")
    p.add_argument("--iterations", type=int, default=100, help="蒸馏迭代轮数")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--height", type=int, default=27)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--latent-weight", type=float, default=1.0)
    p.add_argument("--action-weight", type=float, default=1.0)
    p.add_argument("--mount", type=str, default="cad_measured", help="安装预设名 (cad_measured / front_top_recommended / front_bottom_backup)")
    p.add_argument("--extrinsics-json", type=Path, default=None, help="装车标定输出的 extrinsics.json")
    p.add_argument("--profile-json", type=Path, default=None, help="白墙拟合输出的 d430_profile.json")
    p.add_argument("--log-dir", type=Path, default=None)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--selfcheck", action="store_true", help="4 环境 2 轮快速端到端自检")
    args = p.parse_args()

    if args.selfcheck:
        args.num_envs = 4
        args.rollout_steps = 8
        args.iterations = 2

    if not args.teacher.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher}")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    # 1. 加载冻结 Teacher 并自动探测隐向量维度
    teacher, saved = load_policy(args.teacher, device=device)
    teacher.eval().requires_grad_(False)

    # 2. 配置带 D430 传感器的 StepEnv
    mount = resolve_mount(args)
    cfg = FudanStepCfg(
        version=args.recipe,
        enable_d430=True,
        d430_mount=mount,
        d430_width=args.width,
        d430_height=args.height,
    )
    if args.profile_json is not None:
        cfg.step.d430.profile_path = str(args.profile_json)

    env = StepEnv(num_envs=args.num_envs, seed=args.seed, device=args.device, randomized=not args.selfcheck, cfg=cfg)
    try:
        obs, critic, history = env.reset()
        with torch.no_grad():
            t_latent_probe = teacher.encode(history)
        latent_dim = int(t_latent_probe.shape[-1])
        proprio_dim = int(obs.shape[-1])

        encoder = D430DepthEncoder(
            height=args.height,
            width=args.width,
            proprio_dim=proprio_dim,
            latent_dim=latent_dim,
            hidden_dim=args.hidden_dim,
        ).to(device)
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr)

        print(
            f"[蒸馏初始化] teacher={args.teacher.name} | envs={args.num_envs} | "
            f"depth=({args.height}x{args.width}) | proprio={proprio_dim} | latent={latent_dim} | "
            f"mount=pos{mount.pos_m} pitch={mount.pitch_deg:.1f}deg"
        )

        log_dir = args.log_dir
        if not args.selfcheck:
            if log_dir is None:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                log_dir = Path("logs/mjlab/fudan_ppo_step_d430") / f"{stamp}_distill"
            log_dir.mkdir(parents=True, exist_ok=True)
            meta = dict(
                teacher=str(args.teacher),
                recipe=args.recipe,
                num_envs=args.num_envs,
                width=args.width,
                height=args.height,
                proprio_dim=proprio_dim,
                latent_dim=latent_dim,
                hidden_dim=args.hidden_dim,
                mount=dict(
                    pos_m=list(mount.pos_m),
                    roll_deg=mount.roll_deg,
                    pitch_deg=mount.pitch_deg,
                    yaw_deg=mount.yaw_deg,
                    pos_jitter_m=list(mount.pos_jitter_m),
                    rpy_jitter_deg=list(mount.rpy_jitter_deg),
                ),
                profile_json=str(args.profile_json) if args.profile_json else "default",
                teacher_iterations=saved.get("iterations"),
            )
            (log_dir / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        hidden = encoder.init_hidden(args.num_envs, device=device)
        t0 = time.monotonic()

        for it in range(1, args.iterations + 1):
            latent_losses = []
            action_losses = []
            action_maes = []
            valid_fracs = []
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)

            # 截断 BPTT 窗口
            hidden = hidden.detach()
            for _ in range(args.rollout_steps):
                with torch.no_grad():
                    t_latent = teacher.encode(history)
                    t_action = teacher.actor(torch.cat((obs, t_latent), dim=-1))
                    # 环境复位会原地更新深度图，反向传播需要保留当前帧。
                    depth_in = env.d430_depth.clone()

                s_latent, hidden = encoder(depth_in, obs, hidden)
                s_action = teacher.actor(torch.cat((obs, s_latent), dim=-1))

                l_lat = F.mse_loss(s_latent, t_latent)
                l_act = F.mse_loss(s_action, t_action)
                total_loss = total_loss + args.latent_weight * l_lat + args.action_weight * l_act

                latent_losses.append(float(l_lat.detach()))
                action_losses.append(float(l_act.detach()))
                action_maes.append(float((s_action - t_action).abs().mean().detach()))
                valid_fracs.append(float((depth_in > 0).float().mean().detach()))

                # 预训练/在线蒸馏：用 Teacher 动作驱动环境，稳步收集台阶接触分布
                obs, critic, _rew, done, _info, history = env.step(t_action)
                hidden = encoder.reset_hidden(hidden, done)

            mean_loss = total_loss / max(1, args.rollout_steps)
            mean_loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()

            elapsed = time.monotonic() - t0
            steps_done = it * args.rollout_steps * args.num_envs
            if it == 1 or it == args.iterations or it % 10 == 0:
                print(
                    f"[iter {it:4d}/{args.iterations}] "
                    f"lat_mse={sum(latent_losses)/len(latent_losses):.5f} | "
                    f"act_mse={sum(action_losses)/len(action_losses):.5f} | "
                    f"act_mae={sum(action_maes)/len(action_maes):.4f} | "
                    f"depth_valid={100*sum(valid_fracs)/len(valid_fracs):.1f}% | "
                    f"fps={steps_done/max(1e-3, elapsed):.0f}"
                )

            if log_dir is not None and (it % args.save_every == 0 or it == args.iterations):
                ckpt = dict(
                    iteration=it,
                    encoder_state_dict=encoder.state_dict(),
                    proprio_dim=proprio_dim,
                    latent_dim=latent_dim,
                    hidden_dim=args.hidden_dim,
                    height=args.height,
                    width=args.width,
                )
                torch.save(ckpt, log_dir / ("depth_encoder_final.pt" if it == args.iterations else f"depth_encoder_{it}.pt"))

        if log_dir is not None:
            print(f"[完成] 权重与配置已保存至: {log_dir}")
        else:
            print("[自检通过] 蒸馏管线端到端运行正常。")
    finally:
        env.env.close()


if __name__ == "__main__":
    main()
