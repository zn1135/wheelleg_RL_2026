"""针对 2027-01-02 5800H 实车 04/05 前翻的入沿抗干扰定向续训。

在冻结原视觉学生、动作教师和 right_landing（guard.pt）的前提下，仅在入沿异常门控激活时
（单轮非对称减速 / 早期前倾超标 / 入沿前轮速骤停）叠加轻量 6 维残差，保证干净轨迹零退化。
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from ct_mjlab.playback.plant import sha
from .coach import Coach, Captured, mlp
from .visual import load_sensor, Camera
from .world import World
from .sample import Starts
from .handoffs import Approach, TRAIN
from .landing import predicted_gap
from .touchdown_ppo import PPO


class LipGuard(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(32, 6)
        # 给髋部足够收腿行程以应对 05 类直腿骤停，同时限制轮速残差避免过激振荡。
        self.register_buffer("scale", torch.tensor([0.65, 0.55, 1.80, 0.25, 0.18, 0.80]))
        self.register_buffer("obs_scale", torch.tensor([5.0, 2.5, 6.0, 8.0, 15.0]))
        self.register_buffer("motor_scale", torch.tensor([1.5, 1.5, 0.35, 1.5, 1.5, 0.35]))

    def features(self, o, a, d, age):
        # d 为轮轴到首沿有符号距离（前进为正，过沿为负）。
        # o[15] = +w_L*0.05, o[18] = -w_R*0.05 -> diff = (w_L+w_R)*0.05, sum = (w_L-w_R)*0.05
        wv_diff = o[:, 15] - o[:, 18]
        wv_asym = (o[:, 15] + o[:, 18]).abs()
        gap = predicted_gap(o)
        # o[:,3] 为机体系重力 x 分量；实车/仿真前倾（低头）时 -o[:,3] 增大（或 o[:,3] 负值增大，取 abs 更稳妥）
        pitch_mag = o[:, 3].abs()
        pitch_rate = o[:, 1].abs()

        p = torch.stack(
            (
                (d - 0.10) * 4.0,
                (age - 25.0) / 25.0,
                gap * 50.0,
                wv_diff * 0.5 - 1.25,
                (o[:, 15] + o[:, 18]) * 2.0,
            ),
            1,
        )
        feat = torch.cat(
            (
                o[:, :5] * self.obs_scale,
                o[:, 9:13] * 5.0,
                o[:, 13:19] * self.motor_scale * 2.0,
                o[:, 19:25] * self.motor_scale,
                a * self.motor_scale,
                p,
            ),
            1,
        ).clamp(-4.0, 4.0)

        # 仅在 2.5 m/s 前进阶段且靠近/刚过首沿区间激活（不碰停车段，不碰末级站稳段）
        near_lip = ((0.38 - d) / 0.12).clamp(0.0, 1.0) * ((d + 0.95) / 0.15).clamp(0.0, 1.0)
        early = (age < 60.0).float()

        # 三类异常门控（在干净 D01 轨迹上尽量为 0，确保无退化）：
        # 1) 04 类：左右轮显著非对称减速（|w_L - w_R|*0.05 > 0.45 -> 约 9 rad/s 差速）
        g_asym = ((wv_asym - 0.45) / 0.25).clamp(0.0, 1.0)
        # 2) 04 类：早期明显前倾（sin(pitch) > 0.22 即 >~12.7° 或角速度过快）
        g_pitch = (((pitch_mag - 0.22) / 0.10).clamp(0.0, 1.0) + ((pitch_rate - 0.65) / 0.35).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        # 3) 05 类：靠近首沿（d < 0.30）时轮速骤降（wv_diff < 1.20 即均值 < 12 rad/s）
        g_stall = ((1.20 - wv_diff) / 0.45).clamp(0.0, 1.0) * ((0.30 - d) / 0.10).clamp(0.0, 1.0)

        anomaly = torch.maximum(torch.maximum(g_asym, g_pitch), g_stall)
        gate = anomaly * near_lip * early * (o[:, 6] > 0.0).float()
        return feat, gate

    def apply_control(self, o, a, gate, z):
        f, s, w, df, ds, dw = (self.scale * z.tanh()).unbind(1)
        delta = torch.stack((s + f + df + ds, s - f - df + ds, w + dw, -s - f + df + ds, -s + f - df + ds, -w + dw), 1)
        return a + gate[:, None] * delta

    def forward(self, o, a, d, age):
        x, g = self.features(o, a, d, age)
        return self.apply_control(o, a, g, self.actor(x))


def sample_perturbations(n, device, rng):
    """40% 干净 / 30% 04类单轮非对称减速 / 30% 05类双轮骤停或预准备延迟。"""
    u = torch.rand(n, device=device, generator=rng)
    kind = torch.zeros(n, dtype=torch.long, device=device)  # 0=clean, 1=04-asym, 2=05-stall/noprep
    kind[u >= 0.40] = 1
    kind[u >= 0.70] = 2
    side = (torch.rand(n, device=device, generator=rng) > 0.5).long()  # 0=left, 1=right
    asym_scale = 0.12 + 0.38 * torch.rand(n, device=device, generator=rng)  # 0.12..0.50
    pitch_kick = (torch.rand(n, device=device, generator=rng) < 0.5).float() * (
        0.5 + 1.5 * torch.rand(n, device=device, generator=rng)
    )
    stall_rads = 4.0 + 10.0 * torch.rand(n, device=device, generator=rng)  # 4..14 rad/s
    hold_prep = (torch.rand(n, device=device, generator=rng) < 0.65)
    return dict(
        kind=kind,
        side=side,
        asym_scale=asym_scale,
        pitch_kick=pitch_kick,
        stall_rads=stall_rads,
        hold_prep=hold_prep,
    )


@torch.no_grad()
def rollout(w, ctrl, cam, actor, steps, sigma, perturb=None):
    ctrl.reset()
    cam.reset()
    ctrl.net.noise_scale.zero_()
    noise = torch.randn(steps, w.n, 6, device="cuda") * sigma
    w_vadr = w.motor._motor_v_adr[w.motor._wheel_action_ids]
    trace = []
    dec = []
    # Track per-env perturbation triggers (once per episode as robot approaches lip)
    p_timer = torch.zeros(w.n, dtype=torch.long, device="cuda")
    p_started = torch.zeros(w.n, dtype=torch.bool, device="cuda")
    saved_h = ctrl.h.clone()
    h_saved = torch.zeros(w.n, dtype=torch.bool, device="cuda")

    for step_i, eps in enumerate(noise):
        w.command((~w.stop) * 2.5)
        o = w.d.obs
        d = cam.step(o, w.e.depth)

        if perturb is not None:
            # Distance to lip from visual estimate d (positive before lip, crosses 0 at lip)
            near_entry = (~p_started) & (d < 0.24) & (d > -0.05) & (step_i >= 8)
            p_started |= near_entry
            p_timer = torch.where(p_started, p_timer + 1, p_timer)

            # 04-type: single-wheel slowdown for 2 ticks + optional pitch kick on tick 3
            m04 = (perturb["kind"] == 1) & (p_timer >= 1) & (p_timer <= 2)
            if m04.any():
                idx04 = torch.where(m04)[0]
                is_right = perturb["side"][idx04] == 1
                s = perturb["asym_scale"][idx04]
                l_idx = idx04[~is_right]
                r_idx = idx04[is_right]
                if len(l_idx):
                    w.vels[l_idx, w_vadr[0]] *= s[~is_right]
                    o[l_idx, 15] *= s[~is_right]
                if len(r_idx):
                    w.vels[r_idx, w_vadr[1]] *= s[is_right]
                    o[r_idx, 18] *= s[is_right]
            m04_k = (perturb["kind"] == 1) & (p_timer == 3) & (perturb["pitch_kick"] > 0)
            if m04_k.any():
                idxk = torch.where(m04_k)[0]
                w.vels[idxk, 4] += perturb["pitch_kick"][idxk]

            # 05-type: dual-wheel stall at lip (matches real 05: wv -> 4..14 rad/s right at lip)
            m05_stall = (perturb["kind"] == 2) & (p_timer >= 1) & (p_timer <= 3)
            if m05_stall.any():
                idx05 = torch.where(m05_stall)[0]
                sr = perturb["stall_rads"][idx05]
                w.vels[idx05, w_vadr[0]] = sr
                w.vels[idx05, w_vadr[1]] = -sr
                o[idx05, 15] = sr * 0.05
                o[idx05, 18] = -sr * 0.05

        a = ctrl.step(d)
        x, g = actor.features(o, a, d, ctrl.h[:, 1])
        mu = actor.actor(x)
        z = mu + eps
        y = actor.apply_control(o, a, g, z)
        if sigma:
            dec.append(torch.cat((x, g[:, None], mu, z), 1))
        row = w.advance(y)
        w.progress(row)
        w.e.refresh_depth()
        trace.append(torch.cat((row, w.stop[:, None], w.stable[:, None], ctrl.h[:, [1, 4]], y, g[:, None]), 1))

    w.check()
    assert ctrl.net.digest() == ctrl.prior
    t = torch.stack(trace)
    assert torch.isfinite(t).all()
    return t, (torch.stack(dec) if sigma else None)


def objective(t, log):
    # t cols (0..29 from World.advance):
    # 0:2 wheel x, 2:4 wheel y, 6:8 wheel z, 8:11 base vel (vx,vy,vz), 11:14 gyro (wx,wy,wz),
    # 14 tilt, 17 base_peak, 21 supported, 22:25 bottom_out/exit flags, 26 fallen,
    # 30 stop, 31 stable, 32 age, 33 stop_age, 34:40 action, 40 gate
    safe = (
        (t[:, :, 17] <= 1.0)
        & (t[:, :, 22:25].amax(2) == 0)
        & (t[:, :, 26] == 0)
        & (t[:, :, 2:4].abs().amax(2) <= 1.494)
    )
    live = safe.long().cumprod(0) > 0
    hit = ~live & torch.cat((torch.ones_like(live[:1]), live[:-1]))

    stop = t[:, :, 30] > 0
    tilt = t[:, :, 14].abs()
    wx = t[:, :, 11].abs()
    wy = t[:, :, 12].abs()
    wz = t[:, :, 13].abs()
    vx = t[:, :, 8]
    vy = t[:, :, 9].abs()
    gate = log[:, :, 32]

    # 鼓励：活过入沿与两级下落、压低倾角与俯仰/横滚角速度、最终停稳 2 s，
    # 严禁通过减速躲避下阶（~stop 时对低 vx 惩罚）。
    r = (~stop).float() * (
        0.12
        - 0.85 * tilt.clamp_max(1.2)
        - 0.06 * wy.clamp_max(6.0)
        - 0.08 * wx.clamp_max(4.0)
        - 0.05 * wz.clamp_max(4.0)
        - 0.15 * vy.clamp_max(1.5)
        - 0.18 * (1.2 - vx).clamp_min(0.0)
    )
    r += stop.float() * (
        0.25
        + 0.03 * (t[:, :, 31] > 0).float()
        - 0.25 * tilt.clamp_max(1.0)
        - 0.15 * vy
        - 0.04 * wz
        - 0.22 * (t[:, :, 21] == 0).float()
    )
    r -= 0.015 * gate * log[:, :, 33:39].square().mean(2)
    r[-1] += torch.where(stop[-1], 6.0, -24.0) + 0.03 * t[:, :, 31].amax(0).clamp_max(200.0)
    return r * live - 28.0 * hit, live


def metrics(t, kind=None):
    active = t[:, :, 40].amax(0) > 0.05
    arrived = t[:, :, 30].amax(0) > 0
    clean = (t[:, :, 18].amax(0) <= 1.0) & (t[:, :, 22:25].amax((0, 2)) == 0) & (t[:, :, 26].amax(0) == 0)
    passed = clean & (t[:, :, 31].amax(0) >= 200)
    out = dict(
        total=int(t.shape[1]),
        active=int(active.sum()),
        reached=int(arrived.sum()),
        clean=int(clean.sum()),
        passed=int(passed.sum()),
        max_tilt_med=float(t[:, :, 14].abs().amax(0).median() * 57.29578),
    )
    if kind is not None:
        for k, name in ((0, "clean_env"), (1, "p04_env"), (2, "p05_env")):
            m = kind == k
            if m.any():
                out[name] = dict(
                    n=int(m.sum()),
                    active=int((active & m).sum()),
                    clean=int((clean & m).sum()),
                    passed=int((passed & m).sum()),
                )
    return out


def run(teacher, guard_student, inputs, dest, n, count, seed, warm_ckpt=None, precheck_only=False):
    if count < 0 or (not precheck_only and (count == 0 or n % 8)):
        raise ValueError("invalid budget")
    dest.mkdir(parents=True, exist_ok=precheck_only)
    w = World(n, loads=False, ccd="interior")
    start = time.time()
    try:
        with torch.cuda.stream(w.stream), SummaryWriter(str(dest)) as writer:
            torch.manual_seed(seed)
            base = Coach().cuda().eval().requires_grad_(False)
            base.restore(teacher)
            sensor, weights = load_sensor(teacher, base, guard_student)
            assert "right_landing" in weights and "lip_robust" not in weights
            base.noise_scale.zero_()
            actor = LipGuard().cuda()
            extra_meta = {}
            if warm_ckpt is not None:
                warm = torch.load(warm_ckpt, map_location="cpu", weights_only=True)
                actor.load_state_dict(warm["lip_robust"])
                if warm.get("lip_lowspeed_unlock", False):
                    base.lip_lowspeed_unlock = True
                    extra_meta["lip_lowspeed_unlock"] = True
                if "roll_smooth" in warm:
                    base.roll_smooth = warm["roll_smooth"].cuda()
                    extra_meta["roll_smooth"] = warm["roll_smooth"]
                    if "roll_smooth_cfg" in warm:
                        extra_meta["roll_smooth_cfg"] = warm["roll_smooth_cfg"]
                extra_meta["lip_robust_warm"] = sha(warm_ckpt)
                print("WARM", sha(warm_ckpt), "unlock=", base.lip_lowspeed_unlock, flush=True)
            locked_base = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
            locked_sensor = {k: v.detach().cpu().clone() for k, v in sensor.state_dict().items()}
            camera = Camera(sensor, n)
            trainer = PPO(actor)
            primary = Approach(w, inputs, TRAIN)

            def audit():
                assert all(torch.equal(v.cpu(), locked_base[k]) for k, v in base.state_dict().items())
                assert all(torch.equal(v.cpu(), locked_sensor[k]) for k, v in sensor.state_dict().items())

            rng = torch.Generator(device="cuda").manual_seed(seed + 555)
            with torch.no_grad():
                ctrl = Captured(w, base)
                synthetic = Starts(w).build(seed + 100)
                rep = 8 if n % 8 == 0 else (4 if n % 4 == 0 else 1)
                primary.draw(rep, seed + 1)
                p_pre = sample_perturbations(n, "cuda", rng)
                t, dec = rollout(w, ctrl, camera, actor, 190, 0.35, perturb=p_pre)
            pre_upd = trainer.update(t, dec, 0.35, 0.0008, max(1, min(8, n // 4)), True, objective)
            pre_met = metrics(t, p_pre["kind"])
            print("PRECHECK", pre_upd, pre_met, flush=True)
            assert not trainer.opt.state and not trainer.vo.state
            audit()
            (dest / "precheck.json").write_text(
                json.dumps({"update": pre_upd, "metrics": pre_met, "n": n, "seed": seed}, indent=2),
                encoding="utf-8",
            )
            if precheck_only:
                return

            # Fixed eval perturbation for consistent progress tracking
            eval_rng = torch.Generator(device="cuda").manual_seed(seed + 9999)
            p_eval = sample_perturbations(n, "cuda", eval_rng)

            for i in range(1, count + 1):
                ratio = i / count
                sigma = 0.42 - 0.24 * ratio
                with torch.no_grad():
                    if i % 16 == 0:
                        synthetic.build(seed + 100 + i)
                    bank = synthetic if i % 3 == 0 else primary
                    bank.draw(8, seed + 700 + i)
                    p_tr = sample_perturbations(n, "cuda", rng)
                    t, dec = rollout(w, ctrl, camera, actor, 230 if ratio <= 0.7 else 290, sigma, perturb=p_tr)
                row = trainer.update(t, dec, sigma, 0.0010 - 0.0006 * ratio, 8, reward_fn=objective)
                audit()
                for k, v in row.items():
                    writer.add_scalar("lip_robust/" + k, v, i)
                if i == 1 or i % 8 == 0 or i == count:
                    primary.draw(1, seed + 41030)
                    test_p, _ = rollout(w, ctrl, camera, actor, 450, 0.0, perturb=p_eval)
                    row["eval_perturbed"] = metrics(test_p, p_eval["kind"])
                    for k, v in row["eval_perturbed"].items():
                        if isinstance(v, (int, float)):
                            writer.add_scalar("check_perturbed/" + k, v, i)
                    audit()
                    with (dest / f"student_{i}.pt").open("xb") as out:
                        torch.save(
                            {
                                **weights,
                                **extra_meta,
                                "lip_robust": actor.state_dict(),
                                "lip_robust_seed": seed,
                                "lip_robust_step": i,
                                "lip_robust_updates": trainer.updates,
                                "lip_robust_source": sha(guard_student),
                                "collision_profile": w.guard.info["wheel_floor_detection"],
                            },
                            out,
                        )
                row.update(it=i, elapsed=round(time.time() - start, 2))
                with (dest / "train.jsonl").open("a") as out:
                    print(json.dumps(row), file=out)
                print("UPDATE", row, flush=True)
    finally:
        w.close()


if __name__ == "__main__":
    pre_flag = "--precheck" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--precheck"]
    warm = Path(args[7]) if len(args) > 7 else None
    run(*map(Path, args[:4]), *map(int, args[4:7]), warm_ckpt=warm, precheck_only=pre_flag)
