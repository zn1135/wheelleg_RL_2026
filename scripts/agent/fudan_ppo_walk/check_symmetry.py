"""Automatic verification for fudan_ppo_walk XZ symmetry loss and config isolation (0 formal training)."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config, jump_ppo
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg, FudanStepCfgPPO
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg,
    FudanWalkCfgPPO,
    section_dict,
)
from ct_mjlab.envs.chuanliantui.model import _SIDES
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.algorithms.fudan_ppo import PPO
from ct_mjlab.rsl_rl.algorithms.symmetry import (
    mirror_action,
    mirror_history,
    mirror_latent,
    mirror_obs,
)
from scripts.agent.real2sim.replay_usb_pd_targets import PoseSolver

ROOT = Path(__file__).resolve().parents[3]
WALK_6838 = ROOT / 'logs/mjlab/fudan_ppo_walk/20261116_scan_slope5to20_mu08_resume5838_to6838_01/model_final.pt'
WALK_6838_SHA = '8a42776d8acb0bfdbbc922375d19b594964432f4fb065b23fef3a1384c3d96ad'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_involution() -> dict:
    rng = torch.Generator().manual_seed(42)
    obs = torch.randn(32, 25, generator=rng)
    hist = torch.randn(32, 125, generator=rng)
    act = torch.randn(32, 6, generator=rng)
    lat = torch.randn(32, 3, generator=rng)
    err = dict(
        obs=float((mirror_obs(mirror_obs(obs)) - obs).abs().max()),
        history=float((mirror_history(mirror_history(hist)) - hist).abs().max()),
        action=float((mirror_action(mirror_action(act)) - act).abs().max()),
        latent=float((mirror_latent(mirror_latent(lat)) - lat).abs().max()),
    )
    assert all(v == 0.0 for v in err.values()), f'Involution failed: {err}'
    return err


def _frame_from_state(cfg: FudanWalkCfg, q_hips_h7, v_motors_net, ang_vel_b, gravity_b, cmd, last_act_net):
    nom = np.array(cfg.control.nominal_leg_positions, dtype=np.float64)
    return np.concatenate([
        ang_vel_b * cfg.normalization.angular_velocity,
        gravity_b,
        cmd * np.array(cfg.normalization.command, dtype=np.float64),
        q_hips_h7 - nom,
        v_motors_net * cfg.normalization.joint_velocity,
        last_act_net,
    ])


def check_mujoco_closed_chain_mirror() -> dict:
    cfg = FudanWalkCfg()
    solver = PoseSolver()
    model, data = solver.model, solver.data
    net_order = [0, 1, 4, 2, 3, 5]

    hips = np.array([-0.48, 0.72, 0.69, -0.52], dtype=np.float64)
    w_angles = np.array([0.35, -0.80], dtype=np.float64)
    v_h7 = np.array([1.2, -0.9, -1.7, 0.6, 15.0, -11.5], dtype=np.float64)
    eul = np.array([0.08, 0.05, -0.42], dtype=np.float64)
    ang = np.array([0.35, -0.22, 0.85], dtype=np.float64)
    cmd = np.array([1.3, 0.75, 0.25], dtype=np.float64)
    last_act = np.array([0.25, -0.12, 0.40, -0.18, 0.07, -0.31], dtype=np.float64)

    def eval_pose(hips_v, w_v, eul_v):
        net_m = np.concatenate((hips_v, w_v))[net_order]
        qpos, err = solver.solve(net_m)
        assert err < 1e-8, err
        quat = Rotation.from_euler('xyz', eul_v).as_quat(scalar_first=True)
        data.qpos[:] = solver.ground(qpos, quat)
        mujoco.mj_kinematics(model, data)
        base_id = model.body('base_link').id
        R = data.xmat[base_id].reshape(3, 3)
        bp = data.xpos[base_id]
        grav_b = R.T @ np.array([0.0, 0.0, -1.0])
        lw = R.T @ (data.xpos[model.body('lfwheel').id] - bp)
        rw = R.T @ (data.xpos[model.body('rfwheel').id] - bp)
        lhip = R.T @ (data.xanchor[model.joint('lf0').id] - bp)
        rhip = R.T @ (data.xanchor[model.joint('rf0').id] - bp)
        theta_l = float(np.arctan2(lw[0] - lhip[0], -(lw[2] - lhip[2])))
        theta_r = float(np.arctan2(rw[0] - rhip[0], -(rw[2] - rhip[2])))
        return grav_b, lw, rw, theta_l, theta_r

    grav_a, lw_a, rw_a, th_l_a, th_r_a = eval_pose(hips, w_angles, eul)

    hips_m = np.array([-hips[2], -hips[3], -hips[0], -hips[1]])
    w_m = np.array([-w_angles[1], -w_angles[0]])
    v_h7_m = np.array([-v_h7[2], -v_h7[3], -v_h7[0], -v_h7[1], -v_h7[5], -v_h7[4]])
    eul_m = np.array([-eul[0], eul[1], -eul[2]])
    ang_m = np.array([-ang[0], ang[1], -ang[2]])
    cmd_m = np.array([cmd[0], -cmd[1], cmd[2]])
    last_act_m = np.array([-last_act[3], -last_act[4], -last_act[5], -last_act[0], -last_act[1], -last_act[2]])

    grav_b, lw_b, rw_b, th_l_b, th_r_b = eval_pose(hips_m, w_m, eul_m)

    wheel_xz_mirror_err = max(
        float(np.max(np.abs(lw_b[[0, 2]] - rw_a[[0, 2]]))),
        float(np.max(np.abs(rw_b[[0, 2]] - lw_a[[0, 2]]))),
    )
    wheel_y_asymmetry_m = float(abs(lw_b[1] + rw_a[1]))
    theta_swap_err = max(abs(th_l_b - th_r_a), abs(th_r_b - th_l_a))

    obs_a = _frame_from_state(cfg, hips, v_h7[net_order], ang, grav_a, cmd, last_act)
    obs_b = _frame_from_state(cfg, hips_m, v_h7_m[net_order], ang_m, grav_b, cmd_m, last_act_m)
    obs_mirror_err = float((mirror_obs(torch.tensor(obs_a)) - torch.tensor(obs_b)).abs().max())

    assert wheel_xz_mirror_err < 1e-6, wheel_xz_mirror_err
    assert theta_swap_err < 1e-6, theta_swap_err
    assert obs_mirror_err < 1e-6, obs_mirror_err
    return dict(
        wheel_xz_mirror_err_m=wheel_xz_mirror_err,
        cad_wheel_y_offset_diff_m=wheel_y_asymmetry_m,
        theta_swap_err_rad=theta_swap_err,
        obs_mirror_err=obs_mirror_err,
    )


def _standing_split_deg(policy, cfg: FudanWalkCfg) -> dict[float, float]:
    nom = np.array(cfg.control.nominal_leg_positions, dtype=np.float64)
    th = np.deg2rad(-2.0)
    out = {}
    with torch.no_grad():
        for h in (0.18, 0.22, 0.26, 0.30):
            obs = np.zeros(25, dtype=np.float32)
            obs[3] = -np.sin(th)
            obs[5] = -np.cos(th)
            obs[8] = h * 5.0
            hist = np.tile(obs, 5)
            act, _ = policy.act_inference(torch.from_numpy(obs)[None], torch.from_numpy(hist)[None])
            a = act[0].numpy()
            tgt = nom + 0.5 * np.array([a[0], a[1], a[3], a[4]])
            sw_l = -0.5 * (tgt[0] + tgt[1])
            sw_r = 0.5 * (tgt[2] + tgt[3])
            out[h] = float(np.degrees(sw_l - sw_r))
    return out


def check_in_memory_ppo_symmetry() -> dict:
    import tempfile
    from types import SimpleNamespace
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner

    assert sha(WALK_6838) == WALK_6838_SHA
    policy, saved = load_policy(WALK_6838, device='cpu')
    cfg = FudanWalkCfg()
    ppo_cfg = section_dict(FudanWalkCfgPPO().algorithm)

    # Verify resume config compatibility with old WALK 6838 checkpoint (which has no symmetry_loss_coef key)
    assert 'symmetry_loss_coef' not in saved['config']
    source_ppo = {k: v for k, v in saved['config'].items() if k != 'symmetry_loss_coef'}
    target_ppo = {k: v for k, v in ppo_cfg.items() if k != 'symmetry_loss_coef'}
    assert source_ppo == target_ppo, (source_ppo, target_ppo)

    before_splits = _standing_split_deg(policy, cfg)
    assert max(abs(v) for v in before_splits.values()) > 5.0, before_splits

    # Test real FudanRunner.load() against WALK 6838 with a lightweight mock env + temp log_dir (0 training)
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_env = object.__new__(FudanEnv)
        mock_env.num_envs = 4
        mock_env.device = 'cpu'
        mock_env.cfg = cfg
        mock_env.speed_limit = cfg.commands.velocity_initial
        mock_env.total_steps = 0
        mock_env.task_name = 'fudan_ppo_walk'
        mock_env.reset_contract = saved['reset_contract']
        mock_env.disturbance_config = from_record(saved['disturbances'])
        mock_env.env = SimpleNamespace(common_step_counter=0)
        runner = FudanRunner(mock_env, train_cfg=FudanWalkCfgPPO(), log_dir=tmpdir, device='cpu')
        restored = runner.load(
            WALK_6838,
            allow_disturbance_change=True,
            allow_terrain_change=True,
            allow_critic_observation_change=True,
        )
        assert restored['symmetry_loss_coef'] == 1.0
        assert runner.alg.symmetry_loss_coef == 1.0
        assert all(torch.equal(v.cpu(), saved['model_state_dict'][k].cpu()) for k, v in runner.policy.state_dict().items())

    # In-memory PPO update test (0 disk changes, 0 real training)
    def run_synthetic(schedule_mode: str, n_iters: int, lr: float | None = None, zero_adv: bool = False):
        work_policy = copy.deepcopy(policy).train()
        for param in work_policy.parameters():
            param.requires_grad_(True)
        run_cfg = dict(ppo_cfg, schedule=schedule_mode)
        if lr is not None:
            run_cfg['learning_rate'] = lr
            run_cfg['extra_learning_rate'] = lr
        alg = PPO(work_policy, device='cpu', **run_cfg)
        n_envs, n_steps = 32, 8
        alg.init_storage(n_envs, n_steps, [25], [144], [125], [6])

        rng = torch.Generator().manual_seed(123)
        obs_base = torch.randn(n_envs, 25, generator=rng) * 0.25
        for idx_row, h in enumerate((0.18, 0.22, 0.26, 0.30) * 4):
            obs_base[idx_row].zero_()
            obs_base[idx_row, 3] = -np.sin(np.deg2rad(-2.0))
            obs_base[idx_row, 5] = -np.cos(np.deg2rad(-2.0))
            obs_base[idx_row, 8] = h * 5.0
        hist_base = obs_base.repeat(1, 5)
        critic_base = torch.zeros(n_envs, 141)

        sym_losses, enc_losses = [], []
        for _ in range(n_iters):
            obs = obs_base.clone()
            hist = hist_base.clone()
            with torch.inference_mode():
                for _step in range(n_steps):
                    alg.act(obs, hist, critic_base)
                    alg.process_env_step(torch.zeros(n_envs), torch.zeros(n_envs, dtype=torch.bool), {}, obs)
                alg.compute_returns(torch.cat((critic_base, work_policy.encode(hist)), -1))
                if zero_adv:
                    alg.storage.advantages.zero_()
            losses = alg.update()
            assert all(np.isfinite(x) for x in losses)
            assert np.isfinite(alg.last_symmetry_loss) and np.isfinite(alg.last_encoder_symmetry_loss)
            sym_losses.append(alg.last_symmetry_loss)
            enc_losses.append(alg.last_encoder_symmetry_loss)
        splits = _standing_split_deg(work_policy.eval(), cfg)
        return sym_losses, enc_losses, splits

    sym_adapt, enc_adapt, splits_adapt = run_synthetic('adaptive', 15)
    assert sym_adapt[-1] < sym_adapt[0] * 0.25, (sym_adapt[0], sym_adapt[-1])
    assert enc_adapt[-1] < enc_adapt[0] * 0.2, (enc_adapt[0], enc_adapt[-1])
    assert max(abs(v) for v in splits_adapt.values()) < max(abs(v) for v in before_splits.values())

    sym_fixed, enc_fixed, splits_fixed = run_synthetic('fixed', 25, zero_adv=True)
    assert sym_fixed[-1] < sym_fixed[0] * 0.05, (sym_fixed[0], sym_fixed[-1])
    assert enc_fixed[-1] < enc_fixed[0] * 0.05, (enc_fixed[0], enc_fixed[-1])
    assert max(abs(v) for v in splits_fixed.values()) < 0.5, splits_fixed
    assert sha(WALK_6838) == WALK_6838_SHA
    return dict(
        before_splits_deg=before_splits,
        adaptive_15it_splits_deg=splits_adapt,
        fixed_25it_splits_deg=splits_fixed,
        adaptive_sym_loss=[sym_adapt[0], sym_adapt[-1]],
        fixed_sym_loss=[sym_fixed[0], sym_fixed[-1]],
        fixed_enc_sym_loss=[enc_fixed[0], enc_fixed[-1]],
        runner_load_walk6838_compatible=True,
    )


def check_task_isolation() -> dict:
    from ct_mjlab.envs import task_registry
    walk_cfg = FudanWalkCfg()
    walk_ppo = FudanWalkCfgPPO()
    step_cfg = FudanStepCfg()
    step_ppo = FudanStepCfgPPO()
    j_cfg = jump_config()
    j_ppo = jump_ppo()
    w2027_mod = importlib.import_module('ct_mjlab.envs.2027_wheelleg.config')
    w2027_cfg = w2027_mod.WheellegCfg()
    w2027_ppo = w2027_mod.WheellegCfgPPO()

    assert walk_cfg.rewards.scales['nominal_state'] == -5.0
    assert walk_ppo.algorithm.symmetry_loss_coef == 1.0
    assert step_cfg.rewards.scales['nominal_state'] == -0.1
    assert step_ppo.algorithm.symmetry_loss_coef == 0.0
    assert j_cfg.rewards.scales['nominal_state'] == -1.0
    assert j_ppo.algorithm.symmetry_loss_coef == 0.0
    assert task_registry.get_cfgs('fudan_ppo_jump')[1].algorithm.symmetry_loss_coef == 1.0
    assert w2027_cfg.rewards.scales['nominal_state'] == -1.0
    assert w2027_ppo.algorithm.symmetry_loss_coef == 0.0
    return dict(
        fudan_ppo_walk=dict(nominal_state=walk_cfg.rewards.scales['nominal_state'], symmetry_loss_coef=walk_ppo.algorithm.symmetry_loss_coef),
        fudan_ppo_step=dict(nominal_state=step_cfg.rewards.scales['nominal_state'], symmetry_loss_coef=step_ppo.algorithm.symmetry_loss_coef),
        fudan_ppo_jump=dict(nominal_state=j_cfg.rewards.scales['nominal_state'], symmetry_loss_coef=j_ppo.algorithm.symmetry_loss_coef),
        fudan_ppo_jump_training=dict(symmetry_loss_coef=1.0),
        wheelleg_2027=dict(nominal_state=w2027_cfg.rewards.scales['nominal_state'], symmetry_loss_coef=w2027_ppo.algorithm.symmetry_loss_coef),
    )


def main() -> None:
    report = dict(
        involution=check_involution(),
        mujoco_closed_chain=check_mujoco_closed_chain_mirror(),
        in_memory_ppo=check_in_memory_ppo_symmetry(),
        task_isolation=check_task_isolation(),
        walk_6838_sha256_unchanged=sha(WALK_6838) == WALK_6838_SHA,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
