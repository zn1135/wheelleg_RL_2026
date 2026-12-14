"""isaac / standup checks. Run with python -m scripts.agent isaac <action>."""
from pathlib import Path


def check_chuanliantui_base_link_airborne_reward():
    """CPU 检查起立任务 base_link 接地惩罚；不创建仿真或训练产物。"""

    import isaacgym  # 必须先于 torch
    import torch

    from wheel_legged_gym.envs.chuanliantui_standup.chuanliantui_standup import (
        ChuanliantuiStandup,
    )
    from wheel_legged_gym.envs.chuanliantui_standup.chuanliantui_standup_config import (
        ChuanliantuiStandupCfg,
        ChuanliantuiStandupCfgPPO,
    )

    terminal_keys = ChuanliantuiStandupCfgPPO.runner.terminal_episode_keys
    assert "rew_leg_angle" not in terminal_keys
    assert "rew_wheels_airborne" in terminal_keys
    assert "rew_base_link_airborne" in terminal_keys
    assert hasattr(ChuanliantuiStandup, "_reward_wheels_airborne")
    assert "standup_curriculum_target_height" in terminal_keys

    env = ChuanliantuiStandup.__new__(ChuanliantuiStandup)
    env.cfg = ChuanliantuiStandupCfg()
    assert env.cfg.standup.success_requires_base_contact_free
    assert env.cfg.standup_curriculum.unlock_recovered_rate == 0.30
    assert env.cfg.commands.ranges.height == [0.22, 0.22]
    assert env.cfg.rewards.scales.orientation == -1.0
    assert env.cfg.rewards.scales.base_height == 1.0
    assert env.cfg.rewards.scales.leg_angle == 0.0
    assert env.cfg.rewards.height_reward_sigma == 0.01
    assert env.cfg.rewards.height_reward_contact_factor == 0.2
    assert env.cfg.rewards.base_link_reward_force_scale == 5.0
    assert env.cfg.rewards.scales.base_link_contact == -0.3
    assert env.cfg.rewards.scales.base_link_airborne == 0.2
    assert env.cfg.rewards.scales.wheels_airborne == -0.3
    env.device = "cpu"
    env.num_envs = 4
    env.dt = env.cfg.sim.dt * env.cfg.control.decimation
    env.standup_curriculum_unlocked = False
    env.has_landed = torch.tensor([False, True, True, True])
    env.termination_contact_indices = torch.tensor([0])
    env.contact_forces = torch.zeros(4, 3, 3)
    threshold = env.cfg.standup.success_base_contact_force_threshold
    env.contact_forces[1, 0, 2] = 2.5
    env.contact_forces[2, 0, 2] = 5.0

    # 奖励使用连续接触比例；成功判据仍使用严格的 0.1 N 二值阈值。
    expected = torch.tensor([0.0, 0.5, 1.0, 0.0])
    torch.testing.assert_close(env._reward_base_link_contact(), expected)
    assert torch.equal(
        env._base_link_has_contact(threshold),
        torch.tensor([False, True, True, False]),
    )

    # 走基类实际的 dt 缩放与单项裁剪路径，验证接地项为负值。
    env.rew_buf = torch.zeros(env.num_envs)
    env.reward_scales = {"base_link_contact": env.cfg.rewards.scales.base_link_contact}
    env._prepare_reward_function()
    assert env.reward_names == ["base_link_contact"]
    env.compute_reward()
    assert torch.allclose(
        env.rew_buf, expected * env.cfg.rewards.scales.base_link_contact * env.dt
    )
    torch.testing.assert_close(env.episode_sums["base_link_contact"], env.rew_buf)

    expected_airborne = torch.tensor([0.0, 0.5, 0.0, 1.0])
    torch.testing.assert_close(env._reward_base_link_airborne(), expected_airborne)
    env.rew_buf = torch.zeros(env.num_envs)
    env.reward_scales = {"base_link_airborne": env.cfg.rewards.scales.base_link_airborne}
    env._prepare_reward_function()
    assert env.reward_names == ["base_link_airborne"]
    env.compute_reward()
    assert torch.allclose(env.rew_buf, expected_airborne * 0.2 * env.dt)

    # 双轮同时无有效支撑才扣分；首次自由落下阶段虽产生该原始项，但不进入 PPO 样本。
    env.feet_indices = torch.tensor([1, 2])
    env.contact_forces[1, 1, 2] = env.cfg.standup.wheel_contact_force_threshold + 0.01
    expected_wheels_airborne = torch.tensor([1.0, 0.0, 1.0, 1.0])
    assert torch.equal(env._reward_wheels_airborne(), expected_wheels_airborne)
    env.rew_buf = torch.zeros(env.num_envs)
    env.reward_scales = {"wheels_airborne": env.cfg.rewards.scales.wheels_airborne}
    env._prepare_reward_function()
    assert env.reward_names == ["wheels_airborne"]
    env.compute_reward()
    assert torch.allclose(
        env.rew_buf,
        expected_wheels_airborne * env.cfg.rewards.scales.wheels_airborne * env.dt,
    )

    # 固定 0.20 m 指令；高度门控随 0–5 N 接触力连续从 1 过渡到 0.2。
    target_height = 0.20
    env.base_height = torch.tensor([0.20, 0.20, 0.15, 0.25])
    env.commands = torch.full((4, 3), 0.0)
    env.commands[:, 2] = target_height
    env.contact_forces[:, 0, :] = 0.0
    env.contact_forces[1, 0, 2] = 2.5
    env.contact_forces[2, 0, 2] = 5.0
    expected_height_reward = torch.exp(
        -torch.square(env.base_height - target_height)
        / env.cfg.rewards.height_reward_sigma
    ) * torch.tensor([1.0, 0.6, 0.2, 1.0])
    torch.testing.assert_close(
        env._reward_base_height(),
        expected_height_reward,
    )

    # 腿倾角项已关闭，基类准备阶段会删除零权重项，训练中不调用该奖励函数。
    env.reward_scales = {"leg_angle": env.cfg.rewards.scales.leg_angle}
    env._prepare_reward_function()
    assert env.reward_names == []

    # 课程在完整 4096 回合窗口达到 30% 恢复率后，永久切换为 0.22 m / -10。
    env.standup_curriculum_unlocked = False
    env.standup_curriculum_completed_episodes = 0
    env.standup_curriculum_recovered_episodes = 0
    env.standup_curriculum_last_recovered_rate = 0.0
    env.reward_scales = {"orientation": env.cfg.rewards.scales.orientation * env.dt}
    env.commands = torch.zeros(2, 3)
    assert env._current_standup_target_height() == 0.30
    assert env._current_standup_success_height() == 0.28
    assert not env._update_standup_curriculum(4096, 1228)
    assert not env.standup_curriculum_unlocked
    assert env._update_standup_curriculum(4096, 1229)
    assert env.standup_curriculum_unlocked
    assert env._current_standup_target_height() == 0.22
    assert env._current_standup_success_height() == 0.20
    assert torch.equal(env.commands[:, 2], torch.full((2,), 0.22))
    assert env.reward_scales["orientation"] == -10.0 * env.dt
    assert not env._update_standup_curriculum(4096, 0)
    assert env.standup_curriculum_unlocked

    # 课程解锁与窗口统计随 checkpoint 保存、在新环境实例恢复。
    checkpoint_state = env.get_checkpoint_state()
    restored_env = ChuanliantuiStandup.__new__(ChuanliantuiStandup)
    restored_env.cfg = ChuanliantuiStandupCfg()
    restored_env.dt = env.dt
    restored_env.commands = torch.zeros(2, 3)
    restored_env.reward_scales = {
        "orientation": restored_env.cfg.rewards.scales.orientation * restored_env.dt
    }
    assert restored_env.load_checkpoint_state(checkpoint_state)
    assert restored_env.standup_curriculum_unlocked
    assert restored_env.standup_curriculum_completed_episodes == 0
    assert restored_env.standup_curriculum_recovered_episodes == 0
    assert restored_env.standup_curriculum_last_recovered_rate == 1229 / 4096
    assert torch.equal(restored_env.commands[:, 2], torch.full((2,), 0.22))
    assert restored_env.reward_scales["orientation"] == -10.0 * restored_env.dt

    print("PASS: 连续 base_link 奖励与可恢复站立课程均按配置生效")


def check_policy_landing_gate():
    """CPU 检查首次落地门控：无策略阶段不运行网络，也不进入 PPO/encoder batch。"""

    from unittest.mock import patch

    import isaacgym  # 必须先于 torch
    import torch

    from wheel_legged_gym.rsl_rl.algorithms.ppo import PPO
    from wheel_legged_gym.rsl_rl.modules.actor_critic_sequence import ActorCriticSequence

    torch.manual_seed(0)
    actor_critic = ActorCriticSequence(
        num_obs=3,
        num_critic_obs=7,  # raw critic 4 + latent 3
        num_actions=2,
        num_encoder_obs=6,
        latent_dim=3,
        encoder_hidden_dims=[8],
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
    )
    ppo = PPO(
        actor_critic,
        num_learning_epochs=1,
        num_mini_batches=1,
        learning_rate=1e-3,
        extra_learning_rate=1e-3,
    )
    ppo.init_storage(
        num_envs=3,
        num_transitions_per_env=2,
        actor_obs_shape=[3],
        critic_obs_shape=[7],
        obs_history_shape=[6],
        action_shape=[2],
    )
    obs = torch.randn(3, 3)
    obs_history = torch.randn(3, 6)
    critic_obs = torch.randn(3, 4)
    first_mask = torch.tensor([False, True, False])

    with torch.inference_mode():
        with patch.object(actor_critic, "act", wraps=actor_critic.act) as actor_call:
            actions = ppo.act(obs, obs_history, critic_obs, first_mask)
            assert actor_call.call_count == 1
            assert actor_call.call_args.args[0].shape[0] == 1
    assert torch.equal(actions[~first_mask], torch.zeros(2, 2))
    assert torch.equal(ppo.transition.valid_mask, first_mask)
    with torch.inference_mode():
        ppo.process_env_step(torch.ones(3), torch.zeros(3), {}, obs)

    no_policy_mask = torch.zeros(3, dtype=torch.bool)
    with torch.inference_mode():
        with patch.object(actor_critic, "act", wraps=actor_critic.act) as actor_call:
            actions = ppo.act(obs, obs_history, critic_obs, no_policy_mask)
            assert actor_call.call_count == 0
    assert torch.equal(actions, torch.zeros_like(actions))
    with torch.inference_mode():
        ppo.process_env_step(torch.zeros(3), torch.zeros(3), {}, obs)

    with torch.inference_mode():
        with patch.object(actor_critic, "encode", wraps=actor_critic.encode) as encoder_call:
            ppo.compute_returns(critic_obs, obs_history, no_policy_mask)
            assert encoder_call.call_count == 0
    assert ppo.storage.valid_masks.sum().item() == 1
    assert torch.isfinite(ppo.storage.advantages).all()
    losses = ppo.update()
    assert all(torch.isfinite(torch.tensor(losses)))
    print("PASS: inactive environments skip actor/critic/encoder inference")
    print("PASS: inactive free-fall steps are excluded from PPO and encoder batches")


def check_standing_push_schedule():
    """CPU 推扰计划契约检查；无仿真，不代表抗扰行为验收。"""

    from copy import deepcopy
    import json
    import sys
    import tempfile

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from sim2sim.standing_push_schedule import (
        PHYSICS_DT_S, StandingPushSchedule, force_at, generate, load, validate,
    )


    def rejected(function, *args, **kwargs):
        try:
            function(*args, **kwargs)
        except ValueError:
            return
        raise AssertionError("invalid input was accepted: {} {}".format(args, kwargs))

    plan = {"version": 1, "physics_dt_s": .002, "duration_s": 30., "events": [
        {"t_start_s": 5., "duration_s": .1, "force_world_n": [10., -2., 0.]},
        {"t_start_s": 8.1, "duration_s": .1, "force_world_n": [-8., 3., 0.]},
    ]}
    schedule = StandingPushSchedule(plan)
    for event in plan["events"]:
        start = round(event["t_start_s"] / PHYSICS_DT_S)
        duration = round(event["duration_s"] / PHYSICS_DT_S)
        np.testing.assert_array_equal(schedule.force_at((start - 1) * PHYSICS_DT_S), [0., 0., 0.])
        for step in range(start, start + duration):
            np.testing.assert_array_equal(schedule.force_at(step * PHYSICS_DT_S), event["force_world_n"])
        np.testing.assert_array_equal(schedule.force_at((start + duration) * PHYSICS_DT_S), [0., 0., 0.])
        for delta in (-1e-10, 0., 1e-10):
            np.testing.assert_array_equal(schedule.force_at(start * PHYSICS_DT_S + delta), event["force_world_n"])
            np.testing.assert_array_equal(schedule.force_at((start + duration) * PHYSICS_DT_S + delta), [0., 0., 0.])
    all_forces = np.array([schedule.force_at(step * PHYSICS_DT_S) for step in range(15000)])
    assert np.count_nonzero(np.linalg.norm(all_forces, axis=1)) == 100
    np.testing.assert_allclose(all_forces.sum(axis=0) * PHYSICS_DT_S, [.2, .1, 0.], atol=1e-12)
    np.testing.assert_array_equal(schedule.force_at(29.), [0., 0., 0.])
    np.testing.assert_array_equal(schedule.force_at(5.), [10., -2., 0.])  # 无状态，允许逆序查询。
    returned = schedule.force_at(5.)
    returned[:] = 999.
    np.testing.assert_array_equal(force_at(plan, 5.), schedule.force_at(5.))
    assert StandingPushSchedule({"version": 1, "events": []}).force_at(5.).sum() == 0.
    adjacent = deepcopy(plan)
    adjacent["events"][1]["t_start_s"] = 5.1
    np.testing.assert_array_equal(StandingPushSchedule(adjacent).force_at(5.1), [-8., 3., 0.])

    generated = generate().to_dict()
    assert generated == generate().to_dict()
    assert generated != generate(seed=43).to_dict()
    numpy_parameters = generate(seed=np.int64(42), gap_s_range=np.array([3, 5]),
                                force_n_range=np.array([5, 15])).to_dict()
    assert json.loads(json.dumps(numpy_parameters)) == generated
    assert generated["events"][0]["t_start_s"] == 5.
    for index, event in enumerate(generated["events"]):
        assert 5. <= np.linalg.norm(event["force_world_n"]) <= 15.
        assert event["force_world_n"][2] == 0.
        assert event["duration_s"] == .1
        assert event["t_start_s"] + event["duration_s"] <= 30.
        if index:
            previous = generated["events"][index - 1]
            gap = event["t_start_s"] - previous["t_start_s"] - previous["duration_s"]
            assert 3. - 1e-12 <= gap <= 5. + 1e-12
    with tempfile.TemporaryDirectory(prefix="standing-push-check-") as directory:
        path = Path(directory) / "plan.json"
        path.write_text(json.dumps(generated), encoding="utf-8")
        loaded = load(path)
        original = StandingPushSchedule(generated)
        assert loaded.to_dict() == generated
        for step in range(15000):
            np.testing.assert_array_equal(loaded.force_at(step * PHYSICS_DT_S),
                                          original.force_at(step * PHYSICS_DT_S))

    for key, value in (("version", True), ("version", 2), ("physics_dt_s", .01),
                       ("duration_s", 0.), ("duration_s", float("nan")), ("events", None)):
        invalid = deepcopy(plan)
        invalid[key] = value
        rejected(validate, invalid)
    for key, value in (("t_start_s", 4.998), ("t_start_s", 5.001), ("t_start_s", True),
                       ("duration_s", 0.), ("duration_s", -.1), ("duration_s", .001),
                       ("duration_s", float("inf")), ("force_world_n", [0., 0., 0.]),
                       ("force_world_n", [1., 2.]), ("force_world_n", [True, 0., 0.]),
                       ("force_world_n", [float("nan"), 0., 0.])):
        invalid = deepcopy(plan)
        invalid["events"][0][key] = value
        rejected(validate, invalid)
    invalid = deepcopy(plan)
    invalid["events"][1]["t_start_s"] = 5.098
    rejected(validate, invalid)
    invalid = deepcopy(plan)
    invalid["events"].reverse()
    rejected(validate, invalid)
    invalid = deepcopy(plan)
    invalid["events"][1]["t_start_s"] = 29.95
    rejected(validate, invalid)
    for time in (-.002, .001, float("nan"), float("inf"), True):
        rejected(schedule.force_at, time)
    rejected(generate, seed=True)
    rejected(generate, force_n_range=(15., 5.))
    rejected(generate, gap_s_range=(5., 3.))
    rejected(generate, gap_s_range=None)
    print("PASS: 2 ms 边界/浮点误差、正负力、50步脉冲、空档/相邻/重叠、序列化及 seed 可复现性")
    print("default 30 s seed=42: {} events".format(len(generated["events"])))


def check_standup_precision_rewards():
    """CPU 回归检查：高度奖励不再裁平、起立后膝关节保留行程余量。

调用真实奖励准备/计算路径；不创建仿真或训练产物，不替代行为回放。
"""
    from xml.etree import ElementTree as ET

    import isaacgym  # 必须先于 torch
    import numpy as np
    import torch

    from wheel_legged_gym.envs.chuanliantui_standup.chuanliantui_standup import ChuanliantuiStandup
    from wheel_legged_gym.envs.chuanliantui_standup.chuanliantui_standup_config import ChuanliantuiStandupCfg


    def fixture(n):
        env = ChuanliantuiStandup.__new__(ChuanliantuiStandup)
        env.cfg = ChuanliantuiStandupCfg()
        env.device, env.num_envs, env.num_dof = "cpu", n, 6
        env.dof_names = ["rf0", "rf1", "rfwheel", "lf0", "lf1", "lfwheel"]
        env.dt = env.cfg.sim.dt * env.cfg.control.decimation
        env.rew_buf = torch.zeros(n)
        env.has_stood = torch.ones(n, dtype=torch.bool)
        env.standup_curriculum_unlocked = True
        env.termination_contact_indices = torch.tensor([0])
        env.contact_forces = torch.zeros(n, 1, 3)
        env.commands = torch.zeros(n, 3)
        env.commands[:, 2] = env.cfg.standup_curriculum.post_unlock_target_height
        return env


    def effective_reward(env, name):
        env.reward_scales = {name: getattr(env.cfg.rewards.scales, name)}
        env._prepare_reward_function()
        env.compute_reward()
        return env.rew_buf.clone()


    def check_height():
        env = fixture(4)
        env.base_height = env.commands[:, 2] + torch.tensor([0., .008, .03, -.03])
        reward = effective_reward(env, "base_height")
        assert reward[0] > reward[1] > reward[2] > 0, (
            "高度目标与 8mm/3cm 误差必须在实际裁剪之后仍可区分", reward.tolist())
        torch.testing.assert_close(reward[2], reward[3])
        # 接触门控仍有效；初始课程保留宽容差，解锁及恢复后使用精细容差。
        env.contact_forces[:, 0, 2] = 5.
        torch.testing.assert_close(effective_reward(env, "base_height"), reward * .2)
        env.contact_forces.zero_()
        env.base_height = env.commands[:, 2] + .05
        env.standup_curriculum_unlocked = False
        broad = effective_reward(env, "base_height")
        env.standup_curriculum_unlocked = True
        narrow = effective_reward(env, "base_height")
        assert torch.all(broad > narrow), (broad, narrow)
        print("PASS: 高度精度、正负误差对称、接触门控及课程宽窄容差")


    def check_knee_margin():
        env = fixture(8)
        urdf = Path(__file__).resolve().parents[3] / "resources/robots/chuanliantui_new_1/urdf/chuanliantui_train.urdf"
        joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
        props = np.zeros(6, dtype=[(key, np.float32) for key in ("lower", "upper", "velocity", "effort")])
        for i, name in enumerate(env.dof_names):
            limit = joints[name].find("limit")
            for key in props.dtype.names:
                # 连续轮不提供位置限位，本检查不对轮使用位置奖励。
                props[key][i] = float(limit.get(key, "0"))
        original = props.copy()
        env._process_dof_props(props, 0)
        assert np.array_equal(props, original), "奖励余量不得改动物理关节限位"
        assert hasattr(env, "knee_hard_limits"), "需要保存 URDF 硬限位，不能使用 97% 软限位替代"
        torch.testing.assert_close(env.knee_hard_limits, torch.tensor([[-.12, .77], [-.77, .12]]))
        margin = env.cfg.rewards.knee_limit_margin_rad
        lower, upper = env.knee_hard_limits[:, 0], env.knee_hard_limits[:, 1]
        env.dof_pos = torch.zeros(8, 6)
        env.dof_pos[:, [1, 4]] = torch.stack([
            upper - margin, upper - margin / 2, upper, upper + margin / 10,
            lower + margin / 2, lower, torch.tensor([upper[0], 0.]), upper,
        ])
        env.has_stood[-1] = False
        reward = effective_reward(env, "knee_limit_margin")
        assert abs(reward[0]) < 1e-10 and reward[-1] == 0
        assert reward[0] > reward[1] > reward[2] > reward[3], reward.tolist()
        torch.testing.assert_close(reward[1], reward[4])
        torch.testing.assert_close(reward[2], reward[5])
        torch.testing.assert_close(reward[6], reward[2] / 2)
        # 真实端点处必须保留梯度；不能像旧高度项一样被单项裁剪成平顶。
        assert reward[3] > -env.cfg.rewards.clip_single_reward * env.dt
        print("PASS: 真实硬限位、余量边界、递增惩罚、左右/上下限对称及起立门控")

    failures = []
    for check in (check_height, check_knee_margin):
        try:
            check()
        except AssertionError as error:
            failures.append(f"{check.__name__}: {error}")
    if failures:
        raise AssertionError("\n".join(failures))


def check_standup_termination():
    """CPU 检查起立任务的接地门控、持续站稳、跌倒及腾空终止；不创建仿真。"""

    from unittest.mock import patch
    from types import SimpleNamespace

    import isaacgym  # 必须先于 torch
    import torch

    from wheel_legged_gym.envs.chuanliantui.chuanliantui import Chuanliantui
    from wheel_legged_gym.envs.chuanliantui_standup.chuanliantui_standup import (
        ChuanliantuiStandup,
    )
    from wheel_legged_gym.envs.chuanliantui_standup.chuanliantui_standup_config import (
        ChuanliantuiStandupCfg,
    )


    def make_env(num_envs, unlocked=False):
        """只构造真实判定方法需要的 CPU 状态，课程字段与正常初始化一致。"""
        env = ChuanliantuiStandup.__new__(ChuanliantuiStandup)
        env.cfg = ChuanliantuiStandupCfg()
        env.num_envs = num_envs
        env.device = "cpu"
        env.dt = env.cfg.sim.dt * env.cfg.control.decimation
        env.max_episode_length = round(env.cfg.env.episode_length_s / env.dt)
        env.standup_curriculum_unlocked = unlocked
        env.standup_curriculum_completed_episodes = 0
        env.standup_curriculum_recovered_episodes = 0
        env.standup_curriculum_last_recovered_rate = 0.0
        env.commands = torch.zeros(num_envs, 3)
        env.commands[:, 2] = env._current_standup_target_height()
        env.reward_scales = {"orientation": env.cfg.rewards.scales.orientation * env.dt}
        env.projected_gravity = torch.zeros(num_envs, 3)
        env.projected_gravity[:, 2] = -1.0
        env.base_height = torch.full((num_envs,), env._current_standup_target_height())
        env.has_stood = torch.zeros(num_envs, dtype=torch.bool)
        env.standing_time = torch.zeros(num_envs)
        env.wheels_airborne_steps = torch.zeros(num_envs, dtype=torch.long)
        env.has_landed = torch.ones(num_envs, dtype=torch.bool)
        env.fail_buf = torch.zeros(num_envs)
        env.contact_forces = torch.zeros(num_envs, 3, 3)
        env.feet_indices = torch.tensor([1, 2])
        env.termination_contact_indices = torch.tensor([0])
        env.contact_forces[:, 1:, 2] = 2.0
        env.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        env.time_out_buf = torch.zeros(num_envs, dtype=torch.bool)
        env.extras = {"episode": {}}
        env.num_bodies = 3
        env.envs, env.actor_handles = [None], [None]
        env.gym = SimpleNamespace(find_actor_rigid_body_handle=lambda *args: 0)
        env.rigid_body_external_forces = torch.zeros(num_envs, 3, 3)
        env.rigid_body_external_torques = torch.zeros_like(env.rigid_body_external_forces)
        env._init_standup_pushes()
        return env


    def check_first_contact_and_episode_timeout():
        env = make_env(6)
        env.has_landed[:] = False
        env.projected_gravity[:, 2] = 1.0
        env.episode_length_buf[:] = env.max_episode_length + 1
        env.contact_forces[:] = 0.0
        env.contact_forces[4, 1:, 2] = 1.0  # 等于阈值不算支撑。
        env.contact_forces[5, 1:, 0] = 100.0  # 水平接触不算竖直支撑。
        env.check_termination()
        assert not env.get_policy_action_mask().any()
        assert not env.reset_buf.any() and not env.time_out_buf.any()
        assert (env.standing_time == 0).all()
        assert (env.wheels_airborne_steps == 0).all()

        # 当前低位后摆初态也使用同一门控；任一轮首次接触才开始策略回合。
        env.base_height[:] = env.cfg.init_state.pos[2]
        env.projected_gravity[:, 2] = -1.0
        env.contact_forces[0, 1, 2] = 1.1
        env.contact_forces[1, 2, 2] = 1.1
        env.contact_forces[2, 1:, 2] = 1.1
        env.check_termination()
        assert torch.equal(
            env.get_policy_action_mask(),
            torch.tensor([True, True, True, False, False, False]),
        )
        assert (env.episode_length_buf[:3] == 0).all()
        assert (env.episode_length_buf[3:] == env.max_episode_length + 1).all()
        assert not env.reset_buf.any()
        env.episode_length_buf[0] = env.max_episode_length
        env.episode_length_buf[1] = env.max_episode_length + 1
        env.check_termination()
        expected = torch.tensor([False, True, False, False, False, False])
        assert torch.equal(env.time_out_buf, expected)
        assert torch.equal(env.reset_buf, expected)
        print("PASS: first-wheel-contact policy gate and strict episode-timeout boundary")


    def check_continuous_success_and_latch():
        # 输入覆盖课程切换前后的真实成功门槛，不再使用旧的固定 0.30 m 门槛。
        for unlocked, target_height, success_height in ((False, .30, .28), (True, .22, .20)):
            env = make_env(6, unlocked)
            assert torch.allclose(env.commands[:, 2], torch.full((6,), target_height))
            env.base_height[:] = success_height
            env.base_height[1] = success_height - .0001
            env.projected_gravity[:, 2] = -.90
            env.projected_gravity[2, 2] = -.8999
            env.contact_forces[3, 0, 0] = .1001
            env.contact_forces[4, 0, 0] = .1  # 合力严格超过阈值才算机身接地。
            env.has_landed[5] = False
            env.contact_forces[5] = 0.0
            hold_steps = round(.5 / env.dt)
            for _ in range(hold_steps - 1):
                env.check_termination()
            assert not env.has_stood.any()  # 0.49 s 尚未满足连续时长。
            # float32 连加 0.01 在名义第 50 步可能略小于 0.5；再一步应已锁存。
            env.check_termination()
            env.check_termination()
            expected = torch.tensor([True, False, False, False, True, False])
            assert torch.equal(env.has_stood, expected), env.has_stood
            assert (env.standing_time[~expected] == 0).all()
            assert not env.reset_buf.any()

            env.base_height[0] = success_height - .0001
            env.check_termination()
            assert env.standing_time[0] == 0 and env.has_stood[0]
            env.base_height[0] = success_height
            env.check_termination()
            assert torch.isclose(env.standing_time[0], torch.tensor(env.dt))
            assert env.has_stood[0]  # 历史成功标志不随一次失稳清除。

        # 单步跨过时长边界，避免仅靠“多跑几步”掩盖错误的比较符号。
        env = make_env(2, unlocked=True)
        env.standing_time[:] = torch.tensor([.49, .4899])
        env.check_termination()
        assert torch.equal(env.has_stood, torch.tensor([True, False]))
        env.base_height[1] = .1999
        env.check_termination()
        assert env.standing_time[1] == 0 and not env.has_stood[1]
        env.base_height[1] = .22
        env.check_termination()
        assert torch.isclose(env.standing_time[1], torch.tensor(env.dt))
        assert not env.has_stood[1]  # 两段不足 0.5 s 的稳站不能拼成一次成功。
        print("PASS: curriculum height/tilt/contact boundaries, continuous 0.5 s and success latch")


    def check_delayed_fall_and_inversion():
        env = make_env(5)
        env.base_height[:] = .08
        env.has_stood[:] = True
        env.contact_forces[0, 0, 2] = 10.1
        env.projected_gravity[1, 2] = -.0999
        env.projected_gravity[2, 2] = -.1
        env.contact_forces[3, 0, 2] = 10.0
        env.contact_forces[4, 0, 2] = 11.0
        env.has_stood[4] = False
        delay_steps = round(1.0 / env.dt)
        for _ in range(delay_steps):
            env.check_termination()
            assert not env.reset_buf.any()
        assert torch.equal(env.fail_buf, torch.tensor([100., 100., 0., 0., 0.]))
        env.check_termination()
        assert torch.equal(env.reset_buf, torch.tensor([True, True, False, False, False]))
        assert not env.time_out_buf.any()
        env.contact_forces[:, 0] = 0.0
        env.projected_gravity[:, 2] = -1.0
        env.check_termination()
        assert (env.fail_buf == 0).all() and not env.reset_buf.any()

        env = make_env(4)
        env.base_height[:] = .08
        env.has_stood[:] = torch.tensor([False, True, False, True])
        env.projected_gravity[:, 2] = torch.tensor([1e-6, 1e-6, 0., 0.])
        env.check_termination()
        assert torch.equal(env.reset_buf, torch.tensor([True, True, False, False]))
        assert not env.time_out_buf.any()
        print("PASS: severe fall requires >1 s after success; pg_z>0 resets immediately")


    def check_airborne_boundary_and_recovery():
        env = make_env(8)
        env.base_height[:] = .08
        env.has_stood[1] = True
        env.contact_forces[:] = 0.0
        env.contact_forces[2, 1, 2] = 1.1
        env.contact_forces[3, 2, 2] = 1.1
        env.contact_forces[4, 1:, 2] = 1.1
        env.contact_forces[5, 1:, 2] = 1.0
        env.contact_forces[6, 1:, 0] = 100.0
        expected = torch.tensor([True, True, False, False, False, True, True, True])
        air_steps = round(.2 / env.dt)
        for _ in range(air_steps - 1):
            env.check_termination()
            assert not env.reset_buf.any()
        assert (env.wheels_airborne_steps[expected] == 19).all()
        env.check_termination()
        assert torch.equal(env.reset_buf, expected)
        assert not env.time_out_buf.any()

        # 每次仅一轮重新接地都清除计时，随后必须重新连续离地 0.2 s。
        for foot in (1, 2):
            env.contact_forces[7, foot, 2] = 1.1
            env.check_termination()
            assert env.wheels_airborne_steps[7] == 0 and not env.reset_buf[7]
            env.contact_forces[7] = 0.0
            for _ in range(air_steps - 1):
                env.check_termination()
                assert not env.reset_buf[7]
            assert env.wheels_airborne_steps[7] == 19
        env.check_termination()
        assert env.reset_buf[7] and env.wheels_airborne_steps[7] == 20
        print("PASS: 0.2 s airborne boundary and either-wheel touchdown restart the timer")


    def check_selected_reset_and_curriculum():
        env = make_env(4)
        env.has_stood[:] = torch.tensor([True, True, False, True])
        env.standing_time[:] = torch.tensor([.7, .8, .2, .9])
        env.wheels_airborne_steps[:] = torch.tensor([7, 8, 9, 10])
        env.standup_curriculum_completed_episodes = 10
        env.standup_curriculum_recovered_episodes = 4
        remaining = torch.tensor([0, 2])
        selected = torch.tensor([1, 3])
        before = {
            name: getattr(env, name)[remaining].clone()
            for name in ("has_stood", "standing_time", "wheels_airborne_steps", "has_landed")
        }
        # 父类 reset 涉及 Isaac 物理张量；仅隔离它，保留本类课程统计及清理逻辑。
        with patch.object(Chuanliantui, "reset_idx", return_value=None):
            env.reset_idx(torch.empty(0, dtype=torch.long))
            env.reset_idx(selected)
        assert not env.has_stood[selected].any()
        assert not env.has_landed[selected].any()
        assert (env.standing_time[selected] == 0).all()
        assert (env.wheels_airborne_steps[selected] == 0).all()
        for name, expected in before.items():
            assert torch.equal(getattr(env, name)[remaining], expected), name
        assert env.standup_curriculum_completed_episodes == 12
        assert env.standup_curriculum_recovered_episodes == 6
        assert env.extras["episode"]["recovered_rate"].item() == 1.0
        assert not env.standup_curriculum_unlocked
        print("PASS: selected reset clears local state and preserves other environments/global curriculum")

    check_first_contact_and_episode_timeout()
    check_continuous_success_and_latch()
    check_delayed_fall_and_inversion()
    check_airborne_boundary_and_recovery()
    check_selected_reset_and_curriculum()
    print("CPU numerical checks only; no physics, training, playback or sim2sim acceptance.")
