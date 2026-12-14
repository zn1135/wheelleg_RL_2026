"""real2sim / h7 policy checks. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def check_h7_policy_control():
    """在电脑上对照 H7 纯 C 虚拟 PD 与 B 闭链力矩映射；不打开硬件。"""
    import ctypes as ct
    import subprocess
    import tempfile

    import isaacgym  # 必须先于 sim 间接导入的 torch
    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT))
    from sim2sim import mj_sim2sim_ct as sim


    Float6 = ct.c_float * 6
    Float4 = ct.c_float * 4
    Jacobian = (ct.c_float * 2) * 2
    Flags6 = ct.c_uint8 * 6


    def expected(action, pos, vel, jac, limits):
        virtual = sim.compute_torques(np.asarray(action, dtype=np.float64),
                                      np.asarray((pos[0], pos[1], 0.0,
                                                  pos[2], pos[3], 0.0), dtype=np.float64),
                                      np.asarray(vel, dtype=np.float64))
        # B: DM0/2 CAD rear; DM1/3 CAD front.
        mapped = np.array((jac[1][1] * virtual[4],
                           virtual[3] + jac[1][0] * virtual[4],
                           -jac[0][1] * virtual[1],
                           -(virtual[0] + jac[0][0] * virtual[1]),
                           virtual[5], -virtual[2]))
        clipped = np.abs(mapped) > limits
        return virtual, np.clip(mapped, -limits, limits), clipped.astype(np.uint8)


    def main():
        parser = argparse.ArgumentParser(description=check_h7_policy_control.__doc__)
        parser.add_argument("--h7-root", type=Path, default=os.environ.get("H7_REPO_PATH"))
        parser.add_argument("--out", type=Path, required=True)
        args = parser.parse_args()
        if not args.h7_root or not args.h7_root.is_dir():
            parser.error("请配置 H7_REPO_PATH 或 --h7-root")
        if args.out.exists():
            parser.error("结果文件已存在")
        import importlib.util
        spec = importlib.util.spec_from_file_location("host_tests", args.h7_root / "tools/test_host.py")
        host_tests = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host_tests)
        compiler, env = host_tests.host_compiler()
        with tempfile.TemporaryDirectory(prefix="policy-control-check-") as temporary:
            shared = Path(temporary) / "policy_control.so"
            command = compiler + ["-std=c11", "-Wall", "-Wextra", "-Werror", "-shared",
                                  "-fPIC", "-IApp", "App/lower_policy_control.c", "-lm",
                                  "-o", str(shared)]
            subprocess.run(command, cwd=args.h7_root, env=env, check=True)
            library = ct.CDLL(str(shared))
            compute = library.Lower_Policy_Control_Compute
            compute.argtypes = [ct.POINTER(ct.c_float), ct.POINTER(ct.c_float),
                                ct.POINTER(ct.c_float), ct.POINTER(ct.c_float * 2),
                                ct.POINTER(ct.c_float), ct.POINTER(ct.c_float),
                                ct.POINTER(ct.c_float), ct.POINTER(ct.c_uint8)]
            compute.restype = ct.c_bool
            rng = np.random.default_rng(20261001)
            maximum = {"virtual_tau": 0.0, "motor_tau": 0.0}
            for index in range(1000):
                action = np.asarray(rng.uniform(-120, 120, 6), dtype=np.float32)
                pos = np.asarray(rng.uniform(-2, 2, 4), dtype=np.float32)
                vel = np.asarray(rng.uniform(-10, 10, 6), dtype=np.float32)
                jac = np.asarray(rng.uniform(-5, 5, (2, 2)), dtype=np.float32)
                limits = np.asarray((rng.uniform(1, 40), rng.uniform(1, 40),
                                     rng.uniform(1, 40), rng.uniform(1, 40),
                                     rng.uniform(0.1, 3.9), rng.uniform(0.1, 3.9)),
                                    dtype=np.float32)
                virtual, motor, saturated = Float6(), Float6(), Flags6()
                ok = compute(Float6(*action), Float4(*pos), Float6(*vel),
                             Jacobian(*(tuple(row) for row in jac)), Float6(*limits),
                             virtual, motor, saturated)
                if not ok:
                    raise AssertionError("C rejected finite case {}".format(index))
                reference = expected(action, pos, vel, jac, limits)
                for name, actual, target in (("virtual_tau", virtual, reference[0]),
                                             ("motor_tau", motor, reference[1])):
                    error = float(np.max(np.abs(np.asarray(actual) - target)))
                    maximum[name] = max(maximum[name], error)
                    np.testing.assert_allclose(actual, target, atol=2e-4, rtol=2e-4)
                np.testing.assert_array_equal(saturated, reference[2])
        source = args.h7_root / "App/lower_policy_control.c"
        report = {"samples": 1000, "max_abs_error": maximum,
                  "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "scope": "离线数值对照；B 的绝对零点、极性和整机输出仍待实测"}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))

    main()


def check_h7_policy_timing():
    """Host check of H7 policy divider and recovery timers; no target connection."""
    import re
    import subprocess

    ROOT = Path(__file__).resolve().parents[3]

    HARNESS = r'''
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "rl_observation.h"
static unsigned tick_ms, releases, last_release;
static void *policy_tick_sem_handle;
static void Latency_Tick(unsigned channel) { assert(channel == 1u); }
static void osSemaphoreRelease(void *handle)
{
    (void)handle;
    assert(tick_ms - last_release == 10u);
    last_release = tick_ms;
    releases++;
}
POLICY_DIVIDER
int main(void)
{
    unsigned pd_steps = 0u;
    rl_recovery_state_t state = {0};
    assert(MACHINE_POLICY_DIV == 10u);
    assert(fabsf(MACHINE_POLICY_DT - .01f) < 1e-7f);
    for (tick_ms = 1u; tick_ms <= 1000u; tick_ms++) {
        Policy_Tick_Div();
        if (tick_ms % MACHINE_RL_CTRL_DIV == 0u) { pd_steps++; }
    }
    assert(releases == 100u);
#if MACHINE_DEFAULT == MACHINE_ID_BIG_WHEELLEG
    assert(pd_steps == 500u);
#else
    assert(pd_steps == 1000u);
#endif
    RL_Recovery_Update(&state, 1u, 1u, 1u, .1f, .27f);
    assert(state.phase == RL_RECOVERY_HOLD && state.hold_ms == 0u);
    for (unsigned i = 1u; i < 200u; i++) {
        RL_Recovery_Update(&state, 1u, 1u, 1u, .1f, .27f);
        assert(state.phase == RL_RECOVERY_HOLD);
    }
    RL_Recovery_Update(&state, 1u, 1u, 1u, .1f, .27f);
    assert(state.phase == RL_RECOVERY_RECOVER && state.hold_ms == 200u);
    for (unsigned i = 1u; i < 500u; i++) {
        RL_Recovery_Update(&state, 1u, 1u, 0u, .27f, .27f);
        assert(state.phase == RL_RECOVERY_RECOVER);
    }
    RL_Recovery_Update(&state, 1u, 1u, 0u, .27f, .27f);
    assert(state.phase == RL_RECOVERY_NORMAL && state.ground_start == 1u);
    RL_Recovery_Update(&state, 0u, 1u, 0u, .27f, .27f);
    assert(state.phase == RL_RECOVERY_IDLE && state.ground_start == 0u);
    printf("{\"machine\":%u,\"policy_calls_per_1000_ticks\":%u,\"pd_divider_count\":%u,\"hold_ms\":200,\"stable_ms\":500}\n", MACHINE_DEFAULT, releases, pd_steps);
    return 0;
}
'''

    parser = argparse.ArgumentParser(description=check_h7_policy_timing.__doc__)
    parser.add_argument('--h7-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output exists; use a new path')
    h7 = args.h7_root.resolve()
    source = h7 / 'imcalib/task/robot_control.c'
    # 分频函数直接取实际源码，外设/信号量仅用宿主替身计数。
    match = re.search(r'void Policy_Tick_Div\(void\)\s*\{.*?^\}', source.read_text(), re.M | re.S)
    if match is None:
        raise ValueError('Policy_Tick_Div not found')
    directory = args.out.parent / 'policy-timing-host'
    directory.mkdir(parents=True, exist_ok=False)
    harness = directory / 'timing.c'
    harness.write_text(HARNESS.replace('POLICY_DIVIDER', match.group()))
    compiler = os.environ['CC']
    results, commands = [], []
    for machine in (0, 1):
        binary = directory / f'check-{machine}'
        command = [compiler, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                   f'-DMACHINE_DEFAULT={machine}', '-I' + str(h7 / 'imcalib/config'),
                   '-I' + str(h7 / 'imcalib/common'), '-I' + str(h7 / 'imcalib/Algorithm'),
                   str(harness), str(h7 / 'imcalib/Algorithm/rl_observation.c'), '-lm', '-o', str(binary)]
        commands.append(command)
        built = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (directory / f'build-{machine}.log').write_text(built.stdout)
        built.check_returncode()
        checked = subprocess.run([str(binary)], text=True, capture_output=True, check=True)
        results.append(json.loads(checked.stdout))
    paths = [source, h7 / 'imcalib/config/machine_config.h',
             h7 / 'imcalib/Algorithm/rl_observation.c', Path(__file__)]
    report = {'ok': True, 'scope': 'Extracted actual policy divider, actual recovery C and config; IRQ/RTOS stubs, not measured board timing or complete actuation scheduling',
              'results': results, 'commands': commands,
              'sources_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'ok': True, 'results': results}), flush=True)


def check_h7_policy_warmup():
    """CPU 检查 H7 闭链回放的十拍预热和无效观测恢复，不启动仿真。"""

    import isaacgym  # 必须先于 torch
    import numpy as np

    from sim2sim import mj_sim2sim_ct as sim

    history_type = getattr(sim, "H7PolicyHistory", None)
    assert history_type is not None, "闭链回放尚未接入 H7 十拍预热及失效恢复"
    state = history_type()
    for step in range(10):
        obs = np.full(25, step + 1.0)
        history, active = state.update(obs, True)
        assert not active, "H7 的前十个有效策略步只能运行零动作 PD"
        np.testing.assert_equal(history[-25:], obs)
        if step == 0:
            np.testing.assert_equal(history, np.ones(125))
    history, active = state.update(np.full(25, 11.0), True)
    assert active
    np.testing.assert_equal(history.reshape(5, 25)[:, 0], [7, 8, 9, 10, 11])
    history, active = state.update(np.full(25, 999.0), False)
    assert not active
    np.testing.assert_equal(history, np.zeros(125))
    assert not state.ready, "无效观测必须关闭 PD 出力资格"
    for _ in range(10):
        history, active = state.update(np.full(25, 4.0), True)
        assert not active
        np.testing.assert_equal(history, np.full(125, 4.0))
    assert state.update(np.zeros(25), True)[1]
    history, active = state.update(np.full(25, np.nan), True)
    assert not active and np.isfinite(history).all()
    state.reset()
    history, active = state.update(np.full(25, 2.0), True)
    assert not active
    assert state.ready, "有效预热必须允许零动作 PD，与无效观测区分"
    np.testing.assert_equal(history, np.full(125, 2.0))
    print("PASS: H7 十拍预热、FIFO 顺序、无效观测清理和重置后重新预热")


def check_h7_simulation_latency():
    """Check training PD delays/references and measured playback timing; no learning."""
    import math

    import numpy as np
    import torch

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    sys.path.insert(0, str(ROOT / 'mjlab_training/src'))

    parser = argparse.ArgumentParser(description=check_h7_simulation_latency.__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output path')
    import mj_sim2sim_huananhu_multimode as cpu
    from ct_mjlab.envs.chuanliantui.multimode_env_cfg import make_multimode_env_cfg
    from mjlab.envs import ManagerBasedRlEnv

    playback = cpu.Playback()
    profile = playback.h7_timing
    paired = profile['paired_cache_to_first_pd_us']
    assert paired['count'] == 1017
    assert all(int(np.floor(paired[k] / 2000 + .5)) == 1 for k in ('min', 'mean', 'max'))
    assert not profile['simulation']['microsecond_jitter_modeled']
    configs = [make_multimode_env_cfg(play=play) for play in (False, True)]
    for cfg in configs:
        assert cfg.sim.mujoco.timestep == cpu.DT == .002
        assert cfg.decimation == cpu.DECIMATION == 5
    assert profile['simulation']['policy_dt_s'] == .01
    assert configs[0].actions['pd'].action_delay_s is None
    assert configs[0].actions['pd'].action_delay_choices_s == (.002, .004)
    assert configs[0].actions['pd'].randomize_delays
    assert configs[0].actions['pd'].nominal_leg_offset_range == (-math.radians(5), math.radians(5))
    assert configs[1].actions['pd'].action_delay_s == .002
    assert not configs[1].actions['pd'].randomize_delays
    assert configs[1].actions['pd'].nominal_leg_offset_range == (0., 0.)
    # Sensor randomization is separate from the selected measured action path.
    assert configs[0].observations['actor'].terms['proprioception'].params['cfg'].delay
    assert not configs[1].observations['actor'].terms['proprioception'].params['cfg'].delay

    captured = []
    controls = playback.controls
    def record_controls(action):
        captured.append((float(playback.data.time), action.copy()))
        return controls(action)
    playback.controls = record_controls
    a, b = np.full(6, .01, dtype=np.float32), np.full(6, -.01, dtype=np.float32)
    playback.step(lambda obs: a)
    playback.step(lambda obs: b)
    for i, (_, action) in enumerate(captured):
        expected = np.zeros(6) if i == 0 else a if i <= cpu.DECIMATION else b
        np.testing.assert_allclose(action, expected, atol=1e-8)
    assert abs(captured[1][0] - .002) < 1e-12
    assert abs(captured[6][0] - .012) < 1e-12
    np.testing.assert_array_equal(playback.last_action, b)
    playback.reset()
    captured.clear()
    playback.step(lambda obs: a)
    np.testing.assert_array_equal(captured[0][1], np.zeros(6))

    cfg = configs[1]
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        assert env.physics_dt == .002 and env.step_dt == .01
        env.reset(seed=42)
        term = env.action_manager.get_term('pd')
        assert term._ground_hold_steps == 20  # 策略加速后，启动零力矩仍保持0.2秒。
        assert bool((term.action_delay_steps == 1).all())
        assert bool((term.wheel_action_delay_steps == 1).all())
        assert not bool(term.nominal_offset.any())
        env.command_manager.get_term('standup').ground_start[:] = False
        # Fixed state isolates action timing from motion; only one leg is excited.
        env.sim.data.qpos[:, term._motor_q_adr] = term.nominal_positions
        env.sim.data.qvel[:, term._motor_v_adr] = 0.
        action = torch.zeros((4, 6), device=env.device)
        action[:, 0] = .1
        term.reset()
        term.process_actions(action)
        term.apply_actions()
        torch.testing.assert_close(term._torques, torch.zeros_like(action), atol=1e-5, rtol=0)
        term.apply_actions()
        expected = torch.zeros_like(action); expected[:, 0] = 3.
        torch.testing.assert_close(term._torques, expected, atol=1e-5, rtol=0)
        # A partial reset must clear only those environments' queued actions.
        ids = torch.tensor([0, 2], device=env.device)
        term.reset(ids)
        term.process_actions(action * 2)
        term.apply_actions()
        expected[ids] = 0
        torch.testing.assert_close(term._torques, expected, atol=1e-5, rtol=0)
        term.apply_actions()
        expected[:, 0] = 6.
        torch.testing.assert_close(term._torques, expected, atol=1e-5, rtol=0)
        # Reset the real physics, then exercise managers and 39/82 observations.
        env.reset(seed=42)
        applied_steps = []
        apply_actions = term.apply_actions
        def count_apply_actions():
            applied_steps.append(1)
            return apply_actions()
        term.apply_actions = count_apply_actions
        with torch.inference_mode():
            for _ in range(32):
                obs, reward, _, _, _ = env.step(torch.zeros_like(action))
                assert obs['actor'].shape == (4, 39) and obs['critic'].shape == (4, 82)
                assert all(bool(torch.isfinite(obs[k]).all()) for k in ('actor', 'critic'))
                assert bool(torch.isfinite(reward).all())
        assert len(applied_steps) == 32 * 5
        result = dict(passed=True, paired_source_samples=1017, action_delay_steps=1,
                      mjlab_physics_dt_s=env.physics_dt, mjlab_policy_dt_s=env.step_dt,
                      mjlab_pd_substeps_per_action=len(applied_steps) // 32,
                      cpu_policy_dt_s=cpu.DT * cpu.DECIMATION,
                      simulated_action_delay_ms=2., microsecond_jitter_modeled=False,
                      cpu_first_action_applied_ms=2., cpu_second_action_applied_ms=12.,
                      cpu_reset=True, gpu_partial_reset=True, gpu_envs=4, finite_policy_steps=32,
                      scope='finite timing/physics checks only; no learning or behavior acceptance')
    finally:
        env.close()

    cfg = configs[0]
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        assert env.physics_dt == .002 and env.step_dt == .01
        env.reset(seed=42)
        term = env.action_manager.get_term('pd')
        offset = term.nominal_offset.clone()
        nominal = term.nominal_positions.clone()
        legs, wheels = term._leg_action_ids, term._wheel_action_ids
        assert bool((offset[:, legs].abs() <= math.radians(5)).all())
        assert bool((offset[:, legs] != 0.).all())
        assert torch.unique(offset[:, legs]).numel() == 16
        assert not bool(offset[:, wheels].any())
        base = nominal - offset
        torch.testing.assert_close(base[:, legs], torch.tensor(
            cfg.actions['pd'].nominal_leg_positions, device=env.device).expand(4, -1))
        # At the original pose, zero action must command the sampled PD offset.
        env.command_manager.get_term('standup').ground_start[:] = False
        env.sim.data.qpos[:, term._motor_q_adr] = base
        env.sim.data.qvel[:, term._motor_v_adr] = 0.
        term.process_actions(torch.zeros((4, 6), device=env.device))
        term.apply_actions()
        expected = torch.zeros_like(offset)
        expected[:, legs] = (cfg.actions['pd'].leg_stiffness * term.kp_scale[:, legs]
                             * offset[:, legs] * term.motor_strength[:, legs])
        torch.testing.assert_close(term._torques, expected, atol=5e-6, rtol=1e-5)
        from ct_mjlab.envs.chuanliantui.multimode_observations import get_state
        sensors = get_state(env)
        torch.testing.assert_close(sensors.raw_sensors()[:, 6:12],
                                   -offset[:, sensors.action_order], atol=1e-7, rtol=0)
        # At the shifted reference both the raw relative angles and zero-action PD vanish.
        env.sim.data.qpos[:, term._motor_q_adr] = nominal
        term.apply_actions()
        torch.testing.assert_close(term._torques, torch.zeros_like(offset), atol=1e-5, rtol=0)
        torch.testing.assert_close(sensors.raw_sensors()[:, 6:12], torch.zeros_like(offset))
        samples = []
        for _ in range(32):
            term.reset()
            samples.append(torch.stack((term.action_delay_steps.clone(),
                                        term.wheel_action_delay_steps.clone()), dim=1))
        sampled = torch.cat(samples)
        assert set(sampled[:, 0].tolist()) == set(sampled[:, 1].tolist()) == {1, 2}
        assert set(map(tuple, sampled.tolist())) == {(1, 1), (1, 2), (2, 1), (2, 2)}
        assert bool((sampled[:, 0] != sampled[:, 1]).any())
        before = term.action_delay_steps.clone(), term.wheel_action_delay_steps.clone()
        term.reset(torch.tensor([0, 2], device=env.device))
        torch.testing.assert_close(term.nominal_offset, offset, rtol=0, atol=0)
        torch.testing.assert_close(term.nominal_positions, nominal, rtol=0, atol=0)
        for actual, previous in zip((term.action_delay_steps, term.wheel_action_delay_steps), before):
            torch.testing.assert_close(actual[[1, 3]], previous[[1, 3]])

        # Cover each discrete lag through PD at a fixed state, including old-action holding.
        term.reset()
        term.action_delay_steps[:] = torch.tensor([1, 2, 1, 2], device=env.device)
        term.wheel_action_delay_steps[:] = torch.tensor([2, 1, 1, 2], device=env.device)
        term.kp_scale.fill_(1.); term.kd_scale.fill_(1.); term.motor_strength.fill_(1.)
        env.command_manager.get_term('standup').ground_start[:] = False
        env.sim.data.qpos[:, term._motor_q_adr] = term.nominal_positions
        env.sim.data.qvel[:, term._motor_v_adr] = 0.
        action = torch.full((4, 6), .1, device=env.device)
        delays = term.action_delay_steps[:, None].expand_as(action).clone()
        delays[:, term._wheel_action_ids] = term.wheel_action_delay_steps[:, None]
        magnitude = torch.full_like(action, term.cfg.leg_stiffness * term.cfg.leg_position_scale * .1)
        magnitude[:, term._wheel_action_ids] = term.cfg.wheel_stiffness * term.cfg.wheel_velocity_scale * .1
        term.process_actions(action)
        for tick in range(5):
            term.apply_actions()
            expected = magnitude * (tick >= delays)
            torch.testing.assert_close(term._torques, expected, atol=1e-5, rtol=0)
        term.process_actions(action * 2)
        for tick in range(5):
            term.apply_actions()
            expected = magnitude * (1. + (tick >= delays).float())
            torch.testing.assert_close(term._torques, expected, atol=1e-5, rtol=0)
        # Real training managers/observations still run with random per-episode delays.
        env.reset(seed=42)
        with torch.inference_mode():
            for _ in range(32):
                obs, reward, _, _, _ = env.step(torch.zeros_like(action))
                assert obs['actor'].shape == (4, 39) and obs['critic'].shape == (4, 82)
                assert all(bool(torch.isfinite(obs[k]).all()) for k in ('actor', 'critic'))
                assert bool(torch.isfinite(reward).all())
        result.update(training_action_delay_steps=[1, 2], training_action_delay_ms=[2, 4],
                      training_sampling='per episode, independent leg/wheel groups; equivalent to torch.randint(1, 3)',
                      training_nominal_offsets_rad=offset.cpu().tolist(), nominal_offset_pd_observation_consistent=True,
                      nominal_offset_fixed_across_resets=True, playback_nominal_offset_zero=True,
                      training_sampled_group_pairs=sampled.cpu().tolist(), training_first_use_and_hold=True,
                      training_partial_reset_sampling=True, training_finite_policy_steps=32)
    finally:
        env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'training_sampled_group_pairs'}, indent=2))


def check_policy_diag():
    """Offline 2701 framing/history/action diagnostic checks; no device or simulation.

This is a protocol check, not the project's training/replay/sim2sim validation.
Optionally --checkpoint loads the approved complete real policy on CPU and
checks float32 inference; importing the protocol alone needs no torch/Gym.
"""
    import copy
    import importlib.util
    import struct

    ROOT = Path(__file__).resolve().parents[3]
    SPEC = importlib.util.spec_from_file_location("host_policy_diag", ROOT / "sim2sim/host_policy_diag.py")
    D = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(D)


    def header(session=19, reset=1):
        h = dict.fromkeys(D.HEADER_NAMES, 0)
        h.update(layout=2701, session=session, sample_seq=D.NO_SEQ,
                 applied_action_source_seq=D.NO_SEQ, state=D.RUNNING,
                 online_mask=63, period_ms=10, reset_count=reset)
        return h


    def fixture(count=110, session=19, reset=1, drop=None):
        records = [{"event": "start", "header": header(session, reset)}]
        previous_action = [0.0] * 6
        history = None
        for seq in range(count):
            obs = list(struct.unpack("<25f", struct.pack("<25f", *([seq / 100.0] * 19 + previous_action))))
            history = obs * 5 if history is None else history[25:] + obs
            h = header(session, reset)
            h.update(sample_seq=seq, sample_ms=(D.NO_SEQ - 49 + seq * 10) & D.NO_SEQ,
                     accepted_actions=seq)
            h["tx_ms"] = (h["sample_ms"] + 1) & D.NO_SEQ
            if seq:
                h.update(applied_action_source_seq=seq - 1,
                         applied_action_rx_ms=(h["sample_ms"] - 8) & D.NO_SEQ,
                         applied_action_latency_ms=2)
            raw = list(struct.unpack("<6f", struct.pack("<6f", seq / 7, -seq / 9, 101, -101, 0.1, -0.0)))
            action = [max(-100.0, min(100.0, x)) for x in raw]
            records.append({"event": "sample", "outer_seq": seq, "header": h, "obs": obs,
                            "history": history, "raw_actor": raw, "published_action": action,
                            "latent": [0.2, 0.3, 0.4], "action_dropped": seq == drop})
            previous_action = action
            if seq == drop:
                fault = dict(h, state=D.FAULT, fault=2)
                records.append({"event": "fault", "header": fault})
                break
        stopped = header(session, reset)
        stopped.update(state=D.OFF, accepted_actions=seq if drop is not None else seq + 1)
        records.append({"event": "stop", "header": stopped})
        records.append({"event": "final_legacy", "status": {"flags": 0, "enabled": 0, "target": [0.] * 6}})
        return records


    def expect_bad(records, label):
        report = D.verify_records(records)
        assert report["result"] == "fail", label + " was incorrectly accepted"


    def main():
        parser = argparse.ArgumentParser(description=check_policy_diag.__doc__)
        parser.add_argument("--checkpoint", type=Path)
        args = parser.parse_args()
        passed = []
        before = header(reset=8)
        for seq in (D.NO_SEQ, 0):
            first = header(reset=9)
            first["sample_seq"] = seq
            D.require_fresh_start(first, before)
        for key, value in (("sample_seq", 1), ("accepted_actions", 1),
                           ("applied_action_source_seq", 0), ("reset_count", 8)):
            bad = header(reset=9)
            bad[key] = value
            try:
                D.require_fresh_start(bad, before)
            except RuntimeError:
                pass
            else:
                raise AssertionError("START incorrectly accepted stale " + key)
        passed.append("START accepts prepared sample zero, rejects stale action/session state")
        valid = fixture()
        assert D.verify_records(valid)["result"] == "pass"
        passed.append("110-frame FIFO/action/float32 clipping and uint32 clock wrap")
        for field, index, label in (("history", 0, "bad_history"), ("obs", 19, "wrong_previous_action")):
            bad = copy.deepcopy(valid)
            bad[6][field][index] += 0.25
            expect_bad(bad, label)
            passed.append(label)
        mutations = (("sample_seq", 77, "wrong_sequence"), ("sample_ms", 500, "bad_cadence"),
                     ("dm_enabled_mask", 1, "enabled_motor"), ("applied_action_latency_ms", 10, "late_action"),
                     ("session", 20, "wrong_session"))
        for key, value, label in mutations:
            bad = copy.deepcopy(valid)
            bad[6]["header"][key] = value
            expect_bad(bad, label)
            passed.append(label)
        bad = copy.deepcopy(valid)
        bad[1]["obs"][19] = 1.0
        expect_bad(bad, "uncleared_initial_action")
        bad = copy.deepcopy(valid)
        bad[6]["published_action"][2] = 0.0
        expect_bad(bad, "incorrect_clipping")
        bad = copy.deepcopy(valid)
        bad[6]["raw_actor"][0] = float("nan")
        expect_bad(bad, "nonfinite_actor")
        expect_bad(fixture(count=99), "too_short")
        passed.extend(["uncleared_initial_action", "incorrect_clipping", "nonfinite_actor", "minimum_100_frames"])
        dropped = fixture(count=110, drop=100)
        assert D.verify_records(dropped, 100)["result"] == "success(expected_fault)"
        assert D.verify_records(dropped, 99)["result"] == "fail"
        assert D.verify_records(dropped)["result"] == "fail"
        wrong_fault = copy.deepcopy(dropped)
        wrong_fault[-3]["header"]["fault"] = 6
        assert D.verify_records(wrong_fault, 100)["result"] == "fail"
        restarted = fixture(session=20, reset=2)
        # Independently recompute the restarted epoch's zero action and fill history.
        assert D.verify_records(restarted)["result"] == "pass"
        assert D.verify_records(valid + restarted)["result"] == "pass"
        assert D.verify_records(dropped + restarted, 100)["result"] == "success(expected_fault)"
        assert D.verify_records(valid + fixture())["result"] == "fail"
        bad_restart = copy.deepcopy(restarted)
        bad_restart[1]["history"] = valid[-3]["history"]
        expect_bad(bad_restart, "stale_history_after_restart")
        passed.extend(["expected_DEADLINE_fault", "wrong_fault_rejected", "new_session_restart_zero_fill", "session_reuse_rejected"])
        bad = copy.deepcopy(valid)
        bad[-2]["header"]["accepted_actions"] -= 1
        expect_bad(bad, "unacknowledged_final_action")
        expect_bad(valid + [{"event": "unprocessed_sample"}], "unprocessed_sample_at_stop")
        passed.extend(["unacknowledged_final_action", "unprocessed_sample_at_stop", "fault_then_restart_initialization"])
        sample = valid[1]
        payload = D.HEADER.pack(*(sample["header"][n] for n in D.HEADER_NAMES)) + D.FLOATS.pack(*(sample["obs"] + sample["history"]))
        wire = D.encode(D.DIAG_SAMPLE, 0, payload)
        assert len(payload) == 664 and len(wire) == 678 and D.ACTION.size == 32
        # Ground truth CRC excludes magic; legacy STATUS framing is shared.
        assert wire[:2] == b"\xa5\x5a" and struct.unpack("<I", wire[-4:])[0] == D.zlib.crc32(wire[2:-4])
        for split in range(len(wire) + 1):
            decoder = D.Decoder()
            frames = decoder.feed(wire[:split]) + decoder.feed(wire[split:])
            assert frames == [(D.DIAG_SAMPLE, 0, payload)], split
        decoder = D.Decoder()
        frames = []
        for byte in wire + wire:
            frames += decoder.feed(bytes([byte]))
        assert len(frames) == 2 and not decoder.buffer
        corrupt = bytearray(wire)
        corrupt[100] ^= 1
        decoder = D.Decoder()
        frames = decoder.feed(b"garbage\xa5" + bytes(corrupt) + wire + wire)
        assert len(frames) == 2 and decoder.crc_errors == 1
        decoder = D.Decoder()
        assert decoder.feed(b"\xa5\x5a" + D.WIRE_HEADER.pack(1, 0x90, 769, 0) + wire) == [(D.DIAG_SAMPLE, 0, payload)]
        assert decoder.header_errors == 1
        parsed = D.unpack_sample(0, payload)
        assert parsed["obs"] == sample["obs"] and parsed["history"] == sample["history"]
        passed.extend(["664-byte_payload_32-byte_action", "CRC_excludes_magic", "every_split_boundary", "bytewise_concatenated_frames", "bad_CRC_recovery", "oversize_header_recovery"])
        if args.checkpoint:
            assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == D.EXPECTED_SHA256
            infer = D.load_inference(args.checkpoint)
            raw, action, latent, start, end = infer(sample["obs"], sample["history"])
            assert D.finite(raw, 6) and D.finite(action, 6) and D.finite(latent, 3) and end >= start
            assert D.bits(action) == D.bits([max(-100., min(100., x)) for x in raw])
            passed.append("approved_real_model_encoder_actor_CPU_single_thread")
        print(json.dumps({"result": "pass", "checks": passed, "count": len(passed),
                          "scope": "offline protocol/inference checks; no serial, hardware or simulation"}, indent=2))
        return 0

    sys.exit(main())
