"""Check the 2027 registered GPU environment with 20 environments and no learning."""
import argparse
import importlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from ct_mjlab.envs import WHEELLEG_TASKS, task_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=WHEELLEG_TASKS, default=WHEELLEG_TASKS[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--viewer", choices=("none", "viser"), default="none")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--low-randomization", action="store_true")
    args = parser.parse_args()
    if args.steps < 200:
        raise ValueError("Use at least 200 policy steps for this finite-state precheck")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    runner_module = importlib.import_module("ct_mjlab.envs.2027_wheelleg.runner")
    cfg, ppo = task_registry.get_cfgs(args.task)
    config_module = importlib.import_module("ct_mjlab.envs.2027_wheelleg.config")
    if args.low_randomization:
        config_module.apply_low_randomization(cfg)
    config_record = config_module.config_record
    report = dict(task=args.task, robot=runner_module.robot_record(args.task), num_envs=20,
                  passed=False, physics_steps=0, optimizer_updates=0, configuration=config_record(cfg),
                  scope="geometry, finite GPU dynamics, interface and checkpoint save/load; behavior acceptance pending")
    env = None
    server = None
    started = time.monotonic()
    try:
        env, _ = task_registry.make_env(args.task, env_cfg=cfg, train_cfg=ppo,
                                        num_envs=20, device="cuda:0", seed=ppo.seed)
        obs, critic, history = env.reset()
        assert (obs.shape, critic.shape, history.shape) == ((20, 25), (20, 141), (20, 125))
        model = env.env.sim.mj_model
        assert model.neq == 6
        mass = float(model.body_mass[env.robot.indexing.body_ids.cpu().numpy()].sum())
        asset_model = mujoco.MjModel.from_xml_path(str(runner_module.MODELS[args.task]))
        assert env.task_name == args.task == ppo.experiment_name
        assert env.wheel_physics_profile["model_sha256"] == report["robot"]["model_sha256"]
        assert abs(mass - float(asset_model.body_mass.sum())) < 1e-9, mass
        spring_ids = [model.actuator("robot/" + name + "_gas_spring_motor").id for name in ("left", "right")]
        pd_action = env.action
        if args.low_randomization:
            domain = cfg.domain_rand
            actual = env.env._fudan_parameters
            base_id = model.body("robot/base_link").id
            default_mass = env.env.sim.get_default_field("body_mass")[base_id]
            samples = {
                "kp_scale": (pd_action.kp_scale, domain.kp_range),
                "kd_scale": (pd_action.kd_scale, domain.kd_range),
                "motor_strength": (pd_action.motor_strength, domain.motor_strength_range),
                "nominal_offset": (pd_action.nominal_offset, domain.nominal_offset_range),
                "added_base_mass": (actual["base_mass"] - default_mass, domain.added_mass_range),
                "com": (actual["com"], domain.com_range),
                "friction": (actual["friction"], domain.ground_friction_range),
                "restitution": (actual["restitution"], domain.restitution_range),
            }
            observed = {name: [float(value.min()), float(value.max())] for name, (value, _) in samples.items()}
            for name, (_, (minimum, maximum)) in samples.items():
                assert observed[name][0] >= minimum - 2e-6 and observed[name][1] <= maximum + 2e-6, name
            # Delay durations stay fixed when the physics time step changes.
            dt_ms = cfg.sim.dt * 1000
            assert (pd_action.disturbances.action_steps == round(10 / dt_ms)).all()
            assert (pd_action.disturbances.sensor_steps == round(2 / dt_ms)).all()
            report["training_randomization_observed"] = dict(ranges=observed, action_delay_ms=10., sensor_delay_ms=2.)
        original_apply = pd_action.apply_actions
        spring_min, spring_max, spring_calls = float("inf"), 0., 0
        left_dofs = pd_action.left_hip_resistance.dof_addresses
        other_dofs = [i for i in range(model.nv) if i not in left_dofs]
        resistance_peak, resistance_power_max = 0., 0.
        direction_counts = torch.zeros((2, 2), device=env.device, dtype=torch.int64)

        def checked_apply():
            nonlocal spring_min, spring_max, spring_calls, resistance_peak, resistance_power_max
            data = env.env.sim.data
            knee = data.qpos[:, pd_action.spring_lookup.knee_addresses]
            lookup = pd_action.spring_lookup
            resistance = pd_action.left_hip_resistance
            _, arm, _ = lookup.geometry(knee)
            rate = arm * lookup.sign * data.qvel[:, pd_action.knee_dofs]
            prior_direction = torch.stack((resistance.extending, pd_action.right_spring_extending), dim=1)
            expected_direction = (rate > resistance.deadband) | (
                (rate >= -resistance.deadband) & prior_direction)
            expected = lookup.force(knee, expected_direction)
            other_force = data.qfrc_applied[:, other_dofs].clone()
            original_apply()
            actual = data.ctrl[:, spring_ids]
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.stack((resistance.extending, pd_action.right_spring_extending), dim=1),
                                       expected_direction)
            torch.testing.assert_close(actual[~expected_direction], lookup.force(knee)[~expected_direction], rtol=0., atol=0.)
            direction_counts[:, 0] += (~expected_direction).sum(0)
            direction_counts[:, 1] += expected_direction.sum(0)
            assert torch.isfinite(actual).all() and (actual >= 0).all() and (actual < 2000.).all()
            torch.testing.assert_close(data.qfrc_applied[:, other_dofs], other_force, atol=0., rtol=0.)
            torque = data.qfrc_applied[:, left_dofs]
            power = (torque * data.qvel[:, left_dofs]).sum(1)
            assert torch.isfinite(torque).all() and power.max() <= 1e-6
            resistance_peak = max(resistance_peak, float(torque.abs().max()))
            resistance_power_max = max(resistance_power_max, float(power.max()))
            spring_min = min(spring_min, float(actual.min()))
            spring_max = max(spring_max, float(actual.max()))
            spring_calls += 1

        pd_action.apply_actions = checked_apply
        left = [model.site(f"robot/{side}_{name}").id for side in ("left", "right")
                for name in ("rear_pin1", "rear_pin2", "spring_tip")]
        right = [model.site(f"robot/{side}_{name}").id for side in ("left", "right")
                 for name in ("front_pin1", "front_pin2", "gas_spring_lower")]
        if args.viewer == "viser":
            import viser
            from mjlab.viewer.viser.scene import MjlabViserScene
            server = viser.ViserServer(host="127.0.0.1", port=args.port, label=args.task)
            scene = MjlabViserScene(server, model, 20, sim_model=env.env.sim.model,
                                   expanded_fields=env.env.sim.expanded_fields)
            scene.show_only_selected = False
            scene.create_scene_gui(camera_distance=6., show_debug_viz_control=False)
            print(f"20-environment GPU precheck http://127.0.0.1:{server.get_port()}", flush=True)
        peak_gap = 0.
        completed = 0
        for step in range(args.steps):
            tick = time.monotonic()
            actions = torch.zeros(20, 6, device=env.device)
            obs, critic, reward, done, info, history = env.step(actions)
            for value in (obs, critic, reward, history, env.env.sim.data.qpos, env.env.sim.data.qvel):
                assert torch.isfinite(value).all()
            gap = (env.env.sim.data.site_xpos[:, left] - env.env.sim.data.site_xpos[:, right]).norm(dim=-1)
            peak_gap = max(peak_gap, float(gap.max()))
            completed += int(done.sum())
            report["physics_steps"] += cfg.control.decimation
            if server is not None:
                scene.update(env.env.sim.data)
                time.sleep(max(0., env.dt - (time.monotonic() - tick)))
        runner, _ = task_registry.make_alg_runner(env, args.task, train_cfg=ppo,
                                                log_dir=args.output / "checkpoint", device="cuda:0")
        saved = runner.save("random_check.pt")
        saved_data = torch.load(saved, map_location="cpu", weights_only=False)
        assert saved_data["task"] == args.task and saved_data["robot"] == runner_module.robot_record(args.task)
        assert saved_data["contract"] == runner_module.CONTRACTS[args.task]
        # Zero-update fixtures can restore network tensors, while the normal
        # resume entry correctly requires a completed training iteration.
        from ct_mjlab.fudan_ppo_walk.contract import make_network
        restored_policy = make_network(ppo).to(env.device)
        restored_policy.load_state_dict(saved_data["model_state_dict"], strict=True)
        for name, value in runner.policy.state_dict().items():
            torch.testing.assert_close(restored_policy.state_dict()[name], value, rtol=0, atol=0)
        try:
            runner.load(saved)
        except ValueError as error:
            assert "update counters" in str(error)
        else:
            raise AssertionError("An untrained checkpoint must not be accepted as a trained resume")
        assert runner.primary_updates == runner.encoder_updates == 0
        with torch.inference_mode():
            action, velocity = runner.policy.act_inference(obs, history)
        assert action.shape == (20, 6) and velocity.shape == (20, 3)
        assert torch.isfinite(action).all() and torch.isfinite(velocity).all()
        runner.writer.close()
        assert resistance_peak > 0.
        assert (direction_counts > 0).all(), direction_counts
        report.update(passed=True, episode_completions=completed, max_pin_gap_m=peak_gap,
                      spring_slider_force_range_N=[spring_min, spring_max],
                      spring_substep_calls=spring_calls,
                      retract_extension_env_substeps_per_side=direction_counts.tolist(),
                      retract_spring_matches_original=True,
                      left_hip_resistance_peak_Nm=resistance_peak,
                      left_hip_resistance_max_positive_power_W=resistance_power_max,
                      non_left_generalized_force_unchanged=True,
                      body_mass_kg=mass, checkpoint_tensor_roundtrip=True, zero_update_resume_rejected=True, normal_entry_point=True)
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        report["wall_s"] = time.monotonic() - started
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if server is not None:
            server.stop()
        if env is not None:
            env.close()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
