# 脚本命令对照表

在仓库根目录运行。表内省略解释器前缀和后续参数。旧列给出原先的模块路径，新列是统一入口。已合并的命令使用新列，独立脚本仍支持原路径。旧报告中的命令按这里换算。

[用法及环境](README.md)

| 任务 | 统一入口命令数 | 已合并 |
|---|---:|---:|
| [fudan_ppo_down](#fudan_ppo_down) | 3 | 0 |
| [fudan_ppo_jump](#fudan_ppo_jump) | 38 | 13 |
| [fudan_ppo_step](#fudan_ppo_step) | 50 | 18 |
| [fudan_ppo_up](#fudan_ppo_up) | 6 | 0 |
| [fudan_ppo_walk](#fudan_ppo_walk) | 160 | 60 |
| [fudan_reference_step](#fudan_reference_step) | 7 | 0 |
| [imitation](#imitation) | 99 | 72 |
| [isaac](#isaac) | 25 | 10 |
| [jetson_rl](#jetson_rl) | 5 | 4 |
| [maintenance](#maintenance) | 8 | 0 |
| [motion](#motion) | 3 | 0 |
| [real2sim](#real2sim) | 242 | 126 |
| [root](#root) | 10 | 0 |
| [shared](#shared) | 1 | 0 |
| [supermimic](#supermimic) | 50 | 16 |
| [urdf](#urdf) | 5 | 5 |
| [wheelleg_2027](#wheelleg_2027) | 39 | 12 |

## fudan_ppo_down

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.fudan_ppo_down.check` | `-m scripts.agent fudan_ppo_down check` | [独立 · check.py](fudan_ppo_down/check.py) |
| `scripts.agent.fudan_ppo_down.measure_arena_lip_drop` | `-m scripts.agent fudan_ppo_down measure_arena_lip_drop` | [独立 · measure_arena_lip_drop.py](fudan_ppo_down/measure_arena_lip_drop.py) |
| `scripts.agent.fudan_ppo_down.probe_baselines` | `-m scripts.agent fudan_ppo_down probe_baselines` | [独立 · probe_baselines.py](fudan_ppo_down/probe_baselines.py) |

## fudan_ppo_jump

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.fudan_ppo_jump.align_video_tuck` | `-m scripts.agent fudan_ppo_jump align_video_tuck` | [已合并 · flight_analysis.py](fudan_ppo_jump/flight_analysis.py) |
| `scripts.agent.fudan_ppo_jump.analyze_real022` | `-m scripts.agent fudan_ppo_jump analyze_real022` | [独立 · analyze_real022.py](fudan_ppo_jump/analyze_real022.py) |
| `scripts.agent.fudan_ppo_jump.analyze_real_landing_power` | `-m scripts.agent fudan_ppo_jump analyze_real_landing_power` | [独立 · analyze_real_landing_power.py](fudan_ppo_jump/analyze_real_landing_power.py) |
| `scripts.agent.fudan_ppo_jump.attribute_contacts` | `-m scripts.agent fudan_ppo_jump attribute_contacts` | [独立 · attribute_contacts.py](fudan_ppo_jump/attribute_contacts.py) |
| `scripts.agent.fudan_ppo_jump.attribute_handoff80` | `-m scripts.agent fudan_ppo_jump attribute_handoff80` | [独立 · attribute_handoff80.py](fudan_ppo_jump/attribute_handoff80.py) |
| `scripts.agent.fudan_ppo_jump.attribute_jetson_jump10` | `-m scripts.agent fudan_ppo_jump attribute_jetson_jump10` | [独立 · attribute_jetson_jump10.py](fudan_ppo_jump/attribute_jetson_jump10.py) |
| `scripts.agent.fudan_ppo_jump.attribute_right_target` | `-m scripts.agent fudan_ppo_jump attribute_right_target` | [独立 · attribute_right_target.py](fudan_ppo_jump/attribute_right_target.py) |
| `scripts.agent.fudan_ppo_jump.audit_jetson_jump10` | `-m scripts.agent fudan_ppo_jump audit_jetson_jump10` | [独立 · audit_jetson_jump10.py](fudan_ppo_jump/audit_jetson_jump10.py) |
| `scripts.agent.fudan_ppo_jump.check` | `-m scripts.agent fudan_ppo_jump check` | [独立 · check.py](fudan_ppo_jump/check.py) |
| `scripts.agent.fudan_ppo_jump.check_clean_contact` | `-m scripts.agent fudan_ppo_jump check_clean_contact` | [独立 · check_clean_contact.py](fudan_ppo_jump/check_clean_contact.py) |
| `scripts.agent.fudan_ppo_jump.check_replay` | `-m scripts.agent fudan_ppo_jump check_replay` | [独立 · check_replay.py](fudan_ppo_jump/check_replay.py) |
| `scripts.agent.fudan_ppo_jump.compare_command_height` | `-m scripts.agent fudan_ppo_jump compare_command_height` | [已合并 · landing_analysis.py](fudan_ppo_jump/landing_analysis.py) |
| `scripts.agent.fudan_ppo_jump.compare_landing_lead` | `-m scripts.agent fudan_ppo_jump compare_landing_lead` | [独立 · compare_landing_lead.py](fudan_ppo_jump/compare_landing_lead.py) |
| `scripts.agent.fudan_ppo_jump.decode_real_jump_bin` | `-m scripts.agent fudan_ppo_jump decode_real_jump_bin` | [独立 · decode_real_jump_bin.py](fudan_ppo_jump/decode_real_jump_bin.py) |
| `scripts.agent.fudan_ppo_jump.diagnose_real022_timing` | `-m scripts.agent fudan_ppo_jump diagnose_real022_timing` | [已合并 · sensor_analysis.py](fudan_ppo_jump/sensor_analysis.py) |
| `scripts.agent.fudan_ppo_jump.estimate_imu_height` | `-m scripts.agent fudan_ppo_jump estimate_imu_height` | [已合并 · sensor_analysis.py](fudan_ppo_jump/sensor_analysis.py) |
| `scripts.agent.fudan_ppo_jump.evaluate` | `-m scripts.agent fudan_ppo_jump evaluate` | [独立 · evaluate.py](fudan_ppo_jump/evaluate.py) |
| `scripts.agent.fudan_ppo_jump.measure_flat` | `-m scripts.agent fudan_ppo_jump measure_flat` | [独立 · measure_flat.py](fudan_ppo_jump/measure_flat.py) |
| `scripts.agent.fudan_ppo_jump.play_live` | `-m scripts.agent fudan_ppo_jump play_live` | [独立 · play_live.py](fudan_ppo_jump/play_live.py) |
| `scripts.agent.fudan_ppo_jump.probe_airborne_wheel_inertia` | `-m scripts.agent fudan_ppo_jump probe_airborne_wheel_inertia` | [已合并 · flight_analysis.py](fudan_ppo_jump/flight_analysis.py) |
| `scripts.agent.fudan_ppo_jump.probe_landing_handoff` | `-m scripts.agent fudan_ppo_jump probe_landing_handoff` | [已合并 · landing_analysis.py](fudan_ppo_jump/landing_analysis.py) |
| `scripts.agent.fudan_ppo_jump.probe_landing_leg_swing` | `-m scripts.agent fudan_ppo_jump probe_landing_leg_swing` | [独立 · probe_landing_leg_swing.py](fudan_ppo_jump/probe_landing_leg_swing.py) |
| `scripts.agent.fudan_ppo_jump.probe_leg_drive` | `-m scripts.agent fudan_ppo_jump probe_leg_drive` | [已合并 · flight_analysis.py](fudan_ppo_jump/flight_analysis.py) |
| `scripts.agent.fudan_ppo_jump.probe_support_gap` | `-m scripts.agent fudan_ppo_jump probe_support_gap` | [独立 · probe_support_gap.py](fudan_ppo_jump/probe_support_gap.py) |
| `scripts.agent.fudan_ppo_jump.probe_takeoff_work` | `-m scripts.agent fudan_ppo_jump probe_takeoff_work` | [独立 · probe_takeoff_work.py](fudan_ppo_jump/probe_takeoff_work.py) |
| `scripts.agent.fudan_ppo_jump.probe_touchdown_delay` | `-m scripts.agent fudan_ppo_jump probe_touchdown_delay` | [已合并 · landing_analysis.py](fudan_ppo_jump/landing_analysis.py) |
| `scripts.agent.fudan_ppo_jump.render_real_log` | `-m scripts.agent fudan_ppo_jump render_real_log` | [独立 · render_real_log.py](fudan_ppo_jump/render_real_log.py) |
| `scripts.agent.fudan_ppo_jump.replay_jetson_jump10_gpu` | `-m scripts.agent fudan_ppo_jump replay_jetson_jump10_gpu` | [独立 · replay_jetson_jump10_gpu.py](fudan_ppo_jump/replay_jetson_jump10_gpu.py) |
| `scripts.agent.fudan_ppo_jump.replay_viewer` | `-m scripts.agent fudan_ppo_jump replay_viewer` | [独立 · replay_viewer.py](fudan_ppo_jump/replay_viewer.py) |
| `scripts.agent.fudan_ppo_jump.report_flight_wheel` | `-m scripts.agent fudan_ppo_jump report_flight_wheel` | [已合并 · flight_analysis.py](fudan_ppo_jump/flight_analysis.py) |
| `scripts.agent.fudan_ppo_jump.report_full_jump` | `-m scripts.agent fudan_ppo_jump report_full_jump` | [独立 · report_full_jump.py](fudan_ppo_jump/report_full_jump.py) |
| `scripts.agent.fudan_ppo_jump.report_full_swing` | `-m scripts.agent fudan_ppo_jump report_full_swing` | [已合并 · flight_analysis.py](fudan_ppo_jump/flight_analysis.py) |
| `scripts.agent.fudan_ppo_jump.report_landing_attitude` | `-m scripts.agent fudan_ppo_jump report_landing_attitude` | [独立 · report_landing_attitude.py](fudan_ppo_jump/report_landing_attitude.py) |
| `scripts.agent.fudan_ppo_jump.report_landing_first60` | `-m scripts.agent fudan_ppo_jump report_landing_first60` | [已合并 · landing_analysis.py](fudan_ppo_jump/landing_analysis.py) |
| `scripts.agent.fudan_ppo_jump.report_landing_lead` | `-m scripts.agent fudan_ppo_jump report_landing_lead` | [已合并 · landing_analysis.py](fudan_ppo_jump/landing_analysis.py) |
| `scripts.agent.fudan_ppo_jump.report_takeoff_work` | `-m scripts.agent fudan_ppo_jump report_takeoff_work` | [独立 · report_takeoff_work.py](fudan_ppo_jump/report_takeoff_work.py) |
| `scripts.agent.fudan_ppo_jump.report_walk_handoff` | `-m scripts.agent fudan_ppo_jump report_walk_handoff` | [已合并 · landing_analysis.py](fudan_ppo_jump/landing_analysis.py) |
| `scripts.agent.fudan_ppo_jump.reproduce_walk_handoff` | `-m scripts.agent fudan_ppo_jump reproduce_walk_handoff` | [独立 · reproduce_walk_handoff.py](fudan_ppo_jump/reproduce_walk_handoff.py) |

## fudan_ppo_step

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.fudan_ppo_step.analyze_500_failure` | `-m scripts.agent fudan_ppo_step analyze_500_failure` | [独立 · analyze_500_failure.py](fudan_ppo_step/analyze_500_failure.py) |
| `scripts.agent.fudan_ppo_step.benchmark` | `-m scripts.agent fudan_ppo_step benchmark` | [独立 · benchmark.py](fudan_ppo_step/benchmark.py) |
| `scripts.agent.fudan_ppo_step.check` | `-m scripts.agent fudan_ppo_step check` | [独立 · check.py](fudan_ppo_step/check.py) |
| `scripts.agent.fudan_ppo_step.check_arena_replay` | `-m scripts.agent fudan_ppo_step check_arena_replay` | [已合并 · native_checks.py](fudan_ppo_step/native_checks.py) |
| `scripts.agent.fudan_ppo_step.check_contact_exploration` | `-m scripts.agent fudan_ppo_step check_contact_exploration` | [独立 · check_contact_exploration.py](fudan_ppo_step/check_contact_exploration.py) |
| `scripts.agent.fudan_ppo_step.check_native_commands` | `-m scripts.agent fudan_ppo_step check_native_commands` | [已合并 · native_checks.py](fudan_ppo_step/native_checks.py) |
| `scripts.agent.fudan_ppo_step.check_native_policy_switch` | `-m scripts.agent fudan_ppo_step check_native_policy_switch` | [已合并 · native_checks.py](fudan_ppo_step/native_checks.py) |
| `scripts.agent.fudan_ppo_step.check_native_steps` | `-m scripts.agent fudan_ppo_step check_native_steps` | [已合并 · native_checks.py](fudan_ppo_step/native_checks.py) |
| `scripts.agent.fudan_ppo_step.check_speed_optimization` | `-m scripts.agent fudan_ppo_step check_speed_optimization` | [独立 · check_speed_optimization.py](fudan_ppo_step/check_speed_optimization.py) |
| `scripts.agent.fudan_ppo_step.check_speed_tensors` | `-m scripts.agent fudan_ppo_step check_speed_tensors` | [独立 · check_speed_tensors.py](fudan_ppo_step/check_speed_tensors.py) |
| `scripts.agent.fudan_ppo_step.completion_shutdown` | `-m scripts.agent fudan_ppo_step completion_shutdown` | [独立 · completion_shutdown.py](fudan_ppo_step/completion_shutdown.py) |
| `scripts.agent.fudan_ppo_step.diagnose_high_stance_noise` | `-m scripts.agent fudan_ppo_step diagnose_high_stance_noise` | [独立 · diagnose_high_stance_noise.py](fudan_ppo_step/diagnose_high_stance_noise.py) |
| `scripts.agent.fudan_ppo_step.diagnose_native_start` | `-m scripts.agent fudan_ppo_step diagnose_native_start` | [已合并 · native_checks.py](fudan_ppo_step/native_checks.py) |
| `scripts.agent.fudan_ppo_step.diagnose_noise_channels` | `-m scripts.agent fudan_ppo_step diagnose_noise_channels` | [独立 · diagnose_noise_channels.py](fudan_ppo_step/diagnose_noise_channels.py) |
| `scripts.agent.fudan_ppo_step.diagnose_rays` | `-m scripts.agent fudan_ppo_step diagnose_rays` | [已合并 · replay_analysis.py](fudan_ppo_step/replay_analysis.py) |
| `scripts.agent.fudan_ppo_step.diagnose_reverse` | `-m scripts.agent fudan_ppo_step diagnose_reverse` | [独立 · diagnose_reverse.py](fudan_ppo_step/diagnose_reverse.py) |
| `scripts.agent.fudan_ppo_step.diagnose_stop_regression` | `-m scripts.agent fudan_ppo_step diagnose_stop_regression` | [独立 · diagnose_stop_regression.py](fudan_ppo_step/diagnose_stop_regression.py) |
| `scripts.agent.fudan_ppo_step.evaluate` | `-m scripts.agent fudan_ppo_step evaluate` | [独立 · evaluate.py](fudan_ppo_step/evaluate.py) |
| `scripts.agent.fudan_ppo_step.evaluate_final3200` | `-m scripts.agent fudan_ppo_step evaluate_final3200` | [独立 · evaluate_final3200.py](fudan_ppo_step/evaluate_final3200.py) |
| `scripts.agent.fudan_ppo_step.evaluate_fixed200_turn_effect` | `-m scripts.agent fudan_ppo_step evaluate_fixed200_turn_effect` | [独立 · evaluate_fixed200_turn_effect.py](fudan_ppo_step/evaluate_fixed200_turn_effect.py) |
| `scripts.agent.fudan_ppo_step.inspect_github_training` | `-m scripts.agent fudan_ppo_step inspect_github_training` | [已合并 · training_audit.py](fudan_ppo_step/training_audit.py) |
| `scripts.agent.fudan_ppo_step.inspect_orientation` | `-m scripts.agent fudan_ppo_step inspect_orientation` | [已合并 · replay_analysis.py](fudan_ppo_step/replay_analysis.py) |
| `scripts.agent.fudan_ppo_step.inspect_traditional_tracks` | `-m scripts.agent fudan_ppo_step inspect_traditional_tracks` | [已合并 · replay_analysis.py](fudan_ppo_step/replay_analysis.py) |
| `scripts.agent.fudan_ppo_step.inspect_training` | `-m scripts.agent fudan_ppo_step inspect_training` | [独立 · inspect_training.py](fudan_ppo_step/inspect_training.py) |
| `scripts.agent.fudan_ppo_step.keyframe_probe` | `-m scripts.agent fudan_ppo_step keyframe_probe` | [独立 · keyframe_probe.py](fudan_ppo_step/keyframe_probe.py) |
| `scripts.agent.fudan_ppo_step.launch_training` | `-m scripts.agent fudan_ppo_step launch_training` | [独立 · launch_training.py](fudan_ppo_step/launch_training.py) |
| `scripts.agent.fudan_ppo_step.local_overhang` | `-m scripts.agent fudan_ppo_step local_overhang` | [独立 · local_overhang.py](fudan_ppo_step/local_overhang.py) |
| `scripts.agent.fudan_ppo_step.measure_arena_step` | `-m scripts.agent fudan_ppo_step measure_arena_step` | [已合并 · native_checks.py](fudan_ppo_step/native_checks.py) |
| `scripts.agent.fudan_ppo_step.prepare_fixed200_turn` | `-m scripts.agent fudan_ppo_step prepare_fixed200_turn` | [独立 · prepare_fixed200_turn.py](fudan_ppo_step/prepare_fixed200_turn.py) |
| `scripts.agent.fudan_ppo_step.prepare_fixed_speed` | `-m scripts.agent fudan_ppo_step prepare_fixed_speed` | [独立 · prepare_fixed_speed.py](fudan_ppo_step/prepare_fixed_speed.py) |
| `scripts.agent.fudan_ppo_step.prepare_restart` | `-m scripts.agent fudan_ppo_step prepare_restart` | [独立 · prepare_restart.py](fudan_ppo_step/prepare_restart.py) |
| `scripts.agent.fudan_ppo_step.prepare_small_yaw` | `-m scripts.agent fudan_ppo_step prepare_small_yaw` | [独立 · prepare_small_yaw.py](fudan_ppo_step/prepare_small_yaw.py) |
| `scripts.agent.fudan_ppo_step.prepare_symmetric_wait` | `-m scripts.agent fudan_ppo_step prepare_symmetric_wait` | [独立 · prepare_symmetric_wait.py](fudan_ppo_step/prepare_symmetric_wait.py) |
| `scripts.agent.fudan_ppo_step.prepare_timed_restart` | `-m scripts.agent fudan_ppo_step prepare_timed_restart` | [独立 · prepare_timed_restart.py](fudan_ppo_step/prepare_timed_restart.py) |
| `scripts.agent.fudan_ppo_step.prepare_turn_friction` | `-m scripts.agent fudan_ppo_step prepare_turn_friction` | [独立 · prepare_turn_friction.py](fudan_ppo_step/prepare_turn_friction.py) |
| `scripts.agent.fudan_ppo_step.profile_speed` | `-m scripts.agent fudan_ppo_step profile_speed` | [已合并 · training_audit.py](fudan_ppo_step/training_audit.py) |
| `scripts.agent.fudan_ppo_step.remote_training` | `-m scripts.agent fudan_ppo_step remote_training` | [独立 · remote_training.py](fudan_ppo_step/remote_training.py) |
| `scripts.agent.fudan_ppo_step.replay_traditional_tracks` | `-m scripts.agent fudan_ppo_step replay_traditional_tracks` | [独立 · replay_traditional_tracks.py](fudan_ppo_step/replay_traditional_tracks.py) |
| `scripts.agent.fudan_ppo_step.report_step_replay` | `-m scripts.agent fudan_ppo_step report_step_replay` | [已合并 · replay_analysis.py](fudan_ppo_step/replay_analysis.py) |
| `scripts.agent.fudan_ppo_step.review_checkpoints` | `-m scripts.agent fudan_ppo_step review_checkpoints` | [已合并 · run_review.py](fudan_ppo_step/run_review.py) |
| `scripts.agent.fudan_ppo_step.review_contact_effect` | `-m scripts.agent fudan_ppo_step review_contact_effect` | [已合并 · run_review.py](fudan_ppo_step/run_review.py) |
| `scripts.agent.fudan_ppo_step.review_fast_effect` | `-m scripts.agent fudan_ppo_step review_fast_effect` | [已合并 · run_review.py](fudan_ppo_step/run_review.py) |
| `scripts.agent.fudan_ppo_step.review_final3200` | `-m scripts.agent fudan_ppo_step review_final3200` | [独立 · review_final3200.py](fudan_ppo_step/review_final3200.py) |
| `scripts.agent.fudan_ppo_step.review_fixed200_turn_effect` | `-m scripts.agent fudan_ppo_step review_fixed200_turn_effect` | [已合并 · run_review.py](fudan_ppo_step/run_review.py) |
| `scripts.agent.fudan_ppo_step.review_fixed_speed` | `-m scripts.agent fudan_ppo_step review_fixed_speed` | [独立 · review_fixed_speed.py](fudan_ppo_step/review_fixed_speed.py) |
| `scripts.agent.fudan_ppo_step.review_restart` | `-m scripts.agent fudan_ppo_step review_restart` | [独立 · review_restart.py](fudan_ppo_step/review_restart.py) |
| `scripts.agent.fudan_ppo_step.review_small_yaw` | `-m scripts.agent fudan_ppo_step review_small_yaw` | [已合并 · run_review.py](fudan_ppo_step/run_review.py) |
| `scripts.agent.fudan_ppo_step.review_speed_optimization` | `-m scripts.agent fudan_ppo_step review_speed_optimization` | [已合并 · training_audit.py](fudan_ppo_step/training_audit.py) |
| `scripts.agent.fudan_ppo_step.verify_completed_backup` | `-m scripts.agent fudan_ppo_step verify_completed_backup` | [独立 · verify_completed_backup.py](fudan_ppo_step/verify_completed_backup.py) |
| `scripts.agent.fudan_ppo_step.walk_regression` | `-m scripts.agent fudan_ppo_step walk_regression` | [独立 · walk_regression.py](fudan_ppo_step/walk_regression.py) |

## fudan_ppo_up

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.fudan_ppo_up.check` | `-m scripts.agent fudan_ppo_up check` | [独立 · check.py](fudan_ppo_up/check.py) |
| `scripts.agent.fudan_ppo_up.evaluate` | `-m scripts.agent fudan_ppo_up evaluate` | [独立 · evaluate.py](fudan_ppo_up/evaluate.py) |
| `scripts.agent.fudan_ppo_up.impact_state` | `-m scripts.agent fudan_ppo_up impact_state` | [独立 · impact_state.py](fudan_ppo_up/impact_state.py) |
| `scripts.agent.fudan_ppo_up.measure_highland_3step` | `-m scripts.agent fudan_ppo_up measure_highland_3step` | [独立 · measure_highland_3step.py](fudan_ppo_up/measure_highland_3step.py) |
| `scripts.agent.fudan_ppo_up.remote_training` | `-m scripts.agent fudan_ppo_up remote_training` | [独立 · remote_training.py](fudan_ppo_up/remote_training.py) |
| `scripts.agent.fudan_ppo_up.render` | `-m scripts.agent fudan_ppo_up render` | [独立 · render.py](fudan_ppo_up/render.py) |

## fudan_ppo_walk

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.fudan_ppo_walk.analyze_critic_scan_failures` | `-m scripts.agent fudan_ppo_walk analyze_critic_scan_failures` | [已合并 · tracking_analysis.py](fudan_ppo_walk/tracking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.analyze_parking_com` | `-m scripts.agent fudan_ppo_walk analyze_parking_com` | [已合并 · parking_analysis.py](fudan_ppo_walk/parking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.attribute_estimator_inputs` | `-m scripts.agent fudan_ppo_walk attribute_estimator_inputs` | [独立 · attribute_estimator_inputs.py](fudan_ppo_walk/attribute_estimator_inputs.py) |
| `scripts.agent.fudan_ppo_walk.audit_fitted_run` | `-m scripts.agent fudan_ppo_walk audit_fitted_run` | [已合并 · run_analysis.py](fudan_ppo_walk/run_analysis.py) |
| `scripts.agent.fudan_ppo_walk.audit_iteration_run` | `-m scripts.agent fudan_ppo_walk audit_iteration_run` | [已合并 · run_analysis.py](fudan_ppo_walk/run_analysis.py) |
| `scripts.agent.fudan_ppo_walk.audit_reference` | `-m scripts.agent fudan_ppo_walk audit_reference` | [独立 · audit_reference.py](fudan_ppo_walk/audit_reference.py) |
| `scripts.agent.fudan_ppo_walk.audit_reference_geometry` | `-m scripts.agent fudan_ppo_walk audit_reference_geometry` | [独立 · audit_reference_geometry.py](fudan_ppo_walk/audit_reference_geometry.py) |
| `scripts.agent.fudan_ppo_walk.audit_resume_run` | `-m scripts.agent fudan_ppo_walk audit_resume_run` | [独立 · audit_resume_run.py](fudan_ppo_walk/audit_resume_run.py) |
| `scripts.agent.fudan_ppo_walk.benchmark_envs` | `-m scripts.agent fudan_ppo_walk benchmark_envs` | [独立 · benchmark_envs.py](fudan_ppo_walk/benchmark_envs.py) |
| `scripts.agent.fudan_ppo_walk.check` | `-m scripts.agent fudan_ppo_walk check` | [独立 · check.py](fudan_ppo_walk/check.py) |
| `scripts.agent.fudan_ppo_walk.check_algorithm_alignment` | `-m scripts.agent fudan_ppo_walk check_algorithm_alignment` | [独立 · check_algorithm_alignment.py](fudan_ppo_walk/check_algorithm_alignment.py) |
| `scripts.agent.fudan_ppo_walk.check_antishake_10hz` | `-m scripts.agent fudan_ppo_walk check_antishake_10hz` | [已合并 · reward_checks.py](fudan_ppo_walk/reward_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_coarse` | `-m scripts.agent fudan_ppo_walk check_arena_coarse` | [独立 · check_arena_coarse.py](fudan_ppo_walk/check_arena_coarse.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_flat_collision` | `-m scripts.agent fudan_ppo_walk check_arena_flat_collision` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_floor` | `-m scripts.agent fudan_ppo_walk check_arena_floor` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_floor_crossing` | `-m scripts.agent fudan_ppo_walk check_arena_floor_crossing` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_four_policies` | `-m scripts.agent fudan_ppo_walk check_arena_four_policies` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_native_interface` | `-m scripts.agent fudan_ppo_walk check_arena_native_interface` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_performance` | `-m scripts.agent fudan_ppo_walk check_arena_performance` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_perimeter` | `-m scripts.agent fudan_ppo_walk check_arena_perimeter` | [独立 · check_arena_perimeter.py](fudan_ppo_walk/check_arena_perimeter.py) |
| `scripts.agent.fudan_ppo_walk.check_arena_power_rune` | `-m scripts.agent fudan_ppo_walk check_arena_power_rune` | [独立 · check_arena_power_rune.py](fudan_ppo_walk/check_arena_power_rune.py) |
| `scripts.agent.fudan_ppo_walk.check_diagnostic_video` | `-m scripts.agent fudan_ppo_walk check_diagnostic_video` | [已合并 · video_checks.py](fudan_ppo_walk/video_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_disturbances` | `-m scripts.agent fudan_ppo_walk check_disturbances` | [独立 · check_disturbances.py](fudan_ppo_walk/check_disturbances.py) |
| `scripts.agent.fudan_ppo_walk.check_episode_wrench` | `-m scripts.agent fudan_ppo_walk check_episode_wrench` | [独立 · check_episode_wrench.py](fudan_ppo_walk/check_episode_wrench.py) |
| `scripts.agent.fudan_ppo_walk.check_fall_termination` | `-m scripts.agent fudan_ppo_walk check_fall_termination` | [已合并 · reward_checks.py](fudan_ppo_walk/reward_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_fitted_load_runtime` | `-m scripts.agent fudan_ppo_walk check_fitted_load_runtime` | [已合并 · plant_checks.py](fudan_ppo_walk/plant_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_gpu_validation` | `-m scripts.agent fudan_ppo_walk check_gpu_validation` | [独立 · check_gpu_validation.py](fudan_ppo_walk/check_gpu_validation.py) |
| `scripts.agent.fudan_ppo_walk.check_gpu_videos` | `-m scripts.agent fudan_ppo_walk check_gpu_videos` | [已合并 · video_checks.py](fudan_ppo_walk/video_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_ground_friction` | `-m scripts.agent fudan_ppo_walk check_ground_friction` | [独立 · check_ground_friction.py](fudan_ppo_walk/check_ground_friction.py) |
| `scripts.agent.fudan_ppo_walk.check_h7_cold_capture` | `-m scripts.agent fudan_ppo_walk check_h7_cold_capture` | [已合并 · startup_checks.py](fudan_ppo_walk/startup_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_h7_export` | `-m scripts.agent fudan_ppo_walk check_h7_export` | [独立 · check_h7_export.py](fudan_ppo_walk/check_h7_export.py) |
| `scripts.agent.fudan_ppo_walk.check_h7_policy_capture` | `-m scripts.agent fudan_ppo_walk check_h7_policy_capture` | [独立 · check_h7_policy_capture.py](fudan_ppo_walk/check_h7_policy_capture.py) |
| `scripts.agent.fudan_ppo_walk.check_height_reward` | `-m scripts.agent fudan_ppo_walk check_height_reward` | [已合并 · reward_checks.py](fudan_ppo_walk/reward_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_high_yaw_commands` | `-m scripts.agent fudan_ppo_walk check_high_yaw_commands` | [已合并 · reward_checks.py](fudan_ppo_walk/reward_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_hip_spring_dr` | `-m scripts.agent fudan_ppo_walk check_hip_spring_dr` | [独立 · check_hip_spring_dr.py](fudan_ppo_walk/check_hip_spring_dr.py) |
| `scripts.agent.fudan_ppo_walk.check_history_migration` | `-m scripts.agent fudan_ppo_walk check_history_migration` | [独立 · check_history_migration.py](fudan_ppo_walk/check_history_migration.py) |
| `scripts.agent.fudan_ppo_walk.check_history_v3` | `-m scripts.agent fudan_ppo_walk check_history_v3` | [独立 · check_history_v3.py](fudan_ppo_walk/check_history_v3.py) |
| `scripts.agent.fudan_ppo_walk.check_initialization` | `-m scripts.agent fudan_ppo_walk check_initialization` | [独立 · check_initialization.py](fudan_ppo_walk/check_initialization.py) |
| `scripts.agent.fudan_ppo_walk.check_isolation` | `-m scripts.agent fudan_ppo_walk check_isolation` | [已合并 · startup_checks.py](fudan_ppo_walk/startup_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_iteration_budget` | `-m scripts.agent fudan_ppo_walk check_iteration_budget` | [独立 · check_iteration_budget.py](fudan_ppo_walk/check_iteration_budget.py) |
| `scripts.agent.fudan_ppo_walk.check_low_height_wheel_dr` | `-m scripts.agent fudan_ppo_walk check_low_height_wheel_dr` | [独立 · check_low_height_wheel_dr.py](fudan_ppo_walk/check_low_height_wheel_dr.py) |
| `scripts.agent.fudan_ppo_walk.check_lqr_handoff` | `-m scripts.agent fudan_ppo_walk check_lqr_handoff` | [已合并 · startup_checks.py](fudan_ppo_walk/startup_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_mechanical_wheels` | `-m scripts.agent fudan_ppo_walk check_mechanical_wheels` | [已合并 · plant_checks.py](fudan_ppo_walk/plant_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_parking_commands` | `-m scripts.agent fudan_ppo_walk check_parking_commands` | [独立 · check_parking_commands.py](fudan_ppo_walk/check_parking_commands.py) |
| `scripts.agent.fudan_ppo_walk.check_parking_fix` | `-m scripts.agent fudan_ppo_walk check_parking_fix` | [独立 · check_parking_fix.py](fudan_ppo_walk/check_parking_fix.py) |
| `scripts.agent.fudan_ppo_walk.check_parking_integral` | `-m scripts.agent fudan_ppo_walk check_parking_integral` | [独立 · check_parking_integral.py](fudan_ppo_walk/check_parking_integral.py) |
| `scripts.agent.fudan_ppo_walk.check_pd_decimation` | `-m scripts.agent fudan_ppo_walk check_pd_decimation` | [独立 · check_pd_decimation.py](fudan_ppo_walk/check_pd_decimation.py) |
| `scripts.agent.fudan_ppo_walk.check_posture_reward` | `-m scripts.agent fudan_ppo_walk check_posture_reward` | [已合并 · reward_checks.py](fudan_ppo_walk/reward_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_preserve_v2` | `-m scripts.agent fudan_ppo_walk check_preserve_v2` | [独立 · check_preserve_v2.py](fudan_ppo_walk/check_preserve_v2.py) |
| `scripts.agent.fudan_ppo_walk.check_randomization_ranges` | `-m scripts.agent fudan_ppo_walk check_randomization_ranges` | [独立 · check_randomization_ranges.py](fudan_ppo_walk/check_randomization_ranges.py) |
| `scripts.agent.fudan_ppo_walk.check_region_terrain` | `-m scripts.agent fudan_ppo_walk check_region_terrain` | [独立 · check_region_terrain.py](fudan_ppo_walk/check_region_terrain.py) |
| `scripts.agent.fudan_ppo_walk.check_regional_native` | `-m scripts.agent fudan_ppo_walk check_regional_native` | [已合并 · arena_checks.py](fudan_ppo_walk/arena_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_reset_geometry` | `-m scripts.agent fudan_ppo_walk check_reset_geometry` | [已合并 · startup_checks.py](fudan_ppo_walk/startup_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_reset_v2` | `-m scripts.agent fudan_ppo_walk check_reset_v2` | [独立 · check_reset_v2.py](fudan_ppo_walk/check_reset_v2.py) |
| `scripts.agent.fudan_ppo_walk.check_resume` | `-m scripts.agent fudan_ppo_walk check_resume` | [独立 · check_resume.py](fudan_ppo_walk/check_resume.py) |
| `scripts.agent.fudan_ppo_walk.check_reward_logging` | `-m scripts.agent fudan_ppo_walk check_reward_logging` | [独立 · check_reward_logging.py](fudan_ppo_walk/check_reward_logging.py) |
| `scripts.agent.fudan_ppo_walk.check_sample_period_scoring` | `-m scripts.agent fudan_ppo_walk check_sample_period_scoring` | [已合并 · replay_comparison.py](fudan_ppo_walk/replay_comparison.py) |
| `scripts.agent.fudan_ppo_walk.check_scoring` | `-m scripts.agent fudan_ppo_walk check_scoring` | [独立 · check_scoring.py](fudan_ppo_walk/check_scoring.py) |
| `scripts.agent.fudan_ppo_walk.check_scoring_v2` | `-m scripts.agent fudan_ppo_walk check_scoring_v2` | [独立 · check_scoring_v2.py](fudan_ppo_walk/check_scoring_v2.py) |
| `scripts.agent.fudan_ppo_walk.check_selected_policy` | `-m scripts.agent fudan_ppo_walk check_selected_policy` | [已合并 · startup_checks.py](fudan_ppo_walk/startup_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_shared_base` | `-m scripts.agent fudan_ppo_walk check_shared_base` | [已合并 · plant_checks.py](fudan_ppo_walk/plant_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_sim2sim_delays` | `-m scripts.agent fudan_ppo_walk check_sim2sim_delays` | [已合并 · plant_checks.py](fudan_ppo_walk/plant_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_slope_contact_allowed` | `-m scripts.agent fudan_ppo_walk check_slope_contact_allowed` | [已合并 · arena_geometry.py](fudan_ppo_walk/arena_geometry.py) |
| `scripts.agent.fudan_ppo_walk.check_speed3` | `-m scripts.agent fudan_ppo_walk check_speed3` | [已合并 · reward_checks.py](fudan_ppo_walk/reward_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_spring_curve` | `-m scripts.agent fudan_ppo_walk check_spring_curve` | [已合并 · plant_checks.py](fudan_ppo_walk/plant_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_structure_alignment` | `-m scripts.agent fudan_ppo_walk check_structure_alignment` | [独立 · check_structure_alignment.py](fudan_ppo_walk/check_structure_alignment.py) |
| `scripts.agent.fudan_ppo_walk.check_structure_suite` | `-m scripts.agent fudan_ppo_walk check_structure_suite` | [独立 · check_structure_suite.py](fudan_ppo_walk/check_structure_suite.py) |
| `scripts.agent.fudan_ppo_walk.check_structure_tools` | `-m scripts.agent fudan_ppo_walk check_structure_tools` | [独立 · check_structure_tools.py](fudan_ppo_walk/check_structure_tools.py) |
| `scripts.agent.fudan_ppo_walk.check_symmetry` | `-m scripts.agent fudan_ppo_walk check_symmetry` | [独立 · check_symmetry.py](fudan_ppo_walk/check_symmetry.py) |
| `scripts.agent.fudan_ppo_walk.check_training_budget` | `-m scripts.agent fudan_ppo_walk check_training_budget` | [独立 · check_training_budget.py](fudan_ppo_walk/check_training_budget.py) |
| `scripts.agent.fudan_ppo_walk.check_videos` | `-m scripts.agent fudan_ppo_walk check_videos` | [已合并 · video_checks.py](fudan_ppo_walk/video_checks.py) |
| `scripts.agent.fudan_ppo_walk.check_wheel_gain` | `-m scripts.agent fudan_ppo_walk check_wheel_gain` | [独立 · check_wheel_gain.py](fudan_ppo_walk/check_wheel_gain.py) |
| `scripts.agent.fudan_ppo_walk.check_wheel_motor_response` | `-m scripts.agent fudan_ppo_walk check_wheel_motor_response` | [独立 · check_wheel_motor_response.py](fudan_ppo_walk/check_wheel_motor_response.py) |
| `scripts.agent.fudan_ppo_walk.check_wheel_response_range` | `-m scripts.agent fudan_ppo_walk check_wheel_response_range` | [已合并 · plant_checks.py](fudan_ppo_walk/plant_checks.py) |
| `scripts.agent.fudan_ppo_walk.compare_native_replay` | `-m scripts.agent fudan_ppo_walk compare_native_replay` | [已合并 · replay_comparison.py](fudan_ppo_walk/replay_comparison.py) |
| `scripts.agent.fudan_ppo_walk.compare_native_video` | `-m scripts.agent fudan_ppo_walk compare_native_video` | [已合并 · replay_comparison.py](fudan_ppo_walk/replay_comparison.py) |
| `scripts.agent.fudan_ppo_walk.compare_parking_reward` | `-m scripts.agent fudan_ppo_walk compare_parking_reward` | [独立 · compare_parking_reward.py](fudan_ppo_walk/compare_parking_reward.py) |
| `scripts.agent.fudan_ppo_walk.compare_parking_runs` | `-m scripts.agent fudan_ppo_walk compare_parking_runs` | [独立 · compare_parking_runs.py](fudan_ppo_walk/compare_parking_runs.py) |
| `scripts.agent.fudan_ppo_walk.compare_replays` | `-m scripts.agent fudan_ppo_walk compare_replays` | [已合并 · replay_comparison.py](fudan_ppo_walk/replay_comparison.py) |
| `scripts.agent.fudan_ppo_walk.compare_scoring_v2` | `-m scripts.agent fudan_ppo_walk compare_scoring_v2` | [已合并 · replay_comparison.py](fudan_ppo_walk/replay_comparison.py) |
| `scripts.agent.fudan_ppo_walk.compare_sim2sim_delays` | `-m scripts.agent fudan_ppo_walk compare_sim2sim_delays` | [独立 · compare_sim2sim_delays.py](fudan_ppo_walk/compare_sim2sim_delays.py) |
| `scripts.agent.fudan_ppo_walk.compare_slope_friction` | `-m scripts.agent fudan_ppo_walk compare_slope_friction` | [独立 · compare_slope_friction.py](fudan_ppo_walk/compare_slope_friction.py) |
| `scripts.agent.fudan_ppo_walk.compare_slow_height_6838` | `-m scripts.agent fudan_ppo_walk compare_slow_height_6838` | [独立 · compare_slow_height_6838.py](fudan_ppo_walk/compare_slow_height_6838.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_body_support` | `-m scripts.agent fudan_ppo_walk diagnose_body_support` | [独立 · diagnose_body_support.py](fudan_ppo_walk/diagnose_body_support.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_engine_divergence` | `-m scripts.agent fudan_ppo_walk diagnose_engine_divergence` | [独立 · diagnose_engine_divergence.py](fudan_ppo_walk/diagnose_engine_divergence.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_estimator` | `-m scripts.agent fudan_ppo_walk diagnose_estimator` | [已合并 · tracking_analysis.py](fudan_ppo_walk/tracking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_gyro_x` | `-m scripts.agent fudan_ppo_walk diagnose_gyro_x` | [独立 · diagnose_gyro_x.py](fudan_ppo_walk/diagnose_gyro_x.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_launch_cause` | `-m scripts.agent fudan_ppo_walk diagnose_launch_cause` | [已合并 · run_analysis.py](fudan_ppo_walk/run_analysis.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_load_failures` | `-m scripts.agent fudan_ppo_walk diagnose_load_failures` | [独立 · diagnose_load_failures.py](fudan_ppo_walk/diagnose_load_failures.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_parking` | `-m scripts.agent fudan_ppo_walk diagnose_parking` | [已合并 · parking_analysis.py](fudan_ppo_walk/parking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_parking_integral` | `-m scripts.agent fudan_ppo_walk diagnose_parking_integral` | [独立 · diagnose_parking_integral.py](fudan_ppo_walk/diagnose_parking_integral.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_parking_posture` | `-m scripts.agent fudan_ppo_walk diagnose_parking_posture` | [独立 · diagnose_parking_posture.py](fudan_ppo_walk/diagnose_parking_posture.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_precheck_launch` | `-m scripts.agent fudan_ppo_walk diagnose_precheck_launch` | [已合并 · run_analysis.py](fudan_ppo_walk/run_analysis.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_randomized_nonfinite` | `-m scripts.agent fudan_ppo_walk diagnose_randomized_nonfinite` | [独立 · diagnose_randomized_nonfinite.py](fudan_ppo_walk/diagnose_randomized_nonfinite.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_reverse_startup` | `-m scripts.agent fudan_ppo_walk diagnose_reverse_startup` | [独立 · diagnose_reverse_startup.py](fudan_ppo_walk/diagnose_reverse_startup.py) |
| `scripts.agent.fudan_ppo_walk.diagnose_ten_degree_parking` | `-m scripts.agent fudan_ppo_walk diagnose_ten_degree_parking` | [独立 · diagnose_ten_degree_parking.py](fudan_ppo_walk/diagnose_ten_degree_parking.py) |
| `scripts.agent.fudan_ppo_walk.evaluate` | `-m scripts.agent fudan_ppo_walk evaluate` | [独立 · evaluate.py](fudan_ppo_walk/evaluate.py) |
| `scripts.agent.fudan_ppo_walk.evaluate_gyrox7500` | `-m scripts.agent fudan_ppo_walk evaluate_gyrox7500` | [独立 · evaluate_gyrox7500.py](fudan_ppo_walk/evaluate_gyrox7500.py) |
| `scripts.agent.fudan_ppo_walk.evaluate_mechanical_scratch3000` | `-m scripts.agent fudan_ppo_walk evaluate_mechanical_scratch3000` | [独立 · evaluate_mechanical_scratch3000.py](fudan_ppo_walk/evaluate_mechanical_scratch3000.py) |
| `scripts.agent.fudan_ppo_walk.evaluate_output_gain` | `-m scripts.agent fudan_ppo_walk evaluate_output_gain` | [独立 · evaluate_output_gain.py](fudan_ppo_walk/evaluate_output_gain.py) |
| `scripts.agent.fudan_ppo_walk.inspect_critic_scan_stage` | `-m scripts.agent fudan_ppo_walk inspect_critic_scan_stage` | [独立 · inspect_critic_scan_stage.py](fudan_ppo_walk/inspect_critic_scan_stage.py) |
| `scripts.agent.fudan_ppo_walk.inspect_high_yaw_stage` | `-m scripts.agent fudan_ppo_walk inspect_high_yaw_stage` | [已合并 · tracking_analysis.py](fudan_ppo_walk/tracking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.inspect_pd200_training` | `-m scripts.agent fudan_ppo_walk inspect_pd200_training` | [独立 · inspect_pd200_training.py](fudan_ppo_walk/inspect_pd200_training.py) |
| `scripts.agent.fudan_ppo_walk.inspect_randomization_4000` | `-m scripts.agent fudan_ppo_walk inspect_randomization_4000` | [独立 · inspect_randomization_4000.py](fudan_ppo_walk/inspect_randomization_4000.py) |
| `scripts.agent.fudan_ppo_walk.inspect_regions_stage` | `-m scripts.agent fudan_ppo_walk inspect_regions_stage` | [独立 · inspect_regions_stage.py](fudan_ppo_walk/inspect_regions_stage.py) |
| `scripts.agent.fudan_ppo_walk.inspect_slope5to20_mu08` | `-m scripts.agent fudan_ppo_walk inspect_slope5to20_mu08` | [独立 · inspect_slope5to20_mu08.py](fudan_ppo_walk/inspect_slope5to20_mu08.py) |
| `scripts.agent.fudan_ppo_walk.measure_arena_slopes` | `-m scripts.agent fudan_ppo_walk measure_arena_slopes` | [已合并 · arena_geometry.py](fudan_ppo_walk/arena_geometry.py) |
| `scripts.agent.fudan_ppo_walk.precheck` | `-m scripts.agent fudan_ppo_walk precheck` | [独立 · precheck.py](fudan_ppo_walk/precheck.py) |
| `scripts.agent.fudan_ppo_walk.prepare_arena_voxel` | `-m scripts.agent fudan_ppo_walk prepare_arena_voxel` | [已合并 · arena_geometry.py](fudan_ppo_walk/arena_geometry.py) |
| `scripts.agent.fudan_ppo_walk.probe` | `-m scripts.agent fudan_ppo_walk probe` | [独立 · probe.py](fudan_ppo_walk/probe.py) |
| `scripts.agent.fudan_ppo_walk.probe_pitch_reference` | `-m scripts.agent fudan_ppo_walk probe_pitch_reference` | [独立 · probe_pitch_reference.py](fudan_ppo_walk/probe_pitch_reference.py) |
| `scripts.agent.fudan_ppo_walk.probe_reference_zero` | `-m scripts.agent fudan_ppo_walk probe_reference_zero` | [独立 · probe_reference_zero.py](fudan_ppo_walk/probe_reference_zero.py) |
| `scripts.agent.fudan_ppo_walk.probe_roll_burst_6838` | `-m scripts.agent fudan_ppo_walk probe_roll_burst_6838` | [独立 · probe_roll_burst_6838.py](fudan_ppo_walk/probe_roll_burst_6838.py) |
| `scripts.agent.fudan_ppo_walk.record_slope_drive` | `-m scripts.agent fudan_ppo_walk record_slope_drive` | [独立 · record_slope_drive.py](fudan_ppo_walk/record_slope_drive.py) |
| `scripts.agent.fudan_ppo_walk.render` | `-m scripts.agent fudan_ppo_walk render` | [独立 · render.py](fudan_ppo_walk/render.py) |
| `scripts.agent.fudan_ppo_walk.render_failed_replays` | `-m scripts.agent fudan_ppo_walk render_failed_replays` | [已合并 · replay_rendering.py](fudan_ppo_walk/replay_rendering.py) |
| `scripts.agent.fudan_ppo_walk.render_height_replay` | `-m scripts.agent fudan_ppo_walk render_height_replay` | [已合并 · replay_rendering.py](fudan_ppo_walk/replay_rendering.py) |
| `scripts.agent.fudan_ppo_walk.render_high_yaw_failures` | `-m scripts.agent fudan_ppo_walk render_high_yaw_failures` | [已合并 · replay_rendering.py](fudan_ppo_walk/replay_rendering.py) |
| `scripts.agent.fudan_ppo_walk.render_numerical` | `-m scripts.agent fudan_ppo_walk render_numerical` | [已合并 · replay_rendering.py](fudan_ppo_walk/replay_rendering.py) |
| `scripts.agent.fudan_ppo_walk.render_parking_comparison` | `-m scripts.agent fudan_ppo_walk render_parking_comparison` | [独立 · render_parking_comparison.py](fudan_ppo_walk/render_parking_comparison.py) |
| `scripts.agent.fudan_ppo_walk.render_parking_integral` | `-m scripts.agent fudan_ppo_walk render_parking_integral` | [独立 · render_parking_integral.py](fudan_ppo_walk/render_parking_integral.py) |
| `scripts.agent.fudan_ppo_walk.render_suite` | `-m scripts.agent fudan_ppo_walk render_suite` | [已合并 · replay_rendering.py](fudan_ppo_walk/replay_rendering.py) |
| `scripts.agent.fudan_ppo_walk.replay_failure_substeps` | `-m scripts.agent fudan_ppo_walk replay_failure_substeps` | [已合并 · replay_diagnostics.py](fudan_ppo_walk/replay_diagnostics.py) |
| `scripts.agent.fudan_ppo_walk.replay_reference_pd_500` | `-m scripts.agent fudan_ppo_walk replay_reference_pd_500` | [已合并 · replay_diagnostics.py](fudan_ppo_walk/replay_diagnostics.py) |
| `scripts.agent.fudan_ppo_walk.report` | `-m scripts.agent fudan_ppo_walk report` | [独立 · report.py](fudan_ppo_walk/report.py) |
| `scripts.agent.fudan_ppo_walk.report_critic_scan_stage` | `-m scripts.agent fudan_ppo_walk report_critic_scan_stage` | [独立 · report_critic_scan_stage.py](fudan_ppo_walk/report_critic_scan_stage.py) |
| `scripts.agent.fudan_ppo_walk.report_leg_jitter` | `-m scripts.agent fudan_ppo_walk report_leg_jitter` | [已合并 · parking_analysis.py](fudan_ppo_walk/parking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.report_parking` | `-m scripts.agent fudan_ppo_walk report_parking` | [独立 · report_parking.py](fudan_ppo_walk/report_parking.py) |
| `scripts.agent.fudan_ppo_walk.report_parking_integral` | `-m scripts.agent fudan_ppo_walk report_parking_integral` | [独立 · report_parking_integral.py](fudan_ppo_walk/report_parking_integral.py) |
| `scripts.agent.fudan_ppo_walk.report_parking_leg_motion` | `-m scripts.agent fudan_ppo_walk report_parking_leg_motion` | [独立 · report_parking_leg_motion.py](fudan_ppo_walk/report_parking_leg_motion.py) |
| `scripts.agent.fudan_ppo_walk.report_reference_zero` | `-m scripts.agent fudan_ppo_walk report_reference_zero` | [已合并 · parking_analysis.py](fudan_ppo_walk/parking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.report_refresh_probe` | `-m scripts.agent fudan_ppo_walk report_refresh_probe` | [已合并 · run_analysis.py](fudan_ppo_walk/run_analysis.py) |
| `scripts.agent.fudan_ppo_walk.report_replay_rewards` | `-m scripts.agent fudan_ppo_walk report_replay_rewards` | [独立 · report_replay_rewards.py](fudan_ppo_walk/report_replay_rewards.py) |
| `scripts.agent.fudan_ppo_walk.report_single_step` | `-m scripts.agent fudan_ppo_walk report_single_step` | [独立 · report_single_step.py](fudan_ppo_walk/report_single_step.py) |
| `scripts.agent.fudan_ppo_walk.report_torque_ablation` | `-m scripts.agent fudan_ppo_walk report_torque_ablation` | [已合并 · parking_analysis.py](fudan_ppo_walk/parking_analysis.py) |
| `scripts.agent.fudan_ppo_walk.resume_armature2_13179` | `-m scripts.agent fudan_ppo_walk resume_armature2_13179` | [独立 · resume_armature2_13179.py](fudan_ppo_walk/resume_armature2_13179.py) |
| `scripts.agent.fudan_ppo_walk.resume_critic_scan1000` | `-m scripts.agent fudan_ppo_walk resume_critic_scan1000` | [独立 · resume_critic_scan1000.py](fudan_ppo_walk/resume_critic_scan1000.py) |
| `scripts.agent.fudan_ppo_walk.resume_gyrox6838_to7500` | `-m scripts.agent fudan_ppo_walk resume_gyrox6838_to7500` | [独立 · resume_gyrox6838_to7500.py](fudan_ppo_walk/resume_gyrox6838_to7500.py) |
| `scripts.agent.fudan_ppo_walk.resume_high_yaw1000` | `-m scripts.agent fudan_ppo_walk resume_high_yaw1000` | [独立 · resume_high_yaw1000.py](fudan_ppo_walk/resume_high_yaw1000.py) |
| `scripts.agent.fudan_ppo_walk.resume_pd200_delay_from1000` | `-m scripts.agent fudan_ppo_walk resume_pd200_delay_from1000` | [独立 · resume_pd200_delay_from1000.py](fudan_ppo_walk/resume_pd200_delay_from1000.py) |
| `scripts.agent.fudan_ppo_walk.resume_pd200_random_from3000` | `-m scripts.agent fudan_ppo_walk resume_pd200_random_from3000` | [独立 · resume_pd200_random_from3000.py](fudan_ppo_walk/resume_pd200_random_from3000.py) |
| `scripts.agent.fudan_ppo_walk.resume_pd200_remaining` | `-m scripts.agent fudan_ppo_walk resume_pd200_remaining` | [独立 · resume_pd200_remaining.py](fudan_ppo_walk/resume_pd200_remaining.py) |
| `scripts.agent.fudan_ppo_walk.resume_regions3000` | `-m scripts.agent fudan_ppo_walk resume_regions3000` | [独立 · resume_regions3000.py](fudan_ppo_walk/resume_regions3000.py) |
| `scripts.agent.fudan_ppo_walk.resume_slope5to20_mu08_1000` | `-m scripts.agent fudan_ppo_walk resume_slope5to20_mu08_1000` | [独立 · resume_slope5to20_mu08_1000.py](fudan_ppo_walk/resume_slope5to20_mu08_1000.py) |
| `scripts.agent.fudan_ppo_walk.resume_wheel045_13679` | `-m scripts.agent fudan_ppo_walk resume_wheel045_13679` | [独立 · resume_wheel045_13679.py](fudan_ppo_walk/resume_wheel045_13679.py) |
| `scripts.agent.fudan_ppo_walk.review_arena_four_policies` | `-m scripts.agent fudan_ppo_walk review_arena_four_policies` | [独立 · review_arena_four_policies.py](fudan_ppo_walk/review_arena_four_policies.py) |
| `scripts.agent.fudan_ppo_walk.review_video_flags` | `-m scripts.agent fudan_ppo_walk review_video_flags` | [已合并 · video_checks.py](fudan_ppo_walk/video_checks.py) |
| `scripts.agent.fudan_ppo_walk.run_parking_continuation` | `-m scripts.agent fudan_ppo_walk run_parking_continuation` | [独立 · run_parking_continuation.py](fudan_ppo_walk/run_parking_continuation.py) |
| `scripts.agent.fudan_ppo_walk.run_parking_integral` | `-m scripts.agent fudan_ppo_walk run_parking_integral` | [独立 · run_parking_integral.py](fudan_ppo_walk/run_parking_integral.py) |
| `scripts.agent.fudan_ppo_walk.run_torque_ablation` | `-m scripts.agent fudan_ppo_walk run_torque_ablation` | [独立 · run_torque_ablation.py](fudan_ppo_walk/run_torque_ablation.py) |
| `scripts.agent.fudan_ppo_walk.score` | `-m scripts.agent fudan_ppo_walk score` | [独立 · score.py](fudan_ppo_walk/score.py) |
| `scripts.agent.fudan_ppo_walk.score_v2` | `-m scripts.agent fudan_ppo_walk score_v2` | [独立 · score_v2.py](fudan_ppo_walk/score_v2.py) |
| `scripts.agent.fudan_ppo_walk.summarize_diagnostic` | `-m scripts.agent fudan_ppo_walk summarize_diagnostic` | [已合并 · run_analysis.py](fudan_ppo_walk/run_analysis.py) |
| `scripts.agent.fudan_ppo_walk.train_pd200_half_random_3000` | `-m scripts.agent fudan_ppo_walk train_pd200_half_random_3000` | [独立 · train_pd200_half_random_3000.py](fudan_ppo_walk/train_pd200_half_random_3000.py) |
| `scripts.agent.fudan_ppo_walk.train_pd200_scratch3000` | `-m scripts.agent fudan_ppo_walk train_pd200_scratch3000` | [独立 · train_pd200_scratch3000.py](fudan_ppo_walk/train_pd200_scratch3000.py) |
| `scripts.agent.fudan_ppo_walk.train_reference_pd_500` | `-m scripts.agent fudan_ppo_walk train_reference_pd_500` | [独立 · train_reference_pd_500.py](fudan_ppo_walk/train_reference_pd_500.py) |
| `scripts.agent.fudan_ppo_walk.train_walk_experiment` | `-m scripts.agent fudan_ppo_walk train_walk_experiment` | [独立 · train_walk_experiment.py](fudan_ppo_walk/train_walk_experiment.py) |
| `scripts.agent.fudan_ppo_walk.view_default_pose` | `-m scripts.agent fudan_ppo_walk view_default_pose` | [已合并 · scene_views.py](fudan_ppo_walk/scene_views.py) |
| `scripts.agent.fudan_ppo_walk.view_gpu_replay` | `-m scripts.agent fudan_ppo_walk view_gpu_replay` | [已合并 · scene_views.py](fudan_ppo_walk/scene_views.py) |
| `scripts.agent.fudan_ppo_walk.view_motor_zeros` | `-m scripts.agent fudan_ppo_walk view_motor_zeros` | [已合并 · scene_views.py](fudan_ppo_walk/scene_views.py) |

## fudan_reference_step

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.fudan_reference_step.analyze` | `-m scripts.agent fudan_reference_step analyze` | [独立 · analyze.py](fudan_reference_step/analyze.py) |
| `scripts.agent.fudan_reference_step.compare` | `-m scripts.agent fudan_reference_step compare` | [独立 · compare.py](fudan_reference_step/compare.py) |
| `scripts.agent.fudan_reference_step.mechanism` | `-m scripts.agent fudan_reference_step mechanism` | [独立 · mechanism.py](fudan_reference_step/mechanism.py) |
| `scripts.agent.fudan_reference_step.native_control` | `-m scripts.agent fudan_reference_step native_control` | [独立 · native_control.py](fudan_reference_step/native_control.py) |
| `scripts.agent.fudan_reference_step.render` | `-m scripts.agent fudan_reference_step render` | [独立 · render.py](fudan_reference_step/render.py) |
| `scripts.agent.fudan_reference_step.replay` | `-m scripts.agent fudan_reference_step replay` | [独立 · replay.py](fudan_reference_step/replay.py) |
| `scripts.agent.fudan_reference_step.reverse` | `-m scripts.agent fudan_reference_step reverse` | [独立 · reverse.py](fudan_reference_step/reverse.py) |

## imitation

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.imitation.analyze_ppo_bc_anchor` | `-m scripts.agent imitation analyze_ppo_bc_anchor` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.analyze_ppo_reward_regression` | `-m scripts.agent imitation analyze_ppo_reward_regression` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.assess_aligned_bc_braking` | `-m scripts.agent imitation assess_aligned_bc_braking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.assess_bc` | `-m scripts.agent imitation assess_bc` | [已合并 · bc_checks.py](imitation/bc_checks.py) |
| `scripts.agent.imitation.assess_bc_braking_takeover` | `-m scripts.agent imitation assess_bc_braking_takeover` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.assess_bc_closed_loop` | `-m scripts.agent imitation assess_bc_closed_loop` | [独立 · assess_bc_closed_loop.py](imitation/assess_bc_closed_loop.py) |
| `scripts.agent.imitation.assess_bc_local_feedback` | `-m scripts.agent imitation assess_bc_local_feedback` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.assess_bc_parking` | `-m scripts.agent imitation assess_bc_parking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.assess_fast_bc_screen` | `-m scripts.agent imitation assess_fast_bc_screen` | [已合并 · bc_checks.py](imitation/bc_checks.py) |
| `scripts.agent.imitation.assess_frozen_bc_randomization` | `-m scripts.agent imitation assess_frozen_bc_randomization` | [已合并 · bc_checks.py](imitation/bc_checks.py) |
| `scripts.agent.imitation.assess_lqr_delay_compensation` | `-m scripts.agent imitation assess_lqr_delay_compensation` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.assess_lqr_ppo_benchmark` | `-m scripts.agent imitation assess_lqr_ppo_benchmark` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.assess_lqr_student_motion` | `-m scripts.agent imitation assess_lqr_student_motion` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.assess_lqr_vmc` | `-m scripts.agent imitation assess_lqr_vmc` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.assess_ppo400_import` | `-m scripts.agent imitation assess_ppo400_import` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.assess_ppo_bc_finetune` | `-m scripts.agent imitation assess_ppo_bc_finetune` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.assess_ppo_smp_comparison` | `-m scripts.agent imitation assess_ppo_smp_comparison` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.assess_ppo_wheel_credit` | `-m scripts.agent imitation assess_ppo_wheel_credit` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.assess_preserved_bc_feedback` | `-m scripts.agent imitation assess_preserved_bc_feedback` | [已合并 · bc_checks.py](imitation/bc_checks.py) |
| `scripts.agent.imitation.assess_smp_ppo` | `-m scripts.agent imitation assess_smp_ppo` | [独立 · assess_smp_ppo.py](imitation/assess_smp_ppo.py) |
| `scripts.agent.imitation.assess_smp_prior` | `-m scripts.agent imitation assess_smp_prior` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.check_bc` | `-m scripts.agent imitation check_bc` | [已合并 · bc_checks.py](imitation/bc_checks.py) |
| `scripts.agent.imitation.check_bc_braking` | `-m scripts.agent imitation check_bc_braking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.check_bc_braking_takeover` | `-m scripts.agent imitation check_bc_braking_takeover` | [独立 · check_bc_braking_takeover.py](imitation/check_bc_braking_takeover.py) |
| `scripts.agent.imitation.check_bc_corrections` | `-m scripts.agent imitation check_bc_corrections` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_bc_init` | `-m scripts.agent imitation check_bc_init` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_bc_local_feedback` | `-m scripts.agent imitation check_bc_local_feedback` | [独立 · check_bc_local_feedback.py](imitation/check_bc_local_feedback.py) |
| `scripts.agent.imitation.check_bc_parking` | `-m scripts.agent imitation check_bc_parking` | [独立 · check_bc_parking.py](imitation/check_bc_parking.py) |
| `scripts.agent.imitation.check_bc_parking_restore` | `-m scripts.agent imitation check_bc_parking_restore` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.check_bc_preservation` | `-m scripts.agent imitation check_bc_preservation` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_bc_query_sync` | `-m scripts.agent imitation check_bc_query_sync` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_bc_sampling` | `-m scripts.agent imitation check_bc_sampling` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_bc_wheel_dataset` | `-m scripts.agent imitation check_bc_wheel_dataset` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_frozen_bc_randomization` | `-m scripts.agent imitation check_frozen_bc_randomization` | [已合并 · bc_checks.py](imitation/bc_checks.py) |
| `scripts.agent.imitation.check_lqr_control_clock` | `-m scripts.agent imitation check_lqr_control_clock` | [已合并 · teacher_checks.py](imitation/teacher_checks.py) |
| `scripts.agent.imitation.check_lqr_student_closed_loop` | `-m scripts.agent imitation check_lqr_student_closed_loop` | [独立 · check_lqr_student_closed_loop.py](imitation/check_lqr_student_closed_loop.py) |
| `scripts.agent.imitation.check_lqr_vmc` | `-m scripts.agent imitation check_lqr_vmc` | [独立 · check_lqr_vmc.py](imitation/check_lqr_vmc.py) |
| `scripts.agent.imitation.check_ppo400_import` | `-m scripts.agent imitation check_ppo400_import` | [已合并 · ppo_checks.py](imitation/ppo_checks.py) |
| `scripts.agent.imitation.check_ppo_bc_finetune` | `-m scripts.agent imitation check_ppo_bc_finetune` | [已合并 · ppo_checks.py](imitation/ppo_checks.py) |
| `scripts.agent.imitation.check_ppo_exploration` | `-m scripts.agent imitation check_ppo_exploration` | [已合并 · ppo_checks.py](imitation/ppo_checks.py) |
| `scripts.agent.imitation.check_ppo_finetune_resume` | `-m scripts.agent imitation check_ppo_finetune_resume` | [独立 · check_ppo_finetune_resume.py](imitation/check_ppo_finetune_resume.py) |
| `scripts.agent.imitation.check_ppo_phase_mixing` | `-m scripts.agent imitation check_ppo_phase_mixing` | [已合并 · ppo_checks.py](imitation/ppo_checks.py) |
| `scripts.agent.imitation.check_ppo_smp_ablation` | `-m scripts.agent imitation check_ppo_smp_ablation` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.check_shared_reference` | `-m scripts.agent imitation check_shared_reference` | [已合并 · dataset_checks.py](imitation/dataset_checks.py) |
| `scripts.agent.imitation.check_smp` | `-m scripts.agent imitation check_smp` | [独立 · check_smp.py](imitation/check_smp.py) |
| `scripts.agent.imitation.check_smp_policy_source` | `-m scripts.agent imitation check_smp_policy_source` | [独立 · check_smp_policy_source.py](imitation/check_smp_policy_source.py) |
| `scripts.agent.imitation.check_smp_ppo` | `-m scripts.agent imitation check_smp_ppo` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.check_smp_reward_scale` | `-m scripts.agent imitation check_smp_reward_scale` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.check_smp_student_scores` | `-m scripts.agent imitation check_smp_student_scores` | [独立 · check_smp_student_scores.py](imitation/check_smp_student_scores.py) |
| `scripts.agent.imitation.check_teacher_pd_interface` | `-m scripts.agent imitation check_teacher_pd_interface` | [已合并 · teacher_checks.py](imitation/teacher_checks.py) |
| `scripts.agent.imitation.check_teacher_startup` | `-m scripts.agent imitation check_teacher_startup` | [已合并 · teacher_checks.py](imitation/teacher_checks.py) |
| `scripts.agent.imitation.check_wheel39_ppo` | `-m scripts.agent imitation check_wheel39_ppo` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel39_ppo_entries` | `-m scripts.agent imitation check_wheel39_ppo_entries` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel_angle_bc_baseline` | `-m scripts.agent imitation check_wheel_angle_bc_baseline` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel_angle_bc_corrections` | `-m scripts.agent imitation check_wheel_angle_bc_corrections` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel_angle_handover` | `-m scripts.agent imitation check_wheel_angle_handover` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel_angle_handover_data` | `-m scripts.agent imitation check_wheel_angle_handover_data` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel_angle_observations` | `-m scripts.agent imitation check_wheel_angle_observations` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.check_wheel_lqr_reference` | `-m scripts.agent imitation check_wheel_lqr_reference` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.collect_bc_braking` | `-m scripts.agent imitation collect_bc_braking` | [独立 · collect_bc_braking.py](imitation/collect_bc_braking.py) |
| `scripts.agent.imitation.collect_lqr_student` | `-m scripts.agent imitation collect_lqr_student` | [独立 · collect_lqr_student.py](imitation/collect_lqr_student.py) |
| `scripts.agent.imitation.collect_reference_bc` | `-m scripts.agent imitation collect_reference_bc` | [独立 · collect_reference_bc.py](imitation/collect_reference_bc.py) |
| `scripts.agent.imitation.compare_lqr_policy_motion` | `-m scripts.agent imitation compare_lqr_policy_motion` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.compare_smp_motion_scores` | `-m scripts.agent imitation compare_smp_motion_scores` | [独立 · compare_smp_motion_scores.py](imitation/compare_smp_motion_scores.py) |
| `scripts.agent.imitation.diagnose_aligned_bc_braking` | `-m scripts.agent imitation diagnose_aligned_bc_braking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.diagnose_bc_wheel_input` | `-m scripts.agent imitation diagnose_bc_wheel_input` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.diagnose_ppo_sampling` | `-m scripts.agent imitation diagnose_ppo_sampling` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.diagnose_ppo_wheel_credit` | `-m scripts.agent imitation diagnose_ppo_wheel_credit` | [已合并 · ppo_analysis.py](imitation/ppo_analysis.py) |
| `scripts.agent.imitation.diagnose_smp_score_noise` | `-m scripts.agent imitation diagnose_smp_score_noise` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.diagnose_wheel_angle_bc` | `-m scripts.agent imitation diagnose_wheel_angle_bc` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.diagnose_wheel_angle_bc_handover` | `-m scripts.agent imitation diagnose_wheel_angle_bc_handover` | [独立 · diagnose_wheel_angle_bc_handover.py](imitation/diagnose_wheel_angle_bc_handover.py) |
| `scripts.agent.imitation.eval_bc` | `-m scripts.agent imitation eval_bc` | [独立 · eval_bc.py](imitation/eval_bc.py) |
| `scripts.agent.imitation.eval_wheel39_ppo_init` | `-m scripts.agent imitation eval_wheel39_ppo_init` | [已合并 · wheel_inputs.py](imitation/wheel_inputs.py) |
| `scripts.agent.imitation.evaluate_lqr_ppo` | `-m scripts.agent imitation evaluate_lqr_ppo` | [独立 · evaluate_lqr_ppo.py](imitation/evaluate_lqr_ppo.py) |
| `scripts.agent.imitation.evaluate_ppo_exploration` | `-m scripts.agent imitation evaluate_ppo_exploration` | [独立 · evaluate_ppo_exploration.py](imitation/evaluate_ppo_exploration.py) |
| `scripts.agent.imitation.export_bc_braking_takeover` | `-m scripts.agent imitation export_bc_braking_takeover` | [独立 · export_bc_braking_takeover.py](imitation/export_bc_braking_takeover.py) |
| `scripts.agent.imitation.generate_chuanliantui_closed_chain_references` | `-m scripts.agent imitation generate_chuanliantui_closed_chain_references` | [独立 · generate_chuanliantui_closed_chain_references.py](imitation/generate_chuanliantui_closed_chain_references.py) |
| `scripts.agent.imitation.prepare_bc_preservation` | `-m scripts.agent imitation prepare_bc_preservation` | [已合并 · dataset_preparation.py](imitation/dataset_preparation.py) |
| `scripts.agent.imitation.prepare_bc_wheel_dataset` | `-m scripts.agent imitation prepare_bc_wheel_dataset` | [独立 · prepare_bc_wheel_dataset.py](imitation/prepare_bc_wheel_dataset.py) |
| `scripts.agent.imitation.prepare_reference_bc` | `-m scripts.agent imitation prepare_reference_bc` | [已合并 · dataset_preparation.py](imitation/dataset_preparation.py) |
| `scripts.agent.imitation.prepare_wheel_angle_bc` | `-m scripts.agent imitation prepare_wheel_angle_bc` | [已合并 · dataset_preparation.py](imitation/dataset_preparation.py) |
| `scripts.agent.imitation.prepare_wheel_angle_bc_recovery` | `-m scripts.agent imitation prepare_wheel_angle_bc_recovery` | [已合并 · dataset_preparation.py](imitation/dataset_preparation.py) |
| `scripts.agent.imitation.render_aligned_bc_braking` | `-m scripts.agent imitation render_aligned_bc_braking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.render_bc` | `-m scripts.agent imitation render_bc` | [独立 · render_bc.py](imitation/render_bc.py) |
| `scripts.agent.imitation.render_bc_braking` | `-m scripts.agent imitation render_bc_braking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.render_bc_braking_takeover` | `-m scripts.agent imitation render_bc_braking_takeover` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.render_bc_parking` | `-m scripts.agent imitation render_bc_parking` | [已合并 · braking_analysis.py](imitation/braking_analysis.py) |
| `scripts.agent.imitation.render_fast_bc_screen` | `-m scripts.agent imitation render_fast_bc_screen` | [已合并 · policy_rendering.py](imitation/policy_rendering.py) |
| `scripts.agent.imitation.render_frozen_bc_randomization` | `-m scripts.agent imitation render_frozen_bc_randomization` | [已合并 · policy_rendering.py](imitation/policy_rendering.py) |
| `scripts.agent.imitation.render_lqr_delay_compensation` | `-m scripts.agent imitation render_lqr_delay_compensation` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.render_lqr_ppo_benchmark` | `-m scripts.agent imitation render_lqr_ppo_benchmark` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.render_lqr_student_comparison` | `-m scripts.agent imitation render_lqr_student_comparison` | [已合并 · policy_rendering.py](imitation/policy_rendering.py) |
| `scripts.agent.imitation.render_lqr_vmc_demo` | `-m scripts.agent imitation render_lqr_vmc_demo` | [已合并 · student_analysis.py](imitation/student_analysis.py) |
| `scripts.agent.imitation.render_ppo_smp_comparison` | `-m scripts.agent imitation render_ppo_smp_comparison` | [已合并 · smp_checks.py](imitation/smp_checks.py) |
| `scripts.agent.imitation.render_preserved_bc` | `-m scripts.agent imitation render_preserved_bc` | [独立 · render_preserved_bc.py](imitation/render_preserved_bc.py) |
| `scripts.agent.imitation.replay_teacher_pd` | `-m scripts.agent imitation replay_teacher_pd` | [已合并 · teacher_checks.py](imitation/teacher_checks.py) |
| `scripts.agent.imitation.screen_frozen_bc_conditions` | `-m scripts.agent imitation screen_frozen_bc_conditions` | [独立 · screen_frozen_bc_conditions.py](imitation/screen_frozen_bc_conditions.py) |
| `scripts.agent.imitation.select_preserved_bc` | `-m scripts.agent imitation select_preserved_bc` | [独立 · select_preserved_bc.py](imitation/select_preserved_bc.py) |
| `scripts.agent.imitation.train_ppo_smp_comparison` | `-m scripts.agent imitation train_ppo_smp_comparison` | [独立 · train_ppo_smp_comparison.py](imitation/train_ppo_smp_comparison.py) |

## isaac

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.isaac.check_action_delay` | `-m scripts.agent isaac check_action_delay` | [独立 · check_action_delay.py](isaac/check_action_delay.py) |
| `scripts.agent.isaac.check_chuanliantui_base_link_airborne_reward` | `-m scripts.agent isaac check_chuanliantui_base_link_airborne_reward` | [已合并 · standup_checks.py](isaac/standup_checks.py) |
| `scripts.agent.isaac.check_chuanliantui_closed` | `-m scripts.agent isaac check_chuanliantui_closed` | [独立 · check_chuanliantui_closed.py](isaac/check_chuanliantui_closed.py) |
| `scripts.agent.isaac.check_chuanliantui_gas_spring` | `-m scripts.agent isaac check_chuanliantui_gas_spring` | [独立 · check_chuanliantui_gas_spring.py](isaac/check_chuanliantui_gas_spring.py) |
| `scripts.agent.isaac.check_chuanliantui_new1_train_urdf` | `-m scripts.agent isaac check_chuanliantui_new1_train_urdf` | [独立 · check_chuanliantui_new1_train_urdf.py](isaac/check_chuanliantui_new1_train_urdf.py) |
| `scripts.agent.isaac.check_chuanliantui_observation` | `-m scripts.agent isaac check_chuanliantui_observation` | [独立 · check_chuanliantui_observation.py](isaac/check_chuanliantui_observation.py) |
| `scripts.agent.isaac.check_chuanliantui_train_proxy` | `-m scripts.agent isaac check_chuanliantui_train_proxy` | [独立 · check_chuanliantui_train_proxy.py](isaac/check_chuanliantui_train_proxy.py) |
| `scripts.agent.isaac.check_convex_velocity_rewards` | `-m scripts.agent isaac check_convex_velocity_rewards` | [已合并 · reward_diagnostics.py](isaac/reward_diagnostics.py) |
| `scripts.agent.isaac.check_gas_spring_asset_geometry` | `-m scripts.agent isaac check_gas_spring_asset_geometry` | [独立 · check_gas_spring_asset_geometry.py](isaac/check_gas_spring_asset_geometry.py) |
| `scripts.agent.isaac.check_isaac_standup_rewards` | `-m scripts.agent isaac check_isaac_standup_rewards` | [独立 · check_isaac_standup_rewards.py](isaac/check_isaac_standup_rewards.py) |
| `scripts.agent.isaac.check_policy_landing_gate` | `-m scripts.agent isaac check_policy_landing_gate` | [已合并 · standup_checks.py](isaac/standup_checks.py) |
| `scripts.agent.isaac.check_standing_push_schedule` | `-m scripts.agent isaac check_standing_push_schedule` | [已合并 · standup_checks.py](isaac/standup_checks.py) |
| `scripts.agent.isaac.check_standup_precision_rewards` | `-m scripts.agent isaac check_standup_precision_rewards` | [已合并 · standup_checks.py](isaac/standup_checks.py) |
| `scripts.agent.isaac.check_standup_pushes` | `-m scripts.agent isaac check_standup_pushes` | [独立 · check_standup_pushes.py](isaac/check_standup_pushes.py) |
| `scripts.agent.isaac.check_standup_termination` | `-m scripts.agent isaac check_standup_termination` | [已合并 · standup_checks.py](isaac/standup_checks.py) |
| `scripts.agent.isaac.check_training_resume` | `-m scripts.agent isaac check_training_resume` | [独立 · check_training_resume.py](isaac/check_training_resume.py) |
| `scripts.agent.isaac.compose_chuanliantui_factor_videos` | `-m scripts.agent isaac compose_chuanliantui_factor_videos` | [已合并 · ablation_media.py](isaac/ablation_media.py) |
| `scripts.agent.isaac.diagnose_isaac_ppo_rewards` | `-m scripts.agent isaac diagnose_isaac_ppo_rewards` | [已合并 · reward_diagnostics.py](isaac/reward_diagnostics.py) |
| `scripts.agent.isaac.export_chuanliantui_onnx` | `-m scripts.agent isaac export_chuanliantui_onnx` | [独立 · export_chuanliantui_onnx.py](isaac/export_chuanliantui_onnx.py) |
| `scripts.agent.isaac.generate_chuanliantui_closed_mjcf` | `-m scripts.agent isaac generate_chuanliantui_closed_mjcf` | [独立 · generate_chuanliantui_closed_mjcf.py](isaac/generate_chuanliantui_closed_mjcf.py) |
| `scripts.agent.isaac.generate_chuanliantui_new1_train_urdf` | `-m scripts.agent isaac generate_chuanliantui_new1_train_urdf` | [独立 · generate_chuanliantui_new1_train_urdf.py](isaac/generate_chuanliantui_new1_train_urdf.py) |
| `scripts.agent.isaac.generate_chuanliantui_train_proxy_mjcf` | `-m scripts.agent isaac generate_chuanliantui_train_proxy_mjcf` | [独立 · generate_chuanliantui_train_proxy_mjcf.py](isaac/generate_chuanliantui_train_proxy_mjcf.py) |
| `scripts.agent.isaac.plot_chuanliantui_ablation_evaluation` | `-m scripts.agent isaac plot_chuanliantui_ablation_evaluation` | [已合并 · ablation_media.py](isaac/ablation_media.py) |
| `scripts.agent.isaac.render_chuanliantui_ablation_replay` | `-m scripts.agent isaac render_chuanliantui_ablation_replay` | [已合并 · ablation_media.py](isaac/ablation_media.py) |
| `scripts.agent.isaac.simplify_chuanliantui_new1_base` | `-m scripts.agent isaac simplify_chuanliantui_new1_base` | [独立 · simplify_chuanliantui_new1_base.py](isaac/simplify_chuanliantui_new1_base.py) |

## jetson_rl

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.jetson_rl.check_firmware_bridge` | `-m scripts.agent jetson_rl check_firmware_bridge` | [已合并 · interface_checks.py](jetson_rl/interface_checks.py) |
| `scripts.agent.jetson_rl.check_observation` | `-m scripts.agent jetson_rl check_observation` | [已合并 · interface_checks.py](jetson_rl/interface_checks.py) |
| `scripts.agent.jetson_rl.check_runtime` | `-m scripts.agent jetson_rl check_runtime` | [已合并 · interface_checks.py](jetson_rl/interface_checks.py) |
| `scripts.agent.jetson_rl.check_scope` | `-m scripts.agent jetson_rl check_scope` | [已合并 · interface_checks.py](jetson_rl/interface_checks.py) |
| `scripts.agent.jetson_rl.prepare_model` | `-m scripts.agent jetson_rl prepare_model` | [独立 · prepare_model.py](jetson_rl/prepare_model.py) |

## maintenance

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.maintenance.check_artifact_links` | `-m scripts.agent maintenance check_artifact_links` | [独立 · check_artifact_links.py](maintenance/check_artifact_links.py) |
| `scripts.agent.maintenance.check_retained_training` | `-m scripts.agent maintenance check_retained_training` | [独立 · check_retained_training.py](maintenance/check_retained_training.py) |
| `scripts.agent.maintenance.check_script_entries` | `-m scripts.agent maintenance check_script_entries` | [独立 · check_script_entries.py](maintenance/check_script_entries.py) |
| `scripts.agent.maintenance.check_script_layout` | `-m scripts.agent maintenance check_script_layout` | [独立 · check_script_layout.py](maintenance/check_script_layout.py) |
| `scripts.agent.maintenance.check_script_merges` | `-m scripts.agent maintenance check_script_merges` | [独立 · check_script_merges.py](maintenance/check_script_merges.py) |
| `scripts.agent.maintenance.check_wait_training_completion` | `-m scripts.agent maintenance check_wait_training_completion` | [独立 · check_wait_training_completion.py](maintenance/check_wait_training_completion.py) |
| `scripts.agent.maintenance.restore_script_archive` | `-m scripts.agent maintenance restore_script_archive` | [独立 · restore_script_archive.py](maintenance/restore_script_archive.py) |
| `scripts.agent.maintenance.wait_training_completion` | `-m scripts.agent maintenance wait_training_completion` | [独立 · wait_training_completion.py](maintenance/wait_training_completion.py) |

## motion

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.motion.acceptance` | `-m scripts.agent motion acceptance` | [独立 · acceptance.py](motion/acceptance.py) |
| `scripts.agent.motion.assess` | `-m scripts.agent motion assess` | [独立 · assess.py](motion/assess.py) |
| `scripts.agent.motion.check_acceptance` | `-m scripts.agent motion check_acceptance` | [独立 · check_acceptance.py](motion/check_acceptance.py) |

## real2sim

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.real2sim.analyze_chuanliantui_vofa_sysid` | `-m scripts.agent real2sim analyze_chuanliantui_vofa_sysid` | [独立 · analyze_chuanliantui_vofa_sysid.py](real2sim/analyze_chuanliantui_vofa_sysid.py) |
| `scripts.agent.real2sim.analyze_current_static_load` | `-m scripts.agent real2sim analyze_current_static_load` | [已合并 · static_loads.py](real2sim/static_loads.py) |
| `scripts.agent.real2sim.analyze_four_height_static` | `-m scripts.agent real2sim analyze_four_height_static` | [独立 · analyze_four_height_static.py](real2sim/analyze_four_height_static.py) |
| `scripts.agent.real2sim.analyze_h7_latency` | `-m scripts.agent real2sim analyze_h7_latency` | [独立 · analyze_h7_latency.py](real2sim/analyze_h7_latency.py) |
| `scripts.agent.real2sim.analyze_h7_rl_capture` | `-m scripts.agent real2sim analyze_h7_rl_capture` | [已合并 · h7_capture_checks.py](real2sim/h7_capture_checks.py) |
| `scripts.agent.real2sim.analyze_h7_zero_command` | `-m scripts.agent real2sim analyze_h7_zero_command` | [独立 · analyze_h7_zero_command.py](real2sim/analyze_h7_zero_command.py) |
| `scripts.agent.real2sim.analyze_high_length_6838` | `-m scripts.agent real2sim analyze_high_length_6838` | [独立 · analyze_high_length_6838.py](real2sim/analyze_high_length_6838.py) |
| `scripts.agent.real2sim.analyze_leg_stationary_load` | `-m scripts.agent real2sim analyze_leg_stationary_load` | [已合并 · static_loads.py](real2sim/static_loads.py) |
| `scripts.agent.real2sim.analyze_leg_step_capture` | `-m scripts.agent real2sim analyze_leg_step_capture` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.analyze_static_point_collection` | `-m scripts.agent real2sim analyze_static_point_collection` | [已合并 · static_loads.py](real2sim/static_loads.py) |
| `scripts.agent.real2sim.analyze_tilt_length` | `-m scripts.agent real2sim analyze_tilt_length` | [独立 · analyze_tilt_length.py](real2sim/analyze_tilt_length.py) |
| `scripts.agent.real2sim.analyze_usb_body_axes` | `-m scripts.agent real2sim analyze_usb_body_axes` | [已合并 · usb_spectra.py](real2sim/usb_spectra.py) |
| `scripts.agent.real2sim.analyze_usb_leg_spectrum` | `-m scripts.agent real2sim analyze_usb_leg_spectrum` | [已合并 · usb_spectra.py](real2sim/usb_spectra.py) |
| `scripts.agent.real2sim.analyze_usb_pd500` | `-m scripts.agent real2sim analyze_usb_pd500` | [独立 · analyze_usb_pd500.py](real2sim/analyze_usb_pd500.py) |
| `scripts.agent.real2sim.analyze_usb_pd_gap` | `-m scripts.agent real2sim analyze_usb_pd_gap` | [已合并 · usb_response.py](real2sim/usb_response.py) |
| `scripts.agent.real2sim.audit_empirical_joint_load` | `-m scripts.agent real2sim audit_empirical_joint_load` | [已合并 · static_loads.py](real2sim/static_loads.py) |
| `scripts.agent.real2sim.audit_joint_recording_data` | `-m scripts.agent real2sim audit_joint_recording_data` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.audit_length_held_commands` | `-m scripts.agent real2sim audit_length_held_commands` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.audit_right_pose_attempt` | `-m scripts.agent real2sim audit_right_pose_attempt` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.audit_static_sweep_capture` | `-m scripts.agent real2sim audit_static_sweep_capture` | [已合并 · static_loads.py](real2sim/static_loads.py) |
| `scripts.agent.real2sim.audit_training_policy_geometry` | `-m scripts.agent real2sim audit_training_policy_geometry` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.audit_wheel_current_chain` | `-m scripts.agent real2sim audit_wheel_current_chain` | [已合并 · wheel_checks.py](real2sim/wheel_checks.py) |
| `scripts.agent.real2sim.calibrate_h7_joint_ranges` | `-m scripts.agent real2sim calibrate_h7_joint_ranges` | [已合并 · h7_joint_checks.py](real2sim/h7_joint_checks.py) |
| `scripts.agent.real2sim.capture_vofa_uart` | `-m scripts.agent real2sim capture_vofa_uart` | [独立 · capture_vofa_uart.py](real2sim/capture_vofa_uart.py) |
| `scripts.agent.real2sim.check_chuanliantui_h7_control` | `-m scripts.agent real2sim check_chuanliantui_h7_control` | [独立 · check_chuanliantui_h7_control.py](real2sim/check_chuanliantui_h7_control.py) |
| `scripts.agent.real2sim.check_fivebar_force_mapping` | `-m scripts.agent real2sim check_fivebar_force_mapping` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.check_fixed_h7_calibration` | `-m scripts.agent real2sim check_fixed_h7_calibration` | [独立 · check_fixed_h7_calibration.py](real2sim/check_fixed_h7_calibration.py) |
| `scripts.agent.real2sim.check_fixed_h7_rounding` | `-m scripts.agent real2sim check_fixed_h7_rounding` | [独立 · check_fixed_h7_rounding.py](real2sim/check_fixed_h7_rounding.py) |
| `scripts.agent.real2sim.check_formal_leg_load` | `-m scripts.agent real2sim check_formal_leg_load` | [独立 · check_formal_leg_load.py](real2sim/check_formal_leg_load.py) |
| `scripts.agent.real2sim.check_gas_spring_direction` | `-m scripts.agent real2sim check_gas_spring_direction` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.check_h7_b_zero_bilateral` | `-m scripts.agent real2sim check_h7_b_zero_bilateral` | [已合并 · h7_joint_checks.py](real2sim/h7_joint_checks.py) |
| `scripts.agent.real2sim.check_h7_boundary_replay` | `-m scripts.agent real2sim check_h7_boundary_replay` | [已合并 · h7_capture_checks.py](real2sim/h7_capture_checks.py) |
| `scripts.agent.real2sim.check_h7_capture_calibration` | `-m scripts.agent real2sim check_h7_capture_calibration` | [已合并 · h7_capture_checks.py](real2sim/h7_capture_checks.py) |
| `scripts.agent.real2sim.check_h7_drive_response` | `-m scripts.agent real2sim check_h7_drive_response` | [已合并 · h7_joint_checks.py](real2sim/h7_joint_checks.py) |
| `scripts.agent.real2sim.check_h7_height_command` | `-m scripts.agent real2sim check_h7_height_command` | [独立 · check_h7_height_command.py](real2sim/check_h7_height_command.py) |
| `scripts.agent.real2sim.check_h7_joint_limit_calibration` | `-m scripts.agent real2sim check_h7_joint_limit_calibration` | [已合并 · h7_joint_checks.py](real2sim/h7_joint_checks.py) |
| `scripts.agent.real2sim.check_h7_joint_response` | `-m scripts.agent real2sim check_h7_joint_response` | [独立 · check_h7_joint_response.py](real2sim/check_h7_joint_response.py) |
| `scripts.agent.real2sim.check_h7_latency_capture` | `-m scripts.agent real2sim check_h7_latency_capture` | [独立 · check_h7_latency_capture.py](real2sim/check_h7_latency_capture.py) |
| `scripts.agent.real2sim.check_h7_leg_capture` | `-m scripts.agent real2sim check_h7_leg_capture` | [独立 · check_h7_leg_capture.py](real2sim/check_h7_leg_capture.py) |
| `scripts.agent.real2sim.check_h7_leg_test_mode` | `-m scripts.agent real2sim check_h7_leg_test_mode` | [已合并 · h7_joint_checks.py](real2sim/h7_joint_checks.py) |
| `scripts.agent.real2sim.check_h7_observation` | `-m scripts.agent real2sim check_h7_observation` | [独立 · check_h7_observation.py](real2sim/check_h7_observation.py) |
| `scripts.agent.real2sim.check_h7_output_capture` | `-m scripts.agent real2sim check_h7_output_capture` | [独立 · check_h7_output_capture.py](real2sim/check_h7_output_capture.py) |
| `scripts.agent.real2sim.check_h7_policy_control` | `-m scripts.agent real2sim check_h7_policy_control` | [已合并 · h7_policy_checks.py](real2sim/h7_policy_checks.py) |
| `scripts.agent.real2sim.check_h7_policy_timing` | `-m scripts.agent real2sim check_h7_policy_timing` | [已合并 · h7_policy_checks.py](real2sim/h7_policy_checks.py) |
| `scripts.agent.real2sim.check_h7_policy_warmup` | `-m scripts.agent real2sim check_h7_policy_warmup` | [已合并 · h7_policy_checks.py](real2sim/h7_policy_checks.py) |
| `scripts.agent.real2sim.check_h7_rl_angle_branch` | `-m scripts.agent real2sim check_h7_rl_angle_branch` | [独立 · check_h7_rl_angle_branch.py](real2sim/check_h7_rl_angle_branch.py) |
| `scripts.agent.real2sim.check_h7_rl_reentry_recording` | `-m scripts.agent real2sim check_h7_rl_reentry_recording` | [已合并 · h7_capture_checks.py](real2sim/h7_capture_checks.py) |
| `scripts.agent.real2sim.check_h7_simulation_latency` | `-m scripts.agent real2sim check_h7_simulation_latency` | [已合并 · h7_policy_checks.py](real2sim/h7_policy_checks.py) |
| `scripts.agent.real2sim.check_h7_validation_capture` | `-m scripts.agent real2sim check_h7_validation_capture` | [已合并 · h7_capture_checks.py](real2sim/h7_capture_checks.py) |
| `scripts.agent.real2sim.check_h7_zero_board` | `-m scripts.agent real2sim check_h7_zero_board` | [已合并 · h7_joint_checks.py](real2sim/h7_joint_checks.py) |
| `scripts.agent.real2sim.check_joint_capture` | `-m scripts.agent real2sim check_joint_capture` | [独立 · check_joint_capture.py](real2sim/check_joint_capture.py) |
| `scripts.agent.real2sim.check_joint_capture_wire` | `-m scripts.agent real2sim check_joint_capture_wire` | [独立 · check_joint_capture_wire.py](real2sim/check_joint_capture_wire.py) |
| `scripts.agent.real2sim.check_joint_chirp` | `-m scripts.agent real2sim check_joint_chirp` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.check_leg_forward_parity` | `-m scripts.agent real2sim check_leg_forward_parity` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.check_leg_load_rollback` | `-m scripts.agent real2sim check_leg_load_rollback` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.check_leg_pose_control` | `-m scripts.agent real2sim check_leg_pose_control` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.check_leg_response_validation` | `-m scripts.agent real2sim check_leg_response_validation` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.check_leg_static_load` | `-m scripts.agent real2sim check_leg_static_load` | [独立 · check_leg_static_load.py](real2sim/check_leg_static_load.py) |
| `scripts.agent.real2sim.check_length_fit_policy` | `-m scripts.agent real2sim check_length_fit_policy` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.check_low_speed_wheel_pitch_capture` | `-m scripts.agent real2sim check_low_speed_wheel_pitch_capture` | [独立 · check_low_speed_wheel_pitch_capture.py](real2sim/check_low_speed_wheel_pitch_capture.py) |
| `scripts.agent.real2sim.check_mechanical_wheel_pulses` | `-m scripts.agent real2sim check_mechanical_wheel_pulses` | [已合并 · wheel_checks.py](real2sim/wheel_checks.py) |
| `scripts.agent.real2sim.check_motor_response` | `-m scripts.agent real2sim check_motor_response` | [独立 · check_motor_response.py](real2sim/check_motor_response.py) |
| `scripts.agent.real2sim.check_ordered_leg_constraints` | `-m scripts.agent real2sim check_ordered_leg_constraints` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.check_policy_diag` | `-m scripts.agent real2sim check_policy_diag` | [已合并 · h7_policy_checks.py](real2sim/h7_policy_checks.py) |
| `scripts.agent.real2sim.check_policy_run` | `-m scripts.agent real2sim check_policy_run` | [独立 · check_policy_run.py](real2sim/check_policy_run.py) |
| `scripts.agent.real2sim.check_real2sim_dynamics_huananhu` | `-m scripts.agent real2sim check_real2sim_dynamics_huananhu` | [独立 · check_real2sim_dynamics_huananhu.py](real2sim/check_real2sim_dynamics_huananhu.py) |
| `scripts.agent.real2sim.check_real2sim_huananhu` | `-m scripts.agent real2sim check_real2sim_huananhu` | [独立 · check_real2sim_huananhu.py](real2sim/check_real2sim_huananhu.py) |
| `scripts.agent.real2sim.check_real2sim_policy_pairs` | `-m scripts.agent real2sim check_real2sim_policy_pairs` | [已合并 · wheel_checks.py](real2sim/wheel_checks.py) |
| `scripts.agent.real2sim.check_real2sim_wheel_response` | `-m scripts.agent real2sim check_real2sim_wheel_response` | [独立 · check_real2sim_wheel_response.py](real2sim/check_real2sim_wheel_response.py) |
| `scripts.agent.real2sim.check_repaired_fit_repeatability` | `-m scripts.agent real2sim check_repaired_fit_repeatability` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.check_seal_coordinate_gpu` | `-m scripts.agent real2sim check_seal_coordinate_gpu` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.check_shared_wheel_response` | `-m scripts.agent real2sim check_shared_wheel_response` | [已合并 · wheel_checks.py](real2sim/wheel_checks.py) |
| `scripts.agent.real2sim.check_small_high_capture` | `-m scripts.agent real2sim check_small_high_capture` | [独立 · check_small_high_capture.py](real2sim/check_small_high_capture.py) |
| `scripts.agent.real2sim.check_training_loop_integration` | `-m scripts.agent real2sim check_training_loop_integration` | [独立 · check_training_loop_integration.py](real2sim/check_training_loop_integration.py) |
| `scripts.agent.real2sim.check_usb_pd_short_windows` | `-m scripts.agent real2sim check_usb_pd_short_windows` | [独立 · check_usb_pd_short_windows.py](real2sim/check_usb_pd_short_windows.py) |
| `scripts.agent.real2sim.check_usb_wheel_response` | `-m scripts.agent real2sim check_usb_wheel_response` | [已合并 · wheel_checks.py](real2sim/wheel_checks.py) |
| `scripts.agent.real2sim.check_wheel_odometry` | `-m scripts.agent real2sim check_wheel_odometry` | [已合并 · wheel_checks.py](real2sim/wheel_checks.py) |
| `scripts.agent.real2sim.collect_static_leg_grid` | `-m scripts.agent real2sim collect_static_leg_grid` | [独立 · collect_static_leg_grid.py](real2sim/collect_static_leg_grid.py) |
| `scripts.agent.real2sim.compare_calibrated_leg_replays` | `-m scripts.agent real2sim compare_calibrated_leg_replays` | [已合并 · leg_comparison.py](real2sim/leg_comparison.py) |
| `scripts.agent.real2sim.compare_h7_measured_start` | `-m scripts.agent real2sim compare_h7_measured_start` | [独立 · compare_h7_measured_start.py](real2sim/compare_h7_measured_start.py) |
| `scripts.agent.real2sim.compare_high_length_response_6838` | `-m scripts.agent real2sim compare_high_length_response_6838` | [独立 · compare_high_length_response_6838.py](real2sim/compare_high_length_response_6838.py) |
| `scripts.agent.real2sim.compare_huananhu_structure` | `-m scripts.agent real2sim compare_huananhu_structure` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.compare_leg_direction_pairs` | `-m scripts.agent real2sim compare_leg_direction_pairs` | [已合并 · leg_comparison.py](real2sim/leg_comparison.py) |
| `scripts.agent.real2sim.compare_leg_extension_support` | `-m scripts.agent real2sim compare_leg_extension_support` | [已合并 · leg_comparison.py](real2sim/leg_comparison.py) |
| `scripts.agent.real2sim.compare_leg_loop_replays` | `-m scripts.agent real2sim compare_leg_loop_replays` | [已合并 · leg_comparison.py](real2sim/leg_comparison.py) |
| `scripts.agent.real2sim.control_leg_pose_gpu` | `-m scripts.agent real2sim control_leg_pose_gpu` | [独立 · control_leg_pose_gpu.py](real2sim/control_leg_pose_gpu.py) |
| `scripts.agent.real2sim.diagnose_antishake4000_log` | `-m scripts.agent real2sim diagnose_antishake4000_log` | [独立 · diagnose_antishake4000_log.py](real2sim/diagnose_antishake4000_log.py) |
| `scripts.agent.real2sim.diagnose_leg_base_motion` | `-m scripts.agent real2sim diagnose_leg_base_motion` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_leg_breakaway` | `-m scripts.agent real2sim diagnose_leg_breakaway` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_leg_common_load` | `-m scripts.agent real2sim diagnose_leg_common_load` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_leg_extension_support` | `-m scripts.agent real2sim diagnose_leg_extension_support` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_leg_input_rank` | `-m scripts.agent real2sim diagnose_leg_input_rank` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_leg_loop_failure` | `-m scripts.agent real2sim diagnose_leg_loop_failure` | [独立 · diagnose_leg_loop_failure.py](real2sim/diagnose_leg_loop_failure.py) |
| `scripts.agent.real2sim.diagnose_leg_no_spring_gpu` | `-m scripts.agent real2sim diagnose_leg_no_spring_gpu` | [独立 · diagnose_leg_no_spring_gpu.py](real2sim/diagnose_leg_no_spring_gpu.py) |
| `scripts.agent.real2sim.diagnose_leg_resistance` | `-m scripts.agent real2sim diagnose_leg_resistance` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_leg_solver_repeatability` | `-m scripts.agent real2sim diagnose_leg_solver_repeatability` | [已合并 · leg_comparison.py](real2sim/leg_comparison.py) |
| `scripts.agent.real2sim.diagnose_parking_085hz_mechanism` | `-m scripts.agent real2sim diagnose_parking_085hz_mechanism` | [独立 · diagnose_parking_085hz_mechanism.py](real2sim/diagnose_parking_085hz_mechanism.py) |
| `scripts.agent.real2sim.diagnose_repaired_fit_balance` | `-m scripts.agent real2sim diagnose_repaired_fit_balance` | [已合并 · load_diagnostics.py](real2sim/load_diagnostics.py) |
| `scripts.agent.real2sim.diagnose_sysid3000_log` | `-m scripts.agent real2sim diagnose_sysid3000_log` | [独立 · diagnose_sysid3000_log.py](real2sim/diagnose_sysid3000_log.py) |
| `scripts.agent.real2sim.extend_leg_response_inputs` | `-m scripts.agent real2sim extend_leg_response_inputs` | [已合并 · response_inputs.py](real2sim/response_inputs.py) |
| `scripts.agent.real2sim.finalize_leg_repaired_pool` | `-m scripts.agent real2sim finalize_leg_repaired_pool` | [已合并 · candidate_selection.py](real2sim/candidate_selection.py) |
| `scripts.agent.real2sim.fit_bilateral_swing_output` | `-m scripts.agent real2sim fit_bilateral_swing_output` | [独立 · fit_bilateral_swing_output.py](real2sim/fit_bilateral_swing_output.py) |
| `scripts.agent.real2sim.fit_empirical_joint_load` | `-m scripts.agent real2sim fit_empirical_joint_load` | [独立 · fit_empirical_joint_load.py](real2sim/fit_empirical_joint_load.py) |
| `scripts.agent.real2sim.fit_free_spring_joint_response` | `-m scripts.agent real2sim fit_free_spring_joint_response` | [独立 · fit_free_spring_joint_response.py](real2sim/fit_free_spring_joint_response.py) |
| `scripts.agent.real2sim.fit_h7_b_zero_from_cad` | `-m scripts.agent real2sim fit_h7_b_zero_from_cad` | [独立 · fit_h7_b_zero_from_cad.py](real2sim/fit_h7_b_zero_from_cad.py) |
| `scripts.agent.real2sim.fit_leg_inverse_curve` | `-m scripts.agent real2sim fit_leg_inverse_curve` | [独立 · fit_leg_inverse_curve.py](real2sim/fit_leg_inverse_curve.py) |
| `scripts.agent.real2sim.fit_leg_inverse_hysteresis` | `-m scripts.agent real2sim fit_leg_inverse_hysteresis` | [独立 · fit_leg_inverse_hysteresis.py](real2sim/fit_leg_inverse_hysteresis.py) |
| `scripts.agent.real2sim.fit_leg_inverse_load_friction` | `-m scripts.agent real2sim fit_leg_inverse_load_friction` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.fit_leg_length_response` | `-m scripts.agent real2sim fit_leg_length_response` | [独立 · fit_leg_length_response.py](real2sim/fit_leg_length_response.py) |
| `scripts.agent.real2sim.fit_leg_load_potential` | `-m scripts.agent real2sim fit_leg_load_potential` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.fit_leg_mass_load` | `-m scripts.agent real2sim fit_leg_mass_load` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.fit_leg_repaired_loop` | `-m scripts.agent real2sim fit_leg_repaired_loop` | [独立 · fit_leg_repaired_loop.py](real2sim/fit_leg_repaired_loop.py) |
| `scripts.agent.real2sim.fit_leg_response_gpu` | `-m scripts.agent real2sim fit_leg_response_gpu` | [独立 · fit_leg_response_gpu.py](real2sim/fit_leg_response_gpu.py) |
| `scripts.agent.real2sim.fit_leg_seal_memory` | `-m scripts.agent real2sim fit_leg_seal_memory` | [已合并 · memory_fitting.py](real2sim/memory_fitting.py) |
| `scripts.agent.real2sim.fit_leg_static_capacity` | `-m scripts.agent real2sim fit_leg_static_capacity` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.fit_pace2_suspended` | `-m scripts.agent real2sim fit_pace2_suspended` | [独立 · fit_pace2_suspended.py](real2sim/fit_pace2_suspended.py) |
| `scripts.agent.real2sim.fit_pace_precheck_load` | `-m scripts.agent real2sim fit_pace_precheck_load` | [已合并 · pace_reports.py](real2sim/pace_reports.py) |
| `scripts.agent.real2sim.fit_static_spring_unbounded` | `-m scripts.agent real2sim fit_static_spring_unbounded` | [已合并 · sweep_fitting.py](real2sim/sweep_fitting.py) |
| `scripts.agent.real2sim.fit_static_sweep_directions` | `-m scripts.agent real2sim fit_static_sweep_directions` | [已合并 · sweep_fitting.py](real2sim/sweep_fitting.py) |
| `scripts.agent.real2sim.fit_usb_pd_physics` | `-m scripts.agent real2sim fit_usb_pd_physics` | [独立 · fit_usb_pd_physics.py](real2sim/fit_usb_pd_physics.py) |
| `scripts.agent.real2sim.id_walk6838_pace_0_prepare` | `-m scripts.agent real2sim id_walk6838_pace_0_prepare` | [独立 · id_walk6838_pace_0_prepare.py](real2sim/id_walk6838_pace_0_prepare.py) |
| `scripts.agent.real2sim.id_walk6838_pace_1_precheck` | `-m scripts.agent real2sim id_walk6838_pace_1_precheck` | [独立 · id_walk6838_pace_1_precheck.py](real2sim/id_walk6838_pace_1_precheck.py) |
| `scripts.agent.real2sim.id_walk6838_pace_2_baseline` | `-m scripts.agent real2sim id_walk6838_pace_2_baseline` | [独立 · id_walk6838_pace_2_baseline.py](real2sim/id_walk6838_pace_2_baseline.py) |
| `scripts.agent.real2sim.id_walk6838_pace_3_fit` | `-m scripts.agent real2sim id_walk6838_pace_3_fit` | [独立 · id_walk6838_pace_3_fit.py](real2sim/id_walk6838_pace_3_fit.py) |
| `scripts.agent.real2sim.id_walk6838_pace_4_validate` | `-m scripts.agent real2sim id_walk6838_pace_4_validate` | [独立 · id_walk6838_pace_4_validate.py](real2sim/id_walk6838_pace_4_validate.py) |
| `scripts.agent.real2sim.identify_bilateral_swing` | `-m scripts.agent real2sim identify_bilateral_swing` | [独立 · identify_bilateral_swing.py](real2sim/identify_bilateral_swing.py) |
| `scripts.agent.real2sim.identify_length_response_load` | `-m scripts.agent real2sim identify_length_response_load` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.inspect_leg_gpu_constraints` | `-m scripts.agent real2sim inspect_leg_gpu_constraints` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.inspect_live_leg_capture` | `-m scripts.agent real2sim inspect_live_leg_capture` | [独立 · inspect_live_leg_capture.py](real2sim/inspect_live_leg_capture.py) |
| `scripts.agent.real2sim.inspect_pose_rc_transition` | `-m scripts.agent real2sim inspect_pose_rc_transition` | [独立 · inspect_pose_rc_transition.py](real2sim/inspect_pose_rc_transition.py) |
| `scripts.agent.real2sim.localize_usb_response_onset` | `-m scripts.agent real2sim localize_usb_response_onset` | [已合并 · usb_response.py](real2sim/usb_response.py) |
| `scripts.agent.real2sim.measure_video_leg_motion` | `-m scripts.agent real2sim measure_video_leg_motion` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.pace2_020rad` | `-m scripts.agent real2sim pace2_020rad` | [独立 · pace2_020rad.py](real2sim/pace2_020rad.py) |
| `scripts.agent.real2sim.pace2_020rad_fit` | `-m scripts.agent real2sim pace2_020rad_fit` | [独立 · pace2_020rad_fit.py](real2sim/pace2_020rad_fit.py) |
| `scripts.agent.real2sim.pace2_020rad_report` | `-m scripts.agent real2sim pace2_020rad_report` | [已合并 · pace_reports.py](real2sim/pace_reports.py) |
| `scripts.agent.real2sim.pace2_020rad_validate` | `-m scripts.agent real2sim pace2_020rad_validate` | [独立 · pace2_020rad_validate.py](real2sim/pace2_020rad_validate.py) |
| `scripts.agent.real2sim.pace2_16seg_0_audit` | `-m scripts.agent real2sim pace2_16seg_0_audit` | [独立 · pace2_16seg_0_audit.py](real2sim/pace2_16seg_0_audit.py) |
| `scripts.agent.real2sim.pace2_16seg_1_snr_and_delay` | `-m scripts.agent real2sim pace2_16seg_1_snr_and_delay` | [独立 · pace2_16seg_1_snr_and_delay.py](real2sim/pace2_16seg_1_snr_and_delay.py) |
| `scripts.agent.real2sim.pace2_16seg_2_baseline` | `-m scripts.agent real2sim pace2_16seg_2_baseline` | [独立 · pace2_16seg_2_baseline.py](real2sim/pace2_16seg_2_baseline.py) |
| `scripts.agent.real2sim.pace2_16seg_3_fit` | `-m scripts.agent real2sim pace2_16seg_3_fit` | [已合并 · pace_segments.py](real2sim/pace_segments.py) |
| `scripts.agent.real2sim.pace2_16seg_4_validate` | `-m scripts.agent real2sim pace2_16seg_4_validate` | [已合并 · pace_segments.py](real2sim/pace_segments.py) |
| `scripts.agent.real2sim.plot_low_speed_wheel_pitch_sysid` | `-m scripts.agent real2sim plot_low_speed_wheel_pitch_sysid` | [独立 · plot_low_speed_wheel_pitch_sysid.py](real2sim/plot_low_speed_wheel_pitch_sysid.py) |
| `scripts.agent.real2sim.precheck_pace2_pd20d1` | `-m scripts.agent real2sim precheck_pace2_pd20d1` | [独立 · precheck_pace2_pd20d1.py](real2sim/precheck_pace2_pd20d1.py) |
| `scripts.agent.real2sim.precheck_pace_capture` | `-m scripts.agent real2sim precheck_pace_capture` | [独立 · precheck_pace_capture.py](real2sim/precheck_pace_capture.py) |
| `scripts.agent.real2sim.precheck_right_leg_pose` | `-m scripts.agent real2sim precheck_right_leg_pose` | [独立 · precheck_right_leg_pose.py](real2sim/precheck_right_leg_pose.py) |
| `scripts.agent.real2sim.prepare_leg_memory_history` | `-m scripts.agent real2sim prepare_leg_memory_history` | [已合并 · response_inputs.py](real2sim/response_inputs.py) |
| `scripts.agent.real2sim.prepare_leg_supported_stribeck` | `-m scripts.agent real2sim prepare_leg_supported_stribeck` | [已合并 · response_inputs.py](real2sim/response_inputs.py) |
| `scripts.agent.real2sim.prepare_leg_visual_comparison` | `-m scripts.agent real2sim prepare_leg_visual_comparison` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.prepare_length_response_fit` | `-m scripts.agent real2sim prepare_length_response_fit` | [已合并 · response_inputs.py](real2sim/response_inputs.py) |
| `scripts.agent.real2sim.prepare_pace_capture` | `-m scripts.agent real2sim prepare_pace_capture` | [独立 · prepare_pace_capture.py](real2sim/prepare_pace_capture.py) |
| `scripts.agent.real2sim.prepare_single_leg_pose_load` | `-m scripts.agent real2sim prepare_single_leg_pose_load` | [已合并 · response_inputs.py](real2sim/response_inputs.py) |
| `scripts.agent.real2sim.preplay_low_speed_wheel_pitch_sysid` | `-m scripts.agent real2sim preplay_low_speed_wheel_pitch_sysid` | [独立 · preplay_low_speed_wheel_pitch_sysid.py](real2sim/preplay_low_speed_wheel_pitch_sysid.py) |
| `scripts.agent.real2sim.probe_feedback_oscillation` | `-m scripts.agent real2sim probe_feedback_oscillation` | [独立 · probe_feedback_oscillation.py](real2sim/probe_feedback_oscillation.py) |
| `scripts.agent.real2sim.probe_static_load_allocation` | `-m scripts.agent real2sim probe_static_load_allocation` | [已合并 · static_loads.py](real2sim/static_loads.py) |
| `scripts.agent.real2sim.probe_stribeck_roll_shake` | `-m scripts.agent real2sim probe_stribeck_roll_shake` | [独立 · probe_stribeck_roll_shake.py](real2sim/probe_stribeck_roll_shake.py) |
| `scripts.agent.real2sim.probe_usb_torque_alignment` | `-m scripts.agent real2sim probe_usb_torque_alignment` | [已合并 · usb_response.py](real2sim/usb_response.py) |
| `scripts.agent.real2sim.probe_video_leg_parameters` | `-m scripts.agent real2sim probe_video_leg_parameters` | [独立 · probe_video_leg_parameters.py](real2sim/probe_video_leg_parameters.py) |
| `scripts.agent.real2sim.refine_leg_history_memory` | `-m scripts.agent real2sim refine_leg_history_memory` | [已合并 · memory_fitting.py](real2sim/memory_fitting.py) |
| `scripts.agent.real2sim.refine_leg_response` | `-m scripts.agent real2sim refine_leg_response` | [已合并 · response_search.py](real2sim/response_search.py) |
| `scripts.agent.real2sim.refine_leg_response_elastic` | `-m scripts.agent real2sim refine_leg_response_elastic` | [已合并 · response_search.py](real2sim/response_search.py) |
| `scripts.agent.real2sim.refine_leg_response_joint` | `-m scripts.agent real2sim refine_leg_response_joint` | [独立 · refine_leg_response_joint.py](real2sim/refine_leg_response_joint.py) |
| `scripts.agent.real2sim.refine_leg_static_capacity` | `-m scripts.agent real2sim refine_leg_static_capacity` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.refine_length_response_fit` | `-m scripts.agent real2sim refine_length_response_fit` | [已合并 · response_search.py](real2sim/response_search.py) |
| `scripts.agent.real2sim.refine_nonlinear_spring` | `-m scripts.agent real2sim refine_nonlinear_spring` | [独立 · refine_nonlinear_spring.py](real2sim/refine_nonlinear_spring.py) |
| `scripts.agent.real2sim.refit_joint_from_static_sweep` | `-m scripts.agent real2sim refit_joint_from_static_sweep` | [独立 · refit_joint_from_static_sweep.py](real2sim/refit_joint_from_static_sweep.py) |
| `scripts.agent.real2sim.refit_leg_canonical_pool` | `-m scripts.agent real2sim refit_leg_canonical_pool` | [已合并 · candidate_selection.py](real2sim/candidate_selection.py) |
| `scripts.agent.real2sim.refit_leg_ordered_pool` | `-m scripts.agent real2sim refit_leg_ordered_pool` | [已合并 · candidate_selection.py](real2sim/candidate_selection.py) |
| `scripts.agent.real2sim.refit_pace_gas_spring` | `-m scripts.agent real2sim refit_pace_gas_spring` | [独立 · refit_pace_gas_spring.py](real2sim/refit_pace_gas_spring.py) |
| `scripts.agent.real2sim.render_body_leg_comparison` | `-m scripts.agent real2sim render_body_leg_comparison` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.render_h7_zero_command` | `-m scripts.agent real2sim render_h7_zero_command` | [独立 · render_h7_zero_command.py](real2sim/render_h7_zero_command.py) |
| `scripts.agent.real2sim.render_real_vs_sim_video` | `-m scripts.agent real2sim render_real_vs_sim_video` | [独立 · render_real_vs_sim_video.py](real2sim/render_real_vs_sim_video.py) |
| `scripts.agent.real2sim.render_shared_feedback` | `-m scripts.agent real2sim render_shared_feedback` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.render_usb_joint_error` | `-m scripts.agent real2sim render_usb_joint_error` | [已合并 · usb_response.py](real2sim/usb_response.py) |
| `scripts.agent.real2sim.render_video_leg_probe` | `-m scripts.agent real2sim render_video_leg_probe` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.replay_antishake4000_parking` | `-m scripts.agent real2sim replay_antishake4000_parking` | [独立 · replay_antishake4000_parking.py](real2sim/replay_antishake4000_parking.py) |
| `scripts.agent.real2sim.replay_bilateral_swing_reduced_gpu` | `-m scripts.agent real2sim replay_bilateral_swing_reduced_gpu` | [独立 · replay_bilateral_swing_reduced_gpu.py](real2sim/replay_bilateral_swing_reduced_gpu.py) |
| `scripts.agent.real2sim.replay_leg_test_gpu` | `-m scripts.agent real2sim replay_leg_test_gpu` | [独立 · replay_leg_test_gpu.py](real2sim/replay_leg_test_gpu.py) |
| `scripts.agent.real2sim.replay_length_response_gpu` | `-m scripts.agent real2sim replay_length_response_gpu` | [独立 · replay_length_response_gpu.py](real2sim/replay_length_response_gpu.py) |
| `scripts.agent.real2sim.replay_mechanical_wheels` | `-m scripts.agent real2sim replay_mechanical_wheels` | [独立 · replay_mechanical_wheels.py](real2sim/replay_mechanical_wheels.py) |
| `scripts.agent.real2sim.replay_pace_capture_gpu` | `-m scripts.agent real2sim replay_pace_capture_gpu` | [独立 · replay_pace_capture_gpu.py](real2sim/replay_pace_capture_gpu.py) |
| `scripts.agent.real2sim.replay_usb_closed_loop` | `-m scripts.agent real2sim replay_usb_closed_loop` | [独立 · replay_usb_closed_loop.py](real2sim/replay_usb_closed_loop.py) |
| `scripts.agent.real2sim.replay_usb_pd_targets` | `-m scripts.agent real2sim replay_usb_pd_targets` | [独立 · replay_usb_pd_targets.py](real2sim/replay_usb_pd_targets.py) |
| `scripts.agent.real2sim.report_bilateral_swing` | `-m scripts.agent real2sim report_bilateral_swing` | [独立 · report_bilateral_swing.py](real2sim/report_bilateral_swing.py) |
| `scripts.agent.real2sim.report_body_leg_reproduction` | `-m scripts.agent real2sim report_body_leg_reproduction` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.report_fixed_h7_calibration` | `-m scripts.agent real2sim report_fixed_h7_calibration` | [独立 · report_fixed_h7_calibration.py](real2sim/report_fixed_h7_calibration.py) |
| `scripts.agent.real2sim.report_gas_gravity_refit` | `-m scripts.agent real2sim report_gas_gravity_refit` | [已合并 · spring_reports.py](real2sim/spring_reports.py) |
| `scripts.agent.real2sim.report_h7_boundary_return` | `-m scripts.agent real2sim report_h7_boundary_return` | [已合并 · h7_capture_checks.py](real2sim/h7_capture_checks.py) |
| `scripts.agent.real2sim.report_h7_joint_endpoint` | `-m scripts.agent real2sim report_h7_joint_endpoint` | [独立 · report_h7_joint_endpoint.py](real2sim/report_h7_joint_endpoint.py) |
| `scripts.agent.real2sim.report_leg_length_response` | `-m scripts.agent real2sim report_leg_length_response` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_leg_loop_failure` | `-m scripts.agent real2sim report_leg_loop_failure` | [独立 · report_leg_loop_failure.py](real2sim/report_leg_loop_failure.py) |
| `scripts.agent.real2sim.report_leg_no_spring` | `-m scripts.agent real2sim report_leg_no_spring` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_leg_pose_response` | `-m scripts.agent real2sim report_leg_pose_response` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_leg_repaired_fit` | `-m scripts.agent real2sim report_leg_repaired_fit` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_leg_response_alignment` | `-m scripts.agent real2sim report_leg_response_alignment` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_leg_response_joint` | `-m scripts.agent real2sim report_leg_response_joint` | [独立 · report_leg_response_joint.py](real2sim/report_leg_response_joint.py) |
| `scripts.agent.real2sim.report_leg_response_refit` | `-m scripts.agent real2sim report_leg_response_refit` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_leg_test_trial` | `-m scripts.agent real2sim report_leg_test_trial` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.report_leg_validation_trial` | `-m scripts.agent real2sim report_leg_validation_trial` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.report_length_only_smooth` | `-m scripts.agent real2sim report_length_only_smooth` | [已合并 · spring_reports.py](real2sim/spring_reports.py) |
| `scripts.agent.real2sim.report_length_response_fit` | `-m scripts.agent real2sim report_length_response_fit` | [独立 · report_length_response_fit.py](real2sim/report_length_response_fit.py) |
| `scripts.agent.real2sim.report_mechanical_replacement` | `-m scripts.agent real2sim report_mechanical_replacement` | [已合并 · spring_reports.py](real2sim/spring_reports.py) |
| `scripts.agent.real2sim.report_motor_spectrum` | `-m scripts.agent real2sim report_motor_spectrum` | [已合并 · usb_spectra.py](real2sim/usb_spectra.py) |
| `scripts.agent.real2sim.report_nonlinear_spring_trial` | `-m scripts.agent real2sim report_nonlinear_spring_trial` | [已合并 · spring_reports.py](real2sim/spring_reports.py) |
| `scripts.agent.real2sim.report_pace_capture_replay` | `-m scripts.agent real2sim report_pace_capture_replay` | [已合并 · pace_reports.py](real2sim/pace_reports.py) |
| `scripts.agent.real2sim.report_pace_lowfreq_fit` | `-m scripts.agent real2sim report_pace_lowfreq_fit` | [已合并 · pace_reports.py](real2sim/pace_reports.py) |
| `scripts.agent.real2sim.report_pace_precheck` | `-m scripts.agent real2sim report_pace_precheck` | [已合并 · pace_reports.py](real2sim/pace_reports.py) |
| `scripts.agent.real2sim.report_partial_leg_response` | `-m scripts.agent real2sim report_partial_leg_response` | [已合并 · leg_reports.py](real2sim/leg_reports.py) |
| `scripts.agent.real2sim.report_pd_feedback` | `-m scripts.agent real2sim report_pd_feedback` | [已合并 · usb_spectra.py](real2sim/usb_spectra.py) |
| `scripts.agent.real2sim.report_right_leg_pose` | `-m scripts.agent real2sim report_right_leg_pose` | [已合并 · pose_reports.py](real2sim/pose_reports.py) |
| `scripts.agent.real2sim.report_right_pose_tracking` | `-m scripts.agent real2sim report_right_pose_tracking` | [已合并 · pose_reports.py](real2sim/pose_reports.py) |
| `scripts.agent.real2sim.report_small_high_validation` | `-m scripts.agent real2sim report_small_high_validation` | [已合并 · capture_audit.py](real2sim/capture_audit.py) |
| `scripts.agent.real2sim.report_static_constrained_joint_refit` | `-m scripts.agent real2sim report_static_constrained_joint_refit` | [已合并 · sweep_fitting.py](real2sim/sweep_fitting.py) |
| `scripts.agent.real2sim.report_video_leg_reproduction` | `-m scripts.agent real2sim report_video_leg_reproduction` | [独立 · report_video_leg_reproduction.py](real2sim/report_video_leg_reproduction.py) |
| `scripts.agent.real2sim.report_wheel_motor_response` | `-m scripts.agent real2sim report_wheel_motor_response` | [独立 · report_wheel_motor_response.py](real2sim/report_wheel_motor_response.py) |
| `scripts.agent.real2sim.reproduce_high_length_6838` | `-m scripts.agent real2sim reproduce_high_length_6838` | [独立 · reproduce_high_length_6838.py](real2sim/reproduce_high_length_6838.py) |
| `scripts.agent.real2sim.seed_nonlinear_spring` | `-m scripts.agent real2sim seed_nonlinear_spring` | [独立 · seed_nonlinear_spring.py](real2sim/seed_nonlinear_spring.py) |
| `scripts.agent.real2sim.seed_total_length_load` | `-m scripts.agent real2sim seed_total_length_load` | [已合并 · load_fitting.py](real2sim/load_fitting.py) |
| `scripts.agent.real2sim.select_leg_ordered_best` | `-m scripts.agent real2sim select_leg_ordered_best` | [已合并 · candidate_selection.py](real2sim/candidate_selection.py) |
| `scripts.agent.real2sim.select_leg_response_candidate` | `-m scripts.agent real2sim select_leg_response_candidate` | [已合并 · response_search.py](real2sim/response_search.py) |
| `scripts.agent.real2sim.summarize_length_torque_relation` | `-m scripts.agent real2sim summarize_length_torque_relation` | [独立 · summarize_length_torque_relation.py](real2sim/summarize_length_torque_relation.py) |
| `scripts.agent.real2sim.summarize_usb_wheel_mechanics` | `-m scripts.agent real2sim summarize_usb_wheel_mechanics` | [已合并 · usb_response.py](real2sim/usb_response.py) |
| `scripts.agent.real2sim.sysid_1710_actuator` | `-m scripts.agent real2sim sysid_1710_actuator` | [独立 · sysid_1710_actuator.py](real2sim/sysid_1710_actuator.py) |
| `scripts.agent.real2sim.sysid_1710_search` | `-m scripts.agent real2sim sysid_1710_search` | [独立 · sysid_1710_search.py](real2sim/sysid_1710_search.py) |
| `scripts.agent.real2sim.sysid_1710_validate` | `-m scripts.agent real2sim sysid_1710_validate` | [独立 · sysid_1710_validate.py](real2sim/sysid_1710_validate.py) |
| `scripts.agent.real2sim.trace_high_length_onset_6838` | `-m scripts.agent real2sim trace_high_length_onset_6838` | [独立 · trace_high_length_onset_6838.py](real2sim/trace_high_length_onset_6838.py) |
| `scripts.agent.real2sim.unified_offline_sysid_hip_spring` | `-m scripts.agent real2sim unified_offline_sysid_hip_spring` | [独立 · unified_offline_sysid_hip_spring.py](real2sim/unified_offline_sysid_hip_spring.py) |
| `scripts.agent.real2sim.unified_offline_sysid_sensors_limits` | `-m scripts.agent real2sim unified_offline_sysid_sensors_limits` | [独立 · unified_offline_sysid_sensors_limits.py](real2sim/unified_offline_sysid_sensors_limits.py) |
| `scripts.agent.real2sim.unified_offline_sysid_wheel` | `-m scripts.agent real2sim unified_offline_sysid_wheel` | [独立 · unified_offline_sysid_wheel.py](real2sim/unified_offline_sysid_wheel.py) |
| `scripts.agent.real2sim.validate_leg_response_gpu` | `-m scripts.agent real2sim validate_leg_response_gpu` | [独立 · validate_leg_response_gpu.py](real2sim/validate_leg_response_gpu.py) |
| `scripts.agent.real2sim.validate_sysid_on_a0dr100_3000` | `-m scripts.agent real2sim validate_sysid_on_a0dr100_3000` | [独立 · validate_sysid_on_a0dr100_3000.py](real2sim/validate_sysid_on_a0dr100_3000.py) |
| `scripts.agent.real2sim.validate_three_real_logs_closed_loop` | `-m scripts.agent real2sim validate_three_real_logs_closed_loop` | [独立 · validate_three_real_logs_closed_loop.py](real2sim/validate_three_real_logs_closed_loop.py) |
| `scripts.agent.real2sim.validate_usb_physics` | `-m scripts.agent real2sim validate_usb_physics` | [独立 · validate_usb_physics.py](real2sim/validate_usb_physics.py) |
| `scripts.agent.real2sim.view_h7_joint_limits` | `-m scripts.agent real2sim view_h7_joint_limits` | [独立 · view_h7_joint_limits.py](real2sim/view_h7_joint_limits.py) |
| `scripts.agent.real2sim.view_leg_capture_status` | `-m scripts.agent real2sim view_leg_capture_status` | [独立 · view_leg_capture_status.py](real2sim/view_leg_capture_status.py) |
| `scripts.agent.real2sim.view_leg_pose_control` | `-m scripts.agent real2sim view_leg_pose_control` | [已合并 · kinematic_checks.py](real2sim/kinematic_checks.py) |
| `scripts.agent.real2sim.view_leg_visual_comparison` | `-m scripts.agent real2sim view_leg_visual_comparison` | [已合并 · video_analysis.py](real2sim/video_analysis.py) |
| `scripts.agent.real2sim.view_length_fit_policy` | `-m scripts.agent real2sim view_length_fit_policy` | [已合并 · fit_checks.py](real2sim/fit_checks.py) |
| `scripts.agent.real2sim.view_length_response_fit` | `-m scripts.agent real2sim view_length_response_fit` | [已合并 · pose_reports.py](real2sim/pose_reports.py) |
| `scripts.agent.real2sim.view_usb_pd_logs` | `-m scripts.agent real2sim view_usb_pd_logs` | [独立 · view_usb_pd_logs.py](real2sim/view_usb_pd_logs.py) |
| `scripts.agent.real2sim.view_walk6838_20261204_pose` | `-m scripts.agent real2sim view_walk6838_20261204_pose` | [独立 · view_walk6838_20261204_pose.py](real2sim/view_walk6838_20261204_pose.py) |
| `scripts.agent.real2sim.watch_right_pose_trial` | `-m scripts.agent real2sim watch_right_pose_trial` | [独立 · watch_right_pose_trial.py](real2sim/watch_right_pose_trial.py) |
| `scripts.agent.real2sim.write_leg_fit_handoff` | `-m scripts.agent real2sim write_leg_fit_handoff` | [独立 · write_leg_fit_handoff.py](real2sim/write_leg_fit_handoff.py) |

## root

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.assess_chuanliantui_supermimic` | `-m scripts.agent root assess_chuanliantui_supermimic` | [独立 · assess_chuanliantui_supermimic.py](assess_chuanliantui_supermimic.py) |
| `scripts.agent.check_all_old_car_plant` | `-m scripts.agent root check_all_old_car_plant` | [独立 · check_all_old_car_plant.py](check_all_old_car_plant.py) |
| `scripts.agent.check_fudan_com_hip_response` | `-m scripts.agent root check_fudan_com_hip_response` | [独立 · check_fudan_com_hip_response.py](check_fudan_com_hip_response.py) |
| `scripts.agent.check_fudan_real_car_training_plant` | `-m scripts.agent root check_fudan_real_car_training_plant` | [独立 · check_fudan_real_car_training_plant.py](check_fudan_real_car_training_plant.py) |
| `scripts.agent.check_supermimic_v13_continuation` | `-m scripts.agent root check_supermimic_v13_continuation` | [独立 · check_supermimic_v13_continuation.py](check_supermimic_v13_continuation.py) |
| `scripts.agent.compare_supermimic_behavior` | `-m scripts.agent root compare_supermimic_behavior` | [独立 · compare_supermimic_behavior.py](compare_supermimic_behavior.py) |
| `scripts.agent.export_h7_height1999` | `-m scripts.agent root export_h7_height1999` | [独立 · export_h7_height1999.py](export_h7_height1999.py) |
| `scripts.agent.report_supermimic_v13_continuation` | `-m scripts.agent root report_supermimic_v13_continuation` | [独立 · report_supermimic_v13_continuation.py](report_supermimic_v13_continuation.py) |
| `scripts.agent.report_supermimic_v13_count_budget` | `-m scripts.agent root report_supermimic_v13_count_budget` | [独立 · report_supermimic_v13_count_budget.py](report_supermimic_v13_count_budget.py) |
| `scripts.agent.train_supermimic_v13_continuation` | `-m scripts.agent root train_supermimic_v13_continuation` | [独立 · train_supermimic_v13_continuation.py](train_supermimic_v13_continuation.py) |

## shared

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.shared.check_leg_armature_default` | `-m scripts.agent shared check_leg_armature_default` | [独立 · check_leg_armature_default.py](shared/check_leg_armature_default.py) |

## supermimic

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.supermimic.analyze_v13_history_data` | `-m scripts.agent supermimic analyze_v13_history_data` | [已合并 · v13_diagnostics.py](supermimic/v13_diagnostics.py) |
| `scripts.agent.supermimic.analyze_v13_response_mechanism` | `-m scripts.agent supermimic analyze_v13_response_mechanism` | [独立 · analyze_v13_response_mechanism.py](supermimic/analyze_v13_response_mechanism.py) |
| `scripts.agent.supermimic.assess_chuanliantui_supermimic` | `-m scripts.agent supermimic assess_chuanliantui_supermimic` | [独立 · assess_chuanliantui_supermimic.py](supermimic/assess_chuanliantui_supermimic.py) |
| `scripts.agent.supermimic.audit_supermimic_stability_controls` | `-m scripts.agent supermimic audit_supermimic_stability_controls` | [已合并 · v13_diagnostics.py](supermimic/v13_diagnostics.py) |
| `scripts.agent.supermimic.audit_v13_action_failure_timing` | `-m scripts.agent supermimic audit_v13_action_failure_timing` | [已合并 · v13_diagnostics.py](supermimic/v13_diagnostics.py) |
| `scripts.agent.supermimic.audit_v13_v5_trial` | `-m scripts.agent supermimic audit_v13_v5_trial` | [已合并 · v13_trials.py](supermimic/v13_trials.py) |
| `scripts.agent.supermimic.check_chuanliantui_supermimic` | `-m scripts.agent supermimic check_chuanliantui_supermimic` | [独立 · check_chuanliantui_supermimic.py](supermimic/check_chuanliantui_supermimic.py) |
| `scripts.agent.supermimic.check_supermimic_action_clamp` | `-m scripts.agent supermimic check_supermimic_action_clamp` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.check_supermimic_alternating` | `-m scripts.agent supermimic check_supermimic_alternating` | [独立 · check_supermimic_alternating.py](supermimic/check_supermimic_alternating.py) |
| `scripts.agent.supermimic.check_supermimic_analytic_auxiliaries` | `-m scripts.agent supermimic check_supermimic_analytic_auxiliaries` | [独立 · check_supermimic_analytic_auxiliaries.py](supermimic/check_supermimic_analytic_auxiliaries.py) |
| `scripts.agent.supermimic.check_supermimic_bptt` | `-m scripts.agent supermimic check_supermimic_bptt` | [独立 · check_supermimic_bptt.py](supermimic/check_supermimic_bptt.py) |
| `scripts.agent.supermimic.check_supermimic_contact_inputs` | `-m scripts.agent supermimic check_supermimic_contact_inputs` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.check_supermimic_control_endpoint` | `-m scripts.agent supermimic check_supermimic_control_endpoint` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.check_supermimic_heading_inputs` | `-m scripts.agent supermimic check_supermimic_heading_inputs` | [独立 · check_supermimic_heading_inputs.py](supermimic/check_supermimic_heading_inputs.py) |
| `scripts.agent.supermimic.check_supermimic_imagination_clamp` | `-m scripts.agent supermimic check_supermimic_imagination_clamp` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.check_supermimic_loss_scaling` | `-m scripts.agent supermimic check_supermimic_loss_scaling` | [独立 · check_supermimic_loss_scaling.py](supermimic/check_supermimic_loss_scaling.py) |
| `scripts.agent.supermimic.check_supermimic_motion` | `-m scripts.agent supermimic check_supermimic_motion` | [独立 · check_supermimic_motion.py](supermimic/check_supermimic_motion.py) |
| `scripts.agent.supermimic.check_supermimic_motion_retrain` | `-m scripts.agent supermimic check_supermimic_motion_retrain` | [独立 · check_supermimic_motion_retrain.py](supermimic/check_supermimic_motion_retrain.py) |
| `scripts.agent.supermimic.check_supermimic_no_history` | `-m scripts.agent supermimic check_supermimic_no_history` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.check_supermimic_training` | `-m scripts.agent supermimic check_supermimic_training` | [独立 · check_supermimic_training.py](supermimic/check_supermimic_training.py) |
| `scripts.agent.supermimic.check_supermimic_v11_world_only` | `-m scripts.agent supermimic check_supermimic_v11_world_only` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.check_supermimic_world_only` | `-m scripts.agent supermimic check_supermimic_world_only` | [独立 · check_supermimic_world_only.py](supermimic/check_supermimic_world_only.py) |
| `scripts.agent.supermimic.check_v13_r3_postprocess` | `-m scripts.agent supermimic check_v13_r3_postprocess` | [已合并 · v13_diagnostics.py](supermimic/v13_diagnostics.py) |
| `scripts.agent.supermimic.check_v13_v5_direct_response` | `-m scripts.agent supermimic check_v13_v5_direct_response` | [已合并 · v13_trials.py](supermimic/v13_trials.py) |
| `scripts.agent.supermimic.check_v13_v5_training_conditions` | `-m scripts.agent supermimic check_v13_v5_training_conditions` | [独立 · check_v13_v5_training_conditions.py](supermimic/check_v13_v5_training_conditions.py) |
| `scripts.agent.supermimic.check_v13_wheel_inputs` | `-m scripts.agent supermimic check_v13_wheel_inputs` | [独立 · check_v13_wheel_inputs.py](supermimic/check_v13_wheel_inputs.py) |
| `scripts.agent.supermimic.check_v13_world_repair` | `-m scripts.agent supermimic check_v13_world_repair` | [独立 · check_v13_world_repair.py](supermimic/check_v13_world_repair.py) |
| `scripts.agent.supermimic.compare_supermimic_behavior` | `-m scripts.agent supermimic compare_supermimic_behavior` | [独立 · compare_supermimic_behavior.py](supermimic/compare_supermimic_behavior.py) |
| `scripts.agent.supermimic.compare_supermimic_prediction_progress` | `-m scripts.agent supermimic compare_supermimic_prediction_progress` | [独立 · compare_supermimic_prediction_progress.py](supermimic/compare_supermimic_prediction_progress.py) |
| `scripts.agent.supermimic.diagnose_supermimic_rollout_drift` | `-m scripts.agent supermimic diagnose_supermimic_rollout_drift` | [独立 · diagnose_supermimic_rollout_drift.py](supermimic/diagnose_supermimic_rollout_drift.py) |
| `scripts.agent.supermimic.diagnose_v13_collapse` | `-m scripts.agent supermimic diagnose_v13_collapse` | [独立 · diagnose_v13_collapse.py](supermimic/diagnose_v13_collapse.py) |
| `scripts.agent.supermimic.diagnose_v13_v5_response` | `-m scripts.agent supermimic diagnose_v13_v5_response` | [独立 · diagnose_v13_v5_response.py](supermimic/diagnose_v13_v5_response.py) |
| `scripts.agent.supermimic.diagnose_v13_wheel_response` | `-m scripts.agent supermimic diagnose_v13_wheel_response` | [独立 · diagnose_v13_wheel_response.py](supermimic/diagnose_v13_wheel_response.py) |
| `scripts.agent.supermimic.probe_supermimic_action_gradient` | `-m scripts.agent supermimic probe_supermimic_action_gradient` | [独立 · probe_supermimic_action_gradient.py](supermimic/probe_supermimic_action_gradient.py) |
| `scripts.agent.supermimic.probe_supermimic_contact_encoding` | `-m scripts.agent supermimic probe_supermimic_contact_encoding` | [已合并 · model_checks.py](supermimic/model_checks.py) |
| `scripts.agent.supermimic.record_supermimic_physical_prediction` | `-m scripts.agent supermimic record_supermimic_physical_prediction` | [独立 · record_supermimic_physical_prediction.py](supermimic/record_supermimic_physical_prediction.py) |
| `scripts.agent.supermimic.render_chuanliantui_supermimic` | `-m scripts.agent supermimic render_chuanliantui_supermimic` | [独立 · render_chuanliantui_supermimic.py](supermimic/render_chuanliantui_supermimic.py) |
| `scripts.agent.supermimic.repair_v13_v5_response` | `-m scripts.agent supermimic repair_v13_v5_response` | [独立 · repair_v13_v5_response.py](supermimic/repair_v13_v5_response.py) |
| `scripts.agent.supermimic.report_v13_collapse` | `-m scripts.agent supermimic report_v13_collapse` | [已合并 · v13_diagnostics.py](supermimic/v13_diagnostics.py) |
| `scripts.agent.supermimic.report_v13_v5_response_repair` | `-m scripts.agent supermimic report_v13_v5_response_repair` | [独立 · report_v13_v5_response_repair.py](supermimic/report_v13_v5_response_repair.py) |
| `scripts.agent.supermimic.report_v13_v5_training_conditions` | `-m scripts.agent supermimic report_v13_v5_training_conditions` | [已合并 · v13_trials.py](supermimic/v13_trials.py) |
| `scripts.agent.supermimic.report_v13_v5_trial` | `-m scripts.agent supermimic report_v13_v5_trial` | [已合并 · v13_trials.py](supermimic/v13_trials.py) |
| `scripts.agent.supermimic.report_v13_wheel_response` | `-m scripts.agent supermimic report_v13_wheel_response` | [独立 · report_v13_wheel_response.py](supermimic/report_v13_wheel_response.py) |
| `scripts.agent.supermimic.score_supermimic_motion` | `-m scripts.agent supermimic score_supermimic_motion` | [独立 · score_supermimic_motion.py](supermimic/score_supermimic_motion.py) |
| `scripts.agent.supermimic.score_supermimic_motion_retrain` | `-m scripts.agent supermimic score_supermimic_motion_retrain` | [独立 · score_supermimic_motion_retrain.py](supermimic/score_supermimic_motion_retrain.py) |
| `scripts.agent.supermimic.score_supermimic_physical_prediction` | `-m scripts.agent supermimic score_supermimic_physical_prediction` | [独立 · score_supermimic_physical_prediction.py](supermimic/score_supermimic_physical_prediction.py) |
| `scripts.agent.supermimic.score_supermimic_prediction` | `-m scripts.agent supermimic score_supermimic_prediction` | [独立 · score_supermimic_prediction.py](supermimic/score_supermimic_prediction.py) |
| `scripts.agent.supermimic.score_supermimic_prediction_details` | `-m scripts.agent supermimic score_supermimic_prediction_details` | [独立 · score_supermimic_prediction_details.py](supermimic/score_supermimic_prediction_details.py) |
| `scripts.agent.supermimic.score_supermimic_v11_paired_prediction` | `-m scripts.agent supermimic score_supermimic_v11_paired_prediction` | [独立 · score_supermimic_v11_paired_prediction.py](supermimic/score_supermimic_v11_paired_prediction.py) |
| `scripts.agent.supermimic.score_v13_v5_repair_horizons` | `-m scripts.agent supermimic score_v13_v5_repair_horizons` | [独立 · score_v13_v5_repair_horizons.py](supermimic/score_v13_v5_repair_horizons.py) |

## urdf

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.urdf.check_001_knee_stops` | `-m scripts.agent urdf check_001_knee_stops` | [已合并 · geometry_checks.py](urdf/geometry_checks.py) |
| `scripts.agent.urdf.check_001_rest_limits` | `-m scripts.agent urdf check_001_rest_limits` | [已合并 · geometry_checks.py](urdf/geometry_checks.py) |
| `scripts.agent.urdf.check_777` | `-m scripts.agent urdf check_777` | [已合并 · geometry_checks.py](urdf/geometry_checks.py) |
| `scripts.agent.urdf.check_base_inertia` | `-m scripts.agent urdf check_base_inertia` | [已合并 · geometry_checks.py](urdf/geometry_checks.py) |
| `scripts.agent.urdf.check_lefr_front_clearance` | `-m scripts.agent urdf check_lefr_front_clearance` | [已合并 · geometry_checks.py](urdf/geometry_checks.py) |

## wheelleg_2027

| 原模块 | 新命令 | 维护位置 |
|---|---|---|
| `scripts.agent.wheelleg_2027.analyze_no_spring` | `-m scripts.agent wheelleg_2027 analyze_no_spring` | [独立 · analyze_no_spring.py](wheelleg_2027/analyze_no_spring.py) |
| `scripts.agent.wheelleg_2027.analyze_raw_spring_logs` | `-m scripts.agent wheelleg_2027 analyze_raw_spring_logs` | [已合并 · spring_measurements.py](wheelleg_2027/spring_measurements.py) |
| `scripts.agent.wheelleg_2027.analyze_spring_handoff` | `-m scripts.agent wheelleg_2027 analyze_spring_handoff` | [独立 · analyze_spring_handoff.py](wheelleg_2027/analyze_spring_handoff.py) |
| `scripts.agent.wheelleg_2027.apply_cad_base` | `-m scripts.agent wheelleg_2027 apply_cad_base` | [独立 · apply_cad_base.py](wheelleg_2027/apply_cad_base.py) |
| `scripts.agent.wheelleg_2027.check` | `-m scripts.agent wheelleg_2027 check` | [独立 · check.py](wheelleg_2027/check.py) |
| `scripts.agent.wheelleg_2027.check_mass` | `-m scripts.agent wheelleg_2027 check_mass` | [已合并 · cad_checks.py](wheelleg_2027/cad_checks.py) |
| `scripts.agent.wheelleg_2027.check_migration` | `-m scripts.agent wheelleg_2027 check_migration` | [独立 · check_migration.py](wheelleg_2027/check_migration.py) |
| `scripts.agent.wheelleg_2027.check_pace_210mm_sweep` | `-m scripts.agent wheelleg_2027 check_pace_210mm_sweep` | [独立 · check_pace_210mm_sweep.py](wheelleg_2027/check_pace_210mm_sweep.py) |
| `scripts.agent.wheelleg_2027.check_spring_lookup` | `-m scripts.agent wheelleg_2027 check_spring_lookup` | [已合并 · cad_checks.py](wheelleg_2027/cad_checks.py) |
| `scripts.agent.wheelleg_2027.check_train_entry` | `-m scripts.agent wheelleg_2027 check_train_entry` | [独立 · check_train_entry.py](wheelleg_2027/check_train_entry.py) |
| `scripts.agent.wheelleg_2027.closed_loop_hold` | `-m scripts.agent wheelleg_2027 closed_loop_hold` | [独立 · closed_loop_hold.py](wheelleg_2027/closed_loop_hold.py) |
| `scripts.agent.wheelleg_2027.closed_loop_no_spring` | `-m scripts.agent wheelleg_2027 closed_loop_no_spring` | [已合并 · no_spring_analysis.py](wheelleg_2027/no_spring_analysis.py) |
| `scripts.agent.wheelleg_2027.compare_sides` | `-m scripts.agent wheelleg_2027 compare_sides` | [已合并 · cad_checks.py](wheelleg_2027/cad_checks.py) |
| `scripts.agent.wheelleg_2027.compare_spring_resistance` | `-m scripts.agent wheelleg_2027 compare_spring_resistance` | [独立 · compare_spring_resistance.py](wheelleg_2027/compare_spring_resistance.py) |
| `scripts.agent.wheelleg_2027.diagnose_no_spring_motion` | `-m scripts.agent wheelleg_2027 diagnose_no_spring_motion` | [已合并 · no_spring_analysis.py](wheelleg_2027/no_spring_analysis.py) |
| `scripts.agent.wheelleg_2027.evaluate_spring_lookup` | `-m scripts.agent wheelleg_2027 evaluate_spring_lookup` | [独立 · evaluate_spring_lookup.py](wheelleg_2027/evaluate_spring_lookup.py) |
| `scripts.agent.wheelleg_2027.fit_directional_no_spring` | `-m scripts.agent wheelleg_2027 fit_directional_no_spring` | [已合并 · no_spring_analysis.py](wheelleg_2027/no_spring_analysis.py) |
| `scripts.agent.wheelleg_2027.fit_pace_40nm` | `-m scripts.agent wheelleg_2027 fit_pace_40nm` | [独立 · fit_pace_40nm.py](wheelleg_2027/fit_pace_40nm.py) |
| `scripts.agent.wheelleg_2027.fit_static_spring` | `-m scripts.agent wheelleg_2027 fit_static_spring` | [独立 · fit_static_spring.py](wheelleg_2027/fit_static_spring.py) |
| `scripts.agent.wheelleg_2027.fit_stiction_no_spring` | `-m scripts.agent wheelleg_2027 fit_stiction_no_spring` | [已合并 · no_spring_analysis.py](wheelleg_2027/no_spring_analysis.py) |
| `scripts.agent.wheelleg_2027.friction_hold` | `-m scripts.agent wheelleg_2027 friction_hold` | [独立 · friction_hold.py](wheelleg_2027/friction_hold.py) |
| `scripts.agent.wheelleg_2027.hold_torque_trend` | `-m scripts.agent wheelleg_2027 hold_torque_trend` | [独立 · hold_torque_trend.py](wheelleg_2027/hold_torque_trend.py) |
| `scripts.agent.wheelleg_2027.mirror_right_inertia` | `-m scripts.agent wheelleg_2027 mirror_right_inertia` | [独立 · mirror_right_inertia.py](wheelleg_2027/mirror_right_inertia.py) |
| `scripts.agent.wheelleg_2027.plot_length_torque` | `-m scripts.agent wheelleg_2027 plot_length_torque` | [已合并 · spring_measurements.py](wheelleg_2027/spring_measurements.py) |
| `scripts.agent.wheelleg_2027.prepare_pace_40nm` | `-m scripts.agent wheelleg_2027 prepare_pace_40nm` | [独立 · prepare_pace_40nm.py](wheelleg_2027/prepare_pace_40nm.py) |
| `scripts.agent.wheelleg_2027.prepare_spring_lookup` | `-m scripts.agent wheelleg_2027 prepare_spring_lookup` | [独立 · prepare_spring_lookup.py](wheelleg_2027/prepare_spring_lookup.py) |
| `scripts.agent.wheelleg_2027.refine_hold_memory` | `-m scripts.agent wheelleg_2027 refine_hold_memory` | [独立 · refine_hold_memory.py](wheelleg_2027/refine_hold_memory.py) |
| `scripts.agent.wheelleg_2027.refit_extension_assist` | `-m scripts.agent wheelleg_2027 refit_extension_assist` | [独立 · refit_extension_assist.py](wheelleg_2027/refit_extension_assist.py) |
| `scripts.agent.wheelleg_2027.release_static_hold` | `-m scripts.agent wheelleg_2027 release_static_hold` | [独立 · release_static_hold.py](wheelleg_2027/release_static_hold.py) |
| `scripts.agent.wheelleg_2027.replay_firmware_no_spring` | `-m scripts.agent wheelleg_2027 replay_firmware_no_spring` | [独立 · replay_firmware_no_spring.py](wheelleg_2027/replay_firmware_no_spring.py) |
| `scripts.agent.wheelleg_2027.replay_no_spring` | `-m scripts.agent wheelleg_2027 replay_no_spring` | [独立 · replay_no_spring.py](wheelleg_2027/replay_no_spring.py) |
| `scripts.agent.wheelleg_2027.replay_spring_log` | `-m scripts.agent wheelleg_2027 replay_spring_log` | [独立 · replay_spring_log.py](wheelleg_2027/replay_spring_log.py) |
| `scripts.agent.wheelleg_2027.report_pace_40nm` | `-m scripts.agent wheelleg_2027 report_pace_40nm` | [已合并 · spring_measurements.py](wheelleg_2027/spring_measurements.py) |
| `scripts.agent.wheelleg_2027.show_static_lookup` | `-m scripts.agent wheelleg_2027 show_static_lookup` | [独立 · show_static_lookup.py](wheelleg_2027/show_static_lookup.py) |
| `scripts.agent.wheelleg_2027.smooth_spring_replay` | `-m scripts.agent wheelleg_2027 smooth_spring_replay` | [独立 · smooth_spring_replay.py](wheelleg_2027/smooth_spring_replay.py) |
| `scripts.agent.wheelleg_2027.sweep_no_spring_dynamics` | `-m scripts.agent wheelleg_2027 sweep_no_spring_dynamics` | [已合并 · no_spring_analysis.py](wheelleg_2027/no_spring_analysis.py) |
| `scripts.agent.wheelleg_2027.validate_adopted_spring_resistance` | `-m scripts.agent wheelleg_2027 validate_adopted_spring_resistance` | [独立 · validate_adopted_spring_resistance.py](wheelleg_2027/validate_adopted_spring_resistance.py) |
| `scripts.agent.wheelleg_2027.validate_holding_profile` | `-m scripts.agent wheelleg_2027 validate_holding_profile` | [独立 · validate_holding_profile.py](wheelleg_2027/validate_holding_profile.py) |
| `scripts.agent.wheelleg_2027.verify_bilateral_extension` | `-m scripts.agent wheelleg_2027 verify_bilateral_extension` | [已合并 · cad_checks.py](wheelleg_2027/cad_checks.py) |
