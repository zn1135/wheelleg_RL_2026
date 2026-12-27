"""Use a single fixed scene for interactive playback and recorded checks."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch

from ct_mjlab.validation import require_gpu
from . import flat
from .plant import sha
from .walking import WALKS, WALK, STAGE2, Walk

COURSES = ('fudan_ppo_step', 'fudan_ppo_jump', 'fudan_ppo_up', 'fudan_ppo_down')
INDEPENDENT = ('smp', 'bc', 'supermimic')
TASKS = (*WALKS, *COURSES, *INDEPENDENT)


def task_for(saved):
    from ct_mjlab.fudan_ppo_walk.contract import CONTRACT
    task = saved.get('task')
    if task:
        return task
    if saved.get('contract') == CONTRACT:
        return WALK
    if str(saved.get('contract', '')).startswith('walk6000-supermimic-'):
        return STAGE2
    if saved.get('algorithm_contract'):
        return 'supermimic'
    if saved.get('format') and 'actor_state_dict' in saved:
        return 'bc'
    if 'smp' in (saved.get('infos') or {}):
        return 'smp'
    raise ValueError('Unknown checkpoint type. Specify a supported trained policy, not a prior or world model.')


def build(args):
    if args.checkpoint.suffix == '.onnx':
        from .exports import read_export
        saved = read_export(args.checkpoint)
    else:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    task = task_for(saved)
    if task not in TASKS or (args.task and args.task != task):
        raise ValueError(f'Playback checkpoint belongs to {task}, requested {args.task}')
    # 未标记的历史权重默认不变。显式对照和试用同一条直连录制时才覆盖旧时序。
    direct = getattr(args, 'direct_can', False)
    brake = getattr(args, 'stop_decel', None)
    if getattr(args, 'match_recording', None):
        recorded = json.loads((args.match_recording/'protocol.json').read_text())
        direct = direct or ('direct_can' in recorded['assets'] and task in (WALK, *COURSES))
        expected = recorded.get('stop_decel_m_s2')
        if 'stop_decel_profile' in recorded:
            from ct_mjlab.supermimic_walk6000.terrain_policy import AUTO_STOP_PROFILE
            if expected is not None or recorded['stop_decel_profile'] != AUTO_STOP_PROFILE:
                raise ValueError('Incompatible automatic braking profile')
            expected = 'auto'
        if brake is not None and brake != expected:
            raise ValueError('Stop deceleration differs from the recording')
        brake = expected
    if direct and task not in (WALK, *COURSES):
        raise ValueError('--direct-can only applies to old-car Fudan policies')
    if (args.walk_checkpoint and task != 'fudan_ppo_jump') or (args.smp_prior and task != 'smp'):
        raise ValueError('The Walk companion is for Jump only. The SMP prior is for SMP only.')
    if saved.get('partial_update') or saved.get('interrupted'):
        raise ValueError('Incomplete checkpoint')
    iteration = next((saved[k] for k in ('iterations','actor_updates','iteration','iter') if k in saved), None)
    if iteration is None or iteration < 1 or saved.get('optimizer_update_counts', {}).get('actor') == 0:
        raise ValueError('Select a trained policy checkpoint')
    require_gpu(args.device)
    torch.set_num_threads(1)
    if task in WALKS:
        run = Walk(task, args.checkpoint, saved, args.device, direct_can=direct)
    elif task in COURSES:
        from .courses import Course
        run = Course(task, args, saved, direct_can=direct)
    else:
        from .independent import Independent
        run = Independent(task, args, saved)
    if brake is not None:
        if not (task == STAGE2 and run.course and run.policy.direct and brake in (3., 4., 'auto')):
            raise ValueError('--stop-decel requires a direct SuperMimic course policy and 3, 4 or auto')
        run.policy.stop_decel = brake
    run.iteration = iteration
    return run


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def collect(run, args, cases, directory, stream):
    import mujoco
    import inspect

    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sources = (Path(__file__), Path(flat.__file__), Path(__file__).with_name('plant.py'),
               Path(inspect.getfile(type(run))), Path(inspect.getfile(type(run.env))))
    protocol = dict(task=run.task, mode=flat.WINDOW, checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=sha(args.checkpoint), iterations=run.iteration, seed=args.seed,
                    sources={str(p):sha(p) for p in sources},
                    assets=run.assets, actual=run.actual, policy_dt=run.dt, physics_dt=run.physics.physics_dt,
                    samples=[dict(id=c['id'], case=c, seed=args.seed, randomized=False) for c in cases],
                    **require_gpu(args.device))
    if getattr(run, 'course', False) and run.policy.direct:
        policy_source = Path(inspect.getfile(type(run.policy)))
        protocol['sources'][str(policy_source)] = sha(policy_source)
        if run.policy.stop_decel == 'auto':
            from ct_mjlab.supermimic_walk6000.terrain_policy import AUTO_STOP_PROFILE
            protocol['stop_decel_profile'] = AUTO_STOP_PROFILE
        elif run.policy.stop_decel is not None:
            protocol['stop_decel_m_s2'] = run.policy.stop_decel
    write_json(directory/'protocol.json', protocol)
    mujoco.mj_saveModel(run.physics.sim.mj_model, str(directory/'model.mjb'))
    if run.task in WALKS:
        flat.record(run, cases, directory, stream)
    else:
        run.record(cases, directory, stream)
    write_json(directory/'execution.json', dict(validation_backend=protocol['validation_backend'],
        trajectory_sha256={c['id']:sha(directory/'traces'/(c['id']+'.npz')) for c in cases},
        model_sha256=sha(directory/'model.mjb'),
        wall_s=time.monotonic()-started, optimizer_updates=0, complete_traces=len(cases),
        protocol_sha256=sha(directory/'protocol.json'), cohort_sha256=flat.cohort(directory, protocol)))


def assess(directory, task):
    protocol = json.loads((directory/'protocol.json').read_text())
    execution = json.loads((directory/'execution.json').read_text())
    ids = [s['id'] for s in protocol['samples']]
    if (protocol['task'] != task or protocol['mode'] != flat.WINDOW or
            protocol['validation_backend'] != 'mujoco_warp_gpu' or
            execution['validation_backend'] != protocol['validation_backend'] or
            execution['optimizer_updates'] or execution['complete_traces'] != len(protocol['samples']) or
            not ids or len(set(ids)) != len(ids) or not protocol.get('sources') or
            any(s['randomized'] or s['case']['id'] != s['id'] or Path(s['id']).name != s['id']
                for s in protocol['samples']) or
            execution['protocol_sha256'] != sha(directory/'protocol.json') or
            execution.get('model_sha256') != sha(directory/'model.mjb') or
            execution.get('trajectory_sha256') != {i:sha(directory/'traces'/(i+'.npz')) for i in ids} or
            execution['cohort_sha256'] != flat.cohort(directory, protocol)):
        raise ValueError('Wrong task, incomplete or inconsistent window recording')
    if task in WALKS:
        result = flat.score(directory, protocol)
    elif task in COURSES:
        from .courses import score
        result = score(directory, protocol)
    else:
        from .independent import score
        result = score(directory, protocol)
    result.update(cohort_sha256=execution['cohort_sha256'], mode=flat.WINDOW,
                  window_passed=bool(result['total'] and result['technical_passed']==result['total']),
                  checkpoint_sha256=protocol['checkpoint_sha256'], iterations=protocol['iterations'],
                  assets=protocol['assets'], actual=protocol['actual'])
    # 固定参数有限工况不能冒充原有完整协议。
    result['technical_thresholds_met'] = False
    if 'stop_decel_m_s2' in protocol:
        result['stop_decel_m_s2'] = protocol['stop_decel_m_s2']
    if 'stop_decel_profile' in protocol:
        result['stop_decel_profile'] = protocol['stop_decel_profile']
    result['final_acceptance'] = 'pending_user_trial'
    return result


def select_cases(run, args):
    if getattr(args, 'suite', False):
        if run.task not in WALKS or args.case or args.speed is not None or args.height is not None:
            raise ValueError('--suite is the separate fixed walking matrix. Use it without case overrides.')
        return [c for c in run.cases if c['id'] not in flat.SHORT_CASES]
    case = next((c for c in run.cases if c['id'] == args.case), None) if args.case else run.cases[0]
    if case is None:
        raise ValueError('Unknown case. Run with --list-cases to see available cases.')
    case = copy.deepcopy(case)
    if case['id'] == 'platform_21cm_drive' and args.speed is not None:
        if args.height is not None or not 0 < args.speed <= 3.:
            raise ValueError('210 mm drive-through uses fixed height and a speed in (0, 3] m/s')
        case['segments'][0]['command'][0] = args.speed
        # 高速时给越沿后的 1 秒观察留出行程，保留原有低速记录的几何。
        if args.speed > 1.5:
            case['platform_depth_m'] = 4.
        return [case]
    if args.speed is not None or args.height is not None:
        if run.task not in WALKS or case['id'] not in flat.SHORT_CASES:
            raise ValueError('Use --speed/--height with demo, brake or short_stop only')
        speed = run.speed if args.speed is None else args.speed
        height = run.heights[0] if args.height is None else args.height
        if not 0 < speed <= run.speed or not min(run.heights) <= height <= max(run.heights):
            raise ValueError(f'Speed must be in (0, {run.speed}], height in [{min(run.heights)}, {max(run.heights)}]')
        for segment in case['segments']:
            vx, yaw, _ = segment['command']
            segment['command'] = [max(-speed, min(speed, vx)), yaw, height]
    if case['id'] in flat.SHORT_CASES:
        case['tracking_tail_s'] = 1.
    return [case]


def matched_case(run, args):
    """Recover the recorded task and commands without loading a model path from the recording."""
    directory = args.match_recording
    assess(directory, run.task)
    protocol = json.loads((directory/'protocol.json').read_text())
    if (protocol['checkpoint_sha256'] != sha(args.checkpoint) or protocol['iterations'] != run.iteration
            or protocol['assets'] != run.assets):
        raise ValueError('Trial policy, companion or robot assets differ from the recording')
    samples = [item for item in protocol['samples'] if not args.case or item['id'] == args.case]
    if len(samples) != 1:
        raise ValueError('Select one recorded case with --case')
    case = samples[0]['case']
    if args.seed is not None and args.seed != protocol['seed']:
        raise ValueError('Trial seed differs from the recording')
    args.seed, args.case = protocol['seed'], case['id']
    if case['id'] == 'platform_21cm_drive' and args.speed is None:
        args.speed = case['segments'][0]['command'][0]
    if case['id'] in flat.SHORT_CASES:
        from .viewer import trial_limits
        speed, _, height = trial_limits(run, case)
        if args.speed is None:
            args.speed = speed
        if args.height is None:
            args.height = height
    cases = select_cases(run, args)
    if json.loads(json.dumps(cases[0])) != case:
        raise ValueError('Trial commands, height, speed or scene differ from the recording')
    return cases, protocol


@torch.inference_mode()
def open_trial(run, cases, args, protocol, *, reset=False):
    from .plant import verify_mechanics, verify_plant
    from .viewer import view
    if reset:
        if run.task in WALKS:
            run.env.action.record_substeps = False
        run.reset(cases)
    if run.task in INDEPENDENT:
        actual = verify_mechanics(run.physics, run.assets)
        pd = run.physics.action_manager.get_term('pd')
        actual['wheel_action_delay_ms'] = int(pd.wheel_action_delay_steps[0])*run.physics.physics_dt*1000
    else:
        actual = verify_plant(run.env, run.assets)
    if (protocol['actual'] != json.loads(json.dumps({**run.actual, **actual}))
            or protocol['policy_dt'] != run.dt or protocol['physics_dt'] != run.physics.physics_dt
            or protocol['checkpoint_sha256'] != sha(args.checkpoint)):
        raise ValueError('Live trial does not match the recorded policy, robot or timing')
    for _ in view(run, cases, args, trial=True):
        pass


def score_run(run, args, directory):
    from scripts.agent.motion.acceptance import main as accept
    opts = ['--task', run.task, '--recording', str(directory), '--output', str(args.output/'report')]
    if args.baseline:
        opts.extend(['--baseline', str(args.baseline)])
    if args.video:
        opts.append('--video')
    accept(opts)


def main(command, argv):
    epilog = ('For a recorded run use accept --task TASK --recording DIR --output NEW [--video].'
              if command != 'play' else 'D restarts the scene. P pauses. Walking: arrows drive, Q/E adjust height, X stops.')
    parser = argparse.ArgumentParser(description=__doc__, epilog=epilog)
    parser.add_argument('--task', choices=TASKS, help='Check task identity; inferred from checkpoint when omitted')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path)
    if command == 'play':
        source.add_argument('--recording', type=Path, help='Replay the exact saved GPU trajectory without re-simulation')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, help='Defaults to the recorded seed or 50001')
    parser.add_argument('--case', help='A case ID from --list-cases')
    parser.add_argument('--list-cases', action='store_true')
    parser.add_argument('--direct-can', action='store_true', help='Retest an old-car Fudan checkpoint with Jetson timing')
    parser.add_argument('--stop-decel', type=lambda v: v if v == 'auto' else float(v), choices=(3.,4.,'auto'),
                        help='Direct SuperMimic stop reference limit in m/s², or auto for height feedback')
    parser.add_argument('--height', type=float, help='Walking demo height in metres')
    parser.add_argument('--speed', type=float, help='Walking demo or platform_21cm_drive speed in m/s')
    parser.add_argument('--walk-checkpoint', type=Path, help='Companion Walk for specialized maneuvers')
    parser.add_argument('--smp-prior', type=Path)
    parser.add_argument('--output', type=Path, help='New directory. In play, record and score this exact scripted run.')
    parser.add_argument('--baseline', type=Path, help='Compare the same task and initial conditions')
    parser.add_argument('--video', action='store_true', help='Render this single GPU trajectory to report/replay.mp4')
    parser.add_argument('--viewer', choices=('auto','native','viser','none'), default='auto',
                        help='Live trial after scoring. none is for diagnostics only.')
    parser.add_argument('--viser-port', type=int, default=8097)
    parser.set_defaults(seconds=None, num_envs=1, match_recording=None, suite=False)
    if command == 'play':
        parser.add_argument('--match-recording', type=Path, help='Run a live trial matching an existing GPU recording')
        parser.add_argument('--num-envs', type=int, default=1)
        parser.add_argument('--seconds', type=float)
    else:
        parser.add_argument('--suite', action='store_true', help='Optional steady walking cases instead of demo')
    args = parser.parse_args(argv)
    play = command == 'play'
    if args.match_recording and (not args.checkpoint or args.output or args.viewer == 'none'
                                or args.num_envs != 1 or args.seconds is not None):
        parser.error('--match-recording requires a checkpoint and one interactive, untimed trial')
    if (args.video or args.baseline) and not args.output:
        parser.error('Use --output with --video or --baseline')
    if play and args.recording:
        if (args.height is not None or args.speed is not None or args.num_envs != 1 or args.output
                or args.smp_prior or args.walk_checkpoint or args.direct_can or args.stop_decel is not None):
            parser.error('Saved replay uses the recorded commands, parameters and weights')
        from .viewer import replay
        return replay(args)
    if not play and not args.list_cases and args.output is None:
        parser.error('Recording requires --output <new directory>')
    if not play and args.video and args.suite:
        parser.error('Select a single --case for --video')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    run = build(args)
    if args.list_cases:
        print('\n'.join(c['id'] for c in run.cases))
        return
    if args.match_recording:
        cases, protocol = matched_case(run, args)
    else:
        if args.seed is None:
            args.seed = 50001
        cases = select_cases(run, args)
    if play:
        if args.num_envs < 1:
            parser.error('--num-envs must be positive')
        if args.output and args.num_envs != 1:
            parser.error('Window capture uses one visible robot')
        cases = [cases[0]] * args.num_envs
    try:
        run.open(cases, args.seed)
        print(json.dumps(dict(task=run.task, iterations=run.iteration, robot=run.assets['robot'],
                              case=cases[0]['id'], actual=run.actual),ensure_ascii=False), flush=True)
        if args.match_recording:
            return open_trial(run, cases, args, protocol)
        if play:
            from .viewer import view
            stream = view(run, cases, args)
            if not args.output:
                for _ in stream:
                    pass
                return
        else:
            stream = flat.scripted_steps(run, cases)
        directory = args.output / 'recording'
        try:
            collect(run, args, cases, directory, stream)
        finally:
            stream.close()
        score_run(run, args, directory)
        # 留在同一 GPU 环境里试用。手动动作不再写入已评分的轨迹。
        if args.viewer != 'none' and not args.suite and args.seconds is None:
            open_trial(run, cases, args, json.loads((directory/'protocol.json').read_text()), reset=True)
    finally:
        if getattr(run, 'physics', None) is not None:
            run.physics.close()


REASONS = {
    'tracked_vx':'前后速度', 'tracked_yaw':'转向速度', 'steady_pitch':'俯仰角',
    'stopped':'停车漂移', 'height':'高度', 'wheel_support':'双轮承重', 'complete':'记录不全',
    'command_not_delivered':'指令未完整送达', 'incomplete_or_invalid_shape':'轨迹不完整',
    'startup_contact_run':'起步连续触地', 'startup_contact_total':'起步触地过久',
    'post_startup_body_mean':'机身触地', 'final_second_attitude':'末秒姿态不稳',
    'missing_step_success':'未完成平台停车', 'not_on_platform':'未登上平台',
    'prelip_base_hit':'过沿前底盘碰撞', 'base_hit':'底盘碰撞', 'down_bottom_out':'落地触底',
    'step_failure':'台阶失败', 'missing_up_success':'未完成登顶交接', 'missing_down_success':'未完成下台交接',
    'fallen':'摔倒', 'parking':'停车', 'handoff_motion':'交接后速度或姿态', 'cruise':'巡航',
    'post_landing_motion':'落地后运动', 'invalid_pose_trace':'姿态记录缺失',
    'early_termination':'提前终止', 'terrain_invalid':'地形测量失效', 'final_wheel_balance':'末秒双轮平衡',
    'jump_terminated_or_command_missing':'跳跃提前终止或指令缺失',
}


def reasons(names):
    labels = []
    for name in names:
        if name.startswith(('tracking_segment_', 'unified_motion_segment_')):
            name = '速度、转向或姿态跟踪'
        if name.startswith('load_'):
            name = 'wheel_support'
        labels.append(REASONS.get(name, name))
    return '、'.join(dict.fromkeys(labels))


def sample_reasons(row):
    failures = []
    for name in row.get('failure_reasons', []):
        if name.startswith('unified_motion_'):
            phase = next(p for p in row['motion_phases'] if p['name'] == name[len('unified_motion_'):])
            failures.extend(phase['failed_checks'])
        elif name.startswith('tracking_segment_'):
            segment = row['segments'][int(name.split('_')[-1])]
            for field, check in [('velocity','tracked_vx'),('yaw','tracked_yaw'),('height','height')]:
                if not segment[field]['passed']:
                    failures.append(check)
        else:
            failures.append(name)
    return reasons(failures)


def window_report(result, output):
    actual = result['actual']
    timing = actual['control_timing']
    verdict = '通过' if result['window_passed'] else '未通过'
    lines = [f"# {result['task']} · 第 {result['iterations']} 轮", '',
             f"**本次仿真{verdict}**，通过 {result['technical_passed']} / {result['total']} 个工况。", '',
             f"机器人 `{result['assets']['robot']}`，质量 {actual['mass_kg']:.3f} kg。"
             f"物理步长 {timing['physics_dt']*1000:g} ms，电机控制周期 {timing['pd_dt']*1000:g} ms，"
             f"策略周期 {timing['policy_dt']*1000:g} ms。", '',
             '**用户试用待确认。** 自动评分只覆盖当前工况。请在匹配参数的实时窗口中试用，完整任务与真机表现待验证。']
    if 'stop_decel_profile' in result:
        lines += ['', '松键停车按髋角估算高度和目标高度调节减速度。实际速度和距离使用原始物理轨迹。']
    if 'stop_decel_m_s2' in result:
        lines += ['', f"松键停车的内部速度参考每秒最多降低 {result['stop_decel_m_s2']:g} m/s。"
                  "评分仍按原指令，实际车速和停车距离取自仿真轨迹。"]
    if 'vx_accel_limit' in actual:
        limit = actual['vx_accel_limit']
        lines += ['', f"前后速度指令限幅 {limit:g} m/s²，每拍变化最多 {limit*timing['policy_dt']:g} m/s。"
                  '速度误差仍按原始目标计算。轨迹中 requested_commands 为原始目标，commands 为限幅后送给策略的指令。']
    if 'video' in result:
        lines += ['', '[观看本次验收原速回放](replay.mp4)']
    if 'comparison' in result:
        comp = result['comparison']
        lines += ['', f"与第 {comp['baseline_iteration']} 轮的同一起点、同一指令比较，"
                  f"原先通过的工况丢失 {len(comp['regressed'])} 个，新增通过 {len(comp['gained'])} 个。"]
        if comp.get('lost_phases_s'):
            lines.append('原先达标、此次未达标的动作开始于 '+'、'.join(f'{t:g} 秒' for t in comp['lost_phases_s'])+'。')
    rise = result.get('rise') or {}
    if rise.get('status') == 'separate':
        lines.extend(['', f"起立单列，{'成功' if rise['recovered'] else '未成功'}。"])
    demo = (result.get('details') or {}).get('demo')
    if demo and demo['phases']:
        row = result['samples'][0]
        contact = row['body_contact']
        lines += ['', '## 连续指令', '',
                  '轨迹完整。' if demo['complete'] else '**轨迹提前终止。**']
        if contact['raw_peak_N'] > 1.:
            lines += ['', f"机身接触力在 {demo['base_peak_s']:.3f} 秒达到峰值 {contact['raw_peak_N']:.1f} N。"
                      f"起步 2 秒后，连续 20 ms 平均值最高 {contact['post_startup_mean20']['maximum_mean_N']:.1f} N，"
                      '上限 1 N。']
        lines += ['', '速度、转向和高度按「指令 → 末秒均值」显示。误差列先逐帧取绝对值再平均，'
                  '超速和欠速不会互相抵消。', '',
                  '| 开始 s | 前后 m/s | 前后误差 m/s | 转向 rad/s | 转向误差 rad/s | 高度 cm | 停车峰值 m/s | 全段俯仰峰值 ° | 末秒未达标项 |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for v in demo['phases']:
            vx, yaw, h = v['command']
            peak = f"{v['speed_tail_peak_m_s']:.3f}" if not vx and not yaw else '—'
            lines.append(f"| {v['start']:.2f} | {vx:+.2f} → {v['vx_tail_m_s']:+.3f} | "
                         f"{v['metrics']['vx_mae']:.3f} | {yaw:+.2f} → {v['yaw_tail_rad_s']:+.3f} | "
                         f"{v['metrics']['yaw_mae']:.3f} | "
                         f"{100*h:.1f} → {100*v['height_tail_m']:.1f} | {peak} | {v['pitch_peak_deg']:.2f} | "
                         f"{'通过' if v['passed'] else reasons(v['failed_checks'])} |")
        lines += ['', '每段末 1 秒的前后、转向平均绝对误差上限为 0.10 m/s 和 0.10 rad/s，'
                  '停车水平速度峰值上限 0.05 m/s，俯仰绝对值峰值上限 5°。'
                  '全段俯仰峰值含切换过程。另检查高度、双轮承重和机身接触，短动作单独统计。']
    if result['samples']:
        lines += ['', '## 工况明细', '', '| 工况 | 记录时长 s | 结果 | 失分项 |', '|---|---:|---|---|']
        for row in result['samples']:
            lines.append(f"| {row['sample_id']} | {row.get('elapsed_s',row['case']['duration']):.2f} | "
                         f"{'通过' if row['passed'] else '失败'} | {sample_reasons(row) or '—'} |")
            if len(result['samples']) == 1 and not demo and row.get('motion_phases'):
                lines += ['', '下表列出前后速度和转向速度的平均绝对误差，以及水平速度和俯仰角的峰值。', '',
                          '| 时段 | 前后误差 m/s | 转向误差 rad/s | 水平峰值 m/s | 俯仰峰值 ° | 未达标项 |',
                          '|---|---:|---:|---:|---:|---|']
                for phase in row['motion_phases']:
                    if not phase.get('metrics'):
                        continue
                    window = phase.get('window')
                    when = f'{window[0]:g}～{window[1]:g} 秒' if window else '末段'
                    vals = [phase['metrics'][k] for k in ('vx_mae','yaw_mae','horizontal_peak','pitch_peak')]
                    cells = ' | '.join('缺测' if v is None else f'{v:.3f}' for v in vals)
                    lines.append(f"| {when} | {cells} | {reasons(phase['failed_checks']) or '通过'} |")
            if 'jump' in row:
                jump = row['jump']
                lines += ['', f"越杆和落地动作{'完成' if jump['passed'] else '未完成'}。"]
                if 'post_landing_motion' in jump:
                    motion = jump['post_landing_motion']
                    lines.append('落地后巡航通过。' if motion['passed'] else
                                 '落地后巡航未通过，失分项为'+reasons(motion['failed_checks'])+'。')
    lines += ['', '[完整记录](acceptance.json)']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:7]), output/'README.md', sep='\n')
