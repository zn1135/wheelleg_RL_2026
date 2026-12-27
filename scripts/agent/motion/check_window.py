"""Offline regression checks for fixed-window GPU recordings, never training or stepping physics."""
import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.playback import flat
from ct_mjlab.playback.cli import assess, matched_case, select_cases
from ct_mjlab.playback.plant import sha, verified_assets
from ct_mjlab.playback.viewer import trial_limits
from ct_mjlab.playback.walking import WALK, WALKS, Walk, flat_cases
from scripts.agent.fudan_ppo_walk.replay_rendering import pose_ticks
from .acceptance import canonical_sample, compare_baseline


def rejected(fn, *args):
    try:
        fn(*args)
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError('Expected rejection')


def verify_physics(directory, protocol):
    import mujoco

    model = mujoco.MjModel.from_binary_path(str(directory/'model.mjb'))
    actual = protocol['actual']
    timing = actual['control_timing']
    if (actual['randomized'] or actual['observation_noise'] or
            model.opt.timestep != timing['physics_dt'] or timing['physics_dt'] != protocol['physics_dt']
            or timing['policy_dt'] != protocol['policy_dt']):
        raise ValueError('Fixed scene or control timing differs from the recorded model')
    # 跳跃场景的横杆也有质量，只计算 robot/ 下的刚体。
    bodies = [i for i in range(model.nbody) if model.body(i).name.startswith('robot/')]
    mass = model.body_mass[bodies].sum()
    expected = protocol['assets'].get('total_mass_kg', mass)
    with np.load(directory/'initial.npz', allow_pickle=False) as state:
        measured = state['body_mass'][..., bodies].sum(axis=-1)
        if (not bodies or not np.allclose([mass, actual['mass_kg']], expected, rtol=0., atol=1e-4)
                or not np.allclose(measured, expected, rtol=0., atol=1e-4)):
            raise ValueError('Robot mass differs between the model, reset state and report')
        if 'direct_can' in protocol['assets']:
            from ct_mjlab.envs.chuanliantui.direct_can import TIMING, TASKS
            assert protocol['task'] in (*TASKS,'supermimic_walk6000') and protocol['assets']['direct_can']==TIMING
            assert actual['sensor_delay_ms']==TIMING['feedback_ms'] and actual['action_delay_ms']==5.
            assert state['sensor_delay'].shape==(len(state['action_delay']),7)
            for name in ('delay','tau'):
                assert np.allclose(actual['hip_'+name+'_ms'],TIMING['hip_torque_'+name+'_ms']*2)
        delays = {'delay':'wheel_action_delay_ms'} if 'delay' in state else {
            'action_delay':'action_delay_ms', 'sensor_delay':'sensor_delay_ms'}
        for field, key in delays.items():
            recorded_ms = state[field]*model.opt.timestep*1000
            if not np.allclose(recorded_ms, actual[key], rtol=0., atol=1e-6):
                raise ValueError(f'Recorded {key} differs from the reset state')


def verify_report(path, result):
    saved = json.loads(path.read_text())
    if saved.get('stop_decel_profile') != result.get('stop_decel_profile'):
        raise ValueError('Automatic brake profile differs from the recording')
    if saved.get('stop_decel_m_s2') != result.get('stop_decel_m_s2'):
        raise ValueError('Stop deceleration differs from the recording')
    for key in ('task','iterations','checkpoint_sha256','cohort_sha256','assets','actual',
                'validation_backend','mode','total','technical_passed','window_passed'):
        if saved[key] != result[key]:
            raise ValueError(f'{path}: report differs from the recording in {key}')
    for old, new in zip(saved['samples'], result['samples'], strict=True):
        for key in ('sample_id','case','trajectory_sha256','passed'):
            if old[key] != new[key]:
                raise ValueError(f'{path}: sample differs from the recording in {key}')
    video = saved.get('video')
    mp4 = path.with_name('replay.mp4')
    if video is None and not mp4.exists():
        return
    sample, = result['samples']
    if (not video or video['sample_id'] != sample['sample_id'] or
            video['trajectory_sha256'] != sample['trajectory_sha256'] or video['sha256'] != sha(mp4)
            or not np.isclose(video['duration_s'], sample['elapsed_s'], rtol=0., atol=1e-7)):
        raise ValueError(f'{path}: replay does not correspond to this trajectory')
    import imageio.v2 as imageio
    with imageio.get_reader(mp4) as reader:
        fps = reader.get_meta_data()['fps']
        if (fps != video['fps'] or reader.count_frames() != video['frames']
                or video['frames'] != max(1, round(sample['elapsed_s']*fps))):
            raise ValueError(f'{path}: replay frame rate or duration differs from the recording')


def verify_auto_brake(trace, protocol, result):
    from ct_mjlab.supermimic_walk6000.terrain_policy import AUTO_STOP_PROFILE
    version = protocol['stop_decel_profile']
    assert version==result['stop_decel_profile'] and version in ('direct-height-stop-v1', AUTO_STOP_PROFILE)
    assert 'stop_decel_m_s2' not in protocol
    cmd = trace['commands']
    est = trace['brake_height_m']
    rolling = trace['brake_rolling_m_s']
    v = trace['internal_vx']
    previous = np.r_[np.float32(0.),v[:-1]]
    # 按策略收到的逐拍输入重算，保留原始的外部停车指令和评分时段。
    assert est.shape==rolling.shape==v.shape==(len(cmd),)
    assert np.isfinite(est).all() and np.isfinite(rolling).all()
    h = cmd[:,2]
    rate = np.clip(1.75+32.*np.clip(.35-np.maximum(h,est),0.,.06)+.9*(np.abs(previous)-1.25),.9,4.)
    hold = np.clip((h-.30)/.04,0.,1.)*np.clip(-1.4*rolling-.10,-.12,.12)
    idle = (cmd[:,0]==0.) & (cmd[:,1]==0.)
    assert np.all(h>=.26) and not cmd[:,1].any()
    if version==AUTO_STOP_PROFILE:
        # 逐拍重建轮速滤波和停车积分。行驶状态使用原速度误差，停车时只计入低速残差。
        avg = integral = np.float32(0.)
        for i, speed in enumerate(rolling):
            slow = abs(previous[i])<=.15
            if idle[i]:
                if not slow:
                    integral = np.float32(0.)
                elif abs(avg)<.08:
                    integral = np.clip(integral-.01*avg,-.12,.12)
                hold[i] = np.clip(hold[i]+integral,-.15,.15)
            avg += .15*(speed-avg)
            if not idle[i]:
                if slow or abs(cmd[i,0])<=.05:
                    integral = np.float32(0.)
                if abs(cmd[i,0])>.05 and abs(v[i]-avg)<.23 and abs(v[i]-cmd[i,0])<.02:
                    integral = np.clip(integral+.004*np.clip(v[i]-avg,-.08,.08),-.15,.15)
    target = np.where(idle,hold,cmd[:,0])
    increment = np.where(idle,rate*.01,np.where(np.abs(cmd[:,0])<=.5,.012,.020))
    np.testing.assert_allclose(trace['brake_limit_m_s2'],rate,rtol=0.,atol=2.e-5)
    np.testing.assert_allclose(trace['brake_target_m_s'],target,rtol=0.,atol=2.e-6)
    np.testing.assert_allclose(v,previous+np.clip(target-previous,-increment,increment),rtol=0.,atol=2.e-6)


def verify_demo(directory, protocol, result):
    item, = protocol['samples']
    case = item['case']
    dt = protocol['policy_dt']
    with np.load(directory/'traces'/(case['id']+'.npz'), allow_pickle=False) as data:
        trace = dict(data)
    if case['id'] == 'brake':
        assert protocol['task'] == 'supermimic_walk6000' and 'direct_can' in protocol['assets']
        rate = protocol.get('stop_decel_m_s2', 1.2)
        assert rate in (1.2, 3., 4.) and result.get('stop_decel_m_s2', 1.2) == rate
        # 单独核对进入停车后的限幅。低于 25 cm 时，最后几拍还会叠加低位制动补偿。
        start = round(case['segments'][-1]['start'] / dt)
        v = trace['internal_vx'].astype(float)
        assert len(v) == len(trace['commands']) and np.isfinite(v).all()
        if 'stop_decel_profile' in protocol:
            verify_auto_brake(trace,protocol,result)
        elif len(v)>start:
            assert np.isclose(v[start-1], case['segments'][1]['command'][0], atol=1.e-5)
            if case['segments'][-1]['command'][2] >= .25:
                expected = np.maximum(0., v[start-1]-rate*dt*np.arange(1,len(v)-start+1))
                np.testing.assert_allclose(v[start:], expected, atol=1.e-5, rtol=0.)
            assert np.abs(np.diff(v[start-1:])).max() <= rate*dt+1.e-6
    assert np.allclose(trace['time'][pose_ticks(trace)], trace['qpos_time'], atol=1e-7, rtol=0.)
    for k, cmd in enumerate(trace.get('requested_commands', trace['commands'])):
        assert np.allclose(cmd, flat.targets([case], k, dt)[0], atol=1e-6, rtol=0)
    if not result['samples'][0]['complete']:
        # 失稳时只校验终止前的真实指令，不能把截短的行程当作刹停。
        assert case['id']=='brake' and trace['terminated'][-1] and not result['window_passed']
        assert not flat.command_check(case, trace, dt)
        return
    assert flat.command_check(case, trace, dt)
    if 'vx_accel_limit' in case:
        assert case['vx_accel_limit'] == protocol['actual']['vx_accel_limit']
        vx = trace['commands'][:,0].astype(float)
        assert np.abs(np.diff(vx,prepend=0.)).max() <= case['vx_accel_limit']*dt
        assert not flat.command_check(case, {k:v for k,v in trace.items() if k!='requested_commands'},dt)
        wrong = trace['requested_commands'].copy()
        wrong[0,0] += .01
        assert not flat.command_check(case, dict(trace,requested_commands=wrong),dt)
    wrong = trace['commands'].copy()
    wrong[1, 2] += .01
    assert not flat.command_check(case, dict(trace, commands=wrong), dt)
    shortened = dict(trace, time=trace['time'][:-1])
    assert not canonical_sample(item, shortened, tracking_tail_s=1.)['passed']
    invalid = trace['linear_body'].copy()
    invalid[1, 0] = np.nan
    assert not canonical_sample(item, dict(trace, linear_body=invalid), tracking_tail_s=1.)['passed']
    assert not result['technical_thresholds_met'] and not result['full_task_accepted']
    if protocol['task'] == WALK:
        run = SimpleNamespace(task=WALK, speed=2.5, heights=[.19,.205,.22], cases=flat_cases([.19,.205,.22],2.5,2.))
        args = SimpleNamespace(case=None, suite=False, height=None, speed=None)
        default = select_cases(run, args)
        assert len(default) == 1 and default[0]['id']=='demo'
        args.speed, args.height = 1., .21
        assert all(abs(s['command'][0]) <= 1. and s['command'][2] == .21
                   for s in select_cases(run, args)[0]['segments'])
        assert default == select_cases(run, SimpleNamespace(case=None, suite=False, height=None, speed=None))
        args.height = .31
        rejected(select_cases, run, args)
        args.speed, args.height, args.suite = None, None, True
        cases = select_cases(run, args)
        assert len(cases)==47 and all(c['id']!='demo' for c in cases)


def verify_velocity_ramp():
    """Exercise real command delivery and history with a nonphysical reset fixture."""
    from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT
    from scripts.agent.fudan_ppo_walk.reset_v2_fixture import fixture

    run = Walk.__new__(Walk)
    run.env = fixture(1,RESET_CONTRACT)
    run.cfg, run.dt, run.device = run.env.cfg, .01, 'cpu'
    run.course, run.policy, run.vx_accel_limit = False, None, 4.
    case = dict(id='ramp',vx_accel_limit=4.,duration=2.56,segments=[
        dict(start=0.,duration=.64,command=[2.5,3.,.22]),
        dict(start=.64,duration=.64,command=[0.,0.,.22]),
        dict(start=1.28,duration=.64,command=[-2.5,-3.,.19]),
        dict(start=1.92,duration=.64,command=[2.5,0.,.19])])
    run.reset([case])
    assert run.env.history[:,6::25].eq(0.).all()
    requested, delivered = [], []
    for tick in range(256):
        run.command(flat.targets([case],tick,run.dt))
        assert torch.equal(run.obs[:,6:9],run.env.history[:,-19:-16])
        requested.append(run.requested[0].tolist())
        delivered.append(run.delivered[0].tolist())
    values = np.array(delivered)
    np.testing.assert_allclose(values[[0,62,64,126,128,190,192],0],
                               [.04,2.5,2.46,0.,-.04,-2.5,-2.46],atol=1e-6,rtol=0.)
    np.testing.assert_allclose(values[:,1:],np.array(requested)[:,1:],atol=1e-6,rtol=0.)
    trace = dict(commands=values,requested_commands=np.array(requested))
    assert flat.command_check(case,trace,run.dt)
    assert not flat.command_check(case,dict(trace,commands=trace['requested_commands']),run.dt)
    run.reset([case])
    assert run.env.history[:,6::25].eq(0.).all()
    run.command([[2.5,0.,.22]])
    assert 0.03999 < float(run.delivered[0,0]) <= .04
    run.vx_accel_limit = None
    run.reset([case])
    assert float(run.delivered[0,0]) == 2.5


def verify_trial(directory, protocol):
    # 离线检查只用已经核验过的录制信息，不从附件中的路径加载策略。
    cases = [item['case'] for item in protocol['samples']]
    run = SimpleNamespace(task=protocol['task'], iteration=protocol['iterations'], assets=protocol['assets'],
                          cases=cases, speed=2.5, yaw=2., heights=[.19,.205,.22])
    case = cases[0]
    if run.task in WALKS:
        run.speed = max(abs(s['command'][0]) for s in case['segments']) or 2.5
        run.heights = [s['command'][2] for s in case['segments']]
    args = SimpleNamespace(match_recording=directory, checkpoint=None, seed=None, case=case['id'],
                           height=None, speed=None)
    with patch('ct_mjlab.playback.cli.assess'), patch('ct_mjlab.playback.cli.sha',
            return_value=protocol['checkpoint_sha256']) as digest:
        selected, _ = matched_case(run, args)
        assert selected == [case] and args.seed == protocol['seed']
        if case['id'] == 'platform_21cm_drive':
            assert args.speed == case['segments'][0]['command'][0]
            rejected(matched_case, run, SimpleNamespace(**{**vars(args), 'speed': args.speed/2}))
        if case['id'] in flat.SHORT_CASES:
            speed, yaw, height = trial_limits(run, case)
            assert speed == args.speed and height == args.height
            if case['id'] == 'demo':
                assert yaw == max(abs(s['command'][1]) for s in case['segments'])
            rejected(matched_case, run, SimpleNamespace(**{**vars(args), 'speed': speed/2}))
            rejected(matched_case, run, SimpleNamespace(**{**vars(args), 'height': height+.01}))
        digest.return_value = 'other-policy'
        rejected(matched_case, run, args)


def verify_step_drive(directory, protocol):
    """核对单级实录和直行评分边界。构造数据只测逻辑，不计入模型成绩。"""
    from ct_mjlab.playback import courses
    import mujoco

    case, recorded, _ = flat.episode(directory, protocol)
    command = case['segments'][0]['command']
    assert case['obstacle_m'] == .21 and case['measurement_s'] == 1.
    assert command[0] > 0 and command[1:] == [0., .33]
    assert np.allclose(recorded['commands'], command, rtol=0., atol=1e-6)
    assert np.allclose(recorded['requested'], command, rtol=0., atol=1e-6)
    model = mujoco.MjModel.from_binary_path(str(directory/'model.mjb'))
    with np.load(directory/'initial.npz') as initial:
        x, y = initial['qpos'][0, :2]
    # 只检查机器人所在通道的正前方，排除相邻地形。
    platform = [g for i in range(model.ngeom) if (g := model.geom(i)).bodyid[0] == model.body('terrain').id
                and abs(g.pos[1]-y) < g.size[1] and abs(g.pos[0]-g.size[0]-x-1.2) < 1e-5]
    assert len(platform) == 1 and abs(platform[0].pos[2]+platform[0].size[2]-.21) < 1e-6
    assert abs(2*platform[0].size[0]-case.get('platform_depth_m', 2.09)) < 1e-6
    assert abs(2*platform[0].size[1]-1.148) < 1e-6

    n = 1 + round(1./protocol['policy_dt'])
    trace = {k:np.ones(n, bool) for k in ('crossed', 'on_top', 'terrain_valid')}
    trace.update(fallen=np.zeros(n, bool), step_failure=np.zeros(n, bool), done=np.arange(n)==n-1,
                 commands=np.tile(command, (n,1)), requested=np.tile(command, (n,1)),
                 time=np.arange(1,n+1)*protocol['policy_dt'], qpos=np.zeros((n,7)), qvel=np.zeros((n,6)))
    trace['qpos'][:,3] = 1.
    trace['qvel'][:,0] = command[0]

    def passes(**change):
        with patch.object(flat, 'episode', return_value=(case, dict(trace, **change),
                                                        dict(failure_reasons=[]))):
            return courses.score(directory, protocol)['samples'][0]['passed']

    assert passes()
    assert not passes(crossed=np.arange(n)>0)  # 越沿后少一拍
    assert not passes(crossed=np.zeros(n, bool))
    assert not passes(on_top=~trace['done'])
    assert not passes(qvel=np.zeros_like(trace['qvel']))
    stopped = trace['commands'].copy()
    stopped[1:,0] = 0.
    assert not passes(commands=stopped, requested=stopped)


def verify(source, scratch):
    if source.name == 'acceptance.json':
        report = source
        directory = Path(json.loads(report.read_text())['source_recording'])
    else:
        directory = source
        report = directory.parent/'report'/'acceptance.json'
    p = json.loads((directory/'protocol.json').read_text())
    task = p['task']
    result = assess(directory, task)
    verify_physics(directory, p)
    verify_trial(directory, p)
    if task == 'fudan_ppo_step' and p['samples'][0]['id'] == 'platform_21cm_drive':
        verify_step_drive(directory, p)
    if report.parent.exists():
        verify_report(report, result)
    assert result['backend_verified'] and result['validation_backend'] == 'mujoco_warp_gpu'
    assert result['final_acceptance'] == 'pending_user_trial' and not result['full_task_accepted']
    assert result['total'] == len(p['samples']) and result['optimizer_updates'] == 0
    assert all(result['assets'][key] == value for key,value in verified_assets(task).items())
    assert not any(s['randomized'] for s in p['samples'])
    assert result['window_passed'] == all(r['passed'] for r in result['samples'])
    rejected(assess, directory, 'wrong_task')
    wrong_mass = copy.deepcopy(p)
    wrong_mass['actual']['mass_kg'] += 1.
    rejected(verify_physics, directory, wrong_mass)
    previous = copy.deepcopy(result)
    previous['cohort_sha256'] = 'different'
    rejected(compare_baseline, result, previous)
    if (task in WALKS and len(p['samples']) == 1 and p['samples'][0]['id'] in flat.SHORT_CASES
            and (result['samples'][0]['complete'] or p['samples'][0]['id']=='brake')):
        verify_demo(directory, p, result)
    with TemporaryDirectory(dir=scratch) as temp:
        # 只在临时目录改副本，真实录制保持原样。
        root = Path(temp)
        if report.is_file():
            wrong = json.loads(report.read_text())
            wrong['samples'][0]['trajectory_sha256'] = 'other-run'
            (root/'acceptance.json').write_text(json.dumps(wrong))
            rejected(verify_report, root/'acceptance.json', result)
            if 'video' in wrong:
                wrong['samples'][0]['trajectory_sha256'] = result['samples'][0]['trajectory_sha256']
                wrong['video']['trajectory_sha256'] = 'other-run'
                (root/'replay.mp4').symlink_to(report.with_name('replay.mp4').resolve())
                (root/'acceptance.json').write_text(json.dumps(wrong))
                rejected(verify_report, root/'acceptance.json', result)
        for name in ('model.mjb','initial.npz','traces','protocol.json'):
            (root/name).symlink_to((directory/name).resolve())
        execution = json.loads((directory/'execution.json').read_text())
        execution['validation_backend'] = 'native_cpu'
        (root/'execution.json').write_text(json.dumps(execution))
        rejected(assess, root, task)
        execution['validation_backend'] = 'mujoco_warp_gpu'
        execution['trajectory_sha256'][p['samples'][0]['id']] = 'wrong'
        (root/'execution.json').write_text(json.dumps(execution))
        rejected(assess, root, task)
    return dict(task=task, iterations=result['iterations'], cases=result['total'],
                report_checked=report.is_file(), video_checked=report.with_name('replay.mp4').is_file(),
                physics_dt_s=p['physics_dt'], window_passed=result['window_passed'])


def main():
    from scripts.agent.fudan_ppo_walk.check_parking_commands import check_commands
    from .check_acceptance import check_behavior

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True,
                        help='GPU recording directories or the acceptance.json files of separate reports')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checks = check_behavior()
    command_checks, _, _, _ = check_commands()
    verify_velocity_ramp()
    command_checks.append('walk_vx_acceleration_reset_delivery_and_history')
    rows = [verify(d, args.output) for d in args.recordings]
    report = dict(checks_passed=True, recordings=rows, physics_steps=0, optimizer_updates=0,
                  motion_checks=checks, command_checks=command_checks, historical_source_audit='separate')
    (args.output/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
