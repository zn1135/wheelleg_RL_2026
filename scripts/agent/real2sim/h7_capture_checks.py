"""real2sim / h7 capture checks. Run with python -m scripts.agent real2sim <action>."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def analyze_h7_rl_capture():
    """Offline fault chronology from a hashed H7 recording; never opens a port.

Select by recorded receive time, retain board timestamps, and exclude older
policy/output snapshots from numeric checks. No dynamics or hardware changes.
"""
    import collections
    import re

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_huananhu as mirror
    from h7_output_capture import CaptureParser


    def identity(path):
        return {'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


    def save(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

    p = argparse.ArgumentParser(description=analyze_h7_rl_capture.__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--comparison-checkpoint', type=Path)
    args = p.parse_args()
    meta, xml, config = mirror.load_session(args.session)
    args.out.mkdir(parents=True, exist_ok=False)
    parser, clock, capture = mirror.FrameParser(), mirror.FrameClock(), CaptureParser()
    frames, times, records, packets = [], [], [], []
    for event in mirror.iter_session_events(args.session):
        at = event['t_ns'] / 1e9
        if at > args.seconds:
            break
        if event['type'] != 'data':
            if event['type'] == 'connected':
                parser.buffer.clear()
                capture.buffer.clear()
            continue
        chunk = bytes.fromhex(event['data_hex'])
        for f in parser.feed(chunk):
            if clock.accept(f):
                frames.append(f)
                times.append(at)
        for packet in capture.feed(chunk):
            packets.append(packet)
            records.extend((at, row) for row in packet['records'])
    f = np.asarray(frames)
    t = np.asarray(times)
    ticks = np.asarray([mirror.read_u32(row[8:10]) for row in f])
    board_s = ticks / 1000
    pd = ((f[:, 47].astype(int) & 2) != 0) & ((f[:, 109].astype(int) & 1) != 0)
    permitted = (f[:, 109].astype(int) & 32) != 0
    rl = f[:, 152] == 0
    active = rl & pd & permitted
    rows = []
    for at, frame in zip(t, f):
        row = dict(receive_s=float(at), board_tick_ms=mirror.read_u32(frame[8:10]),
                   mirror_sequence=mirror.read_u32(frame[6:8]), online_mask=int(frame[0]),
                   fault=int(frame[2]), state_bits=int(frame[1]), source_valid_mask=int(frame[29]))
        row.update(mirror.telemetry_row(frame))
        rows.append(row)
    with (args.out / 'telemetry.csv').open('w') as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out / 'frames.npz', frames=f, receive_s=t, board_tick_ms=ticks)

    transitions, last = [], None
    for i, frame in enumerate(f):
        key = tuple(int(frame[j]) for j in (152, 2, 109, 154, 0))
        if key != last:
            transitions.append(dict(receive_s=float(t[i]), board_tick_ms=int(ticks[i]),
                                    strategy=key[0], fault=key[1], output_flags=key[2],
                                    recovery=key[3], online_mask=key[4],
                                    motor_source_ages_ms=frame[138:144].tolist()))
        last = key
    episodes = []
    for start in np.flatnonzero(active & ~np.r_[False, active[:-1]]):
        end = start
        while end + 1 < len(f) and active[end + 1]:
            end += 1
        following = next((j for j in range(end + 1, len(f)) if int(f[j, 2]) & 4), None)
        episodes.append(dict(start_receive_s=float(t[start]), last_active_receive_s=float(t[end]),
                             start_board_tick_ms=int(ticks[start]),
                             first_motor_fault_receive_s=float(t[following]) if following else None,
                             active_to_motor_fault_ms=int(ticks[following] - ticks[start]) if following else None,
                             initial_model_pos_rad=f[start, 122:126].tolist(),
                             initial_target=f[start, 110:116].tolist(),
                             initial_firmware_torque_nm=f[start, 132:138].tolist(),
                             fault_motor_ages_ms=f[following, 138:144].tolist() if following else None))

    # Source config, rather than hand-entered gains or a different XML version.
    text = config.read_text().split('[MACHINE_ID_SMALL_WHEELLEG]')[0]
    def values(name):
        body = re.search(r'\.' + name + r'\s*=\s*\{([^}]+)\}', text).group(1)
        return np.asarray([float(x.strip().rstrip('f')) for x in body.split(',')], dtype=np.float32)
    def scalar(name):
        return np.float32(re.search(r'\.' + name + r'\s*=\s*([-\d.]+)f', text).group(1))
    nominal, reference, signs = values('nominal_pos'), values('reference_pos'), values('motor_sign')
    used = f[active, 116:122]
    order = [0, 1, 3, 4, 2, 5]
    target = np.empty((len(used), 6), dtype=np.float32)
    target[:, :4] = np.clip(nominal + scalar('pos_scale') * used[:, order[:4]],
                           reference - scalar('position_limit'), reference + scalar('position_limit'))
    target[:, 4:] = np.clip(scalar('wheel_vel_scale') * used[:, order[4:]],
                           -scalar('wheel_speed_limit'), scalar('wheel_speed_limit'))
    torque = np.empty_like(target)
    torque[:, :4] = np.clip(values('p_gains') * (target[:, :4] - f[active, 122:126])
                            - values('d_gains') * f[active, 126:130],
                            -scalar('leg_torque_limit'), scalar('leg_torque_limit'))
    torque[:, 4:] = np.clip(values('wheel_gain') * (target[:, 4:] - f[active, 130:132]),
                            -scalar('wheel_torque_limit'), scalar('wheel_torque_limit'))
    torque *= signs
    pd_check = dict(samples=int(active.sum()),
                    max_target_error=float(np.max(np.abs(target - f[active, 110:116]))) if len(used) else None,
                    max_torque_error_nm=float(np.max(np.abs(torque - f[active, 132:138]))) if len(used) else None,
                    scope='Same recorded action/PD feedback, target and gated-request arithmetic only; not measured shaft torque.')

    fresh = {}
    for frame in f[rl]:
        if int(frame[47]) & 1 and mirror.read_u32(frame[50:52]) >= ticks[0]:
            fresh[mirror.read_u32(frame[48:50])] = frame
    numeric = None
    if args.checkpoint and fresh:
        import torch
        sys.path.insert(0, str(ROOT / 'mjlab_training/src'))
        from ct_mjlab.scripts.export import load_actor
        selected = np.unique(np.linspace(0, len(fresh) - 1, min(64, len(fresh))).astype(int))
        sample = np.asarray(list(fresh.values()))[selected]
        obs = torch.from_numpy(sample[:, 57:96].copy())
        recorded = sample[:, 96:102]
        numeric = dict(samples=len(selected), expected=identity(args.checkpoint))
        with torch.inference_mode():
            predicted = load_actor(args.checkpoint)(obs).numpy()
            numeric['max_action_error'] = float(np.max(np.abs(predicted - recorded)))
            numeric['rmse_action_error'] = float(np.sqrt(np.mean((predicted - recorded) ** 2)))
            if args.comparison_checkpoint:
                old = load_actor(args.comparison_checkpoint)(obs).numpy()
                numeric['comparison'] = identity(args.comparison_checkpoint)
                numeric['comparison_max_action_error'] = float(np.max(np.abs(old - recorded)))
                numeric['comparison_rmse_action_error'] = float(np.sqrt(np.mean((old - recorded) ** 2)))
        np.savez_compressed(args.out / 'policy-check.npz', obs=sample[:, 57:96], recorded=recorded,
                            predicted=predicted, policy_sequence=sample[:, 48:50])

    # The USB open can drain old output packets. Keep them in raw data, but never
    # associate those earlier board timestamps with the current RL incident.
    current = [(at, row) for at, row in records if ticks[0] * 1e6 <= row[2] <= ticks[-1] * 1e6]
    controls = [(at, row) for at, row in current if row[1] == 1]
    can = [(at, row) for at, row in current if row[1] == 2]
    output_sequences = [row[0] for _, row in current]
    output_gaps = [dict(after=a, before=b) for a, b in zip(output_sequences, output_sequences[1:])
                   if (b - a) % 2**32 != 1]
    high_rate_episodes, running = [], None
    for _, row in controls:
        nonzero = row[21] == 0 and any(row[6:12])
        if nonzero:
            if running is None:
                running = dict(start_board_ns=row[2], last_nonzero_board_ns=row[2], records=0)
                high_rate_episodes.append(running)
            running['last_nonzero_board_ns'] = row[2]
            running['records'] += 1
        elif running is not None:
            running['first_zero_board_ns'] = row[2]
            running['duration_to_first_zero_ms'] = (row[2] - running['start_board_ns']) / 1e6
            running = None
    # Infer only the driver's integer representation; do not call this a
    # measured physical zero, and never feed the reduced angles to hardware.
    span = 2 * scalar('dm_pos_max')
    initial_turns = np.floor((f[0, 10:14] - values('dm_zero') + span / 2) / span).astype(int)
    report = dict(session=identity(args.session / 'meta.json'), stream_sha256=meta['stream_sha256'],
                  seconds=args.seconds, model=identity(xml), config=identity(config),
                  analyzer=identity(Path(__file__)), mirror_frames=len(f),
                  receive_range_s=[float(t[0]), float(t[-1])],
                  strategy_counts=dict(collections.Counter(str(int(x)) for x in f[:, 152])),
                  fault_counts=dict(collections.Counter(str(int(x)) for x in f[:, 2])),
                  missing_submitted_frames=clock.missing, restarts=clock.restarts,
                  rejected_frame_candidates=parser.rejected, fresh_RL_policy_pairs=len(fresh),
                  RL_PD_permitted_frames=int(active.sum()), episodes=episodes, transitions=transitions,
                  PD_numeric_check=pd_check, policy_numeric_check=numeric,
                  current_high_rate_control_records=len(controls), current_CAN_records=len(can),
                  current_high_rate_event_sequence_gaps=output_gaps,
                  high_rate_nonzero_RL_episodes=high_rate_episodes,
                  initial_firmware_continuous_angles_rad=f[0, 10:14].tolist(),
                  initial_model_continuous_angles_rad=(f[0, 10:14] * signs[:4]).tolist(),
                  inferred_initial_driver_turn_indices=initial_turns.tolist(),
                  equivalent_bounded_FW_angles_rad=(f[0, 10:14] - initial_turns * span).tolist(),
                  branch_scope='Representation diagnostic from driver span/zero only; not physical calibration or a correction.',
                  current_CAN_HAL_failures=sum(row[20] != 0 for _, row in can),
                  CRC_rejected_output_packets=capture.rejected,
                  excluded_older_or_outside_output_records=len(records) - len(current),
                  saturation_fraction_per_motor=(np.mean(np.isclose(np.abs(f[active, 132:138]),
                      np.array([40, 40, 40, 40, 3.9, 3.9]), atol=1e-5), axis=0).tolist()) if active.any() else None,
                  limits=['USB receive time is not control delay; high-rate data selected also by board time.',
                          'No measured shaft torque, motor error codes, voltage or physical translation.',
                          'The recorded XML is the Jetson display model, not a board policy identifier.',
                          'Offline arithmetic only; no controller, calibration, weights or model changes.'])
    save(args.out / 'report.json', report)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
    labels = ['lf0', 'lf00', 'rf0', 'rf00']
    for j, label in enumerate(labels):
        valid = (f[:, 29].astype(int) & (1 << (j + 1))) != 0
        q = signs[j] * f[:, 10 + j]
        axes[0].plot(t, np.where(valid, q, np.nan), label=label)
        axes[2].plot(t, f[:, 138 + j], label=label)
        axes[1].plot(t, f[:, 132 + j], label=label)
    axes[0].set_ylabel('Model joint angle [rad]')
    axes[1].set_ylabel('Gated request [Nm]')
    axes[2].set_ylabel('Feedback age [ms]')
    axes[2].set_ylim(-2, 110)
    axes[2].axhline(50, color='k', ls='--', label='DM offline threshold')
    for j, label in enumerate(('left wheel', 'right wheel')):
        valid = (f[:, 29].astype(int) & (1 << (j + 5))) != 0
        axes[3].plot(t, np.where(valid, f[:, 20 + j] * signs[4 + j], np.nan), label=label)
    axes[3].set_ylabel('Wheel speed [rad/s]')
    axes[4].step(t, f[:, 2], label='fault mask', where='post')
    axes[4].step(t, f[:, 154], label='recovery phase', where='post')
    axes[4].step(t, f[:, 152], label='strategy (RL=0)', where='post')
    axes[4].set_ylabel('Firmware status')
    for ax in axes:
        for episode in episodes:
            ax.axvline(episode['start_receive_s'], color='g', alpha=.6, lw=.8)
            if episode['first_motor_fault_receive_s']:
                ax.axvline(episode['first_motor_fault_receive_s'], color='r', alpha=.6, lw=.8)
        ax.grid(alpha=.25)
        ax.legend(loc='upper right', ncol=4, fontsize=8)
    axes[-1].set_xlim(0, args.seconds)
    axes[-1].set_xlabel('Recorded USB receive time [s]; green: valid RL PD, red: motor fault')
    fig.suptitle(f'First {args.seconds:g} s of actual H7 recording: angles, requests and feedback status')
    fig.tight_layout()
    fig.savefig(args.out / 'first30.png', dpi=140)
    if episodes:
        axes[-1].set_xlim(8, 12.3)
        fig.savefig(args.out / 'fault-zoom.png', dpi=140)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ('mirror_frames', 'fresh_RL_policy_pairs',
                      'RL_PD_permitted_frames', 'PD_numeric_check', 'policy_numeric_check',
                      'current_CAN_HAL_failures')}, ensure_ascii=False, indent=2))


def check_h7_boundary_replay():
    """Verify that the new versioned boundary controller preserves old GPU replays."""

    import numpy as np
    import mujoco

    from scripts.agent.real2sim.replay_leg_test_gpu import training_spring

    parser=argparse.ArgumentParser(check_h7_boundary_replay.__doc__)
    parser.add_argument('--before',type=Path,required=True)
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    old=json.loads((args.before/'report.json').read_text())
    new=json.loads((args.after/'report.json').read_text())
    assert new['leg_boundary_mode']=='legacy_lockout'
    assert new['physics_backend']=='mujoco_warp_gpu' and new['new_environment_steps']==16000
    for key in ('stream_sha256','source_model_sha256','config_sha256','response_parameters_sha256',
                'spring_model','training_spring_source_sha256','window_start_board_s','duration_s'):
        assert old[key]==new[key],key
    assert (args.before/'fixed-base-model.xml').read_bytes()==(args.after/'fixed-base-model.xml').read_bytes()
    model=mujoco.MjModel.from_xml_path(str(args.after/'fixed-base-model.xml'))
    sq=[model.joint(side+'_spring2_joint').qposadr[0] for side in ('left','right')]
    sv=[model.joint(side+'_spring2_joint').dofadr[0] for side in ('left','right')]
    with np.load(args.before/'replay.npz') as before,np.load(args.after/'replay.npz') as after:
        for key in ('time_s','real_geometry','real_motor_state','initial_qpos','initial_qvel'):
            assert np.array_equal(before[key],after[key]),key
        # 实录力矩才是输入；另一分支力矩由各自的GPU反馈计算，不能要求逐位相等。
        assert np.array_equal(before['submitted_model_torque'][:,0],after['submitted_model_torque'][:,0])
        feedback_difference=float(np.max(np.abs(before['submitted_model_torque'][:,1]-after['submitted_model_torque'][:,1])))
        differences={key:float(np.max(np.abs(before[key]-after[key]))) for key in ('qpos','qvel','elastic_resistance_nm','spring_force_n')}
        force_errors=[]
        for data in (before,after):
            expected=training_spring.gas_spring_force(data['qpos'][:-1,:,sq].astype(np.float32),data['qvel'][:-1,:,sv].astype(np.float32))
            force_errors.append(float(np.max(np.abs(expected-data['spring_force_n']))))
    assert differences['qpos']<1e-4 and differences['qvel']<1e-3
    assert differences['elastic_resistance_nm']<1e-3 and max(force_errors)<2e-5
    assert feedback_difference<.02
    result=dict(passed=True,scope='old-record GPU compatibility only; no new-firmware hardware or powered acceptance',
                max_differences=differences,old_controller_retained=True,recorded_inputs_identical=True,
                max_feedback_request_difference_nm=feedback_difference,spring_law_error_n=force_errors,
                compared_gpu_environment_steps=new['total_environment_steps'],additional_steps_in_this_check=0)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:json.dump(result,file,indent=2)
    print(json.dumps(result,indent=2))


def check_h7_capture_calibration():
    """Finite checks of the new complete-input session fit; no hardware or training."""
    import argparse,csv,hashlib,importlib.util,json,sys
    import numpy as np
    import mujoco
    ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'sim2sim'))
    import calibrate_fixed_h7_huananhu as original_fit
    import real2sim_dynamics_huananhu as dynamics

    p=argparse.ArgumentParser(description=check_h7_capture_calibration.__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--fit-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    split=json.loads((a.fit_root/'split.json').read_text());report=json.loads((a.fit_root/'report.json').read_text())
    assert set(split['fit_sessions']).isdisjoint(split['validation_sessions'])
    assert split['fit_sessions']==['fit-complete'] and split['validation_sessions']==['validation-complete']
    assert len(set(split['stream_sha256'].values()))==2
    hashes={}
    for name in split['fit_sessions']+split['validation_sessions']:
     meta=json.loads((a.data_root/name/'meta.json').read_text());audit=json.loads((a.data_root/(name+'-analysis')/'summary.json').read_text())
     digest=hashlib.sha256((a.data_root/name/'stream.jsonl').read_bytes()).hexdigest();assert digest==meta['stream_sha256']==split['stream_sha256'][name]
     assert meta['complete'] and audit['input_capture_pass'] and audit['complete_observed_span']
     assert not audit['event_sequence_gaps'] and not audit['partial_packets_at_connection_end'] and audit['queue_drop_increase']==0
     assert len(audit['pulses'])==4 and {(q['side'],q['command_nm']) for q in audit['pulses']}=={('left',-3.),('left',3.),('right',-3.),('right',3.)}
     assert meta['firmware_manifest']['expected_build']['bench_profile']=='fixed300_no_early_stop_v1'
     hashes[name]=digest
    for group,model in report['models'].items():
     params=np.asarray(model['additional_parameters']);assert params.shape==(2,3) and np.isfinite(params).all()
     assert (params>=np.asarray(report['lower_bounds'])).all() and (params<=np.asarray(report['upper_bounds'])).all()
     if group=='fixed_armature':assert not params[:,0].any()
     for info in model['diagnostics']:
      assert info['objective_calls']==report['budget_per_wheel_per_group']
      assert [r['call'] for r in info['trace']]==list(range(1,info['objective_calls']+1))
    # Independent compiled-field comparison of the exported full-body XML files.
    manifest=json.loads((ROOT/'artifacts/real2sim/h7-bench-fixed300-20261021/firmware-machine-0.json').read_text())
    for name,digest in manifest['protected_sha256'].items():
     path=ROOT/name
     if name.endswith('multimode_model3023/chuanliantui.xml') and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
      path=ROOT/'artifacts/model-versions'/digest/'source/model.xml'
     assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
    model_key='resources/robots/chuanliantui_new_1/multimode_model3023/chuanliantui.xml'
    model_path=ROOT/model_key
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=manifest['protected_sha256'][model_key]:
     model_path=ROOT/'artifacts/model-versions'/manifest['protected_sha256'][model_key]/'source/model.xml'
    baseline=mujoco.MjModel.from_xml_path(str(model_path))
    fields=('body_mass','body_inertia','body_pos','body_quat','body_ipos','body_iquat','jnt_range','jnt_axis','eq_data','eq_solref','eq_solimp','geom_friction','geom_contype','geom_conaffinity','actuator_gear','actuator_gainprm','actuator_ctrlrange')
    wheels=[baseline.joint(name).dofadr[0] for name in dynamics.mirror.WHEELS]
    for group in report['models']:
     candidate=mujoco.MjModel.from_xml_path(str(a.fit_root/(group+'.xml')))
     for field in fields:np.testing.assert_allclose(getattr(candidate,field),getattr(baseline,field),rtol=1e-12,atol=1e-12)
     for field in dynamics.FIELDS:np.testing.assert_array_equal(np.delete(getattr(candidate,'dof_'+field),wheels),np.delete(getattr(baseline,'dof_'+field),wheels))
    # Reconstruct held-out pulses from original raw metadata/CSV and integrate again.
    spec=importlib.util.spec_from_file_location('new_capture_fit',a.data_root/'fit_capture.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    s,pulses=module.load('validation-complete');rows=list(csv.DictReader((a.fit_root/'predictions.csv').open()));max_error=0.;checked=0
    models={'original':np.zeros((2,3)),**{name:np.asarray(x['additional_parameters']) for name,x in report['models'].items()}}
    for pulse in pulses:
     mask=pulse.acc|pulse.dec
     for name,params in models.items():
      q,v=original_fit.fast(pulse,params);expected=pulse.sampled(v)[mask]
      saved=[float(r['predicted_rad_s']) for r in rows if r['split']=='validation' and r['model']==name and int(r['pulse'])==pulse.info['number']]
      assert len(saved)==len(expected);max_error=max(max_error,float(np.max(abs(expected-saved))));checked+=len(saved)
    assert max_error<1e-9
    pulse=pulses[0];q1,v1=original_fit.fast(pulse,models['free_armature']);measured=pulse.actual_v.copy();pulse.actual_v[:]=1e8
    q2,v2=original_fit.fast(pulse,models['free_armature']);pulse.actual_v[:]=measured
    assert np.array_equal(q1,q2) and np.array_equal(v1,v2)
    # Parameter perturbations characterize sensitivity without refitting/selecting on validation.
    sensitivity=[]
    for field in (0,1):
     for scale in (.99,1.01):
      params=models['free_armature'].copy();params[:,field]*=scale
      evaluated=module.predictions(pulses,{'perturbed':params},'validation_diagnostic')
      sensitivity.append({'parameter':dynamics.FIELDS[field],'multiplier':scale,'stats':dynamics.stats([r['error_rad_s'] for r in evaluated])})
    rl_verification=None
    if (a.fit_root/'rl.json').exists():
     rl_session=dynamics.Session(ROOT/original_fit.RL);recorded=dynamics.RecordedRL(rl_session)
     stored=np.load(a.fit_root/'rl-states.npz');rlrows=list(csv.DictReader((a.fit_root/'rl-predictions.csv').open()))
     body=dynamics.BodyPredictor(rl_session.model_path,rl_session.config);wheel_v=body.env.v[dynamics.N2I][4:]
     grouped={}
     for row in rlrows:grouped.setdefault((int(row['row']),row['case'],row['model']),[]).append(row)
     endpoint_max=0.;endpoint_count=0
     for (i,case,name),items in grouped.items():
      key=f'{i}_{case}_{name}';q=stored[key+'_q'];v=stored[key+'_v']
      for row in items:
       h=int(row['horizon_ms']);err=v[h//2,wheel_v]-rl_session.f[i+h//10,130:132]
       pitch=float(np.rad2deg(dynamics.pitch(q[h//2,3:7])-dynamics.pitch(recorded.attitude(rl_session.output_ms[i]+h))))
       endpoint_max=max(endpoint_max,float(np.max(abs(err-[float(row['left_error']),float(row['right_error'])]))),abs(pitch-float(row['pitch_error_deg'])));endpoint_count+=1
     assert endpoint_max<1e-9
     initialization=json.loads((a.fit_root/'rl.json').read_text())['initialization'];i=initialization[0]['row'];q=stored[f'q_{i}'].copy();v=stored[f'v_{i}'].copy();q[2]-=1e-6;v[:3]=initialization[0]['lower_velocity'];replay_max=0.
     for name in models:
      model_path=rl_session.model_path if name=='original' else a.fit_root/(name+'.xml')
      predictor=dynamics.BodyPredictor(model_path,rl_session.config)
      pq,pv=original_fit.torque_predict(predictor,q,v,rl_session,i,'zoh','lower_contact')
      replay_max=max(replay_max,float(np.max(abs(pq-stored[f'{i}_lower_contact_{name}_q']))),float(np.max(abs(pv-stored[f'{i}_lower_contact_{name}_v']))))
     assert replay_max<1e-9
     rl_verification={'endpoints_recomputed':endpoint_count,'max_saved_endpoint_difference':endpoint_max,'one_window_each_model_reintegration_max_difference':replay_max,'scope':'historical100Hz-request/unknown-support diagnostic only; not new complete-input RL validation'}
    result={'passed':True,'scope':'finite raw-session/hash/budget/XML/free-integration checks; not full-body or physical parameter acceptance','session_hashes':hashes,'validation_predictions_recomputed':checked,'max_saved_prediction_difference':max_error,'future_measured_velocities_do_not_affect_prediction':True,'repeated_identical_prediction_bitwise_equal':True,'compiled_protected_fields':list(fields),'nonwheel_dof_fields_unchanged':True,'physical_config_and_recorded_XML_hashes_verified':True,'recorded_XML':str(model_path),'parameter_1pct_sensitivity':sensitivity,'pitch_acceptance':False,'historical_RL_numeric_verification':rl_verification,'mujoco_version':mujoco.__version__}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))


def check_h7_rl_reentry_recording():
    """Check actual no-output RL re-entry recordings, never command hardware.

An uninterrupted RL selection cannot prove re-entry correction. Match only
fresh policy pairs and near-stationary raw feedback with board timestamps.
"""
    import re

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_huananhu as mirror

    p = argparse.ArgumentParser(description=check_h7_rl_reentry_recording.__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference-report', type=Path,
                   help='Compare a separately recorded pose; gaps remain explicit.')
    a = p.parse_args()
    meta, _, config = mirror.load_session(a.session)
    parser, clock = mirror.FrameParser(), mirror.FrameClock()
    frames, receive = [], []
    for event in mirror.iter_session_events(a.session):
        if event['type'] == 'data':
            for f in parser.feed(bytes.fromhex(event['data_hex'])):
                if clock.accept(f):
                    frames.append(f); receive.append(event['t_ns'] / 1e9)
    f = np.asarray(frames)
    t = np.asarray(receive)
    ticks = np.array([mirror.read_u32(row[8:10]) for row in f])
    text = config.read_text().split('[MACHINE_ID_SMALL_WHEELLEG]')[0]
    def values(name):
        return np.asarray([float(x.strip().rstrip('f')) for x in
                           re.search(r'\.' + name + r'\s*=\s*\{([^}]+)\}', text).group(1).split(',')])
    sign, nominal, reference = map(values, ('motor_sign', 'nominal_pos', 'reference_pos'))
    period = float(np.float32(2) * np.float32(re.search(r'\.dm_pos_max\s*=\s*([\d.]+)f', text).group(1)))
    qraw = f[:, 10:14] * sign[:4]
    selected = f[:, 152] == 0
    starts = np.flatnonzero(selected & ~np.r_[False, selected[:-1]])
    episodes = []
    for start in starts:
        end = start
        while end + 1 < len(f) and selected[end + 1]:
            end += 1
        pairs = {}
        for j in range(start, end + 1):
            sample = mirror.read_u32(f[j, 50:52])
            if int(f[j, 47]) & 1 and ticks[start] <= sample <= ticks[end]:
                pairs.setdefault(mirror.read_u32(f[j, 48:50]), (j, sample))
        good = []
        for j, sample in pairs.values():
            i = int(np.abs(ticks - sample).argmin())
            # Exclude moving, unavailable or later poses: first two seconds only.
            if (ticks[i] - ticks[start] > 2000 or f[i, 2] != 0
                    or int(f[i, 29]) & 30 != 30 or np.max(np.abs(f[i, 14:18])) > .1):
                continue
            qobs = f[j, 67:71] + nominal
            good.append((i, qobs))
        ep = dict(start_s=float(t[start]), end_s=float(t[end]),
                  entry_observed=bool(start > 0 and not selected[start - 1]),
                  fresh_pairs=len(pairs), stationary_pairs=len(good))
        if good:
            raw = np.asarray([qraw[i] for i, _ in good])
            obs = np.asarray([q for _, q in good])
            turns = np.rint((raw - obs) / period)
            expected = np.floor((raw[0] - reference) / period + .5)
            residual = raw - obs - turns * period
            ep.update(raw_model_median_rad=np.median(raw, axis=0).tolist(),
                      policy_model_median_rad=np.median(obs, axis=0).tolist(),
                      expected_initial_turn_offset=expected.astype(int).tolist(),
                      observed_turn_offset=np.median(turns, axis=0).astype(int).tolist(),
                      max_raw_policy_residual_rad=float(np.max(np.abs(residual))),
                      correction_matches=bool(np.all(turns == expected) and np.max(np.abs(residual)) < .02))
        episodes.append(ep)
    comparisons = []
    sources = [(str(a.session), ep) for ep in episodes]
    reference_clean = True
    if a.reference_report:
        previous = json.loads(a.reference_report.read_text())
        if (previous['machine_config_sha256'] != meta['machine_config']['sha256']
                or previous['position_period_rad'] != period):
            raise ValueError('Reference configuration or position period differs')
        reference_clean = not any(previous[key] for key in
                                  ('engaged_frames', 'fault_frames', 'missing_submitted_frames', 'board_restarts'))
        sources = [(previous['session'], ep) for ep in previous['episodes']] + sources
    for i, (left_source, left) in enumerate(sources):
        for j in range(i + 1, len(sources)):
            right_source, right = sources[j]
            if right_source != str(a.session):
                continue
            if not left.get('stationary_pairs') or not right.get('stationary_pairs'):
                continue
            raw_delta = np.array(right['raw_model_median_rad']) - left['raw_model_median_rad']
            history_turns = np.rint(raw_delta / period)
            pose_residual = raw_delta - history_turns * period
            obs_delta = np.array(right['policy_model_median_rad']) - left['policy_model_median_rad']
            comparisons.append(dict(episodes=[i, j], history_turn_difference=history_turns.astype(int).tolist(),
                                    sessions=[left_source, right_source],
                                    continuous_recording=left_source == right_source,
                                    max_same_pose_residual_rad=float(np.max(np.abs(pose_residual))),
                                    max_policy_position_difference_rad=float(np.max(np.abs(obs_delta))),
                                    pass_same_pose_nonzero_history=bool(np.any(history_turns)
                                       and np.max(np.abs(pose_residual)) < .03
                                       and np.max(np.abs(obs_delta)) < .03
                                       and left.get('correction_matches') and right.get('correction_matches')
                                       and left['entry_observed'] and right['entry_observed'])))
    a.out.mkdir(parents=True, exist_ok=False)
    engaged = int(np.count_nonzero(f[:, 153].astype(int) & 4))
    faults = int(np.count_nonzero(f[:, 2]))
    passed = (any(x['pass_same_pose_nonzero_history'] for x in comparisons)
              and reference_clean and not engaged and not faults and not clock.missing and not clock.restarts)
    r = dict(status='observed_reentry_correction_passed' if passed else 'required_coverage_missing_or_check_failed',
             session=str(a.session), machine_config_sha256=meta['machine_config']['sha256'],
             position_period_rad=period, first_board_tick_ms=int(ticks[0]), last_board_tick_ms=int(ticks[-1]),
             reference_report=str(a.reference_report) if a.reference_report else None,
             reference_report_sha256=hashlib.sha256(a.reference_report.read_bytes()).hexdigest() if a.reference_report else None,
             stream_sha256=meta['stream_sha256'], episodes=episodes, comparisons=comparisons,
             frames=len(f), missing_submitted_frames=clock.missing, board_restarts=clock.restarts,
             engaged_frames=engaged, fault_frames=faults,
             analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             limits=['No measured shaft torque or independent pose calibration.',
                     '100Hz raw and 50Hz policy snapshots are asynchronous; comparison uses near-stationary input.',
                     'Passing applies only to tested motors/history/pose; not powered PD or prior feedback-loss acceptance.'])
    (a.out / 'report.json').write_text(json.dumps(r, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(r, ensure_ascii=False, indent=2))


def check_h7_validation_capture():
    """Check the current C mirror packer and asynchronous USB sender for capture."""
    import tempfile

    from scripts.agent.real2sim import check_real2sim_huananhu as check

    parser=argparse.ArgumentParser(check_h7_validation_capture.__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check.H7=check.ROOT/'deployment/H7_RL_ros'
    with tempfile.TemporaryDirectory() as directory:
        directory=Path(directory)
        raw,packer=check.c_packets(directory,True)
        assert packer['protocol_version']==3
        result={'actual_h7_packer':packer,'stream':check.check_stream(raw),
                'usb_sender':check.check_usb_sender(directory,raw),
                'scope':'actual C packer and busy/commit USB stubs; no board or motion acceptance'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:json.dump(result,file,indent=2)
    print('Current v3 packer and asynchronous USB checks passed')


def report_h7_boundary_return():
    """Check measured leg-return episodes and request directions from a completed USB capture."""

    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay

    parser=argparse.ArgumentParser(report_h7_boundary_return.__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--decoded',type=Path,required=True)
    parser.add_argument('--start-board-s',type=float,required=True)
    parser.add_argument('--end-board-s',type=float,required=True,help='Before the operator intentionally exits')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    meta,_,config=replay.mirror.load_session(args.session)
    decoded=json.loads((args.decoded/'report.json').read_text())
    assert decoded['stream_sha256']==meta['stream_sha256']
    controls={};states={};geometry=[];sequences=[];blocked=[]
    with (args.decoded/'outputs.csv').open() as file:
        for row in csv.DictReader(file):
            time=int(row['begin_ns'])/1e9
            # 状态快照略早于同id的输出拍；两端留10ms仅用于完整配对和序号核对。
            if not args.start_board_s-.01<=time<=args.end_board_s+.01:continue
            sequences.append(int(row['sequence']))
            if row['kind']=='can':continue
            assert row['strategy']=='6' and row['fault']=='0','Inactive or faulted control in selected test span'
            identifier=int(row['id'])
            if row['kind']=='control':
                assert int(row['flags_or_hal'])&62==60,'Final output was gated or CAN enqueue failed'
                controls[identifier]=[time,*[float(row[f'request_{i}_firmware_nm']) for i in range(6)]]
            elif row['kind']=='leg_state':
                states[identifier]=[time,*[float(row[f'leg_{i}_position_rad']) for i in range(4)],
                                    *[float(row[f'leg_{i}_velocity_rad_s']) for i in range(4)],
                                    *[float(row[f'leg_{i}_rx_age_us']) for i in range(4)]]
            elif row['kind']=='leg_geometry':
                if not args.start_board_s<=time<=args.end_board_s:continue
                flags=int(row['leg_valid_flags'])
                if flags&16:blocked.append(time)
                assert flags&15==15 and flags&64,'Leg control is locked, invalid, or not the new version'
                geometry.append([time,identifier,*[float(row[f'{side}_leg_length_m']) for side in ('left','right')],
                                 *[float(row[f'{side}_leg_test_target_m']) for side in ('left','right')],flags])
    assert len(geometry)>2 and len(controls)>2
    assert not np.any(np.diff(sequences)!=1),'Missing output records inside selected test span'
    geometry=np.asarray(geometry);commands=np.asarray(list(controls.values()))
    assert commands[0,0]<=args.start_board_s+.002 and commands[-1,0]>=args.end_board_s-.002
    assert np.max(np.diff(commands[:,0]))<=.002,'Control gap exceeds2ms'
    paired=np.asarray([states[int(g[1])] for g in geometry])
    assert max(paired[:,9:].ravel())<5000,'Stale motor feedback'
    assert np.max(np.abs(commands[:,5:7]))==0.,'Nonzero wheel request'
    assert np.max(np.abs(commands[:,1:5]))<=40.001,'Motor request exceeds40Nm'
    kp,kd=replay.gains(config);forces=[];reconstruction_error=[];geometry_error=[]
    for g,state in zip(geometry,paired):
        request=np.asarray(controls[int(g[1])][1:5]);force_row=[]
        for side in range(2):
            length,jac,velocity=replay.leg_state(state[1+2*side:3+2*side],state[5+2*side:7+2*side])
            force=kp[side]*(g[4+side]-length)-kd[side]*velocity
            if int(g[6])&32:force=min(force,0.)
            if length>=.33:force=min(force,0.)
            elif length<=.14:force=max(force,0.)
            expected=np.clip(jac*force,-40,40)
            reconstruction_error.extend(expected-request[2*side:2*side+2])
            geometry_error.append(length-g[2+side])
            # 这是请求的等效轴向力，不能当独立测得的实际腿部受力。
            force_row.append(float(jac@request[2*side:2*side+2]/(jac@jac)))
        forces.append(force_row)
    forces=np.asarray(forces)
    assert np.max(np.abs(reconstruction_error))<.02,'Controller requests do not match the reconstructed new law'
    assert np.max(np.abs(geometry_error))<1e-4,'Recorded leg geometry differs from the firmware-coordinate reconstruction'
    normal=(geometry[:,6].astype(int)&32)==0;events=[];boundary_stats={}
    for side,name in enumerate(('left','right')):
        length=geometry[:,2+side];upper=length>=.33;lower=length<=.14
        high_violation=float(max(0.,forces[upper,side].max())) if np.any(upper) else 0.
        low_violation=float(max(0.,-forces[lower,side].min())) if np.any(lower) else 0.
        assert max(high_violation,low_violation)<.1,'Boundary request points farther out of the working domain'
        boundary_stats[name]=dict(upper_samples=int(upper.sum()),lower_samples=int(lower.sum()),
                                  max_outward_request_force_n=high_violation,max_compressing_request_force_n=low_violation,
                                  initial_overlength_returned=bool(upper[0] and np.any(normal & ~upper)))
        for mask,boundary in ((upper,'upper'),(lower,'lower')):
            active=mask&normal
            starts=np.flatnonzero(active & ~np.r_[False,active[:-1]])
            for first in starts:
                end=first
                while end+1<len(active) and active[end+1]:end+=1
                returned=end+1<len(active) and normal[end+1] and not mask[end+1]
                crossed=first>0 and normal[first-1] and not mask[first-1]
                events.append(dict(side=name,boundary=boundary,start_board_s=float(geometry[first,0]),
                                   duration_s=float(geometry[end,0]-geometry[first,0]),
                                   crossed_from_normal=bool(crossed),returned_without_lockout=bool(returned),
                                   maximum_excursion_m=float(max(length[first:end+1]-.33)) if boundary=='upper' else float(max(.14-length[first:end+1]))))
    result=dict(scope='Real capture: request-direction and measured return check; not independent shaft-force, joint-limit, or general robot acceptance',
                stream_sha256=meta['stream_sha256'],window_board_s=[args.start_board_s,args.end_board_s],
                new_controller_recorded=True,sequence_contiguous=True,locked_samples=blocked,
                controller_max_error_nm=float(np.max(np.abs(reconstruction_error))),
                geometry_max_error_m=float(np.max(np.abs(geometry_error))),max_motor_feedback_age_us=float(paired[:,9:].max()),
                max_requested_torque_nm=float(np.max(np.abs(commands[:,1:5]))),wheel_requests_zero=True,
                initial_return_passed=all(s['initial_overlength_returned'] for s in boundary_stats.values()),
                normal_boundary_return_observed=any(e['crossed_from_normal'] and e['returned_without_lockout'] for e in events),
                boundary_stats=boundary_stats,normal_boundary_events=events,
                limitations=['No observation of a boundary crossing means that boundary remains unverified',
                             'No actual shaft torque or external world-translation measurement',
                             'Startup queue loss outside selected span does not affect this span check'])
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
