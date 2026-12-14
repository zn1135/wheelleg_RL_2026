"""fudan_ppo_walk / startup checks. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def check_h7_cold_capture():
    """Verify a finite passive H7_ros capture; never opens hardware or runs a policy.

Uses the project's CRC/sequence parsers. A fixed settling interval is explicit;
missing SDK/PD activity remains unmeasured, never a successful active test.
"""
    from bisect import bisect_right
    from collections import Counter

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_huananhu as mirror
    from h7_output_capture import CaptureParser
    from h7_latency_capture import LatencyParser


    def stats(values):
        values = np.asarray(values, dtype=float)
        return dict(count=len(values), min=float(values.min()), median=float(np.median(values)),
                    max=float(values.max()), p99=float(np.percentile(values, 99))) if len(values) else dict(count=0)


    def gaps(values):
        return sum((b-a) % 2**32 != 1 for a, b in zip(values, values[1:]))


    def classify_tail_candidates(session, start_s, end_s):
        """Attribute payload tails only to complete packets accepted by real CRC parsers."""
        raw = bytearray()
        ends, times = [], []
        for event in mirror.iter_session_events(session):
            if event['type'] == 'data':
                raw.extend(bytes.fromhex(event['data_hex']))
                ends.append(len(raw)); times.append(event['t_ns']/1e9)
        spans=[]
        for magic, decoder, record_size in ((b'H7OUT001',CaptureParser,88),(b'H7LAT001',LatencyParser,64)):
            offset=0
            while True:
                offset=raw.find(magic,offset)
                if offset<0: break
                if offset+40<=len(raw):
                    count=int.from_bytes(raw[offset+12:offset+14],'little')
                    stop=offset+40+count*record_size+2
                    if count<=128 and stop<=len(raw):
                        parser=decoder()
                        packets=parser.feed(bytes(raw[offset:stop]))
                        if len(packets)==1 and not parser.rejected:
                            spans.append((offset,stop,magic.decode(),packets[0]['sequence']))
                offset+=1
        tails=[]; offset=0
        while True:
            offset=raw.find(mirror.TAIL,offset)
            if offset<0: break
            stop=offset+4
            frame=None
            for size in (644,196):
                if stop<size: continue
                try: frame=mirror.decode_frame(bytes(raw[stop-size:stop]))
                except ValueError: continue
                else:
                    spans.append((stop-size,stop,'mirror',mirror.read_u32(frame[6:8])))
                    break
            at=times[bisect_right(ends,stop-1)]
            if start_s<=at<=end_s and frame is None:
                tails.append((offset,stop,at))
            offset+=1
        spans.sort(); starts=[x[0] for x in spans]
        payload,unexplained=[],[]
        for begin,stop,at in tails:
            index=bisect_right(starts,begin)-1
            container=spans[index] if index>=0 else None
            item=dict(byte_offset=begin,receive_s=at)
            if container and stop<=container[1]:
                payload.append(item|dict(crc_valid_packet=container[2],packet_sequence=container[3]))
            else: unexplained.append(item)
        return dict(payload_markers=payload,unexplained_markers=unexplained,valid_packet_spans=len(spans))


    def main():
        parser = argparse.ArgumentParser(check_h7_cold_capture.__doc__)
        parser.add_argument('--session', type=Path, required=True)
        parser.add_argument('--settle-seconds', type=float, default=3.)
        parser.add_argument('--seconds', type=float, default=12.)
        parser.add_argument('--out', type=Path, required=True)
        args = parser.parse_args()
        assert args.seconds > 0 and args.settle_seconds >= 0
        meta, _, _ = mirror.load_session(args.session)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        assert not args.out.exists()
        frame_parser, output_parser, latency_parser = mirror.FrameParser(), CaptureParser(), LatencyParser()
        frames, receive_s, packets, latency, connections = [], [], [], [], 0
        rejection_base = None
        for event in mirror.iter_session_events(args.session):
            at = event['t_ns'] / 1e9
            if event['type'] == 'connected':
                connections += 1
            if event['type'] != 'data':
                continue
            if at > args.settle_seconds + args.seconds:
                break
            if at >= args.settle_seconds and rejection_base is None:
                rejection_base = (frame_parser.rejected, output_parser.rejected, latency_parser.rejected)
            chunk = bytes.fromhex(event['data_hex'])
            current_frames = frame_parser.feed(chunk)
            current_output = output_parser.feed(chunk)
            current_latency = latency_parser.feed(chunk)
            if at < args.settle_seconds:
                continue
            frames.extend(current_frames)
            receive_s.extend([at]*len(current_frames))
            packets.extend(current_output)
            latency.extend(current_latency)
        assert frames and packets and latency, 'missing required telemetry/output/latency stream'
        f = np.asarray(frames)
        controls = [r for p in packets for r in p['records'] if r[1] == 1]
        all_output = [r for p in packets for r in p['records']]
        timing = [r for p in latency for r in p['records']]
        assert controls and timing
        requests = np.array([r[6:12] for r in controls])
        kinds = Counter(r[1] for r in timing)
        policy = [r for r in timing if r[1] == 2]
        actuation = [r for r in timing if r[1] == 4]
        network_calls = [r for r in policy if r[11] != 0xffffffff]
        pd = [r for r in timing if r[1] == 3 and r[3] & 1]
        rejections = dict(zip(('telemetry', 'output', 'latency'),
                             (a-b for a,b in zip((frame_parser.rejected, output_parser.rejected, latency_parser.rejected), rejection_base))))
        boundaries = dict(output_packet_gaps=gaps([p['sequence'] for p in packets]),
                          output_record_gaps=gaps([r[0] for r in all_output]),
                          output_new_queue_drops=packets[-1]['dropped']-packets[0]['dropped'],
                          latency_packet_gaps=gaps([p['sequence'] for p in latency]),
                          latency_record_gaps=gaps([r[0] for r in timing]),
                          latency_new_queue_drops=latency[-1]['dropped']-latency[0]['dropped'],
                          telemetry_sequence_gaps=gaps([mirror.read_u32(row[6:8]) for row in frames]))
        tail_attribution=classify_tail_candidates(args.session,args.settle_seconds,args.settle_seconds+args.seconds)
        checks = dict(recording_saved_complete=bool(meta['complete']), exactly_one_connection=connections==1,
                      sufficient_duration=receive_s[-1]-receive_s[0]>=args.seconds-.5,
                      all_wire_v3=bool(np.all(f[:,4]==3)), no_actual_packet_corruption=not (rejections['output'] or rejections['latency'] or tail_attribution['unexplained_markers']),
                      contiguous_observed_span=not any(boundaries.values()),
                      fault_free=bool(np.all(f[:,2]==0) and all(r[5]==0 for r in controls)),
                      network_initialized=bool(np.all(f[:,155]==1)),
                      motor_and_controllers_disabled=bool(np.all((f[:,1].astype(int) & 0x3f1)==0)),
                      rc_not_engaged=bool(np.all((f[:,153].astype(int)&6)==0)),
                      output_snapshots_present=bool(np.all((f[:,47].astype(int)&2)!=0)),
                      zero_latest_requests=bool(np.isfinite(f[:,132:138]).all() and not np.any(f[:,132:138])),
                      zero_all_control_requests=bool(np.isfinite(requests).all() and not np.any(requests)))
        ages = dict(imu_ms=stats(f[f[:,144]>=0,144]), rc_ms=stats(f[f[:,145]>=0,145]))
        ages.update({name+'_ms': stats(f[f[:,138+i]>=0,138+i]) for i,name in enumerate(mirror.MOTORS)})
        periods = dict(policy_task_entry_us=stats(np.diff([r[4] for r in policy])/1000),
                       base_actuation_entry_us=stats(np.diff([r[4] for r in actuation])/1000),
                       idle_policy_task_duration_us=stats([(r[5]-r[4])/1000 for r in policy]),
                       base_actuation_duration_us=stats([(r[5]-r[4])/1000 for r in actuation]))
        report = dict(cold_check_pass=all(checks.values()), scope='passive disabled-state check only; no motor commands, no policy stimulation or physical acceptance',
                      session=str(args.session), stream_sha256=meta['stream_sha256'], settle_seconds=args.settle_seconds,
                      requested_steady_seconds=args.seconds, observed_seconds=receive_s[-1]-receive_s[0],
                      telemetry_frames=len(frames), control_records=len(controls), timing_records=len(timing),
                      checks=checks, stream_rejections=rejections, rejected_tail_attribution=tail_attribution, observed_boundaries=boundaries,
                      max_abs_request_nm=float(np.abs(requests).max()),
                      faults=dict(Counter(int(x) for x in f[:,2])), rc_strategy=dict(Counter(int(x) for x in f[:,152])),
                      recovery_phase=dict(Counter(int(x) for x in f[:,154])), feedback_ages=ages, observed_periods=periods,
                      active_sdk_calls=len(network_calls), active_pd_records=len(pd),
                      on_board_policy_numerical_comparison='unmeasured: disabled state produces no inference pairs',
                      network_worst_duration='unmeasured' if not network_calls else stats([r[11] for r in network_calls]),
                      active_500hz_pd='unmeasured' if not pd else 'requires separate active analysis',
                      motion_acceptance='not performed; existing GPU result remains 11/987 failed',
                      protocol_note='v3 has 32 physical telemetry slots; this firmware uses 25 obs plus 7 padding slots; 125 history values are not transmitted',
                      limitations=['settling interval is excluded by the declared time cutoff; full raw session remains preserved',
                                   'observed scheduling periods in the disabled state are not active inference/control worst-case bounds',
                                   'expected firmware manifest is operator provenance, not firmware self-attestation',
                                   'zero requested torque is not an independent shaft torque or dynamics measurement'],
                      source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'sim2sim/real2sim_huananhu.py',ROOT/'sim2sim/h7_output_capture.py',ROOT/'sim2sim/h7_latency_capture.py')})
        args.out.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:report[k] for k in ('cold_check_pass','telemetry_frames','control_records','checks','observed_periods','active_sdk_calls','active_pd_records')},indent=2))
        if not report['cold_check_pass']:
            raise SystemExit(2)

    main()


def check_isolation():
    """Check the new task boundary without blessing unrelated historical hash differences."""
    import hashlib,json,subprocess
    from ct_mjlab.envs import task_registry
    from scripts.agent.maintenance.check_sim2sim_artifact_paths import matches_baseline

    root=Path(__file__).resolve().parents[3]
    protection=json.loads((root/'docs/maintenance/20261101-sim2sim-protection.json').read_text())
    for name,digest in protection['protected_files'].items():
        assert matches_baseline(root/name,digest),name
    unchanged=[]
    for base in ('mjlab_training/src/ct_mjlab/envs','resources','deployment'):
        paths=subprocess.check_output(['git','ls-files','-z',base],cwd=root,text=True).split('\0')
        for name in paths:
            if not name or name.endswith('envs/__init__.py'):continue
            old=subprocess.check_output(['git','show','HEAD:'+name],cwd=root)
            if (root/name).is_symlink():continue
            assert (root/name).read_bytes()==old,name
            unchanged.append(name)
    old_tasks=('chuanliantui','chuanliantui_stand','chuanliantui_stand_v2','chuanliantui_getup','chuanliantui_walk')
    assert task_registry.names()==('smp','supermimic','fudan_ppo_walk')
    for name in old_tasks:
        try:task_registry.get_cfgs(name)
        except ValueError:pass
        else:raise AssertionError(name)
    p='mjlab_training/src/ct_mjlab/supermimic/__main__.py'
    actual=hashlib.sha256((root/p).read_bytes()).hexdigest()
    head=hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+p],cwd=root)).hexdigest()
    migration=json.loads((root/'docs/maintenance/20261101-source-migration.json').read_text())
    approved_gpu_entry=migration['changed']['supermimic/__main__.py']['after']==actual
    assert actual==head or approved_gpu_entry
    print(json.dumps(dict(new_task_isolated=True,unchanged_tracked_physics_and_deployment=len(unchanged),
        protected_sim2sim_files=len(protection['protected_files']),old_tasks_rejected=list(old_tasks),
        unrelated_maintenance_hash_failure=dict(file=p,current_equals_head=actual==head,
            approved_global_gpu_entry=approved_gpu_entry,sha256=actual),
        physics_steps=0,optimizer_updates=0),indent=2))


def check_lqr_handoff():
    """Run actual RC, recovery-preparation and action-clear C on the host; no hardware."""
    import os
    import re
    import subprocess

    from scripts.agent.real2sim.check_h7_output_capture import extract


    HARNESS = r'''
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "rc_command.h"
#include "rl_observation.h"
#include "rl_torque.h"
#define GAS_SPRING_COMP_ENABLE 1u
#define STANDUP_DONE 7u
#define taskENTER_CRITICAL() ((void)0)
#define taskEXIT_CRITICAL() ((void)0)
#define __get_PRIMASK() 0u
#define __disable_irq() ((void)0)
#define __set_PRIMASK(x) ((void)(x))
static const machine_spring_cfg_t spring;
static const machine_gravity_cfg_t gravity;
static const machine_cfg_t test_machine={.lqr_configured=1,.spring=&spring,.gravity=&gravity,.leg_len_min=.14f,.leg_len_max=.33f,.rc={.vel_max=3,.yaw_max=5,.len_init=.15f,.len_rate=.2f},.rl={.configured=1}};
const machine_cfg_t *const machine=&test_machine;
static struct { uint8_t reserved; } wheel_bench;
static const struct { float len_min,len_max; } gain={.14f,.33f};
#define LQR_Gain_Info() (&gain)
static int16_t DR16_Deadline(int16_t x,unsigned d) { return abs(x)<=(int)d?0:x; }
@AXIS@
@RC@
static struct { uint8_t enabled,phase; } standup_control;
static uint8_t lqr_running;
static uint8_t rl_recovery_wait_ticks;
static struct { uint8_t valid; struct { float force; } leg[2]; } rl_support;
static struct { rl_recovery_state_t recovery; rl_observation_state_t observation; rl_torque_state_t torque_state; } rl_control;
static struct { float a[6]; uint8_t updated,rl_ready; uint32_t reset_count,last_ok_tick; } action_state;
static struct {
    rc_command_t rc;
    struct { float quat[4]; } imu;
    int left,right,compensation;
    uint8_t joint_ready,drive,height_valid,fallen;
    float height,joint_torque[4];
} control_frame;
typedef struct { const void *imu,*leg[2],*compensation; uint8_t joint_ready,permit; float torque[2][2]; } air_input_t;
static float measured_force[2]={65.700435f,65.700435f};
static void Air_Detection_Update(void *unused,const air_input_t *in) {
    (void)unused;rl_support.valid=in->permit;
    for(unsigned i=0;i<2;i++) { rl_support.leg[i].force=measured_force[i]; }
}
@CLEAR@
@RECOVERY@
static ctrl_strategy_t ctrl_strategy;
static void change_strategy(ctrl_strategy_t strategy) {
    @EDGE@
    ctrl_strategy=strategy;
}
static void ticks(unsigned n) { for(unsigned i=0;i<n;i++) { Control_RL_Recovery_Update(); } }
int main(void) {
    rc_command_t cmd={0};dr16_t r={.online=1,.s1=DR16_SW_DOWN,.s2=DR16_SW_MID};
    Rc_Command_Update(&cmd,&r,.001f); assert(cmd.mode.strategy==CTRL_STRATEGY_DISABLE && !cmd.mode.rc_enable);
    r.s1=DR16_SW_MID;Rc_Command_Update(&cmd,&r,.001f);
    assert(cmd.mode.strategy==CTRL_STRATEGY_LQR && cmd.mode.rc_enable && cmd.mode.engage);
    r.s1=DR16_SW_UP;Rc_Command_Update(&cmd,&r,.001f);
    assert(cmd.mode.strategy==CTRL_STRATEGY_RL && cmd.mode.rc_enable && cmd.mode.engage);
    r.s1=DR16_SW_MID;Rc_Command_Update(&cmd,&r,.001f);assert(cmd.mode.strategy==CTRL_STRATEGY_LQR);
    r.s1=DR16_SW_DOWN;Rc_Command_Update(&cmd,&r,.001f);assert(!cmd.mode.rc_enable);
    r.online=0;Rc_Command_Update(&cmd,&r,.001f);assert(!cmd.mode.rc_enable && cmd.vel==0 && cmd.yaw==0);
    r.online=1;r.s1=DR16_SW_UP;r.s2=DR16_SW_UP;Rc_Command_Update(&cmd,&r,.001f);assert(cmd.mode.strategy==CTRL_STRATEGY_WHEEL_BENCH);
    wheel_bench.reserved=1;r.s1=DR16_SW_MID;r.s2=DR16_SW_MID;Rc_Command_Update(&cmd,&r,.001f);assert(!cmd.mode.rc_enable);wheel_bench.reserved=0;
    control_frame.rc.online=control_frame.rc.mode.rc_enable=control_frame.rc.mode.engage=1;
    control_frame.rc.mode.strategy=CTRL_STRATEGY_LQR;
    control_frame.drive=control_frame.height_valid=control_frame.joint_ready=1;
    control_frame.height=.26f-MACHINE_RL_LEG_TO_HEIGHT;control_frame.imu.quat[0]=1;
    standup_control.enabled=1;ticks(1100);assert(rl_control.recovery.phase==RL_RECOVERY_IDLE);
    lqr_running=1;standup_control.phase=0;ticks(1100);assert(rl_control.recovery.phase==RL_RECOVERY_IDLE);
    standup_control.phase=STANDUP_DONE;ticks(1100);
    assert(rl_control.recovery.phase==RL_RECOVERY_NORMAL && rl_control.recovery.has_stood && rl_control.recovery.tracking_ms==500);
    control_frame.rc.mode.strategy=CTRL_STRATEGY_RL;
    ticks(1);assert(rl_control.recovery.phase==RL_RECOVERY_NORMAL && rl_control.recovery.has_stood);
    ctrl_strategy=CTRL_STRATEGY_LQR;action_state.a[0]=12;action_state.rl_ready=1;rl_control.observation.history_initialized=1;rl_control.observation.last_action[0]=12;
    unsigned before=action_state.reset_count;change_strategy(CTRL_STRATEGY_RL);
    assert(action_state.reset_count==before+1 && !action_state.rl_ready && !action_state.a[0] && !rl_control.observation.history_initialized && !rl_control.observation.last_action[0]);
    change_strategy(CTRL_STRATEGY_RL);assert(action_state.reset_count==before+1);
    change_strategy(CTRL_STRATEGY_LQR);assert(action_state.reset_count==before+2);
    change_strategy(CTRL_STRATEGY_RL);assert(action_state.reset_count==before+3);
    control_frame.rc.mode.engage=0;ticks(1);assert(rl_control.recovery.phase==RL_RECOVERY_IDLE);
    control_frame.rc.mode.engage=1;control_frame.rc.mode.strategy=CTRL_STRATEGY_LQR;ticks(100);
    assert(rl_control.recovery.phase==RL_RECOVERY_HOLD && !rl_control.recovery.has_stood);
    control_frame.rc.mode.strategy=CTRL_STRATEGY_RL;ticks(1);assert(rl_control.recovery.phase==RL_RECOVERY_HOLD && !rl_control.recovery.has_stood);
    ticks(1100);assert(rl_control.recovery.phase==RL_RECOVERY_NORMAL);
    measured_force[0]=measured_force[1]=0;ticks(220);assert(rl_control.recovery.phase==RL_RECOVERY_FAILED);
    control_frame.rc.mode.strategy=CTRL_STRATEGY_LQR;lqr_running=0;ticks(1);assert(rl_control.recovery.phase==RL_RECOVERY_IDLE);
    lqr_running=1;measured_force[0]=measured_force[1]=65.700435f;control_frame.height=.15f;ticks(2200);
    assert(rl_control.recovery.phase==RL_RECOVERY_RECOVER && !rl_control.recovery.has_stood);
    control_frame.drive=0;ticks(1);assert(rl_control.recovery.phase==RL_RECOVERY_IDLE);
    return 0;
}
'''

    p=argparse.ArgumentParser(check_lqr_handoff.__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3];h7=root/'deployment/H7_RL_ros'
    rc=h7/'imcalib/task/rc_command.c';act=h7/'imcalib/task/task_actuation.c';control=h7/'imcalib/task/robot_control.c'
    text=act.read_text()
    edge=re.search(r'if \(strategy != ctrl_strategy && \(strategy == CTRL_STRATEGY_RL \|\| ctrl_strategy == CTRL_STRATEGY_RL\)\)\s*\{\s*Action_State_Clear\(\);\s*\}',text)
    assert edge
    code=HARNESS.replace('@AXIS@',extract(rc.read_text(),'Rc_Axis')).replace('@RC@',extract(rc.read_text(),'Rc_Command_Update')).replace('@RECOVERY@',extract(text,'Control_RL_Recovery_Update')).replace('@CLEAR@',extract(control.read_text(),'Action_State_Clear')).replace('@EDGE@',edge.group())
    (args.out/'check.c').write_text(code)
    command=[os.environ['CC'],'-O2','-std=gnu11','-Wall','-Werror']+['-I'+str(h7/x) for x in ('imcalib/task/inc','imcalib/common','imcalib/config','imcalib/Algorithm')]+[str(args.out/'check.c'),str(h7/'imcalib/Algorithm/rl_observation.c'),str(h7/'imcalib/Algorithm/rl_torque.c'),'-lm','-o',str(args.out/'check')]
    (args.out/'build-command.json').write_text(json.dumps(command,indent=2))
    r=subprocess.run(command,capture_output=True,text=True);(args.out/'build.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
    r=subprocess.run([str(args.out/'check')],capture_output=True,text=True);(args.out/'run.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stdout+r.stderr
    result=dict(ok=True,scope='actual extracted RC/recovery/action-clear C with AIR/RTOS substitutes; no board or motion acceptance',lqr_rl_manual_switch=True,stable_lqr_prepares_existing_rl_gate=True,incomplete_preparation_does_not_bypass_gate=True,rl_mode_edges_clear_actions_and_history=True,fault_feedback_and_unsupported_height_preserve_protection=True,joint_capture_rc_entry_disabled=True,source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (rc,act,control,h7/'imcalib/Algorithm/rl_observation.c',Path(__file__))})
    (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


def check_reset_geometry():
    """Static geometry feasibility of PD-centred resets; simulator integration is forbidden."""
    import argparse,itertools,json
    from unittest.mock import patch
    import numpy as np
    import mujoco
    from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS,standing_motor_positions,closed_chain_residual
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import ResetGeometry

    p=argparse.ArgumentParser(check_reset_geometry.__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    with patch('mujoco.mj_step',side_effect=AssertionError('No physical steps authorized')):
        solver=ResetGeometry();nominal=np.zeros(6);nominal[[0,1,3,4]]=standing_motor_positions()
        offsets=[np.zeros(6)]
        for corner in itertools.product((-.03,.03),repeat=6):
            offsets.append(np.asarray(corner))
        offsets.extend(np.random.default_rng(431).uniform(-.03,.03,(64,6)))
        for index,offset in enumerate(offsets):
            try:result=solver.solve((nominal+offset).astype(np.float32))
            except ValueError as exc:
                (a.output/'failure.json').write_text(json.dumps(dict(index=index,offset=offset.tolist(),error=str(exc),physics_steps=0),indent=2)+'\n');raise
            q=np.array([result['joint_positions'][n] for n in ACTUATED_JOINTS],dtype=np.float32)
            assert np.array_equal(q,(nominal+offset).astype(np.float32))
            # Validate the values that will actually be written into the float32 simulator buffers.
            data=solver.data;model=solver.model
            data.qpos[:]=model.qpos0
            data.qpos[:7]=np.asarray((0,0,result['height'],1,0,0,0),dtype=np.float32)
            for name,value in result['joint_positions'].items():data.qpos[solver.qaddr[name]]=np.float32(value)
            mujoco.mj_kinematics(model,data)
            residual32=closed_chain_residual(model,data)
            for name in solver.joint_names:
                joint=model.joint(name);value=data.qpos[solver.qaddr[name]]
                assert not joint.limited or joint.range[0]-1e-8<=value<=joint.range[1]+1e-8
            from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import mesh_vertices
            minimum32=min(float(mesh_vertices(model,data,g)[:,2].min()) for g in solver.collision)
            assert residual32<=1e-6 and minimum32>=0.
            assert np.array_equal(data.qpos[[solver.qaddr[n] for n in ACTUATED_JOINTS]],(nominal+offset).astype(np.float32))
            rows.append(dict(index=index,offset=offset.tolist(),height=result['height'],residual=result['closed_chain_residual_m'],
                clearance=result['minimum_ground_clearance_m'],float32_residual_m=residual32,float32_minimum_clearance_m=minimum32))
    report=dict(passed=True,samples=len(rows),heights_m=[min(r['height'] for r in rows),max(r['height'] for r in rows)],
        maximum_closure_error_m=max(r['residual'] for r in rows),zero_action_position_P_exactly_zero=True,float32_writeback_checked=True,
        maximum_float32_closure_error_m=max(r['float32_residual_m'] for r in rows),
        minimum_float32_clearance_m=min(r['float32_minimum_clearance_m'] for r in rows),
        physics_steps=0,optimizer_updates=0,rows=rows)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


def check_selected_policy():
    """Check selected inference against the previously executed probe, without physics or NN."""
    import importlib.util
    from unittest.mock import patch

    import torch

    from ct_mjlab.fudan_ppo_walk import selected_policy as selected
    from ct_mjlab.fudan_ppo_walk.protocol import samples
    from . import evaluate

    parser=argparse.ArgumentParser(check_selected_policy.__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    path=Path('artifacts/fudan_ppo_walk/fudan-pitch-reference-small-20261103/source/scripts/agent/fudan_ppo_walk/probe_pitch_reference.py')
    spec=importlib.util.spec_from_file_location('_executed_pitch_probe',path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    checks=[]
    def verify(name,condition):
        assert condition,name
        checks.append(name)
    def forbidden(*a,**kw):raise AssertionError('No physics, network forward, CUDA initialization or training in selection checks')
    with patch('torch.nn.Linear.forward',side_effect=forbidden),patch('torch.optim.Adam.step',side_effect=forbidden),patch('torch.cuda._lazy_init',side_effect=forbidden),patch('mujoco.mj_step',side_effect=forbidden):
        record=selected.selection_record()
        verify('selected8000_hash_pitch2_no_integral',record['parking_pitch_deg']==2 and not record['integral_enabled'] and '7000_to8000' in record['checkpoint'])
        rewards=selected.FudanWalkCfg().rewards
        verify('split_roll_pitch_rewards_without_parking_velocity',len(rewards.scales)==17 and 'roll' in rewards.scales and 'pitch' in rewards.scales and 'orientation' not in rewards.scales and 'parking_velocity' not in rewards.scales)
        items=samples()[::21];torch.manual_seed(39)
        obs=torch.randn(len(items),25);history=torch.randn(len(items),125)
        before_obs=obs.clone();before_history=history.clone()
        starts=selected.reference_starts(items,obs);target=torch.full((len(items),),2*torch.pi/180.)
        for t in (0.,1.99,2.,2.01,2.25,2.5,6.99,7.,7.01,7.25,7.5,10.,15.):
            new=selected.policy_inputs(obs,history,t,starts,target)
            original=old.policy_inputs(obs,history,t,starts,target)
            verify('executed_probe_exact_'+str(t),all(torch.equal(a,b) for a,b in zip(new,original)))
        verify('original_inputs_not_mutated',torch.equal(obs,before_obs) and torch.equal(history,before_history))
        moving=[i for i,s in enumerate(items) if all(seg['command'][:2]!=[0.,0.] for seg in s['case']['segments'])]
        new=selected.policy_inputs(obs,history,10.,starts,target)
        verify('all_moving_or_turning_samples_exact',torch.equal(new[0][moving],obs[moving]) and torch.equal(new[1][moving],history[moving]))
        for i,s in enumerate(items):
            if s['case']['category'].startswith('stop_'):
                verify('stop_ramp_starts7_'+s['id'],starts[i].item()==7.)
        def cli(extra):
            argv=['evaluate','--output','unused','--deadline','9999999999',*extra]
            with patch.object(sys,'argv',argv),patch.object(evaluate,'gpu') as gpu:
                evaluate.main()
                return gpu.call_args.args[0]
        default=cli([])
        verify('default_cli_uses_selected_model_and_bias',default.checkpoint==Path(record['checkpoint']) and default.selection==record)
        explicit=cli(['--checkpoint',record['checkpoint']])
        verify('explicit_checkpoint_retains_raw_replay',explicit.selection is None and explicit.checkpoint==Path(record['checkpoint']))
        cfg=selected.FudanWalkCfg();cfg.inference.checkpoint_sha256='bad'
        with patch.object(selected,'FudanWalkCfg',return_value=cfg):
            rejected=False
            try:selected.selection_record()
            except ValueError:rejected=True
        verify('mismatched_selected_model_rejected',rejected)
        cfg=selected.FudanWalkCfg();cfg.parking_integral.enabled=True
        with patch.object(selected,'FudanWalkCfg',return_value=cfg):
            rejected=False
            try:selected.selection_record()
            except ValueError:rejected=True
        verify('integral_change_rejected',rejected)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result=dict(passed=True,checks=checks,count=len(checks),selection=record,
        physics_steps=0,model_forwards=0,optimizer_updates=0,
        scope='Executed probe arithmetic, fixed47-case schedule, default/explicit CLI routing; no new behavioral validation')
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
