"""real2sim / h7 joint checks. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def calibrate_h7_joint_ranges():
    """Propose knee ranges covering measured closed poses; never write the source XML."""
    import math
    import re
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim.report_h7_joint_endpoint import read_jsonl
    from scripts.agent.real2sim import view_h7_joint_limits as viewer

    parser = argparse.ArgumentParser(calibrate_h7_joint_ranges.__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--endpoint-reports', type=Path, nargs=8, required=True,
                        help='lf short/long/short/long, then rf short/long/short/long')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-raw', type=Path, nargs='*', default=[], help='Previously verified same-mapping eight-channel USB records')
    args = parser.parse_args()
    metadata = json.loads((args.session / 'metadata.json').read_text())
    source = Path(metadata['sources']['model.xml']['path'])
    source_bytes = (args.session / 'model.xml').read_bytes()
    assert hashlib.sha256(source_bytes).hexdigest() == metadata['sources']['model.xml']['sha256']
    reports = [json.loads((p / 'report.json').read_text()) for p in args.endpoint_reports]
    assert [r['mark_index'] for r in reports] == list(range(1, 9)), 'Unexpected endpoint order'
    assert all(r['source_hashes']['model.xml'] == metadata['sources']['model.xml'] for r in reports)
    confirmed = json.loads((args.endpoint_reports[0] / 'side-confirmation.json').read_text())
    assert confirmed['model_side'] == 'lf' and confirmed['mark_index'] == 1
    for i, report in enumerate(reports):
        assert report['sample_count'] >= 90 and max(report['firmware_position_span_rad']) <= .003
        assert max(report['closure_m']) <= .001
        side = 'lf' if i < 4 else 'rf'
        if i:
            assert report['physical_side_assignment'] == side

    last_index = reports[-1]['mark_index']
    final_mark = read_jsonl(args.session / 'marks.jsonl')[last_index - 1]
    poses = [p for p in read_jsonl(args.session / 'poses.jsonl')
             if p['sample']['index'] <= final_mark['sample']['index']]
    assert poses
    original = source_bytes.decode()
    tree = ET.fromstring(original)
    current_tree = ET.fromstring(source.read_text())
    for name in ('lf1', 'rf1'):
        current_tree.find(f'.//joint[@name="{name}"]').set('range', tree.find(f'.//joint[@name="{name}"]').get('range'))
    assert ET.tostring(current_tree) == ET.tostring(tree), 'Current model geometry differs from recorded geometry'
    assert hashlib.sha256(viewer.CONFIG.read_bytes()).hexdigest() == metadata['sources']['machine_config.c']['sha256']
    references = []
    reference_angles = {'lf1': [], 'rf1': []}
    for path in args.reference_raw:
        raw = path.read_bytes()
        frames = viewer.JointFrames().feed(raw)
        assert frames, 'No eight-channel reference frames'
        pose = viewer.mirror.MirrorPose(machine_config=viewer.CONFIG)
        pose.data.qpos[:7] = (0., 0., .8, 1., 0., 0., 0.)
        previous = None
        unique = 0
        for frame in frames:
            if previous is not None and np.array_equal(previous, frame[::2]):
                continue
            joints = viewer.solve(pose, frame)
            assert joints is not None, 'Reference cannot close'
            for name in reference_angles:
                reference_angles[name].append(joints[name])
            previous = frame[::2].copy()
            unique += 1
        references.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), frames=len(frames), unique_poses=unique))
    changed = {}
    repeats = {}
    for side, offset in (('lf', 0), ('rf', 4)):
        joint_name = side + '1'
        recorded = np.array([p['joints_rad'][joint_name] for p in poses])
        assert np.max(np.abs(np.diff(recorded))) < math.pi, 'Possible assembly-branch discontinuity'
        values = np.concatenate((recorded, reference_angles[joint_name]))
        old = [float(x) for x in tree.find(f'.//joint[@name="{joint_name}"]').get('range').split()]
        # 只向外取整0.01rad以覆盖已到达姿态，不将它解释成额外机械安全余量。
        proposed = [math.floor(float(values.min()) * 100) / 100,
                    math.ceil(float(values.max()) * 100) / 100]
        changed[joint_name] = dict(old_rad=old, proposed_rad=proposed,
                                  observed_rad=[float(values.min()), float(values.max())],
                                  old_outside_count=int(np.count_nonzero((values < old[0]) | (values > old[1]))),
                                  proposed_outside_count=int(np.count_nonzero((values < proposed[0]) | (values > proposed[1]))))
        repeats[side] = {}
        for label, a, b in (('short', offset, offset + 2), ('long', offset + 1, offset + 3)):
            qa, qb = reports[a]['model_joints_rad'][joint_name], reports[b]['model_joints_rad'][joint_name]
            la, lb = reports[a]['model_hip_wheel_xz_length_m'][side], reports[b]['model_hip_wheel_xz_length_m'][side]
            repeats[side][label] = dict(knee_rad=[qa, qb], length_m=[la, lb],
                                       difference_deg=abs(math.degrees(qb - qa)), difference_mm=abs(lb - la) * 1000)
    candidate = original
    for name, item in changed.items():
        pattern = r'(<joint\b[^>]*\bname="' + name + r'"[^>]*\brange=")[^"]*(")'
        replacement = f"{item['proposed_rad'][0]:.2f} {item['proposed_rad'][1]:.2f}"
        candidate, count = re.subn(pattern, lambda m: m[1] + replacement + m[2], candidate)
        assert count == 1, name
    candidate = candidate.replace('采用源 Wheel-Legged-Gym/sim2sim/chuanliantui.xml 的 +Y 实体 rf1 限位（2026-09-24 修正）。',
                                  '2026-11-04：膝折叠限位按USB实测覆盖区间向外取整0.01rad；轴向/零位保持。')
    candidate_tree = ET.fromstring(candidate)
    for name, item in changed.items():
        candidate_tree.find(f'.//joint[@name="{name}"]').set('range', tree.find(f'.//joint[@name="{name}"]').get('range'))
    assert ET.tostring(candidate_tree) == ET.tostring(tree), 'Unexpected model change'
    # 编译时仅临时展开网格目录；交付候选保持源文件的相对路径。
    meshdir = str((source.parent / '../meshes').resolve())
    compiled_text = candidate.replace('meshdir="../meshes"', f'meshdir="{meshdir}"')
    model = mujoco.MjModel.from_xml_string(compiled_text)
    assert all(np.allclose(model.joint(name).range, item['proposed_rad']) for name,item in changed.items())
    assert max(max(p['closure_m']) for p in poses) <= .001
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'original.xml').write_bytes(source_bytes)
    (args.output / 'candidate.xml').write_text(candidate)
    (args.output / 'poses-through-endpoints.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in poses))
    report = dict(kind='Observed mechanical working-range proposal', changed_joints=changed,
                  endpoint_repeatability=repeats, closed_pose_count=len(poses),
                  maximum_closure_m=max(max(p['closure_m']) for p in poses),
                  endpoint_reports=[str(p) for p in args.endpoint_reports],
                  additional_usb_references=references,
                  source_xml=str(source), source_xml_sha256=hashlib.sha256(source_bytes).hexdigest(),
                  candidate_xml_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
                  rounding_rad=.01, source_xml_modified=False, physics_steps=0,
                  caveats=['Manual endpoints have measured repeatability error; not precision hard-stop metrology',
                           'All observed poses are included; two marked extension endpoints alone can miss the longest pose',
                           'Only knee-folding ranges are proposed; independent active-motor protection ranges are not identified',
                           'Eight-channel USB lacks source age, CAN sequence and CRC',
                           'No GPU dynamic replay or powered validation performed'])
    (args.output / 'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)


def check_h7_b_zero_bilateral():
    """Crosscheck a supported four-DM zero pose against the one-side CAD fit.

Read-only analysis: never opens a serial device or changes motor calibration.
The left-side result is conditional on both legs having the same mirrored CAD
pose; a second independent left-side dimension is needed to verify it.
"""

    import mujoco
    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT))
    from scripts.agent.real2sim.fit_h7_b_zero_from_cad import wheel_xz
    from sim2sim.chuanliantui_closed_adapter import ClosedChainAdapter, _PlanarLegGeometry


    from scripts.agent.shared.files import sha256 as sha

    parser = argparse.ArgumentParser(description=check_h7_b_zero_bilateral.__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--original-capture", type=Path, required=True)
    parser.add_argument("--supported-status", type=Path, required=True)
    parser.add_argument("--left-mirror-confirmed", action="store_true",
                        help="user confirmed both legs have the same mirrored CAD pose")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.fit.read_text(encoding="utf-8"))
    original = json.loads((args.original_capture / "report.json").read_text(encoding="utf-8"))
    initial = np.array([original["channels"]["dm{}_pos_rad".format(i)]["mean"]
                        for i in range(4)], dtype=float)
    samples = [json.loads(line) for line in args.supported_status.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(samples) < 25:
        raise RuntimeError("supported capture needs at least 25 samples")
    for entry in samples:
        remote, motor = entry["remote"], entry["motor"]
        if (remote["online"] != 1 or remote["left_switch"] != 2
            or remote["right_switch"] != 2 or remote["permit"] != 0
            or remote["armed"] != 0 or remote["enabled_mask"] != 0
            or motor["online"] != 63 or motor["enabled"] != 0
            or any(value != 0.0 for value in motor["target"])):
            raise RuntimeError("capture is not fully disabled with zero targets")
    current = np.asarray([item["motor"]["dm_pos"] for item in samples], dtype=float)
    if current.shape != (len(samples), 4) or not np.all(np.isfinite(current)):
        raise RuntimeError("invalid DM position capture")
    current_mean = current.mean(axis=0)
    q_right = np.asarray(fit["nearest_solution_front_rear_rad"], dtype=float)
    if q_right.shape != (2,) or not np.all(np.isfinite(q_right)):
        raise RuntimeError("invalid CAD fit")
    # H7 model lf = physical right: front/rear positions are negative input
    # angles. Model rf = physical left: same mirrored CAD pose is positive.
    right_odd = initial[3] + q_right[0]
    right_even = initial[2] + np.pi + q_right[1]
    left_odd = initial[1] + q_right[0]
    left_even = initial[0] + np.pi + q_right[1]
    model_path = ROOT / "sim2sim/chuanliantui.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    right = _PlanarLegGeometry(model, ClosedChainAdapter._SIDES[0])
    left = _PlanarLegGeometry(model, ClosedChainAdapter._SIDES[1])

    def endpoint(geometry, wheel_body, front, rear):
        offset = np.asarray(model.body_pos[model.body(wheel_body).id])[[0, 2]]
        point, knee, _ = wheel_xz(geometry, offset, front, rear)
        return {"front_rear_rad": [float(front), float(rear)],
                "knee_rad": float(knee), "wheel_xz_m": point.tolist()}

    right_now = endpoint(right, "lfwheel", right_odd - current_mean[3],
                         right_even - current_mean[2] - np.pi)
    left_now = endpoint(left, "rfwheel", current_mean[1] - left_odd,
                        current_mean[0] + np.pi - left_even)
    result = {
        "status": ("bilateral CAD zero candidate under user-confirmed mirror pose"
                   if args.left_mirror_confirmed else
                   "right CAD zero candidate; left zero conditional on mirrored same pose"),
        "left_mirror_pose_user_confirmed": args.left_mirror_confirmed,
        "old_capture_dm_pos_zero_rad": initial.tolist(),
        "supported_repeat_samples": len(samples),
        "supported_dm_pos_zero_mean_rad": current_mean.tolist(),
        "supported_dm_pos_zero_std_rad": current.std(axis=0).tolist(),
        "supported_minus_old_rad": (current_mean - initial).tolist(),
        "cad_right_model_input_front_rear_rad": q_right.tolist(),
        "conditional_cad_angle_zero_by_model_side_rad": {
            "lf_physical_right": {"odd_front_dm3": float(right_odd),
                                  "even_rear_dm2": float(right_even)},
            "rf_physical_left": {"odd_front_dm1": float(left_odd),
                                 "even_rear_dm0": float(left_even)},
        },
        "supported_pose_with_conditional_offsets": {
            "physical_right": right_now, "physical_left": left_now,
        },
        "machine_config_dm_zero_unchanged": [0.476998, 1.974491,
                                               0.476998, 1.974491],
        "source_sha256": {"fit": sha(args.fit),
                          "original_report": sha(args.original_capture / "report.json"),
                          "supported_status": sha(args.supported_status),
                          "xml": sha(model_path)},
        "limitations": [
            "The SolidWorks wheel endpoint and arm angles show one side only.",
            "The left offsets use the mirrored pose stated by the user; no independent left-side shaft angle or wheel endpoint was supplied.",
            "This snapshot cannot prove the sign of a moving motor shaft or torque output.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def check_h7_drive_response():
    """Finite offline checks for continuous drive/coast candidates, not acceptance."""
    import csv

    import mujoco
    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(ROOT/'sim2sim'))
    import probe_h7_drive_response as probe

    p = argparse.ArgumentParser(description=check_h7_drive_response.__doc__)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    out = args.out
    metadata = json.loads((out/'parameters.json').read_text())
    models = metadata['models']
    native = out/'check-native';native.mkdir(exist_ok=True)
    library = probe.install_gain(native)
    try:
        firmware = json.loads((ROOT/'artifacts/real2sim/h7-bench-fixed300-20261021/firmware-machine-0.json').read_text())
        for name,digest in {**firmware['source_sha256'],**firmware['protected_sha256']}.items():
            path = ROOT/name
            if name.endswith('multimode_model3023/chuanliantui.xml') and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                path = ROOT/'artifacts/model-versions'/digest/'source/model.xml'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest,name
        module = probe.load_data_module()
        s,pulses = module.load('validation-complete')
        baseline = mujoco.MjModel.from_xml_path(str(s.model_path))
        wheels = [baseline.joint(n).dofadr[0] for n in probe.dynamics.mirror.WHEELS]
        actuators = [baseline.actuator(n+'_motor').id for n in probe.dynamics.mirror.WHEELS]
        fields = ('body_mass','body_inertia','body_pos','body_quat','body_ipos','body_iquat',
                  'jnt_axis','jnt_range','eq_data','eq_solref','eq_solimp','geom_pos','geom_quat',
                  'geom_friction','geom_contype','geom_conaffinity','actuator_ctrlrange','actuator_gear')
        orange = np.asarray(json.loads((probe.OLD/'report.json').read_text())['models']['free_armature']['additional_parameters'])
        for name,item in models.items():
            candidate = mujoco.MjModel.from_xml_path(str(out/(name+'.xml')))
            for field in fields:
                np.testing.assert_allclose(getattr(candidate,field),getattr(baseline,field),atol=1e-12,rtol=1e-12)
            for field in probe.dynamics.FIELDS:
                np.testing.assert_array_equal(np.delete(getattr(candidate,'dof_'+field),wheels),np.delete(getattr(baseline,'dof_'+field),wheels))
            for field in ('actuator_gaintype','actuator_gainprm','actuator_biasprm','actuator_biastype'):
                np.testing.assert_array_equal(np.delete(getattr(candidate,field),actuators,axis=0),np.delete(getattr(baseline,field),actuators,axis=0))
            np.testing.assert_array_equal(np.asarray(item['additional_parameters'])[:,0],orange[:,0])
            for stage in item['optimization'].values():
                for trace in stage:assert trace['calls'] == metadata['budget_each_stage_per_wheel']
        saved = list(csv.DictReader((out/'predictions.csv').open()))
        max_difference,checked = 0.,0
        for pulse in pulses:
            for name,item in models.items():
                losses,gain = np.asarray(item['additional_parameters']),np.asarray(item['drive_gain'])
                q,v = probe.bench(pulse,losses,gain)
                expected = pulse.sampled(v)
                got = [float(r['predicted_rad_s']) for r in saved if r['split']=='validation' and r['model']==name and int(r['pulse'])==pulse.info['number']]
                assert len(got) == len(expected)
                max_difference = max(max_difference,float(np.max(abs(expected-got))));checked += len(got)
                q2,v2 = probe.bench(pulse,losses,gain)
                assert np.array_equal(q,q2) and np.array_equal(v,v2)
        assert max_difference < 1e-9
        perturbations = []
        for name,item in models.items():
            for column in (0,1):
                for multiplier in (.99,1.01):
                    changed = {**item,'drive_gain':np.asarray(item['drive_gain']).copy()}
                    changed['drive_gain'][:,column] *= multiplier
                    rows = probe.predict_rows(module,pulses,{name:changed},'validation_diagnostic')
                    error = [r['error_rad_s'] for r in rows if r['phase'] != 'edge_or_initial']
                    perturbations.append({'model':name,'parameter':metadata['gain_order'][column],
                                          'multiplier':multiplier,'stats':probe.dynamics.stats(error)})
        result = {'passed':True,'scope':'finite source/XML/continuous integration/repeat checks; not calibration acceptance',
                  'firmware_sources_and_recorded_protected_hashes_verified':True,'candidate_protected_fields':list(fields),
                  'same_inertia_as_orange_both_candidates':True,'validation_predictions_recomputed':checked,
                  'max_saved_difference':max_difference,'repeated_identical_prediction_bitwise_equal':True,
                  'drive_parameter_1pct_sensitivity':perturbations}
        probe.save(out/'verification.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    finally:
        mujoco.set_mjcb_act_gain(None)


def check_h7_joint_limit_calibration():
    """Check applied knee ranges, all saved poses and endpoint reconstruction; zero integration."""

    import numpy as np

    from scripts.agent.real2sim import view_h7_joint_limits as viewer
    from scripts.agent.real2sim.report_h7_joint_endpoint import read_jsonl

    parser = argparse.ArgumentParser(check_h7_joint_limit_calibration.__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--firmware-source-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = json.loads((args.calibration / 'report.json').read_text())
    source = Path(report['source_xml'])
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert source_hash == report['candidate_xml_sha256']
    pose = viewer.mirror.MirrorPose(machine_config=viewer.CONFIG)
    pose.data.qpos[:7] = (0., 0., .8, 1., 0., 0., 0.)

    def outside(joints):
        return [name for name, q in joints.items() if pose.model.joint(name).limited[0]
                and not pose.model.joint(name).range[0] <= q <= pose.model.joint(name).range[1]]

    endpoints = []
    for directory in report['endpoint_reports']:
        endpoint = json.loads((Path(directory) / 'report.json').read_text())
        for name, q in endpoint['model_joints_rad'].items():
            pose.data.qpos[pose.model.joint(name).qposadr[0]] = q
        values = np.empty(8)
        values[::2] = endpoint['firmware_position_median_rad']
        values[1::2] = endpoint['feedback_torque_median_nm']
        joints = viewer.solve(pose, values)
        assert joints is not None and not outside(joints)
        difference = max(abs(joints[n] - q) for n,q in endpoint['model_joints_rad'].items())
        assert difference < 1e-8
        endpoints.append(dict(mark=endpoint['mark_index'], max_pose_difference_rad=difference,
                              closure_m=list(pose.residual_m), outside=[]))
    poses = read_jsonl(args.calibration / 'poses-through-endpoints.jsonl')
    assert len(poses) == report['closed_pose_count'] and all(not outside(p['joints_rad']) for p in poses)
    references = []
    for ref in report['additional_usb_references']:
        raw = Path(ref['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == ref['sha256']
        frames = viewer.JointFrames().feed(raw)
        previous = None
        for values in frames:
            if previous is not None and np.array_equal(previous, values[::2]):
                continue
            joints = viewer.solve(pose, values)
            assert joints is not None and not outside(joints)
            previous = values[::2].copy()
        references.append(dict(path=ref['path'], frames=len(frames), outside=[]))
    expected = json.loads(args.firmware_source_manifest.read_text())
    h7 = viewer.ROOT / 'deployment/H7_RL_ros'
    actual = {str(p.relative_to(h7)):hashlib.sha256(p.read_bytes()).hexdigest() for p in h7.rglob('*')
              if p.is_file() and p.suffix.lower() in {'.c', '.h', '.ioc', '.s', '.ld'}}
    assert expected == actual
    result = dict(ok=True, source_xml_sha256=source_hash, checked_endpoints=endpoints,
                  recorded_pose_count=len(poses), outside_model_limits=0, references=references,
                  unchanged_firmware_source_files=len(actual), physics_steps=0, gpu_dynamics_tested=False)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


def check_h7_leg_test_mode():
    """Exercise the actual H7_ros RC decoder and leg-test solver with host stubs."""
    import os
    import subprocess
    import tempfile

    from scripts.agent.real2sim.check_h7_output_capture import extract

    ROOT = Path(__file__).resolve().parents[3]
    H7 = ROOT / 'deployment/H7_RL_ros'

    parser = argparse.ArgumentParser(check_h7_leg_test_mode.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rc = (H7 / 'imcalib/task/rc_command.c').read_text()
    act = (H7 / 'imcalib/task/task_actuation.c').read_text()
    harness = r'''
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define DR16_SW_UP 1
#define DR16_SW_DOWN 2
#define DR16_SW_MID 3
#define DR16_CH_LIMIT 660
#define RC_DEADBAND_LEN 10
#define RC_DEADBAND_VEL 10
#define RC_DEADBAND_YAW 10
#define CTRL_STRATEGY_RL 0
#define CTRL_STRATEGY_LQR 1
#define CTRL_STRATEGY_DISABLE 2
#define CTRL_STRATEGY_COMPENSATION 4
#define CTRL_STRATEGY_WHEEL_BENCH 5
#define CTRL_STRATEGY_LEG_TEST 6
#define CTRL_STRATEGY_JOINT_CAPTURE 7
#define GAS_SPRING_COMP_ENABLE 1
#define MACHINE_DEFAULT 0
#define MACHINE_ID_BIG_WHEELLEG 0
#define MACHINE_RL_HEIGHT_MIN .2f
#define MACHINE_RL_HEIGHT_MAX .3f
#define MACHINE_RL_LEG_TO_HEIGHT .03f
#define MACHINE_LQR_DT .001f
#define DM_MOTOR_NUM 4
#define FAULT_NONE 0
typedef struct {int16_t ch1,ch2,wheel;uint8_t s1,s2,online;} dr16_t;
typedef struct {float vel,yaw,len,leg_test_rate;int32_t leg_test_steps;uint8_t leg_test_arm,s1,s2,online;struct {int strategy;uint8_t rc_enable,engage;} mode;} rc_command_t;
typedef struct {float kp,kd;} pid_config_t;
typedef struct {float virtual_leg_length,d_virtual_leg_length;uint8_t valid,force_valid;} leg_output_t;
typedef struct {leg_output_t output;} leg_state_t;
typedef struct {float dm[4],dji[2];uint8_t valid;} torque_output_t;
typedef struct {struct {float vel_max,yaw_max,len_init,len_rate;} rc;struct {uint8_t configured;} rl;struct {pid_config_t leg_len[2];} lqr;float leg_len_min,leg_len_max,dm_trq_clamp;uint8_t lqr_configured;void *spring,*gravity;} machine_t;
static machine_t config={.rc={3.f,5.f,.15f,.2f},.rl={1},.lqr={{{2300.f,25000.f},{2300.f,25000.f}}},.leg_len_min=.14f,.leg_len_max=.33f,.dm_trq_clamp=54.f,.lqr_configured=1};
static machine_t *machine=&config;
static struct {float len_min,len_max;} gain={.15f,.31f};
static struct {uint8_t reserved;} wheel_bench;
static struct {leg_state_t left,right;struct {uint8_t online;float leg_test_rate;int32_t leg_test_steps;} rc;uint8_t drive;} control_frame;
static uint32_t ctrl_fault;
static float leg_test_target[2],leg_test_goal[2];static int32_t leg_test_applied_steps;static uint8_t leg_test_running,leg_test_blocked,leg_test_recovering;
static uint16_t leg_test_wait_ticks;
static int16_t DR16_Deadline(int16_t v,int d) {return abs(v)<=d?0:v;}
static void *LQR_Gain_Info_raw(void) {return &gain;}
#define LQR_Gain_Info() ((__typeof__(&gain)) LQR_Gain_Info_raw())
static float clampf(float x,float lo,float hi) {return fminf(fmaxf(x,lo),hi);}
static void Torque_Output_Clear(torque_output_t *t) {memset(t,0,sizeof(*t));}
static int force_nan;
static uint8_t Leg_Force_Map_Forward(const leg_state_t *leg,float force,float swing,float out[2]) {
 assert(leg->output.force_valid && swing==0.f);out[0]=force_nan?NAN:force*.2f;out[1]=force*.3f;return 1;}
@AXIS@
@RC@
@SOLVER@
static void step(rc_command_t *cmd, dr16_t *r, int n) {for(int i=0;i<n;i++) Rc_Command_Update(cmd,r,.001f);}
static void reset_solver(float left,float right) {
 leg_test_running=leg_test_blocked=leg_test_recovering=0;leg_test_wait_ticks=0;leg_test_applied_steps=0;
 memset(leg_test_target,0,sizeof(leg_test_target));memset(leg_test_goal,0,sizeof(leg_test_goal));
 control_frame.drive=control_frame.rc.online=1;control_frame.rc.leg_test_rate=0;control_frame.rc.leg_test_steps=0;ctrl_fault=0;force_nan=0;
 control_frame.left.output=(leg_output_t){left,0,1,1};control_frame.right.output=(leg_output_t){right,0,1,1};
}
static void run_solver(torque_output_t *torque,int n,int follow) {
 for(int i=0;i<n;i++) {
  Torque_Output_Clear(torque);solve_leg_test(torque);
  if(torque->valid){assert(torque->dji[0]==0 && torque->dji[1]==0);for(int j=0;j<4;j++)assert(fabsf(torque->dm[j])<=40.f);}
  if(follow){control_frame.left.output.virtual_leg_length=leg_test_target[0];control_frame.right.output.virtual_leg_length=leg_test_target[1];}
 }
}
int main(void) {
 rc_command_t cmd={0};dr16_t r={.s1=DR16_SW_MID,.s2=DR16_SW_DOWN,.online=1};
 step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_LQR && cmd.mode.rc_enable && !cmd.mode.engage);
 for(int left=1;left<=3;left++){for(int right=1;right<=3;right++){r.s1=left;r.s2=right;step(&cmd,&r,1);assert((cmd.mode.strategy==CTRL_STRATEGY_LQR)==(left==DR16_SW_MID && right!=DR16_SW_UP));assert(cmd.mode.strategy!=CTRL_STRATEGY_JOINT_CAPTURE);}}
 r.s1=DR16_SW_DOWN;r.s2=DR16_SW_MID;r.wheel=0;step(&cmd,&r,500);assert(cmd.leg_test_arm==1);
 r.s2=DR16_SW_DOWN;r.s1=DR16_SW_MID;step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_LQR && !cmd.mode.engage);
 r.s1=DR16_SW_DOWN;r.s2=DR16_SW_MID;step(&cmd,&r,1100);r.s2=DR16_SW_DOWN;step(&cmd,&r,5100);r.s1=DR16_SW_MID;step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_LQR && !cmd.mode.engage);
 r.s1=DR16_SW_DOWN;r.s2=DR16_SW_MID;r.wheel=660;step(&cmd,&r,1100);assert(cmd.leg_test_arm==0 && cmd.leg_test_steps==0);
 r.wheel=0;step(&cmd,&r,1100);assert(cmd.leg_test_arm==2);step(&cmd,&r,10000);assert(cmd.leg_test_arm==2);
 r.s2=DR16_SW_DOWN;step(&cmd,&r,1);r.s1=DR16_SW_MID;step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_LEG_TEST && cmd.leg_test_steps==0);
 step(&cmd,&r,110);r.wheel=660;step(&cmd,&r,1);assert(cmd.leg_test_steps==1);
 step(&cmd,&r,3000);assert(cmd.leg_test_steps==1); /* 按住不连跳。 */
 r.wheel=-660;step(&cmd,&r,1000);assert(cmd.leg_test_steps==1); /* 未回中直接反向不跳。 */
 r.wheel=0;step(&cmd,&r,50);r.wheel=-660;step(&cmd,&r,1);assert(cmd.leg_test_steps==1);
 r.wheel=0;step(&cmd,&r,110);r.wheel=-660;step(&cmd,&r,1);assert(cmd.leg_test_steps==0);
 step(&cmd,&r,3000);assert(cmd.leg_test_steps==0);
 r.s2=DR16_SW_MID;step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_DISABLE);
 r.s1=DR16_SW_UP;r.s2=DR16_SW_UP;step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_DISABLE);
 r.s1=DR16_SW_DOWN;r.s2=DR16_SW_DOWN;step(&cmd,&r,1);r.s1=DR16_SW_MID;r.s2=DR16_SW_MID;step(&cmd,&r,1);assert(cmd.mode.strategy==CTRL_STRATEGY_LQR && cmd.mode.engage);
 r.online=0;step(&cmd,&r,1);assert(!cmd.mode.rc_enable && cmd.leg_test_steps==0);
 torque_output_t torque={0};reset_solver(.2f,.24f);control_frame.drive=0;
 run_solver(&torque,1000,0);assert(leg_test_blocked && !torque.valid);control_frame.drive=1;run_solver(&torque,1,0);assert(!torque.valid);
 reset_solver(.2f,.24f);control_frame.rc.leg_test_steps=7;run_solver(&torque,1,0);
 assert(torque.valid && torque.dm[0]==0 && leg_test_target[0]==.2f && leg_test_goal[1]==.24f);
 control_frame.rc.leg_test_rate=.05f;run_solver(&torque,1000,0);assert(leg_test_target[0]==.2f); /* 不重放接管前步数，也不再按速率累加。 */
 control_frame.rc.leg_test_steps=8;run_solver(&torque,1,0);
 assert(fabsf(leg_test_goal[0]-.21f)<1e-7f && leg_test_target[0]>.2f && leg_test_target[0]<.200051f);
 run_solver(&torque,400,0);assert(fabsf(leg_test_target[0]-.21f)<1e-7f && fabsf(leg_test_target[1]-.25f)<1e-7f);
 run_solver(&torque,3000,0);assert(fabsf(leg_test_goal[0]-.21f)<1e-7f && fabsf(leg_test_target[0]-.21f)<1e-7f);
 control_frame.rc.leg_test_steps=7;control_frame.rc.leg_test_rate=-.05f;run_solver(&torque,400,0);assert(fabsf(leg_test_target[0]-.2f)<1e-7f);
 control_frame.rc.leg_test_steps=1000;run_solver(&torque,4000,0);assert(leg_test_goal[0]==.33f && leg_test_target[1]==.33f);
 control_frame.rc.leg_test_steps=-1000;run_solver(&torque,5000,0);assert(leg_test_goal[0]==.14f && leg_test_target[1]==.14f);
 control_frame.drive=0;run_solver(&torque,1,0);assert(leg_test_blocked && !torque.valid);control_frame.drive=1;run_solver(&torque,1,0);assert(!torque.valid);
 reset_solver(.1f,.2f);run_solver(&torque,1,0);assert(leg_test_target[0]==.1f);run_solver(&torque,1,0);assert(leg_test_target[0]==.14f && torque.dm[0]>0);
 reset_solver(.33109847f,.3397248f);run_solver(&torque,1,0);assert(leg_test_recovering && torque.dm[0]==0);
 control_frame.rc.leg_test_steps=1;control_frame.rc.leg_test_rate=.05f;run_solver(&torque,100,0);assert(leg_test_goal[0]==.33109847f && torque.dm[2]==0);
 control_frame.rc.leg_test_steps=0;control_frame.rc.leg_test_rate=-.05f;run_solver(&torque,1,0);
 assert(fabsf(leg_test_goal[0]-.32109847f)<1e-7f && leg_test_target[0]>.3310f && torque.dm[0]<0);
 run_solver(&torque,250,1);assert(leg_test_recovering && leg_test_target[1]<=.33f);
 control_frame.rc.leg_test_rate=0;run_solver(&torque,1,1);assert(!leg_test_recovering);
 control_frame.rc.leg_test_steps=1;run_solver(&torque,400,0);assert(leg_test_target[0]<=.33f && leg_test_target[1]<=.33f);
 leg_test_goal[0]=leg_test_goal[1]=leg_test_target[0]=leg_test_target[1]=.317096412f;
 control_frame.left.output=(leg_output_t){.329116136f,0,1,1};control_frame.right.output=(leg_output_t){.330134511f,0,1,1};
 run_solver(&torque,1,0);assert(torque.valid && !leg_test_blocked && torque.dm[2]<0 && torque.dm[3]<0);
 control_frame.right.output.d_virtual_leg_length=-2.f;run_solver(&torque,1,0);assert(torque.dm[2]==0 && torque.dm[3]==0 && !leg_test_blocked);
 control_frame.right.output.d_virtual_leg_length=0;
 control_frame.left.output=(leg_output_t){.139f,0,1,1};control_frame.right.output=(leg_output_t){.3f,0,1,1};
 leg_test_goal[0]=leg_test_target[0]=.14f;run_solver(&torque,1,0);assert(torque.dm[0]>0 && torque.dm[1]>0);
 control_frame.left.output.d_virtual_leg_length=2.f;run_solver(&torque,1,0);assert(torque.dm[0]==0 && torque.dm[1]==0);
 control_frame.left.output.d_virtual_leg_length=0;control_frame.rc.leg_test_steps-=10;run_solver(&torque,4000,0);assert(leg_test_goal[0]==.14f && torque.dm[0]>=0);
 control_frame.left.output.force_valid=0;run_solver(&torque,1,0);assert(leg_test_blocked && !torque.valid);
 control_frame.left.output.force_valid=1;leg_test_blocked=0;control_frame.left.output.virtual_leg_length=NAN;run_solver(&torque,1,0);assert(leg_test_blocked && !torque.valid);
 control_frame.left.output.virtual_leg_length=.2f;leg_test_blocked=0;control_frame.rc.online=0;run_solver(&torque,1,0);assert(leg_test_blocked && !torque.valid);
 control_frame.rc.online=1;leg_test_blocked=0;ctrl_fault=1;run_solver(&torque,1,0);assert(leg_test_blocked && !torque.valid);
 reset_solver(.2f,.2f);run_solver(&torque,1,0);force_nan=1;run_solver(&torque,1,0);assert(leg_test_blocked && !torque.valid);
 return 0;
}
'''.replace('@AXIS@', extract(rc, 'Rc_Axis')).replace('@RC@', extract(rc, 'Rc_Command_Update')).replace('@SOLVER@', extract(act, 'solve_leg_test'))
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / 'check.c'; source.write_text(harness)
        exe = Path(tmp) / 'check'
        subprocess.run([os.environ.get('CC','cc'),'-std=gnu11','-Wall','-Werror',str(source),'-lm','-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
        dispatch = r'''
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#define DM_MOTOR_NUM 4
#define DJI_MOTOR_NUM 2
#define DJI_MOTOR_WHEEL_LFT 0
#define DJI_MOTOR_WHEEL_RGT 1
#define CTRL_STRATEGY_RL 0
#define CTRL_STRATEGY_COMPENSATION 4
#define CTRL_STRATEGY_WHEEL_BENCH 5
#define CTRL_STRATEGY_LEG_TEST 6
#define CTRL_STRATEGY_JOINT_CAPTURE 7
#define RL_RECOVERY_NORMAL 3
#define RL_RECOVERY_RECOVER 2
#define FAULT_NONE 0
#define HAL_OK 0
#define taskENTER_CRITICAL() ((void)0)
#define taskEXIT_CRITICAL() ((void)0)
typedef struct {float dm[4],dji[2];uint8_t valid;} torque_output_t;
typedef struct {uint8_t bench;} compensation_debug_t;
typedef struct {uint32_t tick_ms,policy_sequence;uint16_t flags;} mirror_output_snapshot_t;
static uint64_t output_dispatch_started_ns;
static struct {uint32_t sequence;} mirror_output_snapshot;
static struct {uint32_t reset_count;} action_state;
static struct {uint8_t drive;} control_frame;
static struct {uint8_t reserved;} wheel_bench;
static struct {struct {uint8_t phase,has_stood;} recovery;} rl_control;
static struct {struct {int strategy;} mode;} rc_command;
static compensation_debug_t pending_compensation,compensation_debug;
static uint8_t ctrl_strategy,torque_output_enabled=1,leg_test_running=1,leg_test_blocked;
static struct {uint8_t running,blocked;} joint_capture;
static uint32_t ctrl_fault;static float rl_output_dm_cmd_nm[4],rl_output_wheel_cmd_nm[2];
static uint8_t output_debug_dm_sent,output_debug_dji_sent,allow=1;
static unsigned zero_calls,drive_calls;static float sent_wheels[2],sent_dm[4];
static uint64_t Mono_Ns_Get(void){return 10000;}
static void Latency_Dispatch_Begin(uint32_t a,uint32_t b,uint32_t c){(void)a;(void)b;(void)c;}
static uint32_t HAL_GetTick(void){return 0;}
static uint8_t Wheel_Bench_Output_Valid(uint32_t a){(void)a;return 0;}
static uint8_t Robot_Control_Enable_Allowed(void){return allow;}
static int Dm_Send_Zero(void){zero_calls++;memset(sent_dm,0,sizeof(sent_dm));return 0;}
static int Dji_All_Stop(void){sent_wheels[0]=sent_wheels[1]=0;return 0;}
static int Dm_Send_Torque(float *a){drive_calls++;memcpy(sent_dm,a,sizeof(sent_dm));return 0;}
static int Dji_Send_Wheel_Torque(float a,float b){sent_wheels[0]=a;sent_wheels[1]=b;return 0;}
static void Mirror_Output_Publish(mirror_output_snapshot_t *d,const torque_output_t *a){(void)d;(void)a;}
@DISPATCH@
int main(void){
 torque_output_t t={{4,5,6,7},{0,0},1};mirror_output_snapshot_t d={0};
 ctrl_strategy=CTRL_STRATEGY_LEG_TEST;rc_command.mode.strategy=ctrl_strategy;control_frame.drive=1;
 output_dispatch(&t,&d);assert(drive_calls==1 && sent_dm[0]==4 && sent_wheels[0]==0 && sent_wheels[1]==0 && !leg_test_blocked);
 ctrl_fault=1;output_dispatch(&t,&d);assert(zero_calls==1 && leg_test_blocked && sent_dm[0]==0 && sent_wheels[0]==0 && sent_wheels[1]==0);
 ctrl_fault=0;allow=0;leg_test_blocked=0;output_dispatch(&t,&d);assert(zero_calls==2 && leg_test_blocked);
 allow=1;ctrl_strategy=CTRL_STRATEGY_JOINT_CAPTURE;rc_command.mode.strategy=ctrl_strategy;joint_capture.running=1;
 output_dispatch(&t,&d);assert(sent_dm[0]==4 && !joint_capture.blocked);
 ctrl_fault=1;output_dispatch(&t,&d);assert(sent_dm[0]==0 && joint_capture.blocked);
 return 0;
}
'''.replace('@DISPATCH@', extract(act, 'output_dispatch'))
        (Path(tmp) / 'dispatch.c').write_text(dispatch)
        subprocess.run([os.environ.get('CC','cc'),'-std=gnu11','-Wall','-Werror',str(Path(tmp)/'dispatch.c'),'-lm','-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump({'passed':True,'step_mm':10,'hold_does_not_repeat':True,'center_rearm_ms':100,'slew_limit_m_s':.05,'scope':'actual RC and leg solver with synthetic state/map stubs; no full scheduler, hardware or physics'},f,indent=2)
    print('Actual RC arming and leg solver checks passed')


def check_h7_zero_board():
    """Read-only board/CAD check of four zero-pose virtual leg angles.

Uses a disabled 2701 observation capture and a separate disabled STATUS
capture. It never opens a serial device or sends a motor command.
"""

    import mujoco
    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT))
    from sim2sim.chuanliantui_closed_adapter import ClosedChainAdapter, _PlanarLegGeometry


    from scripts.agent.shared.files import sha256 as sha


    def wrap(angle):
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    parser = argparse.ArgumentParser(description=check_h7_zero_board.__doc__)
    parser.add_argument("--bilateral-fit", type=Path, required=True)
    parser.add_argument("--diag-records", type=Path, required=True)
    parser.add_argument("--status-records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.bilateral_fit.read_text(encoding="utf-8"))
    if not fit.get("left_mirror_pose_user_confirmed"):
        raise RuntimeError("left mirrored pose was not user-confirmed")
    board = [json.loads(line) for line in args.diag_records.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    samples = [item for item in board if item.get("event") == "sample"]
    status = [json.loads(line) for line in args.status_records.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(samples) < 100 or len(status) < 25:
        raise RuntimeError("insufficient disabled samples")
    for item in samples:
        header = item["header"]
        if header["layout"] != 2701 or header["online_mask"] != 63 or header["dm_enabled_mask"] != 0:
            raise RuntimeError("diagnostic was not fully online and DM-disabled")
        if len(item["obs"]) != 25:
            raise RuntimeError("observation dimension mismatch")
    for item in status:
        remote, motor = item["remote"], item["motor"]
        if (remote["online"] != 1 or remote["left_switch"] != 2
            or remote["right_switch"] != 2 or remote["armed"] != 0
            or remote["permit"] != 0 or remote["enabled_mask"] != 0
            or motor["online"] != 63 or motor["enabled"] != 0
            or any(value != 0.0 for value in motor["target"])):
            raise RuntimeError("STATUS capture was not safe and disabled")
    dm = np.asarray([item["motor"]["dm_pos"] for item in status], dtype=float)
    if dm.shape != (len(status), 4) or not np.all(np.isfinite(dm)):
        raise RuntimeError("nonfinite or wrong-sized DM feedback")
    if np.max(np.ptp(dm, axis=0)) > 0.005:
        raise RuntimeError("supported zero pose moved during STATUS capture")
    pos = np.mean(dm, axis=0)
    zeros = fit["conditional_cad_angle_zero_by_model_side_rad"]
    model = mujoco.MjModel.from_xml_path(str(ROOT / "sim2sim/chuanliantui.xml"))
    left_model = _PlanarLegGeometry(model, ClosedChainAdapter._SIDES[0])
    right_model = _PlanarLegGeometry(model, ClosedChainAdapter._SIDES[1])
    lf_front = -wrap(pos[3] - zeros["lf_physical_right"]["odd_front_dm3"])
    lf_rear = -wrap(pos[2] + np.pi - zeros["lf_physical_right"]["even_rear_dm2"])
    rf_front = wrap(pos[1] - zeros["rf_physical_left"]["odd_front_dm1"])
    rf_rear = wrap(pos[0] + np.pi - zeros["rf_physical_left"]["even_rear_dm0"])
    lf_knee, _ = left_model.knee_and_jacobian(lf_front, lf_rear)
    rf_knee, _ = right_model.knee_and_jacobian(rf_front, rf_rear)
    expected = np.array((lf_front, lf_knee, rf_front, rf_knee), dtype=float)
    defaults = np.array((-0.06, 0.10, 0.06, -0.10), dtype=float)
    actual = np.asarray([item["obs"][9:13] for item in samples], dtype=float) + defaults
    if not np.all(np.isfinite(actual)):
        raise RuntimeError("nonfinite board joint observation")
    difference = actual - expected
    max_error = np.max(np.abs(difference), axis=0)
    if np.max(max_error) > 0.002:
        raise RuntimeError("board zero observation differs from independent CAD reference: "
                           + str(max_error.tolist()))
    result = {
        "result": "pass", "scope": "disabled same-pose numerical board/CAD comparison only; no physical sign or torque proof",
        "diagnostic_samples": len(samples), "status_samples": len(status),
        "dm_pos_zero_rad_mean": pos.tolist(),
        "expected_joint_pos_lf0_lf1_rf0_rf1_rad": expected.tolist(),
        "board_joint_pos_mean_rad": np.mean(actual, axis=0).tolist(),
        "max_abs_joint_pos_error_rad": max_error.tolist(),
        "source_sha256": {"fit": sha(args.bilateral_fit), "diag": sha(args.diag_records),
                          "status": sha(args.status_records)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
