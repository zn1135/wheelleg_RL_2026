"""Build current old-car firmware with EIDE/AC5; never flash or command hardware.

Use a separate generated params file so an open IDE cannot restore a stale
source list while the CLI build is running. Project source registration remains
in .eide/eide.yml and the Keil project.
"""
import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--builder',type=Path,default=Path.home()/'.vscode/extensions/cl.eide-3.27.2/res/tools/win32/unify_builder/unify_builder.exe')
    args=p.parse_args()
    original=ROOT/'build/CtrBoard-H7_ALL/builder.params'
    config=json.loads(original.read_text(encoding='utf-8'))
    config['sourceList']=[n for n in config['sourceList'] if not n.endswith('/joint_sysid.c')]
    for n in ['imcalib/Algorithm/process/pace2_process.c','imcalib/task/control/control_fault.c',
              'imcalib/task/control/system_identification/pace2_suspended.c']:
        if n not in config['sourceList']:config['sourceList'].append(n)
    params=ROOT/'build/pace2_builder.params'
    params.write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    files={ROOT/n for n in config['sourceList'] if (ROOT/n).is_file()}
    for directory in config['incDirs']:
        files.update((ROOT/directory).glob('*.h'))
    hashes={str(n.relative_to(ROOT)).replace('\\','/'):sha(n) for n in sorted(files)}
    run=subprocess.run([str(args.builder),'-p',str(params),'--no-color'],cwd=ROOT,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log=ROOT/'build/CtrBoard-H7_ALL/pace2_build.log'
    log.write_bytes(run.stdout)
    print(run.stdout.decode('utf-8',errors='replace'))
    run.check_returncode()
    if any(sha(ROOT/n)!=v for n,v in hashes.items()):
        raise RuntimeError('source changed during build; build identity not accepted')
    output=ROOT/'build/CtrBoard-H7_ALL'
    gyro_filter_source=(ROOT/'imcalib/Algorithm/rl/rl_observation.c').read_text(encoding='utf-8')
    gyro_filter_match=re.search(r'#define RL_GYRO_X_LPF_HZ ([0-9.]+)f',gyro_filter_source)
    identity={'created_utc':datetime.now(timezone.utc).isoformat(),
              'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'dirty_worktree':bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)),
              'rl_gyro_x_lowpass_hz':float(gyro_filter_match.group(1)) if gyro_filter_match else 0.0,
              'rl_gyro_x_lowpass_removed':gyro_filter_match is None,
              'layout':int(re.search(r'#define PACE2_LAYOUT_ID (\d+)u',(ROOT/'imcalib/common/inc/pace2_types.h').read_text(encoding='utf-8')).group(1)),
              'training_contract':'782d675f01403df63d2e98936d36e51c38aab056',
              'collection_profile':'high-frequency supplement: 4 fit forward + 4 validation reverse, 30s each, no probe or automatic amplitude escalation',
              'segment_count':8,'amplitude_rad':0.20,'extra_20Nm_gate':False,
              'user_overrides':'start formal 8 segments directly at0.20rad for all axes and directions; do not add20Nm manual/firmware threshold; final +/-40Nm unchanged',
              'start_mode':'MID/UP automatically prepares 0.255m/0deg; left-stick forward edge starts READY or advances completed WAIT; running edges ignored',
              'preparation':{'length_m':0.255,'swing_rad':0.0,'kp':60.0,'kd':2.0,'move_us':3000000,'stable_us':300000,
                             'length_tolerance_m':0.010,'angle_readiness_gate':False},
              'length_pd':{'kp_N_per_m':[2200.0,2200.0],'kd_Ns_per_m':[25.0,25.0],'force_limit_N':[5000.0,5000.0],
                           'phases':'PREP/READY and formal/WAIT/DONE; PREP reference ramps from measured initial lengths to0.255m over3s',
                           'parameter_source':'machine->lqr.pd.leg_len: kp, kd*MACHINE_LQR_DT, max_output; same PID_PD_Velocity_Update helper as original non-NORMAL leg PD'},
              'formal_control':'joint P20/D1 plus virtual-length PD mapped by shared Leg_Force_Map_Forward; total output +/-40Nm; >10mm error corrects without withdrawal',
              'geometry_length_upper_gate':False,
              'xml_knee_guard_enabled':False,
              'strategy':6,'kp':20,'kd':1,'pd_us':2000,'hip_limit_nm':40,
              'artifact_sha256':{n:sha(output/n) for n in ['CtrBoard-H7_ALL.hex','CtrBoard-H7_ALL.bin','CtrBoard-H7_ALL.axf']},
              'source_sha256':hashes,'board_written':False,
              'calibration_source':{n:(ROOT/n).read_text(encoding='utf-8') for n in
                  ['imcalib/config/machine_config.c','imcalib/config/machine_config.h','imcalib/task/service/inc/leg_feedback.h']},
              'notes':'source/build identity only; no flash, USB transport or loaded bench proof'}
    (output/'pace2_build_identity.json').write_text(json.dumps(identity,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Build identity:',output/'pace2_build_identity.json')


if __name__=='__main__':main()
