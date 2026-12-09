"""Extract and audit the PACE2 v5 handoff before any simulation."""

import argparse
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZipFile

import numpy as np

from scripts.agent.real2sim.pace2_16seg_common import (
    AXES, GROUPS, OUT, SIGN, TABLE_PATH, ZIP, ZIP_SHA, chirp, controller, geometry, load_json, read, segments, sha, write_json,
)


def verify_archive(archive_path,out):
    assert sha(archive_path)==ZIP_SHA
    target = out/'handoff'
    with ZipFile(archive_path) as archive:
        index, = [i.filename for i in archive.infolist() if i.filename.endswith('/SHA256SUMS')]
        root = PurePosixPath(index).parent
        payload = archive.read(index)
        wanted = {}
        for line in payload.decode('utf-8-sig').splitlines():
            digest,name = line.split(maxsplit=1); name=name.removeprefix('./')
            assert re.fullmatch('[a-f0-9]{64}',digest) and name not in wanted
            wanted[name]=digest
        members = {str(PurePosixPath(i.filename).relative_to(root)):i for i in archive.infolist() if not i.is_dir()}
        assert set(members)==set(wanted)|{'SHA256SUMS'}
        for name,i in members.items():
            path=PurePosixPath(name)
            assert not path.is_absolute() and '..' not in path.parts and '\\' not in name
            assert ((i.external_attr>>16)&0o170000)!=0o120000
            f=target/name
            if not f.exists():
                f.parent.mkdir(exist_ok=True,parents=True)
                with archive.open(i) as source,f.open('xb') as dest:
                    shutil.copyfileobj(source,dest)
            if name=='SHA256SUMS':
                assert f.read_bytes()==payload
            else:
                assert sha(f)==wanted[name],name
    return target,wanted


def check(log,raw):
    joint,aux,request,length,valid=controller(log['q_firmware'],log['v_firmware'],log['target_firmware'])
    assert valid.all()
    closure=geometry(log['q_firmware'],log['v_firmware'],firmware=False)[3]
    assert (log['model_sign']==SIGN).all()
    for name in ('q','v','target','request','feedback'):
        np.testing.assert_array_equal(log[name+'_model'],log[name+'_firmware']*SIGN)
    assert (log['kp']==20).all() and (log['kd']==1).all() and (log['limit']==40).all()
    np.testing.assert_allclose(log['length_reference_m'],.255,rtol=0,atol=1e-7)
    np.testing.assert_array_equal(log['target_firmware'][0],log['center_firmware'][0])
    _,phase,envelope=chirp(log)
    amplitude = log['meta']['amplitude_rad']
    qtarget=log['center_firmware'].copy()
    axis=log['axis_id']; qtarget[:,axis]+=SIGN[axis]*amplitude*envelope*np.sin(phase)
    cols=('sequence','elapsed_us','flags','fault','saturated_mask','reason','board_drops','phase',
          *('submit_status_'+a.lower() for a in AXES),'wheel_request_l_nm','wheel_request_r_nm','completed_mask')
    csv=np.genfromtxt(raw/log['meta']['file'],names=True,usecols=cols,encoding='utf-8-sig',delimiter=',')
    assert len(csv)==len(joint)+1 and int(csv['elapsed_us'][-1])==30_000_000
    assert int(csv['completed_mask'][-1])&(1<<int(log['segment'][0]))
    for k in ('sequence','elapsed_us','flags'):
        np.testing.assert_array_equal(csv[k][:-1],log[k])
    assert (csv['flags'][:-1].astype(np.int64)&67==67).all()
    bad=('fault','saturated_mask','reason','board_drops','wheel_request_l_nm','wheel_request_r_nm',*cols[8:12])
    assert all(not np.any(csv[c][:-1]) for c in bad),log['name']
    assert (log['control_ns'][:,None]>=log['feedback_rx_ns']).all()
    assert (log['submit_end_ns']>=log['submit_begin_ns']).all()
    assert np.max(abs(np.linalg.norm(log['quat_wxyz'],axis=-1)-1.))<.01
    return dict(name=log['name'],trial=int(log['trial'][0]),segment=int(log['segment'][0]),axis=AXES[axis],samples=len(joint),
                tau_joint_nm=float(abs(joint-log['joint_pd_firmware']).max()),
                tau_len_nm=float(abs(aux-log['length_pd_firmware']).max()),tau_request_nm=float(abs(request-log['request_firmware']).max()),
                closed_circle_m=float(closure.max()),length_reconstruction_m=float(abs(length-log['length_m']).max()),
                target_waveform_rad=float(abs(qtarget-log['target_firmware']).max()),
                max_abs_request_nm=float(abs(log['request_firmware']).max()),
                period_us_bounds=(np.array([np.diff(log['control_ns']).min(),np.diff(log['control_ns']).max()])*1e-3).tolist())


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--input',type=Path,default=ZIP)
    parser.add_argument('--output',type=Path,default=OUT)
    a=parser.parse_args()
    raw,wanted=verify_archive(a.input,a.output)
    manifest=load_json(raw/'manifest.json')
    assert manifest['complete_16_segments'] and manifest['layouts']==[2026120605]
    assert sha(raw/'records.bin')==manifest['source_sha256']
    rows=[check(log,raw) for log in segments(a.output)]
    assert len(rows)==16 and sum(r['samples'] for r in rows)==sum(GROUPS.values())==240005
    maxima={k:max(r[k] for r in rows) for k in ('tau_joint_nm','tau_len_nm','tau_request_nm','closed_circle_m','length_reconstruction_m','target_waveform_rad')}
    passed=all(maxima[k]<v for k,v in dict(tau_joint_nm=1e-4,tau_len_nm=1e-3,tau_request_nm=1e-3,closed_circle_m=1e-7).items())
    write_json(a.output/'stage0_audit.json',dict(passed=passed,archive_sha256=ZIP_SHA,verified_members=len(wanted),
               group_sizes=GROUPS,frames=240005,maxima=maxima,trials=rows,firmware_table_sha256=sha(TABLE_PATH),
               faults=0,saturation=0,nan=0,source_manifest=manifest['stream'],policy_training_updates=0))
    print(maxima,flush=True)
    assert passed,maxima


if __name__=='__main__':
    main()
