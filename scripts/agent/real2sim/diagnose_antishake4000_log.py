"""Verify the two Walk 4000 field recordings and run frozen closed-loop diagnostics."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
import torch

from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.real2sim import diagnose_sysid3000_log as baseline


ref = baseline.ref
ROOT = baseline.ROOT
OUT = ROOT / 'artifacts/real2sim/20261208-antishake4000-real-log-diag-01'
ZIP = ref.ZROOT / '旧车SYSID抗抖4000两段视频交接_20261208.zip'
ZIP_SHA = 'b41dd714ca5ff170b86edce5e780df45bf16458337900f756e109ddea7b968f2'
WEIGHT = ROOT / 'logs/mjlab/fudan_ppo_walk/20261208_sysid_antishake10hz_resume3000_to4000_01/model_final.pt'
WEIGHT_SHA = '81becccf64d36ae317de064e8310c3e60608c81abf402a2735d1c992d10b9269'
ONNX = ROOT / 'exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/policy.onnx'
ONNX_SHA = '630551558fdf5cff38302f7b79625cf66722b55fd3d43d50152be944ca7acdeb'
NOMINAL_HIP_RAD = np.array([-.604720554, .608324173, .604720554, -.608324173], dtype='f4')
SCALE = baseline.SCALE.astype('f4')
LIMIT = np.array([40.] * 4 + [3.9] * 2, dtype='f4')
MODEL = 'sysid-antishake10hz-4000-5dd191a'


def field(table, name, axes=baseline.AXES):
    return np.column_stack([table[f'{name}_{axis}'] for axis in axes])


def errors(actual, expected):
    e = np.abs(actual.astype('f8') - expected)
    assert np.isfinite(e).all()
    return dict(max_abs=float(e.max()), mean_abs=float(e.mean()), max_by_column=e.max(axis=0).tolist())


def audit_archive(archive, expected_sha, zip_file):
    members = zip_file.infolist()
    files = {x.filename for x in members if not x.is_dir()}
    assert len(files) == len([x for x in members if not x.is_dir()])
    root, = {n.split('/')[0] for n in files}
    manifest_path = f'{root}/文件清单.json'
    manifest = json.loads(zip_file.read(manifest_path))
    sizes = {f'{root}/{x["file"]}': x['bytes'] for x in manifest['files']}
    assert files == set(sizes) | {manifest_path}
    digest = ref.digest(archive)
    assert digest == expected_sha and zip_file.testzip() is None
    for name, size in sizes.items():
        assert zip_file.getinfo(name).file_size == size, name
    return root, dict(zip_sha256=digest, crc_ok=True, manifest_sizes_ok=True, manifest_entries=len(sizes))


def decode_trial(zip_file, root, trial, expected_pd, expected_model):
    def get(name):
        return zip_file.read(f'{root}/第{trial}段/{name}')

    def table(name):
        return np.genfromtxt(io.BytesIO(get(name)), delimiter=',', names=True, encoding='utf-8-sig')

    p, g = table('h7-pd.csv'), table('h7-geometry.csv')
    source = json.loads(get('analysis.json'))
    with np.load(io.BytesIO(get('policy-input-actions.npz')), allow_pickle=False) as f:
        net = dict(f)
    c, t, m = (x['h7_us'].astype('i8') for x in (p, g, net))
    assert all((np.diff(x) > 0).all() for x in (c, t, m))
    assert np.all(net['model_id'] == 4000) and len(m) == expected_model
    assert source['runtime_identity']['model_tag'] == MODEL
    valid = (p['rl_selected'] > 0) & (p['rl_engaged'] > 0) & (p['pd_valid'] > 0) & (p['fault'] == 0)
    assert valid.sum() == expected_pd and np.all(np.diff(p['sequence'][valid]) == 1)
    assert np.ptp(p['board_drops'][valid]) == 0 and c[valid][[0, -1]].tolist() == source['active_h7_us']
    quat, gyro = field(g, 'quat', 'wxyz'), field(g, 'gyro', ['x_rad_s','y_rad_s','z_rad_s'])
    current, velocity, target, pd, request = (field(p, k) for k in
        ('current','velocity_rad_s','target','pd_model_nm','request_firmware_nm'))
    raw_command = field(g, 'cmd', ('vx_m_s','yaw_rad_s','leg_length_m'))
    stored_pd_obs = np.column_stack([p[f'obs_{i}'] for i in range(25)])
    obs, history, action = (net[k] for k in ('obs','obs_history','actions'))
    groups = (obs, history, action, quat, gyro, raw_command, current, velocity, pd, request, target, stored_pd_obs)
    assert all(np.isfinite(x).all() for x in groups)
    assert obs.shape == (len(m),25) and history.shape == (len(m),125) and action.shape == (len(m),6)
    pair = ref.nearest(t,c)
    assert np.max(abs(t[pair[valid]] - c[valid])) <= 30
    assert np.all(np.diff(pair[valid]) == 1)

    # The sensor sample is latched before inference, while the PD log carries
    # the published observation in its first row after that inference.
    g_row = ref.previous(t,m)
    p_row = ref.nearest(c,t[g_row])
    assert np.max(abs(t[g_row] - c[p_row])) <= 30 and valid[p_row].all()
    next_pd = np.searchsorted(c,m,side='right')
    cached = next_pd < len(c)
    np.testing.assert_array_equal(stored_pd_obs[next_pd[cached]], obs[cached])
    seq_row = np.searchsorted(p['obs_sequence'], net['request_sequence'])
    seq_found = (seq_row < len(c)) & (p['obs_sequence'][seq_row.clip(max=len(c)-1)] == net['request_sequence'])

    # Rebuild commands from the matching H7 payload. The final trial-2 frame
    # precedes the first subsequent PD row, so its neutral command is checked
    # directly against the contemporaneous raw RC sample instead.
    raw = raw_command[g_row].astype('f4')
    from_rc = raw.copy()
    from_rc[:,0] = np.clip(from_rc[:,0],-3.,3.)
    from_rc[:,2] = np.clip(from_rc[:,2] + np.float32(.06-.02352),np.float32(.17648),.3)
    from_rc *= SCALE
    command = from_rc.copy()
    command[cached] = stored_pd_obs[next_pd[cached],6:9]
    assert np.all(raw[~cached,:2] == 0.)
    previous_action = np.vstack((np.zeros((1,6), dtype='f4'), action[:-1].astype('f4').clip(-100.,100.)))
    obs_new = np.column_stack((
        gyro[g_row].astype('f4')*.25, ref.rotate_gravity(ref.gravity(quat[g_row]),-2.).astype('f4'), command,
        current[p_row,:4].astype('f4')-NOMINAL_HIP_RAD,
        velocity[p_row][:,ref.NET_ORDER].astype('f4')*.05, previous_action,
    )).clip(-100.,100.)
    # Clip frame first, repeat the initial frame five times, then shift each new frame in.
    indices = np.maximum(np.arange(len(m))[:,None]+np.arange(-4,1)[None,:],0)
    history_new = obs_new[indices].reshape(-1,125)
    obs_e = errors(obs_new,obs)
    hist_e = errors(history_new,history)
    pd_e = errors(pd[valid]*ref.SIGN,request[valid])
    target32, current32, vel32 = (x[valid].astype('f4') for x in (target,current,velocity))
    independently_pd = np.column_stack((20.*(target32[:,:4]-current32[:,:4])-vel32[:,:4],
                                        .1*(target32[:,4:]-vel32[:,4:]))).clip(-LIMIT,LIMIT)
    pd_law = errors(independently_pd,pd[valid])
    assert max(obs_e['max_abs'],hist_e['max_abs'],pd_e['max_abs'],pd_law['max_abs']) < 1e-5
    logged_history = history.reshape(-1,5,25)
    np.testing.assert_array_equal(logged_history[0],np.repeat(obs[:1],5,axis=0))
    np.testing.assert_array_equal(logged_history[1:,:4],logged_history[:-1,1:])
    np.testing.assert_array_equal(logged_history[:,-1],obs)
    np.testing.assert_array_equal(previous_action,obs[:,19:])

    data = dict(origin=np.int64(c[valid][0]),control_us=c,feedback_us=t,model_us=m,valid=valid,
                feedback_at_control=pair,model_cache_rows=g_row,obs=obs,history=history,action=action,
                control_obs=stored_pd_obs,current=current,velocity=velocity,target=target,pd=pd,request=request,
                quat=quat,gyro=gyro,filtered_gyro_x=gyro[:,0], hip_feedback=field(g,'feedback_nm',baseline.AXES[:4]),
                leg=np.column_stack([g['left_length_m'],g['right_length_m']]),
                hip_height=g['hip_to_wheel_height_m'],raw_height_cmd=raw_command[:,2],raw_command=raw_command,
                measured_euler=np.column_stack([g[k] for k in ('roll_rad','pitch_rad','yaw_rad')]))
    proof = dict(
        active_h7_us=source['active_h7_us'], valid_pd_samples=int(valid.sum()), policy_inferences=len(m),
        active_span_s=source['active_span_s'], model_tag=MODEL, nonfinite_values=0,
        observation=obs_e, history=hist_e, previous_action_max_abs=0., history_shift_max_abs=0.,
        pd_sign_request=pd_e, pd_from_target_and_feedback=pd_law,
        gyro_age_us_min_median_max=np.quantile(m-t[g_row],[0,.5,1]).tolist(),
        inference_phase_rounded_ms=np.unique(np.round((m-t[g_row])/1000.).astype(int)).tolist(),
        pd_cache_rows=int(cached.sum()), pd_cache_payload_max_abs=0.,
        no_following_pd_model_rows=np.flatnonzero(~cached).tolist(),
        pd_cache_age_us_min_median_max=np.quantile(c[next_pd[cached]]-m[cached],[0,.5,1]).tolist(),
        exact_same_header_available=int(seq_found.sum()),
        same_header_payload=errors(stored_pd_obs[seq_row[seq_found]],obs[seq_found]),
        raw_rc_scaled_offset_and_clip_candidate=errors(from_rc,obs[:,6:9]),
        raw_rc_candidate_error_gt_1e_6_by_channel=(abs(from_rc-obs[:,6:9])>1e-6).sum(0).tolist(),
        firmware_nominal_center_rad=NOMINAL_HIP_RAD.tolist())
    return data, proof, obs_new, history_new


def inference(policy, session, obs, history, recorded):
    obs,history = obs.astype('f4'),history.astype('f4')
    with torch.inference_mode():
        p = policy.act_inference(torch.from_numpy(obs),torch.from_numpy(history))[0].numpy()
    o = np.concatenate([session.run(['actions'],{'obs':sample,'obs_history':stack})[0]
                        for sample,stack in zip(obs[:,None],history[:,None],strict=True)])
    result = dict(torch_vs_field=errors(p,recorded), onnx_vs_field=errors(o,recorded), torch_vs_onnx=errors(p,o))
    assert all(r['max_abs'] < 1e-4 for r in result.values())
    return result


def stage1(output):
    assert ref.digest(WEIGHT)==WEIGHT_SHA and ref.digest(ONNX)==ONNX_SHA
    with ZipFile(baseline.ZIP) as z:
        _, audit_base = audit_archive(baseline.ZIP,baseline.ZIP_HASH,z)
    base, source_base = baseline.decode()
    with ZipFile(ZIP) as z:
        root,audit_new = audit_archive(ZIP,ZIP_SHA,z)
        manifest = json.loads(z.read(f'{root}/运行与固件/deployment-manifest.json'))
        assert (manifest['checkpoint_sha256'], manifest['onnx_sha256'], manifest['model_tag']) == (WEIGHT_SHA,ONNX_SHA,MODEL)
        torch.set_num_threads(1)
        policy,meta = load_policy(WEIGHT)
        assert meta['iterations']==4000
        assert meta['control_timing']==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
        policy.eval().requires_grad_(False)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        session = ort.InferenceSession(str(ONNX),sess_options=opt,providers=['CPUExecutionProvider'])
        assert session.get_providers()==['CPUExecutionProvider']
        trials = {}
        for i, (n_pd, n_net) in enumerate(((14679,7339),(9516,4758)),start=1):
            data,proof,obs_new,h_new = decode_trial(z,root,i,n_pd,n_net)
            proof['inference_recorded_inputs'] = inference(policy,session,data['obs'],data['history'],data['action'])
            proof['inference_reconstructed_inputs'] = inference(policy,session,obs_new,h_new,data['action'])
            trials[f'trial{i}'] = proof
            np.savez_compressed(output/f'trial{i}-normalized.npz',**data)
            print(f'trial{i}',len(data['obs']),proof['inference_recorded_inputs'],flush=True)
    # The same baseline loader verifies the archived model, ONNX and input pack.
    np.savez_compressed(output/'sysid3000-normalized.npz',**base)
    assert sum(x['policy_inferences'] for x in trials.values()) == 12097
    ref.write_json(output/'stage1_verify.json',dict(antishake_archive=audit_new,baseline_archive=audit_base,
        checkpoint_sha256=WEIGHT_SHA,onnx_sha256=ONNX_SHA,baseline_model_identity=source_base,
        valid_policy_frames=12097,trials=trials,device='CPU FP32',onnx_provider=session.get_providers()[0],
        torch_version=torch.__version__,onnxruntime_version=ort.__version__,optimizer_updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--stage',choices=['all','verify','spectra','gpu','report'],default='all')
    args = parser.parse_args()
    if args.stage in ('all','verify'):
        args.output.mkdir(parents=True,exist_ok=False)
        stage1(args.output)
    if args.stage in ('all','spectra','gpu','report'):
        from scripts.agent.real2sim import antishake4000_log_analysis as analysis
        if args.stage in ('all','spectra'):
            analysis.stage2(args.output)
        if args.stage in ('all','gpu'):
            analysis.stage3(args.output,WEIGHT,WEIGHT_SHA)
        if args.stage in ('all','report'):
            analysis.report(args.output)


if __name__ == '__main__':
    main()
