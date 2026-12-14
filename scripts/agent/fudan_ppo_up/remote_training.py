"""Isolated Round 3 resume packaging, gated remote execution and verified return."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
SETUP = Path('artifacts/fudan_ppo_up/20261211-highland-3step-v3-ctbc-setup')
RESULTS = Path('artifacts/fudan_ppo_up/20261211-highland-3step-v3-ctbc-train3500-01')
RUN = Path('logs/mjlab/fudan_ppo_up/20261211_highland_3step_v3_ctbc_resume2500_to3500')
SOURCE = Path('logs/mjlab/fudan_ppo_up/20261211_highland_3step_v2c_ctbc_resume1500_to2500/model_final.pt')
SOURCE_SHA = '9eeaa589485699ddeb1219661707df315f54a42f4a131c016d4838a8f5e57787'
RECIPE = 'rmuc2027-highland-3step-v3-ctbc'
PACKAGES = ('mjlab', 'torch', 'mujoco', 'mujoco-warp', 'warp-lang', 'rsl-rl-lib', 'tensorboard', 'scipy', 'onnx')
INPUT = Path('input-manifest.json')
PYTHON = 'mjlab_training/.venv/bin/python'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def read(path):
    return json.loads(path.read_text())


def archive_files(path, names, manifest_name, manifest):
    with tarfile.open(path, 'x:gz', compresslevel=3) as archive:
        for name in sorted(names):
            info = tarfile.TarInfo(str(name))
            info.mode = 0o755 if name.suffix == '.sh' else 0o644
            info.mtime = int(name.stat().st_mtime)
            info.size = name.stat().st_size
            with name.open('rb') as stream:
                archive.addfile(info, stream)
        raw = (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()
        info = tarfile.TarInfo(manifest_name)
        info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))
    digest = sha(path)
    with path.with_suffix('.sha256').open('x') as stream:
        stream.write(f'{digest}  {path.name}\n')
    print(f'{path.name}: {len(names)} verified inputs, {path.stat().st_size} bytes, SHA256 {digest}', flush=True)


def pack():
    assert sha(SOURCE) == SOURCE_SHA
    names = {SOURCE, Path('scripts/mjlab.sh'), Path('docs/mjlab-fudan-ppo-walk.md'),
             Path('scripts/agent/fudan_ppo_step/remote_training.py'),
             Path('scripts/agent/fudan_ppo_down/check.py'),
             Path('scripts/agent/fudan_ppo_down/measure_arena_lip_drop.py'),
             Path('artifacts/fudan_ppo_up/20261210-highland-3step-measure/measurement.json')}
    for directory in ('mjlab_training/src', 'scripts/agent/fudan_ppo_up',
                      'resources/robots/chuanliantui_new_1/mjlab', 'resources/robots/chuanliantui_new_1/meshes'):
        names.update(p for p in Path(directory).rglob('*') if p.is_file()
                     and p.suffix.lower() in ('.py', '.json', '.xml', '.stl', '.npz', '.obj'))
    hashes = {}
    for name in sorted(names):
        assert name.resolve().is_relative_to(ROOT)
        if name.suffix in ('.sh', '.py', '.json'):
            body = name.read_bytes()
            assert b'BEGIN OPENSSH PRIVATE' + b' KEY-----' not in body
        hashes[str(name)] = sha(name)
    manifest = dict(recipe=RECIPE, files=hashes, source_sha256=SOURCE_SHA,
        packages={p:version(p) for p in PACKAGES},
        branch=subprocess.check_output(['git','branch','--show-current'], text=True).strip(),
        head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip())
    write(SETUP/INPUT, manifest)
    archive_files(SETUP/'inputs.tar.gz', names, str(INPUT), manifest)
    with tarfile.open(SETUP/'inputs.tar.gz') as archive:
        for name, digest in hashes.items():
            assert hashlib.file_digest(archive.extractfile(name), 'sha256').hexdigest() == digest
        assert hashlib.file_digest(archive.extractfile(str(INPUT)), 'sha256').hexdigest() == sha(SETUP/INPUT)


def verify_inputs():
    manifest = read(INPUT)
    assert manifest['recipe'] == RECIPE and sha(SOURCE) == SOURCE_SHA == manifest['source_sha256']
    assert sys.version_info[:2] == (3, 12) and Path(sys.prefix).resolve() == Path('mjlab_training/.venv').resolve()
    for name, digest in manifest['files'].items():
        if sha(name) != digest:
            raise ValueError(f'Frozen input differs: {name}')
    packages = {p:version(p) for p in PACKAGES}
    assert packages == manifest['packages'], packages
    return dict(verified_files=len(manifest['files']), input_manifest_sha256=sha(INPUT), packages=packages,
                python=sys.version, source_sha256=SOURCE_SHA, recipe=RECIPE)


def gpu_idle():
    query = ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits']
    for _ in range(12):
        processes = subprocess.check_output(query, text=True).strip()
        if not processes:
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu',
                                           '--format=csv,noheader'], text=True).strip()
            return dict(compute_processes=[], gpu=gpu, checked_unix=time.time())
        time.sleep(2)
    raise RuntimeError('GPU compute processes are still present: '+processes)


def invoke(argv, log):
    with log.open('x') as stream:
        subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def setup():
    check = verify_inputs()
    check['idle'] = gpu_idle()
    write(SETUP/'environment.json', check)
    for name, filename in (('physics','precheck.json'), ('capacity','capacity4096.json')):
        print(f'Starting {name}', flush=True)
        invoke([PYTHON, '-u', '-m', 'scripts.agent.fudan_ppo_up.check', name, '--output', str(SETUP)],
               SETUP/f'{name}.log')
        result = read(SETUP/filename)
        assert result['passed'] and result['optimizer_updates'] == 0 and not result['capacity_overflow']
        print(f'{name} passed', flush=True)


def start():
    from scripts.agent.fudan_ppo_up.check import source_fingerprint
    proof, capacity = read(SETUP/'precheck.json'), read(SETUP/'capacity4096.json')
    assert proof['source_fingerprint'] == capacity['source_fingerprint'] == source_fingerprint()
    for report, count, kind in ((proof,20,'up_gpu_precheck'), (capacity,4096,'up_gpu_capacity')):
        assert report['kind']==kind and report['num_envs']==count and report['passed']
        assert report['optimizer_updates']==0 and not report['capacity_overflow']
        assert report['all_network_parameters_exactly_equal_source'] and report['initialization_sha256']==SOURCE_SHA
        assert report['recipe']==proof['recipe'] and report['recipe']['up']['version']==RECIPE
        assert report['recipe']['up']['k_ff']==.70 and report['ray_failure_worlds']==0
    assert proof['feedforward']['ppo_and_last_action_policy_only']
    assert proof['feedforward']['stage_reset'] and proof['feedforward']['cooldown_ticks']==4
    assert proof['feedforward']['duration_ticks']==24 and proof['feedforward']['exact_zero_endpoints']
    assert proof['feedforward']['mid_pulse_promotion_no_cooldown']
    assert proof['commands_and_gates']['crossing_discounts_verified']==dict(nominal_state=.50, pitch=.70, ang_vel_xy=.80)
    assert proof['commands_and_gates']['dual_support_height_gate_verified']
    assert proof['feedforward']['wheel_ff_zero'] and proof['feedforward']['annealing_verified']
    assert capacity['first_rollout_k_ff']==.6995
    assert capacity['restoration']['speed_limit_before']==1.15 and capacity['restoration']['speed_limit_after']==1.15
    assert not capacity['adam_state_empty'] and capacity['adam_moments_and_steps_unchanged']
    assert all(capacity['restoration']['checks'].values()) and capacity['restoration']['sha256']==SOURCE_SHA
    assert all(.15 <= dz <= .21 for dz in proof['kinematics']['dz_m'])
    assert capacity['transitions']==196608 and set(capacity['backward_batches'].values())=={20}
    if RUN.exists():
        raise FileExistsError(RUN)
    argv = ['scripts/mjlab.sh', 'train', '--task', 'fudan_ppo_up', '--device', 'cuda:0',
            '--num-envs', '4096', '--resume', str(SOURCE), '--iterations', '1000', '--precheck', str(SETUP/'precheck.json'),
            '--log-dir', str(RUN)]
    write(RESULTS/'budget.json', dict(iterations=3500, additional_iterations=1000, num_envs=4096, start_iteration=2500,
        expected_transitions=688128000, expected_each_optimizer_updates=70000, command=argv,
        inputs=verify_inputs(), gpu=gpu_idle(), started_unix=time.time()))
    invoke(argv, RESULTS/'train.log')
    write(RESULTS/'after-training-gpu.json', gpu_idle())
    audit()


def audit():
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    def load(path):
        return torch.load(path, map_location='cpu', weights_only=False)

    from ct_mjlab.envs.chuanliantui.fudan_ppo_up.config import training_gain
    verify_inputs()
    report = read(RUN/'training_report.json')
    assert report['iterations']==report['target_iteration']==3500 and report['iterations_added']==1000
    assert report['initial_iterations']==2500 and report['stopped_by']=='iteration_budget' and not report['partial_update']
    assert report['num_envs']==4096 and report['transitions']==688128000
    assert report['primary_updates']==report['encoder_updates']==70000
    assert report['checkpoint_sha256']==sha(RUN/'model_final.pt')
    assert report['transitions_added']==196608000
    assert report['primary_updates_added']==report['encoder_updates_added']==20000
    from scripts.agent.fudan_ppo_step.remote_training import same_state
    source, initial = load(SOURCE), load(RUN/'model_initial.pt')
    assert initial['resume_from']['sha256']==SOURCE_SHA and initial['resume_from']['iterations']==2500
    assert initial['training_recipe']==read(SETUP/'precheck.json')['recipe']
    assert source['speed_limit']==1.15 and initial['speed_limit']==1.15
    assert source['config']==initial['config'] and initial['config']['symmetry_loss_coef']==0.
    assert source['reward_names']==initial['reward_names']
    for key in ('model_state_dict','optimizer_state_dict','encoder_optimizer_state_dict','torch_rng','cuda_rng',
                'iterations','transitions','primary_updates','encoder_updates','policy_steps',
                'terrain_levels','terrain_types','config','control','control_timing','contract','reset_contract',
                'critic_observation','physical_leg_load','physical_wheel_model','disturbances','command_sampling'):
        assert same_state(initial[key],source[key]), key
    assert read(RUN/'resume_audit.json') == read(SETUP/'capacity4096.json')['restoration']
    for iteration in range(2600, 3501, 100):
        saved = load(RUN/f'model_{iteration}.pt')
        assert saved['k_ff']==training_gain(iteration)
        assert saved['iterations']==iteration and saved['transitions']==iteration*4096*48
        assert saved['primary_updates']==saved['encoder_updates']==20*iteration
        assert saved['training_recipe']==read(SETUP/'precheck.json')['recipe']
        for key in ('terrain_types', 'terrain_levels'):
            assert torch.equal(saved[key], initial[key])
        assert all(t.isfinite().all() for t in saved['model_state_dict'].values())
    final = load(RUN/'model_final.pt')
    assert same_state(saved, final)
    events = EventAccumulator(str(RUN),size_guidance={'scalars':0}).Reload()
    tags = events.Tags()['scalars']
    assert [r.step for r in events.Scalars('Train/reward')] == list(range(2501,3501))
    assert all(math.isfinite(r.value) for name in tags for r in events.Scalars(name))
    gains = events.Scalars('Up/k_ff')
    assert [r.step for r in gains] == list(range(2500,3501))
    assert all(abs(r.value-training_gain(r.step))<1e-6 for r in gains)
    totals = defaultdict(Counter)
    for line in (RUN/'episodes.jsonl').open():
        row = json.loads(line)
        assert row['k_ff']==training_gain(row['iteration']) and row['ff_trigger_rate']==float(row['ff_count']>0)
        assert row['step1_pass'] >= row['step2_pass'] >= row['step3_pass'] >= row['handoff']
        assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
        tier = totals[row['level']]
        tier['episodes'] += 1
        tier['ff_triggered_episodes'] += int(row['ff_count'] > 0)
        for key in ('step1_pass','step2_pass','step3_pass','handoff','ff_count','side_contact'):
            tier[key] += row[key]
    assert row['iteration']==3500
    for tier in totals.values():
        tier['ff_trigger_rate'] = tier['ff_triggered_episodes'] / tier['episodes']
    result = dict(passed=True, recipe=RECIPE, source_sha256=SOURCE_SHA, iterations=3500, initial_iteration=2500, iterations_added=1000, num_envs=4096,
        transitions=report['transitions'], primary_updates=70000, encoder_updates=70000, stopped_by=report['stopped_by'],
        training_wall_s=report['training_wall_s'], model_3500_sha256=sha(RUN/'model_3500.pt'),
        model_final_sha256=sha(RUN/'model_final.pt'), model_3500_and_final_all_fields_equal=True,
        restored_optimizers_and_rng=True, initial_network_equals_source=True, restoration=read(RUN/'resume_audit.json'), all_scalars_finite=True, tensorboard_tags=len(tags),
        initial_std=initial['model_state_dict']['std'].tolist(), final_std=final['model_state_dict']['std'].tolist(),
        episodes_by_level=totals, k_ff=.20, initial_k_ff=.70, annealing_verified_steps=len(gains), after_training_gpu=read(RESULTS/'after-training-gpu.json'))
    write(RESULTS/'training_audit.json', result)
    print(json.dumps(result), flush=True)


def evaluate():
    verify_inputs()
    audit_result = read(RESULTS/'training_audit.json')
    assert audit_result['passed'] and audit_result['model_final_sha256']==sha(RUN/'model_final.pt')
    for label, gain in (('frozen_ff_on', '.20'), ('frozen_ff_off', '0')):
        path = RESULTS/label
        invoke([PYTHON,'-u','-m','scripts.agent.fudan_ppo_up.evaluate','--checkpoint',str(RUN/'model_final.pt'),
                '--output',str(path),'--k-ff',gain], RESULTS/f'{label}.log')
        print(label, 'scored', flush=True)
        invoke([PYTHON,'-u','-m','scripts.agent.fudan_ppo_up.render','--recording',str(path)],
               RESULTS/f'{label}-render.log')
        print(label, 'videos decoded', flush=True)
    write(RESULTS/'after-evaluation-gpu.json', gpu_idle())


def collect(group):
    verify_inputs()
    if group == 'training':
        assert read(RESULTS/'training_audit.json')['passed']
        names = {p for base in (RUN, SETUP, RESULTS) for p in base.rglob('*') if p.is_file()}
    else:
        names = {RESULTS/'after-evaluation-gpu.json'}
        for mode in ('frozen_ff_on','frozen_ff_off'):
            path = RESULTS/mode
            assert read(path/'summary.json')['frozen_weights_unchanged']
            assert all(v['full_decode_passed'] for v in read(path/'videos.json').values())
            names.update(p for p in path.rglob('*') if p.is_file())
            names.update((RESULTS/f'{mode}.log', RESULTS/f'{mode}-render.log'))
    manifest = dict(files={str(p):sha(p) for p in sorted(names)}, input_manifest_sha256=sha(INPUT))
    archive_files(Path(f'{group}.tar.gz'), names, f'{group}-manifest.json', manifest)


def receive(group):
    archive = SETUP/f'{group}.tar.gz'
    assert sha(archive) == archive.with_suffix('.sha256').read_text().split()[0]
    with tempfile.TemporaryDirectory(dir=SETUP) as tmp:
        folder = Path(tmp)
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter='data')
        manifest = read(folder/f'{group}-manifest.json')
        assert manifest['input_manifest_sha256']==sha(SETUP/INPUT)
        members = {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
        assert members == set(manifest['files']) | {f'{group}-manifest.json'}
        for name,digest in manifest['files'].items():
            path = Path(name)
            assert any(path.is_relative_to(base) for base in (RUN, SETUP, RESULTS))
            assert sha(folder/path)==digest
            if path.exists() and sha(path)!=digest:
                raise FileExistsError(path)
        if group=='training' and not RUN.exists():
            RUN.parent.mkdir(parents=True,exist_ok=True)
            (folder/RUN).rename(RUN)
        for name,digest in manifest['files'].items():
            path = Path(name)
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                (folder/path).rename(path)
            assert sha(path)==digest
        write(SETUP/f'{group}-manifest.json', manifest)
    write(SETUP/f'{group}-receipt.json',dict(passed=True, files=len(manifest['files']),
          archive_sha256=sha(archive), manifest_sha256=sha(SETUP/f'{group}-manifest.json')))
    print(f'{group} return: {len(manifest["files"])} files verified',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('pack','setup','start','audit','evaluate','collect','receive'))
    parser.add_argument('--group',choices=('training','evaluation'),default='training')
    args = parser.parse_args()
    os.chdir(ROOT)
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions enabled')
    if args.mode in ('collect', 'receive'):
        globals()[args.mode](args.group)
    else:
        globals()[args.mode]()


if __name__ == '__main__':
    main()
