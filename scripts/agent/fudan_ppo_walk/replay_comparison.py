"""fudan_ppo_walk / replay comparison. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def check_sample_period_scoring():
    """Check real-time scoring gates at1ms while preserving the historical2ms path."""
    import copy
    import numpy as np
    from ct_mjlab.fudan_ppo_walk.protocol import samples
    from scripts.agent.fudan_ppo_walk.check_scoring import fixture
    from scripts.agent.fudan_ppo_walk.score_v2 import score
    from scripts.agent.motion.acceptance import canonical_sample

    p=argparse.ArgumentParser(check_sample_period_scoring.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();checks=[]
    def verify(name,value):assert value,name;checks.append(name)
    sample=next(s for s in samples() if s['case']['id']=='zero_0_0_0.26');old=fixture(sample)
    new={k:np.concatenate((np.repeat(v[:-1],2,axis=0),v[-1:]),axis=0) for k,v in old.items()}
    new['time']=np.arange(len(new['time']))*.001
    verify('legacy2ms_pass',canonical_sample(sample,old)['passed'])
    verify('native1ms_pass',canonical_sample(sample,new)['passed'])
    verify('1ms_not_mistaken_for_missing_half_record',score(sample,new,dt=.001)['complete'])
    for duration in (19,20):
        bad=copy.deepcopy(new);bad['wheel_support'][3000:3000+duration]=0.
        result=score(sample,bad,dt=.001)
        verify(f'both_wheels_unloaded_{duration}ms',result['passed']==(duration==19))
        verify(f'reported_run_duration_{duration}ms',result['load_windows'][0]['simultaneous_low_raw']['intervals'][0]['duration_ms']==duration)
    for duration in (20,21):
        bad=copy.deepcopy(new);bad['base_contact'][100:100+duration]=50.
        verify(f'startup_body_contact_{duration}ms',score(sample,bad,dt=.001)['passed']==(duration==20))
    bad=copy.deepcopy(new);bad['linear_world'][3001,0]=.051
    verify('odd1ms_speed_peak_not_discarded',not canonical_sample(sample,bad)['passed'])
    bad=copy.deepcopy(new);bad['time'][3001]+=.0001
    verify('nonuniform1ms_record_rejected',not canonical_sample(sample,bad)['complete'])
    report=dict(passed=True,checks=checks,physics_steps=0,policy_forwards=0,optimizer_updates=0)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


def compare_native_replay():
    """Read paired native CPU diagnostics and their existing GPU baseline; no new physics."""

    import numpy as np


    from scripts.agent.shared.files import sha256 as sha


    def main():
        parser=argparse.ArgumentParser(compare_native_replay.__doc__);parser.add_argument('--experiment',type=Path,required=True)
        parser.add_argument('--gpu-score',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();root=args.experiment
        budget=json.loads((root/'budget.json').read_text());source=Path(budget['source_recording'])
        protocols={name:json.loads((path/'protocol.json').read_text()) for name,path in [('gpu',source),('cpu2ms',root/'cpu2ms'),('cpu05ms',root/'cpu05ms')]}
        items=protocols['gpu']['samples']
        assert len(items)==15 and all(p['samples']==items for p in protocols.values())
        assert all(p['mode']=='diagnostic_not_formal_acceptance' for p in protocols.values())
        scores={'gpu':json.loads(args.gpu_score.read_text()),**{name:json.loads((root/name/'score-v2.json').read_text()) for name in ('cpu2ms','cpu05ms')}}
        lookup={name:{r['sample_id']:r for r in report['samples']} for name,report in scores.items()}
        assert all(report['protocol']=='fudan-walk-stage1-v2' for report in scores.values())
        assert sha(Path(budget['checkpoint']))==budget['checkpoint_sha256']
        commands=json.loads((root/'commands.json').read_text())
        for name,substeps in [('cpu2ms',1),('cpu05ms',4)]:
            command=next(c for c in commands if c[c.index('--output')+1]==str(root/name))
            assert command[command.index('--fixtures')+1]==str(source/'fixtures')
            assert command[command.index('--integration-substeps')+1]==str(substeps)
        rows=[];inputs={};measurements={name:[] for name in protocols}
        for sample in items:
            sid=sample['id'];row=dict(sample_id=sid,case=sample['case'],engines={})
            initial=None
            for name,directory in [('gpu',source),('cpu2ms',root/'cpu2ms'),('cpu05ms',root/'cpu05ms')]:
                path=directory/'traces'/(sid+'.npz');inputs[str(path)]=sha(path)
                with np.load(path,allow_pickle=False) as trace:
                    assert np.isfinite(trace['qpos']).all()
                    if initial is None:initial=trace['qpos'][0]
                    else:assert np.array_equal(trace['qpos'][0],initial),(sid,name)
                    mask=(trace['time']>=2.)&(trace['time']<7.)
                    h=trace['position'][mask,2];contact=trace['base_contact'];peak=int(contact.argmax())
                    value=dict(complete=lookup[name][sid]['complete'],technical_passed=lookup[name][sid]['passed'],
                        numerical_failure=lookup[name][sid]['numerical_failure'],
                        height_mean_m=float(h.mean()),height_mae_m=float(np.abs(h-.30).mean()),
                        actual_vx_mean_m_s=float(trace['linear_body'][mask,0].mean()),
                        vx_mae_m_s=float(np.abs(trace['linear_body'][mask,0]-sample['case']['segments'][0]['command'][0]).mean()),
                        yaw_mae_rad_s=float(np.abs(trace['angular_body'][mask,2]-sample['case']['segments'][0]['command'][1]).mean()),
                        measurement_pitch_max_deg=float(np.abs(trace['roll_pitch_deg'][mask,1]).max()),
                        whole_pitch_max_deg=float(np.abs(trace['roll_pitch_deg'][:,1]).max()),
                        whole_height_max_m=float(trace['position'][:,2].max()),
                        body_force_peak_N=float(contact[peak]),body_peak_tick=peak,
                        whole_vertical_velocity_max_m_s=float(np.abs(trace['linear_world'][:,2]).max()),
                        failure_reasons=lookup[name][sid]['failure_reasons'])
                    if 'stop' in lookup[name][sid]:value['stop']=lookup[name][sid]['stop']
                    value['startup_contact']=lookup[name][sid]['body_contact']['startup_over10N']
                    row['engines'][name]=value;measurements[name].append(value)
            rows.append(row)
        fixture_paths=[*sorted((source/'fixtures').glob('*_initial.npz')),source/'fixtures/model.mjb',source/'fixtures/mapping.json']
        inputs.update({str(path):sha(path) for path in fixture_paths})
        summaries={name:dict(total=len(values),complete=sum(v['complete'] for v in values),
            technical_passed=sum(v['technical_passed'] for v in values),numerical_failures=sum(v['numerical_failure'] for v in values),
            height_mean_min_m=min(v['height_mean_m'] for v in values),height_mean_max_m=max(v['height_mean_m'] for v in values),
            whole_height_max_m=max(v['whole_height_max_m'] for v in values),
            whole_pitch_max_deg=max(v['whole_pitch_max_deg'] for v in values),
            measurement_pitch_max_deg=max(v['measurement_pitch_max_deg'] for v in values),
            samples_with_body_contact_over10N=[s['sample_id'] for s in rows if s['engines'][name]['body_force_peak_N']>10.]) for name,values in measurements.items()}
        result=dict(scope='15 paired nominal fixed0.30m diagnostics; not full987, randomization or hardware acceptance',
            checkpoint_sha256=budget['checkpoint_sha256'],input_history_contract=json.loads((source/'fixtures/mapping.json').read_text())['reset_contract'],
            same_initial_qpos=True,same_exported_fixture_source=True,integration_dt_s=dict(cpu2ms=.002,cpu05ms=.0005),
            pd_dt_s=.002,policy_dt_s=.01,optimizer_updates=0,additional_physics_steps=0,additional_model_forwards=0,
            gpu_baseline_reused=True,summaries=summaries,samples=rows,inputs_sha256=inputs,
            final_acceptance='pending_user_video_review')
        with args.output.open('x') as output:output.write(json.dumps(result,indent=2)+'\n')
        print(json.dumps(summaries,indent=2))

    main()


def compare_native_video():
    """Compare existing encoded GPU/CPU frames only: no inference or mesh rendering."""

    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont


    from scripts.agent.shared.files import sha256 as sha


    def main():
        parser=argparse.ArgumentParser(compare_native_video.__doc__);parser.add_argument('--experiment',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
        root=args.experiment;args.output.mkdir(parents=True,exist_ok=False)
        budget=json.loads((root/'budget.json').read_text());source=Path(budget['source_recording'])
        paths={'gpu':source.parent/(source.name+'-video')/'index.json','cpu2ms':root/'cpu2ms-video/index.json'}
        indexes={k:json.loads(p.read_text()) for k,p in paths.items()}
        videos={k:index['videos'][0] for k,index in indexes.items()}
        assert all(index['checkpoint_sha256']==budget['checkpoint_sha256'] for index in indexes.values())
        assert all(sha(Path(v['path']))==v['sha256'] for v in videos.values())
        readers={k:imageio.get_reader(v['path']) for k,v in videos.items()}
        chapters={k:{c['sample_id']:c for c in v['chapters']} for k,v in videos.items()}
        metrics=json.loads((root/'metrics.json').read_text());scores={r['sample_id']:r for r in metrics['samples']}
        output=args.output/'gpu-vs-native2ms.mp4';font=ImageFont.truetype('DejaVuSans.ttf',17)
        total=0;selected=[];review=[]
        with imageio.get_writer(output,fps=50,codec='libx264',quality=7) as writer:
            for sid in ['diagnostic_0','diagnostic_2','diagnostic_9','diagnostic_14']:
                trace={}
                for name,directory in [('gpu',source),('cpu2ms',root/'cpu2ms')]:
                    path=directory/'traces'/(sid+'.npz')
                    assert sha(path)==chapters[name][sid]['trajectory_sha256'] and chapters[name][sid]['complete']
                    with np.load(path,allow_pickle=False) as data:trace[name]={k:data[k] for k in ('base_contact','roll_pitch_deg')}
                duration=chapters['gpu'][sid]['duration_s'];count=round(duration*50)
                assert duration==chapters['cpu2ms'][sid]['duration_s']
                start=total
                for i in range(count):
                    canvas=Image.new('RGB',(1920,688),'#17212b')
                    for name,x,label in [('gpu',0,'GPU mjlab'),('cpu2ms',960,'Native CPU | integration2ms')]:
                        frame=readers[name].get_data(round(chapters[name][sid]['start_s']*50)+i)
                        panel=Image.fromarray(frame);draw=ImageDraw.Draw(panel)
                        draw.rectangle((0,0,960,23),fill='#17212b')
                        met=scores[sid]['engines'][name]['technical_passed']
                        draw.text((10,2),f'{label} | iter7000 | {sid} | v2 thresholds {"MET" if met else "NOT MET"}',font=font,fill='white')
                        canvas.paste(panel,(x,0));draw=ImageDraw.Draw(canvas)
                        lo=i*10;hi=min(lo+10,len(trace[name]['base_contact']))
                        peak=float(trace[name]['base_contact'][lo:hi].max())
                        pitch=float(np.abs(trace[name]['roll_pitch_deg'][lo:hi,1]).max())
                        draw.text((x+10,649),f'Raw500Hz in this20ms: body peak={peak:.1f}N | pitch peak={pitch:.1f}deg',font=font,fill='white')
                    pixels=np.asarray(canvas);writer.append_data(pixels);total+=1
                    if (sid=='diagnostic_2' and i in (15,16)) or (sid=='diagnostic_14' and i==600):
                        path=args.output/(sid+f'-frame{i}.jpg');imageio.imwrite(path,pixels)
                        review.append(dict(sample_id=sid,local_time_s=i/50,path=str(path)))
                selected.append(dict(sample_id=sid,start_s=start/50,duration_s=count/50,complete_chapter=True))
        for reader in readers.values():reader.close()
        reader=imageio.get_reader(output);count=reader.count_frames();fps=reader.get_meta_data()['fps'];reader.get_data(count-1);reader.close()
        assert count==total==1800 and fps==50.
        result=dict(path=str(output),sha256=sha(output),frames=count,fps=fps,duration_s=count/fps,
            layout=['left existing GPU','right Native CPU2ms'],chapters=selected,review_frames=review,
            source_video_sha256={k:v['sha256'] for k,v in videos.items()},checkpoint_sha256=budget['checkpoint_sha256'],
            score_protocol='fudan-walk-stage1-v2',old_encoded_v1_header_relabelled_from_verified_v2_metrics=True,
            scope='Existing encoded frames only; full selected chapters, normal1x speed',
            physics_steps=0,model_forwards=0,mesh_rendering_steps=0,optimizer_updates=0)
        (args.output/'index.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ('path','frames','fps','duration_s','physics_steps','model_forwards','mesh_rendering_steps')},indent=2))

    main()


def compare_replays():
    """Compare saved GPU diagnostic cases and verify their frozen initial parameters."""

    import numpy as np


    def measure(trace, sample):
        case = sample['case']
        start = 10. if case['category'].startswith('stop_') else 2.
        end = case['duration']
        mask = (trace['time'] >= start - 1e-8) & (trace['time'] < end - 1e-8)
        command = case['segments'][-1]['command']
        body = trace['base_contact'][mask]
        wheels = trace['wheel_support'][mask].sum(-1) / trace['weight'][mask]
        return dict(window_s=[start, end], body_contact_mean_N=float(body.mean()),
            body_contact_peak_N=float(body.max()), body_contact_over1N_fraction=float((body > 1.).mean()),
            whole_trajectory_body_contact_peak_N=float(trace['base_contact'].max()),
            wheels_weight_ratio_mean=float(wheels.mean()), wheels_weight_ratio_min=float(wheels.min()),
            wheels_weight_ratio_max=float(wheels.max()),
            vx_mean_m_s=float(trace['linear_body'][mask,0].mean()),
            vx_mae_m_s=float(np.abs(trace['linear_body'][mask,0]-command[0]).mean()),
            yaw_mae_rad_s=float(np.abs(trace['angular_body'][mask,2]-command[1]).mean()),
            height_mean_m=float(trace['position'][mask,2].mean()),
            height_mae_m=float(np.abs(trace['position'][mask,2]-command[2]).mean()),
            pitch_max_abs_deg=float(np.abs(trace['roll_pitch_deg'][mask,1]).max()))


    def main():
        parser = argparse.ArgumentParser(compare_replays.__doc__)
        parser.add_argument('--before', type=Path, required=True)
        parser.add_argument('--after', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        protocols = [json.loads((folder/'protocol.json').read_text()) for folder in (args.before,args.after)]
        assert protocols[0]['samples'] == protocols[1]['samples']
        scores = [{row['sample_id']:row for row in json.loads((folder/'diagnostic_summary.json').read_text())['samples']}
            for folder in (args.before,args.after)]
        rows = []
        for sample in protocols[0]['samples']:
            name = sample['id']
            with np.load(args.before/'fixtures'/(name+'_initial.npz')) as left, np.load(args.after/'fixtures'/(name+'_initial.npz')) as right:
                assert set(left.files) == set(right.files)
                for key in left.files:
                    assert np.array_equal(left[key],right[key]), (name,key)
            measurements = []
            for folder, score in zip((args.before,args.after),scores):
                with np.load(folder/'traces'/(name+'.npz')) as trace:
                    assert all(np.isfinite(trace[key]).all() for key in trace.files)
                    value = measure(trace,sample)
                value.update(technical_pass=score[name]['passed'],complete=score[name]['complete'])
                measurements.append(value)
            rows.append(dict(id=name,case=sample['case'],before=measurements[0],after=measurements[1]))
        report = dict(mode='20_nominal_diagnostics_not_formal987_acceptance',
            initial_parameters_bit_identical=True,physics_steps=0,model_forwards=0,optimizer_updates=0,
            samples=rows,before_passed=sum(row['before']['technical_pass'] for row in rows),
            after_passed=sum(row['after']['technical_pass'] for row in rows),
            retained_passed_ids=[row['id'] for row in rows if row['before']['technical_pass'] and row['after']['technical_pass']],
            regressed_ids=[row['id'] for row in rows if row['before']['technical_pass'] and not row['after']['technical_pass']],
            newly_passed_ids=[row['id'] for row in rows if not row['before']['technical_pass'] and row['after']['technical_pass']],
            before_steady_body_contact_samples=sum(row['before']['body_contact_peak_N']>1. for row in rows),
            after_steady_body_contact_samples=sum(row['after']['body_contact_peak_N']>1. for row in rows))
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({key:value for key,value in report.items() if key!='samples'},indent=2))
        for row in rows:
            if row['id'] in ('diagnostic_0','diagnostic_5','diagnostic_14','diagnostic_19'):
                print(json.dumps(row))

    main()


def compare_scoring_v2():
    """Offline v1/v2 comparison of all paired diagnostic cases, preserving old results."""

    import numpy as np

    from .score_v2 import acceptance_manifest, summarize_recording


    from scripts.agent.shared.files import sha256 as sha


    def transition(before, after):
        assert before.keys() == after.keys()
        return dict(retained_passed=[k for k in before if before[k] and after[k]],
            newly_passed=[k for k in before if not before[k] and after[k]],
            regressed=[k for k in before if before[k] and not after[k]],
            still_not_met=[k for k in before if not before[k] and not after[k]])


    def main():
        parser = argparse.ArgumentParser(compare_scoring_v2.__doc__)
        parser.add_argument('--before', type=Path, required=True)
        parser.add_argument('--after', type=Path, required=True)
        parser.add_argument('--height030', type=Path)
        parser.add_argument('--protected-source-manifest', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        protected = json.loads(args.protected_source_manifest.read_text())
        assert all(sha(Path(path)) == digest for path,digest in protected.items())
        inputs = {}
        reports = {}
        original_protocols = {}
        changes = {}
        records = [('iter6000',args.before),('iter7000',args.after)]
        if args.height030 is not None:records.append(('iter7000_height030',args.height030))
        for name,directory in records:
            protocol_path = directory/'protocol.json'
            original_path = directory/'diagnostic_summary.json'
            protocol = json.loads(protocol_path.read_text())
            assert protocol['mode'] == 'diagnostic_not_formal_acceptance'
            original_protocols[name] = protocol
            old = json.loads(original_path.read_text())
            old_rows = {r['sample_id']:r for r in old['samples']}
            assert set(old_rows) == {s['id'] for s in protocol['samples']} and old['total'] == len(old_rows)
            video_index_path = directory.parent/(directory.name+'-video')/'index.json'
            index = json.loads(video_index_path.read_text())
            assert not index['missing'] and index['mode'] == protocol['mode']
            budget_path = directory.parent/'replay-budget.json'
            budget = json.loads(budget_path.read_text())
            assert sha(Path(budget['checkpoint'])) == index['checkpoint_sha256'] == budget['checkpoint_sha256']
            input_paths = [protocol_path,original_path,video_index_path,budget_path,Path(budget['checkpoint'])]
            chapters = {c['sample_id']:c for v in index['videos'] for c in v['chapters']}
            assert set(chapters) == set(old_rows)
            for video in index['videos']:
                path = Path(video['path'])
                assert sha(path) == video['sha256']
                input_paths.append(path)
            for sid in old_rows:
                path = directory/'traces'/(sid+'.npz')
                assert sha(path) == chapters[sid]['trajectory_sha256'] and chapters[sid]['complete']
                input_paths.append(path)
                input_paths.append(directory/'fixtures'/(sid+'_initial.npz'))
            input_paths.extend([directory/'fixtures/model.mjb',directory/'fixtures/mapping.json'])
            inputs.update({str(p):sha(p) for p in input_paths})
            report = summarize_recording(directory)
            for row in report['samples']:
                previous = old_rows[row['sample_id']]
                # 逐字段复现旧成绩，不只核对原来的七个争议ID。
                for key,value in row['v1_diagnostic'].items():assert previous[key] == value, (name,row['sample_id'],key)
                assert row['segments'] == previous['segments']
                assert row.get('stop') == previous.get('stop')
            (args.output/(name+'-v1-preserved.json')).write_bytes(original_path.read_bytes())
            (args.output/(name+'-v2.json')).write_text(json.dumps(report,indent=2)+'\n')
            before = {r['sample_id']:r['passed'] for r in old['samples']}
            after = {r['sample_id']:r['passed'] for r in report['samples']}
            changes[name] = dict(v1_passed=sum(before.values()),v2_passed=sum(after.values()),
                total=len(after),complete=report['complete'],numerical_failures=report['numerical_failures'],
                v1_to_v2=transition(before,after),checkpoint_sha256=index['checkpoint_sha256'])
            reports[name] = report
        assert original_protocols['iter6000']['samples'] == original_protocols['iter7000']['samples']
        assert len(original_protocols['iter6000']['samples']) == 20
        fixture_arrays = 0
        for sample in original_protocols['iter6000']['samples']:
            sid = sample['id']
            with np.load(args.before/'fixtures'/(sid+'_initial.npz'),allow_pickle=False) as before, np.load(args.after/'fixtures'/(sid+'_initial.npz'),allow_pickle=False) as after:
                assert set(before.files) == set(after.files)
                for key in before.files:
                    assert np.array_equal(before[key],after[key]), (sid,key)
                    fixture_arrays += 1
        paired = {}
        for version in ('v1','v2'):
            values = []
            for name in ('iter6000','iter7000'):
                values.append({r['sample_id']:(r['v1_diagnostic']['passed'] if version=='v1' else r['passed']) for r in reports[name]['samples']})
            paired[version] = transition(*values)
        assert all(sha(Path(path)) == digest for path,digest in inputs.items()), 'Existing artifacts changed during offline scoring'
        assert all(sha(Path(path)) == digest for path,digest in protected.items()), 'Protected source changed'
        result = dict(protocol=acceptance_manifest(),scope='All20 paired nominal diagnostics; optional0.30m15 cases reported separately',
            runs=changes,paired6000_to7000=paired,initial_fixture_arrays_bit_identical=fixture_arrays,
            original_artifact_hashes_preserved=True,v1_scores_reproduced_all_fields=True,
            tracking_and_stop_metrics_unchanged=True,protected_source_unchanged=True,
            physics_steps=0,model_forwards=0,optimizer_updates=0,final_acceptance='pending_user_video_review',
            prior_user_video_review=dict(recording='iter7000',sample_ids=[r['sample_id'] for r in reports['iter7000']['samples'] if not r['v1_diagnostic']['passed']],
                decision='User previously reported no observed failure in these seven existing clips',
                scope='Does not cover unreviewed0.30m cases, full987 matrix, CPU or hardware'))
        (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
        (args.output/'input-sha256.json').write_text(json.dumps(inputs,indent=2)+'\n')
        (args.output/'protocol-v2.json').write_text(json.dumps(acceptance_manifest(),indent=2)+'\n')
        lines = ['# 复旦验收v2：既有轨迹离线对照','',
            '未进行仿真、策略推理或训练；原v1成绩逐字段复现，原模型/轨迹/视频哈希保留。6000和7000的全部20个相同ID配对，0.30m另列，不混分母。','',
            '| 模型／范围 | 完整 | 原v1技术达标 | v2技术达标 | v1→v2新增 | 回退 | 仍未达标 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for name,row in changes.items():
            change = row['v1_to_v2']
            lines.append(f"| {name} | {row['complete']}/{row['total']} | {row['v1_passed']}/{row['total']} | {row['v2_passed']}/{row['total']} | {len(change['newly_passed'])} | {len(change['regressed'])} | {len(change['still_not_met'])} |")
        lines.extend(['','下表按同一v2比较6000→7000，明确保留／新增／回退；不是只比较v1→v2的标准变化。','',
            f"- 保留：{paired['v2']['retained_passed']}",f"- 新增：{paired['v2']['newly_passed']}",
            f"- 回退：{paired['v2']['regressed']}",f"- 两者仍未达标：{paired['v2']['still_not_met']}",'',
            '| 范围 | ID／工况 | v1 | v2 | v2原因 | 起步>10N单次最长／累计(ms) | 机身峰值(N) |',
            '|---|---|---|---|---|---:|---:|'])
        for name,report in reports.items():
            for row in report['samples']:
                startup = row['body_contact']['startup_over10N']
                contact = row['body_contact']
                lines.append(f"| {name} | {row['sample_id']} / {row['case']['id']} | {'达标' if row['v1_diagnostic']['passed'] else '未达标'} | {'达标' if row['passed'] else '未达标'} | {', '.join(row['failure_reasons']) or '—'} | {startup['maximum_run_ticks']*2}/{startup['total_ticks']*2} | {contact['raw_peak_N']:.2f} |")
        lines.extend(['','所有原速度/yaw/高度/俯仰/停车指标逐字段不变。原瞬时轮载、旧fell合并标记保留在v1_diagnostic，不作为v2隐藏否决；原始峰值和持续区间仍保留。',
            '用户此前认可7000轮原七个争议片段“未观察到失败”，该意见保留；本次离线数字不能代替新增视频确认，更不能代表全987例、CPU或实机通过。',
            '建议先核对本表仍未达标项的具体持续时间，再决定是否优化行为；不能为了旧瞬时标记直接改奖励或加训。',
            '', '[逐例与配对JSON](comparison.json)、[协议JSON](protocol-v2.json)、[原输入哈希](input-sha256.json)。'])
        (args.output/'README.md').write_text('\n'.join(lines)+'\n')
        print(json.dumps(dict(runs=changes,paired=paired,fixture_arrays=fixture_arrays,physics_steps=0,model_forwards=0,optimizer_updates=0),indent=2))

    main()
