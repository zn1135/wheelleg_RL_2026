"""Compare paired GPU spin trajectories and handoff transients after mjlab accept."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root, tag, report):
    samples = report['samples']
    rows = []
    for sample in samples:
        assert sample['finite'] and sample['complete']
        sid = sample['sample_id']
        if sample['case']['category'] != 'spin_handoff':
            continue
        # 7 s 行驶或等待、7 s 自转、7 s 停车。每段前 2 s 单列为响应期。
        drive, spin, stop = sample['motion_phases']
        assert spin['window'] == [9., 14.] and stop['window'] == [16., 21.]
        with np.load(root/tag/'traces'/(sid+'.npz')) as t:
            assert len(t['time']) == 21001 and np.isclose(t['time'][1], .001)
            pitch = np.abs(t['roll_pitch_deg'][:, 1])
            roll = np.abs(t['roll_pitch_deg'][:, 0])
            position = t['position'][:, :2]
            velocity = t['linear_body'][16000:21000, 0]
            # 去均值后看往复晃动，另报净漂移，避免把匀速爬行误记为停稳。
            segments = sample['case']['segments']
            v = segments[0]['command'][0]
            _, yaw, height = segments[1]['command']
            measured = t['angular_body'][9000:14000, 2]
            rows.append(dict(id=sid, vx=v, yaw=yaw, height=height,
                             passed=sample['passed'], drive=drive['passed'],
                             spin=spin['passed'], park=stop['passed'],
                             yaw_mae=spin['metrics']['yaw_mae'],
                             overspeed=float(np.sign(yaw)*measured.mean()-abs(yaw)),
                             spin_vx=spin['metrics']['vx_mae'],
                             drift_m=float(np.linalg.norm(position[20999]-position[16000])),
                             sway_std=float(velocity.std()), stop_peak=stop['metrics']['horizontal_peak'],
                             entry_pitch=float(pitch[7000:9000].max()),
                             exit_pitch=float(pitch[14000:16000].max()),
                             roll_peak=float(roll[7000:].max()),
                             fallen=bool(sample['terminated'] or max(pitch.max(), roll.max()) > 60.)))
    if not rows:
        return {}, []
    result = {k:sum(bool(r[k]) for r in rows) for k in ('passed','drive','spin','park','fallen')}
    for key in ('yaw_mae','overspeed','spin_vx','drift_m','sway_std','stop_peak','entry_pitch','exit_pitch','roll_peak'):
        values = np.array([r[key] for r in rows])
        result[key] = dict(mean=float(values.mean()), p95=float(np.percentile(values,95)), worst=float(values.max()))
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    summary, details = {}, {}
    with np.load(root/'inputs.npz') as data:
        tags = data['tags'].tolist()
        assert tags[0] == 'Walk'
        u = data['u']
        assert np.array_equal(data['spin'], (u[:,:,0] == 0) & (np.abs(u[:,:,1]) >= 2))
        if 'policy_commands' in data:
            batches = np.split(data['policy_commands'],len(tags),axis=1)
            for tag, commands in zip(tags,batches,strict=True):
                expected = u.copy()
                if tag.endswith('-trim'):
                    mask = data['spin'] & (np.abs(u[:,:,1]) >= 4)
                    expected[:,:,1][mask] -= .10*np.sign(u[:,:,1][mask])
                np.testing.assert_allclose(commands,expected,atol=1e-6,rtol=0)
        assert np.isfinite(data['actions']).all()
    for tag in tags:
        report = json.loads((root/('accept-'+tag)/'acceptance.json').read_text())
        assert report['backend_verified'] and report['optimizer_updates'] == 0 and report['cohort_sha256']
        ids = {s['sample_id'] for s in report['samples'] if s['passed']}
        if tag == 'Walk':
            cohort, baseline = report['cohort_sha256'], ids
        assert report['cohort_sha256'] == cohort
        assert sorted(baseline-ids) == report.get('comparison', {}).get('regressed', [])
        measures, rows = summarize(root, tag, report)
        if rows:
            assert measures['passed'] == len(ids)
            if tag == 'Walk':
                before = {r['id']:r for r in rows}
            for key in ('drive','spin','park'):
                measures[key+'_lost'] = sum(before[r['id']][key] and not r[key] for r in rows)
        summary[tag] = dict(total=report['total'], passed=len(ids), lost=len(baseline-ids),
                            gained=len(ids-baseline), metrics=measures)
        details[tag] = rows
        print(tag, len(ids), '/',report['total'], 'lost',len(baseline-ids),
              'spin',measures.get('spin'),'park',measures.get('park'),
              'yaw MAE',measures.get('yaw_mae',{}).get('mean'))
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'details.json').write_text(json.dumps(details,indent=2)+'\n')


if __name__ == '__main__':
    main()
