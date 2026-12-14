"""Measure the first stage-1 side hit near edge 2 from frozen 100 Hz GPU traces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def describe(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return dict(mean=float(values.mean()), abs_peak=float(abs(values).max()),
                p10_p50_p90=np.percentile(values, [10, 50, 90]).tolist())


def scan(path):
    summary = json.loads((path/'summary.json').read_text())
    assert summary['optimizer_updates'] == 0 and summary['frozen_weights_unchanged']
    protocol = json.loads((path/'protocol.json').read_text())
    assert protocol['seed'] == 20261211 and protocol['worlds'] == 4096
    assert digest(path/'traces.npz') == summary['trace_sha256']
    wheel_ff = protocol['evaluation_config']['up']['ff_action'][2]
    with np.load(path/'initial.npz') as data:
        tier, geometry, origin = data['level'], data['geometry'], data['origin']
    with np.load(path/'traces.npz') as data:
        q, trace, length = data['qpos'], data['data'], data['length']
        fields = data['fields'].tolist()
    direct = 'exec_lfwheel' in fields
    result = dict(checkpoint=summary['checkpoint_sha256'], k_ff=summary['k_ff'],
                  trace_sha256=summary['trace_sha256'], recorded_wheel_actions=direct, levels={})
    for level in (1, 2, 3, 4):
        ids, heights, commands, support, rates, ff, policy, executed, measured = [], [], [], [], [], [], [], [], []
        for i in np.flatnonzero(tier == level):
            row = trace[:length[i], i]
            x = np.maximum(row[:, fields.index('left_x')], row[:, fields.index('right_x')])
            d = geometry[i, 3]
            events = np.flatnonzero((x >= d-.16) & (x <= d+.04) & (row[:, fields.index('stage')] == 1)
                                    & (row[:, fields.index('side_contact')] > 0))
            if not len(events):
                continue
            t = int(events[0])
            ids.append([int(i), t])
            heights.append(1000.*float(q[t, i, 2]-origin[i, 2]-geometry[i, 0]))
            commands.append(1000.*float(row[t, fields.index('cmd_height')]))
            support.append(bool(row[t, fields.index('left_loaded')] and row[t, fields.index('right_loaded')]))
            window = row[t:t+9]
            ff.extend(window[:, fields.index('ff_gain')]*wheel_ff)
            # 用相邻四元数的相对旋转计算机身 Y 轴角速度。每个样本对应截至该拍的 10 ms 均值。
            assert t > 0
            r = Rotation.from_quat(q[t-1:t+len(window), i][:, [4, 5, 6, 3]])
            rates.append(float(abs((r[:-1].inv()*r[1:]).as_rotvec()[:, 1]).max()/.01))
            if direct:
                measured.append(float(abs(window[:, fields.index('pitch_rate')]).max()))
                for key, values in [('policy', policy), ('exec', executed)]:
                    values.extend(window[:, [fields.index(key+'_lfwheel'), fields.index(key+'_rfwheel')]])
        def wheels(raw):
            if not raw:
                return None
            a = np.asarray(raw)
            return dict(left=describe(a[:, 0]), right=describe(a[:, 1]),
                        forward_mean=float(((a[:, 0]-a[:, 1])/2).mean()), absolute_mean=float(abs(a).mean()),
                        absolute_peak=float(abs(a).max()))
        result['levels'][str(level)] = dict(n=len(ids), events=ids, height_mm=describe(heights),
            target_mm=describe(commands), double_support_count=sum(support), samples=len(ff),
            wheel_ff_per_side_forward=describe(ff), wheel_policy=wheels(policy), wheel_exec=wheels(executed),
            pitch_abs_peak_10ms_rad_s=describe(rates), pitch_abs_peak_sampled_rad_s=describe(measured))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    results = {label:scan(args.source/label) for label in ('frozen_ff_on','frozen_ff_off')}
    with args.output.open('x') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for mode, data in results.items():
        for level in ('3', '4'):
            g = data['levels'][level]
            print(mode, level, g['n'], g['height_mm']['p10_p50_p90'], g['pitch_abs_peak_10ms_rad_s']['abs_peak'])
