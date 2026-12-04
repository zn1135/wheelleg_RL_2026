"""Verify the saved replay score and plot held-out 6120 joint angles."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(run):
    summary = json.loads((run / 'report.json').read_text())
    cases = summary['cases']
    with np.load(run / 'trace.npz') as bundle:
        actual = np.rad2deg(bundle['angle'])
        simulated = np.rad2deg(bundle['virtual'][..., :4].transpose(1, 0, 2, 3))
        observed = bundle['observed']
    delta = np.where(observed[:, :, None, None], simulated - actual[:, :, None], np.nan)
    by_case = np.sqrt(np.nanmean(delta**2, axis=1))
    np.testing.assert_allclose(by_case, summary['metrics']['full']['cases']['angle_deg'], atol=2e-5, rtol=0)
    if summary['fit_history']:
        scores = np.array([g['angle_mse_rad2'] for g in summary['fit_history']])
        fit = [i for i, case in enumerate(cases) if case['role'] == 'fit']
        from_trace = np.deg2rad(by_case[fit, 1])
        np.testing.assert_allclose(np.mean(from_trace**2), scores.min(), rtol=.002, atol=1e-8)

    plt.rcParams.update({'font.family': 'Noto Sans CJK SC', 'axes.unicode_minus': False})
    fig, axes = plt.subplots(4, 2, figsize=(11.2, 8.4), sharex=True, layout='constrained')
    t = np.arange(actual.shape[1]) / 1000
    for column, (direction, label) in enumerate((('extend', '伸腿'), ('retract', '收腿'))):
        options = [i for i, case in enumerate(cases) if case['role'] == 'held' and case['direction'] == direction]
        match = min(options, key=lambda i: abs(cases[i]['target_mm'] - 210))
        axes[0, column].set_title(f'{label}到 {cases[match]["target_mm"]} mm · 留出段')
        for motor, (axis, hip) in enumerate(zip(axes[:, column], ('左前', '左后', '右前', '右后'))):
            good = observed[match]
            axis.plot(t[good], actual[match, good, motor], color='#24292f', lw=1.3, label='实机')
            axis.plot(t, simulated[match, :, 0, motor], color='#8095b6', lw=1.2, label='原模型')
            axis.plot(t, simulated[match, :, 1, motor], color='#bc5036', lw=1.2, label='冻结候选')
            axis.axvline(cases[match]['transition_ms'] / 1000, color='#a0a0a0', linestyle=':', lw=.9)
            axis.set_ylabel(f'{hip} / °')
            axis.grid(alpha=.19)
        axes[-1, column].set_xlabel('回放时间 / s')
    axes[0, 0].legend(loc='best', ncols=3, fontsize=8)
    fig.savefig(run / 'held_angles.png', dpi=150)
    plt.close(fig)
    print(f'Verified four-axis RMSE for {len(cases)} saved windows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    report(parser.parse_args().run)
