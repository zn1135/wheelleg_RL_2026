"""isaac / ablation media. Run with python -m scripts.agent isaac <action>."""
import argparse
import json
from pathlib import Path


def compose_chuanliantui_factor_videos():
    """Compose existing paired replay videos with their recorded support forces."""
    import hashlib

    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    GROUPS = (
        ('baseline', 'A | Original height recipe'),
        ('recovery_reference', 'B | Recovery reference'),
        ('skip_righting', 'C | Skip righting restart'),
        ('keep_height', 'D | Keep height rewards'),
        ('keep_contact', 'E | Keep contact penalty'),
        ('bearing_reward', 'F | Ground load reward'),
    )

    p = argparse.ArgumentParser(description=compose_chuanliantui_factor_videos.__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
    reports = {case: json.loads((args.campaign / case / 'final500/evaluation.json').read_text())
               for case, _ in GROUPS}
    assert all(r['completed_updates'] == 2500 for r in reports.values())
    record = dict(completed_updates=2500, sample=0, learning=False,
        source='existing recorded GPU qpos replay videos; composition only, no simulation',
        layout='two columns, three rows; A B / C D / E F', fps=10, poses={})
    for pose in ('ground', 'normal'):
        hashes = {r['poses'][pose]['initial_state_sha256'] for r in reports.values()}
        assert len(hashes) == 1, 'Replay initial states differ'
        paths = [args.campaign / case / 'final500' / f'comparison-{pose}.mp4' for case, _ in GROUPS]
        readers = [imageio.get_reader(str(path), 'ffmpeg') for path in paths]
        metas = [reader.get_meta_data() for reader in readers]
        assert all(m['size'] == (640, 320) and abs(m['fps'] - 10) < 1e-6 for m in metas)
        counts = [reader.count_frames() for reader in readers]
        assert len(set(counts)) == 1 and counts[0] == 201, counts
        width, height, title, footer = 640, 320, 36, 36
        tile_height = height + title + footer
        target = args.output / f'six-groups-{pose}.mp4'
        try:
            with imageio.get_writer(str(target), fps=10, codec='libx264', quality=8,
                                   macro_block_size=1, ffmpeg_params=['-threads', '2']) as writer:
                for frame in range(counts[0]):
                    canvas = Image.new('RGB', (2 * width, 3 * tile_height), '#eeeeee')
                    draw = ImageDraw.Draw(canvas)
                    for index, ((case, label), reader) in enumerate(zip(GROUPS, readers)):
                        x, y = index % 2 * width, index // 2 * tile_height
                        canvas.paste(Image.fromarray(reader.get_data(frame)), (x, y + title))
                        draw.text((x + 8, y + 5), label + ' | 2500 updates', fill='black', font=font)
                        if frame:
                            trace = reports[case]['poses'][pose]['trajectory'][frame - 1]
                            assert abs(trace['time_s'] - frame * .1) < 1e-6
                            left, right = trace['sample0_wheel_n']
                            other = trace['sample0_other_n']
                            text = f'Wheels: {left:.1f}/{right:.1f} N | Nonwheel: {other:.1f} N'
                        else:
                            text = 'Identical initial state | sample 0 | target height 0.30 m'
                        draw.text((x + 8, y + title + height + 5), text, fill='black', font=font)
                    writer.append_data(np.asarray(canvas))
                    if frame in (0, 100, 200):
                        canvas.save(args.output / f'{pose}-frame-{frame:03d}.png')
            verify = imageio.get_reader(str(target), 'ffmpeg')
            try:
                assert verify.count_frames() == 201
                meta = verify.get_meta_data()
                assert meta['size'] == (1280, 1176) and abs(meta['fps'] - 10) < 1e-6
            finally:
                verify.close()
            record['poses'][pose] = dict(frames=201, duration_s=20.1, size=[1280, 1176],
                initial_state_sha256=next(iter(hashes)),
                inputs={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                output_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            print('COMPOSED_VIDEO ' + str(target), flush=True)
        finally:
            for reader in readers:
                reader.close()
    (args.output / 'composition.json').write_text(json.dumps(record, indent=2) + '\n')


def plot_chuanliantui_ablation_evaluation():
    """Plot recorded ablation height trajectories; needs no simulation runtime."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=plot_chuanliantui_ablation_evaluation.__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.report.read_text(encoding='utf-8'))
    names = {'baseline': 'A baseline', 'wide_height': 'B wide height',
             'mode_reward': 'C mode reward', 'recover_timeout': 'D recover timeout'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for axis, pose in zip(axes, ('normal', 'ground')):
        axis.axhspan(record['command']['height'] - .03, record['command']['height'] + .03,
                     color='green', alpha=.09, label='Height tolerance +/-3 cm')
        axis.axhline(record['command']['height'], color='green', linestyle='--', linewidth=1)
        for group, results in record['groups'].items():
            rows = results['poses'][pose]['trajectory']
            axis.plot([r['time_s'] for r in rows], [r['mean_height_m'] for r in rows],
                      label=names[group], linewidth=1.5)
        axis.set(title=f'{pose.capitalize()} starts (32 paired samples)',
                 xlabel='Time (s)', xlim=(0, 20), ylim=(.10, .40))
        axis.grid(alpha=.25)
    axes[0].set_ylabel('Mean root height above ground (m)')
    axes[1].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'Final checkpoint model_{record["iteration_index"]}: zero velocity, target 0.30 m')
    fig.tight_layout()
    if args.output.exists():
        raise FileExistsError(args.output)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


def render_chuanliantui_ablation_replay():
    """Render recorded MuJoCo qpos into four-policy comparison videos; no simulation.

Use the same Linux runtime/version as the recorder. Set MUJOCO_GL=egl (or
osmesa) before launching. This script never reads or writes training logs.
"""

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=render_chuanliantui_ablation_replay.__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--groups', nargs='+', default=['baseline', 'wide_height', 'mode_reward', 'recover_timeout'])
    parser.add_argument('--width', type=int, default=320)
    args = parser.parse_args()
    root = args.input
    groups = tuple(args.groups)
    if args.width < 32 or not groups or any('/' in g or '\\' in g for g in groups):
        parser.error('Use valid group labels and width >=32')
    label_map = dict(baseline='A baseline', wide_height='B wide height',
                     mode_reward='C mode reward', recover_timeout='D recover timeout',
                     getup_r15='r15 | assistance OFF')
    labels = tuple(label_map.get(g, g) for g in groups)
    report_path = root / 'evaluation.json'
    target_height = json.loads(report_path.read_text()).get('command', {}).get('height', .30) if report_path.exists() else .30
    model = mujoco.MjModel.from_binary_path(str(root / 'scene.mjb'))
    data = mujoco.MjData(model)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/base_link')
    if base < 0:
        raise ValueError('Robot base not found in recorded scene')
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 1.15
    camera.azimuth = 135
    camera.elevation = -20
    option = mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
    width, height, header = args.width, 288, 32
    poster = Image.new('RGB', (len(groups) * width, 2 * (height + header)), 'white')
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for row, pose in enumerate(('normal', 'ground')):
            streams = [np.load(root / f'{g}-{pose}-qpos.npz') for g in groups]
            count = min(len(s['time_s']) for s in streams)
            if not all(np.array_equal(streams[0]['time_s'][:count], s['time_s'][:count]) for s in streams):
                raise ValueError('Representative replay timestamps differ')
            target = root / f'comparison-{pose}.mp4'
            if target.exists():
                raise FileExistsError(target)
            with imageio.get_writer(str(target), fps=10, codec='libx264',
                                    quality=8, macro_block_size=1) as writer:
                for frame in range(count):
                    canvas = Image.new('RGB', (len(groups) * width, height + header), '#eeeeee')
                    draw = ImageDraw.Draw(canvas)
                    for col, stream in enumerate(streams):
                        data.qpos[:] = stream['qpos'][frame]
                        mujoco.mj_forward(model, data)
                        camera.lookat[:] = data.xpos[base]
                        renderer.update_scene(data, camera=camera, scene_option=option)
                        canvas.paste(Image.fromarray(renderer.render().copy()), (col * width, header))
                        draw.text((col * width + 5, 3), f'{labels[col]} | {pose} | t={stream["time_s"][frame]:.1f}s', fill='black')
                        draw.text((col * width + 5, 17), f'sample 0 | height {data.xpos[base, 2]:.3f}m / target {target_height:.2f}m', fill='black')
                    writer.append_data(np.array(canvas))
                    if frame == count - 1:
                        poster.paste(canvas, (0, row * (height + header)))
            for stream in streams:
                stream.close()
            print('REPLAY_VIDEO ' + str(target), flush=True)
        poster.save(root / 'comparison-final.png')
        (root / 'render-record.json').write_text(json.dumps(dict(
            mujoco_version=mujoco.__version__, fps=10,
            source='recorded GPU rollout qpos; mj_forward only; no reintegration',
            representative_sample=0, policy_order=list(groups),
            poses=['normal', 'ground']), indent=2) + '\n')
    finally:
        renderer.close()
