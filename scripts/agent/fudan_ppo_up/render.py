"""Render normal-speed videos from the frozen Warp pose recording without re-simulation."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts

from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha


FPS = 50
WIDTH, HEIGHT = 960, 544


def render_one(model, recording, video, row):
    with np.load(recording, allow_pickle=False) as data:
        poses, origin, trace = data['qpos'], data['origin'], data['trace']
        fields = {name: i for i, name in enumerate(data['fields'])}
    assert abs((len(poses) - 1) * .01 - row['duration_s']) < 1e-6
    dataset = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 104., -17., 2.60
    options = mujoco.MjvOption()
    options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    font = ImageFont.truetype('DejaVuSans.ttf', 17)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 18)
    # Each 50 Hz frame ends a 20 ms interval and includes the terminal pose.
    indices = np.minimum(np.arange(2, len(poses)+1, 2), len(poses)-1)
    look_x = poses[0, 0] + .48
    look_z = .33
    temporary = video.with_suffix('.tmp.mp4')
    writer = imageio_ffmpeg.write_frames(str(temporary), (WIDTH, HEIGHT), fps=FPS,
        codec='libx264', pix_fmt_out='yuv420p', quality=8, macro_block_size=16,
        output_params=['-movflags', '+faststart', '-threads', '3'])
    try:
        with mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
            writer.send(None)
            try:
                for i in indices:
                    dataset.qpos[:] = poses[i]
                    mujoco.mj_forward(model, dataset)
                    look_x += .14 * (poses[i, 0] + .48 - look_x)
                    look_z += .10 * (np.clip(poses[i, 2]+.055, .30, .86) - look_z)
                    camera.lookat[:] = (look_x, .55*poses[i, 1] + .45*origin[1], look_z)
                    renderer.update_scene(dataset, camera=camera, scene_option=options)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    point = trace[max(0, i-1)]
                    stage = int(point[fields['stage']])
                    clean = point[fields['handoff_ticks']] * .01
                    vx, yaw = point[fields['cmd_vx']], point[fields['cmd_yaw']]
                    draw.rectangle((0, 0, WIDTH, 41), fill='#19242E')
                    draw.text((18, 10), f"Level {row['level']}   |   k_ff {row['k_ff']:.2f}   |   {row['outcome']}   |   case {row['env']}",
                              font=bold, fill='white')
                    draw.text((WIDTH-16, 11), f"{i*.01:.2f} s    GPU replay   1x", anchor='ra',
                              font=font, fill='#E6EEF4')
                    draw.rectangle((0, HEIGHT-39, WIDTH, HEIGHT), fill='#19242E')
                    draw.text((18, HEIGHT-30), f"Command   {vx:.2f} m/s   {yaw:+.2f} rad/s",
                              font=font, fill='#E6EEF4')
                    draw.text((WIDTH-16, HEIGHT-30), f"Steps   {stage}/3      Handoff   {clean:.2f}/0.50 s",
                              anchor='ra', font=font, fill='#C8F0DF')
                    writer.send(np.asarray(frame))
            finally:
                writer.close()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-xerror', '-i', str(temporary),
                        '-f', 'null', '-'], check=True)
        frames, duration = imageio_ffmpeg.count_frames_and_secs(str(temporary))
        assert frames == len(indices) and abs(duration - row['duration_s']) <= 1/FPS + .001
        temporary.replace(video)
        return dict(**row, filename=video.name, source_trace_sha256=sha(recording), sha256=sha(video),
                    fps=FPS, frames=frames, decoded_duration_s=duration, speed=1., full_decode_passed=True)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    args = parser.parse_args()
    root = args.recording
    result = json.loads((root / 'summary.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    assert result['checkpoint_sha256'] == protocol['checkpoint_sha256'] and result['frozen_weights_unchanged']
    assert protocol['timing']['policy_dt'] == .01
    model = mujoco.MjModel.from_binary_path(str(root / 'scene.mjb'))
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    # The compiled generator assigns neutral grey to every tread. Colour only the replay scene.
    colors = {'floor': (.16,.21,.26), 'step1': (.30,.58,.56), 'step2': (.26,.45,.61),
              'step3': (.40,.55,.70), 'rim': (.91,.53,.19)}
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.name.startswith('up_'):
            geom.rgba[:3] = colors[geom.name.rsplit('_', 1)[-1]]
    model.light_diffuse[:] *= .40
    model.light_specular[:] *= .20
    model.vis.headlight.ambient[:] = (.32, .32, .32)
    model.vis.headlight.diffuse[:] = (.56, .56, .56)
    model.light_castshadow[:] = False
    model.mat_reflectance[:] = 0.
    videos = {}
    for name, row in result['selected_replays'].items():
        row['k_ff'] = result['k_ff']
        videos[name] = render_one(model, root / f'{name}.npz', root / f'{name}.mp4', row)
        print(name, videos[name]['frames'], 'frames, full decode passed', flush=True)
    with (root / 'videos.json').open('x') as stream:
        json.dump(videos, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
