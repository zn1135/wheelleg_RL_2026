"""Render the recorded GPU states and commands at their original times, without stepping a simulator."""
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
from PIL import Image, ImageDraw, ImageFont

from scripts.agent.fudan_ppo_walk.render import nearest_trace_ticks

W, H, FPS = 1152, 720, 50
SCENE_H = 496
FONT = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')


def measurements(trace, initial, dt):
    if 'qpos_time' in trace:
        poses = trace['qpos']
        times = trace['qpos_time']
        ticks = nearest_trace_ticks(trace['time'], times)
        if not np.allclose(trace['time'][ticks], times, rtol=0, atol=1e-7):
            raise ValueError('Missing matching sensor timestamps')
        vx = trace['linear_body'][ticks, 0]
        yaw = trace['angular_body'][ticks, 2]
        pitch = trace['roll_pitch_deg'][ticks, 1]
    else:
        poses = np.vstack((initial['qpos'][0], trace['qpos']))
        times = np.r_[0., trace['time']]
        velocity = np.vstack((initial['qvel'][0], trace['qvel']))
        w,x,y,z = poses[:, 3:7].T
        forward = np.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), axis=-1)
        vx = (forward*velocity[:, :3]).sum(-1)
        yaw = velocity[:, 5]
        pitch = np.degrees(np.arcsin((-forward[:, 2]).clip(-1.,1.)))
    if (len(times) != len(trace['commands'])+1 or len(poses) != len(times)
            or not np.allclose(times, np.arange(len(times))*dt, atol=1e-7, rtol=0)):
        raise ValueError('Incomplete camera pose/command timeline')
    return poses, times, np.stack((vx, yaw, poses[:, 2]*100, pitch), axis=-1)


def render(directory, result, output):
    row, = result['samples']
    case = row['case']
    protocol = json.loads((directory/'protocol.json').read_text())
    with np.load(directory/'traces'/(row['sample_id']+'.npz'), allow_pickle=False) as data:
        trace = dict(data)
    with np.load(directory/'initial.npz', allow_pickle=False) as initial:
        poses, times, values = measurements(trace, initial, protocol['policy_dt'])
    model = mujoco.MjModel.from_binary_path(str(directory/'model.mjb'))
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = W, SCENE_H
    model.vis.quality.offsamples = 2
    state, camera, opt = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.MjvOption()
    flat = 'qpos_time' in trace
    camera.distance = 1.12 if flat else 2.1
    camera.elevation, camera.azimuth = -24., 113.
    model.light_diffuse[:] *= .70
    model.light_specular[:] *= .60
    model.vis.headlight.diffuse[:] *= .75
    opt.geomgroup[3:] = 0
    chinese = FONT.is_file()
    def font(size):
        return ImageFont.truetype(str(FONT),size,index=2) if chinese else ImageFont.truetype('DejaVuSans.ttf',size)
    label, main, number = font(19), font(22), font(34)
    text = '#f3f7fd'
    accent, faint = '#7ce6cc', '#b5c4d7'
    titles = ['前进速度', '转向速度', '车身高度' if flat else '机身 Z 坐标', '俯仰角'] if chinese else ['Speed','Yaw rate','Body height' if flat else 'Body Z','Pitch']
    units = ['m/s','rad/s','cm','°']
    def caption(cmd):
        v,y,_ = cmd
        if case['id'] not in ('demo','short_stop'):
            return case['id']
        if not v:
            return ('原地转向' if y else '停车') if chinese else ('Spin' if y else 'Stop')
        if y:
            return '行进转弯' if chinese else 'Turn'
        return ('前进' if v > 0 else '倒车') if chinese else ('Forward' if v > 0 else 'Reverse')
    peak = np.abs(trace['roll_pitch_deg'][:, 1] if flat else values[:, 3]).max()
    timeline = np.arange(round(times[-1]*FPS))/FPS
    if not len(timeline):
        timeline = np.array([0.])
    frame_index = nearest_trace_ticks(times, timeline)
    with mujoco.Renderer(model, width=W, height=SCENE_H) as renderer, imageio.get_writer(
            output, fps=FPS, codec='libx264', quality=8, macro_block_size=16,
            ffmpeg_params=['-movflags','+faststart','-threads','2']) as writer:
        for i in frame_index:
            t, q = times[i], poses[i]
            state.qpos[:] = q
            mujoco.mj_forward(model, state)
            camera.lookat[:] = q[:3]
            camera.lookat[2] -= .025
            renderer.update_scene(state, camera=camera, scene_option=opt)
            if flat:
                # 固定在世界坐标中的米标，避免跟拍镜头掩盖停车漂移。
                for x in range(int(np.floor(q[0]))-2, int(np.floor(q[0]))+3):
                    for y in range(int(np.floor(q[1]))-2, int(np.floor(q[1]))+3):
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.array([.038,.038,.002]),
                            np.array([float(x),float(y),.002]),np.eye(3).reshape(9),np.array([1.,.75,.21,1.]))
                        renderer.scene.ngeom += 1
            frame = Image.new('RGB', (W,H), '#101d30')
            frame.paste(Image.fromarray(renderer.render()), (0,64))
            draw = ImageDraw.Draw(frame)
            idx = min(i,len(trace['commands'])-1)
            cmd = trace['commands'][idx]
            request = trace.get('requested_commands', trace['commands'])[idx]
            name = f"{result['task']}    /    {result['iterations']}    /    {result['actual']['mass_kg']:.2f} kg"
            if 'vx_accel_limit' in result['actual']:
                name += f"    /    {result['actual']['vx_accel_limit']:g} m/s²"
            draw.text((28,30), name, font=main, anchor='lm', fill=text)
            draw.text((W-328,30), caption(request), font=main, anchor='rm', fill=accent)
            draw.text((W-28,30), f'{t:05.2f} / {times[-1]:05.2f} s     1×', font=main, anchor='rm',fill=text)
            draw.rectangle((0,560,W,565),fill='#344960')
            draw.rectangle((0,560,int(W*t/times[-1]),565),fill=accent)
            for segment in case['segments'][1:]:
                x = int(W*segment['start']/times[-1])
                draw.line((x,558,x,568),fill=text,width=2)
            for j,title in enumerate(titles):
                x = 28 + j*286
                draw.text((x,592),title+'   '+units[j],font=label,fill=faint,anchor='lm')
                draw.text((x,637),f'{values[i,j]:+.2f}' if j != 2 else f'{values[i,j]:.1f}',
                          font=number,fill=text,anchor='lm')
                if j < 2 or (j == 2 and flat):
                    target = f'{cmd[j]:+.2f}' if j != 2 else f'{100*cmd[j]:.1f}'
                    subtitle = ('指令  ' if chinese else 'Target  ')+target
                    if j == 0 and 'requested_commands' in trace:
                        subtitle = (('目标 → 指令  ' if chinese else 'Goal → cmd  ') +
                                    f'{request[0]:+.2f} → {cmd[0]:+.2f}')
                elif j == 3:
                    subtitle = ('全程峰值  ' if chinese else 'Peak  ')+f'{peak:.1f}°'
                else:
                    subtitle = ('高度指令  ' if chinese else 'Height target  ')+f'{cmd[2]*100:.1f} cm'
                draw.text((x,686),subtitle,font=label,anchor='lm',fill=accent)
            writer.append_data(np.asarray(frame))
    return dict(frames=len(frame_index), fps=FPS, duration_s=float(times[-1]),
                sample_id=row['sample_id'], trajectory_sha256=row['trajectory_sha256'])
