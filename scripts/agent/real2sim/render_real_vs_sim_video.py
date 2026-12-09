"""Render SYSID-3000 archived states only, with synchronized kinematics and traces."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import mesh_vertices
from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS, MODEL_XML, load_spec
from scripts.agent.real2sim.replay_usb_pd_targets import PoseSolver

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/'artifacts/real2sim/20261208-sysid3000-real-log-diag-01'
MODEL = 'mass1710_refit180_com21_stage0'
WINDOWS = (
    ('measured_max_band','最强 10 Hz 横滚抖动'),
    ('height_210_250','正常高度切换'),
    ('middle_neutral','中位停走'),
    ('dynamic_drive_turn','动态行进／转向'),
)
FPS, W, H = 30, 1600, 900
PANEL = (768, 346)
CAM_AZIMUTH, CAM_ELEVATION = 138., -17.
BG, CARD, GRID = '#0d1723', '#142336', '#304156'
WHITE, MUTED, RED, CYAN, AMBER = '#f1f5fa','#b1c2d3','#ff625f','#4bdcd8','#ffbf6d'
CHART_COLORS = (CYAN,AMBER,'#bfa5ff','#8cdc8d')
FONT = Path('/usr/share/fonts/opentype/noto')
FONTS = {size: ImageFont.truetype(str(FONT/('NotoSansCJK-Bold.ttc' if size>=28 else 'NotoSansCJK-Regular.ttc')),size,index=2)
         for size in (15,16,18,19,20,21,22,24,28,33,44)}
CHARTS = (
    ('gyro_x  ·  横滚角速度  (rad/s)',('gyro_x',),lambda t:t[:,0:1]),
    ('Roll / Pitch  ·  姿态  (°)',('Roll','Pitch'),lambda t:t[:,1:3]),
    ('Height / Leg Length  ·  高度与腿长  (mm)',('Height','Left','Right'),lambda t:t[:,3:6]),
    ('Front / Rear Hip Angle  ·  四髋角  (°)',('LF','LR','RF','RR'),lambda t:t[:,6:10]),
)


def text(draw, xy, s, size=19, color=WHITE, anchor=None):
    draw.text(xy,s,fill=color,font=FONTS[size],anchor=anchor)


def interp(t, grid, x):
    return np.array([np.interp(t,grid,c) for c in x.T]).T


def chart_values(gyro, attitude, height, leg, hips):
    return np.column_stack((gyro[:,0],np.rad2deg(attitude[:,:2]),1000*height,1000*leg,np.rad2deg(hips)))


class Window:
    def __init__(self, info, name, stats, saved, logged, dt, zero):
        self.name,self.stats = name,stats
        self.start,self.end = info['score_s']
        self.grid = zero + np.arange(round(info['duration_s']/dt))*dt
        self.duration = self.end-self.start
        trace = saved[:len(self.grid)]
        g = (logged['feedback_us']-logged['origin'])*1e-6
        p = (logged['control_us']-logged['origin'])*1e-6
        angle = Rotation.from_quat(logged['quat'],scalar_first=True).as_euler('xyz')
        angle[:,2] = np.unwrap(angle[:,2])
        real_angle = interp(self.grid,g,angle)
        real_h = np.interp(self.grid,g,logged['hip_height'])
        real_leg = interp(self.grid,g,logged['leg'])
        real_gyro = interp(self.grid,g,logged['gyro'])
        real_hip = interp(self.grid,p,logged['current'][:,:4])
        real_wheel = interp(self.grid,p,logged['velocity'][:,4:])
        self.real = chart_values(real_gyro,real_angle,real_h,real_leg,real_hip)
        self.sim = chart_values(trace[:,14:17],trace[:,12:14],trace[:,17],trace[:,10:12],trace[:,:4])
        roll,pitch = trace[:,12:14].T
        sim_yaw_rate = (np.sin(roll)*trace[:,15]+np.cos(roll)*trace[:,16])/np.cos(pitch)
        sim_yaw = cumulative_trapezoid(sim_yaw_rate,self.grid,initial=0.)
        initial = np.interp(self.start,self.grid,real_angle[:,2])
        real_angle[:,2] -= initial
        sim_yaw -= np.interp(self.start,self.grid,sim_yaw)
        self.pose_real = self.pose_data(real_angle,real_hip,real_wheel)
        self.pose_sim = self.pose_data(np.column_stack((roll,pitch,sim_yaw)),trace[:,:4],trace[:,8:10])
        self.bounds = []
        ix = (self.grid>=self.start-.006)&(self.grid<=self.end+.006)
        for _,_,select in CHARTS:
            v=np.concatenate((select(self.real[ix]),select(self.sim[ix])))
            lo,hi=float(v.min()),float(v.max())
            margin=max(.08*(hi-lo),.1)
            self.bounds.append((lo-margin,hi+margin))

    def pose_data(self, euler, hip, wheel):
        angle = cumulative_trapezoid(wheel,self.grid,axis=0,initial=0.)
        angle -= interp(self.start,self.grid,angle)
        return np.column_stack((euler,hip,angle))

    def numbers(self, t):
        return interp(t,self.grid,self.real),interp(t,self.grid,self.sim)


class Scene:
    def __init__(self):
        assert MODEL_XML.is_file()
        self.solver = PoseSolver()
        spec = load_spec()
        # Render-only floor and visual scale references. These bodies never enter
        # any model rollout or touch the XML on disk.
        world = spec.worldbody
        world.add_geom(name='video_floor',type=mujoco.mjtGeom.mjGEOM_PLANE,pos=[0.,0.,0.],
                       size=[4.,4.,.02],rgba=[.29,.34,.40,1.],contype=0,conaffinity=0)
        for i in range(-8,9):
            color=[.41,.46,.53,1.] if i else [.56,.61,.67,1.]
            for xy,size in (([0.,i*.12],[1.15,.0008,.0003]),([i*.12,0.],[.0008,1.15,.0003])):
                world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,pos=[*xy,.0003],size=size,
                               rgba=color,contype=0,conaffinity=0)
        self.model = spec.compile()
        assert self.model.nq==self.solver.model.nq
        assert all(self.model.joint(n).qposadr[0]==i for n,i in self.solver.qaddr.items())
        self.model.vis.global_.offwidth=PANEL[0]
        self.model.vis.global_.offheight=PANEL[1]
        self.model.vis.headlight.active=1
        self.model.vis.headlight.ambient[:]=[.42,.44,.47]
        self.model.vis.headlight.diffuse[:]=[.8,.8,.8]
        self.model.vis.headlight.specular[:]=[.18,.18,.18]
        self.data=mujoco.MjData(self.model)
        self.camera=mujoco.MjvCamera()
        self.camera.azimuth=CAM_AZIMUTH
        self.camera.elevation=CAM_ELEVATION
        self.camera.lookat[:]=[0.,0.,.195]
        self.opt=mujoco.MjvOption()
        self.opt.geomgroup[:]=[1,1,1,0,0,0]
        self.closure_max=0.
        self.wheel_parts=[(self.model.body(n).id,s) for n,s in (('lfwheel',1.),('rfwheel',-1.))]
        wheel_ids={self.solver.model.body(n).id for n in ('lfwheel','rfwheel')}
        self.wheel_collision=[i for i in self.solver.collision if int(self.solver.model.geom_bodyid[i]) in wheel_ids]
        self.renderer=mujoco.Renderer(self.model,width=PANEL[0],height=PANEL[1])

    def close(self):
        self.renderer.close()

    def render(self, state, close):
        euler, hips, wheels = state[:3],state[3:7],state[7:9]
        motor=dict(zip(('lf0','lf00','rf0','rf00','lfwheel','rfwheel'),np.r_[hips,wheels],strict=True))
        q,residual=self.solver.solve([motor[n] for n in ACTUATED_JOINTS])
        assert np.isfinite(q).all() and residual<2e-4,(state,residual)
        self.closure_max=max(self.closure_max,residual)
        quaternion=Rotation.from_euler('xyz',euler).as_quat(scalar_first=True)
        self.solver.data.qpos[:]=q
        self.solver.data.qpos[3:7]=quaternion
        mujoco.mj_kinematics(self.solver.model,self.solver.data)
        bottom=min(mesh_vertices(self.solver.model,self.solver.data,i)[:,2].min() for i in self.wheel_collision)
        self.data.qpos[:]=q
        self.data.qpos[:7]=[0.,0.,-bottom+.002,*quaternion]
        mujoco.mj_kinematics(self.model,self.data)
        self.camera.distance=.90 if close else 1.04
        self.renderer.update_scene(self.data,camera=self.camera,scene_option=self.opt)
        # Small rotating visual marks distinguish wheel spin from leg motion.
        scene=self.renderer.scene
        for wheel,sign in self.wheel_parts:
            point=self.data.xpos[wheel]+self.data.xmat[wheel].reshape(3,3)@np.array([.036,.027*sign,0.])
            mark=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(mark,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.0045]*3),point,
                                np.eye(3).ravel(),np.array([1.,.61,.16,1.],dtype='f4'))
            scene.ngeom+=1
        return Image.fromarray(self.renderer.render().copy())


def dashed(draw, xy, color):
    # All traces share a uniform time grid, so run lengths represent time rather than line slope.
    for j in range(0,len(xy)-1,8):
        p=xy[j:j+5]
        if len(p)>1:
            draw.line([tuple(row) for row in p],fill=color,width=2)


def plot(draw, w, t, chart, xy):
    name,labels,select=CHARTS[chart]
    x,y=xy
    x1,y1=x+768,y+170
    draw.rounded_rectangle((x,y,x1,y1),radius=12,fill=CARD)
    text(draw,(x+15,y+5),name,20)
    tags=x1-14
    for i,label in reversed(list(enumerate(labels))):
        text(draw,(tags,y+10),label,16,CHART_COLORS[i],anchor='rt')
        tags-=round(FONTS[16].getlength(label))+16
    xa,xb,ya,yb=x+66,x1-20,y+43,y1-27
    duration=min(w.duration,3.0)
    left=np.clip(t-.55*duration,w.start,w.end-duration)
    right=left+duration
    tick=np.linspace(left,right,160)
    r=interp(tick,w.grid,select(w.real)); s=interp(tick,w.grid,select(w.sim))
    lo,hi=w.bounds[chart]
    for ypos,value in zip(np.linspace(ya,yb,3),np.linspace(hi,lo,3),strict=True):
        draw.line((xa,ypos,xb,ypos),fill=GRID,width=1)
        text(draw,(xa-8,ypos),f'{value:.1f}',15,MUTED,anchor='rm')
    for i,(xpos,value) in enumerate(zip(np.linspace(xa,xb,5),np.linspace(left,right,5),strict=True)):
        draw.line((xpos,ya,xpos,yb),fill=GRID,width=1)
        text(draw,(xpos,yb+8),f'{value:.2f}',15,MUTED,anchor='lt' if i==0 else 'rt' if i==4 else 'mt')
    xpos=np.linspace(xa,xb,len(tick))
    for i,color in enumerate(CHART_COLORS[:len(labels)]):
        pos=lambda a:np.column_stack((xpos,yb-(np.clip(a[:,i],lo,hi)-lo)/(hi-lo)*(yb-ya))).astype(int)
        draw.line([tuple(row) for row in pos(r)],fill=color,width=2)
        dashed(draw,pos(s),color)
    cursor=xa+(t-left)/duration*(xb-xa)
    draw.line((cursor,ya-2,cursor,yb+1),fill=RED,width=2)


def comparison(w,t,speed,scene):
    canvas=Image.new('RGB',(W,H),BG)
    draw=ImageDraw.Draw(canvas)
    real,sim=w.numbers(t)
    text(draw,(24,7),w.name,33)
    playback='1.0×' if speed==1. else '0.25×'
    text(draw,(1575,10),f't = {t:06.3f} s   /   {playback}',28,WHITE,anchor='rt')
    text(draw,(25,61),f'gyro_x  真 {real[0]:+6.2f}  仿 {sim[0]:+6.2f} rad/s',22,CYAN)
    text(draw,(573,61),f'Roll  真 {real[1]:+6.2f}°  仿 {sim[1]:+6.2f}°',22,WHITE)
    text(draw,(1090,61),f'Height  真 {real[3]:6.1f}  仿 {sim[3]:6.1f} mm',22,AMBER)
    for i,(source,x,tag,color) in enumerate(((w.pose_real,24,'REAL  ·  实机日志的运动学重建',CYAN),
                                           (w.pose_sim,808,'SIM  ·  17.10 kg + CoM + Stage 0',AMBER))):
        draw.rounded_rectangle((x,103,x+768,500),radius=10,fill=CARD)
        text(draw,(x+13,107),tag,22,color)
        state=interp(t,w.grid,source)
        canvas.paste(scene.render(state,close=(speed==.25)),(x,144))
    for chart,xy in enumerate(((24,503),(808,503),(24,681),(808,681))):
        plot(draw,w,t,chart,xy)
    text(draw,(24,862),'实线 REAL     虚线 SIM     红色游标为当前帧     横轴为有效 RL 起点后的秒数',18,MUTED)
    text(draw,(1575,862),'平移居中 · 轮角积分 · 落地高度重建',18,MUTED,anchor='rt')
    return canvas


def title(w,index):
    canvas=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(canvas)
    d.rounded_rectangle((95,122,1505,778),radius=26,fill=CARD)
    text(d,(145,157),f'窗口 {index:02d}  /  SYSID-3000 实录与闭环回放',24,CYAN)
    text(d,(145,220),w.name,44)
    text(d,(145,305),f'实录 {w.start:.3f}–{w.end:.3f} s   ｜   '+('1.0× 实时与 0.25× 慢放' if index==1 else '1.0× 实时'),24,MUTED)
    q=w.stats;r=q['measured_gyro'];s=q['simulation_gyro']
    text(d,(145,400),f"髋角 RMSE   {q['hip_pooled_rmse_deg']:.1f}°       高度对实机 RMSE   {q['height_vs_real_rmse_mm']:.1f} mm",28)
    text(d,(145,484),f"8–13 Hz 横滚 RMS   真 {r['band_rms_rad_s']:.4f}  /  仿 {s['band_rms_rad_s']:.4f} rad/s",28)
    text(d,(145,564),f"带内主频   真 {r['peak_8_13_hz']:.2f}  /  仿 {s['peak_8_13_hz']:.2f} Hz",28)
    text(d,(145,664),'左侧为实机日志重建，右侧为已保存的 MuJoCo Warp 闭环轨迹',21,MUTED)
    return canvas


def load_windows(source):
    metrics=json.loads((source/'metrics.json').read_text())
    with np.load(source/'normalized.npz',allow_pickle=False) as f:
        raw={k:f[k] for k in ('origin','feedback_us','quat','gyro','hip_height','leg','control_us','current','velocity')}
    with np.load(source/'gpu-replay-traces.npz',allow_pickle=False) as f:
        replay=f['replay'];starts=f['window_start_us'];dt=float(f['sample_dt_s'])
    candidates=[name for name in metrics['replay'][WINDOWS[0][0]]]
    variant=candidates.index(MODEL)
    assert variant==2 and dt==.005 and len(starts)==len(metrics['windows'])
    all_windows=[]
    for key,name in WINDOWS:
        i,info=next((i,w) for i,w in enumerate(metrics['windows']) if w['id']==key)
        assert int(starts[i])==info['start_board_us']
        all_windows.append(Window(info,name,metrics['replay'][key][MODEL],replay[:,variant,i],raw,dt,
                                  (int(starts[i])-int(raw['origin']))*1e-6))
    return all_windows


def writer(path):
    return imageio.get_writer(path,fps=FPS,codec='libx264',pixelformat='yuv420p',macro_block_size=1,
                              ffmpeg_params=['-preset','fast','-crf','18','-movflags','+faststart'])


def verify(path,n,marks,previews=None):
    count,duration=imageio_ffmpeg.count_frames_and_secs(str(path))
    assert count==n and abs(duration-n/FPS)<.03,(path,count,duration)
    with imageio.get_reader(path) as reader:
        meta=reader.get_meta_data()
        assert meta['fps']==FPS and tuple(meta['size'])==(W,H) and meta['codec']=='h264',meta
        pixel_format=str(meta['pix_fmt']).split('(',1)[0].strip()
        assert pixel_format=='yuv420p',meta
        sampled={}
        for idx in sorted({0,n//2,n-1,*marks}):
            image=reader.get_data(idx)
            assert image.shape==(H,W,3) and image.std()>10. and np.quantile(image,.995)>150.,(path,idx)
            sampled[idx]=float(image.std())
            if previews is not None:
                Image.fromarray(image).save(previews/f'{path.stem}-{idx:04d}.jpg',quality=88)
    return dict(codec=meta['codec'],pixel_format=pixel_format,resolution=list(meta['size']),
                fps=meta['fps'],frames=count,duration_s=count/FPS,decoded_checks_std=sampled)


def stamp(s):
    return f'{int(s//60):02d}:{s%60:06.3f}'


def notes(out,sections,main_stats,slow_stats,window,pose_error):
    closure = (f'闭链重建最大间隙为 {1000*pose_error:.4f} mm。' if pose_error is not None else
               '渲染时逐帧检查闭链重建间隙小于 0.2 mm。')
    lines=['# 实机日志与最新底座闭环仿真视频','',
           '| 文件绝对路径 | 时长 | 格式 | 抽检帧 |','|---|---:|---|---|']
    for file,stats in (('real_vs_sim_comparison.mp4',main_stats),('roll_10hz_slowmo_025x.mp4',slow_stats)):
        lines.append(f"| `{out/file}` | {stats['duration_s']:.3f} s | {W}×{H} · {FPS} fps · H.264 · yuv420p | {', '.join(map(str,stats['decoded_checks_std']))} |")
    lines+=['','## 主对照时间轴','','| 播放时间 | 段 | 实录时间 s |','|---|---|---|']
    for a,b,label,t in sections:
        lines.append(f'| {stamp(a/FPS)}–{stamp(b/FPS)} | {label} | {t} |')
    lines+=['',f'专题视频 {stamp(0)}–{stamp(slow_stats["duration_s"])} 为实录 {window.start:.3f}–{window.end:.3f} s 的 0.25× 慢放。','',
            '## 核心看点','',
            '- 最强窗实机 8–13 Hz 横滚 RMS 约 1.8321 rad/s，主峰 10.05 Hz。最新底座约 0.0039 rad/s，主峰 9.25 Hz。两种倍速的曲线与姿态均使用同一源时间。',
            '- 正常高度窗的关节构型差异较小，髋角 RMSE 3.0°，高度对实机 RMSE 4.8 mm。实机横滚仍有约 9.8 Hz 主峰。',
            '- 中位停走窗髋角 RMSE 2.5°，高度对实机 RMSE 3.6 mm。曲线保留停走稳定段的波动。',
            '- 动态窗包含前行和转向，视角固定为相同的前斜 3/4 视角，头向变化相对各窗首帧。',
            '', '## 渲染与核验','',
            '左侧根据 H7 时间轴、IMU 姿态和四髋角运动学重建。右侧使用已保存的最新底座 GPU 闭环轨迹。两侧轮角由各自轮速积分，最低轮缘按只读 XML 几何落地，世界平移居中。仿真相对偏航由保存的机身角速度与姿态积分。橙色轮标是轮角可视化辅助。曲线和 HUD 使用记录的机身高度代理，画面脚底放置使用几何落地高度。'+closure,
            '', '无新增物理步进或训练。使用 libx264 编码并按记录帧率播放。PIL 下半屏中实线是真机、虚线是仿真，竖向红线是当前源时刻。首、中、尾与段落边界抽解通过。']
    (out/'VIDEO_NOTES.md').write_text('\n'.join(lines)+'\n')


def timeline(windows):
    items=[]
    offset=0
    for i,w in enumerate(windows):
        times=f'{w.start:.3f}–{w.end:.3f}'
        for speed in ((0.,1.,.25) if i==0 else (0.,1.)):
            count=round(.8*FPS if speed==0. else w.duration*FPS/speed)
            label='标题' if speed==0. else '1.0×' if speed==1. else '0.25×'
            items.append((offset,offset+count,f'{w.name} · {label}',times,w,speed))
            offset+=count
    return items


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--source',type=Path,default=DATA)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--preview',type=Path)
    parser.add_argument('--verify-existing',action='store_true')
    args=parser.parse_args()
    assert not (args.preview and (args.output or args.verify_existing))
    ws=load_windows(args.source.resolve())
    if args.preview:
        scene=Scene()
        try:
            args.preview.mkdir(parents=True,exist_ok=True)
            for i,w in enumerate(ws):
                title(w,i+1).save(args.preview/f'title-{i+1}.jpg',quality=90)
                comparison(w,w.start+.52*w.duration,.25 if i==0 else 1.,scene).save(
                    args.preview/f'frame-{i+1}.jpg',quality=90)
        finally:
            scene.close()
        return

    out=(args.output or args.source/'videos').resolve()
    main_path=out/'real_vs_sim_comparison.mp4'
    slow_path=out/'roll_10hz_slowmo_025x.mp4'
    sections=timeline(ws)
    closure=None
    if not args.verify_existing:
        out.mkdir(parents=True,exist_ok=False)
        scene=Scene()
        try:
            with writer(main_path) as main,writer(slow_path) as slow:
                for start,end,label,_,w,speed in sections:
                    card=np.asarray(title(w,ws.index(w)+1)) if speed==0. else None
                    for frame in range(end-start):
                        t=min(w.start+frame*speed/FPS,np.nextafter(w.end,w.start))
                        canvas=card if card is not None else np.asarray(comparison(w,t,speed,scene))
                        main.append_data(canvas)
                        if speed==.25:
                            slow.append_data(canvas)
                    print(label,end-start,'frames',flush=True)
            closure=scene.closure_max
        finally:
            scene.close()
    main_stats=verify(main_path,sections[-1][1],[start for start,_,*rest in sections])
    slow_stats=verify(slow_path,round(ws[0].duration*FPS/.25),[FPS])
    notes(out,[row[:4] for row in sections],main_stats,slow_stats,ws[0],closure)


if __name__=='__main__':
    main()
