"""Render measured poses at 1×. This viewer never advances the simulation."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ct_mjlab.supermimic_walk6000.course import segments, WIDTH, TRACKS

W,H=1440,810
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-'
INK='#F6FAFA'
MUTED='#ADC2CC'
TEAL='#64E8D8'
GOLD='#FFC06D'
RED='#FF947C'
DARK='#0C1926'


def sha(path):
    with Path(path).open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype(FONT+('Bold' if bold else 'Regular')+'.ttc',size,index=2)


def scene(xml,track,width,height):
    src=ET.parse(xml).getroot()
    src.find('compiler').set('meshdir',str(xml.parent.parent/'meshes'))
    assets=src.find('asset')
    world=src.find('worldbody')
    ET.SubElement(assets,'texture',name='sky',type='skybox',builtin='gradient',rgb1='.37 .52 .63',rgb2='.10 .20 .29',
                  width='256',height='1536')
    tex=src.find("./asset/texture[@name='grid']")
    tex.set('rgb1','.38 .46 .53')
    tex.set('rgb2','.32 .40 .47')
    mat=src.find("./asset/material[@name='grid']")
    mat.set('texrepeat','1. 1.')
    mat.set('reflectance','.035')
    mat.set('specular','.1')
    ET.SubElement(world,'geom',name='floor',type='plane',size='0 0 .05',material='grid')
    def box(px,py,pz,dx,dy,dz,color,alpha=0.):
        return ET.SubElement(world,'geom',type='box',pos=f'{px} {py} {pz}',size=f'{dx} {dy} {dz}',
            quat=f'{math.cos(alpha/2)} 0 {-math.sin(alpha/2)} 0',rgba=color+' 1',contype='0',conaffinity='0')
    # 路肩与里程线只用于标识距离，碰撞表面直接复用训练场定义。
    for s in (-1.,1.):
        y=s*2.08
        box(8,y,.001,21,.016,.001,'.80 .88 .88')
        for k in range(-6,25):
            box(k,y+s*.084,.001,.01,.064,.001,'.74 .88 .88')
    if not track:
        for k in range(-7,25):
            box(k,.81,.001,.009,.073,.001,'.16 .78 .77')
    for j,(a,b,lo,hi) in enumerate(segments(track)):
        ang=math.atan2(hi-lo,b-a)
        dep=.5*(max(lo,hi)+.02) if lo==hi else .022
        if track in (5,6):color=['.14 .54 .60','.23 .66 .63','.13 .53 .58'][j]
        elif track in (7,8,14):color=('.82 .48 .245' if (j//(2 if track==14 else 1))%2 else '.94 .595 .315')
        elif track in (9,10,11,13):color=('.99 .73 .20' if j%3!=1 else '.25 .22 .21')
        elif track==12:color=('.20 .56 .48' if j%2 else '.28 .66 .55')
        else:color='.72 .30 .23'
        box((a+b)*.5+dep*math.sin(ang),0,(lo+hi)*.5-dep*math.cos(ang),
            math.hypot(hi-lo,b-a)*.5,WIDTH*.5,dep,color,ang)
    model=mujoco.MjModel.from_xml_string(ET.tostring(src,encoding='unicode'))
    assert model.nq==25
    for i in range(model.ngeom):
        if model.geom_group[i]!=2:continue
        part=model.body(model.geom_bodyid[i]).name
        model.geom_matid[i]=-1
        model.geom_rgba[i]=([.06,.105,.14,1] if 'wheel' in part else [.08,.43,.59,1] if part=='base_link'
                            else [.90,.46,.15,1] if 'spring' in part else [.84,.89,.88,1])
    model.vis.global_.offwidth=width
    model.vis.global_.offheight=height
    model.vis.quality.shadowsize=2048
    model.vis.quality.offsamples=4
    model.vis.headlight.ambient[:]=.46
    model.vis.headlight.diffuse[:]=.50
    model.vis.headlight.specular[:]=.12
    model.light_dir[:]=[-.3,.16,-1.]
    model.light_diffuse[:]=[.52,.53,.55]
    model.stat.extent=2.2
    model.vis.map.znear=.012
    model.vis.map.zfar=45.
    model.vis.map.shadowscale=1.2
    model.vis.map.fogstart=4.5
    model.vis.map.fogend=14.
    model.vis.rgba.fog[:]=[.27,.38,.48,1.]
    return model


def camera_setup():
    cam=mujoco.MjvCamera()
    opt=mujoco.MjvOption()
    opt.geomgroup[:]=[1,0,1,0,0,0]
    opt.sitegroup[:]=0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON]=0
    return cam,opt


def title(draw,x,y,s,size=18,color=INK,bold=False,anchor='lm'):
    draw.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)


def make_frame(frame,meta,row,spec,idx,sample,elapsed,duration,record,cmd,measured):
    im=Image.new('RGB',(W,H),DARK)
    im.paste(Image.fromarray(frame),(0,100))
    d=ImageDraw.Draw(im)
    title(d,32,30,'S U P E R M I M I C     /     串 联 腿    '+('·    0'+str(idx+1) if idx<9 else '·    '+str(idx+1)),16,TEAL,True)
    title(d,32,70,spec['title'],31,INK,True)
    title(d,W-32,31,f"单策略    ·    {meta['actor']}    ·    场景 {row['id']:03d}    ·    种子 {meta['seed']}",16,MUTED,False,'rm')
    title(d,W-32,69,spec['description'],20,INK,False,'rm')
    # 数据只读 GPU 仿真结果，使用过去 100 ms 均值和当前帧几何。
    cur=record[max(0,sample-1)]
    start=max(0,sample-10)
    part=record[start:max(1,sample)]
    target=cmd[max(0,sample-1)]
    v=float(part[:,3].mean())
    yaw=float(part[:,11].mean())
    pitch=float(cur[4])
    h=cur[2]*100.
    if row['kind'] in ('double_jump','running_jump'):
        value=('轮底净空',f'{max(0.,float(measured[sample]))*100:04.1f}','cm')
    elif row['kind']=='spin_move':
        value=('水平速率',f'{part[:,12].mean():.2f}','m/s')
    elif row['track']:
        value=('前进距离',f'{cur[6]:.2f}','m')
    else:
        value=('目标高度',f'{target[2]*100:.1f}','cm')
    d.rectangle((0,668,W,H),fill=DARK)
    cells=[('前向速度',f'{v:+.2f}','m/s'),('自旋角速度',f'{yaw:+.2f}','rad/s'),
           ('机身高度',f'{h:.1f}','cm'),('俯仰角',f'{pitch:+.1f}','°'),value]
    for j,(name,n,unit) in enumerate(cells):
        x=34+j*230
        color=GOLD if j==4 else INK
        title(d,x,694,name,15,MUTED)
        title(d,x,731,n,31,color,True)
        dx=d.textlength(n,font=font(31,True))
        title(d,x+dx+10,736,unit,16,color)
        if j<4:d.line((x+197,691,x+197,747),fill='#263B4E')
    title(d,W-34,695,'原速   1×',16,TEAL,True,'rm')
    title(d,W-34,730,f'{sample/100:05.2f} s',26,INK,True,'rm')
    d.rectangle((32,763,W-32,767),fill='#2B4052')
    d.rectangle((32,763,32+(W-64)*elapsed/duration,767),fill=TEAL)
    title(d,32,787,'MuJoCo Warp GPU     /     17.1 kg 实测参数仿真     /     100 Hz 姿态记录',14,MUTED)
    title(d,W-32,787,f'片段时间   {elapsed:.2f}  /  {duration:.2f} s',14,MUTED,False,'rm')
    if not row['complete'] and sample>=round(row['end_s']*100):
        d.rectangle((28,125,505,170),fill='#892F25')
        title(d,43,147,f"失败帧    {row['end_s']:.2f} 秒    ·    "+{'ground':'非轮支撑或机身碰地','unloaded':'双轮失载','pose':'姿态越界','recovery_failure':'恢复阶段失效'}.get(row['reason'],'回合终止'),19,'#FFE8D5',True)
    if cur[14] or record[max(0,sample-40):sample,14].any():
        d.rectangle((W-318,124,W-26,167),fill='#97531B')
        title(d,W-172,145,'前向扰动    +0.50 m/s',19,'#FFF9E7',True,'mm')
    return im


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--xml',type=Path,required=True)
    p.add_argument('--shots',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    d=args.folder
    meta=json.loads((d/'result.json').read_text())
    checked=json.loads((d/'verified.json').read_text())
    assert sha(args.xml)==checked['xml_sha256'] and sha(d/'trace.npz')==meta['trace_sha256']==checked['trace_sha256']
    assert meta['sha256']==checked['sha256'] and meta['updates']==0 and meta['backend']=='mujoco_warp_gpu'
    shots=json.loads(args.shots.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    with np.load(d/'trace.npz') as f:
        poses=f['qpos'];trace=f['record'];commands=f['commands'];track=f['track']
    movie=args.output/'course.mp4'
    frames=0
    if not args.preview:
        writer=imageio.get_writer(movie,fps=25,codec='libx264',quality=8,macro_block_size=1,
                                  ffmpeg_params=['-threads','3','-pix_fmt','yuv420p','-movflags','+faststart'])
    try:
        for idx,spec in enumerate(shots):
            i=spec['id']
            row=checked['samples'][i]
            assert row['id']==i and row['track']==track[i]
            if not row['complete'] and not spec.get('failure'):
                raise ValueError(f'Incomplete sample {i}')
            start,end=spec['start'],spec['end']
            assert 0<=start<end<=len(trace) and (end-start)%4==0
            scene_w,scene_h=W,568
            model=scene(args.xml,track[i],scene_w,scene_h)
            state=mujoco.MjData(model)
            cam,opt=camera_setup()
            cam.azimuth=spec.get('azimuth',116.)
            cam.elevation=spec.get('elevation',-13.)
            cam.distance=spec.get('distance',1.5)*.85
            projected=None
            if 'jump' in row['kind']:
                from verify_course_trace import geometry
                fn=geometry(args.xml)
                projected=np.array([fn(q)[0] for q in poses[:,i]])
            with mujoco.Renderer(model,height=scene_h,width=scene_w) as renderer:
                frames_to_render=[spec['preview']] if args.preview else range(start,end,4)
                for k in frames_to_render:
                    at=min(k,round(row['end_s']*100))
                    q=poses[at,i]
                    state.qpos[:]=q
                    model.stat.center[:]=[q[0],q[1],.24]
                    model.light_pos[0,:]=[q[0]+.45,q[1]-.38,2.1]
                    mujoco.mj_forward(model,state)
                    if row['track']:
                        near=trace[max(0,at-14):at+14,i]
                        ground=float((near[:,8]-near[:,2]).mean())
                        if 1<=row['track']<=4:
                            ground=float(poses[0,i,2]-.34)*np.clip((3.5-q[0])/1.65,0,1)
                        cam.lookat[:]=[q[0]+.23,q[1],.26+ground]
                    else:
                        cam.lookat[:]=[q[0]+spec.get('lead',0.),q[1],.335 if 'jump' in row['kind'] else .237]
                    renderer.update_scene(state,camera=cam,scene_option=opt)
                    im=make_frame(renderer.render().copy(),meta,row,spec,idx,at,(k-start)/100,
                                  (end-start)/100,trace[:,i],commands[:,i],projected)
                    if args.preview or k==spec['preview']:
                        im.save(args.output/f'frame-{idx+1:02d}.png')
                    if not args.preview:
                        writer.append_data(np.asarray(im))
                        frames+=1
            print('shot',idx+1,'env',i,'frames',frames,flush=True)
    finally:
        if not args.preview:
            writer.close()
    if args.preview:
        return
    with imageio.get_reader(movie) as reader:
        assert reader.get_meta_data()['fps']==25.
        n=0
        for im in reader:
            assert im.shape==(H,W,3) and im.std()>6
            n+=1
    assert n==frames==sum((s['end']-s['start'])//4 for s in shots)
    receipt=dict(seed=meta['seed'],actor=meta['actor'],checkpoint_sha256=meta['sha256'],recording=meta['trace_sha256'],
        frames=n,fps=25,duration_s=n/25.,video_sha256=sha(movie),shots=shots,
        renderer_sha256=sha(__file__),physics='only forward kinematics of recorded 100 Hz poses')
    (args.output/'video.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
