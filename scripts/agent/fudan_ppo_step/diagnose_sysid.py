"""Read a frozen millisecond trace and render slow motion. No physics step or policy inference."""
import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def decode(folder, name):
    handoff = (folder/'detail.json').exists() and (folder/'protocol.json').exists()
    spec = json.loads(((folder if handoff else folder.parent)/'detail.json').read_text())
    protocol = json.loads((folder/('protocol.json' if handoff else 'step-protocol.json')).read_text())
    summary = json.loads((folder/'metrics.json').read_text())
    assert protocol['optimizer_updates']==0 and protocol['backend']=='mujoco_warp_gpu'
    if handoff:
        assert protocol['step']==summary['policy'] and protocol['walk']==summary['walk']
    else:
        assert protocol['checkpoint_sha256']==summary['policy']['sha256']
    case = next(r for r in summary['rows'] if r['id']==name)
    path = folder/'traces'/f'{name}.npz'
    assert digest(path)==(summary if handoff else protocol)['trace_sha256'][name]
    with np.load(path) as t:
        n = int(t['valid'].sum())
        trace = {k:t[k][:n] for k in ('milliseconds','force','load','side','wheel_loaded')}
        origin = t['origin']
    raw = trace['milliseconds'].reshape(n*10,-1)
    assert np.isfinite(raw).all()
    q,v,w,request,ctrl,springs,wheel_force = np.split(raw,np.cumsum([spec['nq'],spec['nv'],6,6,6,2]),axis=1)
    rotation = Rotation.from_quat(q[:,3:7],scalar_first=True)
    roll,pitch,yaw = rotation.as_euler('xyz',degrees=True).T
    x = w[:,[0,3]]-origin[0]-1.2
    z = w[:,[2,5]]
    vx = rotation.inv().apply(v[:,:3])[:,0]
    data = dict(qpos=q,qvel=v,wheel_x=x,wheel_z=z,roll=roll,pitch=pitch,yaw=yaw,vx=vx,load=trace['load'].reshape(-1,2),
        nonwheel=trace['force'].reshape(-1,2),wheel_force=wheel_force,side=trace['side'].ravel(),
        support=trace['wheel_loaded'].reshape(-1,2),request=request,ctrl=ctrl,springs=springs,
        saturation=np.abs(request)>=np.array(spec['effort_limits'])-1e-4)
    return data,origin,case,summary['policy']


def event(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]+1) if len(hits) else None


def interval(data, start, end):
    if end<=start:
        return None
    d = {k:v[start:end] for k,v in data.items()}
    def bounds(x):
        return [float(x.min()),float(x.max())]
    return dict(span_ms=[start,end],vx_mean=float(d['vx'].mean()),vx_range=bounds(d['vx']),
        pitch_deg=bounds(d['pitch']),roll_deg=bounds(d['roll']),root_z=bounds(d['qpos'][:,2]),
        wheel_max_z=d['wheel_z'].max(0).tolist(),wheel_max_edge_x=d['wheel_x'].max(0).tolist(),
        wheel_load_peak_n=d['load'].max(0).tolist(),wheel_load_mean_n=d['load'].mean(0).tolist(),
        wheel_peak_contact_n=d['wheel_force'].max(0).tolist(),base_leg_peak_n=d['nonwheel'].max(0).tolist(),
        base_leg_contact_ms=(d['nonwheel']>1.).sum(0).tolist(),side_ms=int(d['side'].sum()),
        unsupported_ms=(~d['support']).sum(0).tolist(),requested_peak_nm=np.abs(d['request']).max(0).tolist(),
        saturation_ms=d['saturation'].sum(0).tolist(),actual_motor_peak_nm=np.abs(d['ctrl']).max(0).tolist(),
        spring_limit_ms=(d['springs']>=249.999).sum(0).tolist())


def diagnose(data,case,policy):
    touch = event((data['wheel_x'].max(1)>-.09) & data['side'])
    body = event(data['nonwheel'][:,0]>1.)
    leg = event(data['nonwheel'][:,1]>1.)
    near = event(data['wheel_x'].max(1)>=-.065)
    contact = min([t for t in (touch,body,leg) if t is not None],default=near)
    n = len(data['vx'])
    windows = dict(all=interval(data,0,n),last_2s=interval(data,max(0,n-2000),n))
    if contact is not None:
        for name,a,b in (('before',-100,0),('impact',0,100),('response',100,500),('recovery',500,1500)):
            windows[name] = interval(data,max(0,contact-1+a),min(n,contact-1+b))
    return dict(case=case,policy=policy,ms=n,first_side_ms=touch,first_body_ms=body,first_leg_ms=leg,
                near_ms=near,impact_ms=contact,windows=windows)


def render(folder, name, data, origin, result, output, rate):
    root = folder if 'switch' in result['case'] else folder.parent
    model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    state = mujoco.MjData(model)
    width,height = 960,540
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.bvactive = False
    model.vis.map.znear = .0002
    model.light_diffuse[:] = .22
    model.light_specular[:] = .05
    model.vis.headlight.diffuse[:] = .5
    # 只改离线渲染副本。近侧护栏半透明，便于核看轮心与沿口的相对位置。
    for gid in range(model.ngeom):
        g = model.geom(gid)
        body = model.body(g.bodyid[0]).name
        if body=='terrain':
            g.rgba[:] = (.24,.31,.38,1.) if g.pos[2]<0. else (.18,.49,.56,1.)
            if g.name.startswith('field_'):
                rot = Rotation.from_quat(g.quat,scalar_first=True).as_matrix()
                center = g.pos + rot @ model.geom_aabb[gid][:3]
                extent = abs(rot) @ model.geom_aabb[gid][3:]
                if center[1]+extent[1] < origin[1]-.49:
                    g.rgba[3] = 0.
            if abs(g.size[2]-.275)<1e-6:
                g.rgba[:] = (.4,.51,.65,.08 if g.pos[1]<origin[1] else .35)
        elif g.group[0]==2 and g.type[0]==mujoco.mjtGeom.mjGEOM_MESH:
            g.matid[0] = -1
            g.rgba[:3] = (.13,.14,.16) if 'wheel' in body else ((.85,.88,.9) if 'base' in body else (.96,.55,.09))
    camera = mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance = 85.,-10.,1.75
    fps = 25
    slow = rate==.25
    step = round(1000*rate/fps)
    case = result['case']
    focus = result['impact_ms'] or min(result['ms'],1250)
    start,end = (max(0,focus-850),min(result['ms'],focus+1650)) if slow else (0,result['ms'])
    if case['group']=='restart':
        focus = 2500
        if slow:
            start,end = 2300,min(result['ms'],5700)
    samples = list(range(start,end,step))
    path = output/f'{name}-{rate:g}x.mp4'
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',15)
    mode = 'GPU + UP ASSIST / diagnostic' if result['policy'].get('assisted') else 'GPU'
    title = f"{mode}  |  model {result['policy']['iteration']}  |  {name}  |  {case['speed']:.1f} m/s  |  mu {case['friction']:g}  |  yaw {case['angle_deg']:+g} deg"
    with mujoco.Renderer(model,height=height,width=width,max_geom=3000) as renderer, \
            imageio.get_writer(path,fps=fps,codec='libx264',quality=8,macro_block_size=None) as writer:
        for frame,i in enumerate(samples):
            state.qpos[:] = data['qpos'][i]
            mujoco.mj_fwdPosition(model,state)
            camera.lookat[:] = [state.qpos[0]+.15,state.qpos[1],.25]
            renderer.update_scene(state,camera=camera)
            image = Image.fromarray(renderer.render())
            pen = ImageDraw.Draw(image)
            pen.rectangle((0,0,width,57),fill='#122331')
            pen.text((12,8),title,font=font,fill='white')
            if 'switch' in case:
                switch = case['switch']
                walking = switch is not None and i>=switch*10
                phase = 'WALK 4400' if walking else 'STEP'
                if walking:
                    ramp = min(1.,(i//10-switch)/50.)
                    command_h = .35-.05*ramp**2*(3.-2.*ramp)
                else:
                    command_h = .35
                pen.text((735,32),f'{phase}  H {command_h:.3f} m',font=font,fill='#53eb9b' if walking else '#ffca60')
            pen.text((12,32),f"{rate:g}x   {(i+1)/1000:6.3f} s    vx {data['vx'][i]:+.2f} m/s    pitch {data['pitch'][i]:+6.2f} deg    z {state.qpos[2]:.3f} m",font=font,fill='#9ce2ff')
            pen.rectangle((0,height-35,width,height),fill='#122331')
            pen.text((12,height-27),f"Wheel load L/R {data['load'][i,0]:5.0f} / {data['load'][i,1]:5.0f} N    Body / leg {data['nonwheel'][i,0]:5.0f} / {data['nonwheel'][i,1]:5.0f} N    Peak input {np.abs(data['request'][i]).max():4.1f} Nm",font=font,fill='#ffd589')
            if frame==int(np.argmin(np.abs(np.asarray(samples)-focus-50))):
                image.save(output/f'{name}-{rate:g}x-impact.png')
            writer.append_data(np.asarray(image))
    reader = imageio.get_reader(path)
    count = sum(1 for _ in reader)
    reader.close()
    assert count==len(samples)
    return dict(path=path.name,sha256=digest(path),frames=count,fps=fps,rate=rate,recording_ms=[start,end])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--case',default='core_005')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--video',type=float,choices=(.25,1.),nargs='*',default=[.25])
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    summary = {}
    for item in sorted((args.recording/'traces').glob('*.npz')):
        data,origin,case,policy = decode(args.recording,item.stem)
        summary[item.stem] = diagnose(data,case,policy)
    (args.output/'impact.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    data,origin,case,policy = decode(args.recording,args.case)
    result = summary[args.case]
    videos = [render(args.recording,args.case,data,origin,result,args.output,rate) for rate in args.video]
    (args.output/'videos.json').write_text(json.dumps(videos,indent=2)+'\n')
    print(json.dumps(dict(impact_ms=result['impact_ms'],impact=result['windows'].get('impact'),videos=videos)))


if __name__=='__main__':
    main()
