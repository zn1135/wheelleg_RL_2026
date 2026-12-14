"""real2sim / video analysis. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def measure_video_leg_motion():
    """Track visible hip/wheel centers in the supplied clip; image-plane proxies only."""

    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image,ImageDraw
    from scipy.signal import correlate,find_peaks


    def match(gray,template,previous,radius=16):
        h=template.shape[0]//2;x,y=np.rint(previous).astype(int)
        left=x-h-radius;top=y-h-radius
        area=gray[top:y+h+radius+1,left:x+h+radius+1]
        zero=template-template.mean();ones=np.ones_like(template)
        sums=correlate(area,ones,mode='valid',method='fft')
        squares=correlate(area*area,ones,mode='valid',method='fft')
        denominator=np.sqrt(np.maximum(squares-sums*sums/template.size,1e-6)*(zero*zero).sum())
        score=correlate(area,zero,mode='valid',method='fft')/denominator
        yy,xx=np.unravel_index(np.argmax(score),score.shape)
        return np.array([left+xx+h,top+yy+h],float),float(score[yy,xx])


    def main():
        p=argparse.ArgumentParser(measure_video_leg_motion.__doc__);p.add_argument('--video',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
        p.add_argument('--geometry-json',type=Path,help='Manual window_s, reference_s, points and crop for another camera view')
        args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        reader=imageio.get_reader(args.video);meta=reader.get_meta_data();fps=meta['fps']
        geometry=json.loads(args.geometry_json.read_text()) if args.geometry_json else dict(
            window_s=[14.8,17.3],reference_s=15.5,points={'hip':[441,462,12],'wheel':[518,578,22]},crop=[320,320,720,660])
        start,end=[round(t*fps) for t in geometry['window_s']];reference=round(geometry['reference_s']*fps)
        frames={i:reader.get_data(i) for i in range(start,end+1)}
        gray={i:np.asarray(Image.fromarray(f).convert('L'),dtype=np.float32) for i,f in frames.items()}
        # 每段先人工选可见轴心/轮心；仅跟踪画面，不能当编码器角度。
        points=geometry['points']
        tracks={};scores={}
        for name,(x,y,h) in points.items():
            template=gray[reference][y-h:y+h+1,x-h:x+h+1]
            positions={reference:np.array([x,y],float)};quality={reference:1.}
            for sequence in (range(reference+1,end+1),range(reference-1,start-1,-1)):
                previous=np.array([x,y],float)
                for index in sequence:
                    previous,score=match(gray[index],template,previous);positions[index]=previous.copy();quality[index]=score
            tracks[name]=np.asarray([positions[i] for i in range(start,end+1)])
            scores[name]=np.asarray([quality[i] for i in range(start,end+1)])
        time=np.arange(start,end+1)/fps;vector=tracks['wheel']-tracks['hip']
        angle=np.rad2deg(np.arctan2(vector[:,0],vector[:,1]));distance=np.linalg.norm(vector,axis=1)
        peaks,_=find_peaks(angle,prominence=2.,distance=round(.3*fps))
        result=dict(video=str(args.video),video_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),fps=fps,window_s=geometry['window_s'],
            reference_frame_s=geometry['reference_s'],reference_points=points,apparent_hip_wheel_angle_range_deg=[float(angle.min()),float(angle.max())],
            apparent_angle_peak_to_peak_deg=float(np.ptp(angle)),hip_wheel_distance_px_range=[float(distance.min()),float(distance.max())],
            minimum_template_score={k:float(v.min()) for k,v in scores.items()},peak_times_s=time[peaks].tolist(),
            note='Image-plane hip-to-wheel proxy, not motor encoder or calibrated3D angle. Camera/body pitch and yaw can affect it; short window cannot prove steady frequency. Manual marker QA required.')
        extra={}
        if 'body_rear' in tracks and 'body_front' in tracks:
            body=tracks['body_front']-tracks['body_rear']
            body_angle=np.rad2deg(np.unwrap(np.arctan2(body[:,1],body[:,0])))
            # 用刚性机身两点另看姿态变化，避免把髋轮连线摆幅当成机身摆幅。
            extra=dict(body_image_angle_deg=body_angle,leg_relative_body_proxy_deg=angle+body_angle)
            result['body_image_angle_pp_deg']=float(np.ptp(body_angle))
            result['leg_relative_body_proxy_pp_deg']=float(np.ptp(angle+body_angle))
        (args.output/'measurement.json').write_text(json.dumps(result,indent=2)+'\n')
        values=np.column_stack((time,tracks['hip'],tracks['wheel'],angle,distance,scores['hip'],scores['wheel']))
        np.savetxt(args.output/'tracking.csv',values,delimiter=',',header='time,hip_x,hip_y,wheel_x,wheel_y,apparent_angle_deg,distance_px,hip_score,wheel_score',comments='')
        np.savez_compressed(args.output/'all-tracks.npz',time=time,**tracks,**extra)
        sheet=Image.new('RGB',(1200,600),'white');draw=ImageDraw.Draw(sheet)
        for j,index in enumerate(np.linspace(start,end,8).astype(int)):
            frame=Image.fromarray(frames[index]);d=ImageDraw.Draw(frame);k=index-start
            for name,color in [('hip','red'),('wheel','lime'),('body_rear','cyan'),('body_front','orange')]:
                if name not in tracks:continue
                x,y=tracks[name][k];d.ellipse((x-7,y-7,x+7,y+7),outline=color,width=3)
            frame=frame.crop(geometry['crop']);frame.thumbnail((300,270));x=j%4*300;y=j//4*300;sheet.paste(frame,(x,y));draw.text((x+5,y+275),f'{index/fps:.2f}s',fill='black')
        sheet.save(args.output/'tracking-qa.jpg')
        print(json.dumps(result,indent=2))

    main()


def prepare_leg_visual_comparison():
    """Prepare measured-pose reconstruction and same-request GPU baselines for visual comparison."""
    import shutil
    import xml.etree.ElementTree as ET

    import mujoco
    import numpy as np

    from scripts.agent.real2sim import replay_leg_test_gpu as replay


    from scripts.agent.shared.files import sha256 as sha

    parser = argparse.ArgumentParser(prepare_leg_visual_comparison.__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    source = Path('resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml'); source_hash = sha(source)
    root = ET.parse(source).getroot(); root.find('compiler').set('meshdir', str((source.parent/'../meshes').resolve()))
    base = root.find("worldbody/body[@name='base_link']"); base.remove(base.find('freejoint')); base.set('pos', '0 0 .8')
    option = root.find('option')
    if option is None: option = ET.SubElement(root, 'option')
    option.attrib.update(timestep='.001', integrator='implicitfast', solver='Newton', iterations='100', tolerance='1e-10', impratio='10', jacobian='dense')
    from wheel_response import prepare_wheel_response
    import mujoco_warp as mw
    import warp as wp
    wp.init(); sessions = []; total = 0
    references = [('original', '原始收腿 · 8秒', Path('artifacts/real2sim/h7-response-align-20261104-01/final-elastic-replay')),
                  ('wide', '大幅往返 · 35.92秒', Path('artifacts/real2sim/h7-joint-response-refit-20261104-01/input-wide'))]
    display = ET.parse(source).getroot(); display.find('compiler').set('meshdir', str((source.parent/'../meshes').resolve()))
    for body in display.findall('.//body'):
        for geom in list(body.findall('geom')):
            if geom.get('class') == 'collision': body.remove(geom)
    (args.output/'display-model.xml').write_text(ET.tostring(display, encoding='unicode'))
    for name, label, reference in references:
        directory = args.output/name; directory.mkdir(); report = json.loads((reference/'report.json').read_text())
        assert report['source_model_sha256'] == source_hash and report['dt_s'] == .001
        saved = np.load(reference/'replay.npz'); controls = saved['submitted_model_torque'][:, 0].astype(np.float32)
        steps = len(controls); indices = np.arange(0, steps+1, 10); times = saved['time_s'][indices]
        metadata = json.loads((Path(report['session'])/'meta.json').read_text()); config = Path(metadata['machine_config']['path'])
        assert sha(config) == report['config_sha256']; sign, zero = replay.mirror.load_mapping(config)
        template = ET.fromstring(ET.tostring(root, encoding='unicode'))
        reference_base = ET.parse(reference/'fixed-base-model.xml').getroot().find("worldbody/body[@name='base_link']")
        template.find("worldbody/body[@name='base_link']").set('quat', reference_base.get('quat', '1 0 0 0'))
        (directory/'measured-pose-template.xml').write_text(ET.tostring(template, encoding='unicode'))
        pose = replay.mirror.MirrorPose(directory/'measured-pose-template.xml', config)
        pose.data.qpos[:] = saved['qpos'][0, 0]
        absolute = times+report['window_start_board_s']; raw = saved['real_motor_state']
        measured = np.column_stack([np.interp(absolute, raw[:, 0], raw[:, i+1]) for i in range(4)])
        real_q = []; real_closure = []
        for angles in measured:
            angles = (angles-zero)*sign[:4]
            assert all(pose._solve_leg(side, angles[side*2:side*2+2]) for side in (0, 1)), 'Measured pose cannot close'
            real_q.append(pose.data.qpos.copy()); real_closure.append(max(pose.residual_m))
        real_q = np.asarray(real_q); assert max(real_closure) < 1e-6
        models = []; model_q = []; model_v = []; model_closure = []; spring_controls = []
        for stiffness in ('source', 'stiff'):
            tree = ET.fromstring(ET.tostring(template, encoding='unicode'))
            if stiffness == 'stiff':
                for eq in tree.find('equality'):
                    eq.set('solref', '.002 1'); eq.set('solimp', '.999 .9999 .001 .5 2')
            model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode')); prepare_wheel_response(model)
            model.geom_contype[:] = model.geom_conaffinity[:] = 0
            data = mujoco.MjData(model); data.qpos[:] = saved['qpos'][0, 0]; data.qvel[:] = saved['qvel'][0, 0]
            motor_ids = [model.actuator(n+'_motor').id for n in replay.mirror.MOTORS]
            spring_ids = [model.actuator(s+'_gas_spring_motor').id for s in ('left', 'right')]
            sq = [model.joint(s+'_spring2_joint').qposadr[0] for s in ('left', 'right')]
            sv = [model.joint(s+'_spring2_joint').dofadr[0] for s in ('left', 'right')]
            model_path = directory/(stiffness+'-model.xml'); model_path.write_text(ET.tostring(tree, encoding='unicode'))
            count = len(indices); q = np.empty((count, 2, model.nq), dtype=np.float32); v = np.empty_like(q)
            spring_inputs = np.empty((count-1, 2, 2), dtype=np.float32)
            ctrl = np.zeros((2, model.nu), dtype=np.float32)
            with wp.ScopedDevice('cuda:0'):
                gm = mw.put_model(model); gd = mw.put_data(model, data, nworld=2, nconmax=128, njmax=256)
                with wp.ScopedCapture() as capture: mw.step(gm, gd)
                assert not np.any(gd.time.numpy()); qp = gd.qpos.numpy(); qv = gd.qvel.numpy(); q[0] = qp; v[0] = qv
                for k in range(steps):
                    ctrl[:, motor_ids] = controls[k]
                    ctrl[0, spring_ids] = replay.training_spring.gas_spring_force(qp[0, sq], qv[0, sv])
                    ctrl[1, spring_ids] = 0.
                    assert np.array_equal(ctrl[:, motor_ids], np.broadcast_to(controls[k], (2, 6)))
                    if k%10 == 0: spring_inputs[k//10] = ctrl[:, spring_ids]
                    gd.ctrl.assign(ctrl); wp.capture_launch(capture.graph); qp = gd.qpos.numpy(); qv = gd.qvel.numpy()
                    assert np.isfinite(qp).all() and np.isfinite(qv).all()
                    if (k+1)%10 == 0: q[(k+1)//10] = qp; v[(k+1)//10] = qv
                assert np.max(abs(gd.time.numpy()-steps*.001)) < .01
            closure = np.zeros((count, 2))
            for k, states in enumerate(q):
                for branch, state in enumerate(states):
                    data.qpos[:] = state; mujoco.mj_kinematics(model, data)
                    closure[k, branch] = max(np.linalg.norm(data.site(a).xpos-data.site(b).xpos)
                        for pairs in replay.mirror.PIN_PAIRS for a, b in pairs)
            model_q.append(q); model_v.append(v); model_closure.append(closure); spring_controls.append(spring_inputs)
            models.extend([f'{stiffness}_gas_on', f'{stiffness}_gas_off']); total += steps*2
            print(json.dumps(dict(completed=name+'/'+stiffness, environment_steps=steps*2)), flush=True)
        simulation = np.concatenate(model_q, axis=1); velocity = np.concatenate(model_v, axis=1)
        closure = np.concatenate(model_closure, axis=1); gas = np.concatenate(spring_controls, axis=1)
        display_model = mujoco.MjModel.from_xml_path(str(directory/'measured-pose-template.xml'))
        mq = [display_model.joint(n).qposadr[0] for n in replay.mirror.MOTORS[:4]]
        assert np.allclose(real_q[:, mq]*sign[:4]+zero, measured, atol=1e-9)
        error = np.degrees(simulation[:, :, mq]*sign[:4]+zero-measured[:, None, :])
        states = np.concatenate((real_q[:, None], simulation), axis=1)
        xpos = np.empty((len(times), 5, display_model.nbody, 3), dtype=np.float32)
        xmat = np.empty((len(times), 5, display_model.nbody, 3, 3), dtype=np.float32)
        data = mujoco.MjData(display_model)
        for i, row in enumerate(states):
            for branch, state in enumerate(row):
                data.qpos[:] = state; mujoco.mj_kinematics(display_model, data)
                xpos[i, branch] = data.xpos; xmat[i, branch] = data.xmat.reshape(-1, 3, 3)
        np.savez_compressed(directory/'comparison.npz', time_s=times, qpos=states, simulation_qvel=velocity,
            xpos=xpos, xmat=xmat, measured_firmware_angles_rad=measured, simulation_error_deg=error,
            submitted_model_torque_nm=controls, sampled_spring_controls_n=gas,
            model_closure_error_m=closure, real_reconstruction_closure_m=real_closure,
            motor_q_indices=mq, sign=sign, zero=zero)
        result = dict(name=name, label=label, reference=str(reference), session=report['session'],
            recording_sha256=report['stream_sha256'], source_model_sha256=source_hash, config_sha256=report['config_sha256'],
            mode='Recorded remote leg-length mode with gas springs installed; not the later described independent pure-torque test',
            models=models, models_have_no_fitted_motor_friction=True, simulation_uses_future_measured_positions=False,
            real_branch='Measured motor positions reconstructed by closed-chain kinematics; not physical simulation or camera footage',
            sample_dt_s=.01, physics_dt_s=.001, duration_s=float(times[-1]), new_gpu_environment_steps=steps*4,
            joint_rmse_deg=np.sqrt(np.mean(error**2, axis=0)).tolist(), max_loop_pin_error_m=closure.max(0).tolist(),
            source_reference_hashes={str(reference/f):sha(reference/f) for f in ['report.json', 'replay.npz', 'fixed-base-model.xml']},
            comparison_sha256=sha(directory/'comparison.npz'), real_motor_span_deg=np.degrees(np.ptp(measured, axis=0)).tolist(),
            gas_off_is_diagnostic_only=True, candidate_accepted=False)
        (directory/'report.json').write_text(json.dumps(result, indent=2)+'\n'); sessions.append(result)
    assert sha(source) == source_hash
    manifest = dict(scope='Read-only visual comparison of measured motor reconstruction and same-request GPU predictions',
        source_model_sha256=source_hash, display_model_sha256=sha(args.output/'display-model.xml'), sessions=sessions,
        new_gpu_environment_steps=total, physical_steps_in_real_reconstruction=0, hardware_access=False,
        policy_or_network_updates=0, source_model_modified=False, response_fit_accepted=False)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n'); shutil.copy2(__file__, args.output/'prepare_leg_visual_comparison.py')
    print(json.dumps(dict(prepared_sessions=len(sessions), gpu_environment_steps=total)), flush=True)


def render_body_leg_comparison():
    """Normal-speed real/before/candidate replay of independent zero-command windows."""

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts

    p=argparse.ArgumentParser(render_body_leg_comparison.__doc__);p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--candidates',nargs=2,required=True)
    p.add_argument('--height',type=int,choices=(22,26,30),default=26);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(args.recording/'fixtures/model.mjb'));disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth=480;model.vis.global_.offheight=400;data=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=1.25;camera.elevation=-20.;camera.azimuth=90.
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    protocol=json.loads((args.recording/'protocol.json').read_text());traces=[];sources=[]
    for name in args.candidates:
        sid=f'{name}_h{args.height}';path=args.recording/'traces'/f'{sid}.npz'
        with np.load(path) as tr:traces.append({k:tr[k].copy() for k in tr.files})
        sample=next(s for s in protocol['samples'] if s['id']==sid)
        assert sample['case']['duration']==30. and sample['case']['segments'][1]['command'][:2]==[0.,0.]
        sources.append(dict(sample_id=sid,candidate=sample['candidate'],trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    source=imageio.get_reader(args.video);source_fps=source.get_meta_data()['fps'];output=args.output/'real_before_candidate.mp4'
    with mujoco.Renderer(model,width=480,height=400) as renderer,imageio.get_writer(output,fps=30,codec='libx264',quality=8) as writer:
        for frame in range(240):
            canvas=Image.new('RGB',(1440,448),'#18212b');draw=ImageDraw.Draw(canvas)
            draw.text((12,12),'1x NORMAL | independent windows: real8-16s / simulation22-30s | real zero confirmed8-10,14-16s',font=font,fill='white')
            real_time=8.+frame/30;sim_time=22.+frame/30
            panel=Image.new('RGB',(480,400),'#18212b')
            real=Image.fromarray(source.get_data(round(real_time*source_fps))).crop((520,280,1020,640))
            real.thumbnail((480,330));panel.paste(real,((480-real.width)//2,70))
            text=ImageDraw.Draw(panel);text.text((10,6),f'REAL13679 P60/D2 | t={real_time:.2f}s',font=font,fill='white')
            text.text((10,32),'Height unknown; zero confirmed8-10/14-16s',font=font,fill='white');canvas.paste(panel,(0,48))
            for col,(name,trace) in enumerate(zip(args.candidates,traces),1):
                i=round(sim_time*100);data.qpos[:]=trace['qpos'][i];mujoco.mj_forward(model,data)
                camera.lookat[:]=data.qpos[:3];renderer.update_scene(data,camera=camera,scene_option=option)
                panel=Image.fromarray(renderer.render().copy());text=ImageDraw.Draw(panel);tick=round(sim_time*500)
                text.rectangle((0,0,480,72),fill='#18212b')
                text.text((10,5),('BEFORE: ' if col==1 else 'CANDIDATE: ')+name,font=font,fill='white')
                text.text((10,29),f'13679 P60/D2 | h={args.height/100:.2f} | t={sim_time:.2f}s',font=font,fill='white')
                text.text((10,51),f'cmd=0 | pitch={trace["roll_pitch_deg"][tick,1]:+.2f}deg',font=font,fill='white')
                canvas.paste(panel,(480*col,48))
            writer.append_data(np.asarray(canvas))
    source.close()
    output.with_suffix('.json').write_text(json.dumps(dict(fps=30,frames=240,duration_s=8.,playback_speed=1.,
        real_window_s=[8,16],real_confirmed_zero_intervals_s=[[8,10],[14,16]],sim_window_s=[22,30],same_event_time_synchronized=False,real_crop_px=[520,280,1020,640],
        real_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),columns=sources,physics_steps=0,policy_forwards=0,
        video_sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2)+'\n')


def render_shared_feedback():
    """Replay saved shared-noise and shared-delay experiments, with labeled slow motion."""
    from contextlib import ExitStack

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts

    p=argparse.ArgumentParser(render_shared_feedback.__doc__);p.add_argument('--noise-root',type=Path,required=True)
    p.add_argument('--delay14000',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    titlefont=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    for group in ('noise','delay'):
        sid='armature_x2_velnoise_0.2_h26' if group=='noise' else 'armature_x2_veldelay_6ms_h26'
        panels=[];sources=[]
        with ExitStack() as stack:
            for number,pd in (('11700','P30/D2'),('14000','P30/D10'),('13179','P60/D2')):
                folder=a.delay14000 if group=='delay' and number=='14000' else a.noise_root/('model'+number)
                path=folder/'traces'/(sid+'.npz')
                with np.load(path) as d:trace={k:d[k].copy() for k in d.files}
                model=mujoco.MjModel.from_binary_path(str(folder/'fixtures/model.mjb'));disable_model_sameframe_shortcuts(model)
                model.vis.global_.offwidth=480;model.vis.global_.offheight=400
                data=mujoco.MjData(model);renderer=stack.enter_context(mujoco.Renderer(model,width=480,height=400))
                cam=mujoco.MjvCamera();cam.distance=1.5;cam.elevation=-12.;cam.azimuth=90.
                opt=mujoco.MjvOption();opt.geomgroup[:]=[1,1,1,0,0,0]
                panels.append((number,pd,trace,model,data,renderer,cam,opt))
                sources.append(dict(model=number,pd=pd,trajectory=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            name='shared_noise_normal' if group=='noise' else 'shared_delay_normal'
            target=a.output/(name+'.mp4');fps=50 if group=='noise' else 100
            writer=stack.enter_context(imageio.get_writer(target,fps=fps,codec='libx264',quality=8))
            slow=None;slow_path=a.output/'shared_delay_5x_slow.mp4'
            if group=='delay':slow=stack.enter_context(imageio.get_writer(slow_path,fps=20,codec='libx264',quality=8))
            condition='PD velocity noise std 0.2 rad/s; no added PD velocity lag' if group=='noise' else 'PD velocity lag 6 ms; no added PD velocity noise'
            for i in range(0,1500,2 if group=='noise' else 1):
                canvas=Image.new('RGB',(1440,448),'#18212b');header=ImageDraw.Draw(canvas)
                header.text((12,11),f'1x NORMAL | {condition} | all: armature x2, h0.26m',font=titlefont,fill='white')
                for col,(number,pd,tr,model,data,renderer,cam,opt) in enumerate(panels):
                    data.qpos[:]=tr['qpos'][i];mujoco.mj_forward(model,data);cam.lookat[:]=data.qpos[:3]
                    renderer.update_scene(data,camera=cam,scene_option=opt)
                    panel=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(panel);tick=i*5
                    speed=np.linalg.norm(tr['linear_world'][tick,:2]);pitch=tr['roll_pitch_deg'][tick,1]
                    draw.rectangle((0,0,480,85),fill='#18212b')
                    draw.text((10,4),f'{number} / {pd}',font=titlefont,fill='white')
                    draw.text((10,32),f't={i*.01:.2f}s  command vx={1 if i<700 else 0}',font=font,fill='white')
                    draw.text((10,57),f'speed={speed:.3f}m/s  pitch={pitch:+.2f}deg',font=font,fill='white')
                    canvas.paste(panel,(col*480,48))
                writer.append_data(np.asarray(canvas))
                if slow is not None and i>=1000:
                    enlarged=canvas.copy();draw=ImageDraw.Draw(enlarged);draw.rectangle((0,0,1440,47),fill='#681e16')
                    draw.text((12,11),'0.2x SPEED / 5x SLOW | source time 10-15s | PD velocity lag 6ms, NO added noise | armature x2',font=titlefont,fill='white')
                    slow.append_data(np.asarray(enlarged))
        metadata=dict(fps=fps,duration_s=15,playback_speed=1,condition=condition,columns=sources,
            source_pose_hz=100,physics_steps=0,model_forwards=0,following_camera=True,video_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        target.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
        if group=='delay':slow_path.with_suffix('.json').write_text(json.dumps({**metadata,'fps':20,'duration_s':25,'playback_speed':.2,'source_window_s':[10,15],'video_sha256':hashlib.sha256(slow_path.read_bytes()).hexdigest()},indent=2)+'\n')


def render_video_leg_probe():
    """Normal-speed side-by-side rendering of savedGPU parameter candidates."""
    import re

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts

    p=argparse.ArgumentParser(render_video_leg_probe.__doc__);p.add_argument('--recording',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidates',nargs='+',help='Candidate names to compare; default retains historical inertia columns')
    p.add_argument('--heights',type=int,nargs='+',default=[22,26,30])
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(args.recording/'fixtures/model.mjb'));disable_model_sameframe_shortcuts(model)
    data=mujoco.MjData(model);model.vis.global_.offwidth=480;model.vis.global_.offheight=400
    camera=mujoco.MjvCamera();camera.distance=1.5;camera.elevation=-12.;camera.azimuth=90.
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    run=json.loads((args.recording/'probe-run.json').read_text())
    samples={s['id']:s for s in json.loads((args.recording/'protocol.json').read_text())['samples']}
    names=tuple(args.candidates or [c['name'] for c in run['parameter_candidates'] if c['name'] in ('baseline','armature_x2','armature_x4')])
    model_name=Path(run['checkpoint']).stem
    number=re.search(r'model(\d+)',model_name)
    label=(number.group(1) if number else model_name)+f' P{run["leg_p"]:g}/D{run["leg_d"]:g} wheelP{run.get("wheel_p",.1):g}'
    with mujoco.Renderer(model,width=480,height=400) as renderer:
        for h in args.heights:
            traces=[]
            for name in names:
                with np.load(args.recording/'traces'/f'{name}_h{h}.npz') as d:traces.append({k:d[k].copy() for k in d.files})
            target=args.output/f'armature_comparison_h{h}.mp4'
            with imageio.get_writer(target,fps=50,codec='libx264',quality=8) as writer:
                for i in range(0,len(traces[0]['qpos'])-1,2):
                    canvas=Image.new('RGB',(480*len(names),400))
                    for col,(name,tr) in enumerate(zip(names,traces)):
                        data.qpos[:]=tr['qpos'][i];mujoco.mj_forward(model,data)
                        camera.lookat[:]=data.qpos[:3];renderer.update_scene(data,camera=camera,scene_option=option)
                        panel=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(panel);tick=i*5
                        speed=np.linalg.norm(tr['linear_world'][tick,:2]);pitch=tr['roll_pitch_deg'][tick,1]
                        draw.rectangle((0,0,480,66),fill='#18212b')
                        draw.text((8,5),f'{label} | {name} | h={h/100:.2f}m',fill='white')
                        case=samples[f'{name}_h{h}']['case'];command=case['segments'][0]['command']
                        for segment in case['segments']:
                            if i*.01>=segment['start']:command=segment['command']
                        draw.text((8,24),f't={i*.01:.2f}s cmd vx={command[0]:g} | v={speed:.3f}m/s',fill='white')
                        draw.text((8,43),f'pitch={pitch:+.2f}deg | normal speed / following camera',fill='white')
                        canvas.paste(panel,(col*480,0))
                    writer.append_data(np.asarray(canvas))
            target.with_suffix('.json').write_text(json.dumps(dict(fps=50,duration_s=float(traces[0]['qpos_time'][-1]),columns=names,height_m=h/100,
                video_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),physics_steps=0,model_forwards=0),indent=2)+'\n')


def report_body_leg_reproduction():
    """Separate saved body pitch and body-relative leg swing; no physics or policy inference."""

    import mujoco
    import numpy as np
    from scripts.agent.real2sim.report_video_leg_reproduction import shape

    p=argparse.ArgumentParser(report_body_leg_reproduction.__doc__);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--recordings',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);video=[];rows=[];checks=[]
    for window in ('8-10','14-16'):
        folder=args.experiment/f'video-{window}';metadata=json.loads((folder/'measurement.json').read_text())
        with np.load(folder/'all-tracks.npz') as tr:
            t=tr['time'];body=tr['body_image_angle_deg'];leg=tr['leg_relative_body_proxy_deg']
            video.append(dict(window_s=metadata['window_s'],body_image=shape(t,body),leg_relative_body_proxy=shape(t,leg),
                body_angle_tracking_quality={k:metadata['minimum_template_score'][k] for k in ('body_rear','body_front')}))
    for folder in args.recordings:
        protocol=json.loads((folder/'protocol.json').read_text());execution=json.loads((folder/'execution.json').read_text())
        assert execution['complete_traces']==execution['planned']
        model=mujoco.MjModel.from_binary_path(str(folder/'fixtures/model.mjb'));data=mujoco.MjData(model)
        base=model.body('robot/base_link').id;wheel=model.body('robot/rfwheel').id;hip=model.joint('robot/rf0').id
        mapping=json.loads((folder/'fixtures/mapping.json').read_text());qi=np.array(mapping['motor_q'])[[0,1,3,4]]
        initial_error=0.
        references={}
        for sample in protocol['samples']:
            sid=sample['id'];c=sample['candidate'];height=sample['case']['segments'][0]['command'][2];end=sample['case']['duration']
            with np.load(folder/'fixtures'/f'{sid}_initial.npz') as initial:
                if height not in references:references[height]={k:initial[k].copy() for k in ('qpos','qvel','nominal')}
                for k in references[height]:initial_error=max(initial_error,float(abs(initial[k]-references[height][k]).max()))
                assert initial_error<=1e-7 and not np.any(initial['episode_wrench_body'])
                assert int(initial['action_delay_steps'])*2==c.get('action_delay_ms',10)
                assert int(initial['sensor_delay_steps'])*2==c.get('sensor_delay_ms',4)
                legs=np.array(mapping['motor_v'])[[0,1,3,4]]
                assert np.allclose(initial['dof_armature'][legs],.015795*c['armature_scale'],rtol=1e-6,atol=0)
                strength=np.ones(6);strength[[2,5]]=c.get('wheel_strength_scale',1.)
                assert np.allclose(initial['strength'],strength,rtol=1e-6,atol=0)
                assert np.array_equal(initial['kp'],np.ones(6)) and np.array_equal(initial['kd'],np.ones(6))
                assert np.allclose(initial['body_inertia'][base],model.body_inertia[base]*c.get('base_inertia_scale',1.),rtol=1e-6,atol=1e-8)
                assert np.allclose(initial['body_ipos'][base],model.body_ipos[base]+np.array(c.get('base_com_offset_m',[0,0,0])),rtol=1e-6,atol=1e-8)
            with np.load(folder/'traces'/f'{sid}.npz') as tr:
                assert len(tr['qpos'])==round(end*100)+1 and np.isfinite(tr['qpos']).all()
                assert np.isfinite(tr['roll_pitch_deg']).all() and np.isfinite(tr['linear_world']).all()
                for stop in sorted(set((15.,end))):
                    mask=(tr['qpos_time']>=stop-5)&(tr['qpos_time']<stop);t=tr['qpos_time'][mask];q=tr['qpos'][mask]
                    ticks=np.rint(t/.002).astype(int);body=tr['roll_pitch_deg'][ticks,1]
                    relative=[];world=[]
                    for state in q:
                        data.qpos[:]=state;mujoco.mj_kinematics(model,data)
                        v=data.xpos[wheel]-data.xanchor[hip];vb=data.xmat[base].reshape(3,3).T@v
                        relative.append(np.rad2deg(np.arctan2(vb[0],-vb[2])))
                        w,x,y,z=state[3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                        world.append(np.rad2deg(np.arctan2(v[0]*np.cos(yaw)+v[1]*np.sin(yaw),-v[2])))
                    joints=np.rad2deg(q[:,qi]);mm=(tr['time']>=stop-5)&(tr['time']<stop)
                    rows.append(dict(recording=str(folder),sample_id=sid,candidate=c,height_m=height,window_s=[stop-5,stop],
                        body_pitch=shape(t,body),body_relative_leg=shape(t,np.asarray(relative)),world_leg=shape(t,np.asarray(world)),
                        body_pitch_first2s_pp_deg=float(np.ptp(body[:200])),body_pitch_last2s_pp_deg=float(np.ptp(body[-200:])),
                        joint_max_pp_deg=float(np.ptp(joints,axis=0).max()),last_second_joint_max_pp_deg=float(np.ptp(joints[-100:],axis=0).max()),
                        body_height_pp_m=float(np.ptp(tr['position'][mm,2])),speed_peak_m_s=float(np.linalg.norm(tr['linear_world'][mm,:2],axis=1).max()),
                        any_tilt_over60=bool((abs(tr['roll_pitch_deg'])>60).any()),
                        trace_sha256=hashlib.sha256((folder/'traces'/f'{sid}.npz').read_bytes()).hexdigest()))
        checks.append(dict(recording=str(folder),complete_finite_traces=execution['complete_traces'],initial_qpos_qvel_nominal_max_difference=initial_error,
            armature_delay_strength_pd_and_body_fixture_checks=True,wall_s=execution['wall_s']))
    result=dict(video=video,rows=rows,checks=checks,physics_steps=0,policy_updates=0,
        limitations='Body image line and body-relative image proxy are uncalibrated2D; GPU body pitch and body-frame hip-wheel angle are3D quantities. Unknown real command height, camera projection and pre-video input history prevent parameter identification.')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(video=video,checks=checks),indent=2))


def view_leg_visual_comparison():
    """Side-by-side playback of measured-angle reconstruction and saved MuJoCo Warp baselines."""
    import time

    import mujoco
    import numpy as np
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene


    MODES = {'共享模型 · 弹簧开 · 原始闭链': 1, '诊断 · 弹簧关 · 原始闭链': 2,
             '诊断 · 弹簧开 · 收紧闭链': 3, '诊断 · 弹簧关 · 收紧闭链': 4}

    parser = argparse.ArgumentParser(view_leg_visual_comparison.__doc__); parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--loop-diagnostic', type=Path, nargs='*', default=[])
    parser.add_argument('--response-fit', type=Path)
    parser.add_argument('--port', type=int, default=8778); args = parser.parse_args()
    manifest = json.loads((args.recording/'manifest.json').read_text()); traces = {}; reports = {}
    for item in manifest['sessions']:
        with np.load(args.recording/item['name']/'comparison.npz') as data:
            traces[item['label']] = {k: data[k].copy() for k in data.files if k != 'simulation_qvel'}
        reports[item['label']] = item
    model = mujoco.MjModel.from_xml_path(str(args.recording/'display-model.xml'))
    fixed = mujoco.MjModel.from_xml_path(str(args.recording/'original/measured-pose-template.xml'))
    if args.loop_diagnostic:
        modes = {'闭链修复诊断 · 弹簧开': 5, '闭链修复诊断 · 弹簧关': 6}
        modes.update(MODES)
        for label, trace in traces.items():
            session = reports[label]['name']
            paths = [p/session/'limits_fine-replay.npz' for p in args.loop_diagnostic]
            path, = [p for p in paths if p.exists()]
            with np.load(path) as data:
                q = data['qpos'][::10].copy(); gaps = data['max_pin_gap_m'][::10].copy()
                assert np.allclose(data['time_s'][::10], trace['time_s'])
                assert np.array_equal(data['submitted_model_torque_nm'], trace['submitted_model_torque_nm'])
            xpos = np.empty((len(q), 2, fixed.nbody, 3), dtype=np.float32)
            xmat = np.empty((len(q), 2, fixed.nbody, 3, 3), dtype=np.float32)
            data = mujoco.MjData(fixed)
            for i, row in enumerate(q):
                for j, state in enumerate(row):
                    data.qpos[:] = state; mujoco.mj_kinematics(fixed, data)
                    xpos[i, j] = data.xpos; xmat[i, j] = data.xmat.reshape(-1, 3, 3)
            for key, value in [('qpos', q), ('xpos', xpos), ('xmat', xmat)]:
                trace[key] = np.concatenate((trace[key], value), axis=1)
            trace['model_closure_error_m'] = np.concatenate((trace['model_closure_error_m'], gaps), axis=1)
    else: modes = MODES
    if args.response_fit:
        assert not (args.response_fit/'invalidated.json').exists(), 'This fit was invalidated; select a corrected experiment'
        fit_report=json.loads((args.response_fit/'report.json').read_text())
        length_fit = 'length_results' in fit_report
        pose_fit = 'pose_results' in fit_report
        prefix='腿长与倾角候选' if pose_fit else ('腿长优先候选' if length_fit else ('当前最优候选' if fit_report.get('solver_profile')=='ordered' else '未通过重拟合'))
        fit_offset = next(iter(traces.values()))['qpos'].shape[1]
        modes = {prefix+' · 同实录力矩': fit_offset, prefix+' · 同目标反馈': fit_offset+1, **modes}
        for label, trace in traces.items():
            directory = args.response_fit/('final-'+reports[label]['name'])
            trace['fit_metrics'] = json.loads((directory/'report.json').read_text())['results'][0]
            if length_fit:
                trace['length_metrics'] = fit_report['length_results'][reports[label]['name']]
                with np.load(directory/'leg-length.npz') as data:
                    assert np.allclose(data['time_s'][::10], trace['time_s'])
                    trace['measured_length_m'] = data['measured_length_m'][::10].copy()
                    trace['simulated_length_m'] = data['simulated_length_m'][::10].copy()
                    if pose_fit:
                        trace['measured_tilt_rad'] = data['measured_tilt_rad'][::10].copy()
                        trace['simulated_tilt_rad'] = data['simulated_tilt_rad'][::10].copy()
            candidate = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
            motor_ids = [candidate.joint(n).dofadr[0] for n in ('lf0', 'lf00', 'rf0', 'rf00')]
            assert np.array_equal(candidate.dof_armature[motor_ids], np.full(4, .015795)), 'Legacy motor inertia in fit'
            with np.load(directory/'trials.npz') as data:
                q = data['qpos'][::10].copy()
                assert np.allclose(data['time_s'][::10], trace['time_s'])
            xpos = np.empty((len(q), 2, fixed.nbody, 3), dtype=np.float32)
            xmat = np.empty((len(q), 2, fixed.nbody, 3, 3), dtype=np.float32)
            gaps = np.zeros((len(q), 2)); data = mujoco.MjData(fixed)
            pairs = [('left_rear_pin1', 'left_front_pin1'), ('left_rear_pin2', 'left_front_pin2'),
                     ('right_rear_pin1', 'right_front_pin1'), ('right_rear_pin2', 'right_front_pin2')]
            for i, row in enumerate(q):
                for j, state in enumerate(row):
                    data.qpos[:] = state; mujoco.mj_kinematics(fixed, data)
                    xpos[i, j] = data.xpos; xmat[i, j] = data.xmat.reshape(-1, 3, 3)
                    gaps[i, j] = max(np.linalg.norm(data.site(a).xpos-data.site(b).xpos) for a, b in pairs)
            for key, value in [('qpos', q), ('xpos', xpos), ('xmat', xmat)]:
                trace[key] = np.concatenate((trace[key], value), axis=1)
            trace['model_closure_error_m'] = np.concatenate((trace['model_closure_error_m'], gaps), axis=1)
    for i in range(model.ngeom):
        body = model.body(model.geom_bodyid[i]).name; model.geom_matid[i] = -1
        if body == 'base_link': model.geom_rgba[i] = [.45, .50, .58, .24]
        elif body in ('lf0', 'rf0'): model.geom_rgba[i] = [1., .55, .12, 1.]
        elif body in ('lf00', 'rf00'): model.geom_rgba[i] = [.12, .55, 1., 1.]
        elif 'spring1' in body: model.geom_rgba[i] = [.75, .15, .18, 1.]
        else: model.geom_rgba[i] = [.62, .67, .73, 1.]
    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='实录与 MuJoCo 同输入对照')
    server.gui.configure_theme(dark_mode=True)
    scene = MjlabViserScene(server, model, 2); scene.camera_tracking_enabled = False
    scene.create_scene_gui(camera_distance=2.5, camera_azimuth=270., camera_elevation=12., show_debug_viz_control=False)
    server.scene.add_grid('/floor', width=6., height=6., cell_size=.1, section_size=1., plane='xy')
    with server.gui.add_folder('同步对照', expand_by_default=True):
        server.gui.add_markdown('**左：USB实录角度重建　｜　右：MuJoCo响应回放**')
        selector = server.gui.add_dropdown('实录片段', options=list(traces), initial_value=next(iter(traces)))
        mode = server.gui.add_dropdown('仿真对照', options=list(modes), initial_value=next(iter(modes)))
        playing = server.gui.add_checkbox('播放', initial_value=False)
        speed = server.gui.add_dropdown('速度', options=['0.25×', '0.5×', '1×', '2×'], initial_value='1×')
        slider = server.gui.add_slider('时间 / 秒', min=0., max=35.92, step=.01, initial_value=0.)
        restart = server.gui.add_button('回到起点')
        difference = server.gui.add_button('定位差异明显时刻')
        view = server.gui.add_dropdown('镜头', options=['机器人自身左侧', '机器人自身右侧', '斜侧观察'], initial_value='机器人自身左侧')
        status = server.gui.add_markdown('')
        table = server.gui.add_markdown('')
        server.gui.add_markdown('**左侧是角度数据重建，不是真机摄像视频。**\n\n现有实录为装有气弹簧的遥控腿长模式；不是后来描述的独立纯力矩测试。弹簧关闭项只用于诊断。\n\n橙色：长支路输入 lf0/rf0；蓝色：短摇臂输入 lf00/rf00。\n\n拖动可旋转，滚轮可缩放。不连接USB、不驱动电机；页面不做物理积分或策略推理。')
        if args.loop_diagnostic:
            server.gui.add_markdown('闭链修复项只收紧连接和限位约束，并以0.2ms子步积分；限位范围、弹簧、质量、摩擦和力矩输入保持。该项用于检查机构翻转，**响应仍未拟合通过**。')
        if args.response_fit:
            server.gui.add_markdown('重拟合候选使用同一组弹簧/关节阻力参数，固定闭链修正、质量和电机映射；原始收腿与往返联合选优，慢速/快速另作回归检查。**候选没有写回共享训练模型。**')
            if pose_fit:
                server.gui.add_markdown('**本轮同时拟合腿长与腿倾角，以轮轴位置误差选优。** 倾角相对机身竖直方向，非机身俯仰；同目标反馈另行检查。')
            elif length_fit:
                server.gui.add_markdown('**本轮按同实录力矩下的左右腿长误差选优。** 同目标反馈和四关节角度分别展示，腿长接近不代表关节姿态或动力学已经标定。')
            proof=args.response_fit/'replica-proof.json'
            if proof.exists():
                copy_error=float(np.max(json.loads(proof.read_text())['max_motor_difference_deg']))
                server.gui.add_markdown(f'**约束排序后，同输入24份复制的已存轨迹最大角差：{copy_error:.6g}°。** 当前为候选池综合角度误差最小的一组，实机响应仍有残差。')
            repeatability = args.response_fit/'repeatability/report.json'
            if repeatability.exists() and not json.loads(repeatability.read_text())['reproducible']:
                server.gui.add_markdown('**该候选重复性未通过：同批相同输入/初态的左后关节最大轨迹差约28.18°。当前页面仅展示未通过的拟合结果。**')
    position = 0.; selected = None; last_slider = 0.; last = time.monotonic(); last_status = 0.; selected_view = None

    def set_camera(client):
        width, height = (client.camera.image_width, client.camera.image_height) if client.camera.update_timestamp else (1240, 750)
        pixels_per_meter_at_unit_distance = height/(2*np.tan(np.pi/6))
        distance = max(2.1, 1.55*pixels_per_meter_at_unit_distance/max(220, width-340))
        shift = 170*distance/pixels_per_meter_at_unit_distance
        if view.value != '机器人自身右侧': shift = -shift
        camera = {'机器人自身左侧': (shift, distance, 1.05), '机器人自身右侧': (shift, -distance, 1.05), '斜侧观察': (shift+distance*.6, distance, 1.35)}[view.value]
        client.camera.position = camera; client.camera.look_at = (shift, 0., .66); client.camera.up_direction = (0., 0., 1.)

    @server.on_client_connect
    def connect(client):
        set_camera(client); previous_size = [None]
        @client.camera.on_update
        def resize(camera):
            size = (camera.image_width, camera.image_height)
            if size != previous_size[0]: previous_size[0] = size; set_camera(client)

    @restart.on_click
    def reset(_): slider.value = 0.

    @difference.on_click
    def jump(_):
        playing.value = False; slider.value = 3.2 if '8秒' in selector.value else 23.5

    view_indices = [model.joint(fixed.joint(j).name).qposadr[0] for j in range(fixed.njnt)]
    try:
        print(json.dumps(dict(url=f'http://127.0.0.1:{server.get_port()}/', source='saved MuJoCo GPU and measured pose records', physics_steps=0, hardware_access=False), ensure_ascii=False), flush=True)
        while True:
            now = time.monotonic(); elapsed = min(now-last, .1); last = now
            if selector.value != selected:
                selected = selector.value; position = 0.; slider.value = 0.; last_slider = 0.
            trace = traces[selected]; duration = float(trace['time_s'][-1]); slider.max = duration
            if slider.value != last_slider: position = min(slider.value, duration)
            elif playing.value and server.get_clients(): position = (position+elapsed*float(speed.value[:-1])) % duration
            index = min(round(position/.01), len(trace['time_s'])-1); branch = modes[mode.value]
            xpos = trace['xpos'][index, [0, branch]].copy(); xmat = trace['xmat'][index, [0, branch]].copy()
            # 相机从+Y看时画面横向与世界X相反，保持实录始终在画面左边。
            offset = -.48 if view.value == '机器人自身右侧' else .48
            xpos[0, :, 0] += offset; xpos[1, :, 0] -= offset
            q = np.tile(model.qpos0, (2, 1)); q[:, view_indices] = trace['qpos'][index, [0, branch]]
            q[:, :3] = xpos[:, 1]; quat = np.empty(4)
            for env in (0, 1):
                mujoco.mju_mat2Quat(quat, xmat[env, 1].ravel()); q[env, 3:7] = quat
            scene.update_from_arrays(xpos, xmat, qpos=q, qvel=np.zeros((2, model.nv)), ctrl=np.zeros((2, model.nu)))
            if view.value != selected_view:
                selected_view = view.value
                for client in server.get_clients().values(): set_camera(client)
            if now-last_status >= .1:
                slider.value = round(index*.01, 2); last_slider = slider.value; last_status = now
                sign = trace['sign'][:4]; zero = trace['zero']; mq = trace['motor_q_indices']
                measured = np.degrees(trace['measured_firmware_angles_rad'][index]-trace['measured_firmware_angles_rad'][0])
                simulated = np.degrees((trace['qpos'][index, branch, mq]-trace['qpos'][0, branch, mq])*sign)
                torque_index = min(index*10, len(trace['submitted_model_torque_nm'])-1)
                torque = trace['submitted_model_torque_nm'][torque_index, :4]*sign
                gap = float(trace['model_closure_error_m'][index, branch-1]*1000)
                status.content = f'**{index*.01:.2f} / {duration:.2f} 秒**　｜　{mode.value}\n\n仿真连接点间隙：**{gap:.3f} mm**' + ('　⚠ 已超过0.1mm' if gap>.1 else '')
                if args.response_fit and branch >= fit_offset:
                    key = 'recorded_torque' if branch == fit_offset else 'recorded_target'
                    if 'measured_tilt_rad' not in trace:
                        values = trace['fit_metrics'][key]['rmse_deg']
                        status.content += '\n\n本段四轴角度RMSE：'+ ' / '.join(f'{value:.2f}°' for value in values)
                    if 'length_metrics' in trace:
                        values = trace['length_metrics'][key]['rmse_mm']
                        status.content += '\n\n左右腿长RMSE：'+' / '.join(f'{value:.2f} mm' for value in values)
                        if 'measured_tilt_rad' in trace:
                            values = trace['length_metrics'][key]['tilt_rmse_deg']
                            status.content += '\n\n左右腿倾角RMSE：'+' / '.join(f'{value:.2f}°' for value in values)
                lines = ['关节角变化（相对录制起点）：', '', '| 电机 | 实录 | 仿真 | 记录请求力矩 |', '|---|---:|---:|---:|']
                for i, label in enumerate(['lf0 左长支路', 'lf00 左短摇臂', 'rf0 右长支路', 'rf00 右短摇臂']):
                    lines.append(f'| {label} | {measured[i]:+.1f}° | {simulated[i]:+.1f}° | {torque[i]:+.2f} Nm |')
                if args.response_fit and branch >= fit_offset and 'length_metrics' in trace:
                    real_length = trace['measured_length_m'][index]*1000
                    sim_length = trace['simulated_length_m'][index, branch-fit_offset]*1000
                    lines.extend(['', '| 腿长 | 实录 | 仿真 |', '|---|---:|---:|'])
                    for side, label in enumerate(['机器人左腿', '机器人右腿']):
                        lines.append(f'| {label} | {real_length[side]:.1f} mm | {sim_length[side]:.1f} mm |')
                    if 'measured_tilt_rad' in trace:
                        lines = ['| 状态 | 实录 | 仿真 |', '|---|---:|---:|']
                        rt = np.degrees(trace['measured_tilt_rad'][index])
                        st = np.degrees(trace['simulated_tilt_rad'][index, branch-fit_offset])
                        for side, label in enumerate(['左腿', '右腿']):
                            lines.extend([f'| {label}长度 | {real_length[side]:.1f} mm | {sim_length[side]:.1f} mm |',
                                          f'| {label}倾角 | {rt[side]:+.1f}° | {st[side]:+.1f}° |'])
                table.content = '\n'.join(lines)
            time.sleep(.025)
    except KeyboardInterrupt: pass
    finally: server.stop()
