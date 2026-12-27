"""复核 GPU 记录的真实碰撞网格净空，不重新积分。"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def geometry(xml):
    src=ET.parse(xml).getroot()
    src.find('compiler').set('meshdir',str(xml.parent.parent/'meshes'))
    model=mujoco.MjModel.from_xml_string(ET.tostring(src,encoding='unicode'))
    data=mujoco.MjData(model)
    hulls=[]
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        if model.geom_type[i]!=mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('Unexpected non-mesh collision geometry')
        body=model.geom_bodyid[i]
        mesh=model.geom_dataid[i]
        a=model.mesh_vertadr[mesh]
        points=model.mesh_vert[a:a+model.mesh_vertnum[mesh]].astype(float)
        rot=np.empty(9)
        mujoco.mju_quat2Mat(rot,model.geom_quat[i])
        hulls.append((body,model.body(body).name,points[ConvexHull(points).vertices]@rot.reshape(3,3).T+model.geom_pos[i]))
    wheel=[i for i,(_,name,_) in enumerate(hulls) if name.endswith('wheel')]
    base=[i for i,(_,name,_) in enumerate(hulls) if name=='base_link']
    other=[i for i in range(len(hulls)) if i not in wheel]
    assert len(wheel)==2 and len(base)==1 and model.nq==25
    def project(q):
        data.qpos[:]=q
        mujoco.mj_kinematics(model,data)
        low=np.array([data.xpos[b,2]+(vertices@data.xmat[b,6:9]).min() for b,_,vertices in hulls])
        return np.array([low[wheel].min(),low[base].min(),low[other].min()])
    return project


def verify(folder,xml,checkpoint):
    d=json.loads((folder/'result.json').read_text())
    assert d['backend']=='mujoco_warp_gpu' and d['updates']==0 and d['dt']==.01
    assert sha(folder/'trace.npz')==d['trace_sha256'] and d['sha256']==sha(checkpoint)
    assert d['assets']['mjcf_sha256']==sha(xml)
    project=geometry(xml)
    with np.load(folder/'trace.npz') as f:
        rows,q,measure,u,requests,track=[f[k] for k in ('record','qpos','substeps','actions','commands','track')]
    assert all(np.isfinite(x).all() for x in (rows,q,measure,u,requests,track))
    total=round(d['seconds']*100)
    assert q.shape==(total+1,d['n'],25) and measure.shape==(total*10,d['n'],12)
    assert (abs(u)<=np.array([6.,6.,15.,6.,6.,15.])+1.e-5).all()
    result=[]
    for sample in d['samples']:
        i=sample['id'];r=rows[:,i];m=measure[:,i]
        n=round(sample['end_s']*100)
        assert (r[:n,0]==1).all() and not r[n:,0].any()
        assert sample['complete']==bool(n==total and not r[n-1,19])
        assert not u[n:,i].any() and np.allclose(q[1:n+1,i,2],r[:n,8],atol=1.e-5)
        assert sample['track']==track[i]
        live=m[:n*10]
        contact_n=float(live[:,10].max())
        if sample['complete']:
            assert contact_n<=1. and not r[:,1].any()
        tail=m[-1000:]
        weight=tail[:,11]
        balanced=sample['complete'] and bool((tail[:,8:10].min(1)>=np.maximum(5.,.1*weight)).all()
            and (tail[:,8:10].sum(1)>=.8*weight).all() and (tail[:,8:10].sum(1)<=1.2*weight).all()
            and np.max(abs(tail[:,6:8]))<=35 and np.max(np.linalg.norm(tail[:,3:5],axis=1))<=.5
            and np.max(tail[:,10])<=1.)
        out=dict(**sample,final_balanced=balanced,max_body_contact_N=contact_n)
        if total==1600:
            # 给足高速减速与回稳时间，最后 2 s 对每个物理步评分。
            from scripts.agent.motion.assess import metrics_verdict
            assert not requests[1100:,i,:2].any()
            stop=m[-2000:]
            peak=float(np.linalg.norm(stop[:,:2],axis=1).max())
            parking=metrics_verdict(vx_mae=float(abs(stop[:,0]).mean()),yaw_mae=float(abs(stop[:,5]).mean()),
                horizontal_peak=peak,pitch_peak=float(abs(stop[:,7]).max()),complete=sample['complete'],parking=True)
            out.update(stop_peak_m_s=peak if sample['complete'] else None,parking=parking,
                       stopped_and_balanced=bool(parking['passed'] and balanced))
        if sample['kind'] in ('running_jump','double_jump'):
            events=[]
            for start in np.where(requests[:,i,2]>.45)[0]+140:
                end=min(int(start+124),n)
                if start>=end:continue
                times=np.arange(start,end)
                geometric=np.stack([project(q[j+1,i]) for j in times])
                low=geometric[:,0]
                # 轮底有净空且整拍内双轮均无明显载荷，随后重新着地。
                loads=m[start*10:end*10,8:10].reshape(-1,10,2)
                flying=(low>.008)&(abs(loads).max((1,2))<=1.)
                idx=np.where(flying)[0]
                if not len(idx):continue
                peak=int(np.where(flying,low,-np.inf).argmax())
                contact=np.flatnonzero((loads.sum(2).max(1)>5.) & (np.arange(len(times))>peak))
                if not len(contact):continue
                landing=int(contact[0])
                # 从离地前最后一次接触以后，到落地后的整个缓冲区。
                window=geometric[landing:min(len(times),landing+45)]
                duration=np.split(idx, np.flatnonzero(np.diff(idx)>1)+1)
                air=max(len(chunk) for chunk in duration)*.01
                events.append(dict(peak_s=float((times[peak]+1)*.01),clearance_m=float(low[peak]),
                    airborne_s=air,landing_s=float((times[landing]+1)*.01),
                    body_min_after_m=float(window[:,1].min()),nonwheel_min_after_m=float(window[:,2].min()),
                    landing_pitch_max_deg=float(abs(r[times[landing]:min(end,times[landing]+45),4]).max()),
                    vx_before_m_s=float(r[start-30:start,3].mean())))
            out['mesh_events']=events
            out['mesh_clearance_pass']=sample['complete'] and len(events)==2 and all(e['clearance_m']>=.361 and e['airborne_s']>.04 for e in events)
            out['mesh_landing_pass']=out['mesh_clearance_pass'] and all(e['body_min_after_m']>=.049 for e in events)
        elif sample['kind']=='spin_move':
            sl=r[330:min(n,870)]
            if len(sl):
                out['net_xy_m_s']=float(np.linalg.norm(sl[-1,6:8]-sl[0,6:8])/(.01*len(sl)))
                out['mean_xy_m_s']=float(sl[:,12].mean())
        if sample['push']:
            event=np.flatnonzero(r[:n,14])
            if len(event):
                assert len(event)==1
                j=int(event[0])
                out['push_s']=j*.01
                out['observed_delta_vx']=float(r[j,15]-r[j-1,15])
        if sample['track']:
            out['max_surface_z_m']=float((r[:n,8]-r[:n,2]).max())
            out['rise_after_entry_m']=float(r[:n,8].max()-r[60:100,8].mean()) if n>100 else 0.
        result.append(out)
    info=dict(sha256=d['sha256'],trace_sha256=d['trace_sha256'],xml_sha256=sha(xml),dt_geometry=.01,dt_contact=.001,
              method='convex hull of original collision meshes projected at recorded qpos, no integration',
              verified_samples=len(result),samples=result)
    (folder/'verified.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    for name in ('double_jump','running_jump','stairs40','stairs40_bevel','bumps55_push','drop40'):
        group=[x for x in result if x['kind']==name]
        ok=[x['id'] for x in group if x.get('mesh_landing_pass',x['passed']) and x['final_balanced']]
        print(name,len(group),'with final balance',ok)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--xml',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    args=p.parse_args()
    verify(args.folder,args.xml,args.checkpoint)
