"""Old-car direct CAN observations, with original request/reset boundaries and adoption markers."""
import json
from pathlib import Path

import numpy as np

NOMINAL=np.array([-.6047205544565015,.6083241726212976,.6047205544560037,-.6083241726229305])
NET=[0,1,4,2,3,5]
SIGN=np.array([1.,1.,-1.,-1.,1.,-1.])
WALK=('W01','R06','R12','R66','R68','R70')


def read(folder):
    def load(key):
        with np.load(folder/(key+'.npz'),allow_pickle=False) as z:
            return dict(z)

    def compare(x,y,eps=1e-5):
        assert x.shape==y.shape,(x.shape,y.shape)
        err=float(np.max(abs(x-y)))
        assert np.isfinite(err) and err<=eps,err
        return err

    def segment(name,obs,seq,t,adopted,quality,match,metrics):
        assert obs.dtype==np.float32 and obs.shape==(len(t),25) and np.isfinite(obs).all()
        dt=np.diff(t.astype('i8'))/1e6
        assert np.all(np.diff(seq.astype('i8'))==1) and (abs(dt-10.)<.2).all(),(name,dt.min(),dt.max())
        assert not ((~adopted[:-1]) & adopted[1:]).any(),name
        assert np.all(abs(np.linalg.norm(obs[:,3:6],axis=1)-1.)<1.e-4)
        return dict(name=name,n=len(obs),adopted=int(adopted.sum()),qualified=int((quality & adopted).sum()),
            bad_quality=np.flatnonzero(adopted & ~quality).tolist(),not_adopted=np.flatnonzero(~adopted).tolist(),
            dt_ms=[float(dt.min()),float(dt.max())],first_sequence=int(seq[0]),last_sequence=int(seq[-1]),
            motor_reconstruction=int(match),metrics=metrics)

    data=[];rows=[];masks=[]
    for name in WALK:
        a=load(name)
        obs=a['obs'];t=a['request_ns'];first=a['policy_first_pd']
        assert len(np.unique(a['reset_count']))==1 and np.array_equal(a['pd_to_policy'][first],np.arange(len(obs)))
        assert np.array_equal(np.flatnonzero(np.r_[True,np.diff(a['pd_to_policy'])!=0]),first)
        assert (a['motor_order']==['LF','LB','RF','RB','LW','RW']).all()
        assert (a['action_order']==['LF','LB','LW','RF','RB','RW']).all()
        # 模型读数取请求时刻的反馈，不能用第一次采用动作时的较晚帧。
        idx=np.searchsorted(a['pd_ns'],t)
        assert (idx<len(a['pd_ns'])).all()
        hit=(a['pd_ns'][idx]==t)
        assert np.flatnonzero(~hit).tolist()==[0]
        k=idx[hit]
        delay=(a['pd_ns'][first]-t)*1e-6
        assert np.all(abs(delay-5.)<.2)
        q=a['position'][k,:4]*SIGN[:4]
        dq=a['velocity'][k]*SIGN
        assert np.isfinite(a['euler_deg'][k,:2]).all()
        roll,pitch=np.deg2rad(a['euler_deg'][k,:2].astype('f8')).T
        # 复现当时的 IMU 参考。已记录的 obs 不再次旋转。
        c,s=np.cos(np.deg2rad(2.)),np.sin(np.deg2rad(2.))
        z=np.cos(roll)*np.cos(pitch)
        g=np.column_stack((c*np.sin(pitch)+s*z,np.sin(roll)*np.cos(pitch),s*np.sin(pitch)-c*z))
        metrics=dict(q_sign=compare(q,a['pd_position'][k]),dq_sign=compare(dq,a['pd_velocity'][k]),
            gyro=compare(.25*a['body_gyro_rad_s'][k],obs[hit,:3]),gravity=compare(g,obs[hit,3:6],2.e-5),
            position=compare(q-NOMINAL,obs[hit,9:13]),velocity=compare(dq[:,NET]*.05,obs[hit,13:19]),
            command=compare(a['model_command'][first]*[2.,.25,5.],obs[:,6:9]),
            delay_ms=[float(delay.min()),float(delay.max())])
        use=a['policy_usable'] & a['pd_usable'][first]
        adopted=np.ones(len(t),dtype=bool)
        rows.append(segment(name,obs,a['sequence'],t,adopted,use,hit.sum(),metrics))
        masks.append(use.astype(np.uint8));data.append(obs)
        print('INPUT',name,len(t),int(use.sum()),metrics,flush=True)
    p,a=load('D16_policy'),load('D16_pd')
    req=p['event']=='request'
    assert req.sum()==20376 and np.array_equal(p['sequence'][req],np.arange(1,20377))
    pd=np.flatnonzero(a['valid'])
    seq=a['adopted_seq'][pd].astype('i8')-1
    old=p['obs'][req];t=p['request_ns'][req]
    assert np.array_equal(old[seq],a['obs'][pd]) and np.array_equal(p['input_reset'][req][seq],a['reset'][pd])
    unique,first=np.unique(seq,return_index=True)
    first=pd[first]
    assert np.array_equal(a['now_ns'][first-1],t[unique])
    delay=(a['now_ns'][first]-t[unique])/1e6
    assert (np.abs(delay-5.)<.2).all()
    adopted=np.zeros(len(t),dtype=bool);adopted[unique]=True
    for reset in np.unique(p['input_reset'][req]):
        mask=p['input_reset'][req]==reset
        chosen=mask[unique]
        use=first[chosen]
        state=old[unique[chosen]]
        command=np.column_stack([a[k][use] for k in ('model_vx','model_yaw','model_height_m')])
        metrics=dict(position=compare(a['pd_position'][use-1]-NOMINAL,state[:,9:13]),
            velocity=compare(a['pd_velocity'][use-1][:,NET]*.05,state[:,13:19]),
            command=compare(command*[2.,.25,5.],state[:,6:9]),delay_ms=[float(delay[chosen].min()),float(delay[chosen].max())])
        name='D16-'+str(int(reset))
        rows.append(segment(name,old[mask],p['sequence'][req][mask],t[mask],adopted[mask],adopted[mask],len(use),metrics))
        data.append(old[mask]);masks.append(adopted[mask].astype('u1')*2)
        print('INPUT',name,int(mask.sum()),int(chosen.sum()),flush=True)
    assert len(rows)==13 and sum(x['n'] for x in rows)==57738 and sum(x['qualified'] for x in rows)==57733
    assert sum(x['adopted'] for x in rows)==57734
    # 0=异常质量，1=行驶有效，2=静置有效，3=未采用的尾部请求，仅做影子计算。
    for i,r in enumerate(rows):
        masks[i][r['not_adopted']]=3
    return rows,data,masks


if __name__=='__main__':
    import sys
    records,_,_=read(Path(sys.argv[1]))
    print(json.dumps(records,ensure_ascii=False,indent=2))
