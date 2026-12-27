"""Independently reconstruct each observation from the raw capture channel table."""
import ctypes as ct
import gzip
import json
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parent
library=ct.CDLL(str(base/'input_check.so'))
fn=library.reconstruct
fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
fn.restype=ct.c_int
def load(key):
    with np.load(base/'inputs'/(key+'.npz'),allow_pickle=False) as z:
        return dict(z)
def matrix(a,names):
    return np.column_stack([a[name] for name in names])
def table(key):
    with gzip.open(base/'sensors'/(key+'.csv.gz'),'rt') as fp:
        names=next(fp).strip().split(',')
        v=np.loadtxt(fp,delimiter=',',dtype='f8',ndmin=2)
    assert v.shape[1]==len(names)==24
    return dict(zip(names,v.T))
def match(t,a):
    now=a['now_ns'].astype('i8')
    assert (np.diff(now)>0).all()
    hit=np.searchsorted(now,t)
    assert (hit<len(now)).all() and np.array_equal(now[hit],t)
    return hit
rows=[];allobs=[];allcommands=[]
def inspect(name,a,t,obs,cmd,adopted):
    idx=match(t,a)
    sensors=matrix(a,['body_gx_rad_s','body_gy_rad_s','body_gz_rad_s','quat_w','quat_x','quat_y','quat_z',
       'position_lf','position_lr','position_rf','position_rr','velocity_lf','velocity_lr',
       'velocity_rf','velocity_rr','velocity_lw','velocity_rw'])[idx]
    x=np.ascontiguousarray(np.column_stack((sensors,cmd)),dtype=np.float32)
    out=np.empty((len(x),25),dtype=np.float32)
    assert fn(x.ctypes.data,out.ctypes.data,len(x))==0
    err=np.abs(out[:,:19]-obs[:,:19])
    maximum=np.max(err,0)
    result=dict(name=name,rows=len(obs),command_verified=int(adopted.sum()),
            gyro_max=float(maximum[:3].max()),gravity_max=float(maximum[3:6].max()),
            command_max=float(err[adopted,6:9].max()),q_max=float(maximum[9:13].max()),dq_max=float(maximum[13:].max()))
    print(result,flush=True)
    rows.append(result)
    allobs.append(out)
    allcommands.append(adopted)
    assert np.isfinite(err).all() and err.max()<2.e-5,(name,err.max(),np.unravel_index(err.argmax(),err.shape))
for tag,labels in [('v26',['W01']),('v29',['R06','R12']),('v48',['R66','R68','R70'])]:
    data=table(tag)
    for key in labels:
        log=load(key)
        t=log['request_ns']
        pd=match(log['pd_ns'][log['policy_first_pd']],data)
        assert np.array_equal(data['adopted_seq'][pd],log['sequence'])
        cmd=matrix(data,['model_vx','model_yaw','model_height_m'])[pd]
        inspect(key,data,t,log['obs'],cmd,np.ones(len(t),dtype=bool))
data=table('d16')
policy=load('D16_policy')
pd=load('D16_pd')
req=policy['event']=='request'
obs=policy['obs'][req]
t=policy['request_ns'][req]
reset=policy['input_reset'][req]
# Unadopted tail requests have no paired PD commands. Keep their captured model command only.
cmd=obs[:,6:9]/[2.,.25,5.]
used=np.zeros(len(t),dtype=bool)
ix=np.flatnonzero(pd['valid'])
ids,first=np.unique(pd['adopted_seq'][ix].astype('i8')-1,return_index=True)
hit=match(pd['now_ns'][ix[first]],data)
assert np.array_equal(data['adopted_seq'][hit],ids+1)
cmd[ids]=matrix(data,['model_vx','model_yaw','model_height_m'])[hit]
used[ids]=True
for k in np.unique(reset):
    same=reset==k
    inspect('D16-'+str(int(k)),data,t[same],obs[same],cmd[same],used[same])
assert sum(x['rows'] for x in rows)==57738 and sum(x['command_verified'] for x in rows)==57734
result=dict(passed=True,rows=rows,verified_sensor_rows=57738,verified_command_rows=57734,threshold=2e-5,
    unobserved_commands=4,source='Direct CAN PD capture channels joined by exact request timestamps')
out=base/'build'
(out/'input-check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
np.savez_compressed(base/'reconstructed.npz',obs=np.concatenate(allobs),matched=np.concatenate(allcommands))
print('INPUT_BRIDGE_OK')
