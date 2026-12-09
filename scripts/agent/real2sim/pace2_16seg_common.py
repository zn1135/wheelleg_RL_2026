"""Shared data contract and H7 five-bar controller for the 16-segment PACE2 study."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'artifacts/real2sim/20261206-pace2-16seg-sysid-01'
ZIP = Path('/home/zn/桌面/交接包/旧车PACE2辨识交接_20261206_16段.zip')
ZIP_SHA = '99a784f7ae4f9cf4b9a7700e62e544f67156ae1afbd3a91e276c24fd393b4f99'
AXES = ('LF','LR','RF','RR')
GROUPS = {'fit_low':60002,'fit_high':60000,'validation_low':60001,'validation_high':60002}
SIGN = np.array([1.,1.,-1.,-1.],dtype=np.float32)
BANDS = {'low':[(.1,.5),(.5,1.),(1.,1.5)],'high':[(1.5,2.5),(2.5,3.5),(3.5,5.)]}
TABLE_PATH = ROOT/'deployment/H7_RL/Drivers/CMSIS/DSP/Source/CommonTables/arm_common_tables.c'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return Path(path).read_text(encoding='utf-8-sig')


def load_json(path):
    return json.loads(read(path))


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def segments(out, split=None):
    raw = out/'handoff'
    manifest = {row['trial']:row for row in load_json(raw/'manifest.json')['segments'] if row['trial']}
    result = []
    for group,count in GROUPS.items():
        if split is not None and not group.startswith(split+'_'):
            continue
        path = raw/'paired'/group
        schema = load_json(path/'schema.json')
        with np.load(path/'paired-inputs.npz',allow_pickle=False) as npz:
            assert set(npz.files) == set(schema)
            data = {k:npz[k] for k in npz.files}
        for k,a in data.items():
            assert list(a.shape)==schema[k]['shape'] and str(a.dtype)==schema[k]['dtype'] and len(a)==count
            assert np.isfinite(a).all(),(group,k)
        for segment in np.unique(data['segment']):
            arr = {k:v[data['segment']==segment] for k,v in data.items()}
            trial, = np.unique(arr['trial']); axis, = np.unique(arr['axis'])
            row = manifest[int(trial)]
            assert int(segment)==row['segment']==int(trial)-1 and int(axis)==int(segment)%4
            assert row['pd_samples_before_end']==len(arr['elapsed_us'])
            assert arr['elapsed_us'][0]==0 and arr['elapsed_us'][-1]<30_000_000
            assert (np.diff(arr['elapsed_us'].astype(np.int64))>0).all()
            assert (np.diff(arr['control_ns'])>0).all()
            assert (arr['board_ns']==arr['control_ns']).all()
            assert (np.diff(arr['sequence'].astype(np.int64))==1).all()
            arr.update(meta=row,group=group,axis_id=int(axis),name=f'{group}_{AXES[axis]}',t=arr['elapsed_us']*1e-6)
            result.append(arr)
    return result


@lru_cache(maxsize=1)
def sin_table():
    text = read(TABLE_PATH).split('const float32_t sinTable_f32[FAST_MATH_TABLE_SIZE + 1] = {',1)[1].split('};',1)[0]
    table = np.array(re.findall(r'([-+]?\d+\.\d+)f',text),dtype=np.float32)
    assert table.shape==(513,)
    return table


def cmsis(angle,cos=False):
    scaled = angle*np.float32(.159154943092)
    if cos:
        scaled = scaled+np.float32(.25)
    turns = scaled.astype(np.int32)-(scaled<0.)
    index_frac = np.float32(512.)*(scaled-turns.astype(np.float32))
    index = index_frac.astype(np.int32)
    wrap = index>=512
    index = np.where(wrap,0,index)
    fract = index_frac-np.where(wrap,512,index).astype(np.float32)
    sine = sin_table()
    return (np.float32(1.)-fract)*sine[index]+fract*sine[index+1]


def geometry(q,dq,firmware=True):
    """Port of Leg_Solve_Geometry_z, Leg_Solve_Velocity_z and the force-map rows."""
    d = np.float32 if firmware else np.float64
    angle = np.asarray(q,dtype=d).reshape((*q.shape[:-1],2,2))+np.array([np.pi,0.],dtype=d)
    speed = np.asarray(dq,dtype=d).reshape(angle.shape)
    sin = cmsis if firmware else np.sin
    cos = (lambda a:cmsis(a,cos=True)) if firmware else np.cos
    norm = lambda v:np.sqrt(v[...,0]**2+v[...,1]**2)
    lu,lg = d(.21),d(.25)
    arm = lu*np.stack((cos(angle),sin(angle)),axis=-1)
    a,b = arm[...,0,:],arm[...,1,:]
    delta = b-a
    distance = norm(delta)
    n = delta/distance[...,None]
    point = np.sqrt(lg*lg-distance*distance/d(4))[...,None]*np.stack((-n[...,1],n[...,0]),axis=-1)+(a+b)/d(2)
    length = norm(point)
    tilt = np.arctan2(point[...,1],point[...,0])
    u,v = point-a,point-b
    pa,pb = np.arctan2(u[...,1],u[...,0]),np.arctan2(v[...,1],v[...,0])
    ca,sa,cb,sb,cl,sl = cos(pa),sin(pa),cos(pb),sin(pb),cos(tilt),sin(tilt)
    alpha = ca*sb-sa*cb
    ka,kb = lu*sin(pa-angle[...,0]),lu*sin(pb-angle[...,1])
    dx,dy = np.stack((ka*sb/alpha,-kb*sa/alpha),-1),np.stack((-ka*cb/alpha,kb*ca/alpha),-1)
    jac = cl[...,None]*dx+sl[...,None]*dy
    jac_swing = (sl[...,None]*dx-cl[...,None]*dy)/length[...,None]
    determinant = jac[...,0]*jac_swing[...,1]-jac_swing[...,0]*jac[...,1]
    valid = (np.abs(alpha)>=1e-6)&(np.abs(determinant)>=1e-6)&(distance>1e-6)&(length>=.001)
    return length,jac[...,0]*speed[...,0]+jac[...,1]*speed[...,1],jac,np.maximum(abs(norm(u)-lg),abs(norm(v)-lg)),valid


def controller(q,dq,target):
    q,dq,target = [np.asarray(x,dtype=np.float32) for x in (q,dq,target)]
    length,speed,jac,_,valid = geometry(q,dq)
    axial = np.clip(2200*(np.float32(.255)-length)-25*speed,-5000,5000)
    length_pd = (jac*axial[...,None]).reshape(q.shape)
    joint = 20*(target-q)-dq
    return joint,length_pd,np.clip(joint+length_pd,-40,40),length,valid


def chirp(seg):
    hi = seg['group'].endswith('_high')
    f0,f1 = (1.5,5.) if hi else (.1,1.5)
    if seg['group'].startswith('validation'):
        f0,f1 = f1,f0
    x = np.clip(seg['t']-5,0,20.)
    freq = f0+(f1-f0)*x/20.
    phase = 2*np.pi*(f0*x+(f1-f0)*x*x/40)
    e = np.clip(np.minimum(x,20.-x)/2,0,1)
    envelope = e**3*(10-15*e+6*e**2)
    return freq,phase,envelope
