"""Walk / Step 共用一个 ORT 会话。模式由同一张图的预读结果决定。"""
import json
from hashlib import sha256

import numpy as np
import onnxruntime as ort
from .continuous_switch import CONTRACT, PREVIOUS_SHA, DOWN_SHA, ROUTE, LATCH, TAG, sha

PLANT_SHA='a36a19772b30d1e0d22a1a15884ba9385d0a17a5b20780e9a66ec6043e628857'


def session(path):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    return ort.InferenceSession(path if isinstance(path,bytes) else str(path),opts,providers=['CPUExecutionProvider'])


def frame_history(history,obs):
    # 预读不调用这里。真实控制拍写入一次，直下还会使用上一拍的传感和上次动作。
    history[:,:100]=history[:,25:].copy()
    history[:,100:]=obs


def expand(h,obs):
    """仅用于对照测试，恢复 249 维直下状态。obs 是产生 h 的那一拍本体。"""
    if not (h[0,0,ROUTE]==-2. and h[0,0,LATCH]==TAG):raise ValueError('Not a continuous descent')
    frame=obs.reshape(1,1,25).copy()
    frame[:,:,6:9]=h[:,:,221:224]
    return np.concatenate((h[:,:,17:146],h[:,:,:17],h[:,:,146:221],frame,h[:,:,224:227]),axis=2)


class Joint:
    def __init__(self,path):
        payload=path.read_bytes()
        self.digest=sha256(payload).hexdigest()
        self.rt=session(payload)
        md=self.rt.get_modelmeta().custom_metadata_map
        if (md.get('contract')!=CONTRACT or md.get('walk_step')!=PREVIOUS_SHA or md.get('straight')!=DOWN_SHA
            or md.get('collision_profile')!='interior-plane-recheck-v1'
            or sha256(md['fixed_plant'].encode()).hexdigest()!=PLANT_SHA):
            raise ValueError('Wrong joint actor, plant or contact profile')
        self.plant=json.loads(md['fixed_plant'])
        signature=[(p.name,p.shape,p.type) for p in self.rt.get_inputs()+self.rt.get_outputs()]
        expect=[('obs',[1,25]),('depth',[1,1,27,48]),('h_in',[1,1,232]),('obs_history',[1,125]),
                ('step_mode',[]),('action',[1,6]),('h_out',[1,1,232])]
        if signature!=[(name,shape,'tensor(bool)' if name=='step_mode' else 'tensor(float)') for name,shape in expect]:
            raise ValueError(signature)

    def infer(self,obs,depth,state,history,step):
        return self.rt.run(None,dict(obs=obs.reshape(1,25),depth=depth.reshape(1,1,27,48),
               h_in=state,obs_history=history.reshape(1,125),step_mode=np.asarray(step,dtype=np.bool_)))

    def preview(self,obs,depth,history):
        quiet=obs.reshape(1,25).copy()
        quiet[:,6:8]=0.
        _,state=self.infer(quiet,depth,np.zeros((1,1,232),'f'),history,True)
        return state
