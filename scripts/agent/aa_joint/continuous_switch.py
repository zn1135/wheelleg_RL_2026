"""把直下学生装进 Walk/Step 的五输入图，行走及其余台阶子图保持原样。"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper as oh, numpy_helper, TensorProto

PREVIOUS = Path('exports/fudan_ppo_step_d430/20270101_walk_step_manual_v1')
DOWN = Path('artifacts/fudan_ppo_down/20270102-5800h-d08-contact-01/exportC')
PREVIOUS_SHA = '37cc9d9d799e1b080305b0ff5b09871b056c3631166f075ae0f1a04b13336d45'
DOWN_SHA = '2668c1eca308191ca22e82b0022adb33c9869e18810a5fc4218a5148a1d59b12'
CONTRACT = 'aa-walk-step-continuous-v2'
TAG = -25.
ROUTE = 228
LATCH = 229


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def subgraph(node,name):
    return next(a.g for a in node.attribute if a.name==name)


def direct_branch(source):
    # 当前历史中倒数第二帧就是上拍观测。命令另存，保留策略内固定高度的精确浮点值。
    graph=onnx.compose.add_prefix_graph(source,'descent/')
    prefix=[]
    suffix=[]
    constants=[]
    def constant(name,value,dtype=np.int64):
        key='joint/'+name
        constants.append(numpy_helper.from_array(np.asarray(value,dtype=dtype),key))
        return key
    def take(nodes,key,x,lo,hi,axis=2):
        y='joint/'+key
        args=[x,constant(key+'-start',[lo]),constant(key+'-end',[hi]),constant(key+'-axis',[axis])]
        nodes.append(oh.make_node('Slice',args,[y]))
        return y
    def state(name,l,r):return take(prefix,name,'h_in',l,r)
    hist=constant('hist-axis',[1])
    prefix.append(oh.make_node('Unsqueeze',['obs_history',hist],['joint/hist']))
    chunks=[state('vision',17,146),state('control',0,17),state('older',146,221),
            take(prefix,'imu','joint/hist',75,81),state('commands',221,224),
            take(prefix,'motors','joint/hist',84,100),state('feedback',224,227)]
    prefix.append(oh.make_node('Concat',chunks,['joint/restored'],axis=2))
    # 预读与实际执行分离。旧预读给出方向，第一次前进从全零的 249 维状态开始。
    zero=constant('initial',np.zeros((1,1,249)),np.float32)
    prefix.append(oh.make_node('Where',['joint/running','joint/restored',zero],['descent/h_in']))
    for name in ('obs','depth'):
        prefix.append(oh.make_node('Identity',[name],['descent/'+name]))
    def part(name,l,r):return take(suffix,name,'descent/h_out',l,r)
    tail=constant('mode',[[[0.,-2.,TAG,0.,0.]]],np.float32)
    packed=[part('next-control',129,146),part('next-vision',0,129),part('next-older',146,221),
            part('next-commands',227,230),part('next-feedback',246,249),tail]
    suffix.append(oh.make_node('Concat',packed,['joint/next'],axis=2))
    return oh.make_graph([*prefix,*graph.node,*suffix],'AA_continuous_straight',[],
             [oh.make_tensor_value_info('descent/action',TensorProto.FLOAT,[1,6]),
              oh.make_tensor_value_info('joint/next',TensorProto.FLOAT,[1,1,232])],
             [*constants,*graph.initializer])


def merge(legacy,down):
    assert legacy.ir_version==down.ir_version and legacy.opset_import==down.opset_import
    assert [(v.domain,v.version) for v in legacy.opset_import]==[('',17)]
    assert len(legacy.graph.node)==1 and legacy.graph.node[0].input[0]=='step_mode'
    step=subgraph(legacy.graph.node[0],'then_branch')
    nodes=[]
    params=[]
    def number(key,n,dtype=np.float32):
        params.append(numpy_helper.from_array(np.array(n,dtype=dtype),'joint/'+key))
        return 'joint/'+key
    def op(kind,key,*xs,**kw):
        nodes.append(oh.make_node(kind,list(xs),['joint/'+key],**kw))
        return 'joint/'+key
    def match(key,x,axis,index,value):
        v=op('Gather',key+'-data',x,number(key+'-idx',index,np.int64),axis=axis)
        b=op('Equal',key+'-test',v,number(key+'-ref',value))
        return op('Squeeze',key,b)
    straight=match('straight','h_in',2,ROUTE,-2.)
    active=match('running','h_in',2,LATCH,TAG)
    request=match('fast','obs',1,6,5.)
    use=op('And','choose',straight,op('Or','continue',active,request))
    # 只有 Step 中已判为直下且启动 2.5 档时接管，停车后也保持同一动作控制器。
    nodes.append(oh.make_node('If',[use],['joint/action','joint/state'],
                              then_branch=direct_branch(down.graph),else_branch=step))
    select=oh.make_graph(nodes,'AA_select_continuous',[],[
        oh.make_tensor_value_info('joint/action',TensorProto.FLOAT,[1,6]),
        oh.make_tensor_value_info('joint/state',TensorProto.FLOAT,[1,1,232])],params)
    step.CopyFrom(select)
    legacy.graph.name='AA_walk_step_continuous'
    return legacy


def build(dest):
    from ct_mjlab.playback.exports import read_export
    from ct_mjlab.envs.chuanliantui.fudan_ppo_down.vision_env import BASE,BASE_SHA
    dest.mkdir(parents=True,exist_ok=False)
    old,new=PREVIOUS/'policy.onnx',DOWN/'policy.onnx'
    meta=json.loads(old.with_name('interface.json').read_text())
    down=json.loads(new.with_name('interface.json').read_text())
    assert sha(old)==PREVIOUS_SHA==meta['onnx_sha256']
    assert sha(new)==DOWN_SHA==down['onnx_sha256']
    assert meta['action_order']==down['action_order'] and sha(BASE)==BASE_SHA
    assert down['collision_profile']=='interior-plane-recheck-v1'
    original=onnx.load(old)
    walk=subgraph(original.graph.node[0],'else_branch').SerializeToString()
    step=subgraph(original.graph.node[0],'then_branch').SerializeToString()
    model=merge(original,onnx.load(new))
    assert subgraph(model.graph.node[0],'else_branch').SerializeToString()==walk
    assert subgraph(subgraph(model.graph.node[0],'then_branch').node[-1],'else_branch').SerializeToString()==step
    # 仿真需要的固定电机配置随图保存，加载联合图时无需再打开旧基础模型。
    saved=read_export(BASE)
    fields=('task','contract','onnx_sha256','reset_contract','control_timing','control','physical_wheel_model','wheel_response')
    fixed={key:saved[key] for key in fields}
    opt={'contract':CONTRACT,'walk_step':PREVIOUS_SHA,'straight':DOWN_SHA,
         'collision_profile':down['collision_profile'],'fixed_plant':json.dumps(fixed,sort_keys=True)}
    oh.set_model_props(model,opt)
    onnx.checker.check_model(model,full_check=True)
    path=dest/'policy.onnx'
    onnx.save_model(model,path,save_as_external_data=False)
    onnx.checker.check_model(str(path),full_check=True)
    meta.update(contract=CONTRACT,onnx_sha256=sha(path),parent_contracts=[meta['contract'],down['contract']],
                parents=dict(walk_step=PREVIOUS_SHA,continuous_down=DOWN_SHA),collision_profile=down['collision_profile'],
                mode={'false':'Walk 8300','true':'Step preview, up, continuous straight 2.5, legacy low-speed or diagonal'},
                continuous_down=dict(marker_index=ROUTE,marker=-2,active_index=LATCH,active=TAG,
                    command_m_s=2.5,history='every control tick oldest to newest, last frame equals obs, preview excluded',
                    preview='use original pre-read with zero h_in and zero drive/yaw; discard preview action',
                    execute='native normalized D430 every tick including bottom stop, no leveling or zeroing after preview',
                    mount_rpy_deg=[.927083,6.078088,0.],hold_ms=40,delay_ms=40,
                    packing={'0:17':'motor control','17:146':'visual memory and odometry','146:221':'three older frames',
                             '221:224':'previous commands','224:227':'PPO correction','228':'route','229':'continuous latch'}),
                simulation_only=True)
    meta['external_logic']=['input scaling','five-frame history in both modes','legacy preview alignment only',
          'select D430 frames according to route','velocity ramps','arrival and stop command','action clipping','PD and safety checks']
    meta['depth_preprocessing']['pitch_deg_scope']='legacy Step simulation only, see continuous_down.mount_rpy_deg for straight 2.5'
    (dest/'interface.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    print('BUILT',sha(path),path.stat().st_size,'walk/previous step subgraphs unchanged')


if __name__=='__main__':build(Path(sys.argv[1]))
