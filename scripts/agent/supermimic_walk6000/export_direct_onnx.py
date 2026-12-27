"""Export a verified direct-CAN actor with explicit recurrent state."""
import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch

from ct_mjlab.supermimic_walk6000.terrain_policy import AUTO_STOP_PROFILE, DIRECT_CONTRACT, MEMORY, load_policy, sensors

SOURCE='70c410f0c9661ae2552246c87aa4a73b1260bc495977b0bf2c82e47bb25bd7b8'
PARENT='d2f33cfb8f7351e3672ec822c55dbbf698f00c25a23cccad4792efac3aa9a19b'
AUTO_SOURCE='decae5fa6c9539aa31a6523dcefdb011fd253869f0e1e08a448876314452569e'
AUTO_PARENT='eaedce12b491168e59c97c562a2f75b496cc1fa4c8ebab7421933921a3edd141'
IO={'obs':[1,25],'memory_in':[1,139],'actions':[1,6],'memory_out':[1,139]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure(auto=False):
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError('CUDA and assertions are required')
    if not auto and 'RTX PRO 6000 Blackwell' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Use the assigned G4 with assertions enabled')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(71)


class ExplicitActor(torch.nn.Module):
    def __init__(self,actor):
        super().__init__()
        self.actor=actor
        self.register_buffer('scale',torch.tensor([[2.,.25,5.]],device='cuda'))

    def forward(self,obs,memory_in):
        # 和 CourseActor.act 一致。图外仅负责跨拍回写，不从旧 Walk 缓冲区取历史。
        a,m,_,_,_=self.actor(sensors(obs),obs[:,6:9]/self.scale,memory_in)
        return a,m


def checked_actor(path,parent,auto=False):
    source_sha,full_sha,step=(AUTO_SOURCE,AUTO_PARENT,4500) if auto else (SOURCE,PARENT,8500)
    assert digest(path)==source_sha and digest(parent)==full_sha
    slim,full=[torch.load(p,weights_only=True,map_location='cpu') for p in (path,parent)]
    assert slim['contract']==full['contract']==DIRECT_CONTRACT
    assert slim['actor_updates']==full['actor_updates']==step
    assert slim['inference_only'] and slim['source_sha256']==full_sha
    assert full['new_actor_updates']==step-2500 and full['parent_updates']['actor_updates']==2500
    assert slim['actor'].keys()==full['actor'].keys()
    assert all(torch.equal(w,full['actor'][k]) and torch.isfinite(w).all() for k,w in slim['actor'].items())
    actor=load_policy(path,'cuda:0')
    assert actor.low_brake and actor.direct and MEMORY==139
    if auto:
        assert AUTO_STOP_PROFILE=='direct-height-stop-v2'
        actor.stop_decel='auto'
    return actor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--auto-stop-4500',action='store_true')
    for k in ('source','parent','out'):
        p.add_argument('--'+k,required=True,type=Path)
    args=p.parse_args()
    auto=args.auto_stop_4500
    configure(auto)
    actor=checked_actor(args.source,args.parent,auto)
    step=4500 if auto else 8500
    profile={'stop_decel_profile':AUTO_STOP_PROFILE} if auto else {}
    network=ExplicitActor(actor).eval()
    args.out.mkdir(parents=True,exist_ok=False)
    model=args.out/'policy.onnx'
    obs=torch.zeros((1,25),device='cuda')
    obs[0,5]=-1.;obs[0,8]=1.30
    mem=torch.zeros((1,MEMORY),device='cuda')
    with torch.no_grad():
        check=actor.act(obs,None)
        a,m=network(obs,mem)
        assert torch.equal(a,check) and torch.equal(m,actor.memory)
        actor.reset()
        torch.onnx.export(network,(obs,mem),str(model),input_names=['obs','memory_in'],
            output_names=['actions','memory_out'],opset_version=17,dynamo=False,
            external_data=False,do_constant_folding=True)
    graph=onnx.load(str(model))
    onnx.helper.set_model_props(graph,{'contract':DIRECT_CONTRACT,'source_sha256':digest(args.source),
        'parent_sha256':digest(args.parent),'policy_steps':str(step),**profile,
        'memory':'zero on entry, carry memory_out once per accepted policy step',
        'role':'offline and zero-actuation verification; hardware approval pending'})
    onnx.checker.check_model(graph,full_check=True)
    onnx.save(graph,str(model))
    assert len(graph.opset_import)==1 and graph.opset_import[0].version==17
    signature={}
    for x in [*graph.graph.input,*graph.graph.output]:
        assert x.type.tensor_type.elem_type==onnx.TensorProto.FLOAT
        signature[x.name]=[d.dim_value for d in x.type.tensor_type.shape.dim]
    assert signature==IO
    assert all(n.domain in ('','ai.onnx') for n in graph.graph.node)
    assert not any(n.external_data for n in graph.graph.initializer)
    report=dict(sha256=digest(model),pt_sha256=digest(args.source),parent_sha256=digest(args.parent),steps=step,**profile,
        contract=DIRECT_CONTRACT,signature=signature,opset=17,ir_version=graph.ir_version,
        operators=sorted({n.op_type for n in graph.graph.node}),nodes=len(graph.graph.node),
        torch=torch.__version__,onnx=onnx.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        checker_full=True,parameter_updates=0)
    (args.out/'graph.json').write_text(json.dumps(report,indent=2)+'\n')
    print('GRAPH_OK',report)


if __name__=='__main__':
    main()
