"""Batch-one FP32 replay with no motor, bus, network, or device-control interfaces."""
import argparse
import ctypes as ct
import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np

LIMIT=1.e-4
IO={'obs':(1,25),'memory_in':(1,139),'actions':(1,6),'memory_out':(1,139)}
SOURCE='70c410f0c9661ae2552246c87aa4a73b1260bc495977b0bf2c82e47bb25bd7b8'
AUTO_SOURCE='decae5fa6c9539aa31a6523dcefdb011fd253869f0e1e08a448876314452569e'
AUTO_PARENT='eaedce12b491168e59c97c562a2f75b496cc1fa4c8ebab7421933921a3edd141'
AUTO_PROFILE='direct-height-stop-v2'
ORDER=('LF','LR','LW','RF','RR','RW')


def require(ok,why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Ort:
    """Use a CUDA session. Do not accept the runtime's silent CPU fallback."""
    def __init__(self,model):
        try:
            import torch  # Preload CUDA libraries in the validation environment.
        except ImportError:
            pass
        import onnxruntime as ort
        options=ort.SessionOptions()
        options.intra_op_num_threads=1
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model),sess_options=options,
            providers=[('CUDAExecutionProvider',{'device_id':0,'use_tf32':0})])
        self.session.disable_fallback()
        require(self.session.get_providers()[0]=='CUDAExecutionProvider','CUDA execution provider unavailable')
        require([k.name for k in self.session.get_inputs()]==list(IO)[:2],'ORT inputs')
        require([k.name for k in self.session.get_outputs()]==list(IO)[2:],'ORT outputs')
        for k in self.session.get_inputs()+self.session.get_outputs():
            require(tuple(k.shape)==IO[k.name] and k.type=='tensor(float)','ORT signature: '+k.name)
        self.info=dict(runtime='onnxruntime',version=ort.__version__,provider=self.session.get_providers()[0],
                       use_tf32=self.session.get_provider_options()['CUDAExecutionProvider'].get('use_tf32'))

    def step(self,obs,mem):
        return self.session.run(['actions','memory_out'],{'obs':obs,'memory_in':mem})

    def close(self):
        self.session=None


class Cuda:
    """Allocate only the four named tensors, with pinned host staging on one CUDA stream."""
    def __init__(self):
        for name in ('libcudart.so','libcudart.so.13','libcudart.so.12','libcudart.so.11.0'):
            try:
                self.api=ct.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError('CUDA runtime library not found')
        v=ct.c_void_p
        self.stream=v()
        self.host={}
        self.dev={}
        self.tensors={}
        self.call('cudaStreamCreate',ct.byref(self.stream))
        for name,shape in IO.items():
            n=int(np.prod(shape))
            cpu,gpu=v(),v()
            self.call('cudaMallocHost',ct.byref(cpu),ct.c_size_t(n*4))
            self.call('cudaMalloc',ct.byref(gpu),ct.c_size_t(n*4))
            self.host[name]=cpu
            self.dev[name]=gpu
            self.tensors[name]=np.ctypeslib.as_array((ct.c_float*n).from_address(cpu.value)).reshape(shape)

    def call(self,name,*values):
        code=getattr(self.api,name)(*values)
        require(code==0,name+' returned '+str(code))

    def copy(self,name,h2d):
        cpu,gpu=self.host[name],self.dev[name]
        dst,src,mode=(gpu,cpu,1) if h2d else (cpu,gpu,2)
        self.call('cudaMemcpyAsync',dst,src,ct.c_size_t(self.tensors[name].nbytes),ct.c_int(mode),self.stream)

    def close(self):
        self.call('cudaStreamSynchronize',self.stream)
        self.tensors.clear()
        for name in IO:
            self.call('cudaFree',self.dev[name])
            self.call('cudaFreeHost',self.host[name])
        self.call('cudaStreamDestroy',self.stream)


class Trt:
    def __init__(self,model,engine=None):
        import tensorrt as trt
        self.logger=trt.Logger(trt.Logger.WARNING)
        self.runtime=trt.Runtime(self.logger)
        if engine is None:
            builder=trt.Builder(self.logger)
            explicit=1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            network=builder.create_network(explicit)
            parser=trt.OnnxParser(network,self.logger)
            if not parser.parse(model.read_bytes()):
                raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            cfg=builder.create_builder_config()
            for name in ('TF32','FP16','INT8','BF16'):
                if hasattr(trt.BuilderFlag,name):
                    cfg.clear_flag(getattr(trt.BuilderFlag,name))
            cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,512*1024**2)
            blob=builder.build_serialized_network(network,cfg)
            require(blob is not None,'TensorRT build failed')
            self.serial=bytes(blob)
        else:
            self.serial=engine.read_bytes()
        self.engine=self.runtime.deserialize_cuda_engine(self.serial)
        require(self.engine is not None and self.engine.num_io_tensors==4,'Expected four IO tensors')
        names=[self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        require(set(names)==set(IO),'Unknown tensor names')
        for n,shape in IO.items():
            require(tuple(self.engine.get_tensor_shape(n))==shape and self.engine.get_tensor_dtype(n)==trt.float32,
                    'Bad TensorRT shape or type: '+n)
            require(self.engine.get_tensor_mode(n)==(trt.TensorIOMode.INPUT if n in ('obs','memory_in') else trt.TensorIOMode.OUTPUT),
                    'Bad tensor direction: '+n)
            require(self.engine.get_tensor_format(n)==trt.TensorFormat.LINEAR,'Non-linear IO: '+n)
            require(self.engine.get_tensor_location(n)==trt.TensorLocation.DEVICE,'Unexpected IO location: '+n)
        self.context=self.engine.create_execution_context()
        require(self.context is not None,'No TensorRT context')
        self.cuda=Cuda()
        for n in names:
            require(self.context.set_tensor_address(n,self.cuda.dev[n].value),'Bind failed: '+n)
        self.info=dict(runtime='tensorrt',version=trt.__version__,
                       engine_sha256=hashlib.sha256(self.serial).hexdigest(),
                       engine_source='local_build' if engine is None else 'local_file',fp32=True)
        print('ENGINE_READY',self.info,flush=True)

    def step(self,obs,mem):
        io=self.cuda
        for name,x in [('obs',obs),('memory_in',mem)]:
            np.copyto(io.tensors[name],x,casting='no')
            io.copy(name,True)
        require(self.context.execute_async_v3(io.stream.value),'TensorRT enqueue failed')
        for name in ('actions','memory_out'):
            io.copy(name,False)
        io.call('cudaStreamSynchronize',io.stream)
        return io.tensors['actions'].copy(),io.tensors['memory_out'].copy()

    def close(self):
        self.cuda.close()
        self.context=None
        self.engine=None
        self.runtime=None


def errors(diff,offsets,labels,begin,end):
    values=diff[begin:end]
    i,j=np.unravel_index(int(values.argmax()),values.shape)
    row=int(i)+begin
    seg=int(np.searchsorted(offsets,row,side='right')-1)
    return dict(max_abs=float(values[i,j]),mean_abs=float(values.mean()),p99_abs=float(np.percentile(values,99)),
                worst_segment=str(labels[seg]),step=int(row-offsets[seg]),component=int(j),
                frames_above_limit=int((values.max(1)>LIMIT).sum()))


def check(args):
    root=args.package
    model=root/'policy.onnx'
    graph=json.loads((root/'graph.json').read_text())
    ref=json.loads((root/'reference.json').read_text())
    require(sha(model)==graph['sha256']==ref['onnx_sha256'],'ONNX digest mismatch')
    auto=graph['steps']==4500
    if auto:
        require(ref['source_sha256']==graph['pt_sha256']==AUTO_SOURCE and
                ref['parent_sha256']==graph['parent_sha256']==AUTO_PARENT,'Wrong 4500 checkpoint')
        require(ref.get('stop_decel_profile')==graph.get('stop_decel_profile')==AUTO_PROFILE and
                graph['contract']=='walk6000-supermimic-course-direct-v2','Auto brake profile mismatch')
    else:
        require(ref['source_sha256']==graph['pt_sha256']==SOURCE and graph['steps']==8500,'Checkpoint mismatch')
    vectors=root/'replay_fp32.npz'
    require(sha(vectors)==ref['vectors_sha256'],'Replay input digest mismatch')
    with np.load(vectors,allow_pickle=False) as f:
        obs,a,m,offsets,labels,quality=[f[k] for k in ('obs','expected_actions','expected_memory_out','offsets','labels','quality')]
    n=len(obs)
    real=ref['real_requests']
    simulated=auto and real==0
    if simulated:
        require(ref.get('simulated_frames')==n==10400 and labels.tolist()==[f'brake_{h}cm' for h in range(26,36)]
                and np.array_equal(offsets,np.arange(11)*1040),'Incorrect height trials')
        require(quality.shape==(n,) and (quality==5).all(),'Incorrect simulation tags')
    else:
        require(len(labels)==14 and len(offsets)==15 and offsets[0]==0 and offsets[-1]==n and offsets[-2]==real==57738,'Bad reset table')
        require(np.bincount(quality).tolist()==[1,37361,20372,4,800],'Incorrect quality tags')
    for arr,width in [(obs,25),(a,6),(m,139)]:
        require(arr.shape==(n,width) and arr.dtype==np.float32 and np.isfinite(arr).all(),'Invalid replay tensors')
    runtime=Ort(model) if args.backend=='ort' else Trt(model,args.engine)
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    result=dict(start_utc=stamp,execution=runtime.info,platform=platform.machine(),python=sys.version.split()[0],
                numpy=np.__version__,model_sha256=sha(model),vectors_sha256=sha(vectors),max_abs_limit=LIMIT,
                verified_real_requests=real,synthetic_frames=0 if simulated else n-real,
                simulated_frames=n if simulated else 0,hardware_outputs_sent=0,segments=[],passed=False)
    if auto:
        result['stop_decel_profile']=AUTO_PROFILE
    diffs=np.empty((2,n,145),dtype=np.float32)
    latencies=np.zeros(n)
    try:
        for _ in range(10): runtime.step(obs[:1],np.zeros((1,139),dtype='f'))
        for k,label in enumerate(labels):
            lo,hi=map(int,offsets[k:k+2])
            reset=np.zeros((1,139),dtype='f')
            state=reset
            for i in range(lo,hi):
                x=obs[i:i+1]
                require(x.flags.c_contiguous,'Non-contiguous input')
                before=time.perf_counter_ns()
                actual,next_state=runtime.step(x,state)
                latencies[i]=(time.perf_counter_ns()-before)/1.e6
                shared=reset if i==lo else m[i-1:i]
                one,one_state=runtime.step(x,shared)
                for j,(y,h) in enumerate(((actual,next_state),(one,one_state))):
                    require(y.shape==(1,6) and h.shape==(1,139) and y.dtype==h.dtype==np.float32,'Bad output')
                    diffs[j,i,:6]=np.abs(y[0]-a[i])
                    diffs[j,i,6:]=np.abs(h[0]-m[i])
                # 这段是离线反事实序列，独立执行器始终使用自己的上一拍记忆。
                state=next_state
            err=diffs[:,lo:hi]
            require(np.isfinite(err).all(),'Non-finite output: '+str(label))
            row=dict(name=str(label),frames=hi-lo,free_action=float(err[0,:,:6].max()),free_memory=float(err[0,:,6:].max()),
                     shared_action=float(err[1,:,:6].max()),shared_memory=float(err[1,:,6:].max()))
            result['segments'].append(row)
            print('SEGMENT',row,flush=True)
        for j,kind in enumerate(('continuous','same_input')):
            result[kind]={}
            for v,part in [('actions',diffs[j,:,:6]),('memory',diffs[j,:,6:])]:
                if simulated:
                    result[kind][v]=dict(simulation=errors(part,offsets,labels,0,n))
                else:
                    result[kind][v]=dict(real=errors(part,offsets,labels,0,real),synthetic=errors(part,offsets,labels,real,n))
            result[kind]['axis_max_abs']=dict(zip(ORDER,diffs[j,:(real or n),:6].max(0).tolist()))
        result['host_call_ms']=dict(zip(('median','p95','p99','max'),np.percentile(latencies[:(real or n)],[50,95,99,100]).tolist()))
        result['passed']=bool(np.isfinite(diffs).all() and diffs.max()<=LIMIT)
        result['end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with args.report.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
        if args.per_frame:
            with args.per_frame.open('xb') as f:
                np.savez_compressed(f,continuous_action=diffs[0,:,:6].max(1),continuous_memory=diffs[0,:,6:].max(1),
                    single_action=diffs[1,:,:6].max(1),single_memory=diffs[1,:,6:].max(1),offsets=offsets,labels=labels,
                    time_ms=latencies,quality=quality)
        require(result['passed'],'Numerical verification failed. Do not use this engine.')
        if args.save_engine:
            with args.save_engine.open('xb') as f:f.write(runtime.serial)
        print('REPLAY_PASS',args.backend,'real',real,'synthetic',result['synthetic_frames'],
              'simulation',result['simulated_frames'],'max',float(diffs.max()),flush=True)
    finally:
        runtime.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--backend',choices=['ort','trt'],default='trt')
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--per-frame',type=Path)
    which=p.add_mutually_exclusive_group()
    which.add_argument('--save-engine',type=Path,help='Write a target-local engine only after successful full replay.')
    which.add_argument('--engine',type=Path,help='Replay an already built, trusted local TensorRT engine.')
    args=p.parse_args()
    if args.backend!='trt' and (args.engine or args.save_engine):p.error('Engine options require trt')
    for dst in [args.report,args.save_engine,args.per_frame]:
        if dst and dst.exists():p.error('Refusing to overwrite '+str(dst))
    check(args)
