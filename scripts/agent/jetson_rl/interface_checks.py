"""jetson_rl / interface checks. Run with python -m scripts.agent jetson_rl <action>."""
import argparse
import json
from pathlib import Path


def check_firmware_bridge():
    """Run actual jetson_uart.c with UART DMA/clock/RTOS substitutes; no board access."""
    import subprocess

    STUB=r'''
#pragma once
#include <stdint.h>
#include <string.h>
#define MACHINE_DEFAULT 0
#define MACHINE_ID_BIG_WHEELLEG 0
#define DMA_CACHE_LINE_SIZE 32
#define HAL_OK 0
#define HAL_UART_STATE_READY 0
#define HAL_UART_STATE_BUSY_RX 1
#define DMA_IT_HT 1
#define CTRL_STRATEGY_RL 2
#define RL_RECOVERY_NORMAL 3
#define FAULT_NONE 0
#define FAULT_ACTION 32
#define taskENTER_CRITICAL() ((void)0)
#define taskEXIT_CRITICAL() ((void)0)
#define __HAL_DMA_DISABLE_IT(a,b) ((void)0)
#define __HAL_DMA_GET_COUNTER(a) ((a)->left)
typedef struct { unsigned left; } DMA;
typedef struct { unsigned gState,RxState;DMA *hdmarx; } UART;
extern UART huart10;
extern uint64_t clock_us;
static inline uint64_t Mono_Ns_Get(void) { return clock_us*1000; }
static inline uint32_t HAL_GetTick(void) { return (uint32_t)(clock_us/1000); }
static inline void Dma_Cache_Invalidate_Rx(const void *p,unsigned n) { (void)p;(void)n; }
static inline void Dma_Cache_Clean_Tx(const void *p,unsigned n) { (void)p;(void)n; }
int HAL_UART_Receive_DMA(UART*,uint8_t*,unsigned);
int HAL_UART_Transmit_DMA(UART*,uint8_t*,unsigned);
void Action_State_Clear(void);
typedef struct { float gyro[3],gravity[3],pos[4],vel[6]; } rl_observation_sample_t;
extern struct control_t { struct { unsigned sample_valid;float last_action[6];rl_observation_sample_t sample; } observation; struct { unsigned ready,run_ok,run_us; } policy;struct { unsigned phase,has_stood,tracking_ms; } recovery; } rl_control;
extern struct action_t { float a[6];unsigned reset_count,last_ok_tick,updated,rl_ready; } action_state;
extern struct rc_t { unsigned online;struct { unsigned strategy,engage; } mode;float vel,yaw,len; } rc_command;
extern struct machine_t { struct { unsigned configured; } rl; } machine_value;
#define machine (&machine_value)
extern unsigned ctrl_fault;
extern struct policy_t { float action[6];unsigned sequence,valid,sample_tick_ms,published_tick_ms,run_us; } mirror_policy_snapshot;
extern struct output_t { float target[6],torque[6];unsigned sequence,policy_sequence,flags,valid; } mirror_output_snapshot;
extern struct imu_t { float quat[4]; } imu_state;
extern struct sample_t { uint64_t cached_ns; } latency_sample_snapshot;
extern uint64_t latency_policy_published_ns;
'''
    HARNESS=r'''
#include <assert.h>
#include <stdio.h>
#include "stub.h"
#include "jetson_uart.c"
uint64_t clock_us=1000,latency_policy_published_ns;
unsigned ctrl_fault;
struct control_t rl_control;
struct action_t action_state;
struct rc_t rc_command;
struct machine_t machine_value={.rl={.configured=1}};
struct policy_t mirror_policy_snapshot;
struct output_t mirror_output_snapshot;
struct imu_t imu_state;
struct sample_t latency_sample_snapshot;
static DMA dma;
UART huart10={.hdmarx=&dma};
static uint8_t sent[384];static unsigned sent_size,writer;
int HAL_UART_Receive_DMA(UART *u,uint8_t *p,unsigned n) { assert(p==rx_dma&&n==RX_BYTES);u->RxState=HAL_UART_STATE_BUSY_RX;dma.left=n;writer=0;return HAL_OK; }
int HAL_UART_Transmit_DMA(UART *u,uint8_t *p,unsigned n) { assert(u->gState==HAL_UART_STATE_READY);memcpy(sent,p,n);sent_size=n;u->gState=2;return HAL_OK; }
void Action_State_Clear(void) { memset(action_state.a,0,sizeof(action_state.a));action_state.updated=action_state.rl_ready=0;action_state.reset_count++;Jetson_Uart_Action_Clear(action_state.reset_count); }
static void complete(void) { huart10.gState=HAL_UART_STATE_READY; }
static void inject(uint8_t *p,unsigned n) { for(unsigned i=0;i<n;i++) { rx_dma[writer]=p[i];writer=(writer+1)%RX_BYTES; }dma.left=RX_BYTES-writer;Jetson_Uart_Process(); }
static void response(uint8_t *p,uint8_t type,int warm) {
 memset(p,0,68);jrl_header(p,type,type==JRL_ACTION?32:4,123,jrl_u32(sent+16),jrl_u32(sent+20),jrl_u64(sent+24));
 if(type==JRL_HELLO) jrl_p32(p+32,JRL_CONTRACT);else jrl_p32(p+56,(unsigned)warm);
}
int main(void) {
 Jetson_Uart_Init();Action_State_Clear();uint8_t p[68];
 Jetson_Uart_Publish();assert(sent_size==260&&!rl_control.policy.ready);
 response(p,JRL_HELLO,0);unsigned n=jrl_finish(p);inject(p,7);assert(!rl_control.policy.ready);inject(p+7,n-7);assert(rl_control.policy.ready);
 rc_command.online=1;rc_command.mode.strategy=CTRL_STRATEGY_RL;rc_command.mode.engage=1;
 rl_control.recovery.phase=RL_RECOVERY_NORMAL;rl_control.recovery.has_stood=1;rl_control.recovery.tracking_ms=500;rl_control.observation.sample_valid=1;
 complete();clock_us=11000;latency_sample_snapshot.cached_ns=10000000;Jetson_Uart_Publish();assert(jrl_u32(sent+32)&JRL_SELECTED);
 response(p,JRL_ACTION,1);n=jrl_finish(p);clock_us=12000;inject(p,n);assert(action_state.rl_ready&&action_state.updated);
 uint32_t ack=mirror_policy_snapshot.sequence,reset=action_state.reset_count;
 for(unsigned i=0;i<5;i++) { clock_us=13000+2000*i;Jetson_Uart_Pd(ack,reset); }
 assert(link.warmup==5&&link.latency_us==3000);
 uint8_t held[384];memcpy(held,tx_dma,sizeof(held));Jetson_Uart_Publish();assert(memcmp(held,tx_dma,sizeof(held))==0&&link.tx_drops==1);
 complete();clock_us=22000;latency_sample_snapshot.cached_ns=21000000;Jetson_Uart_Publish();response(p,JRL_ACTION,0);jrl_pf32(p+32,.25f);n=jrl_finish(p);clock_us=23000;inject(p,n);assert(action_state.a[0]==.25f);
 unsigned last=action_state.last_ok_tick;clock_us=24000;inject(p,n);assert(action_state.last_ok_tick==last);
 Action_State_Clear();clock_us=25000;inject(p,n);assert(!action_state.rl_ready);
 complete();Jetson_Uart_Publish();response(p,JRL_ACTION,1);n=jrl_finish(p);clock_us=40000;inject(p,n);assert(!action_state.rl_ready);
 clock_us=123000;Jetson_Uart_Process();assert(Jetson_Uart_Blocked()&&!rl_control.policy.ready&&!action_state.rl_ready);
 complete();Jetson_Uart_Publish();response(p,JRL_HELLO,0);inject(p,jrl_finish(p));assert(!rl_control.policy.ready);
 rc_command.mode.engage=0;Jetson_Uart_Process();complete();Jetson_Uart_Publish();response(p,JRL_HELLO,0);inject(p,jrl_finish(p));assert(rl_control.policy.ready);
 huart10.RxState=0;Jetson_Uart_Process();assert(!rl_control.policy.ready&&Jetson_Uart_Blocked()&&!action_state.rl_ready);
 puts("actual firmware UART DMA/handshake/acceptance/reset/PD/timeout/rearm checks passed");return 0;
}
'''

    p=argparse.ArgumentParser(check_firmware_bridge.__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cc',required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'stub.h').write_text(STUB)
    for name in ['robot_control.h','robot_state.h','usart.h','dma_cache.h','mono_ns.h']:(a.out/name).write_text('#include "stub.h"\n')
    (a.out/'harness.c').write_text(HARNESS)
    cmd=[a.cc,'-std=c11','-O1','-Wall','-Wextra','-I'+str(a.out),'-Ideployment/H7_RL_ros/imcalib/drivers','-Ideployment/H7_RL_ros/imcalib/common',str(a.out/'harness.c'),'-lm','-o',str(a.out/'check')]
    r=subprocess.run(cmd,capture_output=True,text=True);(a.out/'build.log').write_text(r.stdout+r.stderr);r.check_returncode()
    r=subprocess.run([str(a.out/'check')],capture_output=True,text=True);(a.out/'run.log').write_text(r.stdout+r.stderr);r.check_returncode()
    report=dict(ok=True,scope='actual jetson_uart.c and session/protocol, HAL/clock/RTOS substitutes; no board timing validation')
    (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(r.stdout)


def check_observation():
    """Compare Jetson C++ continuous FIFO vectors against actual read-only H7_RL source."""
    import subprocess
    import numpy as np

    p=argparse.ArgumentParser(check_observation.__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cc',required=True);p.add_argument('--core',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    subprocess.run([str(a.core),str(a.out/'input.bin'),str(a.out/'cpp.bin')],check=True)
    root=Path('deployment/H7_RL');text=(root/'imcalib/config/machine_config.c').read_text();start=text.index('{',text.index('    .rl ='));end=start+1;depth=1
    while depth: depth+=(text[end]=='{')-(text[end]=='}');end+=1
    config=text[start:end]
    harness=r'''
#include <stdio.h>
#include <assert.h>
#include <string.h>
#include "rl_observation.h"
const machine_cfg_t test_machine={.rl=CONFIG};
const machine_cfg_t *const machine=&test_machine;
int main(int argc,char **argv) {
 assert(argc==3);FILE *in=fopen(argv[1],"rb"),*out=fopen(argv[2],"wb");assert(in&&out);
 rl_observation_state_t state={0};float row[26];unsigned n=0;
 while(fread(row,sizeof(row),1,in)==1) {
  if(row[25]) RL_Observation_Reset(&state);
  rl_observation_sample_t sample;memcpy(sample.gyro,row,12);memcpy(sample.gravity,row+3,12);memcpy(sample.pos,row+6,16);memcpy(sample.vel,row+10,24);
  memcpy(state.last_action,row+19,24);rc_command_t cmd={0};cmd.velocity_target=row[16];cmd.yaw_rate_target=row[17];cmd.leg_length_target=row[18];
  rl_recovery_state_t recovery={.phase=RL_RECOVERY_NORMAL};assert(RL_Observation_Build(&state,&machine->rl,&sample,&cmd,&recovery,1));
  assert(fwrite(state.obs,sizeof(state.obs),1,out)==1);assert(fwrite(state.history,sizeof(state.history),1,out)==1);n++;
 }
 assert(n==256);fclose(in);fclose(out);return 0;
}
'''.replace('CONFIG',config)
    (a.out/'actual.c').write_text(harness)
    dirs=sorted({p.parent for p in (root/'imcalib').rglob('*.h')})
    cmd=[a.cc,'-O2','-std=c11']+['-I'+str(d) for d in dirs]+[str(a.out/'actual.c'),str(root/'imcalib/Algorithm/rl/rl_observation.c'),'-lm','-o',str(a.out/'actual')]
    result=subprocess.run(cmd,capture_output=True,text=True);(a.out/'build.log').write_text(result.stdout+result.stderr);result.check_returncode()
    subprocess.run([str(a.out/'actual'),str(a.out/'input.bin'),str(a.out/'actual.bin')],check=True)
    actual=np.fromfile(a.out/'actual.bin',np.float32).reshape(-1,150);cpp=np.fromfile(a.out/'cpp.bin',np.float32).reshape(-1,150)
    np.testing.assert_allclose(cpp,actual,atol=1e-4,rtol=1e-4)
    report=dict(ok=True,frames=len(cpp),max_abs=float(np.max(abs(cpp-actual))),scope='actual H7_RL observation/FIFO vs Jetson C++; no board')
    (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(report)


def check_runtime():
    """Exercise actual C++ CLI/serial/async logger through a PTY; GPU inference alone is a stub."""
    import importlib.util
    import os
    import pty
    import select
    import signal
    import struct
    import subprocess
    import time
    import zlib
    import resource
    import shutil

    ROOT=Path(__file__).resolve().parents[3]
    def frame(kind,session,reset,seq,us,payload=b''):
     b=struct.pack('<4sBBHQIIQ',b'JRL2',2,kind,len(payload),session,reset,seq,us)+payload
     return b+struct.pack('<I',zlib.crc32(b))
    def state(session,reset,seq,us,flags,ack=0,warm=0,accepted=(0.,)*6):
     b=bytearray(224);struct.pack_into('<8I',b,0,flags,0,ack,warm,ack,3000 if ack else 0,1767902,0)
     struct.pack_into('<f',b,52,-1);struct.pack_into('<f',b,104,.22352);struct.pack_into('<f',b,180,1);struct.pack_into('<6f',b,108,*accepted)
     return frame(2,session,reset,seq,us,b)
    def receive(fd,buf,timeout=.1):
     end=time.monotonic()+timeout
     while time.monotonic()<end:
      if select.select([fd],[],[],.01)[0]:
       try:buf.extend(os.read(fd,4096))
       except OSError:continue
      while len(buf)>=8:
       at=buf.find(b'JRL2')
       if at<0:buf.clear();break
       if at:del buf[:at]
       if len(buf)<8:break
       n=struct.unpack_from('<H',buf,6)[0]+36
       if len(buf)<n:break
       p=bytes(buf[:n]);del buf[:n];assert zlib.crc32(p[:-4])==struct.unpack_from('<I',p,n-4)[0]
       return p
     return None

    def case(exe,out,kind):
     master,slave=pty.openpty();port=os.ttyname(slave);log=out/kind
     args=[str(exe),'record' if kind=='record' else 'control','--port',port,'--log-dir',str(log),'--seconds','3']
     if kind!='record':args+=['--engine',str(out/'fake.engine')]
     def limit():
      signal.signal(signal.SIGXFSZ,signal.SIG_IGN);resource.setrlimit(resource.RLIMIT_FSIZE,(4096,4096))
     proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env={**os.environ,"CUDA_CACHE_DISABLE":"1"},preexec_fn=limit if kind=='write_failure' else None)
     buf=bytearray();session=0;ack=0;warm=0;actions=0;stop=False;accepted=(0.,)*6
     try:
      time.sleep(.08)
      for seq in range(1,240):
       if proc.poll() is not None:break
       us=seq*10000;flags=16|(4 if session else 0)
       if session and seq>=4:flags|=3
       if kind=='record':flags=16
       if kind=='invalid_feedback' and actions>=2:flags&=~1
       os.write(master,state(session,1,seq,us,flags,ack,warm,accepted))
       p=receive(master,buf,.025 if kind!='record' else .001)
       if p:
        if kind=='record':raise AssertionError('record mode wrote to serial')
        typ=p[5]
        if typ==1:session=struct.unpack_from('<Q',p,8)[0]
        elif typ==3:
         actions+=1;this=struct.unpack_from('<I',p,20)[0]
         is_warm=struct.unpack_from('<I',p,56)[0]
         if actions==1:assert is_warm==1 and struct.unpack_from('<6f',p,32)==(0.,)*6
         else:assert is_warm==0
         if kind!='missing_ack' or actions==1:ack=this;warm=5;accepted=struct.unpack_from('<6f',p,32)
        elif typ==4:stop=True;break
       if kind=='timeout' and actions>=2:time.sleep(.13);p=receive(master,buf,.2);stop=bool(p and p[5]==4);break
       if kind=='normal' and actions>=8:proc.send_signal(signal.SIGINT);p=receive(master,buf,.2);stop=bool(p and p[5]==4);break
       time.sleep(.005)
      if kind!='record' and not stop:
       tail=receive(master,buf,.2);stop=bool(tail and tail[5]==4)
      stdout,stderr=proc.communicate(timeout=5)
      if kind=='record':assert proc.returncode==0
      else:assert actions>=1 and stop,(kind,actions,stop,stderr)
      if kind in ('timeout','missing_ack','write_failure','invalid_feedback'):assert proc.returncode!=0,(kind,stderr)
      if kind=='normal':assert proc.returncode==0,stderr
      return dict(kind=kind,actions=actions,stop_received=stop,exit=proc.returncode,stderr=stderr)
     finally:
      if proc.poll() is None:proc.kill();proc.wait()
      os.close(master);os.close(slave)

    def main():
     p=argparse.ArgumentParser(check_runtime.__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cxx');p.add_argument('--native-executable',type=Path);p.add_argument('--engine',type=Path);p.add_argument('--no-analysis',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
     if a.native_executable:
      assert a.engine
      exe=a.native_executable
      shutil.copyfile(a.engine,a.out/'fake.engine');shutil.copyfile(str(a.engine)+'.meta',a.out/'fake.engine.meta')
     else:
      assert a.cxx
      exe=a.out/'runtime-check';command=[a.cxx,'-std=c++17','-O1','-pthread','-DJRL_CONFIG_SHA="host-test"','-Ideployment/jetson_rl/src','-Ideployment/H7_RL_ros/imcalib/common','deployment/jetson_rl/src/main.cpp','scripts/agent/jetson_rl/inference_stub.cpp','-o',str(exe)]
      r=subprocess.run(command,capture_output=True,text=True);(a.out/'build.log').write_text(r.stdout+r.stderr);r.check_returncode()
      (a.out/'fake.engine.meta').write_text('test stub only\n')
     results=[case(exe,a.out,kind) for kind in ('normal','timeout','missing_ack','write_failure','invalid_feedback','record')]
     summary=None
     if not a.no_analysis:
      spec=importlib.util.spec_from_file_location('report',ROOT/'deployment/jetson_rl/tools/report.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
      summary=module.analyze(a.out/'normal',a.out/'analysis');assert summary['policy_frames']>=8 and not summary['crc_or_header_errors']
      salvaged=module.analyze(a.out/'write_failure',a.out/'failed-log-analysis');assert not salvaged['complete']
     report=dict(ok=True,scope='actual CLI/serial/logger; '+('native TensorRT' if a.native_executable else 'inference stub')+'; PTY simulated H7, no hardware control',cases=results,report=summary)
     (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

    main()


def check_scope():
    """Audit the allowed firmware delta and verify retained hardware/control sources."""
    import hashlib
    import subprocess

    def old(path):return subprocess.check_output(['git','show','HEAD:'+str(path)])
    from scripts.agent.shared.files import sha256 as sha
    def main():
     p=argparse.ArgumentParser(check_scope.__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--elf',type=Path,required=True);a=p.parse_args()
     root=Path('deployment/H7_RL_ros')
     assert not subprocess.check_output(['git','diff','HEAD','--','deployment/H7_RL'])
     assert not subprocess.check_output(['git','ls-files','--others','--exclude-standard','deployment/H7_RL'])
     config=root/'imcalib/config/machine_config.c'
     assert config.read_bytes()==old(config).replace(b'.wheel_gain = {0.1f, 0.1f},',b'.wheel_gain = {0.045f, 0.045f},')
     preserved=['imcalib/Algorithm/rl_observation.c','imcalib/Algorithm/rl_torque.c','imcalib/drivers/dm.c','imcalib/drivers/dji.c','imcalib/drivers/hi229.c','imcalib/task/rc_command.c']
     for name in preserved:
      path=root/name;assert path.read_bytes()==old(path),name
     for name in ['imcalib/bsp/Vofa_send.c','imcalib/task/task_actuation.c']:
      path=root/name;before=old(path).decode();after=path.read_text()
      if 'Vofa_send' in name:
       assert before[before.index('uint8_t Vofa_Send('):]==after[after.index('uint8_t Vofa_Send('):]
      else:
       expected=before.replace('#include "joint_capture.h"','#include "joint_capture.h"\n#include "jetson_uart.h"').replace('diagnostic.flags |= 0x01u;','diagnostic.flags |= 0x01u;\n                        Jetson_Uart_Pd(diagnostic.policy_sequence, pd_timing.reset_count);')
       assert after==expected,'actuation delta exceeds callback'
     symbols=subprocess.check_output(['/usr/bin/arm-none-eabi-nm',str(a.elf)],text=True)
     assert 'ai_networkzn1_run' not in symbols and 'RL_Policy_Run' not in symbols and 'RL_Policy_Init' not in symbols
     assert 'Jetson_Uart_Process' in symbols and 'RL_Torque_Compute' in symbols
     report=dict(ok=True,H7_RL_unchanged=True,physical_sources_unchanged=True,only_control_parameter_change='wheel_gain 0.1 -> 0.045',usb_packet_body_unchanged=True,actuation_only_pd_trace_callback=True,local_network_absent_from_linked_firmware=True,elf_sha256=sha(a.elf))
     a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

    main()
