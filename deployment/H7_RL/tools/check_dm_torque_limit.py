# Fixed40Nm audit; optional native C execution via --cc
from pathlib import Path
import argparse,re,math,subprocess,tempfile
root=Path(__file__).resolve().parents[1]
def read(p):return (root/p).read_text(encoding='utf-8-sig')
def require(ok,msg):
    if not ok:raise SystemExit('FAIL: '+msg)
def extract(text,signature):
    start=text.index(signature);brace=text.index('{',start);depth=1;i=brace+1
    while depth:
        depth+=(text[i]=='{')-(text[i]=='}');i+=1
    return text[start:i]
p=argparse.ArgumentParser();p.add_argument('--cc',nargs='+');args=p.parse_args()
cfg=read('imcalib/config/machine_config.h');mc=read('imcalib/config/machine_config.c');driver=read('imcalib/drivers/dm.c');can=read('imcalib/bsp/can_bus.c');gate=read('imcalib/task/control/inc/control_torque_gate.h')
require(re.search(r'^#define MACHINE_DM_OUTPUT_LIMIT_NM\s+40\s*$',cfg,re.M),'fixed constant40')
require('.dm_trq_clamp = MACHINE_DM_OUTPUT_LIMIT_NM' in mc,'configuration must use fixed constant')
require('.leg_torque_limit = MACHINE_DM_OUTPUT_LIMIT_NM' in mc,'RL hip limit must use fixed40')
for name,text in [('gate',gate),('driver',driver)]:require('const float limit = (float)MACHINE_DM_OUTPUT_LIMIT_NM;' in text,name+' final limit is fixed')
require('if (!Dm_Torque_Frame_Allowed(hfdcan,can_id,data,len)) { return HAL_ERROR; }' in can,'CAN boundary guard missing')
require(can.index('Dm_Torque_Frame_Allowed(hfdcan,can_id,data,len)')<can.index('status = HAL_FDCAN_AddMessageToTxFifoQ'),'CAN guard ordering')
require('ceilf((range-(float)MACHINE_DM_OUTPUT_LIMIT_NM)' in driver and 'floorf((range+(float)MACHINE_DM_OUTPUT_LIMIT_NM)' in driver,'inward encoding bounds')
require('.dm_trq_max = MACHINE_DM_OUTPUT_LIMIT_NM' in mc,'protocol must use fixed40')
# One HAL transmission entry, guarded above. Any new direct HAL call in another module fails review.
for folder in ['imcalib','Core','USB_DEVICE']:
 for f in (root/folder).rglob('*.c'):
  if f.name!='can_bus.c':require('HAL_FDCAN_AddMessageToTxFifoQ(' not in f.read_text(encoding='utf-8-sig'),str(f)+' bypasses guarded CAN boundary')
lo=0;hi=4095
require(all(abs(-40+80*max(lo,min(hi,n))/4095)<=40 for n in range(4096)),'encoded bound')
print('PASS static boundary chain; raw safe range',lo,hi,'decodes',-40+80*lo/4095,-40+80*hi/4095)
if args.cc:
 source='''#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <assert.h>
#include <stdio.h>
#define MACHINE_DM_OUTPUT_LIMIT_NM 40
#define DM_MIT_FIELD_MAX 4095u
#define DM_MOTOR_NUM 4
#define DJI_MOTOR_NUM 2
#define FAULT_NONE 0
#define CTRL_STRATEGY_RL 0
#define CTRL_STRATEGY_JOINT_SYSID 5
#define DM_CMD_CLEAR_ERROR 0xfb
#define DM_CMD_ENABLE 0xfc
#define DM_CMD_DISABLE 0xfd
#define DM_CMD_SET_ZERO 0xfe
#define HAL_OK 0
#define HAL_ERROR 1
typedef int HAL_StatusTypeDef;typedef void FDCAN_HandleTypeDef;typedef int ctrl_strategy_t;
typedef struct{float dm[4],dji[2];uint8_t valid;}torque_output_t;
typedef struct{uint8_t drive_permit;}control_frame_t;
static struct{struct{float dm_trq_max,dm_trq_clamp;uint8_t dm_bus[4];}hip;} task_cfg={{40,99,{1,1,1,1}}};
#define machine (&task_cfg)
typedef struct{uint32_t control_id;}dm_motor_config_t;
static dm_motor_config_t dm_motor_config[4]={{1},{3},{2},{4}};
static uint8_t packet[8];static unsigned sent;
FDCAN_HandleTypeDef *Can_Bus_Handle(uint8_t b){return (void*)(uintptr_t)b;}
'''
 source+=extract(driver,'float Dm_Uint_To_Float(')+'\n'
 source+=extract(driver,'bool Dm_Torque_Frame_Allowed(')+'\n'
 source+='''HAL_StatusTypeDef Can_Bus_Transmit(FDCAN_HandleTypeDef*h,uint32_t id,const uint8_t*d,uint8_t len){assert(Dm_Torque_Frame_Allowed(h,id,d,len));memcpy(packet,d,len);sent++;return HAL_OK;}
'''
 source+=extract(driver,'HAL_StatusTypeDef Dm_Mit_Control(')+'\n'
 source+=extract(gate,'static inline uint8_t Control_Torque_Gate(')+'\n'
 source+='''int main(void){
 for(unsigned motor=0;motor<4;motor++)for(unsigned raw=0;raw<4096;raw++){
  assert(Dm_Mit_Control(motor,0,0,0,0,raw)==HAL_OK);
  unsigned encoded=((packet[6]&15)<<8)|packet[7];float value=Dm_Uint_To_Float(encoded,-40,40,12);assert(value>=-40&&value<=40);
  uint8_t d[8]={0};d[6]=(raw>>8)&15;d[7]=raw&255;float requested=Dm_Uint_To_Float(raw,-40,40,12);
  assert(Dm_Torque_Frame_Allowed(Can_Bus_Handle(1),dm_motor_config[motor].control_id,d,8)==(fabsf(requested)<=40));
 }
 assert(Dm_Mit_Control(0,0,0,1,0,2048)==HAL_ERROR);assert(Dm_Mit_Control(0,0,0,0,1,2048)==HAL_ERROR);
 for(unsigned c=0xfb;c<=0xfe;c++){uint8_t d[8];memset(d,255,8);d[7]=c;assert(Dm_Torque_Frame_Allowed(Can_Bus_Handle(1),1,d,8));}
 uint8_t d[8]={0};d[4]=1;assert(!Dm_Torque_Frame_Allowed(Can_Bus_Handle(1),1,d,8));assert(!Dm_Torque_Frame_Allowed(Can_Bus_Handle(1),1,0,8));
 assert(Dm_Torque_Frame_Allowed(Can_Bus_Handle(3),0x200,d,8));
 for(int mode=0;mode<8;mode++){
  torque_output_t out={{-100,-40,40,100},{1,2},1};control_frame_t frame={1};assert(!Control_Torque_Gate(&out,&frame,mode,0,1,1));assert(out.dm[0]==-40&&out.dm[1]==-40&&out.dm[2]==40&&out.dm[3]==40);
  out.dm[0]=NAN;assert(Control_Torque_Gate(&out,&frame,mode,0,1,1));for(int i=0;i<4;i++)assert(out.dm[i]==0);
 }
 puts("PASS actual C: 4 motors x4096 raw inputs, all strategies, protocol bypass rejection, commands, NaN withdrawal");}
'''
 with tempfile.TemporaryDirectory(prefix='dm40_') as td:
  f=Path(td)/'test.c';exe=Path(td)/'test.exe';f.write_text(source,encoding='utf-8');subprocess.run(args.cc+[str(f),'-o',str(exe)],check=True);subprocess.run([str(exe)],check=True)
