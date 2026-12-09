"""Run actual linked ARM PACE2 math/state functions in Unicorn, without hardware.
Requires unicorn and pyelftools. This does not validate CAN/USB or bench behavior.
"""
import argparse
import ctypes
import math
import struct
import sys
import zlib
from pathlib import Path
from elftools.elf.elffile import ELFFile
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
from unicorn.arm_const import (UC_CPU_ARM_CORTEX_M7, UC_ARM_REG_C1_C0_2, UC_ARM_REG_FPEXC,
    UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3, UC_ARM_REG_SP, UC_ARM_REG_LR, UC_ARM_REG_PC)


class State(ctypes.LittleEndianStructure):
    _fields_=[('center',ctypes.c_float*4),('target',ctypes.c_float*4),('raw',ctypes.c_float*4),
              ('begin',ctypes.c_uint64),('elapsed',ctypes.c_uint32),('trial',ctypes.c_uint32),
              ('mask',ctypes.c_uint16), *[(n,ctypes.c_uint8) for n in
              ('next','segment','phase','active','blocked','saturated','reason','pending')]]

class Sample(ctypes.LittleEndianStructure):
    _fields_=[('control_ns',ctypes.c_uint64), *[(n,ctypes.c_uint64*4) for n in ('rx_ns','tx_begin_ns','tx_end_ns')],
              *[(n,ctypes.c_uint32) for n in ('trial','segment','elapsed_us','flags','fault','reason','saturated','dt_us','completed_mask')],
              *[(n,ctypes.c_uint8) for n in ('phase','dataset','band','axis')],
              ('tx_status',ctypes.c_uint8*4),('error',ctypes.c_uint8*4),('sign',ctypes.c_int8*4),
              *[(n,ctypes.c_float*4) for n in ('target','q','dq','raw_nm','request_nm','feedback_nm')],
              ('wheel_nm',ctypes.c_float*2),('geometry',ctypes.c_float*4),('length_reference',ctypes.c_float*2),
              ('auxiliary_nm',ctypes.c_float*4),('quat',ctypes.c_float*4),('kp',ctypes.c_float),('kd',ctypes.c_float),('amplitude_rad',ctypes.c_float)]


def run(axf):
    uc=Uc(UC_ARCH_ARM,UC_MODE_THUMB|UC_MODE_MCLASS)
    uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M7)
    for address,size in [(0x08000000,0x200000),(0x20000000,0x100000),(0x24000000,0x100000),
                         (0x30000000,0x100000),(0x38000000,0x10000),(0xe000e000,0x2000)]:
        uc.mem_map(address,size)
    with axf.open('rb') as f:
        elf=ELFFile(f)
        for seg in elf.iter_segments():
            if seg['p_type']=='PT_LOAD' and seg['p_filesz']:
                uc.mem_write(seg['p_vaddr'],seg.data())
        symbols={s.name:s['st_value'] for s in elf.get_section_by_name('.symtab').iter_symbols()}
    uc.reg_write(UC_ARM_REG_C1_C0_2,0x00f00000)
    uc.reg_write(UC_ARM_REG_FPEXC,0x40000000)
    stop=0x080ff000
    sp=0x200f0000
    state,q,dq,previous,sign,out,extra=0x200e0000,0x200e0100,0x200e0120,0x200e0140,0x200e0160,0x200e0180,0x200e0200
    def call(name,regs,stack=(),engine=None):
        cpu=engine if engine is not None else uc
        cpu.reg_write(UC_ARM_REG_SP,sp)
        cpu.reg_write(UC_ARM_REG_LR,stop|1)
        for reg,v in zip((UC_ARM_REG_R0,UC_ARM_REG_R1,UC_ARM_REG_R2,UC_ARM_REG_R3),regs):
            cpu.reg_write(reg,v)
        if stack:cpu.mem_write(sp,struct.pack('<'+'I'*len(stack),*stack))
        try:
            cpu.emu_start(symbols[name]|1,stop,count=500000)
        except Exception as error:
            pc=cpu.reg_read(UC_ARM_REG_PC)
            nearest=sorted(((addr&~1,n) for n,addr in symbols.items() if (addr&~1)<=pc),reverse=True)[:4]
            raise RuntimeError(f'ARM emulation stopped at {pc:#x}, nearest={nearest}, bytes={bytes(cpu.mem_read(pc,8)).hex()}') from error
        return cpu.reg_read(UC_ARM_REG_R0)
    def read():return State.from_buffer_copy(uc.mem_read(state,ctypes.sizeof(State)))
    uc.mem_write(sign,struct.pack('<6b',1,1,-1,-1,1,-1))
    uc.mem_write(q,struct.pack('<4f',-.6,.6,.6,-.6))
    uc.mem_write(dq,struct.pack('<4f',.1,-.2,.3,-.4))
    uc.mem_write(previous,struct.pack('<4f',1,-2,3,-4))
    uc.mem_write(extra,bytes(16))
    uc.mem_write(state,bytes(ctypes.sizeof(State)))  # same zero-initialized firmware state
    max_wave_error=0.0
    now=1000000
    for segment in range(8):
        assert call('Pace2_Begin',[state,0,now,0],[q,dq,previous,extra])==1
        s=read(); assert s.segment==segment
        for elapsed in [0,4998000,5000000,*range(5050000,25000001,50000),25002000,29998000,30000000]:
            assert call('Pace2_Step',[state,0,now+elapsed,0],[q,dq,sign,extra,out])==1
            s=read()
            x=max(0,min(20,elapsed/1e6-5));e=max(0,min(1,min(x,20-x)/2));w=e**3*(10-15*e+6*e*e)
            a,f0,f1=(.20,1.5,5) if segment<4 else (.20,5,1.5)
            offset=a*w*math.sin(2*math.pi*(f0*x+(f1-f0)*x*x/40))
            for i in range(4):
                expected=s.center[i]+((1 if i<2 else -1)*offset if i==segment%4 else 0)
                max_wave_error=max(max_wave_error,abs(s.target[i]-expected))
            if elapsed==0:
                assert max(abs(a-b) for a,b in zip(struct.unpack('<4f',uc.mem_read(out,16)),(1,-2,3,-4)))<.00002
        assert s.next==segment and s.pending and s.mask==(1<<segment)-1
        call('Pace2_Commit',[state]);s=read()
        assert s.next==segment+1 and s.mask==(1<<(segment+1))-1
        phase=5 if segment==7 else 4
        assert s.phase==phase
        # Waiting does not advance progress or automatically start a chirp.
        call('Pace2_Step',[state,0,now+40000000,0],[q,dq,sign,extra,out])
        assert read().next==segment+1 and read().phase==phase
        now+=50000000
    assert max_wave_error<.00005
    assert read().mask==0xff and call('Pace2_Begin',[state,0,now,0],[q,dq,previous,extra])==0
    uc.mem_write(state,bytes(ctypes.sizeof(State)))
    call('Pace2_Begin',[state,0,now,0],[q,dq,previous,extra])
    uc.mem_write(q,struct.pack('<4f',99,0,0,0))
    assert call('Pace2_Step',[state,0,now+2000,0],[q,dq,sign,extra,out])==0
    assert read().blocked and read().saturated and read().next==0 and read().mask==0
    call('Pace2_Release',[state]);assert not read().blocked and read().next==0
    uc.mem_write(q,struct.pack('<4f',-.6,.6,.6,-.6))
    uc.mem_write(extra,struct.pack('<4f',50,0,0,0))
    assert call('Pace2_Begin',[state,0,now,0],[q,dq,previous,extra])==1
    assert call('Pace2_Step',[state,0,now,0],[q,dq,sign,extra,out])==1
    assert abs(read().raw[0])>40 and abs(struct.unpack('<f',uc.mem_read(out,4))[0]-1)<.00005
    uc.mem_write(extra,struct.pack('<4f',100,0,0,0))
    assert call('Pace2_Step',[state,0,now,0],[q,dq,sign,extra,out])==0
    assert read().saturated and all(x==0 for x in struct.unpack('<4f',uc.mem_read(out,16)))
    print(f'PASS ARM linked functions: 8-segment high-frequency order, 0.20rad waveform (max {max_wave_error:.3g} rad), bumpless PD, manual wait, saturation/retry')
    # Run the actual linked USB encoder and nonblocking queue; only HAL/USB endpoints are stubbed.
    captures=[]
    responses=[1,0]  # busy first, then accepted: the same queued frame must survive.
    def hook(u,address,size,user):
        if address==(symbols['HAL_GetTick']&~1): value=10000
        elif address==(symbols['CDC_Transmit_Ready_HS']&~1): value=1
        elif address==(symbols['CDC_Transmit_HS']&~1):
            captures.append(bytes(u.mem_read(u.reg_read(UC_ARM_REG_R0),u.reg_read(UC_ARM_REG_R1))))
            value=responses.pop(0)
        else:return
        u.reg_write(UC_ARM_REG_R0,value)
        u.reg_write(UC_ARM_REG_PC,u.reg_read(UC_ARM_REG_LR))
    hook_handle=uc.hook_add(UC_HOOK_CODE,hook)
    sample=Sample();sample.control_ns=123456789000;sample.trial=17;sample.segment=6
    sample.elapsed_us=2345000;sample.flags=67;sample.phase=1;sample.dataset=1;sample.band=1;sample.axis=2
    sample.dt_us=2001;sample.completed_mask=63
    sample.kp=20;sample.kd=1;sample.amplitude_rad=.20
    for i in range(4):
        sample.rx_ns[i]=sample.control_ns-1000000-i;sample.tx_begin_ns[i]=sample.control_ns+100+i
        sample.tx_end_ns[i]=sample.control_ns+200+i;sample.error[i]=1
        sample.sign[i]=1 if i<2 else -1
        sample.target[i]=i+.1;sample.q[i]=i+.2;sample.dq[i]=i+.3;sample.raw_nm[i]=i+.4
        sample.request_nm[i]=i+.5;sample.feedback_nm[i]=i+.6;sample.auxiliary_nm[i]=i+.7
        sample.quat[i]=i+.8;sample.geometry[i]=i+.9
    sample.length_reference[0]=.11;sample.length_reference[1]=.22
    uc.mem_write(0x200e0400,bytes(sample))
    call('Jetson_Usb_Record_Pace2',[0x200e0400])
    call('Usb_Pump',[]);call('Usb_Pump',[]);call('Usb_Pump',[])
    assert len(captures)==2 and captures[0]==captures[1], 'USB busy lost or changed frame'
    frame=captures[0]
    assert len(frame)==376 and frame[:6]==b'JRL2\x02\x19'
    assert zlib.crc32(frame[:-4])==struct.unpack('<I',frame[-4:])[0]
    sys.path.insert(0,str(Path(__file__).parent/'jetson'))
    from export_pace2 import decode
    r=decode(frame[32:-4],17,1,sample.control_ns//1000)
    assert r['segment']==6 and r['completed_mask']==63 and r['actual_dt_us']==2001
    assert r['kp']==20 and r['kd']==1 and r['limit_nm']==40
    assert r['layout']==2026120606 and abs(r['amplitude_rad']-.20)<1e-6
    assert r['dataset']==1 and r['sweep_direction']=='reverse'
    for i,h in enumerate(('lf','lr','rf','rr')):
        for field,name in [('target_fw_rad','target'),('angle_fw_rad','q'),('velocity_fw_rad_s','dq'),
                           ('raw_pd_fw_nm','raw_nm'),('request_fw_nm','request_nm'),('feedback_fw_nm','feedback_nm'),('auxiliary_nm','auxiliary_nm')]:
            assert r[f'{field}_{h}']==getattr(sample,name)[i]
        assert r[f'feedback_rx_ns_{h}']==sample.rx_ns[i]
        assert r[f'submit_begin_ns_{h}']==sample.tx_begin_ns[i]
        assert r[f'submit_end_ns_{h}']==sample.tx_end_ns[i]
        assert r[f'model_sign_{h}']==sample.sign[i]
    uc.hook_del(hook_handle)
    print('PASS actual ARM USB queue/encoder -> Python decoder: 376B, CRC, amplitude/fields, busy retry without dequeue')
    assert not any(n.startswith('Joint_Sysid_') for n in symbols), 'legacy identification still linked'
    bus_state=[0]
    def bus_hook(u,address,size,user):
        u.reg_write(UC_ARM_REG_R0,bus_state[0])
        u.reg_write(UC_ARM_REG_PC,u.reg_read(UC_ARM_REG_LR))
    at=symbols['Can_Bus_State']&~1
    handle=uc.hook_add(UC_HOOK_CODE,bus_hook,begin=at,end=at)
    for bus in (0,1,2):
        bus_state[0]=bus
        for strategy in (0,1,2,6):
            for raw in range(32):
                assert call('Control_Qualified_Fault',[raw,strategy])==(raw if bus==1 else raw&~8)
    uc.hook_del(handle)
    print('PASS shared CAN fault qualification across strategies; no legacy SYSID linked')
    from pace2_arm_control_check import check_control
    check_control(uc,symbols,call,axf,Sample)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('axf',type=Path)
    run(p.parse_args().axf)
