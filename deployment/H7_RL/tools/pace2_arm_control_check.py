"""Linked v4 control tests, with time/USB endpoint stubs and ideal feedback fixtures.
The DP-capable Thumb emulator is a numeric/logic substitute, not a physical stability test.
"""
import ctypes
import struct
import math
from elftools.elf.elffile import ELFFile
from unicorn import Uc, UC_HOOK_CODE, UC_ARCH_ARM, UC_MODE_THUMB
from unicorn.arm_const import (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_PC, UC_ARM_REG_LR,
    UC_ARM_REG_S0, UC_CPU_ARM_MAX, UC_ARM_REG_C1_C0_2, UC_ARM_REG_FPEXC)


def check_control(original, symbols, original_call, axf, sample_type):
    # The M7 emulator lacks the linked library's VMOV.F64, used by force mapping and IK.
    # Generic instruction model supports both DP VMOV.F64 and M7 FPv5 VSELEQ.F32.
    uc=Uc(UC_ARCH_ARM,UC_MODE_THUMB);uc.ctl_set_cpu_model(UC_CPU_ARM_MAX)
    for low,high,perm in original.mem_regions():
        uc.mem_map(low,high-low+1,perm);uc.mem_write(low,bytes(original.mem_read(low,high-low+1)))
    uc.reg_write(UC_ARM_REG_C1_C0_2,0x00f00000);uc.reg_write(UC_ARM_REG_FPEXC,0x40000000)
    def call(name,regs,stack=()):return original_call(name,regs,stack,engine=uc)
    stream=axf.open('rb');elf=ELFFile(stream);dwarf=elf.get_dwarf_info();types={}
    for cu in dwarf.iter_CUs():
        for die in cu.iter_DIEs():
            if die.tag=='DW_TAG_typedef' and 'DW_AT_name' in die.attributes:
                types[die.attributes['DW_AT_name'].value.decode()]=die
    def resolve(die):
        while die.tag in ('DW_TAG_typedef','DW_TAG_const_type','DW_TAG_volatile_type'):
            die=die.get_DIE_from_attribute('DW_AT_type')
        return die
    def field(type_name,path):
        die=resolve(types[type_name]);total=0
        for part in path.split('.'):
            member=next(c for c in die.iter_children() if c.tag=='DW_TAG_member' and c.attributes['DW_AT_name'].value.decode()==part)
            loc=member.attributes['DW_AT_data_member_location'].value
            if isinstance(loc,list):
                from elftools.dwarf.dwarf_expr import DWARFExprParser
                expr=DWARFExprParser(dwarf.structs).parse_expr(loc)
                assert len(expr)==1 and expr[0].op_name=='DW_OP_plus_uconst';loc=expr[0].args[0]
            total+=loc;die=resolve(member.get_DIE_from_attribute('DW_AT_type'))
        return total,die
    frame,torque,dispatch,target,posebuf,remote=0x200d0000,0x200d2000,0x200d2200,0x200d2800,0x200d2900,0x200d5000
    size=resolve(types['control_frame_t']).attributes['DW_AT_byte_size'].value
    assert size<0x2000;uc.mem_write(frame,bytes(size))
    def addr(path):return frame+field('control_frame_t',path)[0]
    def put(path,fmt,*v):uc.mem_write(addr(path),struct.pack('<'+fmt,*v))
    def getf(path):return struct.unpack('<f',uc.mem_read(addr(path),4))[0]
    def byte(name,v):uc.mem_write(symbols[name],bytes([v]))
    def gfloat(name,values):uc.mem_write(symbols[name],struct.pack('<'+'f'*len(values),*values))
    def clear_torque():uc.mem_write(torque,bytes(28))
    def set_q(q):
        put('motor_pos','4f',*q);put('motor_vel','4f',0,0,0,0)
        for i,side in enumerate(('left','right')):
            put(side+'.config.lu','f',.21);put(side+'.config.lg','f',.25)
            put(side+'.input.hip_f','f',math.pi+q[2*i]);put(side+'.input.hip_b','f',q[2*i+1])
            put(side+'.input.d_hip_f','f',0);put(side+'.input.d_hip_b','f',0)
            assert call('Leg_Solve',[addr(side)])==1
    def goal_q(length=.255,swing=0):
        uc.mem_write(posebuf,struct.pack('<2f',length,swing));q=[]
        for side in ('left','right'):
            assert call('Leg_Target_Solve',[addr(side),posebuf,target])==1
            qf,qb=struct.unpack('<2f',uc.mem_read(target,8))
            q.extend((qf-math.pi,qb))
        return q
    recorded=(-.9453584,.5751448,-.9302100,.5281659)
    set_q(recorded)
    long_goal=goal_q(.40);set_q(long_goal)
    assert abs(getf('left.output.virtual_leg_length')-.40)<.0001
    set_q(recorded);pose_goal=goal_q()
    put('motor_valid','B',1);put('joint_ready','B',1);put('drive_permit','B',1)
    put('nonfallen_drive_permit','B',1);put('rc.online','B',1)
    put('imu.quat','4f',1,0,0,0)
    put('imu.online','B',1);put('imu.pitch_world_valid','B',1)
    byte('torque_output_enabled',1);byte('output_debug_dm_sent',1);byte('output_debug_dji_sent',1)
    gfloat('output_dm_torque_nm',(0,0,0,0));gfloat('output_wheel_torque_nm',(0,0))
    clock=[1000000000];records=[];last_compensation=[0.0]*4
    def hook(u,address,size,user):
        if address==(symbols['Mono_Ns_Get']&~1):
            u.reg_write(UC_ARM_REG_R0,clock[0]&0xffffffff);u.reg_write(UC_ARM_REG_R1,clock[0]>>32)
        elif address==(symbols['Dm_Torque_Trace_Read']&~1):
            u.mem_write(u.reg_read(UC_ARM_REG_R0),struct.pack('<QQB7x',clock[0]+5,clock[0]+10,0)*4)
        elif address==(symbols['Jetson_Usb_Record_Pace2']&~1):
            records.append(sample_type.from_buffer_copy(u.mem_read(u.reg_read(UC_ARM_REG_R0),ctypes.sizeof(sample_type))))
        else:return
        u.reg_write(UC_ARM_REG_PC,u.reg_read(UC_ARM_REG_LR))
    handle=uc.hook_add(UC_HOOK_CODE,hook)
    def mode(strategy):
        put('rc.s1','B',2 if strategy==2 else 3);put('rc.s2','B',1)
        _,kind=field('control_frame_t','rc.mode.strategy');n=kind.attributes['DW_AT_byte_size'].value
        put('rc.mode.strategy',{1:'B',2:'H',4:'I'}[n],strategy)
        put('rc.mode.rc_enable','B',int(strategy!=2));put('rc.mode.engage','B',int(strategy!=2))
        call('Pace2_Mode_Update',[frame,strategy])
    def forward(v):put('rc.pace2_forward_active','B',v)
    def tick(delta=2000000,valid=True,age_us=1000):
        clock[0]+=delta;put('now_ms','I',clock[0]//1000000)
        put('joint_rx_ns','4Q',*([clock[0]-age_us*1000]*4))
        put('drive_permit','B',int(valid));put('joint_ready','B',int(valid))
        clear_torque()
        if call('Pace2_Is_Preparing',[]):
            call('Control_Model_Prepare',[frame]);call('Compute_Compensation',[frame,torque])
        last_compensation[:]=struct.unpack('<4f',uc.mem_read(torque,16))
        uc.mem_write(dispatch,b'\x01');call('Pace2_Control_Update',[frame,torque,dispatch])
        out=struct.unpack('<6fB3x',uc.mem_read(torque,28))
        if uc.mem_read(dispatch,1)==b'\x00':return out,None
        gfloat('output_dm_torque_nm',out[:4]);gfloat('output_wheel_torque_nm',out[4:6])
        call('Pace2_Record',[frame,torque]);return out,records[-1]
    def leave():
        mode(2);clear_torque();call('Pace2_Record',[frame,torque])
    def ready_from_entry():
        leave();mode(6);forward(0)
        tick();tick()
        set_q(pose_goal)
        tick(delta=3000000000);out,s=tick(delta=302000000)
        assert out[-1] and s.phase==8 and s.trial>=0 and not s.flags&1
        return out,s
    def start_from_ready():
        forward(0);tick();forward(1);out,s=tick()
        assert out[-1] and s.phase==1 and s.flags&1
        return out,s
    # Reset with MID/UP selected cannot start before a deliberate DOWN has been seen.
    mode(6);out,s=tick();assert not out[-1] and s.phase==6 and s.reason==6
    leave();mode(6)
    out,s=tick(valid=False);assert not out[-1] and not s.flags&1
    tick();out,s=tick();assert out[-1] and s.phase==0 and s.trial==0 and s.kp==60 and s.kd==2
    # At three seconds, a plant that has not moved must keep preparing, not falsely ready.
    forward(1);set_q(goal_q(.275));out,s=tick(delta=3000000000)
    assert out[-1] and s.phase==0 and not s.flags&1 and max(abs(s.geometry[i]-.255) for i in (0,2))>.010
    assert max(abs(x-.255) for x in s.length_reference)<.00001
    # The observed v4 plateau must now receive actual virtual-length correction during PREP.
    for side_i,side in enumerate(('left','right')):
        matrix=struct.unpack('<4f',uc.mem_read(addr(side+'.output.force_map'),16))
        expected_force=2200*(s.length_reference[side_i]-s.geometry[2*side_i])
        for j,jac in enumerate((matrix[0],matrix[2])):
            i=2*side_i+j
            assert abs(s.auxiliary_nm[i]-(last_compensation[i]+jac*expected_force))<.0002
    assert max(abs(a-b) for a,b in zip(s.auxiliary_nm,last_compensation))>1
    assert max(abs(a-b) for a,b in zip(s.target,pose_goal))<.00001
    # Ideal goal feedback verifies numerical geometry and readiness logic, not dynamics.
    set_q(pose_goal);tick();out,s=tick(delta=302000000)
    assert s.phase==8 and not s.flags&1 and max(abs(s.geometry[i]-.255) for i in (0,2))<.0001
    assert s.trial==0  # held early forward is not queued for later automatic start
    previous=out[:4]
    forward(0);tick();forward(1);out,s=tick()
    assert s.phase==1 and s.trial==1 and s.segment==0 and s.elapsed_us==0
    assert s.kp==20 and s.kd==1 and out[4:6]==(0,0)
    assert max(abs(a-b) for a,b in zip(out[:4],previous))<.0002
    begin=clock[0]
    forward(0);tick(delta=1000000000);forward(1);out,s=tick()
    assert s.trial==1 and s.segment==0 and s.elapsed_us>=1000000
    # Length error >10mm must correct, not act as a withdrawal threshold.
    set_q(goal_q(.280));out,s=tick()
    assert out[-1] and s.phase==1 and s.reason==0 and max(abs(s.geometry[i]-.255) for i in (0,2))>.010
    assert any(abs(x)>.01 for x in s.auxiliary_nm)
    assert max(abs(a-(b+c)) for a,b,c in zip(out[:4],s.raw_nm,s.auxiliary_nm))<.0002
    set_q(pose_goal)
    out,s=tick(delta=30000000000-(clock[0]-begin))
    assert s.phase==4 and s.completed_mask==1 and s.trial==1
    out,s=tick();assert s.phase==4 and s.trial==1  # held forward does not auto-advance
    forward(0);tick();forward(1);out,s=tick()
    assert s.phase==1 and s.segment==1 and s.trial==2
    forward(0);tick();forward(1);out,s=tick()
    assert s.segment==1 and s.trial==2 and s.elapsed_us>0
    # Mathematical/feedback validity and transmission errors still lock safely.
    put('left.output.valid','B',0);out,s=tick();assert not out[-1] and s.reason==3
    set_q(pose_goal);out,s=tick();assert not out[-1] and s.phase==6
    ready_from_entry();start_from_ready();out,s=tick(age_us=201000);assert not out[-1] and s.reason==2
    ready_from_entry();start_from_ready();out,s=tick(valid=False);assert not out[-1] and s.reason==2
    ready_from_entry();start_from_ready();byte('output_debug_dm_sent',0)
    out,s=tick();assert s.phase==6 and s.reason==1
    byte('output_debug_dm_sent',1);out,s=tick();assert not out[-1]
    ready_from_entry();start_from_ready();byte('output_debug_dji_sent',0)
    out,s=tick();assert s.phase==6 and s.reason==1
    byte('output_debug_dji_sent',1);out,s=tick();assert not out[-1]
    ready_from_entry();start_from_ready();uc.mem_write(symbols['pace2_drops'],struct.pack('<I',1))
    out,s=tick();assert not out[-1] and s.phase==6 and s.reason==1
    # Exact single-stick decode: ch3 forward works without the old right-stick combination.
    remote_size=resolve(types['dr16_t']).attributes['DW_AT_byte_size'].value
    uc.mem_write(remote,bytes(remote_size))
    for name,fmt,value in [('online','B',1),('s1','B',3),('s2','B',1),('ch3','h',400),('ch0','h',0)]:
        uc.mem_write(remote+field('dr16_t',name)[0],struct.pack('<'+fmt,value))
    uc.reg_write(UC_ARM_REG_S0,struct.unpack('<I',struct.pack('<f',.001))[0])
    call('Rc_Command_Update',[addr('rc'),remote])
    assert uc.mem_read(addr('rc.pace2_forward_active'),1)==b'\x01'
    assert uc.mem_read(addr('rc.jump_sticks_active'),1)==b'\x00'
    uc.hook_del(handle);stream.close()
    print('PASS linked v5 control: PREP length PD at observed 0.275m plateau, smooth length references, READY, single-forward decode, no running restart, manual next, 10mm non-withdrawal, torque sum, fault/HAL/drop locks')
