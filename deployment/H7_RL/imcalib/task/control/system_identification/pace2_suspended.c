/* PACE2台架编排。只接收统一遥控解码，纯PD数学在pace2_process；不改标定。 */
#include "pace2_suspended.h"
#include "pace2_process.h"
#include "pace2_types.h"
#include "robot_state.h"
#include "control_fault.h"
#include "jetson_usb.h"
#include "mono_ns.h"
#include "dm.h"
#include "pid.h"
#include <math.h>
#include <string.h>

static pace2_process_t state;
static pace2_prepare_t preparation;
static uint8_t selected, off_seen, forward_previous, forward_pending, preparation_applied, exit_pending, ready;
static uint32_t last_ms, dt_us, drop_baseline;
static uint64_t control_ns, last_control_ns;
static float pose_errors[2];
static robot_pid_t length_pd[2];
static uint8_t length_pd_initialized;
static float auxiliary_nm[4]; /* 正式段为腿长PD矩；准备段为现有补偿矩。 */
static float prepare_length_start[2],length_reference[2];

static uint8_t Length_PD_Torque(const control_frame_t *f, const float reference[2], float output[4])
{
    const leg_state_t *legs[2]={&f->left,&f->right};
    if(!length_pd_initialized) {
        memset(length_pd,0,sizeof(length_pd));
        for(uint8_t i=0u;i<2u;i++) {
            const machine_pid_cfg_t *cfg=&machine->lqr.pd.leg_len[i];
            PID_struct_init(&length_pd[i],POSITION_PID,cfg->max_output,0.0f,cfg->kp,0.0f,cfg->kd*MACHINE_LQR_DT);
        }
        length_pd_initialized=1u;
    }
    for(uint8_t i=0u;i<2u;i++) {
        const leg_output_t *leg=&legs[i]->output;
        if(!isfinite(leg->virtual_leg_length) || !isfinite(leg->d_virtual_leg_length)) return 0u;
        PID_PD_Velocity_Update(&length_pd[i],leg->virtual_leg_length,reference[i],leg->d_virtual_leg_length);
        if(!isfinite(length_pd[i].pout) || !isfinite(length_pd[i].dout) ||
           !Leg_Force_Map_Forward(legs[i],length_pd[i].position_mode_output,0.0f,&output[2u*i])) return 0u;
        if(!isfinite(output[2u*i]) || !isfinite(output[2u*i+1u])) return 0u;
    }
    return 1u;
}
/* 不把训练XML的膝角range直接作为实机启停条件；几何有效性沿用共享解算。
 * 原有0.14m下界保留供本次撤力路径审计，控制目标上限不作实测几何上限。 */
static uint8_t Geometry_OK(const leg_state_t *leg)
{
    return (uint8_t)(leg->output.valid && isfinite(leg->output.virtual_leg_length) &&
        leg->output.virtual_leg_length>=0.14f);
}

uint8_t Pace2_Is_Preparing(void) { return (uint8_t)(!state.pd_active && !state.blocked && state.next_segment<PACE2_SEGMENTS); }
uint8_t Pace2_Record_Pending(void) { return (uint8_t)(selected || exit_pending); }

void Pace2_Mode_Update(const control_frame_t *f, ctrl_strategy_t strategy)
{
    if(f->rc.online && f->rc.s1==DR16_SW_DOWN) {
        off_seen=1u;
        if(!selected && !exit_pending) { Pace2_Release(&state);memset(&preparation,0,sizeof(preparation)); }
    }
    if(strategy==CTRL_STRATEGY_PACE2) {
        if(!selected) {
            selected=1u; last_ms=f->now_ms-2u; last_control_ns=0u;
            Dm_Torque_Trace_Enable(1u);
            memset(&preparation,0,sizeof(preparation));
            forward_previous=f->rc.pace2_forward_active;forward_pending=0u;
            length_pd_initialized=0u;memset(auxiliary_nm,0,sizeof(auxiliary_nm));
            preparation_applied=0u; drop_baseline=Jetson_Usb_Pace2_Drops();
            if(!off_seen) Pace2_Abort(&state,PACE2_NOT_READY);
            off_seen=0u;
        }
    } else if(selected) {
        selected=0u; exit_pending=1u; ready=0u;
        state.phase=PACE2_EXIT; state.reason=PACE2_EXITED;
        control_ns=Mono_Ns_Get();
    }
}

void Pace2_Control_Update(const control_frame_t *f, torque_output_t *t, uint8_t *dispatch)
{
    uint64_t now=Mono_Ns_Get();
    const uint8_t edge=(uint8_t)(f->rc.pace2_forward_active && !forward_previous);
    const uint8_t submitted=(uint8_t)(output_debug_dm_sent && output_debug_dji_sent &&
        output_wheel_torque_nm[0]==0.0f && output_wheel_torque_nm[1]==0.0f);
    uint8_t was_blocked=state.blocked;
    uint8_t length_computed=0u;
    uint8_t tick=(uint8_t)((uint32_t)(f->now_ms-last_ms)>=PACE2_PD_US/1000u);
    uint8_t inputs=(uint8_t)(f->drive_permit && f->joint_ready && f->motor_valid && f->rc.online &&
        torque_output_enabled && Control_Qualified_Fault(ctrl_fault,CTRL_STRATEGY_PACE2)==FAULT_NONE);
    /* 未到位或正式段未结束时的前推不排队；按住不会在段尾自动触发。 */
    if(edge && (state.phase==PACE2_READY || state.phase==PACE2_WAIT)) forward_pending=1u;
    forward_previous=f->rc.pace2_forward_active;
    t->dji[0]=0.0f; t->dji[1]=0.0f;
    ready=0u;
    if(!preparation.started && !state.pd_active) {
        length_reference[0]=f->left.output.virtual_leg_length;
        length_reference[1]=f->right.output.virtual_leg_length;
    }
    memset(auxiliary_nm,0,sizeof(auxiliary_nm));
    if(f->left.output.valid && f->right.output.valid) {
        pose_errors[0]=fmaxf(fabsf(f->left.output.virtual_leg_length-PACE2_PREP_LENGTH_M),fabsf(f->right.output.virtual_leg_length-PACE2_PREP_LENGTH_M));
        pose_errors[1]=fmaxf(fabsf(Angle_Wrap_Pi(f->left.output.virtual_leg_angle-PACE2_PREP_SWING_RAD)),fabsf(Angle_Wrap_Pi(f->right.output.virtual_leg_angle-PACE2_PREP_SWING_RAD)));
    } else { pose_errors[0]=NAN;pose_errors[1]=NAN; }
    for(uint8_t i=0u;i<4u;i++) {
        if(!isfinite(f->motor_pos[i]) || !isfinite(f->motor_vel[i]) || !isfinite(f->joint_torque[i])) inputs=0u;
        /* 沿用本车反馈失效口径；实际反馈龄逐拍保存供训练侧筛选。 */
        if(!f->joint_rx_ns[i] || now<f->joint_rx_ns[i] ||
           now-f->joint_rx_ns[i]>(uint64_t)MACHINE_DM_OFFLINE_MS*1000000u) inputs=0u;
    }
    if((state.pd_active || preparation.started) && !inputs) Pace2_Abort(&state,PACE2_STALE);
    if(inputs) {
        const uint8_t left_ok=Geometry_OK(&f->left);
        const uint8_t right_ok=Geometry_OK(&f->right);
        if(!left_ok || !right_ok) Pace2_Abort(&state,PACE2_GEOMETRY);
    }
    if(Jetson_Usb_Pace2_Drops()!=drop_baseline && (state.pd_active || preparation.started)) Pace2_Abort(&state,PACE2_INPUT);
    if(!inputs || state.blocked) {
        Torque_Output_Clear(t);
        /* 失效第一次立即发零；锁止后仍保持500Hz故障记录。 */
        if(!was_blocked && state.blocked) tick=1u;
    }
    if(!tick) { *dispatch=0u; return; }
    last_ms=f->now_ms;
    control_ns=now;
    dt_us=last_control_ns ? (uint32_t)((now-last_control_ns)/1000u):0u;
    last_control_ns=now;
    if(!inputs || state.blocked) { forward_pending=0u;return; }
    if(state.next_segment>=PACE2_SEGMENTS && !state.pd_active) { Torque_Output_Clear(t); return; }
    if(!state.pd_active) {
        float ff[4],goal[4],previous[4],length_nm[4];
        uint8_t prep_length_computed=0u;
        const float pose[2]={PACE2_PREP_LENGTH_M,PACE2_PREP_SWING_RAD};
        if(!t->valid) {
            if(preparation.started) Pace2_Abort(&state,PACE2_INPUT);
            Torque_Output_Clear(t);forward_pending=0u;return;
        }
        memcpy(ff,t->dm,sizeof(ff));
        memcpy(auxiliary_nm,ff,sizeof(auxiliary_nm));
        if(!preparation.started && preparation_applied && submitted) {
            const leg_state_t *legs[2]={&f->left,&f->right};
            for(uint8_t side=0u;side<2u;side++) {
                leg_input_t target;
                if(!Leg_Target_Solve(legs[side],pose,&target)) {
                    Pace2_Abort(&state,PACE2_GEOMETRY);Torque_Output_Clear(t);forward_pending=0u;return;
                }
                goal[2u*side]=f->motor_pos[2u*side]+(target.hip_f-legs[side]->input.hip_f);
                goal[2u*side+1u]=f->motor_pos[2u*side+1u]+(target.hip_b-legs[side]->input.hip_b);
            }
            prepare_length_start[0]=f->left.output.virtual_leg_length;
            prepare_length_start[1]=f->right.output.virtual_leg_length;
            length_reference[0]=prepare_length_start[0];length_reference[1]=prepare_length_start[1];
            if(!Length_PD_Torque(f,length_reference,length_nm)) {
                Pace2_Abort(&state,PACE2_GEOMETRY);Torque_Output_Clear(t);forward_pending=0u;return;
            }
            prep_length_computed=1u;
            for(uint8_t i=0u;i<4u;i++) ff[i]+=length_nm[i];
            for(uint8_t i=0u;i<4u;i++) previous[i]=output_dm_torque_nm[i];
            if(!Pace2_Prepare_Begin(&preparation,now/1000u,f->motor_pos,f->motor_vel,previous,ff,goal))
                Pace2_Abort(&state,PACE2_INPUT);
        }
        if(preparation.started && !state.blocked) {
            float u=fminf((float)(now/1000u-preparation.begin_us)/(float)PACE2_PREP_MOVE_US,1.0f);
            float w=u*u*u*(10.0f-15.0f*u+6.0f*u*u);
            for(uint8_t i=0u;i<2u;i++) length_reference[i]=prepare_length_start[i]+w*(PACE2_PREP_LENGTH_M-prepare_length_start[i]);
            if(!prep_length_computed && !Length_PD_Torque(f,length_reference,length_nm)) {
                Pace2_Abort(&state,PACE2_GEOMETRY);Torque_Output_Clear(t);forward_pending=0u;return;
            }
            for(uint8_t i=0u;i<4u;i++) ff[i]=auxiliary_nm[i]+length_nm[i];
            memcpy(auxiliary_nm,ff,sizeof(auxiliary_nm));
            t->valid=Pace2_Prepare_Step(&preparation,now/1000u,f->motor_pos,f->motor_vel,ff,pose_errors,t->dm);
            state.saturated=preparation.saturated;
            if(!t->valid) {
                Pace2_Abort(&state,preparation.saturated ? PACE2_SATURATED:PACE2_INPUT);
                Torque_Output_Clear(t);
            } else state.phase=preparation.ready ? PACE2_READY:PACE2_PREP;
        }
    }
    ready=(uint8_t)(submitted && !state.blocked &&
        ((preparation.ready && state.phase==PACE2_READY) || state.phase==PACE2_WAIT));
    /* 只在准备完成/上段完成后消费一次前推；运行中前推不重启、不提前切轴。 */
    if(forward_pending && ready && state.next_segment<PACE2_SEGMENTS) {
        float previous[4];
        for(uint8_t i=0u;i<4u;i++) previous[i]=output_dm_torque_nm[i];
        length_reference[0]=PACE2_PREP_LENGTH_M;length_reference[1]=PACE2_PREP_LENGTH_M;
        if(!Length_PD_Torque(f,length_reference,auxiliary_nm)) {
            Pace2_Abort(&state,PACE2_GEOMETRY);Torque_Output_Clear(t);forward_pending=0u;return;
        }
        length_computed=1u;
        (void)Pace2_Begin(&state,now/1000u,f->motor_pos,f->motor_vel,previous,auxiliary_nm);
        ready=0u;
    }
    forward_pending=0u;
    if(state.pd_active && !state.blocked) {
        length_reference[0]=PACE2_PREP_LENGTH_M;length_reference[1]=PACE2_PREP_LENGTH_M;
        if(!length_computed && !Length_PD_Torque(f,length_reference,auxiliary_nm)) { Pace2_Abort(&state,PACE2_GEOMETRY);Torque_Output_Clear(t);return; }
        t->valid=Pace2_Step(&state,now/1000u,f->motor_pos,f->motor_vel,machine->rl.motor_sign,auxiliary_nm,t->dm);
        /* q_target包含静态保持矩/Kp，不是机构预期达到的实际姿态。
         * 不以该偏置目标做虚拟几何越界判断；上方只沿用实测数学有效性/原下界。 */
    }
}

void Pace2_Record(const control_frame_t *f, const torque_output_t *applied)
{
    pace2_sample_t s={0};
    dm_torque_trace_t tx[4];
    uint8_t good_tx=(uint8_t)(output_debug_dm_sent && output_debug_dji_sent);
    Dm_Torque_Trace_Read(tx);
    if(selected && !state.pd_active && !state.blocked) preparation_applied=(uint8_t)(applied->valid && good_tx);
    if(selected && (state.pd_active || preparation.started) && !state.blocked && (!applied->valid || !good_tx))
        Pace2_Abort(&state,PACE2_INPUT);
    if(selected && applied->valid && good_tx && Jetson_Usb_Pace2_Drops()==drop_baseline) Pace2_Commit(&state);
    s.control_ns=control_ns; s.trial=state.trial;
    s.segment=state.pd_active ? state.segment:(state.next_segment<PACE2_SEGMENTS ? state.next_segment:PACE2_SEGMENTS-1u);
    s.elapsed_us=state.pd_active ? state.elapsed_us:preparation.elapsed_us; s.phase=state.phase;
    s.dataset=s.segment/4u; s.band=1u; s.axis=s.segment%4u;
    s.amplitude_rad=PACE2_AMPLITUDE_RAD;
    s.flags=(state.pd_active ? PACE2_F_PD:0u) | (applied->valid ? PACE2_F_VALID:0u) |
        (ready ? PACE2_F_READY:0u) | (state.phase==PACE2_WAIT ? PACE2_F_WAIT:0u) |
        (state.blocked ? PACE2_F_BLOCKED:0u) | (exit_pending ? PACE2_F_EXIT:0u) |
        (good_tx ? PACE2_F_TX_OK:0u) | (f->rc.pace2_forward_active ? PACE2_F_FORWARD:0u) |
        (preparation.started && !state.pd_active ? PACE2_F_PREPARING:0u);
    s.reason=state.reason; s.fault=ctrl_fault; s.saturated=state.saturated;
    s.dt_us=dt_us; s.completed_mask=state.completed_mask;
    for(uint8_t i=0u;i<4u;i++) {
        s.rx_ns[i]=f->joint_rx_ns[i]; s.tx_begin_ns[i]=tx[i].begin_ns; s.tx_end_ns[i]=tx[i].end_ns;
        s.tx_status[i]=tx[i].status; s.error[i]=f->joint_error[i]; s.sign[i]=machine->rl.motor_sign[i];
        s.target[i]=state.pd_active ? state.target[i]:(preparation.started ? preparation.target[i]:f->motor_pos[i]); s.q[i]=f->motor_pos[i];
        s.dq[i]=f->motor_vel[i]; s.raw_nm[i]=state.pd_active ? state.raw_nm[i]:(preparation.started ? preparation.raw_nm[i]-auxiliary_nm[i]:0.0f); s.request_nm[i]=applied->dm[i];
        s.feedback_nm[i]=f->joint_torque[i]; s.auxiliary_nm[i]=auxiliary_nm[i]; s.quat[i]=f->imu.quat[i];
    }
    s.wheel_nm[0]=applied->dji[0]; s.wheel_nm[1]=applied->dji[1];
    s.geometry[0]=f->left.output.virtual_leg_length; s.geometry[1]=f->left.output.virtual_leg_angle;
    s.geometry[2]=f->right.output.virtual_leg_length; s.geometry[3]=f->right.output.virtual_leg_angle;
    s.length_reference[0]=length_reference[0];s.length_reference[1]=length_reference[1];
    s.kp=state.pd_active ? PACE2_KP:(preparation.started ? PACE2_PREP_KP:0.0f);
    s.kd=state.pd_active ? PACE2_KD:(preparation.started ? PACE2_PREP_KD:0.0f);
    Jetson_Usb_Record_Pace2(&s);
    if(exit_pending) {
        Dm_Torque_Trace_Enable(0u);
        exit_pending=0u; Pace2_Release(&state);
        memset(&preparation,0,sizeof(preparation));forward_pending=0u;ready=0u;
        if(!off_seen) Pace2_Abort(&state,PACE2_NOT_READY);
    }
}
