/*
 * 每个基础执行拍读取反馈快照，依次做状态/模型准备、候选力矩计算和最终发送。
 * control_frame保存本拍输入与许可；dispatch决定本拍是否调用输出层，不表示发送成功。
 */
#include "robot_control.h"
#include "robot_state.h"
#include "latency_state.h"
#include "output_capture.h"
#include "mono_ns.h"
#include "machine_config.h"
#include "dm.h"
#include "tim.h"
#include "mono_ns.h"
#include "fallen_process.h"
#include "control_strategy.h"
#include "control_compute.h"
#include "control_output.h"
#include "jetson_usb.h"
#include "control_fault.h"
#include "pace2_suspended.h"

static control_frame_t control_frame;
static uint8_t rl_restart_armed; /* 一次RL投入只在随后选择LQR时发起一次冷启动。 */
volatile float output_dm_torque_nm[DM_MOTOR_NUM];
volatile float output_wheel_torque_nm[DJI_MOTOR_NUM];

/* 返回通信任务能否请求电机使能：遥控在线及许可有效；CAN恢复告警经统一判断。
 * LQR保留进入倒地检测/自起的入口；RL失败禁止使能，实际力矩还需最终输出检查。 */
uint8_t Robot_Control_Enable_Allowed(void)
{
    uint8_t recovery;

    if (rc_command.mode.strategy == CTRL_STRATEGY_RL && rl_control.recovery.phase == RL_RECOVERY_FAILED) { return 0u; }
    recovery = (uint8_t)(fallen_process_control.lifecycle.enabled && fallen_process_control.lifecycle.recovery_enabled && rc_command.mode.strategy == CTRL_STRATEGY_LQR && rc_command.mode.engage);
    recovery |= (uint8_t)(rc_command.mode.strategy == CTRL_STRATEGY_RL && rc_command.mode.engage);
    return (uint8_t)(rc_command.mode.rc_enable && rc_command.online &&
        Control_Qualified_Fault(ctrl_fault, rc_command.mode.strategy) == FAULT_NONE &&
        (rc_command.mode.strategy == CTRL_STRATEGY_LQR ||
         rc_command.mode.strategy == CTRL_STRATEGY_PACE2 || !robot_state.fallen || recovery));
}

/* 复制最新反馈到本拍control_frame，计算基础、非倒地和自起三种出力许可。
 * 电机位置rad、速度rad/s、反馈力矩N·m；joint_ready要求四髋在线且报告已使能。 */
static void Control_Frame_Read(void)
{
    static robot_feedback_t feedback;

#if MACHINE_LATENCY_CAPTURE_ENABLE
    uint64_t snapshot_ns=Mono_Ns_Get();
#endif
    Robot_Feedback_Read(&feedback);
    control_frame.now_ms = HAL_GetTick();
    control_frame.landed = 0u;

    taskENTER_CRITICAL();
    control_frame.imu = feedback.imu;
    control_frame.left = feedback.left;
    control_frame.right = feedback.right;
    control_frame.rc = feedback.rc;
    if (control_frame.rc.online && control_frame.rc.mode.rc_enable && control_frame.rc.mode.engage)
    {
        if (control_frame.rc.mode.strategy == CTRL_STRATEGY_LQR && rl_restart_armed)
        {
            rl_restart_armed = 0u;
            Jetson_Usb_Request_Cold_Restart();
        }
        else if (control_frame.rc.mode.strategy == CTRL_STRATEGY_RL)
        {
            if (Jetson_Usb_Cold_Restart_Pending())
            {
                /* 等待只覆盖当前执行快照，保留遥控器的RL请求。 */
                control_frame.rc.mode.strategy = CTRL_STRATEGY_LQR;
                control_frame.rc.velocity_target = 0.0f;
                control_frame.rc.yaw_rate_target = 0.0f;
            }
            else
            {
                rl_restart_armed = 1u;
            }
        }
    }
    control_frame.height = feedback.height;
    control_frame.height_valid = feedback.height_valid;
    control_frame.fallen = robot_state.fallen;
    control_frame.wheel_vel[0] = feedback.motor.dji.vel_rad_s[DJI_MOTOR_WHEEL_LFT];
    control_frame.wheel_vel[1] = feedback.motor.dji.vel_rad_s[DJI_MOTOR_WHEEL_RGT];
    control_frame.joint_ready = 1u;
    for (uint8_t i = 0u; i < 4u; i++)
    {
        control_frame.motor_pos[i] = feedback.motor.dm.pos_continuous_rad[i];
        control_frame.motor_vel[i] = feedback.motor.dm.vel_rad_s[i];
        control_frame.joint_torque[i] = feedback.motor.dm.trq_nm[i];
        control_frame.joint_rx_ns[i] = feedback.motor.dm.parsed_rx_ns[i];
        control_frame.joint_error[i] = feedback.motor.dm.error[i];
        control_frame.joint_ready &= (uint8_t)(feedback.motor.dm.online[i] && Dm_Is_Enabled(i));
    }
#if MACHINE_LATENCY_CAPTURE_ENABLE
    control_frame.trace_rx_ns[0] = feedback.imu.received_ns;
    control_frame.trace_snapshot_ns = snapshot_ns;
    control_frame.trace_wheel_online = (uint8_t)((feedback.motor.dji.online[0] ? 1u : 0u) | (feedback.motor.dji.online[1] ? 2u : 0u));
    for (uint8_t i=0u;i<4u;i++) { control_frame.trace_rx_ns[i+1u]=feedback.motor.dm.parsed_rx_ns[i]; }
    for (uint8_t i=0u;i<2u;i++) { control_frame.trace_rx_ns[i+5u]=feedback.motor.dji.parsed_rx_ns[i]; }
    control_frame.trace_rx_ns[7]=feedback.rc.received_ns;
#endif
    control_frame.motor_valid = feedback.motor.valid;
    control_frame.drive_permit = (uint8_t)(Robot_Control_Enable_Allowed() && control_frame.imu.online && control_frame.imu.pitch_world_valid && feedback.motor.valid && robot_state.motor_enabled && torque_output_enabled);
    if (control_frame.rc.mode.strategy != CTRL_STRATEGY_RL)
    {
        control_frame.drive_permit &= (uint8_t)(control_frame.left.output.valid && control_frame.right.output.valid);
    }
    control_frame.nonfallen_drive_permit = (uint8_t)(control_frame.drive_permit && !control_frame.fallen);
    control_frame.recovery_permit = (uint8_t)(control_frame.drive_permit && fallen_process_control.lifecycle.enabled && control_frame.rc.mode.strategy == CTRL_STRATEGY_LQR && control_frame.rc.mode.engage);
    taskEXIT_CRITICAL();
}

/* 启动TIM6中断，由定时器释放执行任务及分频策略任务的节拍；启动失败进入错误处理。 */
void output_task_init(void)
{
    if (HAL_TIM_Base_Start_IT(&htim6) != HAL_OK)
    {
        Error_Handler();
    }
}

uint8_t output_task_lqr_engaged(void)
{
    return Control_Compute_LQR_Engaged();
}

uint8_t output_task_rl_engaged(void)
{
    return Control_Compute_RL_Engaged();
}

/* 完成一个执行拍：读快照→准备状态/模型→算候选力矩→按dispatch发送。
 * torque是待检查候选；最终请求和提交结果由输出层发布。 */
void output_task_body(void)
{
#if MACHINE_LATENCY_CAPTURE_ENABLE
    latency_record_t trace = {0};
    latency_tick_t trigger = Latency_Tick_Read(0u);
    trace.kind=LATENCY_ACTUATION;
    trace.begin_ns=Mono_Ns_Get();
    trace.value[0]=trigger.sequence;
    trace.value[1]=Latency_Age_Us(trace.begin_ns,trigger.ns);
#endif
    ctrl_strategy_t strategy; /* 本拍选中的控制策略。 */
    torque_output_t torque; /* 计算得到的四髋/双轮候选力矩，尚未经过最终发送检查。 */
    uint8_t entered_fallen; /* 本拍刚进入公共FALLEN，触发自起历史复位。 */
    uint8_t dispatch; /* 1调用输出层，0本拍不发送；不是发送成功标志。 */

    /* 1. 固定本拍反馈和基础出力许可，后续计算使用同一份输入。 */
    Control_Frame_Read();
    /* 2. 先更新恢复状态/补偿缓存/公共选路，再生成候选力矩。 */
    strategy = Control_Strategy_Prepare(&control_frame, &entered_fallen);
    Control_Compute_Run(&control_frame, strategy, entered_fallen, &torque, &dispatch);
    /* 3. RL分频可跳过发送；进入输出层后仍会复查即时故障并决定正常力矩或发零。 */
#if MACHINE_LATENCY_CAPTURE_ENABLE
    trace.value[2]=dispatch ? ++trace_dispatch_sequence : trace_dispatch_sequence;
    trace.value[3]=trace_policy_sequence;
    trace.value[4]=(uint32_t)strategy;
    trace.value[5]=ctrl_fault;
    trace.value[6]=(uint32_t)rl_control.recovery.phase;
    trace.value[7]=trace_sample.sequence;
    trace.reset_count=action_state.reset_count;
    trace.flags=dispatch;
    if (dispatch) { Latency_Dispatch_Begin(trace_dispatch_sequence,trace_policy_sequence,action_state.reset_count); }
#endif
    if (dispatch)
    {
        Control_Output_Apply(&control_frame, strategy, &torque);
    }
#if !MACHINE_LATENCY_CAPTURE_ENABLE
    /* PACE2有独立500Hz目标/反馈/时序帧，不再叠加普通200Hz遥测。 */
    if (strategy == CTRL_STRATEGY_PACE2 || Pace2_Record_Pending()) { return; }
    static uint8_t telemetry_divider;
    if (strategy == CTRL_STRATEGY_RL && output_task_rl_engaged() && action_state.rl_ready && control_frame.rl_motor.valid)
    {
        if (dispatch) { Jetson_Usb_Record_Sample(&control_frame, torque.valid, dispatch); }
        telemetry_divider = 0u;
    }
    else if (++telemetry_divider >= MACHINE_RL_CTRL_DIV)
    {
        telemetry_divider = 0u;
        Jetson_Usb_Record_Sample(&control_frame, 0u, dispatch);
    }
#endif
#if MACHINE_LATENCY_CAPTURE_ENABLE
    Latency_Dispatch_End();
    trace.end_ns=Mono_Ns_Get();
    trace.correlation=trace_dispatch_sequence;
    Latency_Capture_Push(&trace);
#endif
}
