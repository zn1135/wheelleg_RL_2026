/*
 * 将DR16通道和拨杆转换为策略选择、使能/投入，以及速度、偏航速率和腿长目标。
 * 摇杆死区、比例及腿长变化率取机器配置；该层生成目标，不发送电机命令。
 */

#include "rc_command.h"
#include "machine_config.h"
#include "lqr_gain_table.h"
#include "gas_spring.h"
#include <math.h>
#include <stddef.h>

/* 已验证通道归一化 */
static float Rc_Axis(int16_t raw, uint16_t deadband)
{
    const int16_t value = raw > (int16_t)deadband || raw < -(int16_t)deadband ? raw : 0;
    return (float)value / (float)DR16_CH_LIMIT;
}

/* 公共指令换算与唯一模式解码；离线清除模式请求，拨轮沿用原累加公式。 */
void Rc_Command_Update(rc_command_t *cmd, const dr16_t *rc, float dt)
{
    float len_min;
    float len_max;
    float velocity_axis;

    cmd->mode.strategy = CTRL_STRATEGY_DISABLE;
    cmd->mode.rc_enable = 0u;
    cmd->mode.engage = 0u;
    cmd->jump_sticks_active = 0u;
    cmd->pace2_forward_active = 0u;
    if (!rc->online)
    {
        cmd->velocity_target = 0.0f;
        cmd->yaw_rate_target = 0.0f;
        cmd->leg_length_target = machine->rc.len_init;
        cmd->s1 = 0u;
        cmd->s2 = 0u;
        cmd->online = 0u;
        return;
    }
    velocity_axis = Rc_Axis(rc->ch1, machine->rc.deadband_vel);
    cmd->velocity_target = velocity_axis * (velocity_axis >= 0.0f ? machine->rc.vel_max : machine->rc.vel_max_rev);
    cmd->yaw_rate_target = -Rc_Axis(rc->ch2, machine->rc.deadband_yaw) * machine->rc.yaw_max;
    cmd->s1 = rc->s1;
    cmd->s2 = rc->s2;
    /* 左杆纵轴前推，右杆横轴左推。 */
    cmd->jump_sticks_active = (uint8_t)(rc->ch3 >= 330 && rc->ch0 <= -330);
    cmd->pace2_forward_active = (uint8_t)(rc->ch3 >= 330);
#if MACHINE_LATENCY_CAPTURE_ENABLE
    cmd->received_ns = rc->received_ns;
#endif
    cmd->online = 1u;

    /* 拨杆语义 */
    switch (cmd->s1)
    {
    case DR16_SW_MID:
        if (cmd->s2 == DR16_SW_UP)
        {
            cmd->mode.rc_enable = 1u;
            cmd->mode.strategy = CTRL_STRATEGY_PACE2;
            cmd->mode.engage = 1u;
        }
        else
        {
            cmd->mode.strategy = CTRL_STRATEGY_LQR;
            cmd->mode.rc_enable = 1u; /* LQR表由编译机型绑定，反馈/出力许可仍在执行层检查。 */
            cmd->mode.engage = (uint8_t)(cmd->s2 == DR16_SW_MID);
        }
        break;

    case DR16_SW_UP:
        cmd->mode.rc_enable = 1u;
        if (cmd->s2 == DR16_SW_UP)
        {
            cmd->mode.strategy = CTRL_STRATEGY_RL; /* 左上右上：Jetson跳跃待命。 */
            cmd->mode.engage = 1u;
        }
        else
        {
            cmd->mode.strategy = CTRL_STRATEGY_RL;
            cmd->mode.engage = 1u;
            if (cmd->s2 == DR16_SW_DOWN)
            {
                /* 小陀螺：固定零前进、正向自转，单位 rad/s。 */
                cmd->velocity_target = 0.0f;
                cmd->yaw_rate_target = 15.0f;
            }
        }
        break;

    case DR16_SW_DOWN:
    default:
        break;
    }
    len_min = MACHINE_BIG_LEG_LEN_MIN;
    /* 公共拨轮保持本机腿长范围；RL入口仅加训练机高偏置。 */
    len_max = MACHINE_BIG_LEG_LEN_MAX;
    cmd->leg_length_target += Rc_Axis(rc->wheel, machine->rc.deadband_len) * machine->rc.len_rate * dt*0.3;
    cmd->leg_length_target = fminf(fmaxf(cmd->leg_length_target, len_min), len_max);
}
