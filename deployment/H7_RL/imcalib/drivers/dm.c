/*
 * 解析达妙MIT反馈并按机器配置生成髋角rad、速度rad/s、力矩N·m和在线/使能状态。
 * 力矩命令经既定极性和MIT量程编码发送；使能/失能看门狗负责补发状态命令。
 */

#include "dm.h"
#include "machine_config.h"
#include "mono_ns.h"
#include <string.h>
#include <math.h>

/* 编译期检查: 极性表长度对齐 */
typedef char dm_num_check[(MACHINE_LEG_NUM == DM_MOTOR_NUM) ? 1 : -1];

/* 固定参: 只存报文 ID (总线/极性见 machine_config.c) */
const dm_motor_config_t dm_motor_config[DM_MOTOR_NUM] = {
    [DM_MOTOR_LEG_F_LFT] = {
        .feedback_id = 0x11u,
        .control_id = 0x01u,
    },
    [DM_MOTOR_LEG_B_LFT] = {
        .feedback_id = 0x13u,
        .control_id = 0x03u,
    },
    [DM_MOTOR_LEG_F_RGT] = {
        .feedback_id = 0x12u,
        .control_id = 0x02u,
    },
    [DM_MOTOR_LEG_B_RGT] = {
        .feedback_id = 0x14u,
        .control_id = 0x04u,
    },
};

/* 反馈值 */
dm_motor_feedback_t dm_motor_feedback[DM_MOTOR_NUM];
static dm_torque_trace_t torque_trace[DM_MOTOR_NUM];
static uint8_t torque_trace_enabled;
void Dm_Torque_Trace_Enable(uint8_t enabled) { torque_trace_enabled=enabled; }
void Dm_Torque_Trace_Read(dm_torque_trace_t out[DM_MOTOR_NUM])
{
    uint32_t mask=__get_PRIMASK(); __disable_irq();
    memcpy(out,torque_trace,sizeof(torque_trace)); __set_PRIMASK(mask);
}
/* 驱动错误码8~E连续100ms才确认；正常帧打断计时，不累计零散故障。 */
#define DM_FAULT_CONFIRM_MS 100u
static uint32_t fault_start_tick[DM_MOTOR_NUM];
static uint8_t fault_pending[DM_MOTOR_NUM];
static uint8_t last_confirmed_enabled[DM_MOTOR_NUM];

static void Dm_Fault_State_Update(uint8_t index, uint8_t state, uint32_t received_tick)
{
    if (state >= 0x08u && state <= 0x0Eu)
    {
        if (!fault_pending[index]) { fault_pending[index] = 1u; fault_start_tick[index] = received_tick; }
    }
    else
    {
        fault_pending[index] = 0u;
        last_confirmed_enabled[index] = (uint8_t)(state == 1u);
    }
}


/* MIT解码 */
float Dm_Uint_To_Float(uint16_t value, float min, float max, uint8_t bits)
{
    uint32_t max_raw = (1UL << bits) - 1UL;
    return (float)value * (max - min) / (float)max_raw + min;
}

/* MIT编码 */
uint16_t Dm_Float_To_Uint(float value, float min, float max, uint8_t bits)
{
    uint32_t max_raw = (1UL << bits) - 1UL;
    float scaled;

    if (value < min) { value = min; }
    if (value > max) { value = max; }
    scaled = (value - min) / (max - min) * (float)max_raw;
    return (uint16_t)(uint32_t)scaled;
}

/* 解码方向下跨边界计圈；LQR使用的pos_zero_rad保持原值。 */
static void Dm_Update_Angle(uint8_t index)
{
    static uint16_t last_angle[DM_MOTOR_NUM];
    static int32_t turns[DM_MOTOR_NUM];
    static uint8_t initialized[DM_MOTOR_NUM];
    dm_motor_feedback_t *feedback = &dm_motor_feedback[index];
    int32_t delta;

    if (initialized[index])
    {
        delta = (int32_t)feedback->angle_raw - (int32_t)last_angle[index];
        if (delta > DM_ANGLE_CPR / 2L) { turns[index]--; }
        else if (delta < -DM_ANGLE_CPR / 2L) { turns[index]++; }
    }
    last_angle[index] = feedback->angle_raw;
    initialized[index] = 1u;
    feedback->angle_total = turns[index] * DM_ANGLE_CPR + feedback->angle_raw;
    feedback->pos_continuous_rad = feedback->pos_zero_rad + (float)turns[index] * (2.0f * machine->hip.dm_pos_max);
}

/* 中断收 */
static void Dm_Read(void *ctx, uint32_t id, const uint8_t *data, uint8_t dlc)
{
    dm_motor_feedback_t *feedback = (dm_motor_feedback_t *)ctx;

    (void)id;
    (void)dlc;


    for (uint8_t i = 0; i < 8u; i++)
    {
        feedback->raw_data[i] = data[i];
    }
    feedback->last_rx_tick = HAL_GetTick();
    feedback->last_rx_ns = Mono_Ns_Get();
    feedback->rx_seen = 1u;
    feedback->raw_pending = 1u;
}

/* 注册表 */
void Dm_Init(void)
{
    for (uint8_t i = 0; i < DM_MOTOR_NUM; i++)
    {
        const dm_motor_config_t *config = &dm_motor_config[i];
        FDCAN_HandleTypeDef *handle = Can_Bus_Handle(machine->hip.dm_bus[i]);

        /* 总线/报文ID直接取固定表；接收帧与实际发送结果仍由CAN层处理。 */
        /* 反馈 ID 兼容两种 Master ID: 0x10+ID (表里值) 与 0+ID (等同控制 ID) */
        Can_Bus_Register(handle, config->feedback_id, Dm_Read, &dm_motor_feedback[i]);
        if (config->control_id != config->feedback_id)
        {
            Can_Bus_Register(handle, config->control_id, Dm_Read, &dm_motor_feedback[i]);
        }
    }
}

/*
 * CAN协议反馈先解量程，再按机器表零点/极性转物理量，保存真实接收时刻。
 * 状态、故障和在线由驱动维护；未更新的报文不能冒充新力反馈。
 */
void Dm_Parse(void)
{
    for (uint8_t i = 0; i < DM_MOTOR_NUM; i++)
    {
        dm_motor_feedback_t *feedback = &dm_motor_feedback[i];
        uint8_t raw_data[8];
        uint32_t primask;
        uint64_t rx_ns;
        uint32_t received_tick;

        if (!feedback->raw_pending)
        {
            continue;
        }

        primask = __get_PRIMASK();
        __disable_irq();
        memcpy(raw_data, (const void *)feedback->raw_data, sizeof(raw_data));
        rx_ns = feedback->last_rx_ns;
        received_tick = feedback->last_rx_tick;
        feedback->raw_pending = 0u;
        __set_PRIMASK(primask);

        feedback->err_raw    = raw_data[0] >> 4;
        Dm_Fault_State_Update(i, feedback->err_raw, received_tick);
        feedback->motor_id   = raw_data[0] & 0x0Fu;
        feedback->angle_raw  = ((uint16_t)raw_data[1] << 8) | raw_data[2];
        feedback->vel_raw    = ((uint16_t)raw_data[3] << 4) | (raw_data[4] >> 4);
        feedback->trq_raw    = ((uint16_t)(raw_data[4] & 0x0Fu) << 8) | raw_data[5];
        feedback->temp_mos   = raw_data[6];
        feedback->temp_rotor = raw_data[7];
        if (machine->hip.dm_sign[i].fb < 0)
        {
            feedback->angle_raw = (uint16_t)(DM_ANGLE_CPR - 1L - feedback->angle_raw);
            feedback->vel_raw = (uint16_t)(DM_MIT_FIELD_MAX - feedback->vel_raw);
            feedback->trq_raw = (uint16_t)(DM_MIT_FIELD_MAX - feedback->trq_raw);
        }
        feedback->pos_rad = Dm_Uint_To_Float(feedback->angle_raw, -machine->hip.dm_pos_max, machine->hip.dm_pos_max, 16u);
        feedback->pos_zero_rad = feedback->pos_rad + machine->hip.dm_zero[i];
        Dm_Update_Angle(i);
        feedback->vel_rad_s = Dm_Uint_To_Float(feedback->vel_raw, -machine->hip.dm_vel_max, machine->hip.dm_vel_max, 12u);
        feedback->trq_nm = Dm_Uint_To_Float(feedback->trq_raw, -machine->hip.dm_trq_max, machine->hip.dm_trq_max, 12u);
        feedback->parsed_rx_ns = rx_ns;
    }
}

/* 查在线 */
bool Dm_Is_Online(uint8_t index)
{
    if (index >= DM_MOTOR_NUM)
    {
        return false;
    }
    return dm_motor_feedback[index].rx_seen && (HAL_GetTick() - dm_motor_feedback[index].last_rx_tick) <= DM_OFFLINE_MS;
}

/* 查使能 */
bool Dm_Is_Enabled(uint8_t index)
{
    if (index >= DM_MOTOR_NUM)
    {
        return false;
    }
    /* 离线时 err_raw 是旧值, 状态未知, 不当作使能 */
    if (!Dm_Is_Online(index)) { return false; }
    if (dm_motor_feedback[index].err_raw == 1u) { return true; }
    /* 错误码待确认期沿用此前已确认的使能；不能先由joint_ready绕过100ms判据撤力。 */
    return fault_pending[index] && !Dm_Has_Fault(index) && last_confirmed_enabled[index];
}

/* 查故障 */
bool Dm_Has_Fault(uint8_t index)
{
    uint8_t err;

    if (index >= DM_MOTOR_NUM)
    {
        return false;
    }
    err = dm_motor_feedback[index].err_raw;
    return err >= 0x08u && err <= 0x0Eu && fault_pending[index] &&
           (uint32_t)(HAL_GetTick() - fault_start_tick[index]) >= DM_FAULT_CONFIRM_MS;
}

/* 状态命令重发 */
static void Dm_Command_Watchdog(uint8_t state, uint8_t command,
                                uint32_t last_tick[DM_MOTOR_NUM])
{
    uint32_t now;

    now = HAL_GetTick();
    for (uint8_t i = 0u; i < DM_MOTOR_NUM; i++)
    {
        if (Dm_Is_Online(i) && dm_motor_feedback[i].err_raw == state && now - last_tick[i] >= 100u)
        {
            (void)Dm_Send_Command(i, command);
            last_tick[i] = now;
        }
    }
}

/* 使能重发 */
void Dm_Enable_Watchdog(void)
{
    static uint32_t last_enable_tick[DM_MOTOR_NUM];

    Dm_Command_Watchdog(0u, DM_CMD_ENABLE, last_enable_tick);
}

/* 失能重发 */
void Dm_Disable_Watchdog(void)
{
    static uint32_t last_disable_tick[DM_MOTOR_NUM];

    Dm_Command_Watchdog(1u, DM_CMD_DISABLE, last_disable_tick);
}

/* CAN提交前的固定40Nm边界；非髋帧放行，状态命令仅允许现有四种。 */
bool Dm_Torque_Frame_Allowed(FDCAN_HandleTypeDef *handle, uint32_t id, const uint8_t *data, uint8_t len)
{
    for (uint8_t i = 0u; i < DM_MOTOR_NUM; ++i)
    {
        if (handle != Can_Bus_Handle(machine->hip.dm_bus[i]) || id != dm_motor_config[i].control_id) { continue; }
        if (!data || len != 8u) { return false; }
        uint8_t command = 1u;
        for (uint8_t j=0u; j<7u; ++j) { if (data[j] != 0xffu) { command=0u; } }
        if (command)
        {
            return data[7]==DM_CMD_CLEAR_ERROR || data[7]==DM_CMD_ENABLE || data[7]==DM_CMD_DISABLE || data[7]==DM_CMD_SET_ZERO;
        }
        const uint16_t kp = (uint16_t)(((uint16_t)(data[3]&0x0fu)<<8)|data[4]);
        const uint16_t kd = (uint16_t)(((uint16_t)data[5]<<4)|(data[6]>>4));
        const uint16_t trq = (uint16_t)(((uint16_t)(data[6]&0x0fu)<<8)|data[7]);
        /* 当前架构仅发送纯力矩：非零内置KP/KD可能绕开力矩前馈限制，拒绝。 */
        const float decoded = Dm_Uint_To_Float(trq,-machine->hip.dm_trq_max,machine->hip.dm_trq_max,12u);
        return kp==0u && kd==0u && isfinite(decoded) && fabsf(decoded)<=(float)MACHINE_DM_OUTPUT_LIMIT_NM;
    }
    return true;
}

/* 发MIT */
HAL_StatusTypeDef Dm_Mit_Control(uint8_t index, uint16_t angle_raw,
                                 uint16_t vel_raw, uint16_t kp_raw,
                                 uint16_t kd_raw, uint16_t trq_raw)
{
    const dm_motor_config_t *config;
    uint8_t data[8];

    if (index >= DM_MOTOR_NUM)
    {
        return HAL_ERROR;
    }
    if (vel_raw > DM_MIT_FIELD_MAX || kp_raw > DM_MIT_FIELD_MAX || kd_raw > DM_MIT_FIELD_MAX || trq_raw > DM_MIT_FIELD_MAX)
    {
        return HAL_ERROR;
    }

    /* 向内取整保证正负两端量化解码后都不超过40Nm。 */
    const float range = machine->hip.dm_trq_max;
    if (!isfinite(range) || range != (float)MACHINE_DM_OUTPUT_LIMIT_NM || kp_raw != 0u || kd_raw != 0u) { return HAL_ERROR; }
    const uint16_t lower = (uint16_t)ceilf((range-(float)MACHINE_DM_OUTPUT_LIMIT_NM)/(2.0f*range)*DM_MIT_FIELD_MAX);
    const uint16_t upper = (uint16_t)floorf((range+(float)MACHINE_DM_OUTPUT_LIMIT_NM)/(2.0f*range)*DM_MIT_FIELD_MAX);
    if (trq_raw < lower) { trq_raw=lower; }
    if (trq_raw > upper) { trq_raw=upper; }

    config = &dm_motor_config[index];

    data[0] = (uint8_t)(angle_raw >> 8);
    data[1] = (uint8_t)angle_raw;
    data[2] = (uint8_t)(vel_raw >> 4);
    data[3] = (uint8_t)((vel_raw << 4) | (kp_raw >> 8));
    data[4] = (uint8_t)kp_raw;
    data[5] = (uint8_t)(kd_raw >> 4);
    data[6] = (uint8_t)((kd_raw << 4) | (trq_raw >> 8));
    data[7] = (uint8_t)trq_raw;

    if(!torque_trace_enabled)
        return Can_Bus_Transmit(Can_Bus_Handle(machine->hip.dm_bus[index]), config->control_id, data, sizeof(data));
    {
        const uint64_t begin=Mono_Ns_Get();
        const HAL_StatusTypeDef status=Can_Bus_Transmit(Can_Bus_Handle(machine->hip.dm_bus[index]), config->control_id, data, sizeof(data));
        const uint64_t end=Mono_Ns_Get();
        uint32_t mask=__get_PRIMASK(); __disable_irq();
        torque_trace[index].begin_ns=begin; torque_trace[index].end_ns=end;
        torque_trace[index].status=(uint8_t)status; __set_PRIMASK(mask);
        return status;
    }
}

/* 发命令 */
HAL_StatusTypeDef Dm_Send_Command(uint8_t index, uint8_t command)
{
    const dm_motor_config_t *config;
    uint8_t data[8] = {0xFFu, 0xFFu, 0xFFu, 0xFFu,
                       0xFFu, 0xFFu, 0xFFu, 0x00u};

    if (index >= DM_MOTOR_NUM)
    {
        return HAL_ERROR;
    }
    if (command != DM_CMD_CLEAR_ERROR && command != DM_CMD_ENABLE && command != DM_CMD_DISABLE && command != DM_CMD_SET_ZERO)
    {
        return HAL_ERROR;
    }

    config = &dm_motor_config[index];
    data[7] = command;
    return Can_Bus_Transmit(Can_Bus_Handle(machine->hip.dm_bus[index]), config->control_id, data, sizeof(data));
}

/* 广播状态命令 */
static HAL_StatusTypeDef Dm_All_Command(uint8_t command)
{
    HAL_StatusTypeDef status = HAL_OK;

    for (uint8_t i = 0u; i < DM_MOTOR_NUM; i++)
    {
        if (Dm_Send_Command(i, command) != HAL_OK)
        {
            status = HAL_ERROR;
        }
    }
    return status;
}

/* 全部使能 */
HAL_StatusTypeDef Dm_All_Enable(void)
{
    return Dm_All_Command(DM_CMD_ENABLE);
}

/* 全部失能 */
HAL_StatusTypeDef Dm_All_Disable(void)
{
    return Dm_All_Command(DM_CMD_DISABLE);
}

/* 全部零力矩 */
HAL_StatusTypeDef Dm_Send_Zero(void)
{
    const uint16_t zero_trq_raw = Dm_Float_To_Uint(0.0f, -machine->hip.dm_trq_max, machine->hip.dm_trq_max, 12u);
    HAL_StatusTypeDef status = HAL_OK;

    for (uint8_t i = 0u; i < DM_MOTOR_NUM; i++)
    {
        if (Dm_Mit_Control(i, dm_motor_feedback[i].angle_raw, 0u, 0u, 0u, zero_trq_raw) != HAL_OK)
        {
            status = HAL_ERROR;
        }
    }
    return status;
}

/* 将四髋物理力矩按配置极性/MIT量程编码成纯力矩命令，依次提交到各电机总线。 */
HAL_StatusTypeDef Dm_Send_Torque(const float torque[DM_MOTOR_NUM])
{
    HAL_StatusTypeDef status = HAL_OK;
    float command_torque;

    for (uint8_t i = 0u; i < DM_MOTOR_NUM; i++)
    {
        /* 控制限幅与MIT报文量程独立。 */
        const float limit = (float)MACHINE_DM_OUTPUT_LIMIT_NM;
        command_torque = fminf(limit, fmaxf(-limit, torque[i]));
        if (machine->hip.dm_sign[i].out < 0)
        {
            command_torque = -command_torque;
        }
        uint16_t trq_raw = Dm_Float_To_Uint(command_torque, -machine->hip.dm_trq_max, machine->hip.dm_trq_max, 12u);
        if (Dm_Mit_Control(i, DM_MIT_FIELD_MAX, DM_MIT_FIELD_MAX, 0u, 0u, trq_raw) != HAL_OK)
        {
            status = HAL_ERROR;
        }
    }
    return status;
}
