/* 宿主仿真桥接：实际 SYSID、PID 和 VOFA 源码在此运行，硬件输入由仿真提供。 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "machine_config.h"
#include "torque_output.h"

typedef uint8_t ctrl_strategy_t;
enum { CTRL_STRATEGY_DISABLE = 2, CTRL_STRATEGY_JOINT_SYSID = 5 };
enum { FAULT_NONE = 0, FAULT_MOTOR = 2, FAULT_CAN = 4 };
enum { CAN_BUS_STATE_RECOVERING = 1, CAN_BUS_STATE_DEAD = 2 };

typedef struct {
    struct {
        uint8_t valid, force_valid;
        float virtual_leg_length, virtual_leg_angle, d_virtual_leg_length, d_virtual_leg_angle;
        float force_map[2][2];
    } output;
} leg_state_t;

typedef struct {
    uint32_t now_ms;
    struct { uint8_t online; } imu;
    struct { uint8_t online; struct { uint8_t engage; } mode; } rc;
    uint8_t drive_permit, motor_valid, joint_ready;
    leg_state_t left, right;
    float motor_pos[4], motor_vel[4], joint_torque[4];
    uint64_t joint_rx_ns[4];
} control_frame_t;

#define pid_t robot_pid_t
#include "pid.c"
#include "joint_sysid.h"

static uint64_t clock_ns;
static float *captured;
static uint8_t captured_count;
static ctrl_strategy_t ctrl_strategy;
static uint32_t ctrl_fault;
static uint8_t torque_output_enabled, output_debug_dm_sent;
static float output_dm_torque_nm[4];
static struct { uint8_t motor_enabled; } robot_state;
static struct { uint8_t err_raw; } dm_motor_feedback[4];
static const machine_cfg_t config = {
    .hip = {.dm_trq_clamp = MACHINE_DM_OUTPUT_LIMIT_NM},
    .lqr.pd.leg_len = {{20000.f, 40000.f, 75000.f, 5000.f, 0.f}, {20000.f, 40000.f, 75000.f, 5000.f, 0.f}},
    .leg = {.leg_len_min = MACHINE_BIG_LEG_LEN_MIN, .leg_len_max = MACHINE_BIG_LEG_LEN_MAX}
};
const machine_cfg_t *const machine = &config;
fallen_process_param_t fallen_process_param = {
    .angle_speed_max = 10.f, .angle_pos_kp = 45.f, .angle_pos_kd = 15.f,
    .angle_speed_kp = 5.f, .angle_speed_kd = 5.f
};

static uint64_t Mono_Ns_Get(void) { return clock_ns; }
static uint8_t Dm_Is_Online(uint8_t index) { (void)index; return 1u; }
static uint8_t Dm_Has_Fault(uint8_t index) { (void)index; return 0u; }
static uint8_t Can_Bus_State(uint8_t bus) { (void)bus; return 0u; }
static void Can_Bus_Diagnostics_Reset(uint32_t trial) { (void)trial; }
static uint8_t output_task_lqr_engaged(void) { return 0u; }
static uint8_t output_task_rl_engaged(void) { return 0u; }

static uint8_t Vofa_Send(const float *values, uint8_t count)
{
    memcpy(captured, values, (size_t)count * sizeof(float));
    captured_count = count;
    return 1u;
}

static uint8_t Leg_Force_Map_Forward(const leg_state_t *leg, float force, float swing, float mapped[2])
{
    for (uint8_t i = 0; i < 2; ++i)
    {
        mapped[i] = leg->output.force_map[i][0] * force + leg->output.force_map[i][1] * swing;
    }
    return leg->output.force_valid;
}

#include "joint_sysid.c"
#include "vofa_debug.c"

static void sense(leg_state_t *leg, const float *pos, const float *vel)
{
    const float alpha = 0.5f * (pos[0] - pos[1] + 3.14159265359f);
    const float along = 0.21f * cosf(alpha);
    const float normal = 0.21f * sinf(alpha);
    const float triangle = sqrtf(0.25f * 0.25f - normal * normal);
    const float arm = -0.5f * normal * (1.0f + along / triangle);
    leg->output.virtual_leg_length = along + triangle;
    leg->output.virtual_leg_angle = -0.5f * (pos[0] + pos[1]);
    leg->output.d_virtual_leg_length = arm * (vel[0] - vel[1]);
    leg->output.d_virtual_leg_angle = -0.5f * (vel[0] + vel[1]);
    leg->output.force_map[0][0] = arm;
    leg->output.force_map[1][0] = -arm;
    leg->output.force_map[0][1] = leg->output.force_map[1][1] = -0.5f;
    leg->output.valid = leg->output.force_valid = 1u;
}

__attribute__((visibility("default")))
uint8_t Pace_Tick(uint32_t now_ms, const float feedback[8], uint32_t age_us,
                  uint8_t enabled, uint32_t fault, float telemetry[42], float output[6])
{
    control_frame_t frame = {0};
    torque_output_t request = {0}, applied = {0};
    clock_ns = ((uint64_t)now_ms + 1000u) * 1000000u;
    frame.now_ms = now_ms;
    frame.imu.online = frame.rc.online = frame.motor_valid = frame.joint_ready = 1u;
    frame.rc.mode.engage = frame.drive_permit = enabled;
    robot_state.motor_enabled = torque_output_enabled = enabled;
    output_debug_dm_sent = 1u;
    ctrl_strategy = enabled ? CTRL_STRATEGY_JOINT_SYSID : CTRL_STRATEGY_DISABLE;
    ctrl_fault = fault;
    memcpy(frame.motor_pos, feedback, sizeof(frame.motor_pos));
    memcpy(frame.motor_vel, feedback + 4, sizeof(frame.motor_vel));
    for (uint8_t i = 0; i < DM_MOTOR_NUM; ++i) { frame.joint_rx_ns[i] = clock_ns - (uint64_t)age_us * 1000u; }
    sense(&frame.left, frame.motor_pos, frame.motor_vel);
    sense(&frame.right, frame.motor_pos + 2, frame.motor_vel + 2);
    Joint_Sysid_Update_Mode(&frame, ctrl_strategy);
    if (enabled) { Joint_Sysid_Update(&frame, &request); }
    if (request.valid && fault == 0u)
    {
        applied.valid = 1u;
        for (uint8_t i = 0; i < DM_MOTOR_NUM; ++i) { applied.dm[i] = clip(request.dm[i], MACHINE_DM_OUTPUT_LIMIT_NM); }
    }
    Joint_Sysid_Record(&frame, &request, &applied);
    memcpy(output_dm_torque_nm, applied.dm, sizeof(output_dm_torque_nm));
    memcpy(output, applied.dm, sizeof(applied.dm));
    memcpy(output + DM_MOTOR_NUM, applied.dji, sizeof(applied.dji));
    captured = telemetry;
    Vofa_Debug_Send(&frame);
    return captured_count;
}

#if SYSID_TEST_MODE == SYSID_GAS_SWEEP
__attribute__((visibility("default")))
uint8_t Pace_Target_Matches(uint32_t board_ms)
{
    float angle[2], torque[4];
    return Joint_Sysid_Read_Sweep_Target(board_ms, angle, torque);
}
#endif
