/*
 * 检查映射后的IMU数值，归一化四元数、将欧拉角转rad并求竖直运动加速度m/s²。
 * 加速度计算按当前机型投影并扣重力；HI229字节解析和机器取轴在调用方完成。
 */

#include "Attitude_Algorithm.h"
#include "pitch_world.h"
#include "machine_config.h"
#include <math.h>
#include <string.h>

void Attitude_From_Sensor(imu_state_t *state, const float quat[4],
                          const float euler_deg[3], const float gyro_deg_s[3],
                          const float acc_g[3], uint32_t timestamp_ms)
{
    if (!state->online) { Attitude_Init(state); }
    const imu_cfg_t *cfg = &machine->imu;
    state->quat[0] = quat[0];
    for (uint8_t i = 0u; i < 3u; ++i)
    {
        state->quat[i + 1u] = (float)cfg->quat_sign[i] * quat[cfg->quat_src[i] + 1u];
        state->euler_deg[i] = (float)cfg->eul_sign[i] * euler_deg[cfg->eul_src[i]];
        state->gyro_rad_s[i] = (float)cfg->gyr_sign[i] * gyro_deg_s[cfg->gyr_src[i]] * 0.01745329251994f;
        state->acc_g[i] = (float)cfg->acc_sign[i] * acc_g[cfg->acc_src[i]];
    }
    state->online = Attitude_Update(state) ? 1u : 0u;
    state->pitch_world = 0.0f;
    state->pitch_world_valid = 0u;
    if (state->online)
    {
        state->pitch_world_valid = Pitch_World_Calc(
            state->euler_rad[ATTITUDE_ROLL], state->quat, &state->pitch_world) ? 1u : 0u;
    }
    state->last_timestamp_ms = timestamp_ms;
}

#define ATTITUDE_DEG_TO_RAD  0.01745329251994f
#define ATTITUDE_QUAT_NORM_MIN  0.001f

/* 世界竖直加速度 */
bool Attitude_Accel_Vertical(const imu_state_t *state, float *acceleration)
{
    float r20;
    float r21;
    float r22;
    float specific;
    const float *q;

    *acceleration = 0.0f;
    q = state->quat;
    r20 = 2.0f * (q[1] * q[3] - q[0] * q[2]);
    r21 = 2.0f * (q[2] * q[3] + q[0] * q[1]);
    r22 = 1.0f - 2.0f * (q[1] * q[1] + q[2] * q[2]);
    specific = r20 * state->acc_g[0] - r21 * state->acc_g[1] - r22 * state->acc_g[2];
    *acceleration = (specific - 1.0f) * 9.81f;
    return isfinite(*acceleration);
}

/* 初始化姿态 */
void Attitude_Init(imu_state_t *state)
{
    memset(state, 0, sizeof(*state));
    state->quat[0] = 1.0f;
}

/* 归一化、单位换算、竖直加速度及校验；调用方按返回值发布online。 */
bool Attitude_Update(imu_state_t *state)
{
    float q_norm;


    /* 归一化四元数 */
    q_norm = sqrtf(state->quat[0] * state->quat[0] + state->quat[1] * state->quat[1] + state->quat[2] * state->quat[2] + state->quat[3] * state->quat[3]);
    if (!isfinite(q_norm) || q_norm < ATTITUDE_QUAT_NORM_MIN)
        return false;

    for (uint8_t axis = 0u; axis < 4u; axis++)
    {
        state->quat[axis] /= q_norm;
    }

    /* 欧拉角 deg → rad */
    for (uint8_t axis = 0u; axis < 3u; axis++)
    {
        state->euler_rad[axis] = state->euler_deg[axis] * ATTITUDE_DEG_TO_RAD;
        if (!isfinite(state->euler_rad[axis]) || !isfinite(state->gyro_rad_s[axis]) || !isfinite(state->acc_g[axis]))
        {
            return false;
        }
    }

    return Attitude_Accel_Vertical(state, &state->accel_vertical);
}
