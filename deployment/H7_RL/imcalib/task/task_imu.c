/*
 * 从HI229取新样本，按机器配置映射轴和符号，换算单位并校验姿态。
 * 计算供大角度恢复使用的pitch_world后发布；断流发布online=0、pitch_world_valid=0。
 */

#include "robot_control.h"
#include "robot_state.h"
#include "hi229.h"
#include "Attitude_Algorithm.h"
void imu_task_init(void)
{
    Attitude_Init(&imu_state);
}

/* 解析并去重HI229样本，按机器表取轴/符号，将角速度换为rad/s，计算pitch_world后发布。
 * 离线时清online与pitch_world_valid；相同模块时间戳不重复发布。 */
void imu_task_body(void)
{
    hi229_data_t sample;
    imu_state_t next = imu_state;

    HI229_Process();
    if (!HI229_Online())
    {
        next.online = 0u;
        next.pitch_world = 0.0f;
        next.pitch_world_valid = 0u;
        Robot_Feedback_Publish_Imu(&next);
        return;
    }
    sample = HI229_Snapshot();

    /* 去重 */
    if (next.online && sample.ts == next.last_timestamp_ms)
        return;

    Attitude_From_Sensor(&next, sample.quat, sample.eul, sample.gyr, sample.acc, sample.ts);
#if MACHINE_LATENCY_CAPTURE_ENABLE
    next.received_ns = sample.received_ns;
#endif
    Robot_Feedback_Publish_Imu(&next);
}
