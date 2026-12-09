#ifndef PACE2_TYPES_H
#define PACE2_TYPES_H
#include <stdint.h>
#define PACE2_LAYOUT_ID 2026120606u /* v6：高频正式8段；336追加本段目标偏移峰值rad。 */
#define PACE2_PAYLOAD_BYTES 340u
enum { PACE2_F_PD=1u, PACE2_F_VALID=2u, PACE2_F_READY=4u, PACE2_F_WAIT=8u,
       PACE2_F_BLOCKED=16u, PACE2_F_EXIT=32u, PACE2_F_TX_OK=64u,
       PACE2_F_FORWARD=128u, PACE2_F_PREPARING=256u };
typedef struct {
    uint64_t control_ns, rx_ns[4], tx_begin_ns[4], tx_end_ns[4];
    uint32_t trial, segment, elapsed_us, flags, fault, reason, saturated, dt_us, completed_mask;
    uint8_t phase, dataset, band, axis, tx_status[4], error[4];
    int8_t sign[4];
    float target[4], q[4], dq[4], raw_nm[4], request_nm[4], feedback_nm[4];
    float wheel_nm[2], geometry[4], length_reference[2], auxiliary_nm[4], quat[4];
    float kp, kd; /* 实际本拍控制增益；正式20/1、准备60/2、纯补偿过渡0/0。 */
    float amplitude_rad; /* 扫频偏移峰值，不是中心或电机力矩；准备段亦记录配方。 */
} pace2_sample_t;
#endif
