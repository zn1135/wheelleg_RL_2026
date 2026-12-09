#ifndef PACE2_PROCESS_H
#define PACE2_PROCESS_H
#include <stdint.h>

#define PACE2_PD_US 2000u
#define PACE2_SEGMENT_US 30000000u
#define PACE2_SEGMENTS 8u
#define PACE2_AMPLITUDE_RAD 0.20f /* 用户确认：四轴正式正扫/反扫均直接使用此峰值。 */
#define PACE2_KP 20.0f
#define PACE2_KD 1.0f
/* 仅自动准备阶段使用；正式扫频仍为上方P20/D1，无动态前馈。 */
#define PACE2_PREP_LENGTH_M 0.255f
#define PACE2_PREP_SWING_RAD 0.0f
#define PACE2_PREP_KP 60.0f
#define PACE2_PREP_KD 2.0f
#define PACE2_PREP_MOVE_US 3000000u
#define PACE2_PREP_STABLE_US 300000u
#define PACE2_PREP_LENGTH_TOL_M 0.010f

typedef enum { PACE2_PREP=0, PACE2_PREHOLD, PACE2_SWEEP, PACE2_POSTHOLD,
               PACE2_WAIT, PACE2_DONE, PACE2_BLOCKED, PACE2_EXIT, PACE2_READY } pace2_phase_t;
typedef enum { PACE2_OK=0, PACE2_INPUT, PACE2_STALE, PACE2_GEOMETRY,
               PACE2_SATURATED, PACE2_EXITED, PACE2_NOT_READY } pace2_reason_t;
typedef struct {
    float center[4], target[4], raw_nm[4]; /* 固件连续坐标rad/Nm，不改标定。 */
    uint64_t begin_us;
    uint32_t elapsed_us, trial;
    uint16_t completed_mask;
    uint8_t next_segment, segment, phase, pd_active, blocked, saturated, reason, finish_pending;
} pace2_process_t;

typedef struct {
    float start_target[4], goal[4], target[4], raw_nm[4];
    uint64_t begin_us, stable_since_us;
    uint32_t elapsed_us;
    uint8_t started, ready, saturated;
} pace2_prepare_t;

uint8_t Pace2_Prepare_Begin(pace2_prepare_t *state, uint64_t now_us, const float q[4],
    const float dq[4], const float previous_nm[4], const float feedforward_nm[4], const float goal[4]);
/* errors={最大双腿长度误差m,最大双腿摆角误差rad}；未就绪继续保持，不另设超时撤力。 */
uint8_t Pace2_Prepare_Step(pace2_prepare_t *state, uint64_t now_us, const float q[4],
    const float dq[4], const float feedforward_nm[4], const float errors[2], float torque[4]);

/* 退出清保持/锁止；保留本次上电已完成段，失败段下一次重采。 */
void Pace2_Release(pace2_process_t *state);
void Pace2_Abort(pace2_process_t *state, pace2_reason_t reason);
void Pace2_Commit(pace2_process_t *state);
uint8_t Pace2_Begin(pace2_process_t *state, uint64_t now_us, const float q[4],
                    const float dq[4], const float previous_nm[4], const float extra_nm[4]);
void Pace2_Target(uint8_t segment, uint32_t elapsed_us, const float center[4],
                  const int8_t sign[6], float target[4]);
uint8_t Pace2_Step(pace2_process_t *state, uint64_t now_us, const float q[4],
                   const float dq[4], const int8_t sign[6], const float extra_nm[4], float torque[4]);
#endif
