/* 由实体髋反馈生成五连杆输入，供板端及主机控制复用。 */
#ifndef LEG_FEEDBACK_H
#define LEG_FEEDBACK_H

#include "feedback_snapshot.h"
#include <string.h>

static inline void Leg_Feedback_Update(const dm_motor_state_t *motor,
                                       uint8_t front, uint8_t rear, leg_state_t *leg)
{
    if (motor->online[front] && motor->online[rear])
    {
        /* 杆长向后为零点。 */
        leg->input.hip_f = motor->pos_zero_rad[front] + LEG_PI;
        leg->input.hip_b = motor->pos_zero_rad[rear];
        leg->input.d_hip_f = motor->vel_rad_s[front];
        leg->input.d_hip_b = motor->vel_rad_s[rear];
        (void)Leg_Solve(leg);
    }
    else
    {
        memset(&leg->output, 0, sizeof(leg->output));
    }
}

#endif
