#ifndef CONTROL_TORQUE_GATE_H
#define CONTROL_TORQUE_GATE_H

#include "control_frame.h"
#include "torque_output.h"

#include <math.h>
#include <string.h>

/* True means the platform must withdraw output. Both platforms use the same final check. */
static inline uint8_t Control_Torque_Gate(torque_output_t *applied, const control_frame_t *frame,
                                         ctrl_strategy_t strategy, uint32_t fault,
                                         uint8_t output_enabled, uint8_t rl_normal)
{
    for (uint8_t i = 0u; i < DM_MOTOR_NUM; ++i)
    {
        if (!isfinite(applied->dm[i])) { applied->valid = 0u; }
    }
    for (uint8_t i = 0u; i < DJI_MOTOR_NUM; ++i)
    {
        if (!isfinite(applied->dji[i])) { applied->valid = 0u; }
    }
    if (!applied->valid || !frame->drive_permit || fault != FAULT_NONE ||
        !output_enabled || (strategy == CTRL_STRATEGY_RL && !rl_normal))
    {
        memset(applied, 0, sizeof(*applied));
        return 1u;
    }
    /* 所有策略的四髋输出统一限制为配置上限。 */
    {
        const float limit = (float)MACHINE_DM_OUTPUT_LIMIT_NM;
        for (uint8_t i = 0u; i < DM_MOTOR_NUM; ++i)
        {
            applied->dm[i] = fminf(limit, fmaxf(-limit, applied->dm[i]));
        }
    }
    return 0u;
}

#endif
