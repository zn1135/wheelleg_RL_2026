#pragma once

#include "jetson_motor_command.h"
#include "torque_output.h"
#include "machine_config.h"
#include <algorithm>

/* Encoded command bytes are for H7 shadow validation only. */
inline jrl_motor_command_t candidate(const torque_output_t &torque)
{
    jrl_motor_command_t result{};
    result.withdraw = !torque.valid;
    if (result.withdraw) { return result; }
    const float max_torque = machine->hip.dm_trq_max;
    for (unsigned i = 0; i < DM_MOTOR_NUM; ++i)
    {
        const float value = std::clamp(torque.dm[i] * machine->hip.dm_sign[i].out, -max_torque, max_torque);
        const auto raw = static_cast<uint16_t>((value + max_torque) / (max_torque - (-max_torque)) * 4095.0f);
        auto *bytes = result.can + 8 * i;
        bytes[0] = 0x0f;
        bytes[1] = 0xff;
        bytes[2] = 0xff;
        bytes[3] = 0xf0;
        bytes[6] = static_cast<uint8_t>(raw >> 8);
        bytes[7] = static_cast<uint8_t>(raw);
    }
    const float per_raw = (6.0f / 16384.0f) * (machine->wheel.dji_gear_ratio / 19.2f);
    for (unsigned i = 0; i < DJI_MOTOR_NUM; ++i)
    {
        const int value = static_cast<int>(torque.dji[i] * machine->wheel.dji_sign[i].out / per_raw);
        const auto raw = static_cast<uint16_t>(std::clamp(value, -16384, 16384));
        auto *bytes = result.can + 32 + 2 * (1 - i);
        bytes[0] = static_cast<uint8_t>(raw >> 8);
        bytes[1] = static_cast<uint8_t>(raw);
    }
    return result;
}
