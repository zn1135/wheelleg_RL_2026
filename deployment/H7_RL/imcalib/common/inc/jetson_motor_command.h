#ifndef JETSON_MOTOR_COMMAND_H
#define JETSON_MOTOR_COMMAND_H

#include "jetson_protocol.h"

enum { JRL_MOTOR_CAN_BYTES = 40, JRL_MOTOR_COMMAND_BYTES = 41 };

typedef struct {
    uint8_t withdraw;
    uint8_t can[JRL_MOTOR_CAN_BYTES]; /* 左前、左后、右前、右后、双轮组帧，各8字节。 */
} jrl_motor_command_t;

typedef struct {
    uint32_t sequence;
    uint32_t source_ms;
    uint8_t accepted;
    jrl_motor_command_t command;
} jrl_motor_command_state_t;

static inline unsigned jrl_motor_encode(uint8_t *frame, const jrl_motor_command_t *command,
                                       uint64_t session, uint32_t sequence, uint64_t source_us)
{
    jrl_header(frame, JRL_MOTOR_COMMAND, JRL_MOTOR_COMMAND_BYTES, session, 0, sequence, source_us);
    frame[JRL_HEADER] = command->withdraw ? 1u : 0u;
    if (command->withdraw)
    {
        memset(frame + JRL_HEADER + 1, 0, JRL_MOTOR_CAN_BYTES);
    }
    else
    {
        memcpy(frame + JRL_HEADER + 1, command->can, JRL_MOTOR_CAN_BYTES);
    }
    return jrl_finish(frame);
}

/* frame 已经通过 JRL CRC 和长度检查，source_ms 使用 H7 发出的拍时间。 */
static inline uint8_t jrl_motor_accept(jrl_motor_command_state_t *state, const uint8_t *frame,
                                      uint64_t session, uint32_t expected_sequence,
                                      uint32_t expected_source_ms, uint32_t now_ms,
                                      uint32_t command_lifetime_ms)
{
    const uint32_t sequence = jrl_u32(frame + 20);
    if (!session || frame[5] != JRL_MOTOR_COMMAND ||
        jrl_u16(frame + 6) != JRL_MOTOR_COMMAND_BYTES || jrl_u64(frame + 8) != session ||
        jrl_u32(frame + 16) != 0u || sequence != expected_sequence ||
        jrl_u64(frame + 24) != (uint64_t)expected_source_ms * 1000u ||
        now_ms - expected_source_ms >= command_lifetime_ms || frame[JRL_HEADER] > 1u ||
        (state->accepted && (int32_t)(sequence - state->sequence) <= 0))
    {
        return 0u;
    }
    state->sequence = sequence;
    state->source_ms = expected_source_ms;
    state->accepted = 1u;
    state->command.withdraw = frame[JRL_HEADER];
    if (state->command.withdraw)
    {
        memset(state->command.can, 0, sizeof(state->command.can));
    }
    else
    {
        memcpy(state->command.can, frame + JRL_HEADER + 1, sizeof(state->command.can));
    }
    return 1u;
}

static inline uint8_t jrl_motor_withdraw_required(const jrl_motor_command_state_t *state,
                                                 uint8_t usb_available, uint32_t now_ms,
                                                 uint32_t command_lifetime_ms)
{
    return !usb_available || !state->accepted || state->command.withdraw ||
           now_ms - state->source_ms >= command_lifetime_ms;
}

#endif
