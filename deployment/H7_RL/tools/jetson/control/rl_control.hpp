#pragma once

#include "control_frame.h"
#include "rl_observation.h"
#include "rl_torque.h"

class JetsonRlControl {
public:
    struct PolicyInput {
        float observation[RL_OBS_SIZE]{};
        float history[RL_HISTORY_SIZE]{};
        uint32_t generation{};
        uint32_t sequence{};
        uint32_t requested_ms{};
    };

    // Call tick at 200 Hz and request_policy at 100 Hz on the control thread.
    torque_output_t tick(const control_frame_t &frame);
    bool request_policy(const control_frame_t &frame, PolicyInput &input);
    bool accept_policy(const PolicyInput &input, const float action[RL_ACTION_SIZE], uint32_t now_ms);
    const rl_torque_state_t &pd_state() const { return torque_state_; }
    const float *applied_action() const { return action_; }
    uint32_t applied_sequence() const { return action_sequence_; }
    uint32_t generation() const { return generation_; }
    float filtered_gyro_x() const { return observation_.sample.gyro[0]; }

private:
    rl_motor_map_state_t map_{};
    rl_observation_state_t observation_{};
    rl_recovery_state_t recovery_{};
    rl_torque_state_t torque_state_{};
    float action_[RL_ACTION_SIZE]{};
    uint32_t generation_{}, sequence_{}, action_ms_{};
    uint32_t action_sequence_{};
    bool action_ready_{}, pending_{}, action_unused_{};
};
