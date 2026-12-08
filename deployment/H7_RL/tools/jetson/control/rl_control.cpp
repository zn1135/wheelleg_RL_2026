#include "rl_control.hpp"

#include "math_utils.h"

torque_output_t JetsonRlControl::tick(const control_frame_t &frame)
{
    torque_output_t output{};
    const auto &rc = frame.rc;
    const bool request = rc.online && rc.mode.rc_enable && rc.mode.engage &&
                         rc.mode.strategy == CTRL_STRATEGY_RL;
    float gravity[3]{};
    const bool valid = frame.drive_permit && frame.imu.online &&
                       RL_Observation_Project_Gravity(frame.imu.quat, gravity);
    const auto previous = recovery_.phase;
    RL_Recovery_Update(&recovery_, request, valid, gravity[2]);
    if (previous != recovery_.phase || !request)
    {
        RL_Observation_Reset(&observation_);
        RL_Torque_Reset(&torque_state_);
        action_ready_ = pending_ = action_unused_ = false;
        ++generation_;
    }
    if (!request) { map_ = {}; }
    if (!request || !valid || recovery_.phase != RL_RECOVERY_NORMAL)
    {
        // Do not reuse the previous gyro filter state after an invalid feedback tick.
        observation_.sample_valid = 0u;
        return output;
    }

    rl_motor_state_t motor{};
    RL_Motor_Map(&machine->rl, 2.0f * machine->hip.dm_pos_max, frame.motor_pos,
                 frame.motor_vel, frame.wheel_vel, frame.motor_valid, &map_, &motor);
    // The shared 200 Hz sampler applies the same gyro-X filter as H7.
    RL_Observation_Sample(&observation_, frame.imu.gyro_rad_s, frame.imu.quat, &motor, valid);
    if (!action_ready_ || frame.now_ms - action_ms_ >= machine->rl.timing.action_timeout_ms)
    {
        return output;
    }
    if (RL_Torque_Compute(&motor, &machine->rl, action_, &torque_state_, &output))
    {
        if (action_unused_)
        {
            RL_Observation_Set_Last_Action(&observation_, action_);
            action_unused_ = false;
        }
        if (observation_.warmup_steps < MACHINE_POLICY_DIV / MACHINE_RL_CTRL_DIV)
        {
            ++observation_.warmup_steps;
        }
    }
    return output;
}

bool JetsonRlControl::request_policy(const control_frame_t &frame, PolicyInput &input)
{
    if (recovery_.phase != RL_RECOVERY_NORMAL || !frame.drive_permit ||
        !frame.rc.online || !frame.rc.mode.engage || frame.rc.mode.strategy != CTRL_STRATEGY_RL)
    {
        return false;
    }
    const bool warmup = !observation_.history_initialized;
    if (!warmup && observation_.warmup_steps < MACHINE_POLICY_DIV / MACHINE_RL_CTRL_DIV)
    {
        return false;
    }
    rl_observation_sample_t sample{};
    const auto ready = RL_Observation_Read_Sample(&observation_, &sample);
    if (!RL_Observation_Build(&observation_, &machine->rl, &sample, &frame.rc, &recovery_, ready))
    {
        action_ready_ = pending_ = action_unused_ = false;
        ++generation_;
        RL_Observation_Reset(&observation_);
        return false;
    }
    if (warmup)
    {
        for (float &value : action_) { value = 0.0f; }
        RL_Observation_Set_Last_Action(&observation_, action_);
        action_ready_ = true;
        action_sequence_ = 0u;
        action_ms_ = frame.now_ms;
        return false;
    }
    memcpy(input.observation, observation_.obs, sizeof(input.observation));
    memcpy(input.history, observation_.history, sizeof(input.history));
    input.generation = generation_;
    input.sequence = ++sequence_;
    input.requested_ms = frame.now_ms;
    pending_ = true;
    return true;
}

bool JetsonRlControl::accept_policy(const PolicyInput &input, const float action[RL_ACTION_SIZE], uint32_t now_ms)
{
    if (!pending_ || input.generation != generation_ || input.sequence != sequence_ ||
        now_ms - input.requested_ms >= machine->rl.timing.action_timeout_ms ||
        !Float_Array_Finite(action, RL_ACTION_SIZE))
    {
        return false;
    }
    for (unsigned i = 0; i < RL_ACTION_SIZE; ++i) { action_[i] = clip(action[i], RL_ACTION_CLIP); }
    pending_ = false;
    action_ready_ = action_unused_ = true;
    action_sequence_ = input.sequence;
    action_ms_ = input.requested_ms;
    return true;
}
