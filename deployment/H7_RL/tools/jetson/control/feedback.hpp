#pragma once

#include "feedback_snapshot.h"

#include <array>
#include <chrono>
#include <span>

struct JetsonFeedback {
    using Clock = std::chrono::steady_clock;
    struct ImuSample {
        std::array<float, 3> euler_deg{}, gyro_deg_s{}, acceleration_g{};
        std::array<float, 4> quaternion{};
        uint32_t timestamp_ms{};
        bool online{};
    };

    bool receive(std::span<const uint8_t> frame, Clock::time_point now);
    motor_state_t motors(Clock::time_point now) const;
    dr16_t remote(Clock::time_point now) const;
    ImuSample imu(Clock::time_point now) const;

private:
    struct HipHistory {
        Clock::time_point received{};
        uint16_t angle{};
        int32_t turns{};
        uint8_t status{};
        bool seen{};
    };
    bool receive_motor(const uint8_t *payload, Clock::time_point now);
    void receive_sensors(const uint8_t *payload, Clock::time_point now);
    motor_state_t motor_{};
    std::array<HipHistory, DM_MOTOR_NUM> hips_{};
    std::array<Clock::time_point, DJI_MOTOR_NUM> wheel_received_{};
    std::array<bool, DJI_MOTOR_NUM> wheel_seen_{};
    dr16_t rc_{};
    ImuSample imu_{};
    Clock::time_point rc_received_{}, imu_received_{};
};
