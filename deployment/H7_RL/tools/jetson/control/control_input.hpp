#pragma once

#include "feedback.hpp"
#include "control_frame.h"

class JetsonControlInput {
public:
    JetsonControlInput();
    bool receive(std::span<const uint8_t> frame, JetsonFeedback::Clock::time_point now);
    const robot_feedback_t &update(JetsonFeedback::Clock::time_point now, bool control_engaged,
                                   float command_dt = MACHINE_TICK_DT);
    control_frame_t frame(JetsonFeedback::Clock::time_point now, bool control_engaged,
                          float command_dt = MACHINE_TICK_DT);

private:
    JetsonFeedback feedback_{};
    robot_feedback_t input_{};
};
