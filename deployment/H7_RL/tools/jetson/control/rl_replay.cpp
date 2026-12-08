#include "control_input.hpp"
#include "jetson_protocol.h"
#include "rl_control.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>

using Clock = JetsonFeedback::Clock;

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: jetson_rl_replay <feedback.jrl> <actions.txt>\n";
        return 2;
    }
    std::ifstream capture(argv[1], std::ios::binary);
    std::ifstream actions(argv[2]);
    if (!capture || !actions)
    {
        std::cerr << "could not open replay inputs\n";
        return 2;
    }

    JetsonControlInput input;
    JetsonRlControl controller;
    jrl_parser_t parser{};
    std::optional<uint64_t> origin;
    uint64_t next_tick_us = 0;
    uint64_t latest_us = 0;
    unsigned frames = 0, ticks = 0, policies = 0, valid_outputs = 0;
    bool engaged = false;
    std::cout << std::setprecision(9);

    auto tick = [&](uint64_t time_us) -> bool {
        const auto now = Clock::time_point{} + std::chrono::microseconds(time_us);
        auto frame = input.frame(now, engaged);
        // Simulated output permission for replay. No actuator is addressed.
        frame.drive_permit = frame.motor_valid && frame.imu.online &&
                             frame.imu.pitch_world_valid && frame.rc.online &&
                             frame.rc.mode.rc_enable;
        engaged = frame.drive_permit && frame.rc.mode.engage &&
                  frame.rc.mode.strategy == CTRL_STRATEGY_RL;
        if (ticks % MACHINE_RL_CTRL_DIV == 0)
        {
            auto torque = controller.tick(frame);
            valid_outputs += torque.valid != 0;
            std::cout << "pd," << time_us << ',' << unsigned(torque.valid);
            for (float value : torque.dm) { std::cout << ',' << value; }
            for (float value : torque.dji) { std::cout << ',' << value; }
            std::cout << '\n';
        }
        if (ticks++ % MACHINE_POLICY_DIV == 0)
        {
            JetsonRlControl::PolicyInput policy;
            if (controller.request_policy(frame, policy))
            {
                float action[RL_ACTION_SIZE]{};
                for (float &value : action)
                {
                    if (!(actions >> value) || !std::isfinite(value)) { return false; }
                }
                if (!controller.accept_policy(policy, action, frame.now_ms)) { return false; }
                ++policies;
                std::cout << "obs," << time_us << ',' << policy.sequence;
                for (float value : policy.observation) { std::cout << ',' << value; }
                for (float value : policy.history) { std::cout << ',' << value; }
                std::cout << '\n';
            }
        }
        return true;
    };

    for (char byte; capture.get(byte);)
    {
        const auto size = jrl_feed(&parser, static_cast<uint8_t>(byte));
        if (!size || (parser.data[5] != JRL_RAW_EVENT && parser.data[5] != JRL_SENSOR_SAMPLE)) { continue; }
        const auto timestamp = jrl_u64(parser.data + 24);
        if (!origin) { origin = timestamp; }
        const auto relative_us = timestamp >= *origin ? timestamp - *origin : 0;
        if (relative_us > latest_us && relative_us - latest_us > 1000000u)
        {
            std::cerr << "capture contains a time gap over one second\n";
            return 1;
        }
        while (next_tick_us < relative_us)
        {
            if (!tick(next_tick_us))
            {
                std::cerr << "missing or invalid replay action\n";
                return 1;
            }
            next_tick_us += 1000;
        }
        if (relative_us > latest_us) { latest_us = relative_us; }
        const auto arrival = Clock::time_point{} + std::chrono::microseconds(latest_us);
        frames += input.receive({parser.data, size}, arrival);
    }
    if (!capture.eof() || !frames || parser.used) { return 1; }
    if (next_tick_us == latest_us && !tick(next_tick_us)) { return 1; }
    std::cerr << "feedback_frames=" << frames << " ticks=" << ticks
              << " policy_calls=" << policies << " valid_pd_outputs=" << valid_outputs << '\n';
    return std::cout ? 0 : 1;
}
