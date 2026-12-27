#pragma once
#include "control/rl/exp02_live.hpp"

namespace direct::control {

// 同一拍、未缩放的物理命令。上层独立判定链路有效性与主动停车意图。
struct AaCommand {
    bool link_valid;
    bool valid_stop;
    float vx;
    float yaw;
};

// 包装 v55 的 Live，所有档位都从同一实例经过，保留切出复位和原故障联锁。
template<class Legacy, class Vision>
class AaV20Step {
public:
    AaV20Step(Legacy& legacy, Vision& vision, int64_t max_age_ns)
        : live_(legacy, vision, max_age_ns) {}

    template<class Read, class Clock>
    exp02::Action infer(const PolicyInput& input, AaCommand cmd, Read read, Clock clock) {
        if (input.profile != PolicyProfile::Step) {
            auto action = live_.infer(input, read, clock);
            locked_ = false;
            return action;
        }
        if (locked_)
            throw std::runtime_error("A-A Step locked until profile exit");
        locked_ = true; // 异常向上交给原撤许可路径，不返回零动作或上拍动作。
        if (!cmd.link_valid || !std::isfinite(cmd.vx) || !std::isfinite(cmd.yaw))
            throw std::runtime_error("A-A invalid command");
        auto tick = input;
        tick.mask_step_depth = cmd.valid_stop && std::abs(cmd.vx) < 1e-4f &&
                               std::abs(cmd.yaw) < 1e-4f;
        // 仅遮挡 Session 的本拍副本。Live 仍检查新鲜度、序号和推理截止时间。
        auto action = live_.infer(tick, read, clock);
        locked_ = false;
        return action;
    }

private:
    exp02::Live<Legacy, Vision> live_;
    bool locked_ = false;
};
}
