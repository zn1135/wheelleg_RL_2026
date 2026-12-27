#pragma once
#include "control/control_types.hpp"
#include "control/rl/exp02.hpp"

namespace direct::control::exp02 {
// 单策略线程使用。仅在显式选择视觉联调时包装 v52 的普通路由。
template<class Legacy, class Vision>
class Router {
public:
    Router(Legacy& legacy, Vision& vision, Frames& frames, int64_t max_age_ns)
        : legacy_(legacy), vision_(vision), frames_(frames), max_age_(max_age_ns) {}

    // 切入时先清空状态，首张有效图必须在此时间之后采集。
    void enter(uint64_t generation, int64_t now_ns) {
        if (selected_)
            throw std::logic_error("Duplicate exp02 entry");
        session_.reset(now_ns);
        generation_ = generation;
        selected_ = true;
    }

    Action operator()(const PolicyInput& input) {
        if (input.profile == PolicyProfile::Step) {
            if (!selected_ || input.generation != generation_)
                throw std::runtime_error("Unprepared exp02 generation");
            return session_.step(vision_, frames_, input.observation, input.sequence,
                                 input.requested_ns, max_age_, input.mask_step_depth);
        }
        if (selected_) {
            session_.reset(input.requested_ns);
            selected_ = false;
            // 隔离切回后的旧图输入，直至 v52 自身历史已完全刷新。
            remaining_ = history_frames;
            return_generation_ = input.generation;
        }
        if (input.generation != return_generation_)
            remaining_ = 0;
        if (!remaining_)
            return legacy_(input);
        auto clean = input;
        if (remaining_ == history_frames) {
            std::fill(clean.observation.begin() + 19, clean.observation.end(), 0.f);
            for (unsigned i = 0; i < history_frames; ++i)
                std::copy(clean.observation.begin(), clean.observation.end(), history_.begin() + i * observation_size);
        } else {
            std::move(history_.begin() + observation_size, history_.end(), history_.begin());
            std::copy(clean.observation.begin(), clean.observation.end(), history_.end() - observation_size);
        }
        clean.history = history_;
        --remaining_;
        return legacy_(clean);
    }

private:
    Legacy& legacy_;
    Vision& vision_;
    Frames& frames_;
    int64_t max_age_;
    Session session_;
    bool selected_ = false;
    uint64_t generation_ = 0, return_generation_ = 0;
    unsigned remaining_ = 0;
    std::array<float, history_size> history_{};
};
}
