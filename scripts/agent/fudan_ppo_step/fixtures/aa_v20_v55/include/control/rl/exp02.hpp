#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace direct::control::exp02 {
using Obs = std::array<float, 25>;
using Depth = std::array<float, 27 * 48>;
using State = std::array<float, 229>;
using Action = std::array<float, 6>;

struct Result {
    Action action{};
    State state{};
};

template<class T>
bool finite(const T& data) {
    return std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); });
}

// 输入为 848×480 原生 Z16，stride 单位为像素，scale 单位为米/计数。
inline Depth preprocess(const uint16_t* raw, size_t stride, float scale) {
    if (!raw || stride < 848 || !std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Invalid D430 frame");
    Depth depth{};
    for (int i = 0; i < 27; ++i) {
        const auto row = raw + stride * ((2 * i + 1) * 480 / 54);
        for (int j = 0; j < 48; ++j) {
            const int x = (2 * j + 1) * 848 / 96;
            const float z = x < 59 ? 0.f : row[x] * scale;
            if (z >= .25f && z <= 2.5f)
                depth[i * 48 + j] = (z - .25f) / 2.25f;
        }
    }
    return depth;
}

// 单采集线程发布。无效帧也覆盖旧帧，避免断流时掩盖错误。
class Frames {
public:
    void publish(const Depth& depth, int64_t capture_ns) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (capture_ns <= stamp_) {
            usable_ = false;
            return;
        }
        stamp_ = capture_ns;
        depth_ = depth;
        // 归一化深度允许整帧为零，像素数量不参与控制许可判断。
        usable_ = std::all_of(depth.begin(), depth.end(), [](float x) { return x >= 0 && x <= 1; });
    }

    bool read(Depth& out, int64_t now, int64_t max_age, int64_t reset_ns) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock || !usable_ || stamp_ <= reset_ns || stamp_ > now || now - stamp_ > max_age)
            return false;
        out = depth_;
        return true;
    }

private:
    std::mutex mutex_;
    Depth depth_{};
    int64_t stamp_ = 0;
    bool usable_ = false;
};

// 每个推理实例独占。调用方提供单调采集时间、连续策略拍号和已缩放的本体观测。
class Session {
public:
    void reset(int64_t now) {
        state_ = {};
        previous_ = {};
        active_ = false;
        armed_ = now >= 0;
        reset_ns_ = now;
        last_ns_ = now;
    }

    template<class Engine>
    Action step(Engine& engine, Frames& frames, Obs obs, uint64_t sequence, int64_t now, int64_t max_age,
                bool mask_depth = false) {
        Depth depth;
        const bool ready = armed_ && now > last_ns_ && (!active_ || sequence == last_ + 1);
        armed_ = false; // 任何异常后只能显式复位并等待新图。
        if (!ready || max_age <= 0 || !frames.read(depth, now, max_age, reset_ns_))
            throw std::runtime_error("exp02 sequence or depth invalid");
        std::copy(previous_.begin(), previous_.end(), obs.begin() + 19);
        if (!finite(obs))
            throw std::runtime_error("exp02 observation invalid");
        for (auto& x : obs)
            x = std::clamp(x, -100.f, 100.f);
        // 停车只遮挡本拍副本，仍检查相机并连续推进网络状态。
        if (mask_depth)
            depth.fill(0.f);
        auto result = engine.run(obs, depth, state_);
        if (!finite(result.action) || !finite(result.state) || result.state.back() != 1.f)
            throw std::runtime_error("exp02 output invalid");
        for (auto& x : result.action)
            x = std::clamp(x, -100.f, 100.f);
        previous_ = result.action;
        state_ = result.state;
        last_ = sequence;
        last_ns_ = now;
        active_ = armed_ = true;
        return previous_;
    }

private:
    State state_{};
    Action previous_{};
    uint64_t last_ = 0;
    int64_t reset_ns_ = 0, last_ns_ = 0;
    bool active_ = false, armed_ = false;
};
}
