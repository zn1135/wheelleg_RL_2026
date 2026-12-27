#pragma once
#include "control/rl/exp02_router.hpp"
#include <chrono>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <optional>
#include <string>

namespace direct::control::exp02 {
// 生产端在 tmpfs 中原子替换一帧。只在策略线程读取，不等待新图。
struct Packet {
    uint64_t magic = 0;
    int64_t arrival_ns = 0;
    uint64_t number = 0;
    int64_t capture_ns = 0;
    Depth depth{};
};
inline constexpr uint64_t packet_magic = 0x4443343330455832ULL;
static_assert(sizeof(Packet) == 32 + 27 * 48 * 4);

inline Packet latest(const std::string& path) {
    Packet p;
    int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0)
        throw std::runtime_error("D430 stream unavailable");
    struct stat st{};
    const bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == sizeof(p) &&
                       !(st.st_mode & 0022) && read(fd, &p, sizeof(p)) == sizeof(p);
    close(fd);
    if (!valid || p.magic != packet_magic)
        throw std::runtime_error("D430 packet format");
    return p;
}

inline int64_t clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

template<class Legacy, class Vision>
class Live {
public:
    Live(Legacy& legacy, Vision& vision, int64_t max_age_ns)
        : legacy_(legacy), vision_(vision), max_age_(max_age_ns) {
        if (max_age_ <= 0)
            throw std::invalid_argument("D430 age limit required");
    }

    // 单代次只允许连续策略拍，失败后本段锁定，切回普通档才允许重新进入。
    template<class Read, class Clock>
    Action infer(const PolicyInput& input, Read read_frame, Clock clock) {
        if (!route_ || generation_ != input.generation) {
            generation_ = input.generation;
            route_.emplace(legacy_, vision_, frames_, max_age_);
            selected_ = false;
        }
        if (input.profile != PolicyProfile::Step) {
            selected_ = false;
            return (*route_)(input);
        }
        if (!selected_) {
            selected_ = true;
            failed_ = false;
            start_ = input.step_prepare_ns;
            route_->enter(input.generation, start_);
        }
        if (failed_)
            throw std::runtime_error("D430 Step locked after fault");
        failed_ = true;
        const Packet p = read_frame();
        const auto now = clock();
        if (start_ <= 0 || start_ > input.requested_ns || now < input.requested_ns ||
            now - input.requested_ns >= 10000000 || p.capture_ns <= start_ ||
            p.capture_ns > p.arrival_ns || p.arrival_ns > now || now - p.capture_ns > max_age_ ||
            p.capture_ns < last_stamp_ || (p.capture_ns == last_stamp_ && p.number != number_) ||
            (p.capture_ns > last_stamp_ && last_stamp_ && p.number <= number_))
            throw std::runtime_error("D430 timing or continuity");
        if (p.capture_ns > last_stamp_) {
            frames_.publish(p.depth, p.capture_ns);
            last_stamp_ = p.capture_ns;
            number_ = p.number;
        }
        // 以实际取图时刻判龄，控制器的 request_ns 仍保留原始调度时间。
        auto current = input;
        current.requested_ns = now;
        const Action result = (*route_)(current);
        const auto end = clock();
        if (end < now || end - input.requested_ns >= 10000000 || end - last_stamp_ > max_age_)
            throw std::runtime_error("exp02 deadline exceeded");
        failed_ = false;
        return result;
    }

private:
    Legacy& legacy_;
    Vision& vision_;
    int64_t max_age_;
    Frames frames_;
    std::optional<Router<Legacy, Vision>> route_;
    uint64_t generation_ = 0, number_ = 0;
    int64_t start_ = 0, last_stamp_ = 0;
    bool selected_ = false, failed_ = false;
};
}
