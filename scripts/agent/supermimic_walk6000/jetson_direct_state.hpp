#pragma once
// SuperMimic direct-v2，观测与 139 维记忆的离线示例。没有硬件写入接口。
#include <array>
#include <cmath>
#include <cstdint>

namespace sm_direct {
using Observation = std::array<float, 25>;
using Memory = std::array<float, 139>;
using Actions = std::array<float, 6>;

struct Input {
    // Body axes already mapped by the old-car logger. No further X low-pass.
    std::array<float, 3> gyro;       // body_g{x,y,z}_rad_s
    std::array<float, 4> raw_quat;  // quat_w, x, y, z before the old-car IMU axis transform
    std::array<float, 4> q;          // LF LR RF RR 原始方向位置 (rad)，需由上游完成整圈分支选择
    std::array<float, 6> dq;         // physical velocity LF LR RF RR LW RW (rad/s)
    float vx, yaw_rate, height;      // model commands in m/s, rad/s, m
};

inline bool make_observation(const Input& x, Observation& obs) {
    constexpr float pitch = -2.f * 3.14159265358979323846f / 180.f;
    constexpr float nominal[4] = {-0.60472055446f, 0.60832417262f, 0.60472055446f, -0.60832417262f};
    constexpr float sign[6] = {1,1,-1,-1,1,-1};
    constexpr int order[6] = {0,1,4,2,3,5};
    // 对齐旧车 FeedbackEstimator 和 RlController 的四元数顺序与俯仰参考。
    const auto& raw = x.raw_quat;
    std::array<float, 4> q = {raw[0], -raw[2], raw[1], raw[3]};
    float n = 0.f;
    for (float v : q) n += v*v;
    if (!std::isfinite(n) || n < 1.e-6f) return false;
    n = std::sqrt(n);
    for (float& v : q) v /= n;
    const float gx = 2*(q[0]*q[2]-q[1]*q[3]);
    const float gy = -2*(q[0]*q[1]+q[2]*q[3]);
    const float gz = 2*(q[1]*q[1]+q[2]*q[2])-1;
    const float c = std::cos(pitch), s = std::sin(pitch);
    obs.fill(0);
    for (int i=0; i<3; ++i) obs[i] = x.gyro[i] * 0.25f;
    obs[3] = c*gx+s*gz;
    obs[4] = gy;
    obs[5] = c*gz-s*gx;
    obs[6] = x.vx * 2;
    obs[7] = x.yaw_rate * 0.25f;
    obs[8] = x.height * 5;
    for (int i=0; i<4; ++i) obs[9+i] = sign[i]*x.q[i] - nominal[i];
    for (int i=0; i<6; ++i) obs[13+i] = sign[order[i]]*x.dq[order[i]]*0.05f;
    // The previous base actions live inside memory, not in the six unused slots.
    for (float v:obs) if (!std::isfinite(v)) return false;
    return true;
}

// Single-threaded transaction for a diagnostic runner. No PD, CAN or output enable.
class ShadowMemory {
    Memory state_{};
    std::uint64_t episode_=0, seq_=0;
    bool active_=false, pending_=false, have_seq_=false;
public:
    void stop() {state_.fill(0); active_=pending_=have_seq_=false;}
    void start(std::uint64_t episode) {stop(); episode_=episode; active_=true;}
    const Memory& input() const {return state_;}
    bool begin(std::uint64_t episode, std::uint64_t seq, bool input_ok) {
        if (!active_ || episode!=episode_ || pending_ || !input_ok || (have_seq_ && seq!=seq_+1)) {
            stop();
            return false;
        }
        seq_=seq;
        pending_=true;
        return true;
    }
    bool finish(std::uint64_t episode, std::uint64_t seq, bool accepted,
                const Actions& a, const Memory& next) {
        if (!active_ || !pending_ || !accepted || episode!=episode_ || seq!=seq_) {
            stop();
            return false;
        }
        for (int i=0; i<6; ++i) {
            if (!std::isfinite(a[i]) || std::fabs(a[i]) > ((i==2 || i==5) ? 15.f : 6.f)) {
                stop();
                return false;
            }
        }
        for (float v:next) if (!std::isfinite(v)) {stop(); return false;}
        if (next[132]!=1.f) {stop(); return false;}
        state_=next;
        have_seq_=true;
        pending_=false;
        return true;
    }
};
} // namespace sm_direct
