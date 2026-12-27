// Only the subset observed in the v55 snapshot. No vehicle ABI, no device I/O.
#pragma once
#include <array>
#include <cstdint>
namespace direct::control {
constexpr unsigned history_frames=5, observation_size=25, history_size=125;
enum class PolicyProfile {Walk, Step, Down};
struct PolicyInput {
    PolicyProfile profile = PolicyProfile::Step;
    uint64_t sequence=0, generation=1;
    int64_t requested_ns=0, step_prepare_ns=0;
    std::array<float,25> observation{};
    std::array<float,125> history{};
    bool mask_step_depth=false;
};
}
