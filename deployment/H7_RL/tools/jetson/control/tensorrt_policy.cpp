#include "tensorrt_policy.hpp"

#include "inference.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

struct TensorRtPolicy::Implementation {
    jrl::Inference network;
    Implementation(const std::string &engine, const std::string &sha) : network(engine, sha) {}
};

TensorRtPolicy::TensorRtPolicy(const std::string &engine, const std::string &expected_sha)
    : implementation_(std::make_unique<Implementation>(engine, expected_sha))
{
}

TensorRtPolicy::~TensorRtPolicy() = default;

std::array<float, RL_ACTION_SIZE> TensorRtPolicy::run(const JetsonRlControl::PolicyInput &input)
{
    jrl::Input values{};
    std::copy_n(input.observation, RL_OBS_SIZE, values.begin());
    std::copy_n(input.history, RL_HISTORY_SIZE, values.begin() + RL_OBS_SIZE);
    if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }))
    {
        throw std::runtime_error("non-finite policy input");
    }
    auto output = implementation_->network.run(values);
    if (!std::all_of(output.begin(), output.end(), [](float value) { return std::isfinite(value); }))
    {
        throw std::runtime_error("non-finite policy output");
    }
    return output;
}
