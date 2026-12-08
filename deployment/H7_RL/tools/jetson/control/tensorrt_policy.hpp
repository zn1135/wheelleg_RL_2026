#pragma once

#include "rl_control.hpp"

#include <array>
#include <memory>
#include <string>

class TensorRtPolicy {
public:
    explicit TensorRtPolicy(const std::string &engine, const std::string &expected_sha);
    ~TensorRtPolicy();
    std::array<float, RL_ACTION_SIZE> run(const JetsonRlControl::PolicyInput &input);

private:
    struct Implementation;
    std::unique_ptr<Implementation> implementation_;
};
