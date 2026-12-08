#pragma once

#include <cstdint>
#include <array>
#include <memory>
#include <string>
#include <vector>

class ShadowWorker {
public:
    ShadowWorker(const std::string &engine, const std::string &onnx_sha, uint64_t session);
    ~ShadowWorker();
    void receive(const uint8_t *frame, unsigned size);
    struct Result {
        std::vector<uint8_t> command;
        std::vector<uint8_t> pd_trace;
    };
    Result take_command();
    // Four u32 fields, H7 time in us, 150 inputs and six actions.
    using PolicyTrace = std::array<uint8_t, 648>;
    std::vector<PolicyTrace> take_policy_traces();

private:
    struct State;
    std::unique_ptr<State> state_;
};
