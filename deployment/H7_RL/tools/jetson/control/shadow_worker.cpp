#include "shadow_worker.hpp"

#include "control_input.hpp"
#include "shadow_command.hpp"
#include "tensorrt_policy.hpp"

#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>

struct ShadowWorker::State {
    struct Sample {
        std::vector<uint8_t> frame;
        JetsonFeedback::Clock::time_point received;
    };
    TensorRtPolicy policy;
    const uint64_t session;
    std::mutex mutex;
    std::condition_variable_any ready;
    std::deque<Sample> pending;
    Result result;
    std::deque<PolicyTrace> policy_traces;
    uint32_t latest_sequence{};
    bool overflow{};
    std::jthread worker;

    State(const std::string &engine, const std::string &sha, uint64_t session)
        : policy(engine, sha), session(session), worker([this](std::stop_token token) { run(token); })
    {
    }

    void run(std::stop_token token)
    {
        JetsonControlInput input;
        JetsonRlControl controller;
        bool engaged = false;
        try
        {
            while (!token.stop_requested())
            {
                std::unique_lock lock(mutex);
                if (!ready.wait(lock, token, [this] { return !pending.empty(); })) { break; }
                if (overflow)
                {
                    input = {};
                    controller = {};
                    engaged = false;
                    overflow = false;
                }
                auto sample = std::move(pending.front());
                pending.pop_front();
                lock.unlock();
                const auto *bytes = sample.frame.data();
                if (!input.receive(sample.frame, sample.received) || bytes[5] != JRL_SENSOR_SAMPLE) { continue; }
                const auto sequence = jrl_u32(bytes + 20);
                auto frame = input.frame(sample.received, engaged, MACHINE_RL_CTRL_DT);
                frame.drive_permit = frame.motor_valid && frame.imu.online && frame.imu.pitch_world_valid &&
                                     frame.rc.online && frame.rc.mode.rc_enable && frame.rc.mode.engage;
                engaged = frame.drive_permit && frame.rc.mode.strategy == CTRL_STRATEGY_RL;
                const auto torque = controller.tick(frame);
                const auto encoded = candidate(torque);
                const uint64_t board_us = jrl_u64(bytes + 24);
                Result response;
                response.command.resize(JRL_HEADER + JRL_MOTOR_COMMAND_BYTES + 4);
                jrl_motor_encode(response.command.data(), &encoded, session, sequence, board_us);
                if (torque.valid)
                {
                    const auto &pd = controller.pd_state();
                    response.pd_trace.resize(116);
                    auto *out = response.pd_trace.data();
                    jrl_p32(out, sequence);
                    jrl_p32(out + 4, controller.generation());
                    jrl_p32(out + 8, controller.applied_sequence());
                    jrl_p64(out + 12, board_us);
                    out += 20;
                    auto append = [&out](const float *values, unsigned count) {
                        for (unsigned i = 0; i < count; ++i, out += 4) { jrl_pf32(out, values[i]); }
                    };
                    append(controller.applied_action(), RL_ACTION_SIZE);
                    append(pd.pos, RL_LEG_MOTOR_NUM);
                    append(pd.vel, RL_ACTION_SIZE);
                    append(pd.target, RL_ACTION_SIZE);
                    jrl_pf32(out, frame.imu.gyro_rad_s[0]);
                    jrl_pf32(out + 4, controller.filtered_gyro_x());
                }
                {
                    std::lock_guard guard(mutex);
                    if (!overflow && latest_sequence == sequence) { result = std::move(response); }
                }
                JetsonRlControl::PolicyInput observation;
                if (sequence % (MACHINE_POLICY_DIV / MACHINE_RL_CTRL_DIV) == 0 &&
                    controller.request_policy(frame, observation))
                {
                    const auto action = policy.run(observation);
                    const auto now = JetsonFeedback::Clock::now().time_since_epoch();
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
                    const bool accepted = controller.accept_policy(observation, action.data(), static_cast<uint32_t>(ms));
                    PolicyTrace trace{};
                    jrl_p32(trace.data(), sequence);
                    jrl_p32(trace.data() + 4, observation.generation);
                    jrl_p32(trace.data() + 8, observation.sequence);
                    jrl_p32(trace.data() + 12, accepted);
                    jrl_p64(trace.data() + 16, board_us);
                    auto *out = trace.data() + 24;
                    for (float value : observation.observation) { jrl_pf32(out, value); out += 4; }
                    for (float value : observation.history) { jrl_pf32(out, value); out += 4; }
                    for (float value : action) { jrl_pf32(out, value); out += 4; }
                    std::lock_guard guard(mutex);
                    if (policy_traces.size() == 64) { policy_traces.pop_front(); }
                    policy_traces.push_back(trace);
                }
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "Shadow worker stopped: " << error.what() << '\n';
            std::lock_guard guard(mutex);
            result = {};
        }
    }
};

ShadowWorker::ShadowWorker(const std::string &engine, const std::string &onnx_sha, uint64_t session)
    : state_(std::make_unique<State>(engine, onnx_sha, session)) {}
ShadowWorker::~ShadowWorker() = default;

void ShadowWorker::receive(const uint8_t *frame, unsigned size)
{
    if (size < JRL_HEADER + 4 || jrl_u64(frame + 8) != state_->session ||
        (frame[5] != JRL_RAW_EVENT && frame[5] != JRL_SENSOR_SAMPLE)) { return; }
    std::lock_guard guard(state_->mutex);
    if (state_->pending.size() >= 256)
    {
        state_->pending.clear();
        state_->result = {};
        state_->overflow = true;
    }
    if (frame[5] == JRL_SENSOR_SAMPLE)
    {
        state_->latest_sequence = jrl_u32(frame + 20);
        state_->result = {};
    }
    state_->pending.push_back({{frame, frame + size}, JetsonFeedback::Clock::now()});
    state_->ready.notify_one();
}

ShadowWorker::Result ShadowWorker::take_command()
{
    std::lock_guard guard(state_->mutex);
    Result result;
    std::swap(result, state_->result);
    return result;
}

std::vector<ShadowWorker::PolicyTrace> ShadowWorker::take_policy_traces()
{
    std::deque<PolicyTrace> traces;
    {
        std::lock_guard guard(state_->mutex);
        traces.swap(state_->policy_traces);
    }
    return {traces.begin(), traces.end()};
}
