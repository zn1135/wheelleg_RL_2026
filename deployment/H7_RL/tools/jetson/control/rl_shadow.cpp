#include "control_input.hpp"
#include "jetson_motor_command.h"
#include "shadow_command.hpp"
#include "tensorrt_policy.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <iostream>
#include <poll.h>
#include <random>
#include <stdexcept>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

using Clock = JetsonFeedback::Clock;
using namespace std::chrono_literals;

namespace {
class Serial {
public:
    explicit Serial(const char *path) : fd(open(path, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC))
    {
        if (fd < 0) { throw std::runtime_error("open Jetson USB CDC failed"); }
        termios settings{};
        if (ioctl(fd, TIOCEXCL) || tcgetattr(fd, &settings))
        {
            close(fd);
            throw std::runtime_error("claim Jetson USB CDC failed");
        }
        cfmakeraw(&settings);
        settings.c_cflag |= CLOCAL | CREAD;
        if (tcsetattr(fd, TCSANOW, &settings))
        {
            close(fd);
            throw std::runtime_error("configure Jetson USB CDC failed");
        }
    }
    ~Serial() { close(fd); }
    Serial(const Serial &) = delete;
    Serial &operator=(const Serial &) = delete;

    void send(const uint8_t *data, size_t size) const
    {
        const auto deadline = Clock::now() + 2ms;
        while (size && Clock::now() < deadline)
        {
            const ssize_t written = write(fd, data, size);
            if (written > 0) { data += written; size -= written; }
            else if (written < 0 && errno != EAGAIN && errno != EINTR)
            {
                throw std::runtime_error("USB write failed");
            }
            if (size)
            {
                pollfd output{fd, POLLOUT, 0};
                (void)poll(&output, 1, 1);
            }
        }
        if (size) { throw std::runtime_error("USB write deadline"); }
    }
    const int fd;
};


}

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        std::cerr << "usage: jetson_rl_shadow <device> <engine> <onnx-sha> <seconds>\n";
        return 2;
    }
    try
    {
        const int seconds = std::stoi(argv[4]);
        if (seconds <= 0 || seconds > 300) { throw std::runtime_error("duration must be 1..300 seconds"); }
        TensorRtPolicy policy(argv[2], argv[3]);
        Serial serial(argv[1]);
        JetsonControlInput input;
        JetsonRlControl controller;
        jrl_parser_t parser{};
        std::random_device random;
        const uint64_t session = (static_cast<uint64_t>(random()) << 32) | random() | 1u;
        auto renew = Clock::now();
        const auto deadline = renew + std::chrono::seconds(seconds);
        unsigned samples = 0, acknowledgments = 0, accepted = 0, computed = 0, inferences = 0;
        uint32_t last_sequence = 0;
        bool engaged = false;
        std::cout << "sequence,board_us,withdraw,lf_nm,lr_nm,rf_nm,rr_nm,lw_nm,rw_nm,inference_us\n";
        while (Clock::now() < deadline)
        {
            const auto now = Clock::now();
            if (now >= renew)
            {
                uint8_t subscription[JRL_HEADER + 4];
                jrl_header(subscription, JRL_RAW_SUBSCRIBE, 0, session, 0, 0, 0);
                serial.send(subscription, jrl_finish(subscription));
                renew = now + 100ms;
            }
            pollfd source{serial.fd, POLLIN, 0};
            if (poll(&source, 1, 2) < 0 && errno != EINTR)
            {
                throw std::runtime_error("USB poll failed");
            }
            if (source.revents & (POLLERR | POLLHUP | POLLNVAL)) { throw std::runtime_error("USB disconnected"); }
            if (!(source.revents & POLLIN)) { continue; }
            uint8_t bytes[4096];
            const auto count = read(serial.fd, bytes, sizeof(bytes));
            if (!count || (count < 0 && errno != EAGAIN && errno != EINTR))
            {
                throw std::runtime_error("USB read failed");
            }
            for (ssize_t index = 0; index < count; ++index)
            {
                const auto size = jrl_feed(&parser, bytes[index]);
                if (!size || jrl_u64(parser.data + 8) != session) { continue; }
                if (parser.data[5] == JRL_MOTOR_COMMAND_ACK && jrl_u16(parser.data + 6) == 2u)
                {
                    ++acknowledgments;
                    accepted += parser.data[JRL_HEADER] == 1u;
                    continue;
                }
                const auto received = Clock::now();
                if (!input.receive({parser.data, size}, received) || parser.data[5] != JRL_SENSOR_SAMPLE) { continue; }
                const auto sequence = jrl_u32(parser.data + 20);
                if (samples && static_cast<int32_t>(sequence - last_sequence) <= 0) { continue; }
                last_sequence = sequence;
                ++samples;
                auto frame = input.frame(received, engaged, MACHINE_TICK_DT * MACHINE_RL_CTRL_DIV);
                frame.drive_permit = frame.motor_valid && frame.imu.online && frame.imu.pitch_world_valid &&
                                     frame.rc.online && frame.rc.mode.rc_enable && frame.rc.mode.engage;
                engaged = frame.drive_permit && frame.rc.mode.strategy == CTRL_STRATEGY_RL;
                const auto torque = controller.tick(frame);
                const auto command = candidate(torque);
                const auto stamp = jrl_u64(parser.data + 24);
                uint8_t message[JRL_HEADER + JRL_MOTOR_COMMAND_BYTES + 4];
                serial.send(message, jrl_motor_encode(message, &command, session, sequence, stamp));
                computed += torque.valid != 0;
                long inference_us = 0;
                JetsonRlControl::PolicyInput observation;
                if (sequence % (MACHINE_POLICY_DIV / MACHINE_RL_CTRL_DIV) == 0 &&
                    controller.request_policy(frame, observation))
                {
                    const auto start = Clock::now();
                    const auto action = policy.run(observation);
                    const auto finished = Clock::now();
                    inference_us = std::chrono::duration_cast<std::chrono::microseconds>(finished - start).count();
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(finished.time_since_epoch()).count();
                    inferences += controller.accept_policy(observation, action.data(), static_cast<uint32_t>(ms));
                }
                std::cout << sequence << ',' << stamp << ',' << unsigned(command.withdraw);
                for (float value : torque.dm) { std::cout << ',' << value; }
                for (float value : torque.dji) { std::cout << ',' << value; }
                std::cout << ',' << inference_us << '\n';
            }
        }
        std::cerr << "samples=" << samples << " acknowledgments=" << acknowledgments << " accepted=" << accepted
                  << " candidates=" << computed << " inferences=" << inferences << '\n';
        return samples && accepted && std::cout ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
