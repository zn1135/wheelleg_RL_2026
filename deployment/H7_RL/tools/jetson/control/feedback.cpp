#include "feedback.hpp"

#include "jetson_protocol.h"

#include <algorithm>
#include <cmath>

using namespace std::chrono_literals;

namespace {
/* 与H7电机协议表的索引一致，安装极性和量程仍读取同一个机器配置。 */
constexpr std::array<uint32_t, 4> hip_feedback_id{0x11, 0x13, 0x12, 0x14};
constexpr std::array<uint32_t, 4> hip_control_id{0x01, 0x03, 0x02, 0x04};
constexpr std::array<uint32_t, 2> wheel_feedback_id{0x202, 0x201};

uint16_t big_endian(const uint8_t *p)
{
    return static_cast<uint16_t>((p[0] << 8) | p[1]);
}

float motor_value(uint16_t value, float limit, uint32_t max_raw)
{
    return static_cast<float>(value) * (limit - (-limit)) / static_cast<float>(max_raw) + (-limit);
}
}

bool JetsonFeedback::receive(std::span<const uint8_t> frame, Clock::time_point now)
{
    if (frame.size() < JRL_HEADER + 4u || memcmp(frame.data(), "JRL2", 4) ||
        frame[4] != JRL_VERSION ||
        frame.size() != JRL_HEADER + jrl_u16(frame.data() + 6) + 4u ||
        jrl_crc(frame.data(), frame.size() - 4u) != jrl_u32(frame.data() + frame.size() - 4u))
    {
        return false;
    }
    const auto *payload = frame.data() + JRL_HEADER;
    if (frame[5] == JRL_RAW_EVENT && frame.size() == JRL_HEADER + JRL_RAW_EVENT_PREFIX + 8u + 4u &&
        payload[0] == JRL_RAW_SOURCE_CAN && jrl_u16(payload + 2) == 8u)
    {
        return receive_motor(payload, now);
    }
    if (frame[5] != JRL_SENSOR_SAMPLE || frame.size() != JRL_HEADER + JRL_SENSOR_SAMPLE_BYTES + 4u)
    {
        return false;
    }
    receive_sensors(payload, now);
    return true;
}

bool JetsonFeedback::receive_motor(const uint8_t *payload, Clock::time_point now)
{
    const auto bus = payload[1];
    const auto id = jrl_u32(payload + 4);
    const auto *raw = payload + JRL_RAW_EVENT_PREFIX;
    for (unsigned i = 0; i < hips_.size(); ++i)
    {
        if (bus != machine->hip.dm_bus[i] || (id != hip_feedback_id[i] && id != hip_control_id[i]))
        {
            continue;
        }
        uint16_t angle = big_endian(raw + 1);
        uint16_t speed = static_cast<uint16_t>((raw[3] << 4) | (raw[4] >> 4));
        uint16_t torque = static_cast<uint16_t>(((raw[4] & 0xf) << 8) | raw[5]);
        if (machine->hip.dm_sign[i].fb < 0)
        {
            angle = 65535u - angle;
            speed = 4095u - speed;
            torque = 4095u - torque;
        }
        auto &history = hips_[i];
        if (history.seen)
        {
            const int delta = static_cast<int>(angle) - history.angle;
            if (delta > 32768) { --history.turns; }
            if (delta < -32768) { ++history.turns; }
        }
        history.angle = angle;
        history.status = raw[0] >> 4;
        history.seen = true;
        history.received = now;
        auto &hip = motor_.dm;
        hip.pos_rad[i] = motor_value(angle, machine->hip.dm_pos_max, 65535u);
        hip.pos_zero_rad[i] = hip.pos_rad[i] + machine->hip.dm_zero[i];
        hip.pos_continuous_rad[i] = hip.pos_zero_rad[i] + static_cast<float>(history.turns) *
                                   (2.0f * machine->hip.dm_pos_max);
        hip.vel_rad_s[i] = motor_value(speed, machine->hip.dm_vel_max, 4095u);
        hip.trq_nm[i] = motor_value(torque, machine->hip.dm_trq_max, 4095u);
        hip.parsed_rx_ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(
            now.time_since_epoch()).count();
        return true;
    }
    for (unsigned i = 0; i < wheel_seen_.size(); ++i)
    {
        if (bus != machine->wheel.dji_bus || id != wheel_feedback_id[i]) { continue; }
        int16_t speed = static_cast<int16_t>(big_endian(raw + 2));
        int16_t current = static_cast<int16_t>(big_endian(raw + 4));
        if (machine->wheel.dji_sign[i].fb < 0)
        {
            speed = static_cast<int16_t>(-speed);
            current = static_cast<int16_t>(-current);
        }
        motor_.dji.vel_rad_s[i] = static_cast<float>(speed) * (0.1047197551f / machine->wheel.dji_gear_ratio);
        motor_.dji.current_raw[i] = current;
        wheel_seen_[i] = true;
        wheel_received_[i] = now;
        return true;
    }
    return false;
}

void JetsonFeedback::receive_sensors(const uint8_t *p, Clock::time_point now)
{
    if (p[0] & JRL_SENSOR_RC_UPDATED)
    {
        std::array<int16_t, 5> channels{};
        for (unsigned i = 0; i < channels.size(); ++i)
        {
            channels[i] = static_cast<int16_t>(jrl_u16(p + 1 + 2 * i));
        }
        if (std::all_of(channels.begin(), channels.end(),
                        [](int value) { return value >= -DR16_CH_LIMIT && value <= DR16_CH_LIMIT; }) &&
            p[11] >= 1 && p[11] <= 3 && p[12] >= 1 && p[12] <= 3)
        {
            rc_.ch0 = channels[0];
            rc_.ch1 = channels[1];
            rc_.ch2 = channels[2];
            rc_.ch3 = channels[3];
            rc_.wheel = channels[4];
            rc_.s1 = p[11];
            rc_.s2 = p[12];
            rc_.online = true;
            rc_received_ = now;
        }
    }
    if (!(p[0] & JRL_SENSOR_IMU_UPDATED)) { return; }
    const uint32_t timestamp = jrl_u32(p + 65);
    if (imu(now).online && timestamp == imu_.timestamp_ms) { return; }
    for (unsigned i = 0; i < 13; ++i)
    {
        if (!std::isfinite(jrl_f32(p + 13 + 4 * i))) { return; }
    }
    for (unsigned i = 0; i < 3; ++i)
    {
        imu_.euler_deg[i] = jrl_f32(p + 13 + 4 * i);
        imu_.gyro_deg_s[i] = jrl_f32(p + 25 + 4 * i);
        imu_.acceleration_g[i] = jrl_f32(p + 37 + 4 * i);
    }
    for (unsigned i = 0; i < 4; ++i) { imu_.quaternion[i] = jrl_f32(p + 49 + 4 * i); }
    imu_.timestamp_ms = timestamp;
    imu_.online = true;
    imu_received_ = now;
}

motor_state_t JetsonFeedback::motors(Clock::time_point now) const
{
    auto result = motor_;
    result.valid = true;
    for (unsigned i = 0; i < hips_.size(); ++i)
    {
        const auto &hip = hips_[i];
        result.dm.online[i] = hip.seen && now - hip.received <= std::chrono::milliseconds(MACHINE_DM_OFFLINE_MS);
        const bool fault = hip.status >= 8 && hip.status <= 14;
        result.valid &= result.dm.online[i] && !fault;
    }
    for (unsigned i = 0; i < wheel_seen_.size(); ++i)
    {
        result.dji.online[i] = wheel_seen_[i] && now - wheel_received_[i] <= 10ms;
        result.valid &= result.dji.online[i];
    }
    return result;
}

dr16_t JetsonFeedback::remote(Clock::time_point now) const
{
    return rc_.online && now - rc_received_ <= 50ms ? rc_ : dr16_t{};
}

JetsonFeedback::ImuSample JetsonFeedback::imu(Clock::time_point now) const
{
    return imu_.online && now - imu_received_ <= 100ms ? imu_ : ImuSample{};
}
