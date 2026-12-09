#include "control_input.hpp"

#include "Attitude_Algorithm.h"
#include "leg_feedback.h"
#include "rc_command.h"

JetsonControlInput::JetsonControlInput()
{
    Attitude_Init(&input_.imu);
    input_.rc.mode.strategy = CTRL_STRATEGY_DISABLE;
    input_.rc.leg_length_target = machine->rc.len_init;
    Leg_Init(&input_.left);
    Leg_Init(&input_.right);
    input_.left.config.lu = input_.right.config.lu = machine->leg.leg_lu;
    input_.left.config.lg = input_.right.config.lg = machine->leg.leg_lg;
    input_.left.config.offset_phi0 = machine->leg.leg_off_phi0[0];
    input_.right.config.offset_phi0 = machine->leg.leg_off_phi0[1];
}

bool JetsonControlInput::receive(std::span<const uint8_t> frame, JetsonFeedback::Clock::time_point now)
{
    return feedback_.receive(frame, now);
}

const robot_feedback_t &JetsonControlInput::update(JetsonFeedback::Clock::time_point now, bool control_engaged,
                                                   float command_dt)
{
    const auto sensor = feedback_.imu(now);
    if (!sensor.online)
    {
        input_.imu.online = 0;
        input_.imu.pitch_world = 0.0f;
        input_.imu.pitch_world_valid = 0;
    }
    else if (!input_.imu.online || sensor.timestamp_ms != input_.imu.last_timestamp_ms)
    {
        Attitude_From_Sensor(&input_.imu, sensor.quaternion.data(), sensor.euler_deg.data(),
                             sensor.gyro_deg_s.data(), sensor.acceleration_g.data(),
                             sensor.timestamp_ms);
    }
    input_.motor = feedback_.motors(now);
    Leg_Feedback_Update(&input_.motor.dm, DM_MOTOR_LEG_F_LFT, DM_MOTOR_LEG_B_LFT, &input_.left);
    Leg_Feedback_Update(&input_.motor.dm, DM_MOTOR_LEG_F_RGT, DM_MOTOR_LEG_B_RGT, &input_.right);
    input_.height_valid = Leg_Height_Estimate(&input_.left, &input_.right, &input_.height);
    const auto remote = feedback_.remote(now);
    Rc_Command_Update(&input_.rc, &remote, command_dt);
    if (!control_engaged) { input_.rc.leg_length_target = machine->rc.len_init; }
    return input_;
}

control_frame_t JetsonControlInput::frame(JetsonFeedback::Clock::time_point now, bool control_engaged,
                                         float command_dt)
{
    const auto &input = update(now, control_engaged, command_dt);
    control_frame_t frame{};
    frame.now_ms = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count());
    frame.imu = input.imu;
    frame.left = input.left;
    frame.right = input.right;
    frame.rc = input.rc;
    frame.height = input.height;
    frame.height_valid = input.height_valid;
    frame.motor_valid = input.motor.valid;
    for (unsigned i = 0; i < DM_MOTOR_NUM; ++i)
    {
        frame.motor_pos[i] = input.motor.dm.pos_continuous_rad[i];
        frame.motor_vel[i] = input.motor.dm.vel_rad_s[i];
        frame.joint_torque[i] = input.motor.dm.trq_nm[i];
        frame.joint_rx_ns[i] = input.motor.dm.parsed_rx_ns[i];
    }
    for (unsigned i = 0; i < DJI_MOTOR_NUM; ++i)
    {
        frame.wheel_vel[i] = input.motor.dji.vel_rad_s[i];
    }
    return frame;
}
