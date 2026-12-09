/* USB任务收发实际推理请求、动作回包和遥测，策略与执行任务只发布数据。 */
#include "jetson_usb.h"
#include "jetson_protocol.h"
#include "jetson_motor_command.h"
#include "jetson_raw_io.h"
#include "dr16.h"
#include "hi229.h"
#include "stair_process.h"
#include "control_condition.h"
#include "air_detection.h"
#include "robot_state.h"
#include "control_fault.h"
#include "mono_ns.h"
#include "usbd_cdc_if.h"
#include "dma_cache.h"
#include "math_utils.h"
#include "task.h"

#if MACHINE_LATENCY_CAPTURE_ENABLE
#error Jetson control requires the JRL2 USB transport
#endif

typedef struct {
    uint64_t input_ready_us;
    uint64_t session;
    uint32_t sequence;
    uint32_t reset_generation;
    float obs[RL_OBS_SIZE];
    float history[RL_HISTORY_SIZE];
    uint32_t jump_flags; /* bit0选择跳跃，bit1摇杆组合到位，bit2 AIR有效，bit3腾空。 */
    float support_force;
    float leg_length;
} jetson_request_t;

/* 策略任务提交单槽快照，USB任务取走后释放。 */
static jetson_request_t request;
static volatile uint8_t request_ready;
static uint32_t request_sequence;
static volatile uint32_t peer_ready_ms;
static volatile uint8_t peer_seen;
static uint64_t peer_session;
static TaskHandle_t volatile usb_task;
static volatile uint8_t external_blocked;
static volatile uint8_t cold_restart_pending;
static uint64_t cold_restart_session;
static uint32_t cold_restart_sent_ms;
static uint64_t accepted_input_us, accepted_session;
static uint32_t accepted_reset, accepted_seq, accepted_return_us;
static uint32_t first_pd_age_us;
enum { ExternalReplyUs = 10000u, ExternalActionUs = 20000u, ExternalWarmupMs = 30u };
enum { ColdRestartRetryMs = 50u };

/* Jetson每50ms更新就绪，只有RL投入且就绪在有效期内才发送请求。 */
static uint8_t Link_Ready(void)
{
    return !cold_restart_pending && peer_seen &&
           (uint32_t)(HAL_GetTick() - peer_ready_ms) < 200u &&
           output_task_rl_engaged();
}

enum { QueueSize = 32, BatchSize = 2 };
enum {
    RlSelected = 1u, RlEngaged = 2u, ActionReady = 4u, PdValid = 8u,
    Dispatched = 16u, ObsValid = 32u, Warmup = 64u, DrivePermit = 128u,
    DmSubmitted = 256u, WheelSubmitted = 512u
};

typedef struct {
    uint64_t time_us;
    uint32_t sequence, reset, flags, fault, drops, obs_sequence, obs_ms;
    float obs[RL_OBS_SIZE];
    float target[6], current[6], velocity[6], pd_nm[6], request_nm[6];
    uint32_t control_ms, pd_action_sequence;
    float pd_action[RL_ACTION_SIZE];
} telemetry_sample_t;

static telemetry_sample_t queue[QueueSize];
static volatile uint32_t head, tail;
static uint32_t sequence, drops;

typedef struct { pace2_sample_t sample; uint32_t sequence, drops; } pace2_queued_t;
static pace2_queued_t pace2_queue[QueueSize];
static volatile uint32_t pace2_head, pace2_tail;
static uint32_t pace2_sequence, pace2_drops;
uint32_t Jetson_Usb_Pace2_Drops(void) { return pace2_drops; }
void Jetson_Usb_Record_Pace2(const pace2_sample_t *sample)
{
    ++pace2_sequence;
    if(pace2_head-pace2_tail==QueueSize) { ++pace2_drops; return; }
    pace2_queued_t *slot=&pace2_queue[pace2_head%QueueSize];
    slot->sample=*sample; slot->sequence=pace2_sequence; slot->drops=pace2_drops;
    __DMB(); ++pace2_head;
}
typedef struct {
    uint64_t time_us;
    uint32_t trial, sequence;
    uint32_t status[6];
    float values[JRL_STAIR_FLOATS];
} diagnostic_sample_t;
static diagnostic_sample_t stair_queue[QueueSize];
static volatile uint32_t stair_head, stair_tail;
static uint32_t stair_sequence, stair_drops;

/* 台阶字段随现有USB遥测采样连续记录，台阶状态仅用于标注。 */
static void Record_Stair(const control_frame_t *input, uint8_t dispatched)
{
    ++stair_sequence;
    if (stair_head - stair_tail == QueueSize)
    {
        ++stair_drops;
        return;
    }
    diagnostic_sample_t *sample = &stair_queue[stair_head % QueueSize];
    sample->time_us = Mono_Ns_Get() / 1000u;
    sample->trial = stair_process.sequence;
    sample->sequence = stair_sequence;
    sample->status[0] = input->imu.online | (input->motor_valid << 1) | (input->left.output.valid << 2) |
        (input->right.output.valid << 3) | (input->height_valid << 4) | (input->drive_permit << 5) |
        (dispatched << 6) | ((dispatched && output_debug_dm_sent) << 7) | ((dispatched && output_debug_dji_sent) << 8) |
        (control_condition.valid << 9) | (air_detection.valid << 10) | (air_detection.flight << 11);
    sample->status[1] = stair_drops;
    sample->status[2] = ctrl_fault;
    sample->status[3] = stair_process.phase;
    sample->status[4] = stair_process.result | ((uint32_t)stair_process.exit_reason << 8);
    sample->status[5] = control_condition.condition;
    float *v = sample->values;
    memcpy(v, input->imu.quat, 4 * sizeof(float)); v += 4;
    memcpy(v, input->imu.euler_rad, 3 * sizeof(float)); v += 3;
    memcpy(v, input->imu.gyro_rad_s, 3 * sizeof(float)); v += 3;
    memcpy(v, input->imu.acc_g, 3 * sizeof(float)); v += 3;
    memcpy(v, input->motor_pos, 4 * sizeof(float)); v += 4;
    memcpy(v, input->motor_vel, 4 * sizeof(float)); v += 4;
    memcpy(v, input->joint_torque, 4 * sizeof(float)); v += 4;
    memcpy(v, input->wheel_vel, 2 * sizeof(float)); v += 2;
    for (unsigned i = 0; i < 4; ++i) { *v++ = output_dm_torque_nm[i]; }
    *v++ = output_wheel_torque_nm[DJI_MOTOR_WHEEL_LFT];
    *v++ = output_wheel_torque_nm[DJI_MOTOR_WHEEL_RGT];
    const leg_state_t *legs[] = {&input->left, &input->right};
    for (unsigned i = 0; i < 2; ++i)
    {
        *v++ = legs[i]->output.virtual_leg_length;
        *v++ = legs[i]->output.virtual_leg_angle;
        *v++ = legs[i]->output.d_virtual_leg_length;
        *v++ = legs[i]->output.d_virtual_leg_angle;
    }
    *v++ = input->height;
    *v++ = input->rc.velocity_target;
    *v++ = input->rc.yaw_rate_target;
    *v = input->rc.leg_length_target;
    __DMB();
    ++stair_head;
}
static float action_obs[RL_OBS_SIZE];
static uint32_t obs_sequence, obs_ms;
static uint8_t obs_warmup;
static uint8_t probe_reply[JRL_HEADER + JRL_IO_PROBE_REPLY_BYTES + 4];
static uint8_t probe_reply_ready;
enum { RawQueueSize = 32u, RawBatchSize = 8u, RawCanBytes = 8u, RawLeaseMs = 250u };
typedef struct {
    uint64_t received_us;
    uint32_t id, sequence;
    uint16_t length;
    uint8_t source, channel;
    uint8_t data[RawCanBytes];
} raw_event_t;
static raw_event_t raw_queue[RawQueueSize];
static volatile uint32_t raw_head, raw_tail, raw_sequence, raw_drops, raw_lease_ms;
static volatile uint8_t raw_subscribed;
static uint64_t raw_session;
static uint64_t sensor_rc_sent_ns, sensor_imu_sent_ns;
static uint32_t sensor_last_ms, sensor_sequence;
enum { MotorShadowLifetimeMs = 20u, MotorAckBytes = 2u };
static jrl_motor_command_state_t motor_shadow;
static uint8_t motor_ack[JRL_HEADER + MotorAckBytes + 4];
static uint8_t motor_ack_pending;

void Jetson_Raw_Rx_From_ISR(uint8_t source, uint8_t channel, uint32_t id,
                            const uint8_t *data, uint16_t length, uint64_t received_ns)
{
    if (!raw_subscribed || HAL_GetTick() - raw_lease_ms >= RawLeaseMs) { return; }
    if (!received_ns) { received_ns = Mono_Ns_Get(); }
    const uint64_t received_us = received_ns / 1000u;
    const uint32_t mask = __get_PRIMASK();
    __disable_irq();
    ++raw_sequence;
    if (source != JRL_RAW_SOURCE_CAN || length != RawCanBytes || raw_head - raw_tail == RawQueueSize)
    {
        ++raw_drops;
    }
    else
    {
        raw_event_t *event = &raw_queue[raw_head % RawQueueSize];
        event->received_us = received_us;
        event->sequence = raw_sequence;
        event->id = id;
        event->length = length;
        event->source = source;
        event->channel = channel;
        memcpy(event->data, data, length);
        __DMB();
        ++raw_head;
    }
    __set_PRIMASK(mask);
}

static uint8_t tx[BatchSize * (JRL_HEADER + JRL_TELEMETRY_BYTES + 4)
    + 2 * (JRL_HEADER + JRL_INPUT_BYTES + 4)
    + JRL_HEADER + JRL_EXTERNAL_PD_BYTES + 4
    + JRL_HEADER + JRL_EXTERNAL_RESTART_BYTES + 4
    + BatchSize * (JRL_HEADER + JRL_STAIR_SAMPLE_BYTES + 4)
    + BatchSize * (JRL_HEADER + JRL_PD_TRACE_BYTES + 4)
    + BatchSize * (JRL_HEADER + PACE2_PAYLOAD_BYTES + 4)
    + sizeof(probe_reply)
    + RawBatchSize * (JRL_HEADER + JRL_RAW_EVENT_PREFIX + RawCanBytes + 4)
    + JRL_HEADER + JRL_SENSOR_SAMPLE_BYTES + 4
    + sizeof(motor_ack)]
    __attribute__((aligned(DMA_CACHE_LINE_SIZE)));

/* Called in the same critical section that publishes the corresponding action. */
void Jetson_Usb_Record_Action_Observation(const float obs[RL_OBS_SIZE], uint8_t warmup)
{
    memcpy(action_obs, obs, sizeof(action_obs));
    ++obs_sequence;
    obs_ms = HAL_GetTick();
    obs_warmup = warmup;
}

void Jetson_Usb_Record_Sample(const control_frame_t *input, uint8_t pd_valid, uint8_t dispatched)
{
    Record_Stair(input, dispatched);
    ++sequence;
    if (head - tail == QueueSize) { ++drops; return; }
    telemetry_sample_t *sample = &queue[head % QueueSize];
    memset(sample, 0, sizeof(*sample));
    sample->time_us = Mono_Ns_Get() / 1000u;
    sample->sequence = sequence;
    sample->reset = action_state.reset_count;
    sample->fault = ctrl_fault;
    sample->drops = drops;
    if (ctrl_strategy == CTRL_STRATEGY_RL) { sample->flags |= RlSelected; }
    if (output_task_rl_engaged()) { sample->flags |= RlEngaged; }
    if (input->drive_permit) { sample->flags |= DrivePermit; }
    if (action_state.rl_ready && action_state.updated)
    {
        sample->flags |= ActionReady | ObsValid;
        if (obs_warmup) { sample->flags |= Warmup; }
        sample->obs_sequence = obs_sequence;
        sample->obs_ms = obs_ms;
        memcpy(sample->obs, action_obs, sizeof(sample->obs));
    }
    if (pd_valid)
    {
        const rl_torque_state_t *pd = &rl_control.torque_state;
        sample->flags |= PdValid;
        sample->control_ms = input->now_ms;
        sample->pd_action_sequence = obs_warmup || accepted_reset != sample->reset ? 0u : accepted_seq;
        memcpy(sample->pd_action, action_state.a, sizeof(sample->pd_action));
        memcpy(sample->target, pd->target, sizeof(sample->target));
        memcpy(sample->current, pd->pos, sizeof(pd->pos));
        memcpy(sample->current + 4, pd->vel + 4, 2 * sizeof(float));
        memcpy(sample->velocity, pd->vel, sizeof(sample->velocity));
        memcpy(sample->pd_nm, pd->motor_torque, sizeof(sample->pd_nm));
    }
    if (dispatched)
    {
        sample->flags |= Dispatched;
        if (output_debug_dm_sent) { sample->flags |= DmSubmitted; }
        if (output_debug_dji_sent) { sample->flags |= WheelSubmitted; }
        for (unsigned i = 0; i < 4; ++i) { sample->request_nm[i] = output_dm_torque_nm[i]; }
        sample->request_nm[4] = output_wheel_torque_nm[DJI_MOTOR_WHEEL_LFT];
        sample->request_nm[5] = output_wheel_torque_nm[DJI_MOTOR_WHEEL_RGT];
    }
    __DMB();
    ++head;
}

static void Encode_Floats(uint8_t **out, const float *values, unsigned count)
{
    for (unsigned i = 0; i < count; ++i)
    {
        jrl_pf32(*out, values[i]);
        *out += 4;
    }
}

enum { RxSize = 512, PendingCount = 16 };
static uint8_t rx[RxSize];
static volatile uint32_t rx_head, rx_tail;
static jrl_parser_t parser;
static jetson_request_t outgoing, pending[PendingCount];
static uint8_t outgoing_ready;
static uint8_t pd_report[JRL_HEADER + JRL_EXTERNAL_PD_BYTES + 4];
static unsigned pd_report_length;
static uint32_t rejected_replies;

void Jetson_Usb_Notify_From_ISR(void)
{
    BaseType_t wake = pdFALSE;
    if (usb_task != NULL) { vTaskNotifyGiveFromISR(usb_task, &wake); }
    portYIELD_FROM_ISR(wake);
}

void Jetson_Usb_Request_Cold_Restart(void)
{
    taskENTER_CRITICAL();
    cold_restart_session = peer_session;
    cold_restart_sent_ms = HAL_GetTick() - ColdRestartRetryMs;
    cold_restart_pending = 1u;
    taskEXIT_CRITICAL();
}

uint8_t Jetson_Usb_Cold_Restart_Pending(void)
{
    return cold_restart_pending;
}

uint8_t Jetson_Usb_External_Link_Ready(void)
{
    return (uint8_t)(Link_Ready() && !external_blocked);
}

/* 超时或会话变化后锁止到遥控退出本轮RL，防止旧动作继续出力。 */
uint8_t Jetson_Usb_External_Action_Allowed(void)
{
    if (rc_command.online && (!rc_command.mode.engage || rc_command.mode.strategy != CTRL_STRATEGY_RL))
    {
        external_blocked = 0u;
        return 0u;
    }
    if (!action_state.rl_ready) { return 0u; }
    if (!Link_Ready() ||
        (accepted_input_us && accepted_reset == action_state.reset_count ?
         (accepted_session != peer_session || Mono_Ns_Get() / 1000u - accepted_input_us >= ExternalActionUs) :
         (uint32_t)(HAL_GetTick() - action_state.last_ok_tick) >= ExternalWarmupMs))
    {
        external_blocked = 1u;
    }
    return (uint8_t)!external_blocked;
}

void Jetson_Usb_External_Submit(const float *obs, const float *history, uint32_t reset)
{
    if (external_blocked) { return; }
    const uint64_t input_ready_us = Mono_Ns_Get() / 1000u;
    if (!Link_Ready()) { return; }
    ++request_sequence;
    if (request_ready) { return; }
    __DMB();
    request.input_ready_us = input_ready_us;
    request.session = peer_session;
    request.sequence = request_sequence;
    request.reset_generation = reset;
    memcpy(request.obs, obs, sizeof(request.obs));
    memcpy(request.history, history, sizeof(request.history));
    request.jump_flags = (rc_command.s1 == DR16_SW_UP && rc_command.s2 == DR16_SW_UP ? 1u : 0u)
        | (rc_command.jump_sticks_active ? 2u : 0u)
        | (air_detection.valid ? 4u : 0u)
        | (air_detection.flight ? 8u : 0u);
    request.support_force = air_detection.mean_force;
    request.leg_length = 0.5f * (leg_l.output.virtual_leg_length + leg_r.output.virtual_leg_length);
    __DMB();
    request_ready = 1u;
    if (usb_task != NULL) { xTaskNotifyGive(usb_task); }
}

/* 发布有限且仍有效的动作，观测和动作在同一个临界区更新。 */
static uint8_t External_Accept(const jetson_request_t *sent, const uint8_t *payload)
{
    float action[RL_ACTION_SIZE];
    for (uint8_t i = 0; i < RL_ACTION_SIZE; ++i) { action[i] = jrl_f32(payload + 4u + 4u * i); }
    if (!Float_Array_Finite(action, RL_ACTION_SIZE)) { return 0u; }
    for (uint8_t i = 0; i < RL_ACTION_SIZE; ++i) { action[i] = clip(action[i], RL_ACTION_CLIP); }

    taskENTER_CRITICAL();
    const uint64_t age = Mono_Ns_Get() / 1000u - sent->input_ready_us;
    const uint8_t valid = (uint8_t)(age < ExternalReplyUs &&
        sent->session == peer_session && sent->reset_generation == action_state.reset_count &&
        (!accepted_input_us || accepted_reset != sent->reset_generation || sent->input_ready_us > accepted_input_us) &&
        rc_command.online && rc_command.mode.rc_enable && rc_command.mode.engage &&
        rc_command.mode.strategy == CTRL_STRATEGY_RL && rl_control.recovery.phase == RL_RECOVERY_NORMAL &&
        Control_Qualified_Fault(ctrl_fault, CTRL_STRATEGY_RL) == FAULT_NONE && Jetson_Usb_External_Action_Allowed());
    if (valid)
    {
        memcpy(action_state.a, action, sizeof(action));
        action_state.last_ok_tick = HAL_GetTick();
        action_state.updated = action_state.rl_ready = 1u;
        accepted_input_us = sent->input_ready_us;
        accepted_session = sent->session;
        accepted_reset = sent->reset_generation;
        accepted_seq = sent->sequence;
        accepted_return_us = (uint32_t)age;
        first_pd_age_us = 0u;
        Jetson_Usb_Record_Action_Observation(sent->obs, 0u);
    }
    taskEXIT_CRITICAL();
    return valid;
}

void Jetson_Usb_External_PD_Used(void)
{
    if (!accepted_input_us || accepted_reset != action_state.reset_count) { return; }
    if (first_pd_age_us == 0u)
    {
        first_pd_age_us = (uint32_t)(Mono_Ns_Get() / 1000u - accepted_input_us);
        RL_Observation_Set_Last_Action(&rl_control.observation, action_state.a);
    }
}

static void External_Encode_PD(void)
{
    static uint32_t logged_seq;
    if (pd_report_length || !first_pd_age_us || accepted_seq == logged_seq) { return; }
    taskENTER_CRITICAL();
    jrl_header(pd_report, JRL_EXTERNAL_PD, JRL_EXTERNAL_PD_BYTES, accepted_session,
               accepted_reset, accepted_seq, accepted_input_us);
    uint8_t *out = pd_report + JRL_HEADER;
    jrl_p32(out, JRL_EXTERNAL_CONTRACT);
    jrl_p32(out + 4, accepted_return_us);
    jrl_p32(out + 8, first_pd_age_us);
    jrl_p32(out + 12, rejected_replies);
    logged_seq = accepted_seq;
    taskEXIT_CRITICAL();
    pd_report_length = jrl_finish(pd_report);
}

void Jetson_Usb_Receive_From_ISR(const uint8_t *data, uint32_t length)
{
    if (length > RxSize - (rx_head - rx_tail)) { return; }
    for (uint32_t i = 0; i < length; ++i)
    {
        rx[(rx_head + i) % RxSize] = data[i];
    }
    __DMB();
    rx_head += length;
    Jetson_Usb_Notify_From_ISR();
}

/* 影子反馈沿用现有快照，既保留LQR加零点角，也保留RL连续角。 */
static void Encode_Feedback_Probe(void)
{
    static robot_feedback_t feedback;
    Robot_Feedback_Read(&feedback);
    uint8_t *out = probe_reply + JRL_HEADER;
    const dm_motor_state_t *dm = &feedback.motor.dm;
    const dji_motor_state_t *dji = &feedback.motor.dji;
    const imu_state_t *imu = &feedback.imu;
    const rc_command_t *rc = &feedback.rc;
    Encode_Floats(&out, dm->pos_rad, 4);
    Encode_Floats(&out, dm->pos_zero_rad, 4);
    Encode_Floats(&out, dm->pos_continuous_rad, 4);
    Encode_Floats(&out, dm->vel_rad_s, 4);
    Encode_Floats(&out, dm->trq_nm, 4);
    Encode_Floats(&out, dji->vel_rad_s, 2);
    Encode_Floats(&out, imu->quat, 4);
    Encode_Floats(&out, imu->euler_rad, 3);
    Encode_Floats(&out, imu->gyro_rad_s, 3);
    Encode_Floats(&out, imu->acc_g, 3);
    jrl_pf32(out, imu->pitch_world);
    jrl_pf32(out + 4, rc->velocity_target);
    jrl_pf32(out + 8, rc->yaw_rate_target);
    jrl_pf32(out + 12, rc->leg_length_target);
    out += 16;
    uint32_t flags = imu->online | (imu->pitch_world_valid << 1) |
                     (feedback.motor.valid << 2) | (rc->online << 3);
    for (unsigned i = 0; i < 4; ++i) { flags |= (uint32_t)dm->online[i] << (4 + i); }
    for (unsigned i = 0; i < 2; ++i) { flags |= (uint32_t)dji->online[i] << (8 + i); }
    jrl_p32(out, flags);
    const uint64_t now_ns = Mono_Ns_Get();
    for (unsigned i = 0; i < 4; ++i)
    {
        const uint64_t timestamp = dm->parsed_rx_ns[i];
        const uint64_t age = timestamp && timestamp <= now_ns ? (now_ns - timestamp) / 1000u : UINT32_MAX;
        jrl_p32(out + 4 + 4 * i, age < UINT32_MAX ? (uint32_t)age : UINT32_MAX);
    }
    jrl_p32(out + 20, imu->last_timestamp_ms);
    jrl_p32(out + 24, rc->s1 | ((uint32_t)rc->s2 << 8) |
            ((uint32_t)rc->mode.strategy << 16) | ((uint32_t)rc->mode.rc_enable << 24) |
            ((uint32_t)rc->mode.engage << 25));
    jrl_p16(out + 28, (uint16_t)dji->current_raw[0]);
    jrl_p16(out + 30, (uint16_t)dji->current_raw[1]);
}

/* Expired subscriptions must not release queued feedback or reuse an old command. */
static void Expire_Raw_Subscription(uint32_t now)
{
    if (!raw_subscribed || now - raw_lease_ms < RawLeaseMs) { return; }
    const uint32_t mask = __get_PRIMASK();
    __disable_irq();
    raw_subscribed = 0u;
    raw_drops += raw_head - raw_tail;
    raw_tail = raw_head;
    sensor_rc_sent_ns = sensor_imu_sent_ns = 0u;
    memset(&motor_shadow, 0, sizeof(motor_shadow));
    motor_ack_pending = 0u;
    __set_PRIMASK(mask);
}

static void Receive_Frames(void)
{
    const uint32_t end = rx_head;
    __DMB();
    while (rx_tail != end)
    {
        const uint8_t byte = rx[rx_tail % RxSize];
        __DMB();
        ++rx_tail;
        if (!jrl_feed(&parser, byte)) { continue; }
        const uint8_t *reply = parser.data;
        const uint8_t *payload = reply + JRL_HEADER;
        if (reply[5] == JRL_RAW_SUBSCRIBE)
        {
            const uint64_t session = jrl_u64(reply + 8);
            if (session && !jrl_u16(reply + 6))
            {
                const uint32_t now = HAL_GetTick();
                Expire_Raw_Subscription(now);
                const uint32_t mask = __get_PRIMASK();
                __disable_irq();
                if (session != raw_session)
                {
                    raw_tail = raw_head;
                    raw_sequence = raw_drops = 0u;
                    raw_session = session;
                    sensor_rc_sent_ns = sensor_imu_sent_ns = 0u;
                    sensor_sequence = 0u;
                    memset(&motor_shadow, 0, sizeof(motor_shadow));
                    motor_ack_pending = 0u;
                }
                raw_lease_ms = now;
                raw_subscribed = 1u;
                __set_PRIMASK(mask);
            }
            continue;
        }
        if (reply[5] == JRL_MOTOR_COMMAND)
        {
            const uint32_t now = HAL_GetTick();
            const uint8_t live = raw_subscribed && now - raw_lease_ms < RawLeaseMs;
            if (live && raw_session == jrl_u64(reply + 8) && sensor_sequence)
            {
                const uint8_t accepted = jrl_motor_accept(&motor_shadow, reply, raw_session,
                    sensor_sequence, sensor_last_ms, now, MotorShadowLifetimeMs);
                jrl_header(motor_ack, JRL_MOTOR_COMMAND_ACK, MotorAckBytes, raw_session, 0u,
                           jrl_u32(reply + 20), jrl_u64(reply + 24));
                motor_ack[JRL_HEADER] = accepted;
                motor_ack[JRL_HEADER + 1] = jrl_motor_withdraw_required(
                    &motor_shadow, live, now, MotorShadowLifetimeMs);
                motor_ack_pending = 1u;
            }
            continue;
        }
        if (reply[5] == JRL_IO_PROBE_REQUEST || reply[5] == JRL_IO_FEEDBACK_REQUEST)
        {
            if (jrl_u16(reply + 6) == JRL_IO_PROBE_REQUEST_BYTES)
            {
                /* 单槽反馈模拟，不解析或发送任何执行器命令。 */
                const uint8_t feedback = reply[5] == JRL_IO_FEEDBACK_REQUEST;
                jrl_header(probe_reply, feedback ? JRL_IO_FEEDBACK_REPLY : JRL_IO_PROBE_REPLY,
                           JRL_IO_PROBE_REPLY_BYTES,
                           jrl_u64(reply + 8), jrl_u32(reply + 16), jrl_u32(reply + 20),
                           jrl_u64(reply + 24));
                if (feedback) { Encode_Feedback_Probe(); }
                else
                {
                    memset(probe_reply + JRL_HEADER, 0, JRL_IO_PROBE_REPLY_BYTES);
                    jrl_p64(probe_reply + JRL_HEADER, Mono_Ns_Get() / 1000u);
                }
                probe_reply_ready = 1u;
            }
            continue;
        }
        if (reply[5] == JRL_READY && jrl_u16(reply + 6) == JRL_READY_BYTES &&
            jrl_u32(payload) == JRL_EXTERNAL_CONTRACT)
        {
            const uint64_t session = jrl_u64(reply + 8);
            if (!session) { continue; }
            taskENTER_CRITICAL();
            if (session == cold_restart_session)
            {
                taskEXIT_CRITICAL();
                continue;
            }
            peer_session = session;
            peer_ready_ms = HAL_GetTick();
            peer_seen = 1u;
            if (cold_restart_pending)
            {
                external_blocked = 0u;
                cold_restart_pending = 0u;
            }
            taskEXIT_CRITICAL();
            continue;
        }
        const uint32_t seq = jrl_u32(reply + 20);
        jetson_request_t *sent = &pending[seq % PendingCount];
        if (reply[5] != JRL_REPLY || jrl_u16(reply + 6) != JRL_REPLY_BYTES ||
            jrl_u32(payload) != JRL_EXTERNAL_CONTRACT || jrl_u64(reply + 8) != sent->session ||
            sent->sequence != seq || !sent->input_ready_us ||
            sent->reset_generation != jrl_u32(reply + 16) ||
            sent->input_ready_us != jrl_u64(reply + 24))
        {
            ++rejected_replies;
            continue;
        }
        if (!External_Accept(sent, payload)) { ++rejected_replies; }
        sent->input_ready_us = 0;
    }
}

static unsigned Encode_Input(uint8_t *frame, const jetson_request_t *sample)
{
    unsigned length = 0;
    for (unsigned half = 0; half < 2; ++half)
    {
        jrl_header(frame + length, JRL_INPUT_FIRST + half, JRL_INPUT_BYTES,
                   sample->session, sample->reset_generation, sample->sequence, sample->input_ready_us);
        uint8_t *out = frame + length + JRL_HEADER;
        jrl_p32(out, JRL_EXTERNAL_CONTRACT);
        out += 4;
        for (unsigned i = 0; i < JRL_HALF_FLOATS; ++i)
        {
            const unsigned index = half * JRL_HALF_FLOATS + i;
            jrl_pf32(out, index < RL_OBS_SIZE ? sample->obs[index] : sample->history[index - RL_OBS_SIZE]);
            out += 4;
        }
        jrl_p32(out, sample->jump_flags);
        jrl_pf32(out + 4, sample->support_force);
        jrl_pf32(out + 8, sample->leg_length);
        length += jrl_finish(frame + length);
    }
    return length;
}

static unsigned Encode_Sensors(uint8_t *frame, uint32_t now_ms,
                               uint64_t *rc_ns, uint64_t *imu_ns)
{
    dr16_t rc;
    hi229_data_t imu;
    taskENTER_CRITICAL();
    rc = DR16_Snapshot();
    imu = HI229_Snapshot();
    taskEXIT_CRITICAL();
    *rc_ns = rc.received_ns;
    *imu_ns = imu.received_ns;

    jrl_header(frame, JRL_SENSOR_SAMPLE, JRL_SENSOR_SAMPLE_BYTES,
               raw_session, 0u, sensor_sequence + 1u, (uint64_t)now_ms * 1000u);
    uint8_t *out = frame + JRL_HEADER;
    *out++ = (*rc_ns && *rc_ns != sensor_rc_sent_ns ? JRL_SENSOR_RC_UPDATED : 0u) |
             (*imu_ns && *imu_ns != sensor_imu_sent_ns ? JRL_SENSOR_IMU_UPDATED : 0u);
    jrl_p16(out, (uint16_t)rc.ch0);
    jrl_p16(out + 2, (uint16_t)rc.ch1);
    jrl_p16(out + 4, (uint16_t)rc.ch2);
    jrl_p16(out + 6, (uint16_t)rc.ch3);
    jrl_p16(out + 8, (uint16_t)rc.wheel);
    out[10] = rc.s1;
    out[11] = rc.s2;
    out += 12;
    Encode_Floats(&out, imu.eul, 3);
    Encode_Floats(&out, imu.gyr, 3);
    Encode_Floats(&out, imu.acc, 3);
    Encode_Floats(&out, imu.quat, 4);
    jrl_p32(out, imu.ts);
    return jrl_finish(frame);
}

/* 每次优先发送完整观测请求和PD回执，再追加最多两帧遥测。 */
static void Usb_Pump(void)
{
    Expire_Raw_Subscription(HAL_GetTick());
    Receive_Frames();
    External_Encode_PD();
    if (!CDC_Transmit_Ready_HS()) { return; }
    const uint32_t available = head - tail;
    __DMB();
    const uint32_t count = available < BatchSize ? available : BatchSize;
    unsigned length = 0;
    const uint32_t now = HAL_GetTick();
    uint64_t restart_session = 0u;
    taskENTER_CRITICAL();
    if (cold_restart_pending && ctrl_strategy == CTRL_STRATEGY_LQR && now - cold_restart_sent_ms >= ColdRestartRetryMs)
    {
        restart_session = cold_restart_session;
    }
    taskEXIT_CRITICAL();
    if (restart_session)
    {
        jrl_header(tx, JRL_EXTERNAL_RESTART, JRL_EXTERNAL_RESTART_BYTES, restart_session, action_state.reset_count, 0u, 0u);
        jrl_p32(tx + JRL_HEADER, JRL_EXTERNAL_CONTRACT);
        length = jrl_finish(tx);
    }
    if (!outgoing_ready && request_ready)
    {
        __DMB();
        outgoing = request;
        __DMB();
        request_ready = 0u;
        outgoing_ready = 1u;
    }
    if (outgoing_ready &&
        (!Link_Ready() || outgoing.reset_generation != action_state.reset_count ||
         external_blocked || outgoing.session != peer_session ||
         Mono_Ns_Get() / 1000u - outgoing.input_ready_us >= ExternalReplyUs))
    {
        outgoing_ready = 0u;
    }
    if (outgoing_ready) { length += Encode_Input(tx + length, &outgoing); }
    memcpy(tx + length, pd_report, pd_report_length);
    length += pd_report_length;
    const uint32_t pace2_available=pace2_head-pace2_tail;
    __DMB();
    const uint32_t pace2_count=pace2_available<BatchSize ? pace2_available:BatchSize;
    for(uint32_t i=0u;i<pace2_count;i++) {
        const pace2_queued_t *slot=&pace2_queue[(pace2_tail+i)%QueueSize];
        const pace2_sample_t *s=&slot->sample;
        uint8_t *frame=tx+length,*p=frame+JRL_HEADER;
        jrl_header(frame,JRL_PACE2_SAMPLE,PACE2_PAYLOAD_BYTES,0u,s->trial,slot->sequence,s->control_ns/1000u);
        const uint32_t words[8]={PACE2_LAYOUT_ID,s->segment,s->elapsed_us,s->flags,s->fault,s->reason,s->saturated,slot->drops};
        for(unsigned j=0;j<8;j++) jrl_p32(p+4*j,words[j]);
        p[32]=s->phase;p[33]=s->dataset;p[34]=s->band;p[35]=s->axis;
        jrl_p32(p+36,s->dt_us);jrl_p64(p+40,s->control_ns);
        for(unsigned j=0;j<4;j++) {
            jrl_p64(p+48+8*j,s->rx_ns[j]);jrl_p64(p+80+8*j,s->tx_begin_ns[j]);jrl_p64(p+112+8*j,s->tx_end_ns[j]);
            p[144+j]=s->tx_status[j];p[148+j]=s->error[j];p[312+j]=(uint8_t)s->sign[j];
        }
        uint8_t *v=p+152;
        Encode_Floats(&v,s->target,4);Encode_Floats(&v,s->q,4);Encode_Floats(&v,s->dq,4);
        Encode_Floats(&v,s->raw_nm,4);Encode_Floats(&v,s->request_nm,4);Encode_Floats(&v,s->feedback_nm,4);
        Encode_Floats(&v,s->wheel_nm,2);Encode_Floats(&v,s->geometry,4);Encode_Floats(&v,s->length_reference,2);Encode_Floats(&v,s->auxiliary_nm,4);
        jrl_pf32(p+296,s->kp);jrl_pf32(p+300,s->kd);jrl_p32(p+304,2000u);jrl_pf32(p+308,MACHINE_DM_OUTPUT_LIMIT_NM);
        jrl_p32(p+316,s->completed_mask);v=p+320;Encode_Floats(&v,s->quat,4);
        jrl_pf32(p+336,s->amplitude_rad);
        length+=jrl_finish(frame);
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        const telemetry_sample_t *s = &queue[(tail + i) % QueueSize];
        uint8_t *frame = tx + length;
        jrl_header(frame, JRL_TELEMETRY, JRL_TELEMETRY_BYTES, 0u, s->reset, s->sequence, s->time_us);
        uint8_t *p = frame + JRL_HEADER;
        jrl_p32(p, s->flags);
        jrl_p32(p + 4, s->fault);
        jrl_p32(p + 8, s->drops);
        jrl_p32(p + 12, s->obs_sequence);
        jrl_p32(p + 16, s->obs_ms);
        p += 20;
        Encode_Floats(&p, s->obs, RL_OBS_SIZE);
        Encode_Floats(&p, s->target, 6);
        Encode_Floats(&p, s->current, 6);
        Encode_Floats(&p, s->velocity, 6);
        Encode_Floats(&p, s->pd_nm, 6);
        Encode_Floats(&p, s->request_nm, 6);
        length += jrl_finish(frame);
        if ((s->flags & PdValid) && raw_subscribed && now - raw_lease_ms < RawLeaseMs)
        {
            frame = tx + length;
            jrl_header(frame, JRL_PD_TRACE, JRL_PD_TRACE_BYTES, raw_session,
                       s->reset, s->sequence, s->time_us);
            p = frame + JRL_HEADER;
            jrl_p32(p, s->control_ms);
            jrl_p32(p + 4, s->pd_action_sequence);
            p += 8;
            Encode_Floats(&p, s->pd_action, RL_ACTION_SIZE);
            length += jrl_finish(frame);
        }
    }
    const uint32_t stair_available = stair_head - stair_tail;
    const uint32_t stair_count = stair_available < BatchSize ? stair_available : BatchSize;
    __DMB();
    for (uint32_t i = 0; i < stair_count; ++i)
    {
        const diagnostic_sample_t *sample = &stair_queue[(stair_tail + i) % QueueSize];
        uint8_t *frame = tx + length;
        jrl_header(frame, JRL_STAIR_SAMPLE, JRL_STAIR_SAMPLE_BYTES, 0u,
                   sample->trial, sample->sequence, sample->time_us);
        uint8_t *payload = frame + JRL_HEADER;
        for (unsigned j = 0; j < 6; ++j)
        {
            jrl_p32(payload, sample->status[j]);
            payload += 4;
        }
        Encode_Floats(&payload, sample->values, JRL_STAIR_FLOATS);
        length += jrl_finish(frame);
    }
    if (probe_reply_ready)
    {
        const unsigned probe_length = jrl_finish(probe_reply);
        memcpy(tx + length, probe_reply, probe_length);
        length += probe_length;
    }
    const uint32_t raw_available = raw_head - raw_tail;
    __DMB();
    const uint32_t raw_count = raw_available < RawBatchSize ? raw_available : RawBatchSize;
    for (uint32_t i = 0; i < raw_count; ++i)
    {
        const raw_event_t *event = &raw_queue[(raw_tail + i) % RawQueueSize];
        uint8_t *frame = tx + length;
        jrl_header(frame, JRL_RAW_EVENT, JRL_RAW_EVENT_PREFIX + event->length,
                   raw_session, 0u, event->sequence, event->received_us);
        uint8_t *out = frame + JRL_HEADER;
        out[0] = event->source;
        out[1] = event->channel;
        jrl_p16(out + 2, event->length);
        jrl_p32(out + 4, event->id);
        jrl_p32(out + 8, raw_drops);
        memcpy(out + JRL_RAW_EVENT_PREFIX, event->data, event->length);
        length += jrl_finish(frame);
    }
    const uint8_t send_sensors = raw_subscribed && now - raw_lease_ms < RawLeaseMs &&
                                 (!sensor_sequence || now - sensor_last_ms >= 5u);
    uint64_t rc_ns = 0u, imu_ns = 0u;
    if (send_sensors) { length += Encode_Sensors(tx + length, now, &rc_ns, &imu_ns); }
    if (motor_ack_pending)
    {
        const unsigned ack_length = jrl_finish(motor_ack);
        memcpy(tx + length, motor_ack, ack_length);
        length += ack_length;
    }
    if (length && CDC_Transmit_HS(tx, (uint16_t)length) == USBD_OK)
    {
        if (send_sensors)
        {
            sensor_rc_sent_ns = rc_ns;
            sensor_imu_sent_ns = imu_ns;
            sensor_last_ms = now;
            ++sensor_sequence;
        }
        probe_reply_ready = 0u;
        motor_ack_pending = 0u;
        if (restart_session) { cold_restart_sent_ms = now; }
        if (outgoing_ready)
        {
            pending[outgoing.sequence % PendingCount] = outgoing;
            outgoing_ready = 0u;
        }
        pd_report_length = 0u;
        __DMB();
        tail += count;
        pace2_tail += pace2_count;
        stair_tail += stair_count;
        raw_tail += raw_count;
    }
}

void Jetson_Usb_Task(void *argument)
{
    (void)argument;
    usb_task = xTaskGetCurrentTaskHandle();
    for (;;)
    {
        (void)ulTaskNotifyTake(pdTRUE, 1u);
        Usb_Pump();
    }
}
