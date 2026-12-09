/*
 * 管理三路FDCAN的ID回调、发送队列与故障恢复；接收中断按ID派发到电机驱动缓存。
 * bus-off恢复后等待新RX再恢复ACTIVE；共享硬复位会影响三路，发送HAL_OK不是总线执行回执。
 */

#include "can_bus.h"
#include "dm.h"
#include "jetson_protocol.h"
#include "jetson_raw_io.h"
#include "FreeRTOS.h"
#include "task.h"
#include "latency_capture.h"
#include "mono_ns.h"
#include "output_capture.h"
#include "machine_config.h"
#include <string.h>

static can_bus_t can_bus[CAN_BUS_NUM];

static FDCAN_HandleTypeDef *handles[CAN_BUS_NUM] = { &hfdcan1, &hfdcan2, &hfdcan3 };
volatile can_bus_diagnostics_t can_bus_diagnostics[CAN_BUS_NUM] __attribute__((aligned(32)));

/* 主控启用DCache，错误快照清理到RAM后才可由命令行调试器可靠读取。 */
static void Can_Bus_Diagnostics_Flush(void)
{
    SCB_CleanDCache_by_Addr((uint32_t *)(void *)can_bus_diagnostics, (int32_t)sizeof(can_bus_diagnostics));
}

void Can_Bus_Diagnostics_Reset(uint32_t tag)
{
    taskENTER_CRITICAL();
    memset((void *)can_bus_diagnostics, 0, sizeof(can_bus_diagnostics));
    for (uint32_t i = 0u; i < CAN_BUS_NUM; ++i) { can_bus_diagnostics[i].tag = tag; }
    Can_Bus_Diagnostics_Flush();
    taskEXIT_CRITICAL();
}

/* 调用方已保护发送临界区；只在首次失败读取寄存器，避免后续重试覆盖源头。 */
static void Can_Bus_Record_Tx_Failure(uint32_t idx, uint32_t can_id,
                                      HAL_StatusTypeDef status, uint32_t stage)
{
    volatile can_bus_diagnostics_t *d = &can_bus_diagnostics[idx];
    ++d->tx_failure_count;
    if (d->tx_snapshot_valid) { Can_Bus_Diagnostics_Flush(); return; }
    FDCAN_HandleTypeDef *h = handles[idx];
    d->first_tx_tick_ms = HAL_GetTick();
    d->first_tx_status = (uint32_t)status;
    d->first_tx_stage = stage;
    d->first_tx_can_id = can_id;
    d->first_tx_psr = h->Instance->PSR;
    d->first_tx_ecr = h->Instance->ECR;
    d->first_tx_txfqs = h->Instance->TXFQS;
    d->first_tx_cccr = h->Instance->CCCR;
    d->first_tx_hal_state = (uint32_t)h->State;
    d->first_tx_hal_error = HAL_FDCAN_GetError(h);
    d->tx_snapshot_valid = 1u;
    Can_Bus_Diagnostics_Flush();
}
#if MACHINE_LATENCY_CAPTURE_ENABLE
/* 每个硬件TX buffer独立保存原提交信息；不能用最新全局命令配完成IRQ。 */
static latency_record_t latency_tx[CAN_BUS_NUM][32];
static uint8_t latency_tx_active[CAN_BUS_NUM][32];
static uint32_t latency_tx_sequence;

static void Can_Latency_Finish(uint32_t bus, uint32_t slot, uint64_t now_ns, uint8_t result)
{
    latency_record_t record;
    if (!latency_tx_active[bus][slot]) { return; }
    record = latency_tx[bus][slot];
    record.end_ns = now_ns;
    record.flags = (uint8_t)((record.flags & 0x80u) | result);
    latency_tx_active[bus][slot] = 0u;
    Latency_Can_Pending(0u);
    Latency_Capture_Push(&record);
}


#endif

/* FDCAN1/2/3共用RCC复位，不能在单路掉线时直接复位整个模块。 */
void Can_Bus_Reset_Hardware(void)
{
#if MACHINE_LATENCY_CAPTURE_ENABLE
    for(uint32_t bus=0u;bus<CAN_BUS_NUM;bus++)
    {
        for(uint32_t slot=0u;slot<32u;slot++) { Can_Latency_Finish(bus,slot,Mono_Ns_Get(),4u); }
    }
#endif
    const IRQn_Type irq[CAN_BUS_NUM][2] = {
        {FDCAN1_IT0_IRQn, FDCAN1_IT1_IRQn},
        {FDCAN2_IT0_IRQn, FDCAN2_IT1_IRQn},
        {FDCAN3_IT0_IRQn, FDCAN3_IT1_IRQn}
    };

    for (uint32_t i = 0u; i < CAN_BUS_NUM; i++)
    {
        HAL_NVIC_DisableIRQ(irq[i][0]);
        HAL_NVIC_DisableIRQ(irq[i][1]);
        HAL_NVIC_ClearPendingIRQ(irq[i][0]);
        HAL_NVIC_ClearPendingIRQ(irq[i][1]);
    }
    __HAL_RCC_FDCAN_CLK_ENABLE();
    __HAL_RCC_FDCAN_FORCE_RESET();
    __DSB();
    __HAL_RCC_FDCAN_RELEASE_RESET();
    __DSB();
}


/* 按总线号取句柄 */
FDCAN_HandleTypeDef *Can_Bus_Handle(uint8_t bus)
{
    if (bus < 1u || bus > CAN_BUS_NUM)
    {
        return NULL;
    }
    return handles[bus - 1u];
}

/* 句柄指针→下标 */
static int32_t Can_Bus_Hw_Index(const FDCAN_HandleTypeDef *hfdcan)
{
    if (hfdcan == &hfdcan1) return 0;
    if (hfdcan == &hfdcan2) return 1;
    if (hfdcan == &hfdcan3) return 2;
    return -1;
}

/* 配置滤波器 + 启动 + 开中断 */
static bool Can_Bus_Start(uint32_t idx)
{
    FDCAN_HandleTypeDef *hfdcan = handles[idx];
    can_bus_t *bus = &can_bus[idx];

    FDCAN_FilterTypeDef filter = {0};
    filter.IdType       = FDCAN_STANDARD_ID;
    filter.FilterType   = FDCAN_FILTER_MASK;
    filter.FilterConfig = FDCAN_FILTER_TO_RXFIFO0;
    filter.FilterID1    = 0x000;
    filter.FilterID2    = 0x000;
    filter.FilterIndex = 0;
    bus->failed_step = 3u;
    if (HAL_FDCAN_ConfigFilter(hfdcan, &filter) != HAL_OK)
    {
        return false;
    }
    /* FD+BRS在每次启动/恢复时重设TDC，使用当前数据段采样时序。 */
    if (hfdcan->Init.FrameFormat == FDCAN_FRAME_FD_BRS)
    {
        bus->failed_step = 6u;
        if (HAL_FDCAN_ConfigTxDelayCompensation(hfdcan, hfdcan->Init.DataTimeSeg1, 0u) != HAL_OK)
        {
            return false;
        }
        bus->failed_step = 7u;
        if (HAL_FDCAN_EnableTxDelayCompensation(hfdcan) != HAL_OK)
        {
            return false;
        }
    }
    bus->failed_step = 4u;
    if (HAL_FDCAN_Start(hfdcan) != HAL_OK)
    {
        return false;
    }
    bus->failed_step = 5u;
    if (HAL_FDCAN_ActivateNotification(hfdcan, FDCAN_IT_RX_FIFO0_NEW_MESSAGE, 0) != HAL_OK || HAL_FDCAN_ActivateNotification(hfdcan, FDCAN_IT_RX_FIFO0_MESSAGE_LOST, 0) != HAL_OK || HAL_FDCAN_ActivateNotification(hfdcan, FDCAN_IT_BUS_OFF, 0) != HAL_OK)
    {
        (void)HAL_FDCAN_Stop(hfdcan);
        return false;
    }
#if MACHINE_LATENCY_CAPTURE_ENABLE
    (void)HAL_FDCAN_ActivateNotification(hfdcan,FDCAN_IT_TX_COMPLETE,0xffffffffu);
#endif
    bus->failed_step = 0u;
    return true;
}

/* 仅通信任务调用：保留路由，按原Init恢复对应控制器；HAL出错仍可下一轮重试。 */
static void Can_Bus_Recover(uint32_t idx, uint32_t now)
{
    can_bus_t *bus = &can_bus[idx];
    FDCAN_HandleTypeDef *hfdcan = handles[idx];

    bus->state = CAN_BUS_STATE_DEAD;
    bus->reinit_tick = now;
    bus->recover_attempts++;
    /* 先屏蔽本控制器中断；高优先级执行任务也不能在重建期间继续写队列。 */
    WRITE_REG(hfdcan->Instance->IE, 0u);
    WRITE_REG(hfdcan->Instance->ILE, 0u);
#if MACHINE_LATENCY_CAPTURE_ENABLE
    for(uint32_t slot=0u;slot<32u;slot++) { Can_Latency_Finish(idx,slot,Mono_Ns_Get(),4u); }
#endif
    SET_BIT(hfdcan->Instance->TXBCR, hfdcan->Instance->TXBRP);
    bus->failed_step = 1u;
    if (hfdcan->State == HAL_FDCAN_STATE_BUSY && HAL_FDCAN_Stop(hfdcan) != HAL_OK)
    {
        bus->last_error = HAL_FDCAN_GetError(hfdcan); /* Stop失败后仍尝试重新初始化。 */
    }
    bus->failed_step = 2u;
    if (HAL_FDCAN_Init(hfdcan) != HAL_OK)
    {
        goto failed;
    }
    bus->alive_prev = bus->alive_cnt; /* 旧接收计数不能证明本轮恢复。 */
    if (!Can_Bus_Start(idx))
    {
        goto failed;
    }
    bus->state = CAN_BUS_STATE_RECOVERING;
    return;
failed:
    bus->last_error = HAL_FDCAN_GetError(hfdcan);
}

/* CKP运行期恢复：只Abort/Stop/Start对应控制器，不重建三路共享外设。 */
static void Can_Bus_BusOff_Recover(uint32_t idx, uint32_t now)
{
    FDCAN_HandleTypeDef *h = handles[idx];
    can_bus_t *bus = &can_bus[idx];
    HAL_StatusTypeDef abort_status = HAL_FDCAN_AbortTxRequest(h, 0xffffffffu);
    HAL_StatusTypeDef stop_status = HAL_FDCAN_Stop(h);
    HAL_StatusTypeDef start_status = HAL_FDCAN_Start(h);
    if (abort_status != HAL_OK || stop_status != HAL_OK || start_status != HAL_OK)
    {
        bus->last_error = HAL_FDCAN_GetError(h);
    }
    ++bus->recover_attempts;
    ++bus->bus_off_retry_count;
    bus->reinit_tick = now;
}

/* 初始化 */
void Can_Bus_Init(void)
{
    for (uint32_t i = 0; i < CAN_BUS_NUM; i++)
    {
        can_bus_t *bus = &can_bus[i];

        bus->tx_template.Identifier          = 0;
        bus->tx_template.IdType              = FDCAN_STANDARD_ID;
        bus->tx_template.TxFrameType         = FDCAN_DATA_FRAME;
        bus->tx_template.DataLength          = FDCAN_DLC_BYTES_8;
        bus->tx_template.ErrorStateIndicator = FDCAN_ESI_ACTIVE;
        bus->tx_template.BitRateSwitch       = handles[i]->Init.FrameFormat == FDCAN_FRAME_FD_BRS ? FDCAN_BRS_ON : FDCAN_BRS_OFF;
        bus->tx_template.FDFormat            = handles[i]->Init.FrameFormat == FDCAN_FRAME_CLASSIC ? FDCAN_CLASSIC_CAN : FDCAN_FD_CAN;
        bus->tx_template.TxEventFifoControl  = FDCAN_NO_TX_EVENTS;
        bus->tx_template.MessageMarker       = 0;

        bus->state        = CAN_BUS_STATE_ACTIVE;
        bus->route_cnt    = 0;
        bus->alive_cnt    = 0;
        bus->alive_prev   = 0;
        bus->dead_since   = HAL_GetTick();
        bus->reinit_tick  = HAL_GetTick();
        bus->tx_feed_tick = HAL_GetTick();
        bus->bus_off_recovering = 0u;
        bus->bus_off_retry_count = 0u;
        bus->recover_attempts = 0u;
        bus->hardware_resets = 0u;
        bus->last_error = 0u;

        /* 统一应用机器Init参数；初始化失败交给任务重试，不在这里永久停机。 */
        Can_Bus_Recover(i, HAL_GetTick());
    }
}

/* 路由注册 */
bool Can_Bus_Register(FDCAN_HandleTypeDef *hfdcan, uint32_t can_id,
                      can_parse_fn_t fn, void *ctx)
{
    int32_t idx = Can_Bus_Hw_Index(hfdcan);
    if (idx < 0) return false;

    can_bus_t *bus = &can_bus[idx];
    if (bus->route_cnt >= CAN_BUS_ROUTE_MAX) return false;

    for (uint32_t i = 0; i < bus->route_cnt; i++)
        if (bus->route[i].can_id == can_id) return false;

    uint32_t slot = bus->route_cnt;
    can_route_t *r = &bus->route[slot];
    r->can_id = can_id;
    r->parse  = fn;
    r->ctx    = ctx;
    __DMB();
    bus->route_cnt = slot + 1u;
    return true;
}

/* 构造CAN标准帧并尝试加入HAL发送FIFO；返回HAL状态，不等待电机回报。 */
HAL_StatusTypeDef Can_Bus_Transmit(FDCAN_HandleTypeDef *hfdcan, uint32_t can_id,
                                   const uint8_t *data, uint8_t len)
{
    FDCAN_TxHeaderTypeDef tx_header;
    HAL_StatusTypeDef status;
    int32_t idx;
#if MACHINE_LATENCY_CAPTURE_ENABLE
    latency_record_t trace={0};
    uint32_t slot;
    uint64_t returned_ns;
    trace.begin_ns=Mono_Ns_Get();
#endif

    idx = Can_Bus_Hw_Index(hfdcan);
    if (idx < 0 || len > 8u)
    {
        return HAL_ERROR;
    }
    if (!Dm_Torque_Frame_Allowed(hfdcan,can_id,data,len)) { return HAL_ERROR; }
#if MACHINE_LATENCY_CAPTURE_ENABLE
    trace.kind=LATENCY_CAN;trace.source=(uint8_t)(idx+1);trace.value[0]=can_id;
    memcpy(&trace.value[4],data,len);Latency_Can_Context(&trace);
#endif
    /* 发送临界 */
    taskENTER_CRITICAL();
#if MACHINE_LATENCY_CAPTURE_ENABLE
    trace.correlation=++latency_tx_sequence;
#endif
    if (HAL_FDCAN_GetTxFifoFreeLevel(hfdcan) == 0u)
    {
        Can_Bus_Record_Tx_Failure((uint32_t)idx, can_id, HAL_ERROR, 2u);
#if MACHINE_LATENCY_CAPTURE_ENABLE
        trace.end_ns=Mono_Ns_Get();trace.value[2]=(uint32_t)trace.end_ns;trace.value[3]=(uint32_t)(trace.end_ns>>32);trace.value[1]=HAL_ERROR;trace.flags|=3u;if(latency_recording) { Latency_Capture_Push(&trace); }
#endif
        taskEXIT_CRITICAL();
        return HAL_ERROR;
    }
    tx_header = can_bus[idx].tx_template;
    tx_header.Identifier = can_id;
    tx_header.DataLength = len;
#if MACHINE_LATENCY_CAPTURE_ENABLE
    slot=(hfdcan->Instance->TXFQS & FDCAN_TXFQS_TFQPI)>>FDCAN_TXFQS_TFQPI_Pos;
    if(latency_tx_active[idx][slot]) { uint32_t bit=1u<<slot;Can_Latency_Finish(idx,slot,Mono_Ns_Get(),((hfdcan->Instance->TXBTO & bit) && !(hfdcan->Instance->TXBRP & bit)) ? 2u:4u); }
#endif
    status = HAL_FDCAN_AddMessageToTxFifoQ(hfdcan, &tx_header, (uint8_t *)data);
    if (status == HAL_OK) { can_bus[idx].tx_feed_tick = HAL_GetTick(); }
    if (status != HAL_OK) { Can_Bus_Record_Tx_Failure((uint32_t)idx, can_id, status, 3u); }
#if MACHINE_LATENCY_CAPTURE_ENABLE
    returned_ns=Mono_Ns_Get();trace.value[2]=(uint32_t)returned_ns;trace.value[3]=(uint32_t)(returned_ns>>32);
    if(status==HAL_OK && latency_recording) { trace.value[1]=slot;latency_tx[idx][slot]=trace;latency_tx_active[idx][slot]=1u;Latency_Can_Pending(1u); }
    else if(status!=HAL_OK && latency_recording) { trace.end_ns=returned_ns;trace.value[1]=(uint32_t)status;trace.flags|=3u;if(latency_recording) { Latency_Capture_Push(&trace); } }
    if(hfdcan==Can_Bus_Handle(machine->wheel.dji_bus) && can_id==0x200u && len==8u) { Output_Capture_CAN(data,can_id,(uint8_t)status,trace.begin_ns,returned_ns); }
#endif
    taskEXIT_CRITICAL();
    return status;
}


#if MACHINE_LATENCY_CAPTURE_ENABLE
void HAL_FDCAN_TxBufferCompleteCallback(FDCAN_HandleTypeDef *hfdcan, uint32_t BufferIndexes)
{
    int32_t idx = Can_Bus_Hw_Index(hfdcan);
    uint64_t now_ns = Mono_Ns_Get();
    if (idx < 0) { return; }
    for (uint32_t slot = 0u; slot < 32u; slot++)
    {
        uint32_t bit = 1u << slot;
        if ((BufferIndexes & bit) && !(hfdcan->Instance->TXBRP & bit))
        { Can_Latency_Finish((uint32_t)idx, slot, now_ns, 1u); }
    }
}



#endif
/* ISR 接收 */
void HAL_FDCAN_RxFifo0Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo0ITs)
{
    if (!(RxFifo0ITs & FDCAN_IT_RX_FIFO0_NEW_MESSAGE)) return;

    int32_t idx = Can_Bus_Hw_Index(hfdcan);
    if (idx < 0) return;

    can_bus_t *bus = &can_bus[idx];
    FDCAN_RxHeaderTypeDef rx_header;
    uint8_t data[64];

    while (HAL_FDCAN_GetRxFifoFillLevel(hfdcan, FDCAN_RX_FIFO0) > 0)
    {
        if (HAL_FDCAN_GetRxMessage(hfdcan, FDCAN_RX_FIFO0, &rx_header, data) != HAL_OK)
            break;

        bus->alive_cnt++;
        /* FD 帧也放行 (达妙 FD 1M/4M 反馈) */
        if (rx_header.IdType != FDCAN_STANDARD_ID || rx_header.RxFrameType != FDCAN_DATA_FRAME || rx_header.DataLength != FDCAN_DLC_BYTES_8)
        {
            continue;
        }
        Jetson_Raw_Rx_From_ISR(JRL_RAW_SOURCE_CAN, (uint8_t)(idx + 1), rx_header.Identifier,
                               data, 8u, 0u);

        for (uint32_t i = 0; i < bus->route_cnt; i++)
        {
            if (bus->route[i].can_id == rx_header.Identifier)
            {
                bus->route[i].parse(bus->route[i].ctx,
                                    rx_header.Identifier, data,
                                    (uint8_t)rx_header.DataLength);
                break;
            }
        }
    }
}

/* bus-off中断只记录真正进入故障，退出通知不停止控制器；重启交给通信任务。 */
void HAL_FDCAN_ErrorStatusCallback(FDCAN_HandleTypeDef *hfdcan, uint32_t ErrorStatusITs)
{
    if (!(ErrorStatusITs & FDCAN_IT_BUS_OFF))
    {
        return;
    }
    const uint32_t psr = hfdcan->Instance->PSR;
    if (!(psr & FDCAN_PSR_BO)) { return; }

    int32_t idx = Can_Bus_Hw_Index(hfdcan);
    if (idx < 0) return;

    volatile can_bus_diagnostics_t *d = &can_bus_diagnostics[idx];
    ++d->bus_off_count;
    if (d->bus_off_count == 1u)
    {
        d->first_bus_off_tick_ms = HAL_GetTick();
        d->first_bus_off_psr = psr;
        d->first_bus_off_ecr = hfdcan->Instance->ECR;
    }
    Can_Bus_Diagnostics_Flush();

    if (can_bus[idx].state == CAN_BUS_STATE_ACTIVE || !can_bus[idx].bus_off_recovering)
    {
        can_bus[idx].alive_prev = can_bus[idx].alive_cnt;
        can_bus[idx].reinit_tick = HAL_GetTick();
        can_bus[idx].bus_off_retry_count = 0u;
        can_bus[idx].bus_off_recovering = 1u;
        can_bus[idx].state = CAN_BUS_STATE_RECOVERING;
    }
}

can_bus_state_t Can_Bus_State(uint8_t bus)
{
    return bus >= 1u && bus <= CAN_BUS_NUM ? can_bus[bus - 1u].state : CAN_BUS_STATE_DEAD;
}


/* 看门狗 */
bool Can_Bus_Online(bool expect_traffic)
{
    uint32_t now = HAL_GetTick();
    bool all_ok = true;

    for (uint32_t i = 0; i < CAN_BUS_NUM; i++)
    {
        can_bus_t *bus = &can_bus[i];

        /* 本机没在这条总线登记设备 → 不要求流量 */
        if (bus->route_cnt == 0u)
        {
            bus->alive_prev = bus->alive_cnt;
            bus->dead_since = now;
            continue;
        }

        bool alive_changed = (bus->alive_cnt != bus->alive_prev);
        bool running = handles[i]->State == HAL_FDCAN_STATE_BUSY && !(handles[i]->Instance->CCCR & FDCAN_CCCR_INIT) && !(handles[i]->Instance->PSR & FDCAN_PSR_BO);

        if (bus->state == CAN_BUS_STATE_ACTIVE && !running)
        {
            bus->state = CAN_BUS_STATE_RECOVERING;
            bus->bus_off_recovering = 1u;
            bus->bus_off_retry_count = 0u;
            bus->alive_prev = bus->alive_cnt;
            bus->reinit_tick = now;
        }
        /* 只有本轮启动通过、硬件运行且收到新帧，才解除CAN故障。 */
        if (bus->state != CAN_BUS_STATE_ACTIVE && running && alive_changed)
        {
            bus->state = CAN_BUS_STATE_ACTIVE;
            bus->bus_off_recovering = 0u;
            bus->bus_off_retry_count = 0u;
        }

        /* 运行期按CKP的10/20/40/...ms退避，启动初始化失败仍沿用原重试。 */
        if (bus->bus_off_recovering)
        {
            if (bus->bus_off_retry_count >= CAN_BUS_BO_RETRY_MAX)
            {
                bus->state = CAN_BUS_STATE_DEAD;
            }
            else
            {
                uint32_t delay = CAN_BUS_BO_BASE_MS << bus->bus_off_retry_count;
                if (delay > CAN_BUS_BO_MAX_MS) { delay = CAN_BUS_BO_MAX_MS; }
                if (now - bus->reinit_tick >= delay) { Can_Bus_BusOff_Recover(i, now); }
            }
        }
        else if (bus->failed_step != 0u && bus->state != CAN_BUS_STATE_ACTIVE && now - bus->reinit_tick >= CAN_BUS_REINIT_MS)
        {
            Can_Bus_Recover(i, now);
            all_ok = false;
            continue;
        }

        if (!expect_traffic)
        {
            bus->alive_prev = bus->alive_cnt;
            bus->dead_since = now;
            if (bus->state == CAN_BUS_STATE_DEAD)
            {
                all_ok = false;
            }
            continue;
        }

        /* RX 看门狗 */
        if (alive_changed)
        {
            bus->alive_prev = bus->alive_cnt;
            bus->dead_since = now;
        }
        else if (now - bus->dead_since > CAN_BUS_DEAD_MS)
        {
            all_ok = false;
            if (bus->state == CAN_BUS_STATE_ACTIVE)
            {
                bus->state = CAN_BUS_STATE_DEAD;
                bus->alive_prev = bus->alive_cnt;
                bus->reinit_tick = now;
            }
        }

        if (now - bus->tx_feed_tick > CAN_BUS_TX_DEAD_MS) { all_ok = false; }
        if (bus->state == CAN_BUS_STATE_DEAD)
        {
            all_ok = false;
        }
    }
    return all_ok;
}
