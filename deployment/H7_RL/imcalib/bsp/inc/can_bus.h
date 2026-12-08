/*
 * 管理三路FDCAN的ID回调、发送队列与故障恢复；接收中断按ID派发到电机驱动缓存。
 * bus-off恢复后等待新RX再恢复ACTIVE；共享硬复位会影响三路，发送HAL_OK不是总线执行回执。
 */

#ifndef __CAN_BUS_H
#define __CAN_BUS_H

#include "main.h"
#include "fdcan.h"
#include "motor_types.h"
#include <stdbool.h>

#define CAN_BUS_NUM         3
#define CAN_BUS_ROUTE_MAX   8
#define CAN_BUS_DEAD_MS     100
#define CAN_BUS_REINIT_MS   100
#define CAN_BUS_BO_BASE_MS  10u
#define CAN_BUS_BO_MAX_MS   500u
#define CAN_BUS_BO_RETRY_MAX 6u
#define CAN_BUS_TX_DEAD_MS  100u

/* 回调类型 */
typedef void (*can_parse_fn_t)(void *ctx, uint32_t can_id,
                                const uint8_t *data, uint8_t len);

/* 总线状态 */
typedef enum {
    CAN_BUS_STATE_ACTIVE = 0,
    CAN_BUS_STATE_DEAD,
    CAN_BUS_STATE_RECOVERING, /* 本轮启动成功，等待新反馈 */
} can_bus_state_t;

/* 每条总线本次试验的首次错误快照，全部为32位原始值；恢复不清除。 */
typedef struct {
    uint32_t tag;
    uint32_t tx_snapshot_valid;
    uint32_t tx_failure_count;
    uint32_t first_tx_tick_ms;
    uint32_t first_tx_status;
    uint32_t first_tx_stage; /* 1总线DEAD/2 FIFO满/3 HAL提交错误 */
    uint32_t first_tx_can_id;
    uint32_t first_tx_psr;
    uint32_t first_tx_ecr;
    uint32_t first_tx_txfqs;
    uint32_t first_tx_cccr;
    uint32_t first_tx_hal_state;
    uint32_t first_tx_hal_error;
    uint32_t bus_off_count;
    uint32_t first_bus_off_tick_ms;
    uint32_t first_bus_off_psr;
    uint32_t first_bus_off_ecr;
    uint32_t reserved[7]; /* 记录填充为96字节，整缓存行清理，避免影响相邻数据。 */
} can_bus_diagnostics_t;
extern volatile can_bus_diagnostics_t can_bus_diagnostics[CAN_BUS_NUM];
/* 新试次清零并写入调用方标识；仅任务调用，不改变控制器状态。 */
void Can_Bus_Diagnostics_Reset(uint32_t tag);

/* 电机固定参 (DM / DJI 共用): 报文 ID (总线按机器选) */



/* 路由条目 */
typedef struct {
    uint32_t       can_id;
    can_parse_fn_t parse;
    void          *ctx;
} can_route_t;

/* 每条总线运行时 */
typedef struct {
    can_route_t           route[CAN_BUS_ROUTE_MAX];
    volatile uint32_t     route_cnt;
    FDCAN_TxHeaderTypeDef tx_template;
    volatile can_bus_state_t state;
    volatile uint32_t     alive_cnt;
    volatile uint32_t     alive_prev;
    uint32_t              dead_since;
    volatile uint32_t     reinit_tick;
    volatile uint32_t     tx_feed_tick;
    volatile uint8_t      bus_off_recovering;
    volatile uint8_t      bus_off_retry_count;
    uint32_t              recover_attempts;
    uint32_t              hardware_resets; /* 保留诊断兼容；本版运行期不执行共享复位。 */
    uint32_t              last_error; /* 最近一次HAL失败的错误，成功后保留 */
    uint8_t               failed_step; /* 0通过/1停止/2初始化/3滤波/4启动/5通知/6 TDC配置/7 TDC使能 */
} can_bus_t;

void    Can_Bus_Init(void);
/* 共享外设复位仅供启动清理，须在任何MX_FDCANx_Init之前调用。 */
void    Can_Bus_Reset_Hardware(void);
bool    Can_Bus_Register(FDCAN_HandleTypeDef *hfdcan, uint32_t can_id,
                         can_parse_fn_t fn, void *ctx);
HAL_StatusTypeDef Can_Bus_Transmit(FDCAN_HandleTypeDef *hfdcan, uint32_t can_id,
                                   const uint8_t *data, uint8_t len);
/* 通信任务推进恢复；恢复态不直接判死，DEAD或参考RX/TX看门狗超时返回false。 */
bool    Can_Bus_Online(bool expect_traffic);
/* 按总线号取句柄 (1=FDCAN1 2=FDCAN2 3=FDCAN3) */
FDCAN_HandleTypeDef *Can_Bus_Handle(uint8_t bus);
can_bus_state_t Can_Bus_State(uint8_t bus);


#endif
