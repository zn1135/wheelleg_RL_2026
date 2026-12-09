/*
 * 定义跨任务共享对象；上电创建执行/推理信号量，装入腿几何并清控制器历史。
 * TIM6经Policy_Tick_Div唤醒策略任务；Action_State_Clear使旧动作及在途推理失效。
 */

#ifndef ROBOT_CONTROL_H
#define ROBOT_CONTROL_H

#include "main.h"
#include "cmsis_os.h"
#include "rc_command.h"
#include "feedback_snapshot.h"
#include "machine_config.h"
#include "rl_types.h"
#include "leg_compensation.h"

/* 执行拍快照 */
#include "control_frame.h"

extern osSemaphoreId ctrl_tick_sem_handle;
extern osSemaphoreId policy_tick_sem_handle;

void Robot_Control_Init(void);
uint8_t Robot_Control_Enable_Allowed(void);
void Action_State_Clear(void);
/* TIM6 节拍分频: 每 MACHINE_POLICY_DIV 拍释放策略节拍 (ISR 调用) */
void Policy_Tick_Div(void);
void imu_task_init(void);
void imu_task_body(void);
void ctrl_task_body(void);
void output_task_init(void);
void output_task_body(void);
uint8_t output_task_lqr_engaged(void);
uint8_t output_task_rl_engaged(void);
void comm_task_body(void);
void background_task_body(void);

#endif
