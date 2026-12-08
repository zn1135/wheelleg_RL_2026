#ifndef CONTROL_FAULT_H
#define CONTROL_FAULT_H
#include "control_frame.h"
/* 恢复中CAN告警不撤力；确认电机总线DEAD才保留CAN故障。 */
uint32_t Control_Qualified_Fault(uint32_t raw_fault, ctrl_strategy_t strategy);
#endif
