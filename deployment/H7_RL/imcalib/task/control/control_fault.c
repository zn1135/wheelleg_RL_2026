#include "control_fault.h"
#include "robot_state.h"
#include "can_bus.h"
uint32_t Control_Qualified_Fault(uint32_t raw_fault, ctrl_strategy_t strategy)
{
    (void)strategy;
    for (uint8_t i = 0u; i < DM_MOTOR_NUM; ++i)
    {
        if (Can_Bus_State(machine->hip.dm_bus[i]) == CAN_BUS_STATE_DEAD) { return raw_fault; }
    }
    if (Can_Bus_State(machine->wheel.dji_bus) == CAN_BUS_STATE_DEAD) { return raw_fault; }
    return raw_fault & ~(uint32_t)FAULT_CAN;
}
