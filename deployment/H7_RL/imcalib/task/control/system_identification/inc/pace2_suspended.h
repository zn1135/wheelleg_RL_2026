#ifndef PACE2_SUSPENDED_H
#define PACE2_SUSPENDED_H
#include "control_frame.h"
#include "torque_output.h"
void Pace2_Mode_Update(const control_frame_t *frame, ctrl_strategy_t strategy);
uint8_t Pace2_Is_Preparing(void);
uint8_t Pace2_Record_Pending(void);
void Pace2_Control_Update(const control_frame_t *frame, torque_output_t *torque, uint8_t *dispatch);
void Pace2_Record(const control_frame_t *frame, const torque_output_t *applied);
#endif
