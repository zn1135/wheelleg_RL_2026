#ifndef JETSON_RAW_IO_H
#define JETSON_RAW_IO_H

#include <stdint.h>

/* USB转发入口。CAN通道使用板上总线号，UART通道使用外设号。 */
void Jetson_Raw_Rx_From_ISR(uint8_t source, uint8_t channel, uint32_t id,
                            const uint8_t *data, uint16_t length, uint64_t received_ns);

#endif
