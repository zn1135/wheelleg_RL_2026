/* H7与Jetson的JRL2实控和遥测协议，字段显式按小端编码。 */
#ifndef JETSON_PROTOCOL_H
#define JETSON_PROTOCOL_H
#include <stdint.h>
#include <string.h>
#define JRL_VERSION 2u
#define JRL_MAX_FRAME 384u
#define JRL_HEADER 32u
#define JRL_EXTERNAL_CONTRACT 3000202u

/* 输入两帧共150个float，顺序是obs[25]、history[125]。
 * 每半帧末尾追加相同的12字节快照：u32跳跃标志、f32支持力N、f32平均腿长m。
 * 跳跃标志bit0选择、bit1摇杆组合到位、bit2支持力有效、bit3传统AIR腾空。
 * 动作回包携带原请求标识、6路原始动作及Jetson推理耗时us。 */
enum {
    JRL_TELEMETRY = 5,
    JRL_INPUT_FIRST = 6,
    JRL_INPUT_SECOND = 7,
    JRL_REPLY = 8,
    JRL_READY = 10,
    JRL_EXTERNAL_PD = 11,
    JRL_EXTERNAL_RESTART = 12, /* 发给旧会话，要求结束当前推理进程。 */
    /* type 13 reserved for historical swing recordings; no firmware producer. */
    JRL_STAIR_SAMPLE = 14,
    JRL_IO_PROBE_REQUEST = 15, /* 仅测时，40字节模拟CAN负载。 */
    JRL_IO_PROBE_REPLY = 16,   /* 188字节模拟反馈，前8字节为H7解析完成时间us。 */
    JRL_IO_FEEDBACK_REQUEST = 17, /* 影子测试请求，内容不会进入执行器链。 */
    JRL_IO_FEEDBACK_REPLY = 18,
    JRL_RAW_SUBSCRIBE = 19, /* 空载荷，独立测量会话；需要定期续订。 */
    JRL_RAW_EVENT = 20,     /* u8来源/u8通道/u16长度/u32 ID/u32累计丢弃，随后原始字节。 */
    JRL_SENSOR_SAMPLE = 21, /* 更新位mask(u8)，DR16(12B)，HI229(56B)。 */
    JRL_MOTOR_COMMAND = 22, /* 撤力位 + 固定顺序的四髋及双轮组帧。 */
    JRL_MOTOR_COMMAND_ACK = 23, /* u8 校验通过、u8 当前需要撤力，仅影子回执。 */
    JRL_PD_TRACE = 24, /* 与 type 5 同序号和时间：拍时间ms、动作请求号、六路实际采用动作。 */
    JRL_PACE2_SAMPLE = 25, /* PACE2独立布局，见pace2_types.h及导出器。 */
    JRL_PD_TRACE_BYTES = 32,
    JRL_SENSOR_SAMPLE_BYTES = 69,
    JRL_SENSOR_RC_UPDATED = 1,
    JRL_SENSOR_IMU_UPDATED = 2,
    JRL_RAW_SOURCE_CAN = 1,
    JRL_RAW_SOURCE_UART = 2,
    JRL_RAW_EVENT_PREFIX = 12,
    JRL_RAW_MAX_DATA = 128,
    JRL_IO_PROBE_REQUEST_BYTES = 40,
    JRL_IO_PROBE_REPLY_BYTES = 188,
    JRL_TELEMETRY_BYTES = 240,
    JRL_READY_BYTES = 4,
    JRL_EXTERNAL_PD_BYTES = 16,
    JRL_EXTERNAL_RESTART_BYTES = 4,
    JRL_STAIR_FLOATS = 45,
    JRL_STAIR_SAMPLE_BYTES = 24 + JRL_STAIR_FLOATS * 4,
    JRL_HALF_FLOATS = 75,
    JRL_INPUT_BYTES = 4 + JRL_HALF_FLOATS * 4 + 12,
    JRL_REPLY_BYTES = 4 + 6 * 4 + 4
};
static inline uint16_t jrl_u16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1]<<8)); }
static inline uint32_t jrl_u32(const uint8_t *p) { return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static inline uint64_t jrl_u64(const uint8_t *p) { return jrl_u32(p)|((uint64_t)jrl_u32(p+4)<<32); }
static inline void jrl_p16(uint8_t *p,uint16_t v) { p[0]=(uint8_t)v;p[1]=(uint8_t)(v>>8); }
static inline void jrl_p32(uint8_t *p,uint32_t v) { for(unsigned i=0;i<4;i++) p[i]=(uint8_t)(v>>(8*i)); }
static inline void jrl_p64(uint8_t *p,uint64_t v) { jrl_p32(p,(uint32_t)v);jrl_p32(p+4,(uint32_t)(v>>32)); }
static inline float jrl_f32(const uint8_t *p) { uint32_t v=jrl_u32(p);float f;memcpy(&f,&v,4);return f; }
static inline void jrl_pf32(uint8_t *p,float f) { uint32_t v;memcpy(&v,&f,4);jrl_p32(p,v); }
static inline uint32_t jrl_crc(const uint8_t *p,unsigned n) {
    uint32_t c=0xffffffffu;
    for(unsigned i=0;i<n;i++) { c^=p[i];for(unsigned b=0;b<8;b++) c=(c>>1)^((0u-(c&1u))&0xedb88320u); }
    return ~c;
}
static inline void jrl_header(uint8_t *p,uint8_t type,uint16_t bytes,uint64_t session,uint32_t reset,uint32_t seq,uint64_t us) {
    memcpy(p,"JRL2",4);p[4]=JRL_VERSION;p[5]=type;jrl_p16(p+6,bytes);
    jrl_p64(p+8,session);jrl_p32(p+16,reset);jrl_p32(p+20,seq);jrl_p64(p+24,us);
}
static inline unsigned jrl_finish(uint8_t *p) { unsigned n=JRL_HEADER+jrl_u16(p+6);jrl_p32(p+n,jrl_crc(p,n));return n+4; }
typedef struct { uint8_t data[JRL_MAX_FRAME];uint16_t used; } jrl_parser_t;
/* 返回完整包长；调用者须在喂下一字节前消费data。坏包滑动重同步。 */
static inline unsigned jrl_feed(jrl_parser_t *s,uint8_t b) {
    if(s->used==JRL_MAX_FRAME) { memmove(s->data,s->data+1,--s->used); }
    s->data[s->used++]=b;
    for(;;) {
        if(s->used<4) return 0;
        if(memcmp(s->data,"JRL2",4)) { memmove(s->data,s->data+1,--s->used);continue; }
        if(s->used<8) return 0;
        unsigned n=JRL_HEADER+jrl_u16(s->data+6)+4;
        if(s->data[4]!=JRL_VERSION || n>JRL_MAX_FRAME) { memmove(s->data,s->data+1,--s->used);continue; }
        if(s->used<n) return 0;
        if(jrl_u32(s->data+n-4)!=jrl_crc(s->data,n-4)) { memmove(s->data,s->data+1,--s->used);continue; }
        s->used=0;return n;
    }
}
#endif
