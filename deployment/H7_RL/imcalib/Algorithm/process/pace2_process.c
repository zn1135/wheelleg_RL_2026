#include "pace2_process.h"
#include "machine_config.h"
#include <math.h>
#include <string.h>

uint8_t Pace2_Prepare_Begin(pace2_prepare_t *s, uint64_t now_us, const float q[4],
    const float dq[4], const float previous[4], const float ff[4], const float goal[4])
{
    memset(s,0,sizeof(*s));
    for(uint8_t i=0u;i<4u;i++) {
        if(!isfinite(q[i]) || !isfinite(dq[i]) || !isfinite(previous[i]) || !isfinite(ff[i]) ||
           !isfinite(goal[i]) || fabsf(previous[i])>MACHINE_DM_OUTPUT_LIMIT_NM) return 0u;
        s->start_target[i]=q[i]+(previous[i]-ff[i]+PACE2_PREP_KD*dq[i])/PACE2_PREP_KP;
        s->goal[i]=goal[i]; s->target[i]=s->start_target[i];
    }
    s->begin_us=now_us; s->started=1u;
    return 1u;
}

uint8_t Pace2_Prepare_Step(pace2_prepare_t *s, uint64_t now_us, const float q[4],
    const float dq[4], const float ff[4], const float errors[2], float torque[4])
{
    float u,w;
    uint64_t elapsed;
    memset(torque,0,4u*sizeof(float));
    if(!s->started || now_us<s->begin_us || !isfinite(errors[0]) || !isfinite(errors[1])) return 0u;
    elapsed=now_us-s->begin_us;
    s->elapsed_us=(uint32_t)(elapsed<0xffffffffu ? elapsed:0xffffffffu);
    u=fminf((float)elapsed/(float)PACE2_PREP_MOVE_US,1.0f);
    w=u*u*u*(10.0f-15.0f*u+6.0f*u*u);
    s->saturated=0u;
    for(uint8_t i=0u;i<4u;i++) {
        s->target[i]=s->start_target[i]+w*(s->goal[i]-s->start_target[i]);
        s->raw_nm[i]=PACE2_PREP_KP*(s->target[i]-q[i])-PACE2_PREP_KD*dq[i]+ff[i];
        if(!isfinite(s->raw_nm[i])) { memset(torque,0,4u*sizeof(float));return 0u; }
        if(fabsf(s->raw_nm[i])>MACHINE_DM_OUTPUT_LIMIT_NM) s->saturated|=(uint8_t)(1u<<i);
        torque[i]=fminf(fmaxf(s->raw_nm[i],-MACHINE_DM_OUTPUT_LIMIT_NM),MACHINE_DM_OUTPUT_LIMIT_NM);
    }
    if(s->saturated) { memset(torque,0,4u*sizeof(float));return 0u; }
    if(elapsed>=PACE2_PREP_MOVE_US && errors[0]<=PACE2_PREP_LENGTH_TOL_M) {
        if(!s->stable_since_us) s->stable_since_us=now_us;
        s->ready=(uint8_t)(now_us-s->stable_since_us>=PACE2_PREP_STABLE_US);
    } else { s->stable_since_us=0u;s->ready=0u; }
    return 1u;
}

void Pace2_Release(pace2_process_t *s)
{
    s->pd_active=0u; s->blocked=0u; s->saturated=0u; s->reason=PACE2_OK; s->finish_pending=0u;
    s->phase=s->next_segment>=PACE2_SEGMENTS ? PACE2_DONE : PACE2_PREP;
}
void Pace2_Abort(pace2_process_t *s, pace2_reason_t reason)
{ s->blocked=1u; s->phase=PACE2_BLOCKED; s->reason=(uint8_t)reason; s->finish_pending=0u; }

void Pace2_Commit(pace2_process_t *s)
{
    if(s->finish_pending && !s->blocked) {
        s->completed_mask|=(uint16_t)(1u<<s->segment); s->next_segment++;
        s->phase=s->next_segment>=PACE2_SEGMENTS ? PACE2_DONE:PACE2_WAIT;
        s->finish_pending=0u;
    }
}

uint8_t Pace2_Begin(pace2_process_t *s, uint64_t now_us, const float q[4],
                    const float dq[4], const float previous[4], const float extra[4])
{
    if(s->blocked || s->next_segment>=PACE2_SEGMENTS) return 0u;
    for(uint8_t i=0u;i<4u;i++) {
        if(!isfinite(q[i]) || !isfinite(dq[i]) || !isfinite(previous[i]) || !isfinite(extra[i]) ||
           fabsf(previous[i])>MACHINE_DM_OUTPUT_LIMIT_NM) { Pace2_Abort(s,PACE2_INPUT); return 0u; }
        /* 纯P20/D1首拍延续先前实际请求；无积分、目标速度项或动态前馈。 */
        s->center[i]=q[i]+(previous[i]-extra[i]+PACE2_KD*dq[i])/PACE2_KP;
    }
    s->segment=s->next_segment; s->begin_us=now_us; s->elapsed_us=0u;
    s->trial++; s->pd_active=1u; s->phase=PACE2_PREHOLD; s->reason=PACE2_OK;
    return 1u;
}

void Pace2_Target(uint8_t segment, uint32_t elapsed_us, const float center[4],
                  const int8_t sign[6], float target[4])
{
    float x=(float)elapsed_us*1.0e-6f-5.0f;
    float e,w,amplitude,f0,f1,offset;
    const uint8_t reverse=(uint8_t)(segment>=4u),axis=(uint8_t)(segment%4u);
    memcpy(target,center,4u*sizeof(float));
    x=fminf(fmaxf(x,0.0f),20.0f);
    e=fminf(fmaxf(fminf(x,20.0f-x)/2.0f,0.0f),1.0f);
    w=e*e*e*(10.0f-15.0f*e+6.0f*e*e);
    /* 高频补采：0..3 fit正扫，4..7独立validation反扫；不自动升幅。 */
    amplitude=PACE2_AMPLITUDE_RAD;
    f0=reverse ? 5.0f:1.5f; f1=reverse ? 1.5f:5.0f;
    offset=amplitude*w*sinf(6.283185307179586f*(f0*x+(f1-f0)*x*x/40.0f));
    /* 扫频正方向与训练模型一致，记录/PD仍全部使用固件连续坐标。 */
    target[axis]+=(float)sign[axis]*offset;
}

uint8_t Pace2_Step(pace2_process_t *s, uint64_t now_us, const float q[4],
                   const float dq[4], const int8_t sign[6], const float extra[4], float torque[4])
{
    memset(torque,0,4u*sizeof(float));
    if(!s->pd_active || s->blocked) return 0u;
    if(now_us<s->begin_us) { Pace2_Abort(s,PACE2_INPUT); return 0u; }
    if(s->phase!=PACE2_WAIT && s->phase!=PACE2_DONE) {
        uint64_t elapsed=now_us-s->begin_us;
        s->elapsed_us=(uint32_t)(elapsed<PACE2_SEGMENT_US ? elapsed:PACE2_SEGMENT_US);
        if(elapsed>=PACE2_SEGMENT_US) {
            s->finish_pending=1u;
        } else s->phase=elapsed<5000000u ? PACE2_PREHOLD:(elapsed<25000000u ? PACE2_SWEEP:PACE2_POSTHOLD);
    }
    Pace2_Target(s->segment,s->elapsed_us,s->center,sign,s->target);
    s->saturated=0u;
    for(uint8_t i=0u;i<4u;i++) {
        float combined;
        s->raw_nm[i]=PACE2_KP*(s->target[i]-q[i])-PACE2_KD*dq[i];
        combined=s->raw_nm[i]+extra[i];
        if(!isfinite(s->raw_nm[i]) || !isfinite(extra[i]) || !isfinite(combined)) { Pace2_Abort(s,PACE2_INPUT); return 0u; }
        if(fabsf(combined)>MACHINE_DM_OUTPUT_LIMIT_NM) s->saturated|=(uint8_t)(1u<<i);
        torque[i]=fminf(fmaxf(combined,-MACHINE_DM_OUTPUT_LIMIT_NM),MACHINE_DM_OUTPUT_LIMIT_NM);
    }
    if(s->saturated) { Pace2_Abort(s,PACE2_SATURATED); memset(torque,0,4u*sizeof(float)); return 0u; }
    return 1u;
}
