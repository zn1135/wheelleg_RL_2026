#include "jump_switch.hpp"
#include <cassert>
#include <limits>
#include <iostream>

int main() {
    jrl::JumpSwitch state;
    jrl::Input walk{};
    walk[6]=2.f; walk[8]=1.5f;
    uint64_t time=1000000;
    auto tick=[&](unsigned flags,float force) {
        const bool active=state.update(flags,1,time,force);
        const auto x=state.input(walk);
        assert(x[6]==3.f && x[8]==0.22f*5.0f);
        assert(x[25+100+8]==0.22f*5.0f);
        time+=10000;
        return active;
    };
    assert(!tick(5,80)); // 选择Jump，触发摇杆组合未到位。
    assert(tick(7,80) && state.phase==jrl::JumpSwitch::Takeoff);
    for(int i=0;i<4;i++) tick(7,0);
    assert(state.phase==jrl::JumpSwitch::Flight);
    tick(7,35); // 等于阈值仍未落地。
    assert(state.phase==jrl::JumpSwitch::Flight);
    tick(7,35.01f); // 首个大于阈值的有效拍立即锁定落地。
    assert(state.phase==jrl::JumpSwitch::Landing);
    for(int i=0;i<7;i++) {
        assert(tick(7,i%2 ? 35.f : -10.f));
        assert(state.phase==jrl::JumpSwitch::Landing);
    }
    assert(!tick(7,0)); // 自首次落地起80ms到期，低支持力不延长缓冲。
    assert(state.phase==jrl::JumpSwitch::Armed);
    assert(!tick(7,80)); // 保持触发组合不会再次起跳。
    tick(5,80);
    assert(tick(7,80));
    tick(3,80); // 支持力失效，故障锁止。
    assert(state.phase==jrl::JumpSwitch::Fault);
    assert(!tick(7,80));
    tick(4,80); // 退出跳跃选择。
    assert(state.phase==jrl::JumpSwitch::Walk);
    tick(5,80);
    tick(7,80);
    for(int i=0;i<141;i++) tick(7,80);
    assert(state.phase==jrl::JumpSwitch::Fault); // 未起跳不能以超时冒充落地。
    // 锁定落地仍须保留反馈失效保护，包括缓冲结束的同一拍。
    auto landing_feedback_fault=[&](float force,unsigned flags,unsigned buffer_ticks) {
        tick(4,80);
        tick(5,80);
        tick(7,80);
        for(int i=0;i<4;i++) tick(7,0);
        assert(state.phase==jrl::JumpSwitch::Flight);
        tick(7,80);
        assert(state.phase==jrl::JumpSwitch::Landing);
        for(unsigned i=0;i<buffer_ticks;i++) tick(7,0);
        tick(flags,force);
        assert(state.phase==jrl::JumpSwitch::Fault);
    };
    landing_feedback_fault(80.f,3,0);
    landing_feedback_fault(std::numeric_limits<float>::quiet_NaN(),7,0);
    landing_feedback_fault(80.f,3,7);
    std::cout<<"jump switch transitions passed\n";
}
