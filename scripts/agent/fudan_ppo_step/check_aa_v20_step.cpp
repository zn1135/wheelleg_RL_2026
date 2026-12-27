// Offline v55 route exercise. No motor, serial port, camera or TensorRT access.
#include "aa_v20_step.hpp"
#include <cassert>
#include <limits>
#include <iostream>
using namespace direct::control;
namespace e = direct::control::exp02;

struct Legacy {
    unsigned calls = 0;
    e::Action operator()(const PolicyInput&) { ++calls; return {}; }
};

struct Vision {
    e::State state{};
    e::Obs obs{};
    e::Depth depth{};
    unsigned calls = 0;
    bool inject_nan = false;
    e::Result run(const e::Obs& o, const e::Depth& d, const e::State& h) {
        ++calls;
        state=h; obs=o; depth=d;
        e::Result result{};
        result.action.fill(inject_nan ? std::numeric_limits<float>::quiet_NaN() : 0.25f);
        result.state.fill(h[0]+1.f);
        result.state.back()=1.f;
        return result;
    }
};

int main() {
    Legacy legacy;
    Vision vision;
    AaV20Step<Legacy,Vision> policy(legacy,vision,50000000);
    PolicyInput in{};
    in.profile = PolicyProfile::Step;
    in.step_prepare_ns = 1000000;
    in.requested_ns = 20000000;
    in.observation.fill(121.f);
    e::Packet frame{};
    auto publish = [&](float value) {
        ++frame.number;
        frame.capture_ns = in.requested_ns-2000000;
        frame.arrival_ns = in.requested_ns-1000000;
        frame.depth.fill(value);
    };
    auto tick = [&](AaCommand cmd, bool fail=false) {
        ++in.sequence;
        const auto n=vision.calls;
        bool threw=false;
        try {
            policy.infer(in,cmd,[&]{return frame;},[&]{return in.requested_ns+100000;});
        } catch (const std::runtime_error&) { threw=true; }
        assert(threw==fail);
        if (!fail && in.profile==PolicyProfile::Step) assert(vision.calls==n+1);
        in.requested_ns+=10000000;
    };
    const AaCommand forward{true,false,1.f,0.f}, stop{true,true,0.f,0.f};
    auto reenter = [&] {
        in.profile=PolicyProfile::Walk;
        tick(forward);
        in.profile=PolicyProfile::Step;
        in.step_prepare_ns=in.requested_ns-5000000;
        publish(.5f);
        tick(forward);
        assert(vision.state==e::State{} && vision.obs[19]==0 && vision.depth[0]==.5f);
    };
    publish(.25f);
    tick(forward);
    assert(vision.obs[0]==100 && vision.obs[19]==0 && vision.state==e::State{});
    tick({true,false,0,0}); // 等待双零不等于有效停车
    assert(vision.depth[0]==.25f && vision.state[0]==1);
    tick(stop);
    assert(vision.depth==e::Depth{} && vision.obs[19]==.25f && vision.state[0]==2);
    publish(.75f);
    tick({true,true,9e-5f,-9e-5f});
    assert(vision.depth==e::Depth{} && vision.state[127]==3 && vision.state[227]==3);
    tick({true,true,0,-1e-4f});
    assert(vision.depth==frame.depth && vision.depth[0]==.75f && vision.state[0]==4);
    tick({true,true,1e-4f,0});
    assert(vision.depth==frame.depth && vision.state[0]==5);
    auto n=vision.calls;
    tick({false,true,0,0},true);
    publish(.25f);
    tick(forward,true);
    assert(vision.calls==n);
    reenter();
    n=vision.calls;
    in.requested_ns+=50000000;
    tick(stop,true);
    assert(vision.calls==n);
    reenter();
    ++in.sequence;
    tick(stop,true);
    reenter();
    vision.inject_nan=true;
    tick(stop,true);
    vision.inject_nan=false;
    tick(forward,true);
    reenter();
    in.profile=PolicyProfile::Down;
    n=vision.calls;
    tick(forward);
    assert(vision.calls==n && legacy.calls==5);
    std::cout<<"PASS v55 header fixture: mask/hold/resume/reset/timeout/sequence/nonfinite/legacy\n";
}
