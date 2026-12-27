#include "aa_v20_step.hpp"
#include <iostream>
using namespace direct::control;
namespace e = direct::control::exp02;
template<class Array> void recv(Array& a) {
    std::cin.read(reinterpret_cast<char*>(a.data()), sizeof(a));
    if(!std::cin) throw std::runtime_error("EOF");
}
template<class Array> void send(const Array& a) {
    std::cout.write(reinterpret_cast<const char*>(a.data()), sizeof(a));
}
struct Legacy { e::Action operator()(const PolicyInput&) { throw std::logic_error("unexpected profile"); } };
struct Ort {
    e::Result run(const e::Obs& obs, const e::Depth& depth, const e::State& h) {
        send(obs); send(depth); send(h); std::cout.flush();
        e::Result out;
        recv(out.action); recv(out.state);
        return out;
    }
};
int main() {
    Legacy old;
    Ort ort;
    AaV20Step<Legacy,Ort> route(old,ort,50000000);
    PolicyInput input{};
    input.profile=PolicyProfile::Step;
    input.step_prepare_ns=1000000;
    e::Packet frame{};
    for (int i=0;i<256;++i) {
        input.sequence=i+1;
        input.requested_ns=20000000LL+i*10000000LL;
        recv(input.observation);
        std::array<float,2> cmd;
        recv(cmd);
        if(i%3==0) {
            ++frame.number;
            frame.capture_ns=input.requested_ns-2000000;
            frame.arrival_ns=input.requested_ns-1000000;
            recv(frame.depth);
        }
        auto action=route.infer(input,{true,true,cmd[0],cmd[1]},[&]{return frame;},
                         [&]{return input.requested_ns+100000;});
        send(action);
        std::cout.flush();
    }
}
