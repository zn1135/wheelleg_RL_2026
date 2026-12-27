#include "jetson_direct_state.hpp"
#include <cassert>
#include <limits>
#include <iostream>

extern "C" int reconstruct(const float* rows, float* result, int count) {
    for (int i=0; i<count; i++) {
        const auto p=rows+i*20;
        sm_direct::Input data={{p[0],p[1],p[2]},{p[3],p[4],p[5],p[6]},{p[7],p[8],p[9],p[10]},
                            {p[11],p[12],p[13],p[14],p[15],p[16]},p[17],p[18],p[19]};
        sm_direct::Observation x{};
        if (!sm_direct::make_observation(data,x)) return i+1;
        for(int j=0; j<25; j++) result[i*25+j]=x[j];
    }
    return 0;
}

int main() {
    using namespace sm_direct;
    ShadowMemory shadow;
    Input invalid{};
    Observation obs{};
    assert(!make_observation(invalid,obs));
    Memory initial{}, next{};
    next[132]=1;
    next[125]=.3f;
    Actions a{};
    assert(!shadow.begin(1,1,true));
    shadow.start(7);
    assert(shadow.input()==initial && shadow.begin(7,100,true) && shadow.finish(7,100,true,a,next));
    assert(shadow.input()==next);
    assert(!shadow.finish(7,100,true,a,next) && shadow.input()==initial);
    shadow.start(8);
    assert(shadow.begin(8,1,true) && !shadow.finish(8,2,true,a,next));
    shadow.start(8);
    assert(shadow.begin(8,1,true) && !shadow.finish(8,1,false,a,next));
    shadow.start(8);
    assert(!shadow.begin(8,1,false));
    shadow.start(9);
    assert(shadow.begin(9,1,true) && shadow.finish(9,1,true,a,next));
    assert(!shadow.begin(9,3,true) && shadow.input()==initial);
    shadow.start(10);
    assert(shadow.begin(10,1,true) && !shadow.begin(10,2,true));
    assert(!shadow.finish(10,1,true,a,next) && shadow.input()==initial);
    shadow.start(10);
    assert(shadow.begin(10,1,true));
    shadow.start(11);
    assert(!shadow.finish(10,1,true,a,next) && shadow.input()==initial);
    shadow.start(10);
    assert(!shadow.begin(9,3,true));
    shadow.start(11);
    a[3]=std::numeric_limits<float>::quiet_NaN();
    assert(shadow.begin(11,2,true) && !shadow.finish(11,2,true,a,next));
    a[3]=7.f;
    shadow.start(12);
    assert(shadow.begin(12,1,true) && !shadow.finish(12,1,true,a,next));
    shadow.start(13);
    a[3]=0.f; next[3]=std::numeric_limits<float>::infinity();
    assert(shadow.begin(13,1,true) && !shadow.finish(13,1,true,a,next));
    assert(shadow.input()==initial);
    shadow.start(14);
    next.fill(0);
    assert(shadow.begin(14,1,true) && !shadow.finish(14,1,true,a,next));
    shadow.start(15);
    next[132]=1.f;
    a[2]=16.f;
    assert(shadow.begin(15,1,true) && !shadow.finish(15,1,true,a,next));
    assert(shadow.input()==initial);
    std::cout<<"SHADOW_STATE_PASS\n";
}
