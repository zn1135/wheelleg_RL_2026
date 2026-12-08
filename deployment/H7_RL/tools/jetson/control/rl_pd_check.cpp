#include "rl_torque.h"

#include <algorithm>
#include <cmath>
#include <iostream>

int main()
{
    uint64_t timestamp;
    unsigned compared = 0, failures = 0;
    float max_error = 0;
    while (std::cin >> timestamp)
    {
        rl_motor_state_t motor{};
        motor.valid = 1;
        float action[RL_ACTION_SIZE], target[RL_ACTION_SIZE], expected[RL_ACTION_SIZE];
        auto read = [](auto &values) {
            for (float &value : values)
            {
                if (!(std::cin >> value) || !std::isfinite(value)) { return false; }
            }
            return true;
        };
        if (!read(motor.pos) || !read(motor.vel) || !read(action) ||
            !read(target) || !read(expected)) { return 2; }
        rl_torque_state_t pd{};
        torque_output_t output{};
        if (!RL_Torque_Compute(&motor, &machine->rl, action, &pd, &output)) { return 2; }
        float error = 0;
        for (unsigned i = 0; i < RL_ACTION_SIZE; ++i)
        {
            const float applied = i < DM_MOTOR_NUM ? output.dm[i] : output.dji[i - DM_MOTOR_NUM];
            error = std::max({error, std::abs(pd.target[i] - target[i]), std::abs(applied - expected[i])});
        }
        ++compared;
        if (error != 0 && failures++ == 0)
        {
            std::cerr << "first mismatch at H7 us " << timestamp << ", error=" << error << '\n';
        }
        max_error = std::max(max_error, error);
    }
    std::cout << "compared=" << compared << " mismatches=" << failures
              << " max_error=" << max_error << '\n';
    return compared && std::cin.eof() && !failures ? 0 : 1;
}
