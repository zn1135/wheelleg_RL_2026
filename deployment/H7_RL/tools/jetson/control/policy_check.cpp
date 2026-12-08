#include "tensorrt_policy.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

int main(int argc, char **argv)
{
    if (argc != 3) { std::cerr << "usage: jetson_policy_check <engine> <onnx-sha> < vectors.txt\n"; return 2; }
    try
    {
        TensorRtPolicy network(argv[1], argv[2]);
        unsigned count = 0, errors = 0;
        float worst = 0;
        uint64_t timestamp;
        while (std::cin >> timestamp)
        {
            JetsonRlControl::PolicyInput input;
            float expected[RL_ACTION_SIZE];
            auto read = [](auto &values) {
                for (float &value : values)
                {
                    if (!(std::cin >> value) || !std::isfinite(value)) { return false; }
                }
                return true;
            };
            if (!read(input.observation) || !read(input.history) || !read(expected)) { return 2; }
            const auto actual = network.run(input);
            for (unsigned i = 0; i < RL_ACTION_SIZE; ++i)
            {
                const float error = std::abs(actual[i] - expected[i]);
                worst = std::max(worst, error);
                errors += error > 0.0001f + 0.0001f * std::abs(expected[i]);
            }
            ++count;
        }
        std::cout << "vectors=" << count << " failed_components=" << errors
                  << " max_action_error=" << worst << '\n';
        return count && !errors && std::cin.eof() ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
