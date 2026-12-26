#pragma once
#include <chrono>
#include <cstdio>
#include <vector>

bool timing_active = false;

namespace timing {
using Clock = std::chrono::steady_clock;
using Duration = Clock::duration;
struct Cost {
    const char *device = nullptr;
    unsigned steps = 0;
    Duration prep{}, compute{}, wait{};
};
static std::vector<Cost> costs;
static Duration waited{};

// The scheduler and replay fence run on the same host thread.
struct Wait {
    Clock::time_point start = Clock::now();
    ~Wait() { waited += Clock::now() - start; }
};

struct Split {
    Cost *cost = nullptr;
    Clock::time_point start{}, ready{};
    explicit Split(int index) {
        if (!timing_active) return;
        if (index >= int(costs.size())) costs.resize(index + 1);
        cost = &costs[index];
        waited = {};
        start = ready = Clock::now();
    }
    void loaded(ggml_backend_t backend) {
        if (!cost) return;
        if (!cost->device) cost->device = ggml_backend_name(backend);
        ready = Clock::now();
    }
    ~Split() {
        if (!cost) return;
        auto end = Clock::now();
        ++cost->steps;
        cost->prep += ready - start;
        cost->compute += (end - ready) - waited;
        cost->wait += waited;
    }
};
}

void reset_costs() { timing::costs.clear(); }

extern "C" __declspec(dllexport) void report_costs() {
    for (size_t i = 0; i < timing::costs.size(); ++i) {
        const auto &c = timing::costs[i];
        if (!c.steps || !c.device) continue;
        auto avg = [&](timing::Duration d) {
            return std::chrono::duration<double, std::micro>(d).count() / c.steps;
        };
        std::fprintf(stderr, "[cost] %2d %s %u %.2f %.2f %.2f\n",
                     int(i), c.device, c.steps, avg(c.prep), avg(c.compute), avg(c.wait));
    }
    timing::costs.clear();
}
