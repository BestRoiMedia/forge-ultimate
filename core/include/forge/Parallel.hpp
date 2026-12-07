#pragma once
// Small parallel-for for Forge's CPU mesh tools (GCD on macOS, std::thread elsewhere).
// Work is split into contiguous chunks so callers can write results by index and stay deterministic.
// FORGE_THREADS=1 forces serial execution (for debugging and timing comparisons).
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace forge {

inline unsigned parallelThreadCount() {
    if (const char* env = std::getenv("FORGE_THREADS")) {
        const int n = std::atoi(env);
        if (n >= 1) return unsigned(n);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return 1u;
    // Leave responsiveness headroom (at least 2-4 cores) and cap default concurrency so parallel scratch stays gentle.
    if (hw > 12) return std::min(10u, hw - 4);
    if (hw > 4) return hw - 2;
    return hw;
}

// Calls fn(begin, end) over [0, n) in chunks of at least `minChunk` items.
template <class Fn>
void parallelForRange(size_t n, Fn&& fn, size_t minChunk = 256) {
    if (n == 0) return;
    const unsigned threads = parallelThreadCount();
    if (threads <= 1 || n <= minChunk) {
        fn(size_t(0), n);
        return;
    }
    const size_t chunks = std::min<size_t>(size_t(threads) * 4, (n + minChunk - 1) / minChunk);
    const size_t step = (n + chunks - 1) / chunks;
#if defined(__APPLE__)
    struct Ctx {
        Fn* fn;
        size_t n, step;
    } ctx{&fn, n, step};
    dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, [](void* p, size_t c) {
        auto* k = static_cast<Ctx*>(p);
        const size_t b = c * k->step;
        if (b >= k->n) return;
        (*k->fn)(b, std::min(k->n, b + k->step));
    });
#else
    std::vector<std::thread> pool;
    for (size_t c = 0; c < chunks; ++c) {
        const size_t b = c * step;
        if (b >= n) break;
        pool.emplace_back([&fn, b, e = std::min(n, b + step)] { fn(b, e); });
    }
    for (auto& t : pool) t.join();
#endif
}

// Calls fn(i) for every i in [0, n).
template <class Fn>
void parallelFor(size_t n, Fn&& fn, size_t minChunk = 256) {
    parallelForRange(
        n, [&fn](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) fn(i);
        },
        minChunk);
}

} // namespace forge
