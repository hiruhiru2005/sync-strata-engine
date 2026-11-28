// include/strata/core/ql_memmark.hpp - QuantLab (11/28, engine 3): the RAM of a request in the log (no switch; reads
// only).  ql_mem_mark("stage") writes one line while marks are on (a long prompt: ql_mem_marks_begin(true)) and keeps the
// request's smallest available RAM; ql_mem_note() takes other samplers' readings (the RAM watcher's); ql_mem_request_end()
// writes the request's lowest and starts the next request's count.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace strata::core {

struct QlMemReading {
    uint64_t priv = 0, ws = 0, avail = 0, commit_free = 0;
    bool ok = false;
};

inline QlMemReading ql_mem_read() {
    QlMemReading r;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*) &pmc, sizeof pmc)) {
        r.priv = pmc.PrivateUsage;
        r.ws = pmc.WorkingSetSize;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        r.avail = ms.ullAvailPhys;
        r.commit_free = ms.ullAvailPageFile;
        r.ok = true;
    }
#else
    auto kb = [](const char* path, const char* key) -> uint64_t {
        uint64_t v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v << 10;
    };
    r.priv = r.ws = kb("/proc/self/status", "VmRSS:");
    r.avail = kb("/proc/meminfo", "MemAvailable:");
    const uint64_t lim = kb("/proc/meminfo", "CommitLimit:"), used = kb("/proc/meminfo", "Committed_AS:");
    r.commit_free = lim > used ? lim - used : 0;
    r.ok = r.avail > 0;
#endif
    return r;
}

struct QlMemState {
    std::atomic<uint64_t> min_avail{std::numeric_limits<uint64_t>::max()};
    std::atomic<uint64_t> min_commit{std::numeric_limits<uint64_t>::max()};
    std::atomic<bool> marks{false};
    std::atomic<int> n{0};
};
inline QlMemState& ql_mem_state() { static QlMemState s; return s; }

inline void ql_mem_note(uint64_t avail, uint64_t commit_free) {
    QlMemState& s = ql_mem_state();
    uint64_t cur = s.min_avail.load(std::memory_order_relaxed);
    while (avail > 0 && avail < cur && !s.min_avail.compare_exchange_weak(cur, avail, std::memory_order_relaxed)) {}
    cur = s.min_commit.load(std::memory_order_relaxed);
    while (commit_free > 0 && commit_free < cur && !s.min_commit.compare_exchange_weak(cur, commit_free, std::memory_order_relaxed)) {}
}

/// a request's marks on (a long prompt) or off; the request's lowest is counted either way
inline void ql_mem_marks_begin(bool on) {
    ql_mem_state().marks.store(on, std::memory_order_relaxed);
    ql_mem_state().n.store(0, std::memory_order_relaxed);
}
inline bool ql_mem_marks_on() { return ql_mem_state().marks.load(std::memory_order_relaxed); }

inline void ql_mem_mark(const char* stage) {
    const QlMemReading r = ql_mem_read();
    if (!r.ok) return;
    ql_mem_note(r.avail, r.commit_free);
    QlMemState& s = ql_mem_state();
    if (!s.marks.load(std::memory_order_relaxed) || s.n.fetch_add(1, std::memory_order_relaxed) >= 64) return;
    constexpr double G = 1073741824.0;
    std::fprintf(stderr, "strata mem: %s: private %.2f GiB, working set %.2f GiB, available %.2f GiB, free commit %.2f GiB\n",
                 stage, (double) r.priv / G, (double) r.ws / G, (double) r.avail / G, (double) r.commit_free / G);
}

/// the request's lowest (one line), then the next request's count from now
inline void ql_mem_request_end() {
    const QlMemReading r = ql_mem_read();
    if (r.ok) ql_mem_note(r.avail, r.commit_free);
    QlMemState& s = ql_mem_state();
    const uint64_t a = s.min_avail.exchange(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
    const uint64_t c = s.min_commit.exchange(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
    s.marks.store(false, std::memory_order_relaxed);
    if (a == std::numeric_limits<uint64_t>::max()) return;
    constexpr double G = 1073741824.0;
    std::fprintf(stderr, "strata serve: RAM: lowest available %.2f GiB during this request (free commit %.2f GiB)\n",
                 (double) a / G, c == std::numeric_limits<uint64_t>::max() ? -1.0 : (double) c / G);
}

}  // namespace strata::core
