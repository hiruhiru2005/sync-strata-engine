// include/strata/kernels/cpu/pool_affinity_pick.hpp - QuantLab (12/08): the pure parts of the hybrid-CPU pool layouts and of
// --pool-affinity measure's choice, apart from the OS's topology so a test can give them a made-up hybrid CPU.
//
//   hybrid_worker_order   the order of a hybrid CPU's worker cores for each layout (pool.cpp detect_cpu_topology, Windows and
//                         Linux alike): All - the P-cores, then the E-cores, one logical processor per physical core;
//                         Auto / PCores - the P-cores' first logical processors, then their SMT siblings, then (Auto only) the
//                         E-cores; PHalfE - the P-cores' first logical processors, then the E-cores (no SMT sibling: the count
//                         below takes the P-cores and half of the E-cores)
//   phalf_e_workers       PHalfE's default worker count: every P-core but the host's and half of the E-cores (rounded down)
//   pick_pool_affinity    the layout measure takes: the fastest one, except that a layout with fewer workers within `margin` of
//                         it is taken instead (fewer threads wait on fewer cores when two are close; upstream's two-way rule
//                         "p-cores unless all is more than 10% faster" is the case of two)
#pragma once

#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <vector>

namespace strata::kernels::cpu {

inline int phalf_e_workers(int p_cores, int e_cores) { return (std::max)(1, p_cores - 1 + (std::max)(0, e_cores) / 2); }

/// The worker cores of a hybrid CPU under `affinity`, from its P-cores' first logical processors (the host's already taken out),
/// their SMT siblings and its E-cores' logical processors (each list in the order the CPU gives).  All is not handled here (its
/// order is one processor per physical core, P-cores first: detect_cpu_topology).
inline std::vector<int> hybrid_worker_order(const std::vector<int>& p_primaries, const std::vector<int>& p_siblings,
                                            const std::vector<int>& e_cores, PoolAffinity affinity) {
    std::vector<int> out(p_primaries);
    if (affinity != PoolAffinity::PHalfE) out.insert(out.end(), p_siblings.begin(), p_siblings.end());
    if (affinity != PoolAffinity::PCores) out.insert(out.end(), e_cores.begin(), e_cores.end());
    return out;
}

struct AffinityTiming {
    PoolAffinity layout = PoolAffinity::All;
    int workers = 0;    ///< the pool's worker count under this layout
    double ms = 0.0;    ///< the median time of one timed round (<= 0: not timed)
};

/// Index of the layout --pool-affinity measure takes, -1 when none was timed.  Ties in the worker count go to the earlier entry.
inline int pick_pool_affinity(const std::vector<AffinityTiming>& t, double margin = 1.10) {
    int best = -1;
    for (int i = 0; i < (int) t.size(); ++i)
        if (t[(size_t) i].ms > 0.0 && (best < 0 || t[(size_t) i].ms < t[(size_t) best].ms)) best = i;
    if (best < 0) return -1;
    int pick = best;
    for (int i = 0; i < (int) t.size(); ++i) {
        const AffinityTiming& c = t[(size_t) i];
        if (c.ms <= 0.0 || c.ms > t[(size_t) best].ms * margin) continue;
        const AffinityTiming& p = t[(size_t) pick];
        if (c.workers < p.workers || (c.workers == p.workers && i < pick)) pick = i;
    }
    return pick;
}

inline const char* pool_affinity_name(PoolAffinity a) {
    switch (a) {
        case PoolAffinity::Auto: return "auto";
        case PoolAffinity::PCores: return "p-cores";
        case PoolAffinity::PHalfE: return "p+half-e";
        case PoolAffinity::All: break;
    }
    return "all";
}

}  // namespace strata::kernels::cpu
