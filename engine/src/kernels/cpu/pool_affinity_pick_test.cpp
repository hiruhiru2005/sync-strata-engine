// pool_affinity_pick_test.cpp - QuantLab (12/08): the pure parts of the hybrid pool layouts and of --pool-affinity measure's choice
// (pool_affinity_pick.hpp) on made-up CPUs: no hybrid CPU is needed, and nothing is timed or pinned.
//   1. hybrid_worker_order: a 13700K-like CPU (8 P with SMT + 8 E, the host on the first P-core) and a 13900K-like one (8 P + 16 E):
//      PCores / Auto / PHalfE orders
//   2. phalf_e_workers: the counts (13700K 11, 13900K 15, 14400F 7, 6 P + 0 E 5, 1 P + 2 E 1)
//   3. pick_pool_affinity: upstream's two-way rule (p-cores unless all is more than 10% faster) and the three-way cases
//   4. pool_affinity_name
// Exit 0 when every check holds, 1 otherwise.
#include "strata/kernels/cpu/pool_affinity_pick.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace cpu = strata::kernels::cpu;

static int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); ++g_fail; } } while (0)

static std::vector<int> range(int a, int b, int step = 1) {   // [a, b) by step
    std::vector<int> v;
    for (int i = a; i < b; i += step) v.push_back(i);
    return v;
}

static std::vector<cpu::AffinityTiming> timings(std::initializer_list<cpu::AffinityTiming> l) { return std::vector<cpu::AffinityTiming>(l); }

int main() {
    // 1. a 13700K-like CPU: P-cores at logical 0..15 (pairs 0/1, 2/3, ...), E-cores 16..23; the host took P-core 0 (logical 0, sibling 1)
    const std::vector<int> pp = range(2, 16, 2), ps = range(3, 16, 2), ee = range(16, 24);
    {
        const std::vector<int> pc = cpu::hybrid_worker_order(pp, ps, ee, cpu::PoolAffinity::PCores);
        std::vector<int> want = pp;
        want.insert(want.end(), ps.begin(), ps.end());
        CHECK(pc == want);   // P primaries, then their siblings, no E-core
        const std::vector<int> au = cpu::hybrid_worker_order(pp, ps, ee, cpu::PoolAffinity::Auto);
        want.insert(want.end(), ee.begin(), ee.end());
        CHECK(au == want);   // and the E-cores after them
        const std::vector<int> he = cpu::hybrid_worker_order(pp, ps, ee, cpu::PoolAffinity::PHalfE);
        std::vector<int> want_he = pp;
        want_he.insert(want_he.end(), ee.begin(), ee.end());
        CHECK(he == want_he);   // P primaries, then the E-cores, no SMT sibling
        const int n = cpu::phalf_e_workers(8, 8);
        CHECK(n == 11);
        std::vector<int> first(he.begin(), he.begin() + n);
        std::vector<int> want_first = pp;
        want_first.insert(want_first.end(), ee.begin(), ee.begin() + 4);
        CHECK(first == want_first);   // the 7 P-cores but the host's and 4 of the 8 E-cores
        std::printf("1 13700K-like: p-cores %zu listed, p+half-e %d workers = 7 P + 4 E\n", pc.size(), n);
    }
    // a 13900K-like CPU: 8 P (SMT) + 16 E
    {
        const std::vector<int> e16 = range(16, 32);
        const std::vector<int> he = cpu::hybrid_worker_order(pp, ps, e16, cpu::PoolAffinity::PHalfE);
        const int n = cpu::phalf_e_workers(8, 16);
        CHECK(n == 15);
        CHECK((int) he.size() == 7 + 16);
        CHECK(std::vector<int>(he.begin(), he.begin() + n) ==
              [&] { std::vector<int> w = pp; w.insert(w.end(), e16.begin(), e16.begin() + 8); return w; }());
    }
    // 2. the counts
    CHECK(cpu::phalf_e_workers(6, 4) == 7);    // a 14400F: 5 P + 2 E
    CHECK(cpu::phalf_e_workers(6, 0) == 5);    // no E-core: the P-cores but the host's
    CHECK(cpu::phalf_e_workers(1, 2) == 1);    // never below one worker
    CHECK(cpu::phalf_e_workers(1, 0) == 1);
    CHECK(cpu::phalf_e_workers(8, 1) == 7);    // one E-core: half of it is none
    std::printf("2 counts: 14400F %d, 6P+0E %d, 1P+2E %d\n", cpu::phalf_e_workers(6, 4), cpu::phalf_e_workers(6, 0), cpu::phalf_e_workers(1, 2));
    // 3. the choice
    using A = cpu::PoolAffinity;
    // upstream's two-way rule: p-cores (7) unless all (15) is more than 10% faster
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 2.2}, {A::All, 15, 6.7}})) == 0);   // the 13700K reading in the note
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 3.0}, {A::All, 15, 2.8}})) == 0);   // all 7% faster: p-cores
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 3.0}, {A::All, 15, 2.6}})) == 1);   // all 13% faster: all
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 6.6}, {A::All, 15, 8.6}})) == 0);
    // three ways
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 3.0}, {A::PHalfE, 11, 2.8}, {A::All, 15, 2.7}})) == 1);   // p+half-e within 10% of all
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 3.0}, {A::PHalfE, 11, 2.2}, {A::All, 15, 2.7}})) == 1);   // p+half-e fastest
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 2.0}, {A::PHalfE, 11, 2.1}, {A::All, 15, 1.95}})) == 0);  // all three close: fewest
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 4.0}, {A::PHalfE, 11, 3.5}, {A::All, 15, 2.0}})) == 2);   // all clearly fastest
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 0.0}, {A::All, 15, 0.0}})) == -1);   // nothing timed
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 0.0}, {A::All, 15, 2.0}})) == 1);    // one timed
    CHECK(cpu::pick_pool_affinity(timings({{A::PCores, 7, 2.0}, {A::PHalfE, 7, 2.0}})) == 0);  // a tie in workers and time: the first
    std::printf("3 choice: two-way as upstream, three-way prefers fewer workers within 10%%\n");
    // 4. names
    CHECK(std::strcmp(cpu::pool_affinity_name(A::PHalfE), "p+half-e") == 0);
    CHECK(std::strcmp(cpu::pool_affinity_name(A::PCores), "p-cores") == 0);
    CHECK(std::strcmp(cpu::pool_affinity_name(A::All), "all") == 0);
    CHECK(std::strcmp(cpu::pool_affinity_name(A::Auto), "auto") == 0);
    std::printf(g_fail == 0 ? "pool_affinity_pick_test: ok\n" : "pool_affinity_pick_test: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
