// src/kernels/qsa_slots_parity.cpp - STRATA_QSA_SLOTS: a batch window's block scores, top-k and attention as one
// launch over rows of different slots (qsa_block_scores_slots, qsa_block_topk over the rows, qsa_decode_attn_slots)
// against one call per row, as verify.cpp makes them without the switch.  Every slot has its own indexer keys, page
// table and K/V pools (fp16, int8, q4_0 and int8-K/q4_0-V) and its own context length; scores, selected ids and the
// attention output must be bitwise identical.  Synthetic data, no model.  Run it once more with
// STRATA_ATTN_LANECELL=1 for the lane-cell kernels.  Where a launcher declines by design (STRATA_SCORES_MULTI=0, the
// pre-sm_75 attention, the gfx906 query swizzle) the engine keeps its per-row calls and the test skips (77).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"   // QuantLab (11/26, C5): the chunked copies' prompt attention
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
// a finite fp16 of magnitude 2^-5 .. 2^2
uint16_t rnd_half(std::mt19937& r) {
    const uint32_t x = r();
    return (uint16_t) (((x & 1u) << 15) | ((10u + (x >> 1) % 7u) << 10) | ((x >> 4) & 0x3ffu));
}

constexpr int64_t kMaxCells = 32768;

struct Slot {
    float *pooled = nullptr, *dead = nullptr;
    int32_t* page_table = nullptr;
    void* bufs[6] = {};
    k::QsaAttnPools pools;
    // QuantLab (11/26, C5) `qsa_slots_parity chunks`: the same pools as one block per chunk (kv_chunks.hpp), scattered
    k::QsaAttnPools cpools;
    std::vector<void*> blocks;
    unsigned long long* tab = nullptr;
    uint64_t rb[k::kKvChunkArrays] = {}, sub[k::kKvChunkArrays] = {}, block_bytes = 0;
    int shift = 0;
    int64_t n_chunks = 0;
};
bool g_chunks = false;          // `chunks`: every case also runs on the chunked copies, which must match bit for bit
int64_t g_chunk_cells = 256;    // STRATA_QL_KV_CHUNK_CELLS (small: many chunks inside one selection)
int64_t g_masked = 0;           // the selected cells of masked pages the gather check met (their rows must be zeros)
double g_att_em = 0, g_att_eu = 0;   // qsa_attend on those rows against the decode attention: masked / unmasked (max rel.)
int64_t g_att_rows = 0, g_att_unmasked_w = 0;   // ... and the masked cells' weights the unmasked run gave above 0

// the flat array of `a` (K, V, K scales, V scales as kv_chunks.hpp orders them)
const uint8_t* flat_of(const k::QsaAttnPools& p, int a) {
    if (a == k::kKvcK) return p.k_pool ? (const uint8_t*) p.k_pool : p.k_q ? (const uint8_t*) p.k_q : p.k_q4;
    if (a == k::kKvcV) return p.v_pool ? (const uint8_t*) p.v_pool : p.v_q ? (const uint8_t*) p.v_q : p.v_q4;
    return (const uint8_t*) (a == k::kKvcKs ? p.k_scale : p.v_scale);
}
// copies the slot's pools into blocks (allocated in a shuffled order with spacers, so no chunk follows the one before)
void chunkify(Slot& sl, int fmt, const k::QsaShapes& s, std::mt19937& r) {
    const uint64_t hd = (uint64_t) s.head_dim, q4b = (uint64_t) k::kv_q4_bytes_per_head((int) hd), scb = hd / k::KV_Q8_GROUP * 2;
    if (fmt == 0) { sl.rb[k::kKvcK] = sl.rb[k::kKvcV] = hd * 2; }
    else if (fmt == 1) { sl.rb[k::kKvcK] = sl.rb[k::kKvcV] = hd; sl.rb[k::kKvcKs] = sl.rb[k::kKvcVs] = scb; }
    else if (fmt == 3) { sl.rb[k::kKvcK] = hd; sl.rb[k::kKvcKs] = scb; sl.rb[k::kKvcV] = q4b; }
    else { sl.rb[k::kKvcK] = sl.rb[k::kKvcV] = q4b; }
    const uint64_t rpc = (uint64_t) g_chunk_cells * (uint64_t) s.n_head_kv;
    while (((uint64_t) 1 << sl.shift) < rpc) ++sl.shift;
    const uint64_t rows = (uint64_t) kMaxCells * (uint64_t) s.n_head_kv;
    sl.n_chunks = (int64_t) (rows >> sl.shift);
    for (int a = 0; a < k::kKvChunkArrays; ++a)
        if (sl.rb[a]) { sl.sub[a] = sl.block_bytes; sl.block_bytes += (rpc * sl.rb[a] + 255) / 256 * 256; }
    std::vector<int64_t> order((size_t) sl.n_chunks);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), r);
    sl.blocks.assign((size_t) sl.n_chunks, nullptr);
    std::vector<void*> spacers;
    std::vector<unsigned long long> tab((size_t) sl.n_chunks * k::kKvChunkArrays, 0);
    for (const int64_t c : order) {
        void* sp = nullptr;
        ck(cudaMalloc(&sp, 256 * (1 + r() % 7)));
        spacers.push_back(sp);
        uint8_t* b = nullptr;
        ck(cudaMalloc((void**) &b, (size_t) sl.block_bytes));
        sl.blocks[(size_t) c] = b;
        for (int a = 0; a < k::kKvChunkArrays; ++a) {
            if (!sl.rb[a]) continue;
            const uint64_t piece = rpc * sl.rb[a];
            ck(cudaMemcpy(b + sl.sub[a], flat_of(sl.pools, a) + (uint64_t) c * piece, (size_t) piece, cudaMemcpyDeviceToDevice));
            tab[(size_t) c * k::kKvChunkArrays + a] =
                (unsigned long long) (uintptr_t) (b + sl.sub[a]) - ((unsigned long long) c << sl.shift) * sl.rb[a];
        }
    }
    for (void* sp : spacers) ck(cudaFree(sp));
    sl.tab = up(tab);
    sl.cpools = k::QsaAttnPools{};
    sl.cpools.page_table = sl.page_table;
    sl.cpools.ctab = sl.tab;
    sl.cpools.cshift = sl.shift;
    // the flat fields point at chunk 0's arrays (the format is read from which are set; nothing reads through them)
    uint8_t* b0 = (uint8_t*) sl.blocks[0];
    if (fmt == 0) { sl.cpools.k_pool = (const uint16_t*) (b0 + sl.sub[0]); sl.cpools.v_pool = (const uint16_t*) (b0 + sl.sub[1]); }
    else if (fmt == 1 || fmt == 3) {
        sl.cpools.k_q = (const int8_t*) (b0 + sl.sub[k::kKvcK]);
        sl.cpools.k_scale = (const uint16_t*) (b0 + sl.sub[k::kKvcKs]);
        if (fmt == 1) {
            sl.cpools.v_q = (const int8_t*) (b0 + sl.sub[k::kKvcV]);
            sl.cpools.v_scale = (const uint16_t*) (b0 + sl.sub[k::kKvcVs]);
        } else {
            sl.cpools.v_q4 = b0 + sl.sub[k::kKvcV];
        }
    } else { sl.cpools.k_q4 = b0 + sl.sub[k::kKvcK]; sl.cpools.v_q4 = b0 + sl.sub[k::kKvcV]; }
}
// the chunked copy of array `a` back in the flat layout, against the flat array: equal bytes
bool chunks_equal(const Slot& sl, int a) {
    if (!sl.rb[a]) return true;
    const uint64_t piece = ((uint64_t) 1 << sl.shift) * sl.rb[a];
    std::vector<uint8_t> f = down(flat_of(sl.pools, a), (size_t) (piece * (uint64_t) sl.n_chunks)), c(piece);
    for (int64_t ch = 0; ch < sl.n_chunks; ++ch) {
        ck(cudaMemcpy(c.data(), (uint8_t*) sl.blocks[(size_t) ch] + sl.sub[a], (size_t) piece, cudaMemcpyDeviceToHost));
        if (std::memcmp(c.data(), f.data() + (size_t) ((uint64_t) ch * piece), (size_t) piece) != 0) return false;
    }
    return true;
}

Slot make_slot(int fmt, const k::QsaShapes& s, int64_t max_blocks, std::mt19937& r) {
    Slot sl;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> pooled((size_t) (max_blocks * s.idx_dim)), dead((size_t) s.idx_dim);
    for (auto& v : pooled) v = nd(r);
    for (auto& v : dead) v = nd(r);
    sl.pooled = up(pooled);
    sl.dead = up(dead);
    const int64_t pages = kMaxCells / s.page_size;
    std::vector<int32_t> pt((size_t) pages);
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), r);
    for (int i = 0; i < 3; ++i) pt[(size_t) (r() % pages)] = -1;   // a few non-resident pages (masked cells)
    sl.page_table = up(pt);
    sl.pools.page_table = sl.page_table;
    const size_t rows = (size_t) (pages * s.n_head_kv * s.page_size), hd = (size_t) s.head_dim;
    auto halves = [&](size_t n) { std::vector<uint16_t> h(n); for (auto& v : h) v = rnd_half(r); return h; };
    auto codes = [&](size_t n) { std::vector<int8_t> h(n); for (auto& v : h) v = (int8_t) (r() & 0xff); return h; };
    auto q4 = [&](size_t n_rows) {
        std::vector<uint8_t> h(n_rows * (size_t) k::kv_q4_bytes_per_head((int) hd));
        k::block_q4_0* b = reinterpret_cast<k::block_q4_0*>(h.data());
        for (size_t i = 0; i < h.size() / sizeof(k::block_q4_0); ++i) {
            b[i].d = rnd_half(r);
            for (auto& q : b[i].qs) q = (uint8_t) (r() & 0xff);
        }
        return h;
    };
    if (fmt == 0) {
        sl.pools.k_pool = (const uint16_t*) (sl.bufs[0] = up(halves(rows * hd)));
        sl.pools.v_pool = (const uint16_t*) (sl.bufs[1] = up(halves(rows * hd)));
    } else if (fmt == 1 || fmt == 3) {
        sl.pools.k_q = (const int8_t*) (sl.bufs[0] = up(codes(rows * hd)));
        sl.pools.k_scale = (const uint16_t*) (sl.bufs[1] = up(halves(rows * hd / k::KV_Q8_GROUP)));
        if (fmt == 1) {
            sl.pools.v_q = (const int8_t*) (sl.bufs[2] = up(codes(rows * hd)));
            sl.pools.v_scale = (const uint16_t*) (sl.bufs[3] = up(halves(rows * hd / k::KV_Q8_GROUP)));
        } else {
            sl.pools.v_q4 = (const uint8_t*) (sl.bufs[2] = up(q4(rows)));
        }
    } else {
        sl.pools.k_q4 = (const uint8_t*) (sl.bufs[0] = up(q4(rows)));
        sl.pools.v_q4 = (const uint8_t*) (sl.bufs[1] = up(q4(rows)));
    }
    return sl;
}

void free_slot(Slot& sl) {
    ck(cudaFree(sl.pooled)); ck(cudaFree(sl.dead)); ck(cudaFree(sl.page_table));
    for (void* b : sl.bufs) if (b) ck(cudaFree(b));
    for (void* b : sl.blocks) if (b) ck(cudaFree(b));
    if (sl.tab) ck(cudaFree(sl.tab));
}

enum Result { kPass, kFail, kSkip };

// one case: `m` rows of different slots, KV format `fmt`, contexts `ctx[i]`
Result check(int fmt, int m, const int64_t* ctx, uint32_t seed) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_blocks = kMaxCells / s.idx_block + 2;
    const int64_t NH = s.n_head, HD = s.head_dim, QI = s.idx_n_head * s.idx_dim;
    const int64_t sf = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<Slot> slots;
    for (int i = 0; i < m; ++i) slots.push_back(make_slot(fmt, s, max_blocks, r));
    std::vector<float> qidx((size_t) (m * QI)), qcur((size_t) (m * NH * HD));
    for (auto& v : qidx) v = nd(r);
    for (auto& v : qcur) v = nd(r);
    std::vector<int32_t> steps((size_t) (m * k::kStepCount));
    for (int i = 0; i < m; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx[i] - 1, s);
    float* d_qidx = up(qidx);
    float* d_qcur = up(qcur);
    int32_t* d_steps = up(steps);
    float *sc[2], *scratch[2], *attn[2];
    int32_t* sel[2];
    for (int v = 0; v < 2; ++v) {
        ck(cudaMalloc(&sc[v], (size_t) (m * max_blocks) * 4));
        ck(cudaMalloc(&sel[v], (size_t) (m * cap) * 4));
        ck(cudaMalloc(&scratch[v], (size_t) (m * sf) * 4));
        ck(cudaMalloc(&attn[v], (size_t) (m * NH * HD) * 4));
        ck(cudaMemset(sc[v], 0, (size_t) (m * max_blocks) * 4));
        ck(cudaMemset(sel[v], 0, (size_t) (m * cap) * 4));
        ck(cudaMemset(attn[v], 0, (size_t) (m * NH * HD) * 4));
    }
    // 0: one call per row (verify.cpp's batch-window loop)
    for (int t = 0; t < m; ++t) {
        k::qsa_block_scores(slots[t].pooled, slots[t].dead, d_qidx + t * QI, d_steps + t * k::kStepCount, 1,
                            max_blocks, s, sc[0] + t * max_blocks, nullptr);
        k::qsa_block_topk(sc[0] + t * max_blocks, d_steps + t * k::kStepCount, 1, max_blocks, cap, s, sel[0] + t * cap,
                          nullptr);
        k::qsa_decode_attn_batch(d_qcur + t * NH * HD, slots[t].pools, sel[0] + t * cap, d_steps + t * k::kStepCount,
                                 cap, s, scratch[0] + t * sf, attn[0] + t * NH * HD, 1, nullptr);
    }
    // 1: one launch per step over the rows
    const float* pooled[k::kQsaAttnMaxSlots];
    const float* dead[k::kQsaAttnMaxSlots];
    k::QsaAttnSlotPools px;
    for (int t = 0; t < m; ++t) { pooled[t] = slots[t].pooled; dead[t] = slots[t].dead; px.p[t] = slots[t].pools; }
    // a declined launch is no failure: the engine runs the per-row calls there (STRATA_SCORES_MULTI=0, the pre-sm_75
    // attention, the gfx906 query swizzle)
    Result res = kPass;
    if (!k::qsa_block_scores_slots(pooled, dead, d_qidx, d_steps, m, max_blocks, s, sc[1], nullptr)) {
        std::puts("SKIP: qsa_block_scores_slots declined (STRATA_SCORES_MULTI=0); the engine keeps the per-row calls");
        res = kSkip;
    } else {
        k::qsa_block_topk(sc[1], d_steps, m, max_blocks, cap, s, sel[1], nullptr);
        if (!k::qsa_decode_attn_slots(d_qcur, px, sel[1], d_steps, cap, s, scratch[1], attn[1], m, nullptr)) {
            std::puts("SKIP: qsa_decode_attn_slots declined (the pre-sm_75 or gfx906 query-swizzle attention); the "
                      "engine keeps the per-row calls");
            res = kSkip;
        }
    }
    ck(cudaDeviceSynchronize());
    bool ok = res == kPass;
    const auto s0 = down(sc[0], (size_t) (m * max_blocks)), s1 = down(sc[1], (size_t) (m * max_blocks));
    const auto i0 = down(sel[0], (size_t) (m * cap)), i1 = down(sel[1], (size_t) (m * cap));
    const auto a0 = down(attn[0], (size_t) (m * NH * HD)), a1 = down(attn[1], (size_t) (m * NH * HD));
    for (int t = 0; t < m && ok; ++t) {
        const int64_t nb = steps[(size_t) (t * k::kStepCount + k::kStepNBid)] + 1;
        const int64_t w = steps[(size_t) (t * k::kStepCount + k::kStepWidth)];
        const char* what = nullptr;
        if (std::memcmp(&s0[(size_t) (t * max_blocks)], &s1[(size_t) (t * max_blocks)], (size_t) nb * 4)) what = "scores";
        else if (std::memcmp(&i0[(size_t) (t * cap)], &i1[(size_t) (t * cap)], (size_t) w * 4)) what = "ids";
        else if (std::memcmp(&a0[(size_t) (t * NH * HD)], &a1[(size_t) (t * NH * HD)], (size_t) (NH * HD) * 4))
            what = "attention";
        if (what) {
            std::fprintf(stderr, "FAIL fmt=%d rows=%d row=%d ctx=%lld: %s differ\n", fmt, m, t, (long long) ctx[t], what);
            ok = false;
        }
    }
    double mag = 0;   // the attention output is not trivially zero
    for (float v : a0) mag += std::fabs(v);
    if (ok && !(mag > 0)) { std::fprintf(stderr, "FAIL fmt=%d rows=%d: attention output is zero\n", fmt, m); ok = false; }
    if (g_chunks && (ok || res == kSkip)) {
        bool cok = true;
        // QuantLab (11/26, C5): the chunked copies through every reader and writer, against the flat pools, bit for bit
        for (auto& sl : slots) chunkify(sl, fmt, s, r);
        const size_t na = (size_t) (m * NH * HD);
        float *ac = nullptr, *scr = nullptr;
        ck(cudaMalloc(&ac, na * 4));
        ck(cudaMalloc(&scr, (size_t) (m * sf) * 4));
        auto fail = [&](const char* what, int t) {
            std::fprintf(stderr, "FAIL chunks fmt=%d rows=%d row=%d ctx=%lld: %s\n", fmt, m, t, (long long) ctx[t], what);
            cok = false;
        };
        ck(cudaMemset(ac, 0, na * 4));
        for (int t = 0; t < m; ++t)   // the per-row decode attention
            k::qsa_decode_attn_batch(d_qcur + t * NH * HD, slots[t].cpools, sel[0] + t * cap, d_steps + t * k::kStepCount,
                                     cap, s, scr + t * sf, ac + t * NH * HD, 1, nullptr);
        ck(cudaDeviceSynchronize());
        if (std::memcmp(down(ac, na).data(), a0.data(), na * 4)) fail("decode attention (per row) differs", 0);
        k::QsaAttnSlotPools pc;   // the slots launch
        for (int t = 0; t < m; ++t) pc.p[t] = slots[t].cpools;
        ck(cudaMemset(ac, 0, na * 4));
        if (cok && res == kPass && k::qsa_decode_attn_slots(d_qcur, pc, sel[1], d_steps, cap, s, scr, ac, m, nullptr)) {
            ck(cudaDeviceSynchronize());
            if (std::memcmp(down(ac, na).data(), a1.data(), na * 4)) fail("decode attention (slots launch) differs", 0);
        }
        const size_t sh = (size_t) (cap * s.n_head_kv * HD);   // fp16 gather scratch, per side
        uint16_t *g[4] = {};
        for (auto& x : g) ck(cudaMalloc(&x, sh * 2));
        for (int t = 0; t < m && cok; ++t) {
            const int32_t* ids = sel[0] + t * cap;
            const int32_t* st = d_steps + t * k::kStepCount;
            // the prompt path's attention, one query (false on both where no kernel of it runs here)
            float *p0 = nullptr, *p1 = nullptr;
            ck(cudaMalloc(&p0, (size_t) (NH * HD) * 4));
            ck(cudaMalloc(&p1, (size_t) (NH * HD) * 4));
            ck(cudaMemset(p0, 0, (size_t) (NH * HD) * 4));
            ck(cudaMemset(p1, 0, (size_t) (NH * HD) * 4));
            const bool f0 = k::qsa_prompt_attn_batch(d_qcur + t * NH * HD, slots[t].pools, ids, st, cap, s, p0, 1, nullptr);
            const bool f1 = k::qsa_prompt_attn_batch(d_qcur + t * NH * HD, slots[t].cpools, ids, st, cap, s, p1, 1, nullptr);
            ck(cudaDeviceSynchronize());
            if (f0 != f1) fail("prompt attention ran on one copy only", t);
            else if (f0 && std::memcmp(down(p0, (size_t) (NH * HD)).data(), down(p1, (size_t) (NH * HD)).data(),
                                       (size_t) (NH * HD) * 4))
                fail("prompt attention differs", t);
            ck(cudaFree(p0));
            ck(cudaFree(p1));
            // the gathers (fp16 scratch)
            const Slot& sl = slots[t];
            k::KvChunkTab ch{sl.tab, sl.shift}, chk{sl.tab, sl.shift}, chv{sl.tab, sl.shift};
            chk.a_k = chk.a_v = k::kKvcK; chk.a_ks = chk.a_vs = k::kKvcKs;
            chv.a_k = chv.a_v = k::kKvcV;
            const k::QsaAttnPools& f = sl.pools;
            const k::QsaAttnPools& c = sl.cpools;
            for (auto& x : g) ck(cudaMemset(x, 0, sh * 2));
            if (fmt == 0) {
                k::kv_gather_step(f.k_pool, f.v_pool, f.page_table, ids, st, cap, s, g[0], g[1], nullptr);
                k::kv_gather_step(c.k_pool, c.v_pool, c.page_table, ids, st, cap, s, g[2], g[3], nullptr, &ch);
            } else if (fmt == 1) {
                k::kv_gather_q8_step(f.k_q, f.v_q, f.k_scale, f.v_scale, f.page_table, ids, st, cap, s, g[0], g[1], nullptr);
                k::kv_gather_q8_step(c.k_q, c.v_q, c.k_scale, c.v_scale, c.page_table, ids, st, cap, s, g[2], g[3], nullptr, &ch);
            } else if (fmt == 2) {
                k::kv_gather_q4_step(f.k_q4, f.v_q4, f.page_table, ids, st, cap, s, g[0], g[1], nullptr);
                k::kv_gather_q4_step(c.k_q4, c.v_q4, c.page_table, ids, st, cap, s, g[2], g[3], nullptr, &ch);
            } else {   // K8V4's folded halves, as layer.cpp gathers them
                k::kv_gather_q8_step(f.k_q, f.k_q, f.k_scale, f.k_scale, f.page_table, ids, st, cap, s, g[0], g[0], nullptr);
                k::kv_gather_q4_step(f.v_q4, f.v_q4, f.page_table, ids, st, cap, s, g[1], g[1], nullptr);
                k::kv_gather_q8_step(c.k_q, c.k_q, c.k_scale, c.k_scale, c.page_table, ids, st, cap, s, g[2], g[2], nullptr, &chk);
                k::kv_gather_q4_step(c.v_q4, c.v_q4, c.page_table, ids, st, cap, s, g[3], g[3], nullptr, &chv);
            }
            ck(cudaDeviceSynchronize());
            {   // every gathered row bit for bit; a masked cell's (page -1, as make_slot plants a few) zeros on both copies
                // (QuantLab 11/26: the gathers read nothing for it; before, the flat pools read before their pool there)
                const int64_t nid = steps[(size_t) t * k::kStepCount + k::kStepWidth];
                const std::vector<int32_t> hid = down(ids, (size_t) cap);
                const std::vector<int32_t> hpt = down(sl.page_table, (size_t) (kMaxCells / s.page_size));
                const size_t per_id = (size_t) (s.n_head_kv * HD);
                const std::vector<uint16_t> f0 = down(g[0], sh), f1 = down(g[1], sh), c0 = down(g[2], sh), c1 = down(g[3], sh);
                bool same = true, zero = true;
                for (int64_t i = 0; i < nid && i < cap; ++i) {
                    const size_t o = (size_t) i * per_id;
                    if (hpt[(size_t) (hid[(size_t) i] / s.page_size)] < 0) {
                        ++g_masked;
                        for (size_t j = 0; j < per_id; ++j)
                            zero = zero && f0[o + j] == 0 && f1[o + j] == 0 && c0[o + j] == 0 && c1[o + j] == 0;
                    }
                    same = same && std::memcmp(f0.data() + o, c0.data() + o, per_id * 2) == 0 &&
                           std::memcmp(f1.data() + o, c1.data() + o, per_id * 2) == 0;
                }
                if (!same) fail("gather differs", t);
                else if (!zero) fail("a masked cell's gathered row is not zero", t);
                // the gather path's attention (qsa_attend: --no-fast-attn) on a row that met a masked cell, with the
                // masked cells masked (QuantLab 11/26: ids + page table) and without, against the decode attention
                int64_t row_masked = 0;
                for (int64_t i = 0; i < nid && i < cap; ++i) row_masked += hpt[(size_t) (hid[(size_t) i] / s.page_size)] < 0 ? 1 : 0;
                if (cok && row_masked > 0) {
                    float *pm = nullptr, *pu = nullptr, *wm = nullptr, *wu = nullptr;
                    ck(cudaMalloc(&pm, (size_t) (NH * HD) * 4));
                    ck(cudaMalloc(&pu, (size_t) (NH * HD) * 4));
                    ck(cudaMalloc(&wm, (size_t) (NH * cap) * 4));
                    ck(cudaMalloc(&wu, (size_t) (NH * cap) * 4));
                    k::qsa_attend_step(d_qcur + t * NH * HD, g[0], g[1], st, cap, s, pm, wm, nullptr, ids, sl.page_table);
                    k::qsa_attend_step(d_qcur + t * NH * HD, g[0], g[1], st, cap, s, pu, wu, nullptr);
                    ck(cudaDeviceSynchronize());
                    const std::vector<float> hm = down(pm, (size_t) (NH * HD)), hu = down(pu, (size_t) (NH * HD));
                    // the mask itself: every masked cell's weight exactly 0 on every head (weights[h * n_ids + j])
                    const std::vector<float> hwm = down(wm, (size_t) (NH * nid)), hwu = down(wu, (size_t) (NH * nid));
                    bool wzero = true;
                    for (int64_t i = 0; i < nid; ++i)
                        if (hpt[(size_t) (hid[(size_t) i] / s.page_size)] < 0)
                            for (int64_t h = 0; h < NH; ++h) {
                                wzero = wzero && hwm[(size_t) (h * nid + i)] == 0.0f;
                                g_att_unmasked_w += hwu[(size_t) (h * nid + i)] > 0.0f ? 1 : 0;
                            }
                    double em = 0, eu = 0, mag = 0;
                    for (size_t j = 0; j < hm.size(); ++j) {
                        const double ref = a0[(size_t) (t * NH * HD) + j];
                        em = std::max(em, std::fabs((double) hm[j] - ref));
                        eu = std::max(eu, std::fabs((double) hu[j] - ref));
                        mag = std::max(mag, std::fabs(ref));
                    }
                    g_att_em = std::max(g_att_em, em / (mag + 1e-9));
                    g_att_eu = std::max(g_att_eu, eu / (mag + 1e-9));
                    ++g_att_rows;
                    if (!wzero) fail("qsa_attend gave a masked cell a weight above 0", t);
                    else if (!(em <= eu)) fail("qsa_attend with the masked cells masked is farther from the decode attention", t);
                    ck(cudaFree(pm));
                    ck(cudaFree(pu));
                    ck(cudaFree(wm));
                    ck(cudaFree(wu));
                }
            }
            // the appends: one new cell at the row's last position into both, then every array equal
            std::vector<float> kv((size_t) (s.n_head_kv * HD) * 2);
            for (auto& v : kv) v = nd(r);
            float* d_kv = up(kv);
            const float *kc = d_kv, *vc = d_kv + s.n_head_kv * HD;
            auto mut = [](const void* p) { return const_cast<void*>(p); };
            if (fmt == 0) {
                k::kv_append_step((uint16_t*) mut(f.k_pool), (uint16_t*) mut(f.v_pool), f.page_table, st, kc, vc, s, nullptr);
                k::kv_append_step((uint16_t*) mut(c.k_pool), (uint16_t*) mut(c.v_pool), c.page_table, st, kc, vc, s, nullptr,
                                  nullptr, &ch);
            } else if (fmt == 1) {
                k::kv_append_q8_step((int8_t*) mut(f.k_q), (int8_t*) mut(f.v_q), (uint16_t*) mut(f.k_scale),
                                     (uint16_t*) mut(f.v_scale), f.page_table, st, kc, vc, s, nullptr);
                k::kv_append_q8_step((int8_t*) mut(c.k_q), (int8_t*) mut(c.v_q), (uint16_t*) mut(c.k_scale),
                                     (uint16_t*) mut(c.v_scale), c.page_table, st, kc, vc, s, nullptr, nullptr, &ch);
            } else if (fmt == 2) {
                k::kv_append_q4_step((uint8_t*) mut(f.k_q4), (uint8_t*) mut(f.v_q4), f.page_table, st, kc, vc, s, nullptr);
                k::kv_append_q4_step((uint8_t*) mut(c.k_q4), (uint8_t*) mut(c.v_q4), c.page_table, st, kc, vc, s, nullptr,
                                     nullptr, &ch);
            } else {
                k::kv_append_q8_step((int8_t*) mut(f.k_q), (int8_t*) mut(f.k_q), (uint16_t*) mut(f.k_scale),
                                     (uint16_t*) mut(f.k_scale), f.page_table, st, kc, kc, s, nullptr);
                k::kv_append_q4_step((uint8_t*) mut(f.v_q4), (uint8_t*) mut(f.v_q4), f.page_table, st, vc, vc, s, nullptr);
                k::kv_append_q8_step((int8_t*) mut(c.k_q), (int8_t*) mut(c.k_q), (uint16_t*) mut(c.k_scale),
                                     (uint16_t*) mut(c.k_scale), c.page_table, st, kc, kc, s, nullptr, nullptr, &chk);
                k::kv_append_q4_step((uint8_t*) mut(c.v_q4), (uint8_t*) mut(c.v_q4), c.page_table, st, vc, vc, s, nullptr,
                                     nullptr, &chv);
            }
            ck(cudaDeviceSynchronize());
            ck(cudaFree(d_kv));
            for (int a = 0; a < k::kKvChunkArrays && cok; ++a)
                if (!chunks_equal(sl, a)) fail("an array differs after the append", t);
        }
        for (auto& x : g) ck(cudaFree(x));
        ck(cudaFree(ac));
        ck(cudaFree(scr));
        if (!cok) { ok = false; res = kFail; }
    }
    if (res == kPass && !ok) res = kFail;
    for (int v = 0; v < 2; ++v) { ck(cudaFree(sc[v])); ck(cudaFree(sel[v])); ck(cudaFree(scratch[v])); ck(cudaFree(attn[v])); }
    ck(cudaFree(d_qidx)); ck(cudaFree(d_qcur)); ck(cudaFree(d_steps));
    for (auto& sl : slots) free_slot(sl);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    g_chunks = argc > 1 && std::strcmp(argv[1], "chunks") == 0;   // QuantLab (11/26, C5)
    if (const char* v = std::getenv("STRATA_QL_KV_CHUNK_CELLS"); v != nullptr && std::atoll(v) >= 64) g_chunk_cells = std::atoll(v);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    if (const char* v = std::getenv("STRATA_SCORES_MULTI"); v && std::atoi(v) == 0) {
        std::puts("SKIP: STRATA_SCORES_MULTI=0 (the slots launch is off; the engine keeps the per-row calls)");
        return 77;
    }
    // contexts per row: under and over the selection width (2048 cells), partial and complete indexer blocks
    const int64_t ctx[8] = {1500, 37, 9000, 2049, 32768, 300, 20001, 4096};
    int cases = 0, skipped = 0;   // the gfx906 query swizzle declines only the int8 K/V format
    for (int fmt = 0; fmt < 4; ++fmt)
        for (int m : {1, 2, 4, 8}) {
            const Result res = check(fmt, m, ctx, 1000u * (uint32_t) fmt + (uint32_t) m);
            if (res == kFail) return 1;
            ++(res == kSkip ? skipped : cases);
        }
    if (cases == 0) return 77;
    std::printf("PASS: %d cases (4 KV formats x 1/2/4/8 rows of different slots%s, %d declined): scores, ids and "
                "attention bitwise identical to one call per row%s\n", cases,
                std::getenv("STRATA_ATTN_LANECELL") ? ", lane-cell" : "", skipped,
                g_chunks ? "; the chunked copies (decode / slots / prompt attention, gathers, appends) bitwise the flat pools'"
                         : "");
    if (g_chunks)
        std::printf("  (the gathers met %lld selected cells of masked pages: zeros on the flat pools and the chunked copies;\n"
                    "   qsa_attend on the %lld rows that met one: every masked cell's weight 0 with the mask (without it %lld\n"
                    "   head-cells above 0); against the decode attention max rel. error %.2e masked, %.2e without)\n",
                    (long long) g_masked, (long long) g_att_rows, (long long) g_att_unmasked_w, g_att_em, g_att_eu);
    return 0;
}
