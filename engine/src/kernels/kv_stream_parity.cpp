// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

// QuantLab (12/06) the host copy in chunks (kv_chunks.hpp, KvHostTab) as layer.cpp places it: one pinned block per
// chunk of cells (here the last chunk first, so no chunk follows its neighbour in memory), the device table of biased
// bases for the kernels and the same values in host memory for the DMA copies.
struct ChunkedHost {
    k::KvHostPools first;                 // chunk 0's arrays: what the engine passes beside the table (presence only)
    k::KvHostTab tab;                     // the device table
    k::KvHostChunks hc;                   // its values in host memory
    std::vector<unsigned long long> e;    // [chunk][array]
    std::vector<uint8_t*> cpu;            // per chunk: its block as the CPU sees it
    uint64_t row_bytes[k::kKvChunkArrays] = {}, sub[k::kKvChunkArrays] = {}, block_bytes = 0;
    int shift = 0;
    int64_t n_chunks = 0, rows = 0;       // rows per chunk
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, int64_t chunk_cells) {
        const uint64_t q4 = k::kv_q4_bytes_per_head((int) s.head_dim), sc = (uint64_t) (s.head_dim / 64) * 2;
        if (fmt == k::kKvHybrid) { row_bytes[k::kKvcK] = (uint64_t) s.head_dim; row_bytes[k::kKvcV] = q4; row_bytes[k::kKvcKs] = sc; }
        else if (fmt == k::kKvQ4) row_bytes[k::kKvcK] = row_bytes[k::kKvcV] = q4;
        else if (fmt == k::kKvInt8) { row_bytes[k::kKvcK] = row_bytes[k::kKvcV] = (uint64_t) s.head_dim; row_bytes[k::kKvcKs] = row_bytes[k::kKvcVs] = sc; }
        else row_bytes[k::kKvcK] = row_bytes[k::kKvcV] = (uint64_t) s.head_dim * 2;
        rows = chunk_cells * s.n_head_kv;
        while (((int64_t) 1 << shift) < rows) ++shift;
        if (((int64_t) 1 << shift) != rows || chunk_cells % s.page_size != 0) {
            std::fprintf(stderr, "a chunk of %lld cells is not whole pages with a power-of-two row count\n", (long long) chunk_cells);
            std::exit(2);
        }
        for (int a = 0; a < k::kKvChunkArrays; ++a) {
            sub[a] = block_bytes;
            block_bytes += ((uint64_t) rows * row_bytes[a] + 255) / 256 * 256;
        }
        n_chunks = (pages * s.page_size + chunk_cells - 1) / chunk_cells;
        e.assign((size_t) n_chunks * k::kKvChunkArrays, 0);
        cpu.assign((size_t) n_chunks, nullptr);
        for (int64_t c = n_chunks - 1; c >= 0; --c) {
            void* h = nullptr;
            void* d = nullptr;
            ck(cudaHostAlloc(&h, (size_t) block_bytes + 64, cudaHostAllocMapped), "hostalloc (chunk)");
            std::memset(h, 0, (size_t) block_bytes + 64);
            ck(cudaHostGetDevicePointer(&d, h, 0), "devptr (chunk)");
            cpu[(size_t) c] = (uint8_t*) h;
            for (int a = 0; a < k::kKvChunkArrays; ++a)
                if (row_bytes[a] != 0)
                    e[(size_t) c * k::kKvChunkArrays + a] = (unsigned long long) (uintptr_t) d + sub[a] -
                                                            ((unsigned long long) c << shift) * row_bytes[a];
        }
        unsigned long long* t = dalloc<unsigned long long>(e.size());
        ck(cudaMemcpy(t, e.data(), e.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "chunk table");
        tab.tab = t; tab.shift = shift;
        hc.tab = e.data(); hc.shift = shift; hc.n_chunks = n_chunks;
        const auto at0 = [&](int a) { return (uintptr_t) e[(size_t) a]; };   // chunk 0: its bias is 0
        if (fmt == k::kKvHybrid) { first.k_q = (int8_t*) at0(k::kKvcK); first.k_scale = (uint16_t*) at0(k::kKvcKs); first.v_q4 = (uint8_t*) at0(k::kKvcV); }
        else if (fmt == k::kKvQ4) { first.k_q4 = (uint8_t*) at0(k::kKvcK); first.v_q4 = (uint8_t*) at0(k::kKvcV); }
        else if (fmt == k::kKvInt8) { first.k_q = (int8_t*) at0(k::kKvcK); first.v_q = (int8_t*) at0(k::kKvcV); first.k_scale = (uint16_t*) at0(k::kKvcKs); first.v_scale = (uint16_t*) at0(k::kKvcVs); }
        else { first.k_pool = (uint16_t*) at0(k::kKvcK); first.v_pool = (uint16_t*) at0(k::kKvcV); }
    }
    // bytes [at, at + n) of array a's identity layout, read from the chunks by the CPU
    void read(int a, uint64_t at, uint64_t n, uint8_t* out) const {
        const uint64_t piece = (uint64_t) rows * row_bytes[a];
        for (uint64_t done = 0; done < n;) {
            const uint64_t off = at + done, c = off / piece, within = off % piece, len = std::min<uint64_t>(n - done, piece - within);
            std::memcpy(out + done, cpu[(size_t) c] + sub[a] + within, (size_t) len);
            done += len;
        }
    }
};
// The device array of a pool bundle that the chunk table calls `a` (kv_chunks.hpp's order), null if the format has none.
const void* array_of(const k::KvHostPools& p, int fmt, int a) {
    if (fmt == k::kKvHybrid) return a == k::kKvcK ? (const void*) p.k_q : a == k::kKvcV ? (const void*) p.v_q4 : a == k::kKvcKs ? (const void*) p.k_scale : nullptr;
    if (fmt == k::kKvQ4) return a == k::kKvcK ? (const void*) p.k_q4 : a == k::kKvcV ? (const void*) p.v_q4 : nullptr;
    if (fmt == k::kKvInt8) return a == k::kKvcK ? (const void*) p.k_q : a == k::kKvcV ? (const void*) p.v_q : a == k::kKvcKs ? (const void*) p.k_scale : (const void*) p.v_scale;
    return a == k::kKvcK ? (const void*) p.k_pool : a == k::kKvcV ? (const void*) p.v_pool : nullptr;
}

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host, const k::KvHostTab* hch = nullptr) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::KvHostTab tk = hch ? *hch : k::KvHostTab{}, tv = tk;   // (the halves' arrays of the chunk table, as layer.cpp folds them)
        tk.a_k = tk.a_v = k::kKvcK; tk.a_ks = tk.a_vs = k::kKvcKs;
        tv.a_k = tv.a_v = k::kKvcV; tv.a_ks = tv.a_vs = k::kKvcVs;
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr, nullptr, hch ? &tk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr, nullptr,
                             hch ? &tv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host, nullptr, hch);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host, nullptr, hch);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host, nullptr, hch);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt, int64_t chunk_cells = 0) {   // QuantLab (12/06) chunk_cells > 0: the host copy in chunks of that many cells
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ChunkedHost hostc;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    if (chunk_cells > 0) hostc.alloc(n_blocks, s, fmt, chunk_cells);
    else host.alloc(n_blocks, s, fmt, true);
    const k::KvHostPools& hostp = chunk_cells > 0 ? hostc.first : host.p;
    const k::KvHostTab* hch = chunk_cells > 0 ? &hostc.tab : nullptr;
    const k::KvHostChunks* hcc = chunk_cells > 0 ? &hostc.hc : nullptr;
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &hostp, hch);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), hostp, fmt, ids, steps, n_q, cap, s, nullptr, hch);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), hostp, fmt, b0, b1, R, s, nullptr, hcc);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
    // QuantLab (12/06) 5. the host copy in chunks holds, byte for byte, the identity layout the resident pool has (the
    //    appends' chunk lookup); and the two other host-side copies cut at the chunks' ends: a stage of every block
    //    equals the resident pool, an unstage of blocks [u0, u1) from the resident pool lands on those bytes only.
    if (chunk_cells > 0) {
        const size_t rows_blk = (size_t) (H * s.page_size);
        std::vector<uint8_t> dev, hst;
        const auto pull = [&](const Pools& pl, int ar, size_t n) {
            dev.resize(n);
            ck(cudaMemcpy(dev.data(), array_of(pl.p, fmt, ar), n, cudaMemcpyDeviceToHost), "array");
        };
        int diff = 0;
        for (int ar = 0; ar < k::kKvChunkArrays; ++ar) {
            if (hostc.row_bytes[ar] == 0) continue;
            const size_t n = (size_t) n_blocks * rows_blk * (size_t) hostc.row_bytes[ar];
            pull(ref, ar, n);
            hst.resize(n);
            hostc.read(ar, 0, n, hst.data());
            if (std::memcmp(dev.data(), hst.data(), n) != 0) ++diff;
        }
        std::printf("  %s chunked host copy against the resident pool: %s\n", name, diff ? "DIFFERS" : "identical");
        if (diff) ++bad;

        Pools stg;
        stg.alloc(n_blocks, s, fmt, false);
        k::kv_stage_from_host(stg.attn(ident), hostc.first, fmt, n_blocks, s, nullptr, hcc);
        ck(cudaDeviceSynchronize(), "stage");
        diff = 0;
        for (int ar = 0; ar < k::kKvChunkArrays; ++ar) {
            if (hostc.row_bytes[ar] == 0) continue;
            const size_t n = (size_t) n_blocks * rows_blk * (size_t) hostc.row_bytes[ar];
            pull(stg, ar, n);
            hst.resize(n);
            hostc.read(ar, 0, n, hst.data());
            if (std::memcmp(dev.data(), hst.data(), n) != 0) ++diff;
        }
        std::printf("  %s stage from the chunked host copy: %s\n", name, diff ? "DIFFERS" : "identical");
        if (diff) ++bad;

        ChunkedHost back;
        back.alloc(n_blocks, s, fmt, chunk_cells);
        const int64_t u0 = 300, u1 = n_blocks - 77;   // (neither is a chunk's end)
        k::kv_unstage_to_host(ref.attn(ident), back.first, fmt, u0, u1, s, nullptr, &back.hc);
        ck(cudaDeviceSynchronize(), "unstage");
        diff = 0;
        for (int ar = 0; ar < k::kKvChunkArrays; ++ar) {
            if (back.row_bytes[ar] == 0) continue;
            const size_t len = rows_blk * (size_t) back.row_bytes[ar], n = (size_t) n_blocks * len;
            pull(ref, ar, n);
            hst.resize(n);
            back.read(ar, 0, n, hst.data());
            if (std::memcmp(dev.data() + (size_t) u0 * len, hst.data() + (size_t) u0 * len, (size_t) (u1 - u0) * len) != 0) ++diff;
            for (size_t i = 0; i < (size_t) u0 * len; ++i) if (hst[i] != 0) { ++diff; break; }
            for (size_t i = (size_t) u1 * len; i < n; ++i) if (hst[i] != 0) { ++diff; break; }
        }
        std::printf("  %s unstage to a chunked host copy: %s\n", name, diff ? "DIFFERS" : "identical");
        if (diff) ++bad;
    }
    return bad == 0;
}
}  // namespace

int main() {
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    if (!a || !b || !c || !d) ++g_fail;
    // QuantLab (12/06): the same with the host copy in chunks (KV_HOST_CHUNK_CELLS cells a chunk; 1024: 40 chunks)
    int64_t cc = 1024;
    if (const char* v = std::getenv("KV_HOST_CHUNK_CELLS"); v != nullptr && std::atoll(v) > 0) cc = std::atoll(v);
    std::printf("kv_stream_parity: the host copy in chunks of %lld cells\n", (long long) cc);
    const bool e = run(k::kKvInt8, cc), f = run(k::kKvF16, cc), g = run(k::kKvQ4, cc), h = run(k::kKvHybrid, cc);
    if (!e || !f || !g || !h) ++g_fail;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
