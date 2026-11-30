// include/strata/kernels/qsa_decode_attn.hpp - plan v0.3 P3/P7: split-K decode attention over the selected cells.
//
// The first attention kernel runs one block per query head (24 blocks on a 48-SM part), reads each key row with one
// thread (uncoalesced) and walks every selected cell serially for the values; at a 4K context (2,051 selected
// cells) that costs ~0.3-0.5 ms per QSA layer.  This one reads the KV POOLS directly through the page table and the
// selection ids (no gather copy), in chunks of CHUNK cells per block, and serves all `n_head / n_head_kv` query
// heads that share a KV head from one read of the chunk:
//
//     grid (ceil(cap / CHUNK), n_head_kv):  s = q.k * scale for 12 heads x CHUNK cells, chunk max m and sum l,
//                                           acc = p . V  ->  partials
//     grid (n_head):                        merge the chunks with the usual log-sum-exp rescale
//
// FP16 pools or INT8 pools (codes + fp16 scale per 64 values, `kv_q8.hpp`).  The grid is sized by the capacity;
// the real count comes from `step[kStepWidth]` as for every other capturable QSA kernel.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <type_traits>

namespace strata::kernels {

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< q4_0 block_q4_0 [page][kv_head][page_size][head_dim / 32 * 18]
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    /// QuantLab (11/26, C5) STRATA_QL_KV_CHUNKS: the pools in chunks - each row's base from this table (kv_chunks.hpp:
    /// [chunk][array] biased bases, 1 << cshift rows a chunk).  Null: the flat pools above (the default).
    const unsigned long long* ctab = nullptr;
    int cshift = 0;
};

/// QuantLab (11/30): the flat pools' kernel argument - QsaAttnPools without the chunk table: the nine pointers, the layout and size
/// of 0.2.23's QsaAttnPools, so the default kernels' parameters are 0.2.23's to the byte (with ctab / cshift in QsaAttnPools itself
/// their later parameters moved and the pre75 kernels compiled to other instructions).  ctab / cshift are constants here (null, 0)
/// and take no room.  A launch hands `pools` (a QsaAttnPools) to a kernel that takes this: the conversion drops the table.  The
/// chunked instantiations (CH / KC) take QsaAttnPools itself: QsaAttnPoolsK<CH>.
struct QsaAttnPoolsFlat {
    const uint16_t* k_pool = nullptr;
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    static constexpr const unsigned long long* ctab = nullptr;
    static constexpr int cshift = 0;
    QsaAttnPoolsFlat() = default;
    QsaAttnPoolsFlat(const QsaAttnPools& p)   // (implicit on purpose: a launch's argument)
        : k_pool(p.k_pool), v_pool(p.v_pool), k_q(p.k_q), v_q(p.v_q), k_scale(p.k_scale), v_scale(p.v_scale), k_q4(p.k_q4),
          v_q4(p.v_q4), page_table(p.page_table) {}
};
static_assert(sizeof(QsaAttnPoolsFlat) == 9 * sizeof(void*), "QsaAttnPoolsFlat is 0.2.23's QsaAttnPools: nine pointers");
template <bool CH> using QsaAttnPoolsK = std::conditional_t<CH, QsaAttnPools, QsaAttnPoolsFlat>;

/// Batch windows: every query's own K/V pools - query z reads p[z] (z < n).  n = 0: the call's one `pools`.
inline constexpr int kAttnRowsMax = 8;
struct QsaAttnPoolsRows {
    QsaAttnPools p[kAttnRowsMax];
    int n = 0;
};
/// QuantLab (11/30): QsaAttnPoolsRows of the flat kernels (0.2.23's layout), built from a QsaAttnPoolsRows
struct QsaAttnPoolsRowsFlat {
    QsaAttnPoolsFlat p[kAttnRowsMax];
    int n = 0;
    QsaAttnPoolsRowsFlat() = default;
    QsaAttnPoolsRowsFlat(const QsaAttnPoolsRows& r) : n(r.n) {   // (implicit on purpose: a launch's argument)
        for (int i = 0; i < kAttnRowsMax; ++i) p[i] = r.p[i];
    }
};
template <bool CH> using QsaAttnPoolsRowsK = std::conditional_t<CH, QsaAttnPoolsRows, QsaAttnPoolsRowsFlat>;
static_assert(sizeof(QsaAttnPoolsRows) <= 2048, "sm_86 4KB kernel param limit");

/// Scratch floats for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);

/// Plan v0.3 P5: `n_q` queries at once, each with its own selection: q [n_q, n_head, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_head, 256]; scratch is `n_q` times the single-query size.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

/// Up to this many queries of different slots in one qsa_decode_attn_slots call.
constexpr int kQsaAttnMaxSlots = 8;

/// One KV pool set per query of a qsa_decode_attn_slots call (passed by value as a kernel argument).
struct QsaAttnSlotPools {
    QsaAttnPools p[kQsaAttnMaxSlots];
};
/// QuantLab (11/30): QsaAttnSlotPools of the flat kernels (0.2.23's layout), built from a QsaAttnSlotPools
struct QsaAttnSlotPoolsFlat {
    QsaAttnPoolsFlat p[kQsaAttnMaxSlots];
    QsaAttnSlotPoolsFlat() = default;
    QsaAttnSlotPoolsFlat(const QsaAttnSlotPools& v) {   // (implicit on purpose: a launch's argument)
        for (int i = 0; i < kQsaAttnMaxSlots; ++i) p[i] = v.p[i];
    }
};
template <bool CH> using QsaAttnSlotPoolsK = std::conditional_t<CH, QsaAttnSlotPools, QsaAttnSlotPoolsFlat>;
static_assert(sizeof(QsaAttnSlotPools) <= 2048, "sm_86 4KB kernel param limit");

/// qsa_decode_attn_batch for `n_q` queries that each attend over their OWN pools (`pools.p[i]`, one KV cache per batch
/// slot): one launch instead of one call per query, every block computing exactly what the per-query call computes.
/// The pools must all have one KV format. False (nothing launched) where the per-query call would run another kernel
/// (n_q > kQsaAttnMaxSlots, mixed formats, the pre-sm_75 / gfx103x or gfx906 variants): the caller loops instead.
bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
/// For src/kernels/qsa_merge_daily_parity.cpp only: qsa_decode_attn_batch's two passes apart, whatever the environment
/// says.  `chunks_only` runs the chunk pass into `scratch` with `daily_chunk` 0: attn_chunk_kernel (upstream's default),
/// 1: the Daily's (attn_chunk_kernel_pre75, what STRATA_ATTN_DAILY=1 picks on CUDA).  `merge_only` merges those
/// partials with `v2` 0: attn_merge_kernel, 1: attn_merge_v2_kernel (STRATA_ATTN_MERGE_V2, on with STRATA_ATTN_DAILY).
/// Width must not exceed an unaligned cap (the chunk pass keeps its upstream contract); for aligned caps the grid
/// bounds widths above cap.  One input can go through every pair and the outputs be compared bit for bit.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream);
void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream);
/// qsa_decode_attn_batch for up to kAttnRowsMax queries of DIFFERENT sequences (batch slots), query z attending
/// over rows.p[z] - one launch instead of one per query, the same per-query arithmetic (bit-identical outputs).
void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels
