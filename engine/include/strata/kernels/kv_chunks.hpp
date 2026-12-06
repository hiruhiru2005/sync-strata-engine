#pragma once
// QuantLab (11/26, Radeon C5) STRATA_QL_KV_CHUNKS=1 (default off): the K/V in chunks, for the devices whose driver has no
// virtual memory (the elastic K/V's VMM range - most Windows Radeon drivers): each state's pools are not one allocation
// for the whole context but one block per chunk of pages, placed wherever there is room (the bytes of the expert slots
// the cache gave up, or new VRAM), so the expert cache keeps the K/V's bytes until the context needs them.
//
// The kernels address a pool row as `base + row * row_elems` with `row = (page * n_kv_heads + kvh) * page_size + slot`
// (the page from the state's page table).  A chunked state hands them a table instead of the flat bases:
// tab[(row >> shift) * kKvChunkArrays + array] is that array's base for the chunk of `row`, BIASED by the chunk's first
// row (the block's array start minus first_row * row_bytes), so the unchanged expression `base + row * row_elems`
// lands on the row inside its own block.  The values and their layout inside a page are the flat pools' (the format
// does not change): a chunked state's attention reads the same bytes, bit for bit.
//
// The chunked kernels are separate instantiations (a template bool, picked at launch when the table is set), so the
// flat kernels - every default path, CUDA and HIP - are the code they were.
#include <cstdint>

namespace strata::kernels {

/// The arrays of a state, as the table orders them per chunk.  K: k_pool / k_q / k_q4 (K8V4: k_q), V: v_pool / v_q /
/// v_q4 (K8V4: v_q4), then the INT8 scales (K8V4: k_scale only).
enum KvChunkArray : int { kKvcK = 0, kKvcV = 1, kKvcKs = 2, kKvcVs = 3, kKvChunkArrays = 4 };

/// A state's chunk table on the device (null: flat pools, the default).  Rows per chunk: 1 << shift.  For the kernels
/// that take the pools as plain pointers (the appends and gathers), also the table's array of each pointer the call
/// passes: K8V4's folded halves pass one array twice (K as "int8 whose V is K", V as "q4_0 whose K is V").
struct KvChunkTab {
    const unsigned long long* tab = nullptr;
    int shift = 0;
    int a_k = kKvcK, a_v = kKvcV, a_ks = kKvcKs, a_vs = kKvcVs;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
/// The base to add `row * row_elems` to: the flat pool, or (CH) the biased base of `row`'s chunk.  A masked cell's row
/// (-1, never dereferenced) reads chunk 0's entry rather than before the table.
template <bool CH, class T, class I>
__device__ __forceinline__ T* kvc(T* flat, const unsigned long long* tab, int shift, int array, I row) {
    if constexpr (CH) {
        const long long r = (long long) row;
        return reinterpret_cast<T*>(tab[(size_t) ((r < 0 ? 0 : r) >> shift) * kKvChunkArrays + array]);
    } else {
        (void) tab; (void) shift; (void) array; (void) row;
        return flat;
    }
}
/// QuantLab (11/30): the appends' / gathers' chunk table as a template parameter pack - one KvChunkTab for the chunked
/// instantiation (CH), none for the flat one, whose parameters are then 0.2.23's: `const KvChunkTab ch = kvc_arg(chp...);`
/// (the empty pack's default is never read: kvc<false> returns the flat pointer).  (C5's run-time form kvc_rt is gone: every
/// caller is a CH instantiation now.)
__device__ __forceinline__ KvChunkTab kvc_arg() { return KvChunkTab{}; }
__device__ __forceinline__ KvChunkTab kvc_arg(const KvChunkTab& c) { return c; }
#endif

// QuantLab (12/06) the HOST copy in chunks (KV streaming, --kv-resident; layer.cpp's host pools): the authoritative copy
// of a streamed state (and of the drafter's ring) is then not one pinned allocation for the whole context but one
// pinned block per chunk of pages, placed as the conversation grows and handed back when it is short again.  The table
// and its lookup are KvChunkTab's - tab[(row >> shift) * kKvChunkArrays + array], biased by the chunk's first row, so
// `base + row * row_elems` is unchanged; `row` here is the HOST copy's row (the identity layout: the cell's own page).
// A type of its own: a kernel's pack holds one KvChunkTab (the VRAM pools in chunks, C5: only a fully resident state)
// or one KvHostTab (the host copy in chunks: only a streamed state or a ring) or nothing, never both, and the type says
// which pools the table folds.  With an empty pack the kernels are the code they were (0.2.23's parameters).
struct KvHostTab {
    const unsigned long long* tab = nullptr;
    int shift = 0;
    int a_k = kKvcK, a_v = kKvcV, a_ks = kKvcKs, a_vs = kKvcVs;
};
/// True for a pack that holds a KvHostTab (the host-chunked instantiation of an append).
template <class... A> struct KvHostIn { static constexpr bool value = false; };
template <class... A> struct KvHostIn<KvHostTab, A...> { static constexpr bool value = true; };

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ KvChunkTab kvc_arg(const KvHostTab&) { return KvChunkTab{}; }   // (the VRAM pools stay flat)
__device__ __forceinline__ KvHostTab kvh_arg() { return KvHostTab{}; }
__device__ __forceinline__ KvHostTab kvh_arg(const KvChunkTab&) { return KvHostTab{}; }
__device__ __forceinline__ KvHostTab kvh_arg(const KvHostTab& c) { return c; }
#endif

}  // namespace strata::kernels
