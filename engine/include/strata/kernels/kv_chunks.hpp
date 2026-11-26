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
/// The same, chosen at run time - for the small kernels that write or gather a few rows (appends, gathers), whose
/// cost is the launch: one uniform test of the table pointer.
template <class T, class I>
__device__ __forceinline__ T* kvc_rt(T* flat, const KvChunkTab& ch, int array, I row) {
    return ch.tab == nullptr ? flat : kvc<true>(flat, ch.tab, ch.shift, array, row);
}
#endif

}  // namespace strata::kernels
