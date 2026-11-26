// src/kernels/cuda/kvc_lib.cu - QuantLab (11/26, C5): strata_kvc's entry points (include/strata/kernels/kvc_lib.hpp).  The
// library is this file with qsa_decode_attn.cu and qsa_prompt_attn.cu built with their chunked instantiations
// (STRATA_KVC_LIB) and the engine's compile settings; each entry sets the caller's device in this library's CUDA runtime and
// runs the same public function the engine would have run inside itself, on the stream it is given.
#include "strata/kernels/kvc_lib.hpp"

#include <cuda_runtime.h>

using namespace strata::kernels;

namespace {
inline void on(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device) (void) cudaSetDevice(device);
}
}  // namespace

STRATA_KVC_EXPORT int strata_kvc_abi() { return kvc_lib::abi(); }

// Starts this library's CUDA runtime in the engine's context on `device` (with CUDA_MODULE_LOADING=EAGER, which the engine
// sets before its first CUDA call, that loads every kernel here now).  0 = ready, else the cudaError_t.
STRATA_KVC_EXPORT int strata_kvc_init(int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(nullptr);
    return (int) e;
}

STRATA_KVC_EXPORT void strata_kvc_decode_attn_step(int device, const float* q, const QsaAttnPools* pools, const int32_t* ids,
                                                   const int32_t* step, int64_t cap, const QsaShapes* s, float* scratch,
                                                   float* attn, void* stream) {
    on(device);
    qsa_decode_attn_step(q, *pools, ids, step, cap, *s, scratch, attn, stream);
}

STRATA_KVC_EXPORT void strata_kvc_decode_attn_batch(int device, const float* q, const QsaAttnPools* pools, const int32_t* ids,
                                                    const int32_t* steps, int64_t cap, const QsaShapes* s, float* scratch,
                                                    float* attn, int64_t n_q, void* stream) {
    on(device);
    qsa_decode_attn_batch(q, *pools, ids, steps, cap, *s, scratch, attn, n_q, stream);
}

STRATA_KVC_EXPORT int strata_kvc_decode_attn_slots(int device, const float* q, const QsaAttnSlotPools* pools,
                                                   const int32_t* ids, const int32_t* steps, int64_t cap,
                                                   const QsaShapes* s, float* scratch, float* attn, int64_t n_q,
                                                   void* stream) {
    on(device);
    return qsa_decode_attn_slots(q, *pools, ids, steps, cap, *s, scratch, attn, n_q, stream) ? 1 : 0;
}

STRATA_KVC_EXPORT void strata_kvc_decode_attn_chunks_only(int device, const float* q, const QsaAttnPools* pools,
                                                          const int32_t* ids, const int32_t* steps, int64_t cap,
                                                          const QsaShapes* s, float* scratch, int64_t n_q, int daily_chunk,
                                                          void* stream) {
    on(device);
    qsa_decode_attn_chunks_only(q, *pools, ids, steps, cap, *s, scratch, n_q, daily_chunk, stream);
}

STRATA_KVC_EXPORT void strata_kvc_decode_attn_batch_rows(int device, const float* q, const QsaAttnPoolsRows* rows,
                                                         const int32_t* ids, const int32_t* steps, int64_t cap,
                                                         const QsaShapes* s, float* scratch, float* attn, int64_t n_q,
                                                         void* stream) {
    on(device);
    qsa_decode_attn_batch_rows(q, *rows, ids, steps, cap, *s, scratch, attn, n_q, stream);
}

STRATA_KVC_EXPORT int strata_kvc_decode_attn_split(int device, const float* q, const QsaAttnPools* pools, const int32_t* ids,
                                                   const int32_t* steps, int64_t cap, const QsaShapes* s, float* scratch,
                                                   uint64_t scratch_floats, float* attn, int64_t n_q, void* stream) {
    on(device);
    return qsa_decode_attn_split(q, *pools, ids, steps, cap, *s, scratch, scratch_floats, attn, n_q, stream) ? 1 : 0;
}

STRATA_KVC_EXPORT int strata_kvc_prompt_attn_batch(int device, const float* q, const QsaAttnPools* pools, const int32_t* ids,
                                                   const int32_t* steps, int64_t cap, const QsaShapes* s, float* attn,
                                                   int64_t n_q, void* stream) {
    on(device);
    return qsa_prompt_attn_batch(q, *pools, ids, steps, cap, *s, attn, n_q, stream) ? 1 : 0;
}
