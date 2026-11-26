// include/strata/kernels/kvc_lib.hpp - QuantLab (11/26, C5): strata_kvc, the shared library with the chunked K/V's
// attention kernels (STRATA_QL_KV_CHUNKS=1, kv_chunks.hpp) on CUDA.  The engine loads every kernel of its own binary when it
// starts (CUDA_MODULE_LOADING=EAGER, src/program/generate.cpp), and these instantiations (~1.6 MB of sm_86 code) cost every
// model 2 expert slots on an RTX 3080 (4414 against 0.1.4's 4416) whether it uses them or not.  In the library they load
// only for a start that turns the chunked K/V on (the same idea as strata_kq for the K-quant MMQ).
//
// The engine's build of qsa_decode_attn.cu and qsa_prompt_attn.cu (STRATA_KVC_SPLIT) has the flat pools' kernels only;
// their public functions hand a chunked state's call to the library, which is the same two sources built with the chunked
// instantiations (STRATA_KVC_LIB) and the same compile settings, so a chunked state computes what it did inside the engine.
// HIP builds keep them in the engine (the Radeon path the chunked K/V is for).
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cstdint>
#include <string>

#define STRATA_KVC_ABI_VERSION 1
#if defined(_WIN32)
#define STRATA_KVC_LIB_NAME "strata_kvc.dll"
#define STRATA_KVC_EXPORT extern "C" __declspec(dllexport)
#else
#define STRATA_KVC_LIB_NAME "libstrata_kvc.so"
#define STRATA_KVC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace strata::kernels::kvc_lib {

/// Both sides build from the same headers: the version and the sizes of the structures passed by pointer.
constexpr int abi() {
    return STRATA_KVC_ABI_VERSION * 100000 +
           (int) (sizeof(QsaAttnPools) + sizeof(QsaAttnSlotPools) + sizeof(QsaAttnPoolsRows) + sizeof(QsaShapes));
}

// ---- the engine's side (src/kernels/kvc_loader.cpp) ----
/// Opens the library from the engine's own folder and starts its CUDA runtime on `device` (once a device; generate.cpp
/// calls it when the chunked K/V is turned on, before the expert cache is sized and before any graph is captured).
/// False with `err` when it is missing, of another interface, or does not start.
bool open(int device, std::string& err);
// A chunked state's calls (the engine's qsa_decode_attn.cu / qsa_prompt_attn.cu forward them; opened on first use if
// open() was not called, and a library that cannot open ends the engine with the reason).
void decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap,
                      const QsaShapes& s, float* scratch, float* attn, void* stream);
void decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
bool decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                       int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
void decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                             int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk, void* stream);
void decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                            int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
bool decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                       void* stream);
bool prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels::kvc_lib
