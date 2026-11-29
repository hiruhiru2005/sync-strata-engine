// include/strata/kernels/iqx_lib.hpp - QuantLab (11/27, R5): strata_iqx, the grouped expert kernels of the GGUF formats and the
// i-quant / trellis dense MMVQ of src/kernels/cuda/iq_kernels.cu as a library of their own next to the CUDA engine
// (STRATA_KERNEL_SPLIT, CMake, on; iq_kernels.cu built a second time with STRATA_IQX_LIB, src/kernels/cuda/iqx_lib.cu its
// entry points).  The engine (STRATA_IQX_FWD) keeps the per-expert trellis layers (kTqMixedType: Sync's packs), the SwiGLU /
// q8_1 / Hadamard steps and the run-time-type kernels (dequantizers, embeddings, gemm_iq_f16); native_expert_grouped of
// another layout, iq_mmvq and the nibble kernels' attributes forward to the library on the current device.
//
// The engine opens it at start (generate.cpp, after the dense projections are known, before the expert cache takes the free
// VRAM) when the model has such a layer or dense matrix; else not at all, and a call that needs it then ends the engine
// with the reason.  The library's own copies of the file's state follow the engine's: the setters forward (and are replayed
// into it when it opens), the values its namespace-scope initializers read from the environment are compared with the
// engine's at open (a difference refuses the start), and the trellis codebook reaches its tables through the engine's
// registry (tq_lut_registry.h).
#pragma once

#include "strata/kernels/iq_kernels.hpp"

#include <cstdint>
#include <string>

#define STRATA_IQX_ABI_VERSION 1

#if defined(_WIN32)
#define STRATA_IQX_LIB_NAME "strata_iqx.dll"
#else
#define STRATA_IQX_LIB_NAME "libstrata_iqx.so"
#endif

namespace strata::kernels {
/// the file-scope values iq_kernels.cu's namespace-scope initializers took from the environment (both sides must agree)
std::string iq_static_state();
/// the dense types iq_mmvq takes (a model with such a dense matrix needs strata_iqx with the split)
bool iq_mmvq_type(int ggml_type) noexcept;
}  // namespace strata::kernels

// the engine's side (src/kernels/iqx_loader.cpp)
namespace strata::kernels::iqx_lib {
/// this build keeps those kernels in strata_iqx (STRATA_KERNEL_SPLIT on CUDA)
bool split_build();
/// At start: the library opened and started on every visible GPU when `needed` (its state compared and the setters and
/// the codebook replayed), and no open after this call.  false: missing or unusable (err).
bool open_for_start(bool needed, std::string& err);
void grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
             const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
             void* scratch, float* out, void* stream, int64_t grid_groups);
void mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool nib_variant_attr(int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm);
/// the setters of iq_kernels.hpp: into the open library (and kept for one opened later)
void set_int(int key, int a, int b);
void set_expdec_params(const NativeExpertExpdecParams& p);
enum Key : int { kOldKernels = 1, kGroupedV1 = 2, kNibVariant = 3, kMode = 4, kExpdec = 5 };
}  // namespace strata::kernels::iqx_lib

extern "C" {
typedef int (*strata_iqx_abi_fn)();
typedef const char* (*strata_iqx_build_fn)();
typedef int (*strata_iqx_init_fn)(int device);
/// the library's iq_static_state() into buf (cap bytes): its length
typedef int (*strata_iqx_state_fn)(char* buf, int cap);
typedef void (*strata_iqx_set_fn)(int key, int a, int b);
typedef void (*strata_iqx_set_expdec_fn)(const strata::kernels::NativeExpertExpdecParams* p);
typedef void (*strata_iqx_grouped_fn)(int device, const strata::kernels::NativeExpertLayout* L, const unsigned long long* grp_ptr,
                                      const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                      const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                      void* scratch, float* out, void* stream, int64_t grid_groups);
typedef void (*strata_iqx_mmvq_fn)(int device, int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out,
                                   int ncols, void* stream);
typedef int (*strata_iqx_nib_attr_fn)(int device, int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm);
/// the trellis codebook into the library's copies on `device` (its tq_lut_registry.h uploads): copies, or -(cudaError_t)
typedef int (*strata_iqx_lut_fn)(int device, const uint16_t* f16, const uint16_t* i8);
}
