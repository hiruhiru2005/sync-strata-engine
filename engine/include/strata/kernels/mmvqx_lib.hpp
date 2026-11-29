// include/strata/kernels/mmvqx_lib.hpp - QuantLab (11/27, R5): strata_mmvqx, the dense decode MMVQ kernels of the ggml types a
// Sync pack never meets - Q4_0, Q5_0, IQ4_NL, Q6_K, IQ4_XS and Q2_0 - as a library of their own next to the CUDA engine
// (STRATA_KERNEL_SPLIT; native_mmvq.cu built a second time with STRATA_MMVQX_LIB, src/kernels/cuda/mmvqx_lib.cu its entry
// points).  The engine (STRATA_MMVQX_FWD) keeps Q3_K, Q4_K, Q5_K and Q8_0 with the quantizers, the interleaved copies,
// the pairs and the tables; the moved types' calls (native_<type>_mmvq / _f32, native_mmvq_il and il_supported of Q6_K /
// IQ4_XS, the packed Q6_K) forward to the library on the current device, and MMVQ_TUNE hands their shapes to the
// library's own tuning (each copy tunes and reads the picks of its own types).
//
// The engine opens it at start (generate.cpp, after the heads and the drafters are loaded, before the expert cache takes
// the free VRAM) when the model has a dense matrix of those types; a call before that opens it then (the heads' packing
// at load), and after it a call that needs it ends the engine with the reason.  Its copies of the file's state follow the
// engine's as for strata_iqx (iqx_lib.hpp).
#pragma once

#include "strata/kernels/native_mmvq.hpp"

#include <cstdint>
#include <string>

#define STRATA_MMVQX_ABI_VERSION 2   // (11/30: + kNative)

#if defined(_WIN32)
#define STRATA_MMVQX_LIB_NAME "strata_mmvqx.dll"
#else
#define STRATA_MMVQX_LIB_NAME "libstrata_mmvqx.so"
#endif

namespace strata::kernels {
/// the types whose dense kernels are strata_mmvqx's with the split (Q4_0 2, Q5_0 6, Q6_K 14, IQ4_NL 20, IQ4_XS 23, Q2_0 42)
constexpr bool mmvqx_type(int t) { return t == 2 || t == 6 || t == 14 || t == 20 || t == 23 || t == 42; }
/// QuantLab (11/27, R5): the dense types native_mmvq hands to iq_mmvq (strata_iqx's): Q5_1, the i-quants, the APR trellis
/// and bih3 - native_mmvq.cu's native_mmvq() dispatch (keep the two in step).  iq_mmvq_type is wider: every format
/// iq_mmvq CAN run, Q4_K / Q8_0 / ... included, which the engine runs with its own kernels.
constexpr bool iqx_dense_type(int t) {
    return t == 7 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29 || t == 144 || t == 145 || t == 146 ||
           (t >= 169 && t <= 174) || (t >= 182 && t <= 194);
}
/// the file-scope values native_mmvq.cu's namespace-scope initializers took (and its setters set) - both copies must agree
std::string native_mmvq_static_state();
/// At start: strata_mmvqx opened when `needed` (or kept open if a load opened it), and no open after this call.  Without
/// the split: true, nothing done.
bool native_mmvq_open_for_start(bool needed, std::string& err);
}  // namespace strata::kernels

// the engine's side (src/kernels/mmvqx_loader.cpp)
namespace strata::kernels::mmvqx_lib {
bool open_for_start(bool needed, std::string& err);
bool is_open();
enum Fn : int { kMmvq = 0, kF32 = 1, kNative = 2 };
/// native_<type>_mmvq (kMmvq: x is the q8_1 blocks) or native_<type>_f32 (kF32: x the floats, scratch their q8_1);
/// kNative (QuantLab 11/30, R5 on rb): native_mmvq() whole - its dense Tensor Core GEMV and MAX_NCOLS split with the
/// library's own start-up tune picks (x the q8_1 blocks, scratch unused)
void call(int fn, int ggml_type, const void* w, const void* x, void* scratch, float* y, int n_in, int n_out, int ncols,
          void* stream);
void il(int ggml_type, const void* w, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out, int ncols,
        void* stream);
bool il_supported(int ggml_type, int ncols, int n_out);
bool q6_pack(const void* weights, int n_in, int n_out, const char* what);
void q6_unpack(const void* weights);
std::string tune(const std::vector<MmvqTuneShape>& shapes, int max_cols, void* stream);
enum Key : int { kMultiExact = 1, kB6Rows = 2, kIlTune = 3, kIlPf = 4 };
void set_int(int key, int v);
}  // namespace strata::kernels::mmvqx_lib

extern "C" {
/// one shape of native_mmvq_tune across the libraries' interface (its weights by pointer)
struct StrataMmvqxShape {
    const char* name;
    int type, n_in, n_out, il_path;
    const void* const* weights;
    int n_weights;
};
typedef int (*strata_mmvqx_abi_fn)();
typedef const char* (*strata_mmvqx_build_fn)();
typedef int (*strata_mmvqx_init_fn)(int device);
typedef int (*strata_mmvqx_state_fn)(char* buf, int cap);
typedef void (*strata_mmvqx_set_fn)(int key, int v);
/// 0 = launched, else an error (the library prints it): the engine ends then, as the engine's own launch_check did
typedef int (*strata_mmvqx_call_fn)(int device, int fn, int ggml_type, const void* w, const void* x, void* scratch, float* y,
                                    int n_in, int n_out, int ncols, void* stream);
typedef int (*strata_mmvqx_il_fn)(int device, int ggml_type, const void* w, const void* x_q8_1, const void* x_il, float* y,
                                  int n_in, int n_out, int ncols, void* stream);
typedef int (*strata_mmvqx_il_supported_fn)(int device, int ggml_type, int ncols, int n_out);
typedef int (*strata_mmvqx_q6_pack_fn)(int device, const void* weights, int n_in, int n_out, const char* what);
typedef void (*strata_mmvqx_q6_unpack_fn)(int device, const void* weights);
/// native_mmvq_tune of these shapes into the library's own picks; its report into buf: the report's length
typedef void (*strata_mmvqx_pdl_hook_fn)(bool& (*scope)());   // the engine's pdl_scope (pdl.hpp)
typedef int (*strata_mmvqx_tune_fn)(int device, const StrataMmvqxShape* shapes, int n, int max_cols, void* stream, char* buf,
                                    int cap);
}
