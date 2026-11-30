// src/kernels/cuda/grx_lib.cu - QuantLab (11/27 grx; 11/30 plan 2): strata_grx's entry points (include/strata/kernels/grx_lib.hpp).
// The library is this file with fused_gr.cu built with STRATA_GRX_LIB and strata_kernels' settings, the static CUDA runtime.  Each
// entry sets the caller's device in this library's runtime and runs the read the engine ran inside itself before the split, on the
// stream it is given.
#include "strata/kernels/grx_lib.hpp"

#include "mmqf_build_id.h"   // the build's identity (CMake): a library of another build is refused

#include <cuda_runtime.h>

#include <cstdio>
#include <string>

#if defined(_WIN32)
#define STRATA_GRX_EXPORT extern "C" __declspec(dllexport)
#else
#define STRATA_GRX_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using namespace strata::kernels;

namespace {
thread_local std::string tl_err;
inline void on(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device) (void) cudaSetDevice(device);
}
}  // namespace

STRATA_GRX_EXPORT int strata_grx_abi() { return STRATA_GRX_ABI_VERSION * 100000 + (int) (sizeof(FusedGrArgs) % 100000); }
STRATA_GRX_EXPORT const char* strata_grx_build() { return STRATA_MMQF_BUILD_ID; }
STRATA_GRX_EXPORT const char* strata_grx_error() { return tl_err.c_str(); }

// with CUDA_MODULE_LOADING=EAGER (the engine sets it before its first CUDA call) this loads every kernel here now
STRATA_GRX_EXPORT int strata_grx_init(int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(nullptr);
    if (e == cudaSuccess) grx_impl::init_device();   // (its kernels' settings the engine's start-up check made before the split)
    return (int) e;
}

STRATA_GRX_EXPORT void strata_grx_hook(grx_impl::ReadMultiFn read_multi, grx_impl::StampFn stamp, grx_impl::I8KeptFn i8_kept,
                                       grx_impl::Q8KeptFn q8_kept) {
    grx_impl::set_read_multi(read_multi);
    grx_impl::set_stamp(stamp);
    grx_impl::set_i8_kept(i8_kept);
    grx_impl::set_q8_kept(q8_kept);
}

STRATA_GRX_EXPORT int strata_grx_read(int device, int fn, const void* m, int m_bytes, float* scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0, int bw, int upw) {
    on(device);
    const int r = grx_impl::read(fn, m, m_bytes, scratch, stream, stamp_buf, stamp_i0, bw, upw);
    if (r == -2) tl_err = "strata_grx: the engine's GrMulti has another size (another engine build)";
    else if (r == -3) tl_err = "strata_grx: the engine did not hand over its kept int8 / Q8_0 kernels (strata_grx_hook)";
    else if (r < 0) tl_err = "strata_grx: not a read of this library (" + std::to_string(fn) + ")";
    return r;
}

STRATA_GRX_EXPORT void strata_grx_persist_init(int device) {
    on(device);
    fused_gr_persist_init();
}

STRATA_GRX_EXPORT int strata_grx_read_persist(int device, const void* a, int n_tok, void* stream) {
    on(device);
    return fused_gr_read_persist(static_cast<const FusedGrArgs*>(a), n_tok, stream) ? 1 : 0;
}

// the bench's setters, replayed by the engine when the library opens and passed on after
STRATA_GRX_EXPORT void strata_grx_set(int key, int value) {
    switch (key) {
    case grx_lib::kSetV3Pf: fused_gr_v3_pf(value); break;
    default: break;
    }
}

STRATA_GRX_EXPORT void strata_grx_v3_resources(int device) {
    on(device);
    fused_gr_v3_print_resources();
}
