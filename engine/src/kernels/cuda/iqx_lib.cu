// src/kernels/cuda/iqx_lib.cu - QuantLab (11/27, R5): strata_iqx's entry points (include/strata/kernels/iqx_lib.hpp).  The library
// is this file with iq_kernels.cu built with STRATA_IQX_LIB and strata_kernels' settings, the static CUDA runtime; each entry
// sets the caller's device in this library's runtime and runs the function the engine ran inside itself before the split,
// on the stream it is given.
#include "strata/kernels/iqx_lib.hpp"

#include "mmqf_build_id.h"     // the build's identity (CMake): a library of another build is refused
#include "tq_lut_registry.h"   // this library's own copies of the trellis codebook

#include <cuda_runtime.h>

#include <cstring>

#if defined(_WIN32)
#define STRATA_IQX_EXPORT extern "C" __declspec(dllexport)
#else
#define STRATA_IQX_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using namespace strata::kernels;

namespace {
inline void on(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device) (void) cudaSetDevice(device);
}
}  // namespace

STRATA_IQX_EXPORT int strata_iqx_abi() {
    return STRATA_IQX_ABI_VERSION * 100000 +
           (int) ((sizeof(NativeExpertLayout) + sizeof(NativeExpertExpdecParams)) % 100000);
}
STRATA_IQX_EXPORT const char* strata_iqx_build() { return STRATA_MMQF_BUILD_ID; }

// with CUDA_MODULE_LOADING=EAGER (the engine sets it before its first CUDA call) this loads every kernel here now
STRATA_IQX_EXPORT int strata_iqx_init(int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(nullptr);
    return (int) e;
}

STRATA_IQX_EXPORT int strata_iqx_state(char* buf, int cap) {
    const std::string s = iq_static_state();
    if (buf != nullptr && cap > 0) {
        const size_t n = s.size() < (size_t) cap - 1 ? s.size() : (size_t) cap - 1;
        std::memcpy(buf, s.data(), n);
        buf[n] = '\0';
    }
    return (int) s.size();
}

STRATA_IQX_EXPORT void strata_iqx_set(int key, int a, int b) {
    switch (key) {
    case iqx_lib::kOldKernels: iq_set_old_kernels(a != 0); break;
    case iqx_lib::kGroupedV1: native_grouped_set_v1(a != 0); break;
    case iqx_lib::kNibVariant: native_expert_nib_set_variant(a); break;
    case iqx_lib::kMode: native_expert_set_mode(a, b); break;
    case iqx_lib::kExpdec: native_expert_set_expdec(a); break;
    default: break;
    }
}

STRATA_IQX_EXPORT void strata_iqx_set_expdec(const NativeExpertExpdecParams* p) {
    if (p != nullptr) native_expert_set_expdec_params(*p);
}

STRATA_IQX_EXPORT void strata_iqx_grouped(int device, const NativeExpertLayout* L, const unsigned long long* grp_ptr,
                                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                          const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                          void* scratch, float* out, void* stream, int64_t grid_groups) {
    on(device);
    native_expert_grouped(*L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch, out,
                          stream, grid_groups);
}

STRATA_IQX_EXPORT void strata_iqx_mmvq(int device, int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out,
                                       int ncols, void* stream) {
    on(device);
    iq_mmvq(t, w, x_q8_1, y, n_in, n_out, ncols, stream);
}

STRATA_IQX_EXPORT int strata_iqx_nib_attr(int device, int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm) {
    on(device);
    return native_expert_nib_variant_attr(v, gu_type, regs, local_bytes, blocks_per_sm) ? 1 : 0;
}

STRATA_IQX_EXPORT int strata_iqx_lut(int device, const uint16_t* f16, const uint16_t* i8) {
    if (cudaSetDevice(device) != cudaSuccess) return -(int) cudaGetLastError();
    int copies = 0;
    for (::strata_tq_lut::Upload u : ::strata_tq_lut::uploads()) {
        const int rc = u(f16, i8);
        if (rc != 0) return -rc;
        ++copies;
    }
    const cudaError_t e = cudaDeviceSynchronize();
    return e != cudaSuccess ? -(int) e : copies;
}
