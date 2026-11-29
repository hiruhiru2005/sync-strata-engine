// src/kernels/cuda/mmvqx_lib.cu - QuantLab (11/27, R5): strata_mmvqx's entry points (include/strata/kernels/mmvqx_lib.hpp).  The
// library is this file with native_mmvq.cu built with STRATA_MMVQX_LIB and strata_kernels' settings, the static CUDA
// runtime.  Each entry sets the caller's device in this library's runtime and runs the function the engine ran inside
// itself before the split, on the stream it is given; an exception does not cross the interface: its text is kept for
// strata_mmvqx_error and the entry returns -1 (the engine throws it again).
#include "strata/kernels/mmvqx_lib.hpp"

#include "mmqf_build_id.h"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define STRATA_MMVQX_EXPORT extern "C" __declspec(dllexport)
#else
#define STRATA_MMVQX_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// programmatic dependent launch (pdl.hpp) for this library's copy of native_mmvq.cu: pdl_scope() is the engine's (its
// verify window's recorder sets it on the thread that calls in here; strata_mmvqx_pdl_hook hands it over when the library
// opens), pdl_launch_ok the engine's code checking this library's kernels
namespace strata::kernels {
namespace {
bool& (*g_engine_pdl_scope)() = nullptr;
}
bool& pdl_scope() {
    if (g_engine_pdl_scope != nullptr) return g_engine_pdl_scope();
    static thread_local bool off = false;
    return off;
}
#include "pdl_launch_ok.inc"

// native_mmvq.cu's type dispatchers (native_mmvq, native_mmvq_weight_bytes) also name iq_kernels.cu's i-quant / trellis
// functions; this library is called for its own types only (the engine runs the others), so these are never reached here
void iq_mmvq(int ggml_type, const void*, const void*, float*, int, int, int, void*) {
    throw std::logic_error("strata_mmvqx: GGML type " + std::to_string(ggml_type) + " is not this library's");
}
size_t iq_row_bytes(int ggml_type, int64_t) noexcept {
    std::fprintf(stderr, "strata_mmvqx: iq_row_bytes of GGML type %d, not this library's\n", ggml_type);
    std::abort();
}
}  // namespace strata::kernels

using namespace strata::kernels;

namespace {
thread_local std::string tl_err;
inline void on(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device) (void) cudaSetDevice(device);
}
template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        tl_err = e.what();
    } catch (...) {
        tl_err = "an unknown error";
    }
    return -1;
}
int copy_out(const std::string& s, char* buf, int cap) {
    if (buf != nullptr && cap > 0) {
        const size_t n = s.size() < (size_t) cap - 1 ? s.size() : (size_t) cap - 1;
        std::memcpy(buf, s.data(), n);
        buf[n] = '\0';
    }
    return (int) s.size();
}
}  // namespace

STRATA_MMVQX_EXPORT int strata_mmvqx_abi() {
    return STRATA_MMVQX_ABI_VERSION * 100000 + (int) (sizeof(StrataMmvqxShape) % 100000);
}
STRATA_MMVQX_EXPORT const char* strata_mmvqx_build() { return STRATA_MMQF_BUILD_ID; }
STRATA_MMVQX_EXPORT const char* strata_mmvqx_error() { return tl_err.c_str(); }
STRATA_MMVQX_EXPORT void strata_mmvqx_pdl_hook(bool& (*scope)()) { g_engine_pdl_scope = scope; }

// with CUDA_MODULE_LOADING=EAGER (the engine sets it before its first CUDA call) this loads every kernel here now
STRATA_MMVQX_EXPORT int strata_mmvqx_init(int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(nullptr);
    return (int) e;
}

STRATA_MMVQX_EXPORT int strata_mmvqx_state(char* buf, int cap) { return copy_out(native_mmvq_static_state(), buf, cap); }

STRATA_MMVQX_EXPORT void strata_mmvqx_set(int key, int v) {
    switch (key) {
    case mmvqx_lib::kMultiExact: native_mmvq_set_multi_exact(v != 0); break;
    case mmvqx_lib::kB6Rows: native_mmvq_set_b6_rows(v); break;
    case mmvqx_lib::kIlTune: native_mmvq_il_tune(v); break;
    case mmvqx_lib::kIlPf: native_mmvq_il_pf(v); break;
    default: break;
    }
}

STRATA_MMVQX_EXPORT int strata_mmvqx_call(int device, int fn, int t, const void* w, const void* x, void* scratch, float* y,
                                          int n_in, int n_out, int ncols, void* stream) {
    on(device);
    return guarded([&] {
        const auto* xf = static_cast<const float*>(x);
        if (fn == mmvqx_lib::kNative) {   // QuantLab (11/30, R5 on rb): native_mmvq whole, this copy's tune picks
            if (!mmvqx_type(t)) throw std::invalid_argument("strata_mmvqx: not a type of this library");
            native_mmvq(t, w, x, y, n_in, n_out, ncols, stream);
            return;
        }
        switch (t) {
        case 2: fn == mmvqx_lib::kF32 ? native_q4_0_f32(w, xf, scratch, y, n_in, n_out, ncols, stream)
                                      : native_q4_0_mmvq(w, x, y, n_in, n_out, ncols, stream); break;
        case 6: fn == mmvqx_lib::kF32 ? native_q5_0_f32(w, xf, scratch, y, n_in, n_out, ncols, stream)
                                      : native_q5_0_mmvq(w, x, y, n_in, n_out, ncols, stream); break;
        case 14: fn == mmvqx_lib::kF32 ? native_q6_k_f32(w, xf, scratch, y, n_in, n_out, ncols, stream)
                                       : native_q6_k_mmvq(w, x, y, n_in, n_out, ncols, stream); break;
        case 20: fn == mmvqx_lib::kF32 ? native_iq4_nl_f32(w, xf, scratch, y, n_in, n_out, ncols, stream)
                                       : native_iq4_nl_mmvq(w, x, y, n_in, n_out, ncols, stream); break;
        case 23: fn == mmvqx_lib::kF32 ? native_iq4_xs_f32(w, xf, scratch, y, n_in, n_out, ncols, stream)
                                       : native_iq4_xs_mmvq(w, x, y, n_in, n_out, ncols, stream); break;
        case 42: fn == mmvqx_lib::kF32 ? native_q2_0_f32(w, xf, scratch, y, n_in, n_out, ncols, stream)
                                       : native_q2_0_mmvq(w, x, y, n_in, n_out, ncols, stream); break;
        default: throw std::invalid_argument("strata_mmvqx: not a type of this library");
        }
    });
}

STRATA_MMVQX_EXPORT int strata_mmvqx_il(int device, int t, const void* w, const void* x_q8_1, const void* x_il, float* y,
                                        int n_in, int n_out, int ncols, void* stream) {
    on(device);
    return guarded([&] { native_mmvq_il(t, w, x_q8_1, x_il, y, n_in, n_out, ncols, stream); });
}

STRATA_MMVQX_EXPORT int strata_mmvqx_il_supported(int device, int t, int ncols, int n_out) {
    on(device);
    return native_mmvq_il_supported(t, ncols, n_out) ? 1 : 0;
}

STRATA_MMVQX_EXPORT int strata_mmvqx_q6_pack(int device, const void* weights, int n_in, int n_out, const char* what) {
    on(device);
    return native_q6_k_pack(weights, n_in, n_out, what) ? 1 : 0;
}

STRATA_MMVQX_EXPORT void strata_mmvqx_q6_unpack(int device, const void* weights) {
    on(device);
    native_q6_k_unpack(weights);
}

STRATA_MMVQX_EXPORT int strata_mmvqx_tune(int device, const StrataMmvqxShape* shapes, int n, int max_cols, void* stream,
                                          char* buf, int cap) {
    on(device);
    std::vector<MmvqTuneShape> v;
    for (int i = 0; i < n; ++i) {
        MmvqTuneShape sh;
        sh.name = shapes[i].name != nullptr ? shapes[i].name : "";
        sh.type = shapes[i].type;
        sh.n_in = shapes[i].n_in;
        sh.n_out = shapes[i].n_out;
        sh.il_path = shapes[i].il_path != 0;
        sh.weights.assign(shapes[i].weights, shapes[i].weights + shapes[i].n_weights);
        v.push_back(std::move(sh));
    }
    std::string rep;
    if (guarded([&] { rep = native_mmvq_tune(v, max_cols, stream); }) != 0) return -1;
    return copy_out(rep, buf, cap);
}
