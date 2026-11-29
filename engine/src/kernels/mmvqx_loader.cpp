// src/kernels/mmvqx_loader.cpp - QuantLab (11/27, R5): opens strata_mmvqx (include/strata/kernels/mmvqx_lib.hpp) for a model
// with a dense matrix of its types, keeps its state the engine's, and forwards native_mmvq.cu's moved calls to it on the
// current device.  An error the library caught comes back as the engine's exception (std::runtime_error, its text), where
// the engine's own copy of these kernels threw before the split.
#include "strata/kernels/mmvqx_lib.hpp"

#include "strata/core/lib_open.hpp"
#include "strata/kernels/pdl.hpp"
#include "mmqf_build_id.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::mmvqx_lib {
namespace {

extern "C" typedef const char* (*error_fn)();

struct Lib {
    bool ok = false;
    std::string path;
    strata_mmvqx_init_fn init = nullptr;
    strata_mmvqx_state_fn state = nullptr;
    strata_mmvqx_set_fn set = nullptr;
    strata_mmvqx_call_fn call = nullptr;
    strata_mmvqx_il_fn il = nullptr;
    strata_mmvqx_il_supported_fn il_supported = nullptr;
    strata_mmvqx_q6_pack_fn q6_pack = nullptr;
    strata_mmvqx_q6_unpack_fn q6_unpack = nullptr;
    strata_mmvqx_tune_fn tune = nullptr;
    error_fn error = nullptr;
};

std::mutex g_mu;
Lib g_lib;
bool g_tried = false;
std::string g_err;
std::atomic<bool> g_sealed{false};
std::atomic<bool> g_open{false};
std::vector<std::pair<int, int>> g_sets;   // the setters' calls so far, replayed into the library when it opens

int cur_dev() {
    int d = 0;
    (void) cudaGetDevice(&d);
    return d;
}

// QuantLab (11/27): STRATA_KSPLIT_STRICT=1 - a call the start's decision did not foresee ends the engine (as before);
// STRATA_KSPLIT_TEST_LATE=1 - the start's decision opens nothing, so the first call opens the library late (a test)
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}
bool strict() { static const bool s = env_on("STRATA_KSPLIT_STRICT"); return s; }
bool test_late() { static const bool s = env_on("STRATA_KSPLIT_TEST_LATE"); return s; }

bool open_locked() {
    if (g_tried) return g_lib.ok;
    g_tried = true;
    namespace lo = strata::core::lib_open;
    g_lib.path = lo::own_folder() + STRATA_MMVQX_LIB_NAME;
    void* h = lo::open(g_lib.path);
    if (h == nullptr) {
        g_err = std::string(STRATA_MMVQX_LIB_NAME) + " (the dense kernels of Q4_0 / Q5_0 / IQ4_NL / Q6_K / IQ4_XS / Q2_0) not found "
                "next to the engine";
        return false;
    }
    const auto abi = (strata_mmvqx_abi_fn) lo::sym(h, "strata_mmvqx_abi");
    const auto build = (strata_mmvqx_build_fn) lo::sym(h, "strata_mmvqx_build");
    g_lib.init = (strata_mmvqx_init_fn) lo::sym(h, "strata_mmvqx_init");
    g_lib.state = (strata_mmvqx_state_fn) lo::sym(h, "strata_mmvqx_state");
    g_lib.set = (strata_mmvqx_set_fn) lo::sym(h, "strata_mmvqx_set");
    g_lib.call = (strata_mmvqx_call_fn) lo::sym(h, "strata_mmvqx_call");
    g_lib.il = (strata_mmvqx_il_fn) lo::sym(h, "strata_mmvqx_il");
    g_lib.il_supported = (strata_mmvqx_il_supported_fn) lo::sym(h, "strata_mmvqx_il_supported");
    g_lib.q6_pack = (strata_mmvqx_q6_pack_fn) lo::sym(h, "strata_mmvqx_q6_pack");
    g_lib.q6_unpack = (strata_mmvqx_q6_unpack_fn) lo::sym(h, "strata_mmvqx_q6_unpack");
    g_lib.tune = (strata_mmvqx_tune_fn) lo::sym(h, "strata_mmvqx_tune");
    g_lib.error = (error_fn) lo::sym(h, "strata_mmvqx_error");
    const auto pdl_hook = (strata_mmvqx_pdl_hook_fn) lo::sym(h, "strata_mmvqx_pdl_hook");
    if (abi == nullptr || build == nullptr || g_lib.init == nullptr || g_lib.state == nullptr || g_lib.set == nullptr ||
        g_lib.call == nullptr || g_lib.il == nullptr || g_lib.il_supported == nullptr || g_lib.q6_pack == nullptr ||
        g_lib.q6_unpack == nullptr || g_lib.tune == nullptr || g_lib.error == nullptr || pdl_hook == nullptr ||
        abi() != STRATA_MMVQX_ABI_VERSION * 100000 + (int) (sizeof(StrataMmvqxShape) % 100000) ||
        std::strcmp(build(), STRATA_MMQF_BUILD_ID) != 0) {
        g_err = g_lib.path + " is from another engine build";
        return false;
    }
    pdl_hook(&strata::kernels::pdl_scope);   // its launch_pdl follows the engine's verify window
    for (const auto& [k, v] : g_sets) g_lib.set(k, v);
    std::vector<char> buf(4096);
    const int n = g_lib.state(buf.data(), (int) buf.size());
    const std::string mine = strata::kernels::native_mmvq_static_state();
    if (n < 0 || std::string(buf.data()) != mine) {
        g_err = g_lib.path + ": its settings differ from the engine's (" + std::string(buf.data()) + " vs " + mine +
                "): an environment switch changed after the engine started";
        return false;
    }
    int devs = 0;
    const int cur = cur_dev();
    if (cudaGetDeviceCount(&devs) != cudaSuccess) devs = 0;
    for (int d = 0; d < devs; ++d) {
        const int e = g_lib.init(d);
        if (e != 0) {
            (void) cudaSetDevice(cur);
            g_err = g_lib.path + " did not start on GPU " + std::to_string(d) + " (CUDA error " + std::to_string(e) + ")";
            return false;
        }
    }
    (void) cudaSetDevice(cur);
    g_lib.ok = true;
    g_open.store(true, std::memory_order_release);
    return true;
}

// QuantLab (11/27): a call after the start's decision that needs the library: opened here (unless STRATA_KSPLIT_STRICT=1),
// this thread's stream capture relaxed meanwhile (another thread may be recording a window's graph), and said once.  Its
// kernels take VRAM after the expert cache was sized: the reserve pays it.
const Lib& lib(const char* what, int type) {
    if (g_open.load(std::memory_order_acquire)) return g_lib;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_lib.ok) return g_lib;
    const bool sealed = g_sealed.load(std::memory_order_acquire);
    if (sealed && strict()) {
        std::fprintf(stderr, "strata: %s (GGML type %d) needs %s, which was not opened at start (STRATA_KERNEL_SPLIT: the "
                             "model's dense matrices did not ask for it; STRATA_KSPLIT_STRICT=1)\n", what, type,
                     STRATA_MMVQX_LIB_NAME);
        std::exit(1);
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (sealed) (void) cudaThreadExchangeStreamCaptureMode(&mode);
    const bool ok = open_locked();
    if (sealed) (void) cudaThreadExchangeStreamCaptureMode(&mode);
    if (!ok) {
        std::fprintf(stderr, "strata: %s (GGML type %d): %s\n", what, type, g_err.c_str());
        std::exit(1);
    }
    if (sealed)
        std::fprintf(stderr, "strata: QuantLab: the R5 decision missed %s (GGML type %d): %s opened late, its kernels took "
                             "VRAM after the expert cache was sized (the reserve)\n", what, type, g_lib.path.c_str());
    return g_lib;
}

void rethrow(const Lib& L, int rc) {
    if (rc != 0) throw std::runtime_error(L.error != nullptr ? L.error() : "strata_mmvqx: an error");
}

}  // namespace

bool open_for_start(bool needed, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (needed && test_late() && !g_lib.ok) {
        std::fprintf(stderr, "strata: QuantLab STRATA_KSPLIT_TEST_LATE=1: %s not opened at start (a test of the late open)\n",
                     STRATA_MMVQX_LIB_NAME);
        needed = false;
    }
    if (needed && !open_locked()) {
        err = g_err;
        return false;
    }
    if (g_lib.ok) std::fprintf(stderr, "strata: the dense kernels of Q4_0 / Q5_0 / IQ4_NL / Q6_K / IQ4_XS / Q2_0 from %s\n",
                               g_lib.path.c_str());
    g_sealed.store(true, std::memory_order_release);
    return true;
}

bool is_open() { return g_open.load(std::memory_order_acquire); }

void call(int fn, int t, const void* w, const void* x, void* scratch, float* y, int n_in, int n_out, int ncols, void* stream) {
    const Lib& L = lib("a dense matrix", t);
    rethrow(L, L.call(cur_dev(), fn, t, w, x, scratch, y, n_in, n_out, ncols, stream));
}

void il(int t, const void* w, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out, int ncols, void* stream) {
    const Lib& L = lib("native_mmvq_il", t);
    rethrow(L, L.il(cur_dev(), t, w, x_q8_1, x_il, y, n_in, n_out, ncols, stream));
}

bool il_supported(int t, int ncols, int n_out) {
    const Lib& L = lib("native_mmvq_il_supported", t);
    return L.il_supported(cur_dev(), t, ncols, n_out) != 0;
}

bool q6_pack(const void* weights, int n_in, int n_out, const char* what) {
    const Lib& L = lib("native_q6_k_pack", 14);
    return L.q6_pack(cur_dev(), weights, n_in, n_out, what) != 0;
}

void q6_unpack(const void* weights) {
    if (!is_open()) return;   // nothing was packed in a library that never opened (the heads unpack whatever their type)
    g_lib.q6_unpack(cur_dev(), weights);
}

std::string tune(const std::vector<MmvqTuneShape>& shapes, int max_cols, void* stream) {
    const Lib& L = lib("STRATA_MMVQ_TUNE", shapes.empty() ? -1 : shapes.front().type);
    std::vector<std::vector<const void*>> ws;
    std::vector<StrataMmvqxShape> v;
    ws.reserve(shapes.size());
    for (const auto& sh : shapes) {
        ws.push_back(sh.weights);
        v.push_back(StrataMmvqxShape{sh.name.c_str(), sh.type, sh.n_in, sh.n_out, sh.il_path ? 1 : 0, ws.back().data(),
                                     (int) ws.back().size()});
    }
    std::vector<char> buf(1 << 16);
    const int n = L.tune(cur_dev(), v.data(), (int) v.size(), max_cols, stream, buf.data(), (int) buf.size());
    rethrow(L, n < 0 ? -1 : 0);
    return std::string(buf.data());
}

void set_int(int key, int v) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_sets.emplace_back(key, v);
    if (g_lib.ok) g_lib.set(key, v);
}

}  // namespace strata::kernels::mmvqx_lib
