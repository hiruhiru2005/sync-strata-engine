// src/kernels/grx_loader.cpp - QuantLab (11/27 grx; 11/30 plan 2): opens strata_grx (include/strata/kernels/grx_lib.hpp) when the
// start's decision asks for it, and forwards fused_gr.cu's moved reads to it on the current device.  A read before the decision
// (the int8 read's start-up timing on a card below sm_80, for upstream's read it compares) opens it then, and the decision's
// start-up line says so; a read after the decision that it did not foresee opens it then (unless STRATA_KSPLIT_STRICT=1) and
// says so.  An error in the library ends the engine with its text, where the engine's own copy of these reads ended it before.
#include "strata/kernels/grx_lib.hpp"

#include "strata/core/lib_open.hpp"
#include "strata/kernels/verify_kernels.hpp"   // gpu_stamp (handed to the library)
#include "mmqf_build_id.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::grx_lib {
namespace {

struct Lib {
    bool ok = false;
    std::string path;
    strata_grx_error_fn error = nullptr;
    strata_grx_init_fn init = nullptr;
    strata_grx_read_fn read = nullptr;
    strata_grx_persist_init_fn persist_init = nullptr;
    strata_grx_read_persist_fn read_persist = nullptr;
    strata_grx_set_fn set = nullptr;
    strata_grx_v3_resources_fn v3_resources = nullptr;
};

std::mutex g_mu;
Lib g_lib;
bool g_tried = false;
std::string g_err;
std::string g_early;   // what opened it before the start's decision (the start-up timing), for the decision's line
std::atomic<bool> g_sealed{false};
std::atomic<bool> g_open{false};   // g_lib.ok, published for the reads' fast path
std::vector<std::pair<int, int>> g_sets;   // the bench's setters so far, replayed into the library when it opens

int cur_dev() {
    int d = 0;
    (void) cudaGetDevice(&d);
    return d;
}
// STRATA_KSPLIT_STRICT=1: a read the start's decision did not foresee ends the engine; STRATA_KSPLIT_TEST_LATE=1: the start's
// decision opens nothing, so the first read opens the library late (a test) - R5's switches (iqx_loader.cpp)
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}
bool strict() { static const bool s = env_on("STRATA_KSPLIT_STRICT"); return s; }
bool test_late() { static const bool s = env_on("STRATA_KSPLIT_TEST_LATE"); return s; }

// under g_mu: opened once, its build checked, the engine's kept kernels / default read / stamps handed over, started on every
// visible GPU, the bench's setters replayed
bool open_locked() {
    if (g_tried) return g_lib.ok;
    g_tried = true;
    namespace lo = strata::core::lib_open;
    g_lib.path = lo::own_folder() + STRATA_GRX_LIB_NAME;
    void* h = lo::open(g_lib.path);
    if (h == nullptr) {
        g_err = std::string(STRATA_GRX_LIB_NAME) + " (the hyper-connection read's other forms) not found next to the engine";
        return false;
    }
    const auto abi = (strata_grx_abi_fn) lo::sym(h, "strata_grx_abi");
    const auto build = (strata_grx_build_fn) lo::sym(h, "strata_grx_build");
    g_lib.error = (strata_grx_error_fn) lo::sym(h, "strata_grx_error");
    g_lib.init = (strata_grx_init_fn) lo::sym(h, "strata_grx_init");
    g_lib.read = (strata_grx_read_fn) lo::sym(h, "strata_grx_read");
    g_lib.persist_init = (strata_grx_persist_init_fn) lo::sym(h, "strata_grx_persist_init");
    g_lib.read_persist = (strata_grx_read_persist_fn) lo::sym(h, "strata_grx_read_persist");
    g_lib.set = (strata_grx_set_fn) lo::sym(h, "strata_grx_set");
    g_lib.v3_resources = (strata_grx_v3_resources_fn) lo::sym(h, "strata_grx_v3_resources");
    const auto hook = (strata_grx_hook_fn) lo::sym(h, "strata_grx_hook");
    if (abi == nullptr || build == nullptr || g_lib.error == nullptr || g_lib.init == nullptr || g_lib.read == nullptr ||
        g_lib.persist_init == nullptr || g_lib.read_persist == nullptr || g_lib.set == nullptr || g_lib.v3_resources == nullptr ||
        hook == nullptr || abi() != STRATA_GRX_ABI_VERSION * 100000 + (int) (sizeof(FusedGrArgs) % 100000) ||
        std::strcmp(build(), STRATA_MMQF_BUILD_ID) != 0) {
        g_err = g_lib.path + " is from another engine build";
        return false;
    }
    // its persistent kernel's check reads the engine's default read; its timing stamps and the int8 / Q8_0 kernels the engine
    // keeps are the engine's (the library holds none of the engine's kernels)
    hook(&strata::kernels::fused_gr_read_multi, &strata::kernels::gpu_stamp, &strata::kernels::grx_lib::i8_kept,
         &strata::kernels::grx_lib::q8_kept);
    for (const auto& [k, v] : g_sets) g_lib.set(k, v);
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

// a read that needs the library: opened here.  Before the start's decision (the start-up timing) quietly - the decision's line
// names it; after it (unless STRATA_KSPLIT_STRICT=1) with this thread's stream capture relaxed meanwhile (another thread may be
// recording a window's graph), and said once: its kernels take VRAM after the expert cache was sized, the reserve pays it.
const Lib& lib(const char* what) {
    if (g_open.load(std::memory_order_acquire)) return g_lib;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_lib.ok) return g_lib;
    const bool sealed = g_sealed.load(std::memory_order_acquire);
    if (sealed && strict()) {
        std::fprintf(stderr, "strata: the hyper-connection read %s needs %s, which was not opened at start (STRATA_KERNEL_SPLIT: "
                             "the settings did not ask for it; STRATA_KSPLIT_STRICT=1)\n", what, STRATA_GRX_LIB_NAME);
        std::exit(1);
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (sealed) (void) cudaThreadExchangeStreamCaptureMode(&mode);
    const bool ok = open_locked();
    if (sealed) (void) cudaThreadExchangeStreamCaptureMode(&mode);
    if (!ok) {
        std::fprintf(stderr, "strata: the hyper-connection read %s: %s\n", what, g_err.c_str());
        std::exit(1);
    }
    if (sealed)
        std::fprintf(stderr, "strata: QuantLab: the R5 decision missed the hyper-connection read %s: %s opened late, its "
                             "kernels took VRAM after the expert cache was sized (the reserve)\n", what, g_lib.path.c_str());
    else if (g_early.empty())
        g_early = what;
    return g_lib;
}

}  // namespace

bool open_for_start(bool needed, const std::string& what, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (needed && test_late() && !g_lib.ok) {
        std::fprintf(stderr, "strata: QuantLab STRATA_KSPLIT_TEST_LATE=1: %s not opened at start (a test of the late open)\n",
                     STRATA_GRX_LIB_NAME);
        needed = false;
    }
    if (needed && !open_locked()) {
        err = g_err;
        return false;
    }
    if (g_lib.ok) {
        std::string why = what.empty() ? std::string("other forms") : what;
        if (!g_early.empty()) why += " (opened before this by the read " + g_early + ")";
        std::fprintf(stderr, "strata: the hyper-connection read's %s from %s\n", why.c_str(), g_lib.path.c_str());
    }
    g_sealed.store(true, std::memory_order_release);
    return true;
}

bool is_open() { return g_open.load(std::memory_order_acquire); }

int read(int fn, const void* m, int m_bytes, float* scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0, int bw,
         int upw) {
    const Lib& L = lib(fn == kV3   ? "(the v3 read, STRATA_GR_V3)"
                       : fn == kQ8 ? "(upstream's Q8_0 read other than its sm_80+ default: STRATA_HC_Q8_TC, or a card below sm_80)"
                                   : "(an int8 form, STRATA_QL_HC_BW / _PF / _INFO)");
    const int r = L.read(cur_dev(), fn, m, m_bytes, scratch, stream, stamp_buf, stamp_i0, bw, upw);
    if (r < 0) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", L.error());
        std::exit(1);
    }
    return r;
}

void persist_init() { lib("(the persistent kernel, STRATA_HC_PERSIST)").persist_init(cur_dev()); }

bool read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    return lib("(the persistent kernel, STRATA_HC_PERSIST)").read_persist(cur_dev(), a, n_tok, stream) != 0;
}

void set_int(int key, int value) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_sets.emplace_back(key, value);
    if (g_lib.ok) g_lib.set(key, value);
}

void v3_print_resources() { lib("(the bench's v3 resource lines)").v3_resources(cur_dev()); }

}  // namespace strata::kernels::grx_lib
