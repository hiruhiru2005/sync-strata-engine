// src/kernels/iqx_loader.cpp - QuantLab (11/27, R5): opens strata_iqx (include/strata/kernels/iqx_lib.hpp) at start when the model
// needs it, keeps its state the engine's, and forwards iq_kernels.cu's moved calls to it on the current device.
#include "strata/kernels/iqx_lib.hpp"

#include "strata/core/lib_open.hpp"
#include "mmqf_build_id.h"
#include "tq_lut_registry.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::iqx_lib {
namespace {

struct Lib {
    bool ok = false;
    std::string path;
    strata_iqx_init_fn init = nullptr;
    strata_iqx_state_fn state = nullptr;
    strata_iqx_set_fn set = nullptr;
    strata_iqx_set_expdec_fn set_expdec = nullptr;
    strata_iqx_grouped_fn grouped = nullptr;
    strata_iqx_mmvq_fn mmvq = nullptr;
    strata_iqx_nib_attr_fn nib_attr = nullptr;
    strata_iqx_lut_fn lut = nullptr;
};

std::mutex g_mu;
Lib g_lib;
bool g_tried = false;
std::string g_err;
std::atomic<bool> g_sealed{false};
std::atomic<bool> g_open{false};   // g_lib.ok, published for the calls' fast path
// the setters' calls so far, replayed into the library when it opens
std::vector<std::pair<int, std::pair<int, int>>> g_sets;
bool g_have_expdec = false;
NativeExpertExpdecParams g_expdec{};
// the codebook as tq_lut_device_upload wrote it (the registry entry below), for the library opened after it
bool g_lut_set = false;
int g_lut_dev = 0;
std::vector<uint16_t> g_lut_f16, g_lut_i8;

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

// under g_mu: opened once, its state checked, started on every visible GPU, the setters and the codebook replayed
bool open_locked() {
    if (g_tried) return g_lib.ok;
    g_tried = true;
    namespace lo = strata::core::lib_open;
    g_lib.path = lo::own_folder() + STRATA_IQX_LIB_NAME;
    void* h = lo::open(g_lib.path);
    if (h == nullptr) {
        g_err = std::string(STRATA_IQX_LIB_NAME) + " (the GGUF formats' expert and dense kernels) not found next to the engine";
        return false;
    }
    const auto abi = (strata_iqx_abi_fn) lo::sym(h, "strata_iqx_abi");
    const auto build = (strata_iqx_build_fn) lo::sym(h, "strata_iqx_build");
    g_lib.init = (strata_iqx_init_fn) lo::sym(h, "strata_iqx_init");
    g_lib.state = (strata_iqx_state_fn) lo::sym(h, "strata_iqx_state");
    g_lib.set = (strata_iqx_set_fn) lo::sym(h, "strata_iqx_set");
    g_lib.set_expdec = (strata_iqx_set_expdec_fn) lo::sym(h, "strata_iqx_set_expdec");
    g_lib.grouped = (strata_iqx_grouped_fn) lo::sym(h, "strata_iqx_grouped");
    g_lib.mmvq = (strata_iqx_mmvq_fn) lo::sym(h, "strata_iqx_mmvq");
    g_lib.nib_attr = (strata_iqx_nib_attr_fn) lo::sym(h, "strata_iqx_nib_attr");
    g_lib.lut = (strata_iqx_lut_fn) lo::sym(h, "strata_iqx_lut");
    const int want = STRATA_IQX_ABI_VERSION * 100000 +
                     (int) ((sizeof(NativeExpertLayout) + sizeof(NativeExpertExpdecParams)) % 100000);
    if (abi == nullptr || build == nullptr || g_lib.init == nullptr || g_lib.state == nullptr || g_lib.set == nullptr ||
        g_lib.set_expdec == nullptr || g_lib.grouped == nullptr || g_lib.mmvq == nullptr || g_lib.nib_attr == nullptr ||
        g_lib.lut == nullptr || abi() != want || std::strcmp(build(), STRATA_MMQF_BUILD_ID) != 0) {
        g_err = g_lib.path + " is from another engine build";
        return false;
    }
    // the setters' calls so far first, then the values its namespace-scope initializers read from the environment: the
    // engine's (read before main, and set since) must be theirs (read when it opened, and the same calls replayed) - a
    // switch set in between would make the two copies behave differently
    for (const auto& [k, ab] : g_sets) g_lib.set(k, ab.first, ab.second);
    if (g_have_expdec) g_lib.set_expdec(&g_expdec);
    std::vector<char> buf(4096);
    const int n = g_lib.state(buf.data(), (int) buf.size());
    const std::string mine = iq_static_state();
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
    if (g_lut_set) {
        if (const int rc = g_lib.lut(g_lut_dev, g_lut_f16.data(), g_lut_i8.data()); rc < 0) {
            (void) cudaSetDevice(cur);
            g_err = g_lib.path + ": the trellis codebook: CUDA error " + std::to_string(-rc);
            return false;
        }
    }
    (void) cudaSetDevice(cur);
    g_lib.ok = true;
    g_open.store(true, std::memory_order_release);
    return true;
}

// QuantLab (11/27): a call after the start's decision that needs the library: opened here (unless STRATA_KSPLIT_STRICT=1),
// this thread's stream capture relaxed meanwhile (another thread may be recording a window's graph: the library's start must
// not end that capture), and said once.  Its kernels take VRAM after the expert cache was sized: the reserve pays it.
const Lib& lib(const char* what, int type) {
    if (g_open.load(std::memory_order_acquire)) return g_lib;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_lib.ok) return g_lib;
    const bool sealed = g_sealed.load(std::memory_order_acquire);
    if (sealed && strict()) {
        std::fprintf(stderr, "strata: %s (GGML type %d) needs %s, which was not opened at start (STRATA_KERNEL_SPLIT: the "
                             "model's formats did not ask for it; STRATA_KSPLIT_STRICT=1)\n", what, type, STRATA_IQX_LIB_NAME);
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

// tq_lut_device_upload writes the codebook into every registered copy: this one keeps it for the library opened later and
// writes it into the open one, on the device it is written on
int lut_upload(const uint16_t* f16, const uint16_t* i8) {
    if (f16 == nullptr || i8 == nullptr) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    g_lut_set = true;
    g_lut_dev = cur_dev();
    g_lut_f16.assign(f16, f16 + 4096);
    g_lut_i8.assign(i8, i8 + 2048);
    if (g_lib.ok) {
        const int rc = g_lib.lut(g_lut_dev, f16, i8);
        (void) cudaSetDevice(g_lut_dev);
        if (rc < 0) return -rc;
    }
    return 0;
}
const ::strata_tq_lut::Register g_lut_register(lut_upload);

}  // namespace

bool split_build() { return true; }

bool open_for_start(bool needed, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (needed && test_late() && !g_lib.ok) {
        std::fprintf(stderr, "strata: QuantLab STRATA_KSPLIT_TEST_LATE=1: %s not opened at start (a test of the late open)\n",
                     STRATA_IQX_LIB_NAME);
        needed = false;
    }
    if (needed && !open_locked()) {
        err = g_err;
        return false;
    }
    if (needed) std::fprintf(stderr, "strata: the GGUF formats' expert and dense kernels from %s\n", g_lib.path.c_str());
    g_sealed.store(true, std::memory_order_release);
    return true;
}

void grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
             const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
             void* scratch, float* out, void* stream, int64_t grid_groups) {
    lib("native_expert_grouped", L.gu_type).grouped(cur_dev(), &L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                                         x_q8_1, scratch, out, stream, grid_groups);
}

void mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    lib("iq_mmvq", t).mmvq(cur_dev(), t, w, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool nib_variant_attr(int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm) {
    return lib("native_expert_nib_variant_attr", gu_type).nib_attr(cur_dev(), v, gu_type, regs, local_bytes, blocks_per_sm) != 0;
}

void set_int(int key, int a, int b) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_sets.emplace_back(key, std::make_pair(a, b));
    if (g_lib.ok) g_lib.set(key, a, b);
}

void set_expdec_params(const NativeExpertExpdecParams& p) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_have_expdec = true;
    g_expdec = p;
    if (g_lib.ok) g_lib.set_expdec(&p);
}

}  // namespace strata::kernels::iqx_lib
