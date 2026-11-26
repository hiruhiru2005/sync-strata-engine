// src/kernels/kvc_loader.cpp - QuantLab (11/26, C5): opens strata_kvc (src/kernels/cuda/kvc_lib.cu, kvc_lib.hpp), the library
// with the chunked K/V's attention kernels, from the engine's own folder, and forwards a chunked state's calls to it.  CUDA
// builds only (STRATA_KVC_SPLIT): the engine's qsa_decode_attn.cu / qsa_prompt_attn.cu keep the flat pools' kernels alone.
// A chunked state with no usable library cannot be computed at all, so that ends the engine with the reason (the chunked
// K/V is opt-in: STRATA_QL_KV_CHUNKS=1).
#include "strata/kernels/kvc_lib.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::kernels::kvc_lib {
namespace {

extern "C" {
typedef int (*abi_fn)();
typedef int (*init_fn)(int);
typedef void (*step_fn)(int, const float*, const QsaAttnPools*, const int32_t*, const int32_t*, int64_t, const QsaShapes*,
                        float*, float*, void*);
typedef void (*batch_fn)(int, const float*, const QsaAttnPools*, const int32_t*, const int32_t*, int64_t, const QsaShapes*,
                         float*, float*, int64_t, void*);
typedef int (*slots_fn)(int, const float*, const QsaAttnSlotPools*, const int32_t*, const int32_t*, int64_t,
                        const QsaShapes*, float*, float*, int64_t, void*);
typedef void (*chunks_fn)(int, const float*, const QsaAttnPools*, const int32_t*, const int32_t*, int64_t, const QsaShapes*,
                          float*, int64_t, int, void*);
typedef void (*rows_fn)(int, const float*, const QsaAttnPoolsRows*, const int32_t*, const int32_t*, int64_t,
                        const QsaShapes*, float*, float*, int64_t, void*);
typedef int (*split_fn)(int, const float*, const QsaAttnPools*, const int32_t*, const int32_t*, int64_t, const QsaShapes*,
                        float*, uint64_t, float*, int64_t, void*);
typedef int (*prompt_fn)(int, const float*, const QsaAttnPools*, const int32_t*, const int32_t*, int64_t, const QsaShapes*,
                         float*, int64_t, void*);
}

struct Lib {
    void* h = nullptr;
    std::string path, err;
    init_fn init = nullptr;
    step_fn step = nullptr;
    batch_fn batch = nullptr;
    slots_fn slots = nullptr;
    chunks_fn chunks = nullptr;
    rows_fn rows = nullptr;
    split_fn split = nullptr;
    prompt_fn prompt = nullptr;
    bool started[64] = {};
};

std::string own_folder() {
#if defined(_WIN32)
    char p[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, MAX_PATH);
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1);
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1);
#endif
}

void* sym(void* h, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress((HMODULE) h, name));
#else
    return dlsym(h, name);
#endif
}

std::mutex g_mu;
Lib g_lib;
bool g_tried = false;

// under g_mu: the library opened once (its symbols and interface checked)
bool load_locked() {
    if (g_tried) return g_lib.h != nullptr && g_lib.err.empty();
    g_tried = true;
    g_lib.path = own_folder() + STRATA_KVC_LIB_NAME;
#if defined(_WIN32)
    g_lib.h = (void*) LoadLibraryA(g_lib.path.c_str());
#else
    g_lib.h = dlopen(g_lib.path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (g_lib.h == nullptr) {
        g_lib.err = std::string(STRATA_KVC_LIB_NAME) + " not found next to the engine";
        return false;
    }
    const auto abi = (abi_fn) sym(g_lib.h, "strata_kvc_abi");
    g_lib.init = (init_fn) sym(g_lib.h, "strata_kvc_init");
    g_lib.step = (step_fn) sym(g_lib.h, "strata_kvc_decode_attn_step");
    g_lib.batch = (batch_fn) sym(g_lib.h, "strata_kvc_decode_attn_batch");
    g_lib.slots = (slots_fn) sym(g_lib.h, "strata_kvc_decode_attn_slots");
    g_lib.chunks = (chunks_fn) sym(g_lib.h, "strata_kvc_decode_attn_chunks_only");
    g_lib.rows = (rows_fn) sym(g_lib.h, "strata_kvc_decode_attn_batch_rows");
    g_lib.split = (split_fn) sym(g_lib.h, "strata_kvc_decode_attn_split");
    g_lib.prompt = (prompt_fn) sym(g_lib.h, "strata_kvc_prompt_attn_batch");
    if (abi == nullptr || g_lib.init == nullptr || g_lib.step == nullptr || g_lib.batch == nullptr || g_lib.slots == nullptr ||
        g_lib.chunks == nullptr || g_lib.rows == nullptr || g_lib.split == nullptr || g_lib.prompt == nullptr ||
        abi() != kvc_lib::abi()) {
        g_lib.err = g_lib.path + " is from another engine version";
        return false;
    }
    return true;
}

// under g_mu: the library's runtime started on `device`
bool start_locked(int device, std::string& err) {
    if (!load_locked()) {
        err = g_lib.err;
        return false;
    }
    if (device < 0 || device >= 64) {
        err = "device " + std::to_string(device) + " out of range";
        return false;
    }
    if (g_lib.started[device]) return true;
    int cur = 0;
    (void) cudaGetDevice(&cur);
    const int e = g_lib.init(device);
    (void) cudaSetDevice(cur);
    if (e != 0) {
        err = g_lib.path + " did not start on GPU " + std::to_string(device) + " (CUDA error " + std::to_string(e) + ")";
        return false;
    }
    g_lib.started[device] = true;
    std::fprintf(stderr, "strata: QuantLab: the chunked K/V's attention kernels from %s (GPU %d)\n", g_lib.path.c_str(),
                 device);
    return true;
}

// the library for the current device, or the end of the engine with the reason
const Lib& use() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    std::string err;
    if (!start_locked(dev, err)) {
        std::fprintf(stderr, "strata: QuantLab: the chunked K/V (STRATA_QL_KV_CHUNKS=1) needs its attention kernels: %s\n",
                     err.c_str());
        std::exit(1);
    }
    return g_lib;
}

int cur_dev() {
    int d = 0;
    (void) cudaGetDevice(&d);
    return d;
}

}  // namespace

bool open(int device, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    return start_locked(device, err);
}

void decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap,
                      const QsaShapes& s, float* scratch, float* attn, void* stream) {
    use().step(cur_dev(), q, &pools, ids, step, cap, &s, scratch, attn, stream);
}
void decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    use().batch(cur_dev(), q, &pools, ids, steps, cap, &s, scratch, attn, n_q, stream);
}
bool decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                       int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    return use().slots(cur_dev(), q, &pools, ids, steps, cap, &s, scratch, attn, n_q, stream) != 0;
}
void decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                             int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk, void* stream) {
    use().chunks(cur_dev(), q, &pools, ids, steps, cap, &s, scratch, n_q, daily_chunk, stream);
}
void decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                            int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    use().rows(cur_dev(), q, &rows, ids, steps, cap, &s, scratch, attn, n_q, stream);
}
bool decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                       void* stream) {
    return use().split(cur_dev(), q, &pools, ids, steps, cap, &s, scratch, scratch_floats, attn, n_q, stream) != 0;
}
bool prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    return use().prompt(cur_dev(), q, &pools, ids, steps, cap, &s, attn, n_q, stream) != 0;
}

}  // namespace strata::kernels::kvc_lib
