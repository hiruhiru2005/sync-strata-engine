// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
// QuantLab (11/24) STRATA_QL_CVEC2: the second direction's tables (empty host copies = none, nothing launched); 11/25: the
// thresholds of the one-sided form (g_tau2_host empty = the projection; the device table then holds zeros, unused)
struct DevTables2 { float* dir = nullptr; float* s = nullptr; float* tau = nullptr; };
DevTables2 g_dev2[kDevices];
// QuantLab (11/25) the projection form of the second direction runs inside cvec_kernel (fused: the same read takes both dots,
// one write takes both out); STRATA_QL_CVEC2_SPLIT=1 at cvec2_upload keeps its own kernel after the first's (as 11/24)
bool g_cvec2_split = false;
std::vector<float> g_dir2_host, g_s2_host, g_tau2_host;
bool upload2_here(std::string& err) {
    if (g_dir2_host.empty()) return true;
    DevTables2& t = g_dev2[cur_device()];
    if (t.dir != nullptr) return true;
    std::vector<float> tau = g_tau2_host.empty() ? std::vector<float>(g_s2_host.size(), 0.0f) : g_tau2_host;
    if (cudaMalloc(&t.dir, g_dir2_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s2_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.tau, tau.size() * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir2_host.data(), g_dir2_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s2_host.data(), g_s2_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.tau, tau.data(), tau.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector 2: device allocation failed";
        // QuantLab (11/26, review #4): what was allocated before the failure is freed (it was left behind)
        if (t.dir != nullptr) cudaFree(t.dir);
        if (t.s != nullptr) cudaFree(t.s);
        if (t.tau != nullptr) cudaFree(t.tau);
        cudaGetLastError();
        t = DevTables2{};
        return false;
    }
    return true;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return upload2_here(err);
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return upload2_here(err);
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update.
// QuantLab (11/25) with dir2 (STRATA_QL_CVEC2's projection form, fused; nullptr = none, split or one-sided) the same read also
// takes h . u_l and the update takes both out, h <- h - s (h.v) v - s2 (h.u) u (u is made orthogonal to v at load, so this is
// the two projections one after the other up to rounding).  Without it every instruction of the single direction is as before.
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write, const float* __restrict__ dir2, const float* __restrict__ s2_l) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float s2 = dir2 != nullptr ? s2_l[layer] : 0.0f;
    const bool two = steer && mode == 0 && s2 != 0.0f;   // uniform over the block
    const float* v = dir + layer * n;
    const float* u = two ? dir2 + layer * n : nullptr;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f, dot2 = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
            if (two) dot2 = fmaf(xv, u[d], dot2);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
        __shared__ float part2[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (two) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot2 += __shfl_xor_sync(0xffffffffu, dot2, o);
        }
        if ((threadIdx.x & 31) == 0) {
            part[threadIdx.x >> 5] = dot;
            if (two) part2[threadIdx.x >> 5] = dot2;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
            if (two) {
                float p2 = threadIdx.x < THREADS / 32 ? part2[threadIdx.x] : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p2 += __shfl_xor_sync(0xffffffffu, p2, o);
                if (threadIdx.x == 0) part2[0] = p2;
            }
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
        if (two) dot2 = part2[0] * s2;   // s2 (h . u)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            if (two) xv = fmaf(-dot2, u[d], xv);
            r[d] = xv;
        }
    }
}

// QuantLab (11/24) STRATA_QL_CVEC2: the second direction, after cvec_kernel on the same stack (any pending write is done by
// then): one block per (stream, token), h <- h - s2 (h . u) u where the first steers this layer and the request is on
__global__ void cvec2_kernel(float* __restrict__ R, const float* __restrict__ dir2, const float* __restrict__ s2_l,
                             const float* __restrict__ s_l, const int* __restrict__ on, int64_t layer, int n, int64_t r_ld) {
    const float s2 = s2_l[layer];
    if (*on == 0 || s_l[layer] == 0.0f || s2 == 0.0f) return;   // uniform over the block
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float* u = dir2 + layer * n;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            x[k] = r[d];
            dot = fmaf(x[k], u[d], dot);
        }
    }
    __shared__ float part[THREADS / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) part[0] = p;
    }
    __syncthreads();
    dot = part[0] * s2;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) r[d] = fmaf(-dot, u[d], x[k]);
    }
}

// QuantLab (11/25) the one-sided form of the second direction: one block per token (all its hc streams), after cvec_kernel:
// e = max(0, mean_c (h_c . u) - tau); h_c <- h_c - e u for every stream.  A token at or below tau is not written at all.
__global__ void cvec2c_kernel(float* __restrict__ R, const float* __restrict__ dir2, const float* __restrict__ s2_l,
                              const float* __restrict__ tau2, const float* __restrict__ s_l, const int* __restrict__ on,
                              int64_t layer, int n, int hc, int64_t r_ld) {
    if (*on == 0 || s_l[layer] == 0.0f || s2_l[layer] == 0.0f) return;   // uniform over the block
    const int64_t t = blockIdx.y;
    float* base = R + t * r_ld;
    const float* u = dir2 + layer * n;
    float dot = 0.0f;   // this thread's share of sum_c (h_c . u)
    for (int c = 0; c < hc; ++c) {
        const float* r = base + (int64_t) c * n;
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) dot = fmaf(r[d], u[d], dot);
        }
    }
    __shared__ float part[THREADS / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) part[0] = p;
    }
    __syncthreads();
    const float e = part[0] / (float) hc - tau2[layer];
    if (!(e > 0.0f)) return;   // uniform over the block (part[0] is shared)
    for (int c = 0; c < hc; ++c) {
        float* r = base + (int64_t) c * n;
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) r[d] = fmaf(-e, u[d], r[d]);
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        cudaMemcpy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.loaded()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) return false;
    *dir = t.dir; *s = t.s; *on = t.on;
    return true;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    const bool has2 = !g_dir2_host.empty() && g_cvec.mode == 0;   // QuantLab (11/24) STRATA_QL_CVEC2: only when loaded
    const DevTables2& t2 = g_dev2[cur_device()];
    if (has2 && t2.dir == nullptr) throw std::runtime_error("cvec_apply: the second direction is not on this device (cvec_replicate)");
    const bool fused2 = has2 && g_tau2_host.empty() && !g_cvec2_split;   // 11/25: the projection form inside the first's kernel
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0, fused2 ? t2.dir : nullptr,
                                                            fused2 ? t2.s : nullptr);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
    if (!has2 || fused2) return;
    if (!g_tau2_host.empty())   // QuantLab (11/25) the one-sided form: one block per token
        cvec2c_kernel<<<dim3(1u, (unsigned) T), THREADS, 0, (cudaStream_t) stream>>>(R, t2.dir, t2.s, t2.tau, t.s, t.on, layer,
                                                                                     (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld);
    else
        cvec2_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t2.dir, t2.s, t.s, t.on, layer, (int) g_cvec.n_embd, r_ld);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: the second direction's launch failed");
}

bool cvec2_upload(const std::vector<float>& dir2, const std::vector<float>& s2, const std::vector<float>& tau2, std::string& err) {
    if (!g_cvec.loaded() || g_cvec.mode != 0) { err = "STRATA_QL_CVEC2: needs a loaded control vector in project mode"; return false; }
    if (s2.size() != g_s_host.size() || dir2.size() != s2.size() * (size_t) g_cvec.n_embd || (!tau2.empty() && tau2.size() != s2.size())) {
        err = "STRATA_QL_CVEC2: bad table sizes"; return false;
    }
    if (const char* f = std::getenv("STRATA_CVEC_FUSE"); f != nullptr && f[0] == '1') {
        err = "STRATA_QL_CVEC2: not with STRATA_CVEC_FUSE=1 (the prompt path's fused kernel applies only the first direction)";
        return false;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev2[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev2[d].dir);
        cudaFree(g_dev2[d].s);
        cudaFree(g_dev2[d].tau);
        g_dev2[d] = DevTables2{};
    }
    cudaSetDevice(prev);
    g_dir2_host = dir2;
    g_s2_host = s2;
    g_tau2_host = tau2;
    const char* sp = std::getenv("STRATA_QL_CVEC2_SPLIT");   // 11/25: 1 = the second projection in its own kernel (as 11/24)
    g_cvec2_split = sp != nullptr && sp[0] == '1';
    if (!upload2_here(err)) {   // QuantLab (11/26, review #4): not loaded after a failure (cvec_apply would throw on every call)
        g_dir2_host.clear();
        g_s2_host.clear();
        g_tau2_host.clear();
        return false;
    }
    return true;
}

bool cvec2_loaded() { return !g_dir2_host.empty(); }
bool cvec2_one_sided() { return !g_dir2_host.empty() && !g_tau2_host.empty(); }
bool cvec2_fused() { return !g_dir2_host.empty() && g_tau2_host.empty() && !g_cvec2_split; }

}  // namespace strata::kernels
