// mmvq_tune_test - QuantLab (11/24, engine 3) STRATA_MMVQ_TUNE: the start-up pick (native_mmvq_tune) at the Sync packs'
// dense shapes on this card, through the engine's own calls (verify's mm: native_mmvq_il where native_mmvq_il_supported
// says so, else native_mmvq; the shared expert: native_mmvq), with every layer's copy of a shape rotating (cold reads):
//   1. today's outputs (FNV hash per shape x T) and times;
//   2. native_mmvq_tune on the same shapes (its report, its own time);
//   3. the same calls again: every output byte for byte today's, and the times.
// The environment is the engine's on sm_86 unless set: STRATA_B6_MMVQ_ROWS=1 (nv_defaults) and STRATA_QL_MMVQ_T=1 (the
// launcher).  No test hook (native_mmvq_set_b6_rows / native_mmvq_il_pf / native_mmvq_il_tune) is called: they would
// set the picks aside.  Exit 1 when an output differs, 77 without a CUDA device.
// 11/26 (review #3): also exit 1 when the tuning keeps device memory, or when STRATA_MMVQ_TUNE_TEST_FAIL=today|all|il|b6 (a
// candidate's launch made to fail inside the tuning) is not handled as expected (see below).
//
//     build/mmvq_tune_test [--t 4] [--layers 12] [--rounds 7] [--seed 7]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("mmvq_tune_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(3);
    }
}
void env_default(const char* k, const char* v) {
    if (std::getenv(k) != nullptr) return;
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 0);
#endif
}
struct Shape { const char* name; int type, n_in, n_out; bool il; };
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int t_hi = 4, layers = 12, rounds = 7, seed = 7;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--t" && i + 1 < argc) t_hi = std::max(1, std::min(8, std::atoi(argv[++i])));
        else if (a == "--layers" && i + 1 < argc) layers = std::max(1, std::atoi(argv[++i]));
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(3, std::atoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else { std::printf("mmvq_tune_test: unknown argument %s\n", a.c_str()); return 3; }
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("mmvq_tune_test: no CUDA device, skipped\n");
        return 77;
    }
    env_default("STRATA_B6_MMVQ_ROWS", "1");
    env_default("STRATA_QL_MMVQ_T", "1");
    std::printf("mmvq_tune_test: STRATA_B6_MMVQ_ROWS=%s STRATA_QL_MMVQ_T=%s STRATA_MMVQ_TUNE=%s, T 1..%d, %d layers a shape\n",
                std::getenv("STRATA_B6_MMVQ_ROWS"), std::getenv("STRATA_QL_MMVQ_T"),
                std::getenv("STRATA_MMVQ_TUNE") ? std::getenv("STRATA_MMVQ_TUNE") : "(unset)", t_hi, layers);
    // Qwen3.8-Flash-Next-Sync-common.gguf's dense projections (Q5_K): GDN qkv / gate / out, the attention's q / out (the
    // same 6144 -> 2560 as GDN's out), the shared expert's gate / up (native_mmvq directly)
    const Shape shapes[] = {
        {"attn_qkv", 13, 2560, 10240, true}, {"attn_gate", 13, 2560, 6144, true}, {"ssm_out", 13, 6144, 2560, true},
        {"attn_q", 13, 2560, 12288, true}, {"ffn_gate_shexp", 13, 2560, 640, false},
    };
    const int ns = (int) (sizeof shapes / sizeof shapes[0]);
    std::mt19937 rng((unsigned) seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::vector<std::vector<uint8_t*>> dw(ns);
    std::vector<K::MmvqTuneShape> tune_shapes;
    for (int i = 0; i < ns; ++i) {
        const Shape& sh = shapes[i];
        const size_t bytes = K::native_mmvq_weight_bytes(sh.type, sh.n_in, sh.n_out);
        const int bsz = 176;   // Q5_K
        std::vector<uint8_t> hw(bytes);
        K::MmvqTuneShape ts;
        ts.name = sh.name; ts.type = sh.type; ts.n_in = sh.n_in; ts.n_out = sh.n_out; ts.il_path = sh.il;
        for (int c = 0; c < layers; ++c) {
            for (auto& b : hw) b = (uint8_t) rng();
            for (size_t b = 0; b < bytes / bsz; ++b) {   // d, dmin: finite fp16 in [1e-3, 1e-2)
                const __half d = __float2half(0.001f + 0.009f * (float) (rng() % 1000) / 1000.f);
                const __half m = __float2half(0.001f + 0.009f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(&hw[b * bsz], &d, 2);
                std::memcpy(&hw[b * bsz + 2], &m, 2);
            }
            uint8_t* p = nullptr;
            ck(cudaMalloc((void**) &p, bytes), "malloc w");
            cudaMemcpy(p, hw.data(), bytes, cudaMemcpyHostToDevice);
            dw[i].push_back(p);
            ts.weights.push_back(p);
        }
        tune_shapes.push_back(ts);
    }
    int max_in = 0, max_out = 0;
    for (const Shape& sh : shapes) { max_in = std::max(max_in, sh.n_in); max_out = std::max(max_out, sh.n_out); }
    float *dx, *dy;
    void *dq, *dil;
    ck(cudaMalloc((void**) &dx, (size_t) 8 * max_in * 4), "malloc");
    ck(cudaMalloc(&dq, K::native_q8_1_bytes(max_in, 8)), "malloc");
    ck(cudaMalloc(&dil, K::native_q8_1_il_bytes(max_in, 8)), "malloc");
    ck(cudaMalloc((void**) &dy, (size_t) 8 * max_out * 4), "malloc");
    std::vector<float> hx((size_t) 8 * max_in);
    for (auto& v : hx) v = nd(rng);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    // one call the way the engine makes it (the activation quantized and, for the interleaved path, interleaved first)
    auto prepare = [&](const Shape& sh, int T) {
        K::native_quantize_q8_1(dx, dq, sh.n_in, T, s);
        if (T >= 2) K::native_q8_1_interleave(dq, dil, sh.n_in, T, s);
    };
    auto call = [&](const Shape& sh, int T, const void* w) {
        if (sh.il && K::native_mmvq_il_supported(sh.type, T, sh.n_out))
            K::native_mmvq_il(sh.type, w, dq, dil, dy, sh.n_in, sh.n_out, T, s);
        else
            K::native_mmvq(sh.type, w, dq, dy, sh.n_in, sh.n_out, T, s);
    };
    auto hash = [&](const Shape& sh, int T) {
        std::vector<uint8_t> out((size_t) T * sh.n_out * 4);
        ck(cudaMemcpy(out.data(), dy, out.size(), cudaMemcpyDeviceToHost), "copy");
        uint64_t h = 1469598103934665603ull;
        for (uint8_t b : out) h = (h ^ b) * 1099511628211ull;
        return h;
    };
    auto timeit = [&](int i, int T) {   // the median of `rounds` rounds of 16 calls, the layers rotating
        const Shape& sh = shapes[i];
        std::vector<float> us;
        size_t rot = 0;
        for (int r = 0; r < rounds; ++r) {
            cudaEventRecord(e0, s);
            for (int k = 0; k < 16; ++k) call(sh, T, dw[i][rot++ % dw[i].size()]);
            cudaEventRecord(e1, s);
            ck(cudaEventSynchronize(e1), "time");
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            us.push_back(ms * 1000.f / 16);
        }
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };
    // the clocks up first (0.3 s of today's qkv), as the tune does
    {
        prepare(shapes[0], 2);
        const auto w0 = std::chrono::steady_clock::now();
        size_t r = 0;
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < 300.0) {
            for (int k = 0; k < 32; ++k) call(shapes[0], 2, dw[0][r++ % dw[0].size()]);
            cudaStreamSynchronize(s);
        }
    }
    std::vector<std::vector<uint64_t>> h0(ns, std::vector<uint64_t>(9));
    std::vector<std::vector<float>> t0(ns, std::vector<float>(9));
    for (int i = 0; i < ns; ++i)
        for (int T = 1; T <= t_hi; ++T) {
            prepare(shapes[i], T);
            call(shapes[i], T, dw[i][0]);
            ck(cudaStreamSynchronize(s), "today");
            h0[i][T] = hash(shapes[i], T);
            t0[i][T] = timeit(i, T);
        }
    size_t free0 = 0, free1 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    const auto tt = std::chrono::steady_clock::now();
    const std::string rep = K::native_mmvq_tune(tune_shapes, t_hi, s);
    const double tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt).count();
    cudaMemGetInfo(&free1, &total);
    std::printf("%s", rep.empty() ? "native_mmvq_tune: off (STRATA_MMVQ_TUNE=0 or an explicit STRATA_MMVQ_IL_PF / _ROWS)\n" : rep.c_str());
    std::printf("native_mmvq_tune took %.0f ms (wall, from the caller)\n\n", tune_ms);
    // QuantLab (11/26, review #3): the scratch is given back (also when a launch failed), and with
    // STRATA_MMVQ_TUNE_TEST_FAIL=today|all|il|b6 (that candidate's launch made to fail, inside the tuning only) the tuning
    // goes on without it: today -> stopped by the failed launch, nothing changed; all -> nothing changed, the failed ones
    // dropped; il / b6 -> no pick of that kind.  The outputs below are still compared with today's.
    int fbad = 0;
    // the first tuning's launches can grow the device's local-memory reservation once (a kernel with more stack than any
    // before it: ~34 MiB on the RTX 3080 when the interleaved candidates run, also with CUDA_MODULE_LOADING=EAGER) - so
    // the scratch is checked over a second tuning, which allocates and frees the same again
    size_t free2 = 0, free3 = 0;
    cudaMemGetInfo(&free2, &total);
    (void) K::native_mmvq_tune(tune_shapes, t_hi, s);
    cudaMemGetInfo(&free3, &total);
    const long long leak = (long long) free2 - (long long) free3;
    std::printf("device memory free: first tuning %.1f -> %.1f MiB, second %.1f -> %.1f MiB%s\n", free0 / 1048576.0,
                free1 / 1048576.0, free2 / 1048576.0, free3 / 1048576.0, leak > (2ll << 20) ? "  LEAK (the second tuning kept memory)" : "");
    if (leak > (2ll << 20)) ++fbad;
    if (const char* fm = std::getenv("STRATA_MMVQ_TUNE_TEST_FAIL"); fm != nullptr && fm[0] != '\0') {
        const std::string m(fm);
        auto has = [&](const char* x) { return rep.find(x) != std::string::npos; };
        bool ok = true;
        if (m == "today") ok = has("stopped by a launch that failed") && has(" 0 picks changed");
        else if (m == "all") ok = has(" 0 picks changed") && has("did not launch - dropped");
        else if (m == "il") ok = !has("-> il r");
        else if (m == "b6") ok = !has("-> b6 1 ") && !has("-> b6 4 ") && !has("-> b6 8 ");
        else ok = false;
        std::printf("STRATA_MMVQ_TUNE_TEST_FAIL=%s: %s\n\n", fm, ok ? "the failing candidate was dropped - ok" : "NOT AS EXPECTED");
        if (!ok) ++fbad;
    }
    int bad = 0, cases = 0;
    double sum0 = 0.0, sum1 = 0.0;
    for (int i = 0; i < ns; ++i)
        for (int T = 1; T <= t_hi; ++T) {
            prepare(shapes[i], T);
            call(shapes[i], T, dw[i][0]);
            ck(cudaStreamSynchronize(s), "after");
            const uint64_t h1 = hash(shapes[i], T);
            const float t1 = timeit(i, T);
            ++cases;
            if (h1 != h0[i][T]) ++bad;
            sum0 += t0[i][T];
            sum1 += t1;
            std::printf("%-15s T%d  before %7.2f us  after %7.2f us  %+6.2f us  %s\n", shapes[i].name, T, t0[i][T], t1,
                        t1 - t0[i][T], h1 == h0[i][T] ? "same" : "DIFF");
        }
    std::printf("\nmmvq_tune_test: %d cases, %d differ; the sum of the per-call medians %.2f -> %.2f us%s\n", cases, bad, sum0, sum1,
                fbad ? "; the failing-candidate / scratch check FAILED" : "");
    return bad || fbad ? 1 : 0;
}
