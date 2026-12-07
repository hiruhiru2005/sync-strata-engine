// tests/core/dflash2_select_sample_test.cpp - QuantLab (12/08): the DFlash2 drafter's round words (kernels/dflash2.hpp kDf2Meta*) on synthetic inputs:
//   1. the selector's argmax walk is bit for bit the same with the round words given and bit 0 clear as without them (every other request);
//   2. a round that DRAWS (STRATA_SPEC_PROB): each row's q list is the row's own candidates, sorted, summing to 1, within top_k, the draw is in q
//      and out_prob is q's largest (the top gate); row 0's q[0] is the argmax walk's row-0 pick;
//   3. the draws follow q: one row drawn at 20000 positions (the counter is the anchor's position, meta[17], + the row), every candidate's
//      frequency within 5 standard errors (+ 0.002) of its q;
//   4. the top-16 with a bias array (the script guard on the drafter): address 0 gives the plain logits' 16 bit for bit; a large negative bias on
//      the plain winner takes it out of the 16, and the values come back biased.
// Exit 0 when every check holds, 1 otherwise, 77 without a CUDA device.
#include "strata/kernels/dflash2.hpp"
#include "strata/core/spec_prob.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); ++g_fail; } } while (0)

uint16_t bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }

template <class T> T* dev_copy(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> host_copy(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

using strata::kernels::kDf2TopK;
constexpr int kRank = 256, kVocab = 4096, kRows = 7;

void put_f(std::vector<int32_t>& m, int at, float v) { std::memcpy(&m[(size_t) at], &v, 4); }

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        (void) cudaGetLastError();
        std::printf("dflash2_select_sample_test: no device, skipped\n");
        return 77;
    }
    std::mt19937 rng(1208);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the selector's inputs: hp [rows][256], unary [rows][16] (sorted per row is not required), tok [rows][16] distinct ids, bf16 codebooks [vocab][256]
    std::vector<float> hp((size_t) kRows * kRank), unary((size_t) kRows * kDf2TopK);
    std::vector<int32_t> tok((size_t) kRows * kDf2TopK);
    std::vector<uint16_t> pred((size_t) kVocab * kRank), succ((size_t) kVocab * kRank);
    for (auto& x : hp) x = 0.2f * nd(rng);
    for (auto& x : unary) x = 1.5f * nd(rng);
    for (int i = 0; i < kRows * kDf2TopK; ++i) tok[(size_t) i] = 100 + i * 7;
    for (auto& x : pred) x = bf16(0.3f * nd(rng));
    for (auto& x : succ) x = bf16(0.3f * nd(rng));
    const int32_t anchor = 42;
    float* d_hp = dev_copy(hp);
    float* d_un = dev_copy(unary);
    int32_t* d_tok = dev_copy(tok);
    uint16_t* d_pred = dev_copy(pred);
    uint16_t* d_succ = dev_copy(succ);
    std::vector<int32_t> meta((size_t) strata::kernels::kDf2MetaWords, 0);
    meta[16] = anchor;
    meta[17] = 5000;   // the anchor's position
    int32_t* d_meta = dev_copy(meta);
    int32_t *d_out = nullptr, *d_q = nullptr;
    float* d_prob = nullptr;
    cudaMalloc((void**) &d_out, kRows * sizeof(int32_t));
    cudaMalloc((void**) &d_prob, kRows * sizeof(float));
    cudaMalloc((void**) &d_q, (size_t) kRows * strata::core::kSpecQStride * sizeof(int32_t));
    if (!d_hp || !d_un || !d_tok || !d_pred || !d_succ || !d_meta || !d_out || !d_prob || !d_q) {
        std::printf("FAIL: device buffers\n");
        return 1;
    }
    auto select = [&](const int32_t* m, int32_t* q, int rows, std::vector<int32_t>& out, std::vector<float>& prob) {
        strata::kernels::df2_select(d_hp, d_un, d_tok, d_pred, d_succ, kRank, rows, d_meta + 16, d_out, d_prob, nullptr, false, m, q);
        cudaDeviceSynchronize();
        out = host_copy(d_out, (size_t) rows);
        prob = host_copy(d_prob, (size_t) rows);
    };

    // 1. the argmax walk: without the round words, and with them and bit 0 clear
    std::vector<int32_t> out0, out1;
    std::vector<float> p0, p1;
    select(nullptr, nullptr, kRows, out0, p0);
    select(d_meta, d_q, kRows, out1, p1);
    CHECK(out0 == out1);
    CHECK(std::memcmp(p0.data(), p1.data(), p0.size() * sizeof(float)) == 0);
    std::printf("1 argmax walk: picks %d %d %d ..., prob %.4f: the same with the round words (bit 0 clear)\n", out0[0], out0[1], out0[2], p0[0]);

    // 2. a drawing round: temperature 0.8, top_k 12, top_p 0.9, min_p 0.05
    meta[strata::kernels::kDf2MetaFlags] = 1;
    put_f(meta, strata::kernels::kDf2MetaTemp, 0.8f);
    meta[strata::kernels::kDf2MetaTopK] = 12;
    put_f(meta, strata::kernels::kDf2MetaTopP, 0.9f);
    put_f(meta, strata::kernels::kDf2MetaMinP, 0.05f);
    meta[strata::kernels::kDf2MetaMinKeep] = 1;
    meta[strata::kernels::kDf2MetaSeed] = 0x1208;
    meta[strata::kernels::kDf2MetaSeed + 1] = 0x7;
    cudaMemcpy(d_meta, meta.data(), meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    std::vector<int32_t> outd;
    std::vector<float> pd;
    select(d_meta, d_q, kRows, outd, pd);
    const std::vector<int32_t> q = host_copy(d_q, (size_t) kRows * strata::core::kSpecQStride);
    for (int i = 0; i < kRows; ++i) {
        const int32_t* ids = q.data() + (size_t) i * strata::core::kSpecQStride;
        const float* pr = reinterpret_cast<const float*>(ids + strata::core::kSpecQEntries);
        int n = 0;
        while (n < strata::core::kSpecQEntries && ids[n] >= 0) ++n;
        double sum = 0.0;
        bool own = true, sorted = true, drawn_in = false;
        for (int m = 0; m < n; ++m) {
            sum += pr[m];
            own = own && std::find(tok.begin() + i * kDf2TopK, tok.begin() + (i + 1) * kDf2TopK, ids[m]) != tok.begin() + (i + 1) * kDf2TopK;
            if (m > 0) sorted = sorted && pr[m] <= pr[m - 1];
            drawn_in = drawn_in || ids[m] == outd[(size_t) i];
        }
        CHECK(n >= 1 && n <= 12);
        CHECK(std::fabs(sum - 1.0) < 1e-5);
        CHECK(own);
        CHECK(sorted);
        CHECK(drawn_in);
        CHECK(pd[(size_t) i] == pr[0]);
        if (i == 0) CHECK(ids[0] == out0[0]);   // row 0 has the argmax walk's predecessor (the anchor): q's best is its pick
        if (i < 3) std::printf("2 row %d: q of %d candidates, top %.4f, drawn %d\n", i, n, pr[0], outd[(size_t) i]);
    }

    // 3. one row at 20000 positions: the draws follow q (the row's q does not depend on the position, only its uniform does) - the chain of 2
    //    (a narrow q) and a wide one (temperature 1.5, no top_k / top_p / min_p cut: all 16)
    for (int setting = 0; setting < 2; ++setting) {
        if (setting == 1) {
            put_f(meta, strata::kernels::kDf2MetaTemp, 1.5f);
            meta[strata::kernels::kDf2MetaTopK] = 0;
            put_f(meta, strata::kernels::kDf2MetaTopP, 1.0f);
            put_f(meta, strata::kernels::kDf2MetaMinP, 0.0f);
        }
        std::vector<int32_t> q0;
        std::vector<int> count;
        const int N = 20000;
        for (int s = 0; s < N; ++s) {
            meta[17] = 100000 + s;
            cudaMemcpy(d_meta, meta.data(), meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            std::vector<int32_t> o;
            std::vector<float> pp;
            select(d_meta, d_q, 1, o, pp);
            if (s == 0) {
                q0 = host_copy(d_q, (size_t) strata::core::kSpecQStride);
                count.assign(strata::core::kSpecQEntries, 0);
            }
            for (int m = 0; m < strata::core::kSpecQEntries && q0[(size_t) m] >= 0; ++m)
                if (q0[(size_t) m] == o[0]) { ++count[(size_t) m]; break; }
        }
        const float* qp = reinterpret_cast<const float*>(q0.data() + strata::core::kSpecQEntries);
        int n0 = 0, inside = 0, counted = 0;
        double worst = 0.0;
        while (n0 < strata::core::kSpecQEntries && q0[(size_t) n0] >= 0) ++n0;
        for (int m = 0; m < n0; ++m) {
            const double f = (double) count[(size_t) m] / N, e = 5.0 * std::sqrt(qp[m] * (1.0 - qp[m]) / N) + 0.002;
            worst = std::max(worst, std::fabs(f - qp[m]) / e);
            inside += std::fabs(f - qp[m]) <= e;
            counted += count[(size_t) m];
        }
        CHECK(inside == n0);
        CHECK(counted == N);   // every draw is one of q's candidates
        if (setting == 1) CHECK(n0 == kDf2TopK);
        std::printf("3.%d %d draws over %d candidates: every frequency within its bound (worst %.2f of the bound)\n", setting, N, n0, worst);
    }

    // 3b. (engine 2's Audit 6) a non-finite score in a drawing round: row 0's slot 5 has a NaN unary - the row's q is finite, sums to 1 and
    //     leaves that candidate out (a non-finite score is taken as -inf: no mass)
    {
        std::vector<float> un2 = unary;
        un2[5] = std::nanf("");
        cudaMemcpy(d_un, un2.data(), un2.size() * sizeof(float), cudaMemcpyHostToDevice);
        meta[17] = 777;
        cudaMemcpy(d_meta, meta.data(), meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        std::vector<int32_t> o;
        std::vector<float> pp;
        select(d_meta, d_q, 1, o, pp);
        const std::vector<int32_t> qn = host_copy(d_q, (size_t) strata::core::kSpecQStride);
        const float* qpn = reinterpret_cast<const float*>(qn.data() + strata::core::kSpecQEntries);
        double s = 0.0;
        bool finite = true, nan_out = true;
        int n = 0;
        while (n < strata::core::kSpecQEntries && qn[(size_t) n] >= 0) {
            finite = finite && std::isfinite(qpn[n]);
            nan_out = nan_out && qn[(size_t) n] != tok[5];
            s += qpn[n];
            ++n;
        }
        CHECK(n >= 1);
        CHECK(finite);
        CHECK(nan_out);
        CHECK(std::fabs(s - 1.0) < 1e-5);
        CHECK(o[0] != tok[5] && std::isfinite(pp[0]));
        cudaMemcpy(d_un, unary.data(), unary.size() * sizeof(float), cudaMemcpyHostToDevice);   // (back for the rest)
        std::printf("3b a NaN score: q of %d finite entries without it, sum %.6f\n", n, s);
    }

    // 4. the top-16 with a bias array over the token ids (idx_map: column c -> id 3 * c)
    const int n = 3000, rows = 2;
    std::vector<float> logits((size_t) rows * n);
    for (auto& x : logits) x = nd(rng);
    std::vector<int32_t> idx_map(n);
    for (int c = 0; c < n; ++c) idx_map[(size_t) c] = 3 * c;
    float* d_lg = dev_copy(logits);
    int32_t* d_map = dev_copy(idx_map);
    std::vector<float> bias((size_t) 3 * n, 0.0f);
    uint32_t* d_scr = nullptr;
    float* d_val = nullptr;
    int32_t* d_tk = nullptr;
    cudaMalloc((void**) &d_scr, (size_t) rows * strata::kernels::kDf2TopBlocks * kDf2TopK * 2 * sizeof(uint32_t));
    cudaMalloc((void**) &d_val, (size_t) rows * kDf2TopK * sizeof(float));
    cudaMalloc((void**) &d_tk, (size_t) rows * kDf2TopK * sizeof(int32_t));
    auto topk = [&](const int32_t* m, std::vector<float>& v, std::vector<int32_t>& t) {
        strata::kernels::df2_topk(d_lg, n, d_map, rows, d_scr, d_val, d_tk, nullptr, m);
        cudaDeviceSynchronize();
        v = host_copy(d_val, (size_t) rows * kDf2TopK);
        t = host_copy(d_tk, (size_t) rows * kDf2TopK);
    };
    std::vector<float> v0, v1, v2;
    std::vector<int32_t> t0, t1, t2;
    topk(nullptr, v0, t0);
    std::vector<int32_t> mz((size_t) strata::kernels::kDf2MetaWords, 0);
    int32_t* d_mz = dev_copy(mz);
    topk(d_mz, v1, t1);
    CHECK(t0 == t1);
    CHECK(std::memcmp(v0.data(), v1.data(), v0.size() * sizeof(float)) == 0);
    const int32_t winner = t0[0];   // row 0's best id
    bias[(size_t) winner] = -100.0f;
    float* d_bias = dev_copy(bias);
    std::vector<int32_t> mb = mz;
    const uint64_t a = (uint64_t) (uintptr_t) d_bias;
    mb[strata::kernels::kDf2MetaBias] = (int32_t) (uint32_t) a;
    mb[strata::kernels::kDf2MetaBias + 1] = (int32_t) (uint32_t) (a >> 32);
    mb[strata::kernels::kDf2MetaBiasN] = 3 * n;
    int32_t* d_mb = dev_copy(mb);
    topk(d_mb, v2, t2);
    CHECK(std::find(t2.begin(), t2.begin() + kDf2TopK, winner) == t2.begin() + kDf2TopK);   // out of row 0's 16
    CHECK(t2[0] == t0[1] && v2[0] == v0[1]);   // the old second is now first, unbiased (its bias is 0)
    std::printf("4 top-16: address 0 = the plain 16 bit for bit; a -100 bias takes the winner %d out of the 16\n", winner);

    std::printf(g_fail == 0 ? "dflash2_select_sample_test: ok\n" : "dflash2_select_sample_test: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
