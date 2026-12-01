// tests/cuda/sync_expert_paths.hpp - a Sync pack's real experts on the prompt paths (FP16, fused, the layer-major walk's groups and, where the build has it, MMQ)
// against double-precision CPU references: tests/cuda/prefill_expert_paths_bench (--sync=PACKDIR ...) and tests/cuda/b3_fused_parity (sync PACKDIR ..., which
// builds in a release tree: no ggml here).  CUDA only.
#pragma once

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>


// ---------------------------------------------------------------------------------------------------------------------------------------------
// QuantLab (12/01, engine 1): --sync=PACKDIR: a Sync pack's own layers (every layer mixed: per-expert K classes, R1Q2 / bih3 types 182..194, Hadamard
// folded) on the two prompt paths the engine can take for them, and what the layer-major walk runs, against a CPU reference written from the format's
// definition (the same definition as tests/cuda/b3_fused_parity.cu, read from the pack's own bytes):
//   FP16     run_impl's FP16 branch for a folded R1Q2 expert (prefill.cpp compute): gather_rows16, hadamard_rows_f16 of the gate/up input, then per expert
//            iq_dequant_expert_r1q2_f16, Gemm::f16, swiglu_interleaved, hadamard_rows_f16 of H, Gemm::f16.
//   FUSED    run_impl's streamed branch: hadamard_rows of the input, quantize_act_native, fused::group, one launch chain per K class of each batch
//            (experts_native with the other classes' blobs nullptr; set_down_rotation).
//   FUSED-L  the same with the classes side by side on four streams (ql_b3_class_launches' form).
//   WALK16   the layer-major walk's groups: at most 16 entries and at most --sync-g rows a group, fused::group_bounds, the rows' tokens from the sorted table.
//   MMQ      only in a build with STRATA_QL_MMQ_SHORT (strata_mmq_ql): run_impl's mixed_mmq groups (class order, at most 16 experts of one class a group,
//            mmq::gather_r1q2, q8_1 activations).  The default build has no tile for these types: the line says n/a and why.
// References (per sampled pair, double sums, the pack's own weights):
//   RX       exact points: weight = (sum - 384) * d / 128 (what iq_dequant_expert_r1q2_f16 decodes before its FP16 store), FP32 activations
//   RF       rounded points (the format's int8 points, round_half_even(sum / 4) - 96, d / 32), FP32 activations
//   RI8      rounded points, d rounded to FP16 as the kernels read it, the input (rotated) and H (rotated) as int8 per 32 values - what the fused kernels are
//            meant to compute.  FUSED close to RI8 (SYNCROW vs_int8ref): what is left against RX is the int8 form's own error (a); FUSED away from RI8: the
//            blob, a class or the walk is misread (b).  FP16 against RX tells the same for the FP16 path.
// Weights are never printed; only the error figures.  Real rows: --real=DIR (STRATA_DUMP_MOE_INPUT dumps moe.L<l>), else synthetic (make_x, 0.5% outliers).

namespace syncbench {

namespace mmq = strata::prefill::mmq;
namespace fused = strata::prefill::fused;
namespace kern = strata::kernels;
namespace pf = strata::prefill;

constexpr int GROUP = 16;                      // MMQ's expert group (prefill.cpp MMQ_GROUP)
constexpr int64_t GEMM_SCRATCH = 32ll << 20;   // prefill.cpp GEMM_SCRATCH / GEMM_WS: the engine's Gemm::init_external sizes
constexpr size_t GEMM_WS = 32u << 20;

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
struct Dev {
    void* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t bytes = 0) : n(bytes) { if (bytes) ck(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};
// activations: N(0, 1) with a few large values (the hidden state has outliers), as prefill_expert_paths_bench's
inline std::vector<float> make_x(int T, int N, std::mt19937& rng) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 199);
    for (float& v : x) v = nd(rng) * (pick(rng) == 0 ? 12.0f : 1.0f);
    return x;
}
inline std::vector<int32_t> make_ids(int T, int E, int K, double skew, std::mt19937& rng) {
    std::vector<int32_t> ids((size_t) T * K);
    std::uniform_int_distribution<int> any(0, E - 1);
    std::vector<double> w((size_t) E);
    for (int e = 0; e < E; ++e) w[(size_t) e] = std::pow((double) (e + 1), -skew);
    std::discrete_distribution<int> zipf(w.begin(), w.end());
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = skew > 0 ? zipf(rng) : any(rng);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    return ids;
}
struct Routing {
    std::vector<int32_t> cnt, off, src, row_of, order;
};
inline Routing sort_rows(const std::vector<int32_t>& ids, int E, int K) {
    Routing r;
    r.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++r.cnt[(size_t) e];
    r.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) r.off[(size_t) e + 1] = r.off[(size_t) e] + r.cnt[(size_t) e];
    std::vector<int32_t> fill(r.off.begin(), r.off.end() - 1);
    r.src.resize(ids.size());
    r.row_of.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t p = fill[(size_t) ids[i]]++;
        r.row_of[i] = p;
        r.src[(size_t) p] = (int32_t) (i / (size_t) K);
    }
    for (int e = 0; e < E; ++e) if (r.cnt[(size_t) e] > 0) r.order.push_back(e);
    return r;
}


constexpr int SN = 2560, SF = 640, SNB = SN / 128, SFB = SF / 128, SQG = (SNB + 3) / 4, SQD = (SFB + 3) / 4;

inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t bits;
    if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else if (e != 0) bits = s | ((e + 112u) << 23) | (m << 13);
    else {
        const float v = (float) m * 5.9604644775390625e-8f;   // 2^-24
        std::memcpy(&bits, &v, 4);
        bits |= s;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint16_t f2h(float f) {   // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t s = (uint16_t) ((x >> 16) & 0x8000u);
    x &= 0x7FFFFFFFu;
    if (x >= 0x7F800000u) return (uint16_t) (s | 0x7C00u | (x > 0x7F800000u ? 0x200u : 0u));
    if (x >= 0x477FF000u) return (uint16_t) (s | 0x7C00u);
    if (x < 0x38800000u) {
        float mag;
        std::memcpy(&mag, &x, 4);
        return (uint16_t) (s | (uint16_t) std::nearbyint(mag * 16777216.0f));   // 2^24
    }
    const uint32_t r = x - 0x38000000u;
    uint32_t m = r >> 13;
    const uint32_t rem = r & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ++m;
    return (uint16_t) (s | m);
}

inline uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = (uint64_t) x | ((uint64_t) y << 32);
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) r |= (uint32_t) ((v >> (8 * ((s >> (4 * k)) & 7))) & 0xFF) << (8 * k);
    return r;
}
// one trellis step: the four sums of three byte planes (0 .. 765) of state st; the int8 point is round_half_even(sum / 4) - 96
inline void step_sums(uint32_t st, int (&sum)[4]) {
    const uint32_t x0 = st * 0x9E3779B1u, x1 = st * 0x85EBCA6Bu, x2 = st * 0xC2B2AE35u, x3 = st * 0x27D4EB2Fu;
    const uint32_t t0 = byte_perm(x0, x1, 0x5321u), t1 = byte_perm(x1, x2, 0x6532u), t2 = byte_perm(x2, x3, 0x7653u);
    for (int j = 0; j < 4; ++j) sum[j] = (int) ((t0 >> (8 * j)) & 255) + (int) ((t1 >> (8 * j)) & 255) + (int) ((t2 >> (8 * j)) & 255);
}
inline int point_of(int s) {
    int a = s >> 2;
    const int rem = s & 3;
    if (rem > 2 || (rem == 2 && (a & 1))) ++a;
    return a - 96;
}
// one 128-value block of K code bits: the rounded points and the exact (sum - 384) values
inline void block_points(const uint8_t* bp, int K, int8_t* pt, int16_t* ex) {
    const int nbits = 32 * K;
    auto bit = [&](int i) { i %= nbits; const uint16_t wd = (uint16_t) (bp[2 * (i / 16)] | (bp[2 * (i / 16) + 1] << 8)); return (wd >> (i % 16)) & 1; };
    for (int t = 0; t < 32; ++t) {
        uint32_t st = 0;
        if (K == 8) st = ((uint32_t) bp[(t + 31) & 31] << 8) | bp[t];   // (the byte pairs of TQ2_T, tq_states.hpp)
        else for (int b = 0; b < 16; ++b) st |= (uint32_t) bit((31 - t) * K + b) << b;
        int s[4];
        step_sums(st & 0x7FFFu, s);
        for (int j = 0; j < 4; ++j) { pt[4 * t + j] = (int8_t) point_of(s[j]); ex[4 * t + j] = (int16_t) (s[j] - 384); }
    }
}
// the kernels' int8 of 32 values (quant_act_nat_kernel)
inline void q8(const float* x, int8_t* c, float& d) {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::fmax(am, std::fabs(std::isfinite(x[i]) ? x[i] : 0.0f));
    d = am / 127.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
        c[i] = am > 0.0f ? (int8_t) std::max(-127, std::min(127, (int) std::nearbyint(v * (127.0f / am)))) : 0;
    }
}
inline void rotate128(double* v, int n, const float* signs) {   // y = H_128 (signs * v) / sqrt(128), per 128 values
    const double hs = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < n; ++i) v[i] *= signs ? signs[i] : 1.0f;
    for (int b = 0; b < n / 128; ++b) {
        double* p = v + 128 * b;
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; ++i)
                if ((i & len) == 0) { const double a = p[i], c = p[i + len]; p[i] = a + c; p[i + len] = a - c; }
        for (int i = 0; i < 128; ++i) p[i] *= hs;
    }
}

struct DecodedExpert {   // the pack's own weights of one expert, in the three forms
    int kg = 0, kd = 0;
    std::vector<int8_t> gu, dn;       // rounded points: gate rows then up rows [2 SF][SN]; down [SN][SF]
    std::vector<int16_t> gux, dnx;    // exact (sum - 384)
    std::vector<double> sgu, sdn;     // block scale: d / 32 from the exact product cs * p2 * rb
    std::vector<double> sgu16, sdn16; // the same with the product rounded to FP16, as the kernels read it
};
inline DecodedExpert decode_expert(const strata::kernels::cpu::NativeFmt& f, const uint8_t* blob) {
    namespace cpu = strata::kernels::cpu;
    if (!f.r1q2 || f.gu_type < 182 || f.gu_type > 194 || f.d_type < 182 || f.d_type > 194) throw std::runtime_error("--sync: an expert that is not an R1Q2 bih3 class");
    if (f.n_embd != SN || f.n_ff != SF) throw std::runtime_error("--sync: widths other than 2560 / 640");
    DecodedExpert x;
    x.kg = f.gu_type - 180; x.kd = f.d_type - 180;
    const size_t g_sc = (size_t) SF * 2 + SNB * 2 + (size_t) SF * SQG;
    if (cpu::ql_r1q2_matrix_off(f, 1) != g_sc || cpu::ql_r1q2_matrix_off(f, 2) != 2 * g_sc) throw std::runtime_error("--sync: the scale tables' layout is not the one read here");
    if (f.gu_row != (size_t) SNB * 4 * x.kg || f.d_row != (size_t) SFB * 4 * x.kd || f.up_off != (size_t) SF * f.gu_row || f.down_off != 2 * f.up_off)
        throw std::runtime_error("--sync: the blob's geometry is not the one read here");
    x.gu.resize((size_t) 2 * SF * SN); x.gux.resize(x.gu.size());
    x.dn.resize((size_t) SN * SF); x.dnx.resize(x.dn.size());
    x.sgu.resize((size_t) 2 * SF * SNB); x.sgu16.resize(x.sgu.size());
    x.sdn.resize((size_t) SN * SFB); x.sdn16.resize(x.sdn.size());
    auto dval = [&](size_t base, int rows, int nb, int qbn, int m, int r, int k, double& ex, double& r16) {
        uint16_t rb, cs;
        std::memcpy(&rb, blob + f.sc_off + base + 2 * (size_t) r, 2);
        std::memcpy(&cs, blob + f.sc_off + base + 2 * (size_t) rows + 2 * (size_t) k, 2);
        const int q = (blob[f.sc_off + base + 2 * (size_t) rows + 2 * (size_t) nb + (size_t) r * qbn + (size_t) (k >> 2)] >> (2 * (k & 3))) & 3;
        ex = (double) h2f(cs) * (double) f.p2[m][q] * (double) h2f(rb) / 32.0;
        r16 = (double) h2f(f2h(h2f(cs) * f.p2[m][q] * h2f(rb))) / 32.0;
    };
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < SF; ++r)
            for (int k = 0; k < SNB; ++k) {
                const size_t row = (size_t) m * SF + r;
                block_points(blob + (m ? f.up_off : 0) + (size_t) r * f.gu_row + (size_t) k * 4 * x.kg, x.kg, &x.gu[row * SN + 128 * k], &x.gux[row * SN + 128 * k]);
                dval((size_t) m * g_sc, SF, SNB, SQG, m, r, k, x.sgu[row * SNB + k], x.sgu16[row * SNB + k]);
            }
    for (int r = 0; r < SN; ++r)
        for (int k = 0; k < SFB; ++k) {
            block_points(blob + f.down_off + (size_t) r * f.d_row + (size_t) k * 4 * x.kd, x.kd, &x.dn[(size_t) r * SF + 128 * k], &x.dnx[(size_t) r * SF + 128 * k]);
            dval(2 * g_sc, SN, SFB, SQD, 2, r, k, x.sdn[(size_t) r * SFB + k], x.sdn16[(size_t) r * SFB + k]);
        }
    return x;
}

// the three references of one pair: the token's input row x (SN floats) through the expert
struct RefOut { std::vector<double> rx, rf, ri8; };
inline RefOut reference(const strata::kernels::cpu::NativeFmt& f, const DecodedExpert& e, const float* x) {
    RefOut o;
    o.rx.assign(SN, 0.0); o.rf.assign(SN, 0.0); o.ri8.assign(SN, 0.0);
    std::vector<double> y(x, x + SN);
    if (f.had_gu) rotate128(y.data(), SN, f.gu_signs);
    // the gate/up input as int8 per 32 values (the kernels' FP32 rotated row)
    std::vector<float> yf(SN);
    for (int i = 0; i < SN; ++i) yf[(size_t) i] = (float) y[(size_t) i];
    std::vector<int8_t> yc(SN);
    std::vector<float> yd(SN / 32);
    for (int b = 0; b < SN / 32; ++b) q8(&yf[(size_t) 32 * b], &yc[(size_t) 32 * b], yd[(size_t) b]);
    // gate and up of the three weight forms: RX exact, RF rounded, RI8 int8 activations
    auto gate_up = [&](std::vector<double>& hx, std::vector<double>& hf, std::vector<double>& hi) {
        hx.assign(SF, 0); hf.assign(SF, 0); hi.assign(SF, 0);
        for (int r = 0; r < SF; ++r) {
            double gux[2], guf[2], gui[2];
            for (int m = 0; m < 2; ++m) {
                const size_t row = (size_t) m * SF + r;
                double sx = 0, sf = 0, si = 0;
                for (int b = 0; b < SN / 128; ++b) {
                    double bx = 0, bf = 0;
                    for (int k = 0; k < 128; ++k) {
                        bx += (double) e.gux[row * SN + 128 * b + k] * y[(size_t) 128 * b + k];
                        bf += (double) e.gu[row * SN + 128 * b + k] * y[(size_t) 128 * b + k];
                    }
                    sx += bx * e.sgu[row * SNB + b] / 4.0;   // (sum - 384) / 4 is the unrounded point: weight = point * d / 32
                    sf += bf * e.sgu[row * SNB + b];
                    for (int q = 0; q < 4; ++q) {
                        int dot = 0;
                        for (int k = 0; k < 32; ++k) dot += (int) e.gu[row * SN + 128 * b + 32 * q + k] * (int) yc[(size_t) 128 * b + 32 * q + k];
                        si += (double) dot * e.sgu16[row * SNB + b] * (double) yd[(size_t) (4 * b + q)];
                    }
                }
                gux[m] = sx; guf[m] = sf; gui[m] = si;
            }
            auto swi = [](double g, double u) { const float gg = (float) g, uu = (float) u; return (double) (gg / (1.0f + std::exp(-gg)) * uu); };
            hx[(size_t) r] = gux[0] / (1.0 + std::exp(-gux[0])) * gux[1];
            hf[(size_t) r] = guf[0] / (1.0 + std::exp(-guf[0])) * guf[1];
            hi[(size_t) r] = swi(gui[0], gui[1]);
        }
    };
    std::vector<double> hx, hf, hi;
    gate_up(hx, hf, hi);
    if (f.had_d) { rotate128(hx.data(), SF, f.d_signs); rotate128(hf.data(), SF, f.d_signs); }
    // RI8: H (FP32 rows) rotated in FP32-like arithmetic, then int8
    std::vector<double> hir = hi;
    if (f.had_d) rotate128(hir.data(), SF, f.d_signs);
    std::vector<float> hrf(SF);
    for (int i = 0; i < SF; ++i) hrf[(size_t) i] = (float) hir[(size_t) i];
    std::vector<int8_t> hc(SF);
    std::vector<float> hd(SF / 32);
    for (int b = 0; b < SF / 32; ++b) q8(&hrf[(size_t) 32 * b], &hc[(size_t) 32 * b], hd[(size_t) b]);
    for (int r = 0; r < SN; ++r) {
        double sx = 0, sf = 0, si = 0;
        for (int b = 0; b < SFB; ++b) {
            double bx = 0, bf = 0;
            for (int k = 0; k < 128; ++k) {
                bx += (double) e.dnx[(size_t) r * SF + 128 * b + k] * hx[(size_t) 128 * b + k];
                bf += (double) e.dn[(size_t) r * SF + 128 * b + k] * hf[(size_t) 128 * b + k];
            }
            sx += bx * e.sdn[(size_t) r * SFB + b] / 4.0;
            sf += bf * e.sdn[(size_t) r * SFB + b];
            for (int q = 0; q < 4; ++q) {
                int dot = 0;
                for (int k = 0; k < 32; ++k) dot += (int) e.dn[(size_t) r * SF + 128 * b + 32 * q + k] * (int) hc[(size_t) 128 * b + 32 * q + k];
                si += (double) dot * e.sdn16[(size_t) r * SFB + b] * (double) hd[(size_t) (4 * b + q)];
            }
        }
        o.rx[(size_t) r] = sx; o.rf[(size_t) r] = sf; o.ri8[(size_t) r] = si;
    }
    return o;
}

struct Rel { double e2 = 0, r2 = 0, worst = 0; int n = 0, off1 = 0; };   // pooled over rows: sqrt(sum err^2 / sum ref^2); worst = a row's max |err| / its max |ref|; off1: rows over 1e-2
inline void add_row(Rel& a, const float* got, const std::vector<double>& ref) {
    double me = 0, mr = 0, e2 = 0, r2 = 0;
    for (int o = 0; o < SN; ++o) {
        const double d = std::isfinite(got[o]) ? (double) got[o] - ref[(size_t) o] : 1e30;
        e2 += d * d; r2 += ref[(size_t) o] * ref[(size_t) o];
        me = std::max(me, std::fabs(d)); mr = std::max(mr, std::fabs(ref[(size_t) o]));
    }
    a.e2 += e2; a.r2 += r2;
    const double w = mr > 0 ? me / mr : (me > 0 ? 1e30 : 0.0);
    a.worst = std::max(a.worst, w);
    ++a.n;
    if (w > 1e-2) ++a.off1;
}
inline void add_ref(Rel& a, const std::vector<double>& got, const std::vector<double>& ref) {
    double me = 0, mr = 0, e2 = 0, r2 = 0;
    for (int o = 0; o < SN; ++o) {
        const double d = got[(size_t) o] - ref[(size_t) o];
        e2 += d * d; r2 += ref[(size_t) o] * ref[(size_t) o];
        me = std::max(me, std::fabs(d)); mr = std::max(mr, std::fabs(ref[(size_t) o]));
    }
    a.e2 += e2; a.r2 += r2; a.worst = std::max(a.worst, mr > 0 ? me / mr : 0.0); ++a.n;
    if (mr > 0 && me / mr > 1e-2) ++a.off1;
}
inline double rel_rms(const Rel& a) { return a.r2 > 0 ? std::sqrt(a.e2 / a.r2) : 0.0; }

struct Options {
    std::string pack, experts;          // --sync=DIR, --sync-experts=FILE (default DIR/experts.v2.bin, else experts.bin)
    std::vector<int> layers = {0, 12, 24, 36, 47};
    unsigned seed = 1360;
    double skew = 0;
    std::string real_dir;
    std::vector<int> tokens = {1, 16, 256};      // sizes in order, one run each
    int per_class = 8;
    std::vector<int> groups = {1, 16, 48, 128};  // the walk's entries a group
    int64_t g_rows = 0;                          // 0: T * K (the walk's G at a chunk of T tokens)
};

// one layer (a printed line when it cannot run here)
// what one layer and size leave behind, for the table at the end
struct Leave { int layer = 0, T = 0, classes = 0; std::string path; double rms = 0, worst = 0, base = 0; int off = 0, n = 0; };
inline void run_layer(const Options& so, const strata::kernels::cpu::ExpertLayout& lay, int layer, int T_in, pf::Gemm& gemm, cudaStream_t st, std::vector<Leave>& table) {
    const std::string& real_dir = so.real_dir;
    namespace cpu = strata::kernels::cpu;
    const int E = (int) lay.n_expert, K = 10, N = SN, FF = SF, FF2 = 2 * SF;
    if (!lay.layer_mixed(layer) || !lay.layer_bih3(layer)) { std::printf("== layer %d: not a mixed bih3 layer, skipped\n", layer); return; }
    // the inputs: the engine's own dump, else synthetic
    int T = T_in;
    std::vector<float> x;
    std::vector<int32_t> ids;
    bool real_rows = false;
    if (!real_dir.empty()) {
        std::ifstream f(real_dir + "/moe.L" + std::to_string(layer), std::ios::binary);
        int64_t hdr[3] = {};
        if (f) f.read((char*) hdr, sizeof hdr);
        if (f && hdr[1] == N && hdr[2] == K && hdr[0] > 0) {
            T = (int) std::min<int64_t>(hdr[0], T_in);
            x.resize((size_t) hdr[0] * N); ids.resize((size_t) hdr[0] * K);
            f.read((char*) x.data(), (std::streamsize) (x.size() * 4));
            f.read((char*) ids.data(), (std::streamsize) (ids.size() * 4));
            if (!f) throw std::runtime_error("--real: short dump for layer " + std::to_string(layer));
            x.resize((size_t) T * N); ids.resize((size_t) T * K);
            real_rows = true;
        } else std::printf("   (layer %d: no usable dump, synthetic rows)\n", layer);
    }
    std::mt19937 rng(so.seed + (unsigned) layer);
    if (!real_rows) { x = make_x(T, N, rng); ids = make_ids(T, E, K, so.skew, rng); }
    for (int32_t e : ids) if (e < 0 || e >= E) throw std::runtime_error("--sync: a routed id out of range");
    const Routing r = sort_rows(ids, E, K);
    const int64_t rows = (int64_t) T * K;
    const int64_t G_all = so.g_rows > 0 ? so.g_rows : rows;
    int64_t max_rows_e = 1;
    for (int32_t e : r.order) max_rows_e = std::max<int64_t>(max_rows_e, r.cnt[(size_t) e]);

    // the layer's blobs, at the engine's own offsets
    std::FILE* fp = std::fopen(so.experts.c_str(), "rb");
    if (fp == nullptr) throw std::runtime_error("--sync: cannot open " + so.experts);
    uint64_t maxb = 0;
    for (int e = 0; e < E; ++e) maxb = std::max<uint64_t>(maxb, lay.expert_bytes(layer, e));
    const size_t stride = (size_t) ((maxb + 4095) / 4096 * 4096);
    Dev blobs((size_t) E * stride + 4096);
    std::vector<std::vector<uint8_t>> host((size_t) E);
    for (int e = 0; e < E; ++e) {
        host[(size_t) e].resize((size_t) lay.expert_bytes(layer, e));
#if defined(_WIN32)
        const bool ok = _fseeki64(fp, (long long) lay.blob_offset(layer, e), SEEK_SET) == 0;
#else
        const bool ok = fseeko(fp, (off_t) lay.blob_offset(layer, e), SEEK_SET) == 0;
#endif
        if (!ok || std::fread(host[(size_t) e].data(), 1, host[(size_t) e].size(), fp) != host[(size_t) e].size()) { std::fclose(fp); throw std::runtime_error("--sync: short read of layer " + std::to_string(layer)); }
        ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, host[(size_t) e].data(), host[(size_t) e].size(), cudaMemcpyHostToDevice), "blob");
    }
    std::fclose(fp);
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;

    Dev x_dev((size_t) T * N * 4), x16_dev((size_t) T * N * 2), src_dev((size_t) rows * 4), ids_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    {
        std::vector<uint16_t> x16(x.size());
        for (size_t i = 0; i < x.size(); ++i) x16[i] = f2h(x[i]);
        ck(cudaMemcpy(x16_dev.p, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice), "x16");
        ck(cudaMemcpy(src_dev.p, r.src.data(), r.src.size() * 4, cudaMemcpyHostToDevice), "src");
        ck(cudaMemcpy(ids_dev.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaDeviceSynchronize(), "uploads");   // (every upload above landed: the stream below is non-blocking and does not wait for the default one)
    }
    const cpu::NativeFmt& lf = lay.fmt[(size_t) layer];
    const float* sx = lf.had_gu ? kern::hadamard_device_signs(lf.gu_signs, N) : nullptr;
    const float* sh = lf.had_d ? kern::hadamard_device_signs(lf.d_signs, FF) : nullptr;
    Dev xr((size_t) T * N * 4), xs((size_t) rows * N * 2), hh((size_t) rows * FF * 2), gu((size_t) rows * FF2 * 4), dm((size_t) rows * N * 4);
    Dev dqgu((size_t) FF2 * N * 2), dqd((size_t) N * FF * 2);
    Dev xa(fused::act_bytes(T, N)), ha(fused::act_bytes(rows, FF)), scratch(fused::group_bytes(rows, E)), slot((size_t) rows * 4), fsrc((size_t) rows * 4);
    std::vector<int> cls_of_e((size_t) E);
    const auto& cls = lay.cls_fmt[(size_t) layer];
    for (int e = 0; e < E; ++e) cls_of_e[(size_t) e] = (int) lay.ecls[lay.eidx(layer, e)];
    auto geom = [&](int c) {
        const cpu::NativeFmt& f = cls[(size_t) c];
        fused::NativeGeom g;
        g.gu_type = f.gu_type; g.d_type = f.d_type; g.gu_row = f.gu_row; g.d_row = f.d_row; g.up_off = f.up_off; g.down_off = f.down_off;
        g.sc_off = f.sc_off;
        for (int a = 0; a < 3; ++a) for (int q = 0; q < 4; ++q) g.p2[a][q] = f.p2[a][q];
        return g;
    };
    for (size_t c = 0; c < cls.size(); ++c)
        if (!fused::native_supported(cls[c].gu_type, cls[c].d_type)) { std::printf("== layer %d: class %d/%d is not set up for the fused kernels on this card (STRATA_PF_FUSED=1 STRATA_PF_FUSED_TQ=1)\n", layer, cls[c].gu_type, cls[c].d_type); return; }

    auto fp16 = [&] {
        pf::gather_rows16(x16_dev.as<uint16_t>(), src_dev.as<int32_t>(), xs.as<uint16_t>(), rows, N, st);
        if (lf.had_gu) kern::hadamard_rows_f16(xs.as<uint16_t>(), rows, N, lf.had_block, sx, st);
        for (int32_t e : r.order) {
            const cpu::NativeFmt& f = lay.fmt_of(layer, e);
            const int64_t o0 = r.off[(size_t) e], ne = r.cnt[(size_t) e];
            kern::iq_dequant_expert_r1q2_f16(f.gu_type, f.d_type, blob[(size_t) e], f.n_ff, f.n_embd, f.up_off, f.down_off, f.sc_off, f.p2, dqgu.as<uint16_t>(), dqd.as<uint16_t>(), st);
            gemm.f16(xs.as<uint16_t>() + o0 * N, dqgu.as<uint16_t>(), gu.as<float>() + o0 * FF2, ne, FF2, N);
            pf::swiglu_interleaved(gu.as<float>() + o0 * FF2, hh.as<uint16_t>() + o0 * FF, ne, st);
            if (lf.had_d) kern::hadamard_rows_f16(hh.as<uint16_t>() + o0 * FF, ne, FF, lf.had_block, sh, st);
            gemm.f16(hh.as<uint16_t>() + o0 * FF, dqd.as<uint16_t>(), dm.as<float>() + o0 * N, ne, N, FF);
        }
    };
    // one class chain of a batch on a stream (the chunk stream's form)
    auto class_launch = [&](int c, int e0, int e1, int ne_n, int64_t n, const void* scr, const void* xin, const int32_t* srcp, void* hap, float* dmp, cudaStream_t s2) {
        fused::Batch b;
        b.e0 = e0; b.e1 = e1;
        bool any = false;
        for (int e = e0; e < e1; ++e) {
            const bool mine = cls_of_e[(size_t) e] == c;
            b.blob[e - e0] = mine ? blob[(size_t) e] : nullptr;
            any |= mine;
        }
        if (any) fused::experts_native(b, geom(c), ne_n, n, scr, xin, srcp, hap, dmp, s2);
    };
    auto fused_run = [&](bool lanes) {
        if (lf.had_gu) { kern::hadamard_rows(x_dev.as<float>(), xr.as<float>(), T, N, lf.had_block, sx, st); fused::quantize_act_native(xr.as<float>(), T, N, xa.p, st); }
        else fused::quantize_act_native(x_dev.as<float>(), T, N, xa.p, st);
        fused::group(ids_dev.as<int32_t>(), rows, K, E, scratch.p, slot.as<int32_t>(), fsrc.as<int32_t>(), st);
        if (lf.had_d) fused::set_down_rotation(true, sh);
        cudaStream_t ls[3] = {nullptr, nullptr, nullptr};
        cudaEvent_t fork = nullptr, join[3] = {nullptr, nullptr, nullptr};
        if (lanes) {
            ck(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming), "event");
            for (int i = 0; i < 3; ++i) { ck(cudaStreamCreateWithFlags(&ls[i], cudaStreamNonBlocking), "stream"); ck(cudaEventCreateWithFlags(&join[i], cudaEventDisableTiming), "event"); }
        }
        for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
            const int e1 = std::min(E, e0 + fused::kMaxBatch);
            if (lanes) ck(cudaEventRecord(fork, st), "fork");
            unsigned used = 0;
            int put = 0;
            for (size_t c = 0; c < cls.size(); ++c) {
                bool any = false;
                for (int e = e0; e < e1; ++e) any |= cls_of_e[(size_t) e] == (int) c;
                if (!any) continue;
                cudaStream_t s2 = st;
                const int lane = lanes ? put++ % 4 : 0;
                if (lane > 0) {
                    s2 = ls[lane - 1];
                    if (((used >> lane) & 1u) == 0) { ck(cudaStreamWaitEvent(s2, fork, 0), "wait"); used |= 1u << lane; }
                }
                class_launch((int) c, e0, e1, E, rows, scratch.p, xa.p, fsrc.as<int32_t>(), ha.p, dm.as<float>(), s2);
            }
            for (int lane = 1; lane < 4; ++lane)
                if ((used >> lane) & 1u) { ck(cudaEventRecord(join[lane - 1], ls[lane - 1]), "join"); ck(cudaStreamWaitEvent(st, join[lane - 1], 0), "join wait"); }
        }
        if (lf.had_d) fused::set_down_rotation(false, nullptr);
        ck(cudaStreamSynchronize(st), "fused");
        if (lanes) {
            for (int i = 0; i < 3; ++i) { cudaStreamDestroy(ls[i]); cudaEventDestroy(join[i]); }
            cudaEventDestroy(fork);
        }
    };
    // the walk's groups: entries in id order, at most `group` a group and at most G rows (an expert with more rows gives several entries)
    std::vector<float> walk_out;
    auto walk_run = [&](int group, int64_t G) {
        walk_out.assign((size_t) rows * N, 0.0f);
        if (lf.had_gu) { kern::hadamard_rows(x_dev.as<float>(), xr.as<float>(), T, N, lf.had_block, sx, st); fused::quantize_act_native(xr.as<float>(), T, N, xa.p, st); }
        else fused::quantize_act_native(x_dev.as<float>(), T, N, xa.p, st);
        struct Ent { int e; int64_t r0, nr; };
        std::vector<Ent> ents;
        for (int32_t e : r.order)
            for (int64_t q = r.off[(size_t) e]; q < r.off[(size_t) e] + r.cnt[(size_t) e]; q += G) ents.push_back({e, q, std::min<int64_t>(G, r.off[(size_t) e] + r.cnt[(size_t) e] - q)});
        Dev gscr(fused::group_bytes(G, group)), gha(fused::act_bytes(G, FF)), gdm((size_t) G * N * 4), gb((size_t) (group + 1) * 4);
        std::vector<float> back((size_t) G * N);
        for (size_t j = 0; j < ents.size();) {
            const size_t j0 = j;
            const int64_t r0 = ents[j].r0;
            int64_t nr = 0;
            while (j < ents.size() && (int) (j - j0) < group && nr + ents[j].nr <= G) { nr += ents[j].nr; ++j; }
            const int ngx = (int) (j - j0);
            std::vector<int32_t> bh((size_t) ngx + 1);
            for (int i = 0; i < ngx; ++i) bh[(size_t) i] = (int32_t) (ents[j0 + (size_t) i].r0 - r0);
            bh[(size_t) ngx] = (int32_t) nr;
            ck(cudaMemcpyAsync(gb.p, bh.data(), bh.size() * 4, cudaMemcpyHostToDevice, st), "bounds");   // (in the stream: a small pageable copy may still be on its way when cudaMemcpy returns)
            fused::group_bounds(gb.as<int32_t>(), ngx, gscr.p, st);
            if (lf.had_d) fused::set_down_rotation(true, sh);
            for (size_t c = 0; c < cls.size(); ++c) {
                fused::Batch b;
                b.e0 = 0; b.e1 = ngx;
                bool any = false;
                for (int i = 0; i < ngx; ++i) {
                    const int e = ents[j0 + (size_t) i].e;
                    const bool mine = cls_of_e[(size_t) e] == (int) c;
                    b.blob[i] = mine ? blob[(size_t) e] : nullptr;
                    any |= mine;
                }
                if (any) fused::experts_native(b, geom((int) c), ngx, nr, gscr.p, xa.p, src_dev.as<int32_t>() + r0, gha.p, gdm.as<float>(), st);
            }
            if (lf.had_d) fused::set_down_rotation(false, nullptr);
            ck(cudaStreamSynchronize(st), "walk group");
            ck(cudaMemcpy(back.data(), gdm.p, (size_t) nr * N * 4, cudaMemcpyDeviceToHost), "walk rows");
            std::memcpy(walk_out.data() + (size_t) r0 * N, back.data(), (size_t) nr * N * 4);
        }
        ck(cudaDeviceSynchronize(), "walk end");
    };

    // MMQ: run_impl's mixed_mmq form (a short chunk of a mixed layer), with its class order and class groups
    std::string mmq_why;
    std::vector<int32_t> mmq_row_of;
    auto mmq_run = [&]() -> bool {
        if (!mmq::ql_short_built()) { mmq_why = "no MMQ tile for types 182..194 in this build (STRATA_QL_MMQ_SHORT is off)"; return false; }
        if (std::string e; !mmq::set_bih3(true, e)) { mmq_why = e; return false; }
        auto mat_bytes = [](int t, int64_t rws, int64_t cols) { return (size_t) rws * (size_t) (cols / 128) * (size_t) (2 + 4 * (t - 180)); };   // prefill.cpp ql_matrix_bytes
        constexpr size_t TAIL = 4096;   // prefill.cpp MMQ_TAIL
        std::vector<int32_t> corder(r.order);
        std::stable_sort(corder.begin(), corder.end(), [&](int32_t a, int32_t c) { return cls_of_e[(size_t) a] < cls_of_e[(size_t) c]; });
        std::vector<int32_t> off2((size_t) E, 0), src2((size_t) rows);
        {
            int32_t at = 0;
            for (int32_t e : corder) { off2[(size_t) e] = at; at += r.cnt[(size_t) e]; }
            std::vector<int32_t> fill(off2);
            mmq_row_of.resize((size_t) rows);
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t p = fill[(size_t) ids[i]]++;
                mmq_row_of[i] = p;
                src2[(size_t) p] = (int32_t) (i / (size_t) K);
            }
        }
        struct Grp { size_t j0; int n; };
        std::vector<Grp> grps;
        for (size_t j = 0; j < corder.size();) {
            size_t q = j;
            while (q < corder.size() && q - j < (size_t) GROUP && cls_of_e[(size_t) corder[q]] == cls_of_e[(size_t) corder[j]]) ++q;
            grps.push_back({j, (int) (q - j)});
            j = q;
        }
        const size_t n = corder.size(), ng = grps.size();
        std::vector<int32_t> bh(n + 1 + ng * (GROUP + 1));
        for (size_t j = 0; j < n; ++j) bh[j] = off2[(size_t) corder[j]];
        bh[n] = (int32_t) rows;
        int64_t maxall = 0;
        for (int32_t e : corder) maxall = std::max<int64_t>(maxall, r.cnt[(size_t) e]);
        for (size_t g = 0; g < ng; ++g)
            for (size_t i = 0; i <= (size_t) GROUP; ++i) bh[n + 1 + g * (GROUP + 1) + i] = bh[std::min(grps[g].j0 + (size_t) grps[g].n, grps[g].j0 + i)] - bh[grps[g].j0];
        size_t gub_max = 0, db_max = 0;
        for (const cpu::NativeFmt& f : cls) { gub_max = std::max(gub_max, mat_bytes(f.gu_type, FF2, N)); db_max = std::max(db_max, mat_bytes(f.d_type, N, FF)); }
        Dev xq(mmq::q8_bytes(rows, N)), hq(mmq::q8_bytes(rows, FF)), h32((size_t) rows * FF * 4), bounds(bh.size() * 4);
        Dev ident((size_t) mmq::mmq_ids_table_rows((uint64_t) rows, (uint64_t) maxall) * 4), src2_dev((size_t) rows * 4);
        Dev grp_gu((size_t) GROUP * gub_max + TAIL), grp_d((size_t) GROUP * db_max + TAIL);
        mmq::Context ctx;
        ck(cudaMemcpy(bounds.p, bh.data(), bh.size() * 4, cudaMemcpyHostToDevice), "mmq bounds");
        ck(cudaMemcpy(src2_dev.p, src2.data(), src2.size() * 4, cudaMemcpyHostToDevice), "mmq src");
        ck(cudaDeviceSynchronize(), "mmq uploads");
        mmq::iota(ident.as<int32_t>(), (int64_t) (ident.n / 4), st);
        const float* xin = x_dev.as<float>();
        if (lf.had_gu) { kern::hadamard_rows(x_dev.as<float>(), xr.as<float>(), T, N, lf.had_block, sx, st); xin = xr.as<float>(); }
        mmq::quantize(xin, src2_dev.as<int32_t>(), xq.p, lf.gu_type, N, N, rows, st);
        for (size_t g = 0; g < ng; ++g) {
            const size_t j0 = grps[g].j0;
            const int ngx = grps[g].n;
            const cpu::NativeFmt& fe = cls[(size_t) cls_of_e[(size_t) corder[j0]]];
            const size_t gub = mat_bytes(fe.gu_type, FF2, N), db = mat_bytes(fe.d_type, N, FF);
            int64_t maxr = 0;
            for (int i = 0; i < ngx; ++i) {
                const int32_t e = corder[j0 + (size_t) i];
                maxr = std::max<int64_t>(maxr, r.cnt[(size_t) e]);
                mmq::gather_r1q2(blob[(size_t) e], fe.gu_type - 180, fe.d_type - 180, N, FF, fe.up_off, fe.down_off, fe.sc_off, fe.p2,
                                 grp_gu.as<uint8_t>() + (size_t) i * gub, grp_d.as<uint8_t>() + (size_t) i * db, st, i + 1 == ngx ? TAIL : 0);
            }
            const int64_t r0 = bh[j0], nr = bh[j0 + (size_t) ngx] - r0;
            mmq::Product pg;
            pg.w = grp_gu.p; pg.type = fe.gu_type; pg.w_rows = FF2; pg.w_cols = N; pg.expert_bytes = gub;
            pg.n = ngx; pg.xq = xq.p; pg.bounds = bounds.as<int32_t>() + j0; pg.ids = ident.as<int32_t>();
            pg.total_rows = rows; pg.max_rows = maxr; pg.dst = gu.as<float>(); pg.ld_dst = FF2;
            ctx.run(pg, st);
            mmq::swiglu(gu.as<float>() + r0 * FF2, h32.as<float>() + r0 * FF, nr, FF, false, st);
            if (lf.had_d) kern::hadamard_rows(h32.as<float>() + r0 * FF, h32.as<float>() + r0 * FF, nr, FF, lf.had_block, sh, st);
            mmq::quantize(h32.as<float>() + r0 * FF, nullptr, hq.p, fe.d_type, FF, FF, nr, st);
            mmq::Product pd;
            pd.w = grp_d.p; pd.type = fe.d_type; pd.w_rows = N; pd.w_cols = FF; pd.expert_bytes = db;
            pd.n = ngx; pd.xq = hq.p; pd.bounds = bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
            pd.ids = ident.as<int32_t>(); pd.total_rows = nr; pd.max_rows = maxr; pd.dst = dm.as<float>() + r0 * N;
            pd.ld_dst = N;
            ctx.run(pd, st);
        }
        ck(cudaStreamSynchronize(st), "mmq");
        return true;
    };

    // sampled pairs: up to per_class of every class of the layer, spread over the rows
    std::vector<size_t> pick;
    {
        std::map<int, int> taken;
        std::vector<size_t> order((size_t) rows);
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i : order) {
            const int c = cls_of_e[(size_t) ids[i]];
            if (taken[c] < so.per_class) { ++taken[c]; pick.push_back(i); }
        }
        std::sort(pick.begin(), pick.end());
    }
    // the CPU references of the sampled pairs
    std::vector<RefOut> refs(pick.size());
    {
        std::vector<std::thread> th;
        std::vector<std::exception_ptr> thrown(64);
        const int nth = std::max(1, std::min(12, (int) std::thread::hardware_concurrency()));
        for (int w = 0; w < nth; ++w)
            th.emplace_back([&, w] {
                try {
                for (size_t j = (size_t) w; j < pick.size(); j += (size_t) nth) {
                    const size_t i = pick[j];
                    const int e = ids[i];
                    const cpu::NativeFmt& f = lay.fmt_of(layer, e);
                    const DecodedExpert d = decode_expert(f, host[(size_t) e].data());
                    refs[j] = reference(f, d, x.data() + (i / (size_t) K) * (size_t) N);
                }
                } catch (...) { thrown[(size_t) w] = std::current_exception(); }
            });
        for (auto& t : th) t.join();
        for (const std::exception_ptr& p : thrown) if (p) std::rethrow_exception(p);
    }

    std::printf("== SYNC layer %d: %d classes, %d tokens x %d (rows %lld), %s rows, %zu sampled pairs, hadamard gate/up %d down %d (block %d)\n", layer, (int) cls.size(), T, K,
                (long long) rows, real_rows ? "the engine's own" : "synthetic", pick.size(), (int) lf.had_gu, (int) lf.had_d, lf.had_block);
    auto download = [&](std::vector<float>& out) {
        out.resize((size_t) rows * N);
        ck(cudaMemcpy(out.data(), dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "download");
    };
    struct Got { std::string name; std::vector<float> rows_out; std::vector<int32_t> row_of; };   // per pair: its output row
    std::vector<Got> got;
    {
        Got g; g.name = "FP16"; ck(cudaMemsetAsync(dm.p, 0xff, dm.n, st), "sentinel"); fp16(); ck(cudaStreamSynchronize(st), "fp16"); download(g.rows_out); g.row_of = r.row_of; got.push_back(std::move(g));
    }
    for (int lanes = 0; lanes < 2; ++lanes) {
        Got g; g.name = lanes ? "FUSED-L" : "FUSED"; ck(cudaMemsetAsync(dm.p, 0xff, dm.n, st), "sentinel"); fused_run(lanes != 0); download(g.rows_out);
        g.row_of.resize((size_t) rows);
        ck(cudaMemcpy(g.row_of.data(), slot.p, (size_t) rows * 4, cudaMemcpyDeviceToHost), "slot");
        got.push_back(std::move(g));
    }
    for (int group : so.groups) {
        Got g; g.name = "WALK" + std::to_string(group); walk_run(std::min(group, fused::kMaxBatch), G_all); g.rows_out = walk_out; g.row_of = r.row_of; got.push_back(std::move(g));
    }
    {   // rows near G: groups cut by rows (a largest expert's rows are exactly G), and the experts of a group split across entries
        const int64_t G = std::max<int64_t>(max_rows_e, 2);
        Got g; g.name = "WALK16G"; walk_run(std::min(16, fused::kMaxBatch), G); g.rows_out = walk_out; g.row_of = r.row_of; got.push_back(std::move(g));
    }
    {
        Got g; g.name = "MMQ"; ck(cudaMemsetAsync(dm.p, 0xff, dm.n, st), "sentinel");
        if (mmq_run()) { download(g.rows_out); g.row_of = mmq_row_of; got.push_back(std::move(g)); }
    }
    // per class and for all: each path against RX, RF, RI8, and the references against each other (the int8 activations' own error)
    {   // the smallest and largest |block scale| of the sampled experts (d / 32 of a rounded point): a product under 6.1e-5 is an FP16 subnormal in the FP16 path
        double lo = 1e300, hi = 0;
        int64_t sub16 = 0, all16 = 0;
        std::set<int> seen;
        for (size_t i : pick) {
            if (!seen.insert(ids[i]).second || seen.size() > 16) continue;
            const DecodedExpert d = decode_expert(lay.fmt_of(layer, ids[i]), host[(size_t) ids[i]].data());
            for (const std::vector<double>* v : {&d.sgu, &d.sdn})
                for (double s : *v) { const double a = std::fabs(s) * 32.0; if (a > 0) { lo = std::min(lo, a); hi = std::max(hi, a); } ++all16; if (a > 0 && a < 6.1035e-5) ++sub16; }
        }
        std::printf("SYNCSCALE layer=%d experts=%zu block scale |d| min=%.3e max=%.3e, under 6.1e-5 (FP16 subnormal): %lld of %lld\n", layer, seen.size(), lo, hi, (long long) sub16, (long long) all16);
    }
    std::set<std::pair<int, int>> classes;
    for (size_t i : pick) { const cpu::NativeFmt& f = lay.fmt_of(layer, ids[i]); classes.insert({f.gu_type, f.d_type}); }
    auto report = [&](const std::string& what, const std::function<bool(size_t)>& in) {
        Rel ref_rf, ref_ri8, ri8_rf;
        for (size_t j = 0; j < pick.size(); ++j) {
            if (!in(j)) continue;
            add_ref(ref_rf, refs[j].rf, refs[j].rx);       // rounding of the points: RF against RX
            add_ref(ref_ri8, refs[j].ri8, refs[j].rx);     // int8 activations + rounding + FP16 scales: RI8 against RX
            add_ref(ri8_rf, refs[j].ri8, refs[j].rf);      // the int8 activations' (and FP16 scale's) own part
        }
        if (ref_rf.n == 0) return;
        std::printf("SYNCREF layer=%d %s n=%d points_rounding_rms=%.3e worst=%.3e  int8_total_rms=%.3e worst=%.3e  int8_activation_rms=%.3e worst=%.3e\n", layer, what.c_str(),
                    ref_rf.n, rel_rms(ref_rf), ref_rf.worst, rel_rms(ref_ri8), ref_ri8.worst, rel_rms(ri8_rf), ri8_rf.worst);
        for (const Got& g : got) {
            Rel arx, arf, ari8;
            for (size_t j = 0; j < pick.size(); ++j) {
                if (!in(j)) continue;
                const float* row = g.rows_out.data() + (size_t) g.row_of[pick[j]] * N;
                add_row(arx, row, refs[j].rx); add_row(arf, row, refs[j].rf); add_row(ari8, row, refs[j].ri8);
            }
            if (what == "all") {
                const bool f16 = g.name == "FP16";   // the FP16 path decodes the exact points: against RX; the int8 paths: against RI8
                Leave lv;
                lv.layer = layer; lv.T = T; lv.classes = (int) cls.size(); lv.path = g.name; lv.rms = rel_rms(f16 ? arx : ari8); lv.worst = f16 ? arx.worst : ari8.worst; lv.off = f16 ? arx.off1 : ari8.off1; lv.n = arx.n;
                lv.base = rel_rms(ref_ri8);   // the int8 form's own error against RX
                table.push_back(lv);
            }
            std::printf("SYNCROW layer=%d %s path=%s n=%d vs_exact_rms=%.3e worst=%.3e vs_rounded_rms=%.3e vs_int8ref_rms=%.3e worst=%.3e rows_over_1e-2_of_int8ref=%d\n", layer, what.c_str(),
                        g.name.c_str(), arx.n, rel_rms(arx), arx.worst, rel_rms(arf), rel_rms(ari8), ari8.worst, ari8.off1);
        }
    };
    report("all", [&](size_t) { return true; });
    for (const auto& c : classes)
        report("class=" + std::to_string(c.first) + "/" + std::to_string(c.second), [&, c](size_t j) { const cpu::NativeFmt& f = lay.fmt_of(layer, ids[pick[j]]); return f.gu_type == c.first && f.d_type == c.second; });
    // the two fused forms against each other, pair by pair (the same kernels on the same rows: lane order and grouping must not change a value by more than rounding)
    {
        Rel a, b;
        const Got &f0 = got[1], &fl = got[2], &wk = got[3 + (so.groups.size() > 1 ? 1 : 0)];
        for (size_t j = 0; j < pick.size(); ++j) {
            const float *r0 = f0.rows_out.data() + (size_t) f0.row_of[pick[j]] * N, *r1 = fl.rows_out.data() + (size_t) fl.row_of[pick[j]] * N, *r2 = wk.rows_out.data() + (size_t) wk.row_of[pick[j]] * N;
            std::vector<double> d0(r0, r0 + N);
            add_row(a, r1, d0);
            add_row(b, r2, d0);
        }
        std::printf("SYNCSAME layer=%d FUSED-L vs FUSED rms=%.3e worst=%.3e   WALK (2nd size) vs FUSED rms=%.3e worst=%.3e\n", layer, rel_rms(a), a.worst, rel_rms(b), b.worst);
    }
    if (!mmq_why.empty()) std::printf("SYNCROW layer=%d path=MMQ n/a (%s)\n", layer, mmq_why.c_str());
    ck(cudaDeviceSynchronize(), "layer end");   // (nothing in flight when the buffers below are freed)
    std::fflush(stdout);
}

inline int run(Options so) {
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    // the engine's Gemm, set up as Prefill::init sets it
    pf::Gemm gemm;
    Dev gscratch((size_t) GEMM_SCRATCH * 2), gws(GEMM_WS);
    {
        std::string e;
        if (!gemm.init_external(st, gscratch.as<uint16_t>(), GEMM_SCRATCH, gws.p, GEMM_WS, e)) throw std::runtime_error("Gemm::init_external: " + e);
        const bool f16io = pf::prompt_f16();
        gemm.set_f16_io(f16io);
        pf::set_act_f16(f16io);
    }
    namespace cpu = strata::kernels::cpu;
    std::string err;
    if (!cpu::expert_layout_load(so.pack, 48, 512, err)) { std::fprintf(stderr, "--sync: expert_layout_load: %s\n", err.c_str()); return 1; }
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    if (!lay.native || !lay.any_mixed()) { std::fprintf(stderr, "--sync: %s is not a mixed native pack\n", so.pack.c_str()); return 1; }
    if (so.experts.empty()) {
        so.experts = so.pack + "/experts.v2.bin";
        if (std::FILE* f = std::fopen(so.experts.c_str(), "rb")) std::fclose(f);
        else so.experts = so.pack + "/experts.bin";
    }
    std::vector<Leave> table;
    std::printf("sync_expert_paths: pack %s, experts file %s, %d layers, %lld experts a layer\n", so.pack.c_str(), so.experts.c_str(), (int) lay.n_layers, (long long) lay.n_expert);
    for (int l : so.layers) {
        if (l < 0 || l >= (int) lay.n_layers) { std::printf("== layer %d: out of range\n", l); continue; }
        for (int T : so.tokens) {
            try { run_layer(so, lay, l, T, gemm, st, table); }
            catch (const std::exception& e) { cudaGetLastError(); std::printf("== layer %d T=%d: SKIPPED (%s)\n", l, T, e.what()); }
            std::fflush(stdout);
        }
    }
    // one line a path, layer by layer: which size and path leaves its reference first.  OFF: rms over 2e-2 (a correct FP16 path is near 1e-3, a correct int8
    // path well under 2e-2 against RI8; the int8 form's own error against RX is the "int8 own" column)
    std::printf("\nSYNCTABLE layer  T   path     n    rms        worst      rows>1e-2  int8 own rms  verdict\n");
    for (const Leave& v : table)
        std::printf("SYNCTABLE %5d %5d %-8s %4d %.3e  %.3e  %4d/%-4d  %.3e  %s\n", v.layer, v.T, v.path.c_str(), v.n, v.rms, v.worst, v.off, v.n, v.base,
                    v.rms > 2e-2 || !std::isfinite(v.rms) ? "OFF" : "ok");
    const Leave* first = nullptr;
    for (const Leave& v : table) if (v.path.compare(0, 4, "FUSE") == 0 || v.path.compare(0, 4, "WALK") == 0) if (v.rms > 2e-2 && (first == nullptr || v.T < first->T)) first = &v;
    if (first != nullptr) std::printf("SYNCVERDICT the fused kernels leave their own int8 reference first at: layer %d, %d tokens, path %s (rms %.3e)\n", first->layer, first->T, first->path.c_str(), first->rms);
    else std::printf("SYNCVERDICT the fused kernels match their own int8 reference in every size run here (the FP16 path and the int8 form's own error are in the table)\n");
    return 0;
}


}  // namespace syncbench
