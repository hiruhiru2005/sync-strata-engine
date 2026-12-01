// tests/cuda/b3_fused_parity.cu - QuantLab (11/28, engine 2): Sync's R1Q2 / bih3 expert classes on upstream's fused prompt experts
// (moe_fused_iq.cu's native_kernel, types 180 + K) through the engine's own calls - fused::group, quantize_act_native, set_down_rotation,
// experts_native once per K class with the other classes' blobs nullptr - against a CPU reference written from the formats' definitions:
// the R1Q2 blob (codes [gate rows | up rows | down rows] of 4 K bytes a 128-value block, the scale tables gather_r1q2 reads), the trellis
// states (step t = the 16 stream bits from bit (31 - t) K, circular), the bih3 points (round_half_even(sum / 4) - 96, scale d / 32), the
// kernels' int8 activations (round to nearest even of v 127 / amax, d = amax / 127), SwiGLU, the folded down's rotation (H_128 signs, 1 /
// sqrt(128)) and H's int8.  The int32 dots are exact on both sides; the sums are taken in double here.
//   STRATA_PF_FUSED_TQ=1 b3_fused_parity [kgA kdA kgB kdB [rotate [tokens [merge [par]]]]]      exit 0 = within tolerance, 77 = not set up here
// merge 1 (only when both classes have the same K pair): all four experts in one call, as one class - its time a layer against the
// two-call run of the same K pair is what splitting a batch into class launches costs.
// par 1: each class's launches on a stream of its own, forked from the run's stream and joined into it by events - the form prefill.cpp
// runs a per-expert K layer's batch in ((2b)).  The same numbers as one call after another.
//   b3_fused_parity bench NC EPC KTOP T form kg kd [rotate]      timing only (no reference): a batch of the engine's shape - NC classes
// of EPC experts each (class c: K kg + c / kd + c, kept in 2..14), KTOP experts a token, T tokens - as class launches one after another
// (form 0), side by side as the engine deals them (form 1: the run's stream and three beside it, the classes dealt round), or every
// expert in one call (form 2: one class of K kg / kd - the least a single launch of the batch could cost).  Three timings of ten layers.
// form 3 (11/29): upstream's Gyro-S pair, TQK6 gate/up + TQK7 down (types 145 / 146, {fp16 d; qs[4 K]} a 128-value block), every expert
// in one call, the same rows and tokens - random codes (timing only; kg / kd are not read).  Upstream's per-row cost beside form 2's.
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace fused = strata::prefill::fused;

// (linked with moe_fused_iq.cu and moe_fused.cu alone) the two answers the engine's other files give, as an upstream 0.2.23 build has them:
// no MMQ (mmq_absent.cpp), no FP4 tensor-core path on this card
#if defined(__HIPCC__) || !defined(STRATA_B3_LINK_PREFILL)   // (CUDA links strata_prefill for the sync mode, which has both)
namespace strata::prefill::fp4_tc { bool available() { return false; } }
namespace strata::prefill::mmq { bool built() { return false; } }
#endif

namespace {

constexpr int NE = 2560, NF = 640, NBE = NE / 128, NBF = NF / 128, QGE = (NBE + 3) / 4, QDF = (NBF + 3) / 4;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = (uint64_t) x | ((uint64_t) y << 32);
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) r |= (uint32_t) ((v >> (8 * ((s >> (4 * k)) & 7))) & 0xFF) << (8 * k);
    return r;
}
void points(uint32_t st, int8_t (&q)[4]) {
    const uint32_t x0 = st * 0x9E3779B1u, x1 = st * 0x85EBCA6Bu, x2 = st * 0xC2B2AE35u, x3 = st * 0x27D4EB2Fu;
    const uint32_t t0 = byte_perm(x0, x1, 0x5321u), t1 = byte_perm(x1, x2, 0x6532u), t2 = byte_perm(x2, x3, 0x7653u);
    for (int j = 0; j < 4; ++j) {
        const int s = (int) ((t0 >> (8 * j)) & 255) + (int) ((t1 >> (8 * j)) & 255) + (int) ((t2 >> (8 * j)) & 255);
        int a = s >> 2;
        const int rem = s & 3;
        if (rem > 2 || (rem == 2 && (a & 1))) ++a;
        q[j] = (int8_t) (a - 96);
    }
}
void block_weights(const uint8_t* bp, int K, int8_t* w) {
    const int nbits = 32 * K;
    auto bit = [&](int i) { i %= nbits; const uint16_t wd = (uint16_t) (bp[2 * (i / 16)] | (bp[2 * (i / 16) + 1] << 8)); return (wd >> (i % 16)) & 1; };
    for (int t = 0; t < 32; ++t) {
        uint32_t st = 0;
        if (K == 8) st = ((uint32_t) bp[(t + 31) & 31] << 8) | bp[t];   // (the byte pairs of TQ2_T, tq_states.hpp)
        else for (int b = 0; b < 16; ++b) st |= (uint32_t) bit((31 - t) * K + b) << b;
        int8_t q[4];
        points(st & 0x7FFFu, q);
        for (int j = 0; j < 4; ++j) w[4 * t + j] = q[j];
    }
}
float h2f(uint16_t h) { __half_raw r; r.x = h; return __half2float(__half(r)); }
uint16_t f2h(float f) { __half_raw r = __half(__float2half(f)); return r.x; }
// the fused kernels' int8 of 32 values (quant_act_nat_kernel, the H epilogue, rot_quant_h_kernel)
void q8(const float* x, int8_t* c, float& d) {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::fmax(am, std::fabs(std::isfinite(x[i]) ? x[i] : 0.0f));
    d = am / 127.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
        c[i] = am > 0.0f ? (int8_t) std::max(-127, std::min(127, (int) std::nearbyint(v * (127.0f / am)))) : 0;
    }
}
struct Expert {
    int kg = 0, kd = 0;
    std::vector<int8_t> gu, dn;
    std::vector<float> sgu, sdn;
};

}  // namespace

#if !defined(__HIPCC__)
#include "sync_expert_paths.hpp"
#endif

int bench(int argc, char** argv) {
    if (argc < 9) { std::fprintf(stderr, "b3_fused_parity bench NC EPC KTOP T form kg kd [rotate]\n"); return 2; }
    const int NC = std::atoi(argv[2]), EPC = std::atoi(argv[3]), KTOP = std::atoi(argv[4]), T = std::atoi(argv[5]), form = std::atoi(argv[6]);
    const int kg0 = std::atoi(argv[7]), kd0 = std::atoi(argv[8]);
    const bool rotate = argc > 9 ? std::atoi(argv[9]) != 0 : true;
    const int NX = NC * EPC, n = T * KTOP;
    if (NC < 1 || EPC < 1 || NX > fused::kMaxBatch || KTOP < 1 || KTOP > NX || T < 1) { std::fprintf(stderr, "b3_fused_parity bench: bad shape\n"); return 2; }
    auto kk = [](int k) { return std::max(2, std::min(14, k)); };
    std::mt19937 rng(1129);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f), P(0.5f, 1.5f);
    std::vector<fused::NativeGeom> geo((size_t) NC);
    const bool tqk = form == 3;   // (11/29) upstream's TQK6 / TQK7 pair
    if (tqk && !fused::native_supported(145, 146)) { std::fprintf(stderr, "b3_fused_parity bench: the TQK6 / TQK7 pair is not set up here (STRATA_PF_FUSED_TQ=1)\n"); return 77; }
    for (int c = 0; c < NC && !tqk; ++c) {
        const int kg = form == 2 ? kk(kg0) : kk(kg0 + c), kd = form == 2 ? kk(kd0) : kk(kd0 + c);
        if (!fused::native_supported(180 + kg, 180 + kd)) { std::fprintf(stderr, "b3_fused_parity bench: the bih3 classes are not set up here\n"); return 77; }
        fused::NativeGeom& g = geo[(size_t) c];
        g.gu_type = 180 + kg; g.d_type = 180 + kd;
        g.gu_row = (size_t) NBE * 4 * kg; g.d_row = (size_t) NBF * 4 * kd;
        g.up_off = (size_t) NF * g.gu_row; g.down_off = 2 * g.up_off;
        g.sc_off = (g.down_off + (size_t) NE * g.d_row + 3) / 4 * 4;
        for (auto& m : g.p2) for (float& v : m) v = P(rng);
        if (form == 2 && c > 0) g = geo[0];
    }
    const size_t g_sc = (size_t) NF * 2 + NBE * 2 + (size_t) NF * QGE;
    std::vector<uint8_t*> dblob((size_t) NX);
    if (tqk) {   // (11/29) TQK6 gate/up, TQK7 down: 2 + 4 K bytes a 128-value block, d first; every block's d a small fp16, the codes random
        fused::NativeGeom& g = geo[0];
        g.gu_type = 145; g.d_type = 146;
        g.gu_row = (size_t) NBE * (2 + 4 * 6); g.d_row = (size_t) NBF * (2 + 4 * 7);
        g.up_off = (size_t) NF * g.gu_row; g.down_off = 2 * g.up_off;
        for (int c = 1; c < NC; ++c) geo[(size_t) c] = g;
        for (int e = 0; e < NX; ++e) {
            std::vector<uint8_t> b(g.down_off + (size_t) NE * g.d_row + 16);
            for (auto& v : b) v = (uint8_t) rng();
            const uint16_t h = f2h(0.01f);
            for (size_t o = 0; o < g.down_off; o += 2 + 4 * 6) std::memcpy(&b[o], &h, 2);
            for (size_t o = g.down_off; o + 2 + 4 * 7 <= g.down_off + (size_t) NE * g.d_row; o += 2 + 4 * 7) std::memcpy(&b[o], &h, 2);
            ck(cudaMalloc(&dblob[(size_t) e], b.size()), "blob");
            ck(cudaMemcpy(dblob[(size_t) e], b.data(), b.size(), cudaMemcpyHostToDevice), "blob copy");
        }
    }
    for (int e = 0; e < NX && !tqk; ++e) {
        const fused::NativeGeom& g = geo[(size_t) (e / EPC)];
        std::vector<uint8_t> b(g.sc_off + 2 * g_sc + (size_t) NE * 2 + NBF * 2 + (size_t) NE * QDF + 16);
        for (size_t i = 0; i < g.sc_off; ++i) b[i] = (uint8_t) rng();
        auto tables = [&](size_t base, int rows, int nb, int qbn) {
            for (int r = 0; r < rows; ++r) { const uint16_t h = f2h(0.02f * P(rng)); std::memcpy(&b[base + 2 * r], &h, 2); }
            for (int k = 0; k < nb; ++k) { const uint16_t h = f2h(P(rng)); std::memcpy(&b[base + 2 * rows + 2 * k], &h, 2); }
            for (int i = 0; i < rows * qbn; ++i) b[base + 2 * rows + 2 * nb + i] = (uint8_t) rng();
        };
        tables(g.sc_off, NF, NBE, QGE);
        tables(g.sc_off + g_sc, NF, NBE, QGE);
        tables(g.sc_off + 2 * g_sc, NE, NBF, QDF);
        ck(cudaMalloc(&dblob[(size_t) e], b.size()), "blob");
        ck(cudaMemcpy(dblob[(size_t) e], b.data(), b.size(), cudaMemcpyHostToDevice), "blob copy");
    }
    std::vector<int32_t> ids((size_t) n), perm((size_t) NX);
    for (int t = 0; t < T; ++t) {   // KTOP distinct experts a token
        for (int e = 0; e < NX; ++e) perm[(size_t) e] = e;
        for (int k = 0; k < KTOP; ++k) {
            const int j = k + (int) (rng() % (uint32_t) (NX - k));
            std::swap(perm[(size_t) k], perm[(size_t) j]);
            ids[(size_t) t * KTOP + k] = perm[(size_t) k];
        }
    }
    std::vector<float> x((size_t) T * NE), signs(NF);
    for (float& v : x) v = U(rng);
    for (float& v : signs) v = (rng() & 1) ? 1.0f : -1.0f;
    float *dx, *ddm, *dsg;
    void *dxa, *dha, *dscr;
    int32_t *dids, *dslot, *dsrc;
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMalloc(&dxa, fused::act_bytes(T, NE)), "xa");
    ck(cudaMalloc(&dha, fused::act_bytes(n, NF)), "ha");
    ck(cudaMalloc(&ddm, (size_t) n * NE * 4), "dm");
    ck(cudaMalloc(&dsg, NF * 4), "signs");
    ck(cudaMalloc(&dscr, fused::group_bytes(n, NX)), "scratch");
    ck(cudaMalloc(&dids, (size_t) n * 4), "ids");
    ck(cudaMalloc(&dslot, (size_t) n * 4), "slot");
    ck(cudaMalloc(&dsrc, (size_t) n * 4), "src");
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsg, signs.data(), NF * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
    cudaMemset(ddm, 0, (size_t) n * NE * 4);
    cudaStream_t s_main = nullptr, s_lane[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_fork = nullptr, ev_join[3] = {nullptr, nullptr, nullptr};
    ck(cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "event");
    for (int i = 0; i < 3; ++i) {
        ck(cudaStreamCreateWithFlags(&s_lane[i], cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&ev_join[i], cudaEventDisableTiming), "event");
    }
    auto run = [&]() {
        fused::quantize_act_native(dx, T, NE, dxa, s_main);
        fused::group(dids, n, KTOP, NX, dscr, dslot, dsrc, s_main);
        fused::set_down_rotation(rotate, rotate ? dsg : nullptr);
        if (form == 2 || tqk) {
            fused::Batch b;
            b.e0 = 0; b.e1 = NX;
            for (int e = 0; e < NX; ++e) b.blob[e] = dblob[(size_t) e];
            fused::experts_native(b, geo[0], NX, n, dscr, dxa, dsrc, dha, ddm, s_main);
        } else {
            const bool lanes = form == 1 && NC > 1;
            if (lanes) ck(cudaEventRecord(ev_fork, s_main), "fork");
            unsigned used = 0;
            for (int c = 0; c < NC; ++c) {   // (prefill.cpp ql_b3_class_launches: lane 0 the run's stream, the classes dealt round)
                fused::Batch b;
                b.e0 = 0; b.e1 = NX;
                for (int e = 0; e < NX; ++e) b.blob[e] = e / EPC == c ? dblob[(size_t) e] : nullptr;
                cudaStream_t st = s_main;
                const int lane = lanes ? c % 4 : 0;
                if (lane > 0) {
                    st = s_lane[lane - 1];
                    if (((used >> lane) & 1u) == 0) { ck(cudaStreamWaitEvent(st, ev_fork, 0), "fork wait"); used |= 1u << lane; }
                }
                fused::experts_native(b, geo[(size_t) c], NX, n, dscr, dxa, dsrc, dha, ddm, st);
            }
            for (int lane = 1; lane < 4; ++lane)
                if ((used >> lane) & 1u) {
                    ck(cudaEventRecord(ev_join[lane - 1], s_lane[lane - 1]), "join");
                    ck(cudaStreamWaitEvent(s_main, ev_join[lane - 1], 0), "join wait");
                }
        }
        fused::set_down_rotation(false, nullptr);
    };
    run();
    ck(cudaDeviceSynchronize(), "run");
    float ms3[3] = {0, 0, 0};
    for (int r = 0; r < 3; ++r) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, s_main);
        for (int i = 0; i < 10; ++i) run();
        cudaEventRecord(e1, s_main);
        ck(cudaEventSynchronize(e1), "timing");
        cudaEventElapsedTime(&ms3[r], e0, e1);
    }
    if (tqk)
        std::printf("b3_fused_parity bench: TQK6 / TQK7 (upstream's Gyro-S pair), %d experts in one call, top-%d, %d tokens = %d rows, rotate %d: ms a layer %.3f %.3f %.3f\n",
                    NX, KTOP, T, n, (int) rotate, ms3[0] / 10.0f, ms3[1] / 10.0f, ms3[2] / 10.0f);
    else
    std::printf("b3_fused_parity bench: %d classes x %d experts, top-%d of %d, %d tokens = %d rows, rotate %d, %s (K %d/%d%s): ms a layer %.3f %.3f %.3f\n",
                NC, EPC, KTOP, NX, T, n, (int) rotate, form == 2 ? "one call" : form == 1 ? "side by side" : "one after another", kk(kg0), kk(kd0),
                form == 2 ? "" : " upward by class", ms3[0] / 10.0f, ms3[1] / 10.0f, ms3[2] / 10.0f);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) return bench(argc, argv);
#if !defined(__HIPCC__)
    if (argc > 2 && std::strcmp(argv[1], "sync") == 0) {   // b3_fused_parity sync PACKDIR [layers=0,12,24,36,47] [tokens=1,16,256] [per-class=8] [group=1,16,48,128] [g=ROWS] [experts=FILE] [real=DIR] [seed=N] [skew=S]
        syncbench::Options so;
        so.pack = argv[2];
        auto ints = [](const std::string& s) { std::vector<int> v; for (size_t a = 0; a < s.size();) { size_t c = s.find(',', a); if (c == std::string::npos) c = s.size(); v.push_back(std::atoi(s.substr(a, c - a).c_str())); a = c + 1; } return v; };
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            const size_t q = a.find('=');
            const std::string k = a.substr(0, q), v = q == std::string::npos ? std::string() : a.substr(q + 1);
            if (k == "layers") so.layers = ints(v);
            else if (k == "tokens") so.tokens = ints(v);
            else if (k == "per-class") so.per_class = std::max(1, std::atoi(v.c_str()));
            else if (k == "group") so.groups = ints(v);
            else if (k == "g") so.g_rows = std::atoll(v.c_str());
            else if (k == "experts") so.experts = v;
            else if (k == "real") so.real_dir = v;
            else if (k == "seed") so.seed = (unsigned) std::atoll(v.c_str());
            else if (k == "skew") so.skew = std::atof(v.c_str());
            else { std::fprintf(stderr, "b3_fused_parity sync: unknown argument %s\n", argv[i]); return 1; }
        }
        try { return syncbench::run(so); }
        catch (const std::exception& e) { std::fprintf(stderr, "b3_fused_parity sync: %s\n", e.what()); return 1; }
    }
#endif
    const int kgA = argc > 1 ? std::atoi(argv[1]) : 6, kdA = argc > 2 ? std::atoi(argv[2]) : 7;
    const int kgB = argc > 3 ? std::atoi(argv[3]) : 12, kdB = argc > 4 ? std::atoi(argv[4]) : 14;
    const bool rotate = argc > 5 ? std::atoi(argv[5]) != 0 : true;
    const int T = argc > 6 ? std::atoi(argv[6]) : 300;
    const bool merge = argc > 7 && std::atoi(argv[7]) != 0 && kgA == kgB && kdA == kdB;
    const bool par = argc > 8 && std::atoi(argv[8]) != 0 && !merge;
    const int KTOP = 2, NX = 4;   // experts 0, 1: class A; 2, 3: class B
    if (!fused::native_supported(180 + kgA, 180 + kdA) || !fused::native_supported(180 + kgB, 180 + kdB)) {
        std::fprintf(stderr, "b3_fused_parity: the bih3 classes are not set up here (STRATA_PF_FUSED=1 STRATA_PF_FUSED_TQ=1, sm_80+)\n");
        return 77;
    }
    std::mt19937 rng(1128);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f), P(0.5f, 1.5f);
    std::vector<std::vector<uint8_t>> blobs(NX);
    std::vector<Expert> ex(NX);
    std::vector<fused::NativeGeom> geo(2);
    for (int c = 0; c < 2; ++c) {
        const int kg = c ? kgB : kgA, kd = c ? kdB : kdA;
        fused::NativeGeom& g = geo[c];
        g.gu_type = 180 + kg; g.d_type = 180 + kd;
        g.gu_row = (size_t) NBE * 4 * kg; g.d_row = (size_t) NBF * 4 * kd;
        g.up_off = (size_t) NF * g.gu_row; g.down_off = 2 * g.up_off;
        g.sc_off = (g.down_off + (size_t) NE * g.d_row + 3) / 4 * 4;
        for (auto& m : g.p2) for (float& v : m) v = P(rng);
    }
    if (merge) geo[1] = geo[0];   // (one class: one set of scale tables; the reference reads geo[e / 2] as before)
    const size_t g_sc = (size_t) NF * 2 + NBE * 2 + (size_t) NF * QGE;
    for (int e = 0; e < NX; ++e) {
        const fused::NativeGeom& g = geo[e / 2];
        const int kg = g.gu_type - 180, kd = g.d_type - 180;
        auto& b = blobs[e];
        b.resize(g.sc_off + 2 * g_sc + (size_t) NE * 2 + NBF * 2 + (size_t) NE * QDF + 16);
        for (size_t i = 0; i < g.sc_off; ++i) b[i] = (uint8_t) rng();
        auto tables = [&](size_t base, int rows, int nb, int qbn) {
            for (int r = 0; r < rows; ++r) { const uint16_t h = f2h(0.02f * P(rng)); std::memcpy(&b[base + 2 * r], &h, 2); }
            for (int k = 0; k < nb; ++k) { const uint16_t h = f2h(P(rng)); std::memcpy(&b[base + 2 * rows + 2 * k], &h, 2); }
            for (int i = 0; i < rows * qbn; ++i) b[base + 2 * rows + 2 * nb + i] = (uint8_t) rng();
        };
        tables(g.sc_off, NF, NBE, QGE);
        tables(g.sc_off + g_sc, NF, NBE, QGE);
        tables(g.sc_off + 2 * g_sc, NE, NBF, QDF);
        auto dval = [&](size_t base, int rows, int nb, int qbn, int m, int r, int k) {
            uint16_t rb, cs;
            std::memcpy(&rb, &b[base + 2 * r], 2);
            std::memcpy(&cs, &b[base + 2 * rows + 2 * k], 2);
            const int q = (b[base + 2 * rows + 2 * nb + r * qbn + (k >> 2)] >> (2 * (k & 3))) & 3;
            return h2f(f2h(h2f(cs) * g.p2[m][q] * h2f(rb))) / 32.0f;
        };
        Expert& X = ex[e];
        X.kg = kg; X.kd = kd;
        X.gu.resize((size_t) 2 * NF * NE); X.sgu.resize((size_t) 2 * NF * NBE);
        X.dn.resize((size_t) NE * NF); X.sdn.resize((size_t) NE * NBF);
        for (int m = 0; m < 2; ++m)
            for (int r = 0; r < NF; ++r)
                for (int k = 0; k < NBE; ++k) {
                    const size_t row = (size_t) m * NF + r;
                    block_weights(&b[(m ? g.up_off : 0) + (size_t) r * g.gu_row + (size_t) k * 4 * kg], kg, &X.gu[row * NE + 128 * k]);
                    X.sgu[row * NBE + k] = dval(g.sc_off + m * g_sc, NF, NBE, QGE, m, r, k);
                }
        for (int r = 0; r < NE; ++r)
            for (int k = 0; k < NBF; ++k) {
                block_weights(&b[g.down_off + (size_t) r * g.d_row + (size_t) k * 4 * kd], kd, &X.dn[(size_t) r * NF + 128 * k]);
                X.sdn[(size_t) r * NBF + k] = dval(g.sc_off + 2 * g_sc, NE, NBF, QDF, 2, r, k);
            }
    }
    // routing: token t's two experts, distinct
    const int n = T * KTOP;
    std::vector<int32_t> ids(n);
    for (int t = 0; t < T; ++t) {
        const int a = (int) (rng() % NX);
        int b2 = (int) (rng() % (NX - 1));
        if (b2 >= a) ++b2;
        ids[2 * t] = a; ids[2 * t + 1] = b2;
    }
    std::vector<float> x((size_t) T * NE), signs(NF);
    for (float& v : x) v = U(rng);
    for (float& v : signs) v = (rng() & 1) ? 1.0f : -1.0f;

    // ---- reference: pair i (token i / 2, expert ids[i]) -> its down row
    std::vector<int8_t> xc((size_t) T * NE);
    std::vector<float> xd((size_t) T * NE / 32);
    for (size_t b = 0; b < xd.size(); ++b) q8(&x[32 * b], &xc[32 * b], xd[b]);
    std::vector<float> dref((size_t) n * NE);
    const float hs = 0.08838834764831845f;
    for (int i = 0; i < n; ++i) {
        const Expert& X = ex[ids[i]];
        const int t = i / KTOP;
        std::vector<float> hrow(NF);
        for (int f = 0; f < NF; ++f) {
            double gu2[2];
            for (int m = 0; m < 2; ++m) {
                const int8_t* w = &X.gu[((size_t) m * NF + f) * NE];
                double s = 0.0;
                for (int b = 0; b < NE / 32; ++b) {
                    int dot = 0;
                    for (int k = 0; k < 32; ++k) dot += (int) w[32 * b + k] * (int) xc[(size_t) t * NE + 32 * b + k];
                    s += (double) dot * (double) X.sgu[((size_t) m * NF + f) * NBE + b / 4] * (double) xd[(size_t) t * NE / 32 + b];
                }
                gu2[m] = s;
            }
            const float g = (float) gu2[0], u = (float) gu2[1];
            hrow[f] = g / (1.0f + std::exp(-g)) * u;
        }
        if (rotate) {
            for (int f = 0; f < NF; ++f) hrow[f] *= signs[f];
            for (int b = 0; b < NF / 128; ++b) {
                float* v = &hrow[128 * b];
                for (int len = 1; len < 128; len <<= 1)
                    for (int i2 = 0; i2 < 128; ++i2)
                        if ((i2 & len) == 0) { const float a = v[i2], c = v[i2 + len]; v[i2] = a + c; v[i2 + len] = a - c; }
                for (int i2 = 0; i2 < 128; ++i2) v[i2] *= hs;
            }
        }
        int8_t hc[NF];
        float hd[NF / 32];
        for (int b = 0; b < NF / 32; ++b) q8(&hrow[32 * b], &hc[32 * b], hd[b]);
        for (int o = 0; o < NE; ++o) {
            const int8_t* w = &X.dn[(size_t) o * NF];
            double s = 0.0;
            for (int b = 0; b < NF / 32; ++b) {
                int dot = 0;
                for (int k = 0; k < 32; ++k) dot += (int) w[32 * b + k] * (int) hc[32 * b + k];
                s += (double) dot * (double) X.sdn[(size_t) o * NBF + b / 4] * (double) hd[b];
            }
            dref[(size_t) i * NE + o] = (float) s;
        }
    }

    // ---- the engine's calls
    std::vector<uint8_t*> dblob(NX);
    for (int e = 0; e < NX; ++e) {
        ck(cudaMalloc(&dblob[e], blobs[e].size()), "blob");
        ck(cudaMemcpy(dblob[e], blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice), "blob copy");
    }
    float *dx, *ddm, *dsg;
    void *dxa, *dha, *dscr;
    int32_t *dids, *dslot, *dsrc;
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMalloc(&dxa, fused::act_bytes(T, NE)), "xa");
    ck(cudaMalloc(&dha, fused::act_bytes(n, NF)), "ha");
    ck(cudaMalloc(&ddm, (size_t) n * NE * 4), "dm");
    ck(cudaMalloc(&dsg, NF * 4), "signs");
    ck(cudaMalloc(&dscr, fused::group_bytes(n, NX)), "scratch");
    ck(cudaMalloc(&dids, n * 4), "ids");
    ck(cudaMalloc(&dslot, n * 4), "slot");
    ck(cudaMalloc(&dsrc, n * 4), "src");
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsg, signs.data(), NF * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, ids.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemset(ddm, 0xFF, (size_t) n * NE * 4);
    // par: a stream for the run (not the default one, which waits for every other stream) and one per class
    cudaStream_t s_main = nullptr, s_cls[2] = {nullptr, nullptr};
    cudaEvent_t ev_fork = nullptr, ev_done[2] = {nullptr, nullptr};
    if (par) {
        ck(cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "event");
        for (int c = 0; c < 2; ++c) {
            ck(cudaStreamCreateWithFlags(&s_cls[c], cudaStreamNonBlocking), "stream");
            ck(cudaEventCreateWithFlags(&ev_done[c], cudaEventDisableTiming), "event");
        }
    }
    auto run = [&]() {
        fused::quantize_act_native(dx, T, NE, dxa, s_main);
        fused::group(dids, n, KTOP, NX, dscr, dslot, dsrc, s_main);
        fused::set_down_rotation(rotate, rotate ? dsg : nullptr);
        if (par) ck(cudaEventRecord(ev_fork, s_main), "fork");
        for (int c = 0; c < (merge ? 1 : 2); ++c) {   // one call per K class, the other class's blobs nullptr (merge: one class, one call)
            fused::Batch b;
            b.e0 = 0; b.e1 = NX;
            for (int e = 0; e < NX; ++e) b.blob[e] = merge || e / 2 == c ? dblob[e] : nullptr;
            if (par) ck(cudaStreamWaitEvent(s_cls[c], ev_fork, 0), "fork wait");
            fused::experts_native(b, geo[c], NX, n, dscr, dxa, dsrc, dha, ddm, par ? s_cls[c] : s_main);
            if (par) ck(cudaEventRecord(ev_done[c], s_cls[c]), "done");
        }
        if (par) for (int c = 0; c < 2; ++c) ck(cudaStreamWaitEvent(s_main, ev_done[c], 0), "join");
        fused::set_down_rotation(false, nullptr);
    };
    run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<int32_t> slot(n);
    std::vector<float> dm((size_t) n * NE), dgpu((size_t) n * NE);
    cudaMemcpy(slot.data(), dslot, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(dm.data(), ddm, dm.size() * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) std::memcpy(&dgpu[(size_t) i * NE], &dm[(size_t) slot[i] * NE], NE * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, s_main);
    for (int i = 0; i < 10; ++i) run();
    cudaEventRecord(e1, s_main);
    ck(cudaEventSynchronize(e1), "timing");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    double md = 0.0, mx = 0.0, se = 0.0, sr = 0.0;
    size_t bad = 0;
    int rows_off = 0;
    for (int i = 0; i < n; ++i) {
        double rmd = 0.0, rmx = 0.0;
        for (int o = 0; o < NE; ++o) {
            const float a = dgpu[(size_t) i * NE + o], r = dref[(size_t) i * NE + o];
            if (!std::isfinite(a)) { ++bad; continue; }
            const double d = std::fabs((double) a - r);
            rmd = std::fmax(rmd, d); rmx = std::fmax(rmx, std::fabs((double) r));
            se += d * d; sr += (double) r * r;
        }
        md = std::fmax(md, rmd); mx = std::fmax(mx, rmx);
        if (rmd > 1e-2 * rmx) ++rows_off;
    }
    const double rms = sr > 0 ? std::sqrt(se / sr) : 0.0;
    const bool ok = bad == 0 && rms < 2e-3 && rows_off * 100 <= n;
    std::printf("b3_fused_parity: classes K %d/%d and %d/%d, rotate %d, %d tokens x %d%s, %.3f ms a layer\n", kgA, kdA, kgB, kdB, (int) rotate, T, KTOP,
                merge ? ", one call" : par ? ", side by side" : "", ms / 10.0f);
    std::printf("  down rows: max |diff| %.3e of max |ref| %.3e, rms rel %.3e, rows off by > 1e-2 of their max %d of %d, non-finite %zu: %s\n", md, mx, rms,
                rows_off, n, bad, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
