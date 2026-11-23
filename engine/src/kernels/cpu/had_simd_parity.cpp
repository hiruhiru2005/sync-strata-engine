// src/kernels/cpu/had_simd_parity.cpp - QuantLab (11/23): hadamard_rotate's AVX2 and AVX-512 forms against the scalar form, byte
// for byte.  Inputs: several seeds of uniform, normal, heavy-tailed (outliers up to 1e4), tiny (1e-30..1e-38, subnormals
// included), and mixed-sign-zero vectors; widths 2560 (the gate/up input) and 768 / 1536 / 4096; blocks 16..512; with and
// without random +/-1 signs, and with the pack's own signs when a hadamard.txt is given (argv: --pack-signs <file> <width>).
// --bench: microseconds per call of each form at 2560 / 128.  Exit 0 only when every compared vector is equal.
//     build-pfb/had_simd_parity [--bench] [--pack-signs E:\...\hadamard.txt 2560]
#include "strata/kernels/cpu/hadamard.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace K = strata::kernels::cpu;
namespace strata::kernels::cpu {
bool cpu_avx512_ok();
bool cpu_avx2_ok();
}

static std::vector<float> make(std::mt19937& g, int n, int kind) {
    std::vector<float> v((size_t) n);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pick(0, 99);
    for (int i = 0; i < n; ++i) {
        switch (kind) {
            case 0: v[(size_t) i] = u(g); break;
            case 1: v[(size_t) i] = nd(g); break;
            case 2: v[(size_t) i] = nd(g) * (pick(g) < 2 ? 1e4f : 1.f); break;                 // outliers
            case 3: v[(size_t) i] = u(g) * std::ldexp(1.f, -100 - (int) (pick(g) % 30)); break; // tiny, subnormal products
            default: v[(size_t) i] = pick(g) < 30 ? (pick(g) < 50 ? 0.f : -0.f) : nd(g) * 0.01f; break;   // zeros of both signs
        }
    }
    return v;
}

int main(int argc, char** argv) {
    bool bench = false;
    std::vector<float> pack_signs;
    int pack_w = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--pack-signs") == 0 && i + 2 < argc) {
            std::ifstream in(argv[i + 1]);
            pack_w = std::atoi(argv[i + 2]);
            std::string line;
            while (std::getline(in, line)) {
                std::istringstream s(line);
                std::string tag;
                int w = 0;
                if (s >> tag >> w && tag == "signs" && w == pack_w) {
                    float f;
                    while (s >> f) pack_signs.push_back(f);
                }
            }
            i += 2;
            std::printf("pack signs: width %d, %zu values read\n", pack_w, pack_signs.size());
        }
    }
    const bool a2 = K::cpu_avx2_ok(), a5 = K::cpu_avx512_ok();
    std::printf("CPU: AVX2 %s, AVX-512 %s\n", a2 ? "yes" : "no", a5 ? "yes" : "no");
    long long cmp2 = 0, bad2 = 0, cmp5 = 0, bad5 = 0;
    const int widths[] = {2560, 640, 768, 1536, 4096};   // (2560 / 640: Sync's gate/up and down inputs)
    const int blocks[] = {16, 32, 64, 128, 256, 512};
    for (int seed = 1; seed <= 6; ++seed) {
        std::mt19937 g((unsigned) seed * 7919u);
        for (int w : widths)
            for (int b : blocks) {
                if (w % b) continue;
                for (int kind = 0; kind < 5; ++kind)
                    for (int sg = 0; sg < 3; ++sg) {
                        std::vector<float> signs;
                        if (sg == 1) {
                            signs.resize((size_t) w);
                            for (auto& s : signs) s = (g() & 1u) ? 1.f : -1.f;
                        } else if (sg == 2) {
                            if ((int) pack_signs.size() != w) continue;
                            signs = pack_signs;
                        }
                        const float* sp = signs.empty() ? nullptr : signs.data();
                        const std::vector<float> x = make(g, w, kind);
                        std::vector<float> ref = x;
                        K::hadamard_rotate_scalar(ref.data(), w, b, sp);
                        if (a2) {
                            std::vector<float> y = x;
                            if (K::hadamard_rotate_avx2(y.data(), w, b, sp)) {
                                ++cmp2;
                                if (std::memcmp(y.data(), ref.data(), (size_t) w * 4) != 0) {
                                    if (bad2 < 5) std::printf("  AVX2 differs: seed %d width %d block %d kind %d signs %d\n", seed, w, b, kind, sg);
                                    ++bad2;
                                }
                            }
                        }
                        if (a5) {
                            std::vector<float> y = x;
                            if (K::hadamard_rotate_avx512(y.data(), w, b, sp)) {
                                ++cmp5;
                                if (std::memcmp(y.data(), ref.data(), (size_t) w * 4) != 0) {
                                    if (bad5 < 5) std::printf("  AVX-512 differs: seed %d width %d block %d kind %d signs %d\n", seed, w, b, kind, sg);
                                    ++bad5;
                                }
                            }
                        }
                    }
            }
    }
    std::printf("AVX2: %lld vectors compared, %lld differ\nAVX-512: %lld vectors compared, %lld differ\n", cmp2, bad2, cmp5, bad5);
    if (bench) {
        std::mt19937 g(42);
        std::vector<float> x = make(g, 2560, 1), s((size_t) 2560);
        for (auto& v : s) v = (g() & 1u) ? 1.f : -1.f;
        auto run = [&](const char* name, auto fn) {
            std::vector<float> y = x;
            const int reps = 20000;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) { y = x; fn(y.data()); }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("  %-8s %.3f us per call (2560 values, block 128, signs; the copy included)\n", name, us);
        };
        run("scalar", [&](float* p) { K::hadamard_rotate_scalar(p, 2560, 128, s.data()); });
        if (a2) run("AVX2", [&](float* p) { K::hadamard_rotate_avx2(p, 2560, 128, s.data()); });
        if (a5) run("AVX-512", [&](float* p) { K::hadamard_rotate_avx512(p, 2560, 128, s.data()); });
    }
    return (bad2 == 0 && bad5 == 0 && (cmp2 > 0 || !a2) && (cmp5 > 0 || !a5)) ? 0 : 1;
}
