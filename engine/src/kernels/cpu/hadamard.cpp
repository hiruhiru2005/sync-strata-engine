// src/kernels/cpu/hadamard.cpp - see include/strata/kernels/cpu/hadamard.hpp.
#include "strata/kernels/cpu/hadamard.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

namespace strata::kernels::cpu {
namespace {
HadamardSpec g_spec;
}

const HadamardSpec& hadamard_spec() { return g_spec; }
void hadamard_set(HadamardSpec h) { g_spec = std::move(h); }

const float* hadamard_signs(int width) {
    const auto it = g_spec.signs.find(width);
    return it == g_spec.signs.end() ? nullptr : it->second.data();
}

bool hadamard_parse(const std::string& path, int64_t n_layers, HadamardSpec& h, std::string& err) {
    std::ifstream in(path);
    if (!in) { err = "cannot read " + path; return false; }
    h = HadamardSpec{};
    h.roles.assign((size_t) n_layers, 0);
    std::vector<uint8_t> seen((size_t) n_layers, 0);
    std::string line;
    bool versioned = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            static const char tag[] = "# strata hadamard v";
            if (line.compare(0, sizeof tag - 1, tag) == 0) {
                if (std::atoi(line.c_str() + sizeof tag - 1) != 1) {
                    err = path + ": an unknown hadamard.txt version (this engine reads v1)";
                    return false;
                }
                versioned = true;
            }
            continue;
        }
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "block") {
            long long b = 0;
            if (!(ss >> b) || b < 2 || b > 4096 || (b & (b - 1)) != 0 || h.block) {
                err = path + ": a bad or repeated block line: " + line;
                return false;
            }
            h.block = (int) b;
        } else if (key == "signs") {
            long long w = 0;
            if (!(ss >> w) || w <= 0 || w > (1 << 20) || h.signs.count((int) w)) {
                err = path + ": a bad or repeated signs line";
                return false;
            }
            std::vector<float> v((size_t) w);
            for (auto& x : v) {
                int s = 0;
                if (!(ss >> s) || (s != 1 && s != -1)) { err = path + ": sign values must be +1 or -1"; return false; }
                x = (float) s;
            }
            std::string extra;
            if (ss >> extra) { err = path + ": a signs line longer than its width"; return false; }
            h.signs.emplace((int) w, std::move(v));
        } else if (key == "layer") {
            long long l = -1;
            int g = -1, u = -1, d = -1;
            if (!(ss >> l >> g >> u >> d) || l < 0 || l >= n_layers || (g | u | d) & ~1 || seen[(size_t) l]) {
                err = path + ": a bad or repeated layer line: " + line;
                return false;
            }
            if (g != u) {   // gate and up read one activation: a transform for one of them only is not runnable
                err = path + ": layer " + std::to_string(l) + " folds only one of gate/up";
                return false;
            }
            seen[(size_t) l] = 1;
            h.roles[(size_t) l] = (uint8_t) (g | (u << 1) | (d << 2));
        } else {
            err = path + ": an unknown line: " + line;
            return false;
        }
    }
    if (!versioned || h.block == 0) { err = path + ": no version header or no block line"; return false; }
    for (const auto& [w, v] : h.signs)
        if (w % h.block) { err = path + ": sign width " + std::to_string(w) + " is not whole blocks"; return false; }
    return true;
}

// QuantLab (11/23) STRATA_QL_HAD_SIMD / STRATA_QL_HAD_CHECK (hadamard.hpp): the SIMD forms behind a switch (off by default)
bool cpu_avx512_ok();   // expert_layout.cpp
bool cpu_avx2_ok();
namespace {
int had_simd_mode() {   // 0 scalar, 2 AVX2, 3 AVX-512
    static const int m = [] {
        const char* v = std::getenv("STRATA_QL_HAD_SIMD");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
#if defined(_M_X64) || defined(__x86_64__)
        if (std::strcmp(v, "avx2") == 0) return cpu_avx2_ok() ? 2 : 0;
        if (cpu_avx512_ok()) return 3;
        return cpu_avx2_ok() ? 2 : 0;
#else
        return 0;
#endif
    }();
    return m;
}
bool had_check_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QL_HAD_CHECK"); return v != nullptr && v[0] == '1'; }();
    return on;
}
std::atomic<long long> g_had_calls{0}, g_had_diff{0};
}  // namespace

void hadamard_rotate(float* x, int n, int block, const float* signs) {
    const int m = had_simd_mode();
    if (m == 0) { hadamard_rotate_scalar(x, n, block, signs); return; }
#if defined(_M_X64) || defined(__x86_64__)
    if (had_check_on()) {   // the scalar form on a copy; the scalar bytes are kept, the calls that differ counted
        static std::once_flag once;
        std::call_once(once, [m] {
            std::fprintf(stderr, "strata ql hadamard: STRATA_QL_HAD_SIMD (%s) checked against the scalar form on every call "
                                 "(STRATA_QL_HAD_CHECK=1; printed at exit)\n", m == 3 ? "AVX-512" : "AVX2");
            std::atexit([] {
                std::fprintf(stderr, "strata ql hadamard: %lld calls checked, %lld with bytes that differ from the scalar form\n",
                             g_had_calls.load(), g_had_diff.load());
                std::fflush(stderr);
            });
        });
        thread_local std::vector<float> ref;
        ref.assign(x, x + n);
        hadamard_rotate_scalar(ref.data(), n, block, signs);
        const bool done = m == 3 ? hadamard_rotate_avx512(x, n, block, signs) : hadamard_rotate_avx2(x, n, block, signs);
        if (done) {
            g_had_calls.fetch_add(1, std::memory_order_relaxed);
            if (std::memcmp(x, ref.data(), (size_t) n * sizeof(float)) != 0) g_had_diff.fetch_add(1, std::memory_order_relaxed);
        }
        std::memcpy(x, ref.data(), (size_t) n * sizeof(float));
        return;
    }
    if (m == 3 ? hadamard_rotate_avx512(x, n, block, signs) : hadamard_rotate_avx2(x, n, block, signs)) return;
#endif
    hadamard_rotate_scalar(x, n, block, signs);
}

void hadamard_rotate_scalar(float* x, int n, int block, const float* signs) {
    if (signs)
        for (int i = 0; i < n; ++i) x[i] *= signs[i];
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        // the in-place fast Walsh-Hadamard transform in natural (Sylvester) order: entry (-1)^popcount(r & c)
        for (int len = 1; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
        for (int i = 0; i < block; ++i) v[i] *= scale;
    }
}

}  // namespace strata::kernels::cpu
