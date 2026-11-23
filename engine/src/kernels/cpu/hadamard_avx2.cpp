// src/kernels/cpu/hadamard_avx2.cpp - QuantLab (11/23): hadamard_rotate's AVX2 form (built with /arch:AVX2 / -mavx2; called
// only where cpu_avx2_ok()).  The scalar form (hadamard.cpp) multiplies by the signs, then per block runs the in-place fast
// Walsh-Hadamard transform - for len = 1, 2, 4, ...: v[j] = a + c, v[j + len] = a - c with a = v[j], c = v[j + len] - and
// multiplies by 1 / sqrt(block).  Here the same operations on the same values in the same order, eight at a time:
//  - len 1, 2, 4 inside each 8-float vector: p = the vector with each lane's partner swapped in; the lower lane of a pair
//    takes a + p (= v[j] + v[j + len]), the upper p - a (= v[j - len] - v[j]: the scalar a - c) - a blend, no reordering
//    of any sum;
//  - len >= 8: whole vectors, v[j .. j + 7] against v[j + len .. j + len + 7].
// Each output is one IEEE add / sub / mul of the same two inputs as in the scalar loop: the same bytes.
#include "strata/kernels/cpu/hadamard.hpp"

#include <immintrin.h>

#include <cmath>

namespace strata::kernels::cpu {

bool hadamard_rotate_avx2(float* x, int n, int block, const float* signs) {
    if (block < 8 || (block & (block - 1)) != 0 || n <= 0 || n % block != 0) return false;
    if (signs != nullptr)
        for (int i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(signs + i)));
    const float scale = 1.0f / std::sqrt((float) block);
    const __m256 vs = _mm256_set1_ps(scale);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        for (int i = 0; i < block; i += 8) {
            __m256 a = _mm256_loadu_ps(v + i);
            __m256 p = _mm256_permute_ps(a, _MM_SHUFFLE(2, 3, 0, 1));                 // len 1: neighbours swapped
            a = _mm256_blend_ps(_mm256_add_ps(a, p), _mm256_sub_ps(p, a), 0xAA);
            p = _mm256_permute_ps(a, _MM_SHUFFLE(1, 0, 3, 2));                        // len 2: pairs swapped in each 4
            a = _mm256_blend_ps(_mm256_add_ps(a, p), _mm256_sub_ps(p, a), 0xCC);
            p = _mm256_permute2f128_ps(a, a, 0x01);                                   // len 4: the 128-bit halves swapped
            a = _mm256_blend_ps(_mm256_add_ps(a, p), _mm256_sub_ps(p, a), 0xF0);
            _mm256_storeu_ps(v + i, a);
        }
        for (int len = 8; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; j += 8) {
                    const __m256 a = _mm256_loadu_ps(v + j), c = _mm256_loadu_ps(v + j + len);
                    _mm256_storeu_ps(v + j, _mm256_add_ps(a, c));
                    _mm256_storeu_ps(v + j + len, _mm256_sub_ps(a, c));
                }
        for (int i = 0; i < block; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vs));
    }
    return true;
}

}  // namespace strata::kernels::cpu
