// src/kernels/cpu/hadamard_avx512.cpp - QuantLab (11/23): hadamard_rotate's AVX-512 form (built with /arch:AVX512 / -mavx512f;
// called only where cpu_avx512_ok()).  As hadamard_avx2.cpp, sixteen at a time: len 1 and 2 by lane permutes inside each
// 128-bit lane, len 4 and 8 by 128-bit lane shuffles, the lower lane of each pair taking a + p and the upper p - a (a mask
// blend); len >= 16 on whole vectors.  Each output is one IEEE add / sub / mul of the same two inputs as in the scalar loop
// (hadamard.cpp): the same bytes.
#include "strata/kernels/cpu/hadamard.hpp"

#include <immintrin.h>

#include <cmath>

namespace strata::kernels::cpu {

bool hadamard_rotate_avx512(float* x, int n, int block, const float* signs) {
    if (block < 16 || (block & (block - 1)) != 0 || n <= 0 || n % block != 0) return false;
    if (signs != nullptr)
        for (int i = 0; i < n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(signs + i)));
    const float scale = 1.0f / std::sqrt((float) block);
    const __m512 vs = _mm512_set1_ps(scale);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        for (int i = 0; i < block; i += 16) {
            __m512 a = _mm512_loadu_ps(v + i);
            __m512 p = _mm512_permute_ps(a, _MM_SHUFFLE(2, 3, 0, 1));                 // len 1
            a = _mm512_mask_blend_ps((__mmask16) 0xAAAA, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
            p = _mm512_permute_ps(a, _MM_SHUFFLE(1, 0, 3, 2));                        // len 2
            a = _mm512_mask_blend_ps((__mmask16) 0xCCCC, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
            p = _mm512_shuffle_f32x4(a, a, _MM_SHUFFLE(2, 3, 0, 1));                  // len 4: 128-bit lanes 1 0 3 2
            a = _mm512_mask_blend_ps((__mmask16) 0xF0F0, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
            p = _mm512_shuffle_f32x4(a, a, _MM_SHUFFLE(1, 0, 3, 2));                  // len 8: 256-bit halves swapped
            a = _mm512_mask_blend_ps((__mmask16) 0xFF00, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
            _mm512_storeu_ps(v + i, a);
        }
        for (int len = 16; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; j += 16) {
                    const __m512 a = _mm512_loadu_ps(v + j), c = _mm512_loadu_ps(v + j + len);
                    _mm512_storeu_ps(v + j, _mm512_add_ps(a, c));
                    _mm512_storeu_ps(v + j + len, _mm512_sub_ps(a, c));
                }
        for (int i = 0; i < block; i += 16) _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), vs));
    }
    return true;
}

}  // namespace strata::kernels::cpu
