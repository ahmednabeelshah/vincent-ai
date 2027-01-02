/* Portable, exact-FP32 inference GEMM primitive.
 * Baseline object code contains no AVX instructions. AVX2 is isolated in a
 * function-level target region and selected only after runtime CPU detection.
 * No -march=native, GPU, external BLAS, or model/checkpoint dependency.
 */
#include "vfold_gemm.h"

#include <stdint.h>
#include <limits.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VF_HAVE_TARGET_AVX2 1
#define VF_TARGET_AVX2 __attribute__((target("avx2")))
#define VF_TARGET_SCALAR __attribute__((target("no-avx,no-avx2,no-fma")))
#else
#define VF_HAVE_TARGET_AVX2 0
#define VF_TARGET_AVX2
#define VF_TARGET_SCALAR
#endif

static int vf_validate(const float *a, const float *b, float *c,
                       size_t m, size_t n, size_t k) {
    if (!a || !b || !c || m == 0 || n == 0 || k == 0) return -1;
    if (m > SIZE_MAX / k || k > SIZE_MAX / n || m > SIZE_MAX / n) return -1;
    if (m * k > SIZE_MAX / sizeof(float) ||
        k * n > SIZE_MAX / sizeof(float) ||
        m * n > SIZE_MAX / sizeof(float)) return -1;
    const size_t a_bytes = m * k * sizeof(float);
    const size_t b_bytes = k * n * sizeof(float);
    const size_t c_bytes = m * n * sizeof(float);
    const uintptr_t a0 = (uintptr_t)a, b0 = (uintptr_t)b, c0 = (uintptr_t)c;
    if (a0 > UINTPTR_MAX - a_bytes || b0 > UINTPTR_MAX - b_bytes ||
        c0 > UINTPTR_MAX - c_bytes) return -1;
    const uintptr_t a1 = a0 + a_bytes, b1 = b0 + b_bytes, c1 = c0 + c_bytes;
    if ((c0 < a1 && a0 < c1) || (c0 < b1 && b0 < c1)) return -3;
    return 0;
}

VF_TARGET_SCALAR
int vf_gemm_f32_scalar(const float *a, const float *b, float *c,
                       size_t m, size_t n, size_t k) {
    int valid = vf_validate(a, b, c, m, n, k);
    if (valid) return valid;
    for (size_t i = 0; i < m * n; ++i) c[i] = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        for (size_t q = 0; q < k; ++q) {
            const float av = a[i * k + q];
            const float *br = b + q * n;
            float *cr = c + i * n;
            for (size_t j = 0; j < n; ++j) cr[j] += av * br[j];
        }
    }
    return 0;
}

int vf_gemm_avx2_available(void) {
#if VF_HAVE_TARGET_AVX2
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}

#if VF_HAVE_TARGET_AVX2
VF_TARGET_AVX2
int vf_gemm_f32_avx2(const float *a, const float *b, float *c,
                     size_t m, size_t n, size_t k) {
    int valid = vf_validate(a, b, c, m, n, k);
    if (valid) return valid;
    if (!vf_gemm_avx2_available()) return -2;
    for (size_t i = 0; i < m * n; ++i) c[i] = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        float *cr = c + i * n;
        for (size_t q = 0; q < k; ++q) {
            const __m256 av = _mm256_set1_ps(a[i * k + q]);
            const float *br = b + q * n;
            size_t j = 0;
            for (; j + 8 <= n; j += 8) {
                const __m256 bv = _mm256_loadu_ps(br + j);
                const __m256 cv = _mm256_loadu_ps(cr + j);
                _mm256_storeu_ps(cr + j, _mm256_add_ps(cv, _mm256_mul_ps(av, bv)));
            }
            for (; j < n; ++j) cr[j] += a[i * k + q] * br[j];
        }
    }
    _mm256_zeroupper();
    return 0;
}
#else
int vf_gemm_f32_avx2(const float *a, const float *b, float *c,
                     size_t m, size_t n, size_t k) {
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
    return -2;
}
#endif

int vf_gemm_f32(const float *a, const float *b, float *c,
                size_t m, size_t n, size_t k) {
    if (vf_gemm_avx2_available())
        return vf_gemm_f32_avx2(a, b, c, m, n, k);
    return vf_gemm_f32_scalar(a, b, c, m, n, k);
}

const char *vf_gemm_backend(void) {
    return vf_gemm_avx2_available() ? "avx2" : "scalar";
}
