#ifndef VINCENT_VFOLD_GEMM_H
#define VINCENT_VFOLD_GEMM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Row-major FP32 GEMM: C[M,N] = A[M,K] * B[K,N].
 * C must not overlap A or B. All dimensions must be positive.
 * Returns 0 on success, -1 for invalid arguments/overflow, -2 when AVX2
 * is unavailable, and -3 for unsupported aliasing.
 */
int vf_gemm_f32_scalar(const float *a, const float *b, float *c,
                       size_t m, size_t n, size_t k);
int vf_gemm_f32_avx2(const float *a, const float *b, float *c,
                     size_t m, size_t n, size_t k);
int vf_gemm_f32(const float *a, const float *b, float *c,
                size_t m, size_t n, size_t k);
int vf_gemm_avx2_available(void);
const char *vf_gemm_backend(void);

#ifdef __cplusplus
}
#endif
#endif
