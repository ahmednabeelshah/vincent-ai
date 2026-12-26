/*
 * Vincent AI V7 — Native C / SIMD CPU Kernels for 1B-Parameter Joint Training.
 *
 * Implements:
 *   1. v7_adafactor_step_2d_f32: Fused in-place factored Adafactor update for 2D
 *      weights (rows x cols) with NaN/Inf detection, L2 norm clipping, weight
 *      decay, exact L2 delta tracking, and parameter-change flag.
 *   2. v7_adafactor_step_1d_f32: Fused in-place Adafactor update for 1D/scalar
 *      weights with NaN/Inf detection, L2 norm clipping, and weight decay.
 *   3. v7_rmsnorm_fwd_f32: SIMD-friendly fused RMSNorm forward pass.
 *   4. v7_dequant_int8_row_f32: Per-channel INT8 -> FP32 exact dequantization.
 *
 * Zero external dependencies beyond libc/libm. Thread-safe (no mutable globals).
 * Compiles with `-O3 -march=native` or portable `-O3` fallback.
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
    double grad_norm_sq;
    double param_delta_sq;
    int32_t nonzero_grad;
    int32_t param_changed;
    int32_t nonfinite_detected;
} V7StepStats;

/*
 * Fused 2D Factored Adafactor step (in-place on w, v_row, v_col).
 *
 * Memory footprint for an (R x C) parameter:
 *   v_row[R] + v_col[C] instead of 2 * R * C (400x smaller than AdamW!).
 *
 * Algorithm:
 *   1. Scan grad for NaN/Inf and compute ||g||_2^2.
 *   2. Compute clip_scale = min(1.0, clip_norm / max(||g||_2, 1e-12)).
 *   3. Update v_row[i] = beta2 * v_row[i] + (1 - beta2) * mean_j((g_ij * s)^2)
 *      and    v_col[j] = beta2 * v_col[j] + (1 - beta2) * mean_i((g_ij * s)^2).
 *   4. Reconstruct v_hat_ij = v_row[i] * v_col[j] / max(mean(v_row), eps2).
 *   5. Update w_ij = w_ij * (1 - lr * wd) - lr * (g_ij * s) / (sqrt(v_hat_ij) + eps1).
 */
void v7_adafactor_step_2d_f32(
    float *w,
    const float *g,
    float *v_row,
    float *v_col,
    int64_t rows,
    int64_t cols,
    float lr,
    float beta2,
    float eps1,
    float eps2,
    float weight_decay,
    float clip_norm,
    V7StepStats *stats_out
) {
    V7StepStats st = {0.0, 0.0, 0, 0, 0};
    int64_t total = rows * cols;
    if (total <= 0) {
        if (stats_out) *stats_out = st;
        return;
    }

    double gnorm_sq = 0.0;
    int32_t nz = 0;
    for (int64_t k = 0; k < total; ++k) {
        float gv = g[k];
        if (!isfinite(gv)) {
            st.nonfinite_detected = 1;
            if (stats_out) *stats_out = st;
            return;
        }
        if (gv != 0.0f) nz = 1;
        gnorm_sq += (double)gv * (double)gv;
    }
    st.grad_norm_sq = gnorm_sq;
    st.nonzero_grad = nz;
    if (!nz) {
        if (stats_out) *stats_out = st;
        return;
    }

    double gnorm = sqrt(gnorm_sq);
    float clip_scale = 1.0f;
    if (clip_norm > 0.0f && gnorm > (double)clip_norm) {
        clip_scale = (float)((double)clip_norm / gnorm);
    }

    float one_m_b2 = 1.0f - beta2;
    float inv_cols = 1.0f / (float)cols;
    float inv_rows = 1.0f / (float)rows;

    /* Zero temporary accumulators into v_col after scaling existing v_col by beta2 */
    for (int64_t j = 0; j < cols; ++j) {
        v_col[j] *= beta2;
    }

    double mean_v_row = 0.0;
    for (int64_t i = 0; i < rows; ++i) {
        const float *gi = g + i * cols;
        double row_sq = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            float gs = gi[j] * clip_scale;
            float sq = gs * gs;
            row_sq += (double)sq;
            v_col[j] += one_m_b2 * inv_rows * sq;
        }
        float vr = beta2 * v_row[i] + one_m_b2 * (float)(row_sq * (double)inv_cols);
        v_row[i] = vr;
        mean_v_row += (double)vr;
    }
    mean_v_row /= (double)rows;
    float denom_row = (float)(mean_v_row > (double)eps2 ? mean_v_row : (double)eps2);
    float inv_denom_row = 1.0f / denom_row;
    float wd_factor = 1.0f - lr * weight_decay;

    double delta_sq = 0.0;
    int32_t changed = 0;
    for (int64_t i = 0; i < rows; ++i) {
        float *wi = w + i * cols;
        const float *gi = g + i * cols;
        float vr_scaled = v_row[i] * inv_denom_row;
        for (int64_t j = 0; j < cols; ++j) {
            float gs = gi[j] * clip_scale;
            float v_hat = vr_scaled * v_col[j];
            float denom = sqrtf(v_hat > 0.0f ? v_hat : 0.0f) + eps1;
            float old_w = wi[j];
            float new_w = old_w * wd_factor - lr * (gs / denom);
            if (!isfinite(new_w)) {
                st.nonfinite_detected = 1;
                if (stats_out) *stats_out = st;
                return;
            }
            wi[j] = new_w;
            float diff = new_w - old_w;
            if (diff != 0.0f) changed = 1;
            delta_sq += (double)diff * (double)diff;
        }
    }

    st.param_delta_sq = delta_sq;
    st.param_changed = changed;
    if (stats_out) *stats_out = st;
}

/*
 * Fused 1D / scalar Adafactor step (in-place on w, v).
 */
void v7_adafactor_step_1d_f32(
    float *w,
    const float *g,
    float *v,
    int64_t n,
    float lr,
    float beta2,
    float eps1,
    float weight_decay,
    float clip_norm,
    V7StepStats *stats_out
) {
    V7StepStats st = {0.0, 0.0, 0, 0, 0};
    if (n <= 0) {
        if (stats_out) *stats_out = st;
        return;
    }

    double gnorm_sq = 0.0;
    int32_t nz = 0;
    for (int64_t i = 0; i < n; ++i) {
        float gv = g[i];
        if (!isfinite(gv)) {
            st.nonfinite_detected = 1;
            if (stats_out) *stats_out = st;
            return;
        }
        if (gv != 0.0f) nz = 1;
        gnorm_sq += (double)gv * (double)gv;
    }
    st.grad_norm_sq = gnorm_sq;
    st.nonzero_grad = nz;
    if (!nz) {
        if (stats_out) *stats_out = st;
        return;
    }

    double gnorm = sqrt(gnorm_sq);
    float clip_scale = 1.0f;
    if (clip_norm > 0.0f && gnorm > (double)clip_norm) {
        clip_scale = (float)((double)clip_norm / gnorm);
    }

    float one_m_b2 = 1.0f - beta2;
    float wd_factor = 1.0f - lr * weight_decay;
    double delta_sq = 0.0;
    int32_t changed = 0;
    for (int64_t i = 0; i < n; ++i) {
        float gs = g[i] * clip_scale;
        float vi = beta2 * v[i] + one_m_b2 * gs * gs;
        v[i] = vi;
        float denom = sqrtf(vi > 0.0f ? vi : 0.0f) + eps1;
        float old_w = w[i];
        float new_w = old_w * wd_factor - lr * (gs / denom);
        if (!isfinite(new_w)) {
            st.nonfinite_detected = 1;
            if (stats_out) *stats_out = st;
            return;
        }
        w[i] = new_w;
        float diff = new_w - old_w;
        if (diff != 0.0f) changed = 1;
        delta_sq += (double)diff * (double)diff;
    }

    st.param_delta_sq = delta_sq;
    st.param_changed = changed;
    if (stats_out) *stats_out = st;
}

/*
 * SIMD-friendly fused RMSNorm forward pass:
 *   y[r, j] = x[r, j] * rsqrt(mean_j(x[r, j]^2) + eps) * weight[j]
 */
void v7_rmsnorm_fwd_f32(
    const float *x,
    const float *weight,
    float *y,
    int64_t rows,
    int64_t dim,
    float eps
) {
    float inv_dim = 1.0f / (float)dim;
    for (int64_t r = 0; r < rows; ++r) {
        const float *xr = x + r * dim;
        float *yr = y + r * dim;
        double sum_sq = 0.0;
        for (int64_t j = 0; j < dim; ++j) {
            double v = (double)xr[j];
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrtf((float)(sum_sq * (double)inv_dim) + eps);
        for (int64_t j = 0; j < dim; ++j) {
            yr[j] = xr[j] * inv_rms * weight[j];
        }
    }
}

/*
 * Exact per-channel INT8 -> FP32 dequantization.
 */
void v7_dequant_int8_row_f32(
    const int8_t *q,
    const float *scale,
    float *out,
    int64_t rows,
    int64_t cols
) {
    for (int64_t i = 0; i < rows; ++i) {
        const int8_t *qi = q + i * cols;
        float *oi = out + i * cols;
        float s = scale[i];
        for (int64_t j = 0; j < cols; ++j) {
            oi[j] = (float)qi[j] * s;
        }
    }
}
