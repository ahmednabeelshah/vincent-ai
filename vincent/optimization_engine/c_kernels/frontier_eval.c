/*
 * C-resident frontier screening kernels for Vincent AI (CPU-first, INR 0).
 *
 * Implements:
 *   1. c_nullspace_project: exact orthogonal-complement gradient projection
 *      g_proj = g - U^T (U g) for orthonormal protected-subspace rows U.
 *   2. c_null_bypass_dot: exact/thresholded sparse dot product skipping zero or
 *      near-zero gated channels, reporting skipped count.
 *   3. c_symmetry_ssl_loss_grad: symmetry invariance self-supervised loss and
 *      gradient for paired views (x, T(x)).
 *   4. c_run_frontier_experiment: end-to-end C-resident paired control vs
 *      candidate linear-model experiment returning loss, retention, accuracy
 *      delta, forgetting count, nullspace leakage, skip ratio, and timing.
 *
 * Zero external dependencies beyond libc/libm. Thread-safe (no mutable globals).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    double dev_ce_before;
    double dev_ce_after;
    double ret_ce_before;
    double ret_ce_after;
    double ctrl_dev_ce_after;
    double ctrl_ret_ce_after;
    double dev_acc_delta;
    double null_leakage;
    double skip_ratio;
    double ssl_loss;
    double grad_norm;
    double max_parity_err;
    int32_t forgetting_count;
    int32_t completed_updates;
    int32_t skipped_ops;
    int32_t total_ops;
    int32_t passed;
    int64_t elapsed_ns;
} FrontierResult;

/* SplitMix64 deterministic PRNG (thread-safe, reproducible across platforms). */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double sm64_uniform(uint64_t *state, double lo, double hi) {
    double u = (double)(sm64_next(state) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

/*
 * Orthogonal-complement projection onto the nullspace of U (r x d, orthonormal rows).
 * Returns max |<u_i, g_out>| (residual leakage).
 */
double c_nullspace_project(
    const double *U,
    int r,
    int d,
    const double *g_in,
    double *g_out
) {
    for (int j = 0; j < d; ++j) {
        g_out[j] = g_in[j];
    }
    for (int i = 0; i < r; ++i) {
        const double *ui = U + (size_t)i * (size_t)d;
        double dot = 0.0;
        for (int j = 0; j < d; ++j) {
            dot += ui[j] * g_out[j];
        }
        for (int j = 0; j < d; ++j) {
            g_out[j] -= dot * ui[j];
        }
    }
    double max_leak = 0.0;
    for (int i = 0; i < r; ++i) {
        const double *ui = U + (size_t)i * (size_t)d;
        double dot = 0.0;
        for (int j = 0; j < d; ++j) {
            dot += ui[j] * g_out[j];
        }
        double a = fabs(dot);
        if (a > max_leak) max_leak = a;
    }
    return max_leak;
}

/*
 * Null-bypass dot product: skips channels where |gate[j]| <= eps.
 * When eps == 0.0, this is mathematically exact.
 */
double c_null_bypass_dot(
    const double *w,
    const double *x,
    const double *gate,
    int d,
    double eps,
    int *skipped_out
) {
    double acc = 0.0;
    int skipped = 0;
    for (int j = 0; j < d; ++j) {
        double g = gate[j];
        if (fabs(g) <= eps) {
            skipped += 1;
            continue;
        }
        acc += (w[j] * g) * x[j];
    }
    if (skipped_out) *skipped_out = skipped;
    return acc;
}

/*
 * Symmetry SSL loss and gradient for a single paired view (x1, x2) under linear map w:
 *   loss = 0.5 * (w^T x1 - w^T x2)^2
 *   grad = (w^T x1 - w^T x2) * (x1 - x2)
 */
double c_symmetry_ssl_loss_grad(
    const double *w,
    const double *x1,
    const double *x2,
    int d,
    double *grad_out
) {
    double s1 = 0.0, s2 = 0.0;
    for (int j = 0; j < d; ++j) {
        s1 += w[j] * x1[j];
        s2 += w[j] * x2[j];
    }
    double diff = s1 - s2;
    for (int j = 0; j < d; ++j) {
        grad_out[j] = diff * (x1[j] - x2[j]);
    }
    return 0.5 * diff * diff;
}

/* Orthonormalize r rows of length d in-place using modified Gram-Schmidt. */
static void mgs_orthonormalize(double *U, int r, int d) {
    for (int i = 0; i < r; ++i) {
        double *ui = U + (size_t)i * (size_t)d;
        for (int k = 0; k < i; ++k) {
            double *uk = U + (size_t)k * (size_t)d;
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += uk[j] * ui[j];
            for (int j = 0; j < d; ++j) ui[j] -= dot * uk[j];
        }
        double norm = 0.0;
        for (int j = 0; j < d; ++j) norm += ui[j] * ui[j];
        norm = sqrt(norm);
        if (norm > 1e-12) {
            double inv = 1.0 / norm;
            for (int j = 0; j < d; ++j) ui[j] *= inv;
        }
    }
}

static double eval_mse(const double *w, const double *X, const double *y, int n, int d, int *correct_out) {
    double loss = 0.0;
    int correct = 0;
    for (int i = 0; i < n; ++i) {
        const double *xi = X + (size_t)i * (size_t)d;
        double pred = 0.0;
        for (int j = 0; j < d; ++j) pred += w[j] * xi[j];
        double err = pred - y[i];
        loss += err * err;
        if ((pred >= 0.0) == (y[i] >= 0.0)) correct += 1;
    }
    if (correct_out) *correct_out = correct;
    return loss / (double)n;
}

static void eval_bits(const double *w, const double *X, const double *y, int n, int d, uint8_t *bits) {
    for (int i = 0; i < n; ++i) {
        const double *xi = X + (size_t)i * (size_t)d;
        double pred = 0.0;
        for (int j = 0; j < d; ++j) pred += w[j] * xi[j];
        bits[i] = (uint8_t)((pred >= 0.0) == (y[i] >= 0.0));
    }
}

/*
 * mode bitmask:
 *   0 = baseline (matched control)
 *   1 = nullspace projection
 *   2 = symmetry SSL regularization
 *   4 = null bypass sparse gating
 *   combinations allowed via bitwise OR (e.g. 7 = all three)
 */
int c_run_frontier_experiment(
    int d,
    int n_train,
    int n_dev,
    int n_ret,
    int steps,
    double lr,
    double ssl_weight,
    double bypass_eps,
    int mode,
    uint64_t seed,
    FrontierResult *out
) {
    if (!out || d < 4 || d > 256 || n_train < 4 || n_train > 256 ||
        n_dev < 4 || n_dev > 256 || n_ret < 2 || n_ret > 128 ||
        steps < 1 || steps > 256 || !(lr > 0.0 && lr <= 1.0)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    int64_t t0 = now_ns();
    uint64_t rng = seed ^ 0xA5A5A5A5F0F0F0F0ULL;

    int r_null = n_ret < 4 ? n_ret : 4;
    if (r_null >= d) r_null = d - 1;

    /* Single contiguous stack-friendly or heap allocation (no per-step malloc). */
    size_t total_doubles = (size_t)(
        d * 6 +                     /* w_init, w_ctrl, w_cand, g, g_proj, gate */
        d +                         /* truth_task */
        (n_train + n_dev + n_ret) * d + /* X_train, X_dev, X_ret */
        (n_train + n_dev + n_ret) +     /* y_train, y_dev, y_ret */
        r_null * d                  /* U_null */
    );
    double stack_buf[4096];
    double *buf = total_doubles <= 4096 ? stack_buf : (double *)malloc(total_doubles * sizeof(double));
    if (!buf) return -2;

    double *p = buf;
    double *w_init = p; p += d;
    double *w_ctrl = p; p += d;
    double *w_cand = p; p += d;
    double *g      = p; p += d;
    double *g_proj = p; p += d;
    double *gate   = p; p += d;
    double *truth  = p; p += d;
    double *X_tr   = p; p += (size_t)n_train * d;
    double *X_dev  = p; p += (size_t)n_dev * d;
    double *X_ret  = p; p += (size_t)n_ret * d;
    double *y_tr   = p; p += n_train;
    double *y_dev  = p; p += n_dev;
    double *y_ret  = p; p += n_ret;
    double *U_null = p;

    for (int j = 0; j < d; ++j) {
        w_init[j] = sm64_uniform(&rng, -0.25, 0.25);
        w_ctrl[j] = w_init[j];
        w_cand[j] = w_init[j];
        truth[j]  = sm64_uniform(&rng, -0.6, 0.6);
        /* Deterministic sparse gate (~35% exact zeros for null-bypass testing). */
        double gv = sm64_uniform(&rng, -1.0, 1.0);
        gate[j] = (fabs(gv) < 0.35) ? 0.0 : gv;
    }

    for (int i = 0; i < n_train; ++i) {
        double *xi = X_tr + (size_t)i * d;
        double dot = 0.0;
        for (int j = 0; j < d; ++j) {
            xi[j] = sm64_uniform(&rng, -1.0, 1.0);
            dot += truth[j] * xi[j];
        }
        y_tr[i] = dot;
    }
    for (int i = 0; i < n_dev; ++i) {
        double *xi = X_dev + (size_t)i * d;
        double dot = 0.0;
        for (int j = 0; j < d; ++j) {
            xi[j] = sm64_uniform(&rng, -1.0, 1.0);
            dot += truth[j] * xi[j];
        }
        y_dev[i] = dot;
    }
    for (int i = 0; i < n_ret; ++i) {
        double *xi = X_ret + (size_t)i * d;
        double dot = 0.0;
        for (int j = 0; j < d; ++j) {
            xi[j] = sm64_uniform(&rng, -1.0, 1.0);
            dot += w_init[j] * xi[j];
        }
        y_ret[i] = dot;
    }
    for (int i = 0; i < r_null; ++i) {
        memcpy(U_null + (size_t)i * d, X_ret + (size_t)i * d, (size_t)d * sizeof(double));
    }
    mgs_orthonormalize(U_null, r_null, d);

    uint8_t old_ret_bits[128];
    uint8_t new_ret_bits[128];
    int old_dev_corr = 0, new_dev_corr = 0, ctrl_dev_corr = 0;
    double dev_before = eval_mse(w_init, X_dev, y_dev, n_dev, d, &old_dev_corr);
    double ret_before = eval_mse(w_init, X_ret, y_ret, n_ret, d, NULL);
    eval_bits(w_init, X_ret, y_ret, n_ret, d, old_ret_bits);

    int use_nullspace = (mode & 1) != 0;
    int use_ssl       = (mode & 2) != 0;
    int use_bypass    = (mode & 4) != 0;

    double max_leak = 0.0;
    double last_ssl = 0.0;
    double last_gnorm = 0.0;
    double max_parity_err = 0.0;
    int32_t skipped_ops = 0;
    int32_t total_ops = 0;
    int32_t updates = 0;

    for (int s = 0; s < steps; ++s) {
        int idx = s % n_train;
        const double *xi = X_tr + (size_t)idx * d;
        double yi = y_tr[idx];

        /* Matched control SGD update */
        double pred_c = 0.0;
        for (int j = 0; j < d; ++j) pred_c += w_ctrl[j] * xi[j];
        double err_c = pred_c - yi;
        for (int j = 0; j < d; ++j) w_ctrl[j] -= lr * err_c * xi[j];

        /* Candidate forward (with optional null-bypass parity check) */
        double pred_p = 0.0;
        if (use_bypass) {
            int sk = 0;
            pred_p = c_null_bypass_dot(w_cand, xi, gate, d, bypass_eps, &sk);
            skipped_ops += sk;
            total_ops += d;
            if (s == 0 && bypass_eps == 0.0) {
                double dense = 0.0;
                for (int j = 0; j < d; ++j) dense += (w_cand[j] * gate[j]) * xi[j];
                double perr = fabs(pred_p - dense);
                if (perr > max_parity_err) max_parity_err = perr;
            }
        } else {
            for (int j = 0; j < d; ++j) pred_p += w_cand[j] * xi[j];
        }

        double err_p = pred_p - yi;
        for (int j = 0; j < d; ++j) {
            double scale_g = use_bypass ? gate[j] : 1.0;
            g[j] = err_p * xi[j] * scale_g;
        }

        /* Optional symmetry SSL term using cyclic-shift invariant view */
        if (use_ssl && ssl_weight > 0.0) {
            double x_sym[256];
            double g_ssl[256];
            for (int j = 0; j < d; ++j) {
                x_sym[j] = xi[(j + 1) % d];
            }
            last_ssl = c_symmetry_ssl_loss_grad(w_cand, xi, x_sym, d, g_ssl);
            for (int j = 0; j < d; ++j) {
                g[j] += ssl_weight * g_ssl[j];
            }
        }

        /* Optional exact nullspace projection */
        const double *g_use = g;
        if (use_nullspace) {
            double leak = c_nullspace_project(U_null, r_null, d, g, g_proj);
            if (leak > max_leak) max_leak = leak;
            g_use = g_proj;
        }

        double gnorm2 = 0.0;
        for (int j = 0; j < d; ++j) {
            gnorm2 += g_use[j] * g_use[j];
            w_cand[j] -= lr * g_use[j];
        }
        last_gnorm = sqrt(gnorm2);
        updates += 1;
    }

    double dev_after = eval_mse(w_cand, X_dev, y_dev, n_dev, d, &new_dev_corr);
    double ret_after = eval_mse(w_cand, X_ret, y_ret, n_ret, d, NULL);
    double ctrl_dev_after = eval_mse(w_ctrl, X_dev, y_dev, n_dev, d, &ctrl_dev_corr);
    double ctrl_ret_after = eval_mse(w_ctrl, X_ret, y_ret, n_ret, d, NULL);
    eval_bits(w_cand, X_ret, y_ret, n_ret, d, new_ret_bits);

    int32_t forgetting = 0;
    for (int i = 0; i < n_ret; ++i) {
        if (old_ret_bits[i] && !new_ret_bits[i]) forgetting += 1;
    }

    out->dev_ce_before = dev_before;
    out->dev_ce_after = dev_after;
    out->ret_ce_before = ret_before;
    out->ret_ce_after = ret_after;
    out->ctrl_dev_ce_after = ctrl_dev_after;
    out->ctrl_ret_ce_after = ctrl_ret_after;
    out->dev_acc_delta = (double)(new_dev_corr - old_dev_corr) / (double)n_dev;
    out->null_leakage = max_leak;
    out->skip_ratio = total_ops > 0 ? (double)skipped_ops / (double)total_ops : 0.0;
    out->ssl_loss = last_ssl;
    out->grad_norm = last_gnorm;
    out->max_parity_err = max_parity_err;
    out->forgetting_count = forgetting;
    out->completed_updates = updates;
    out->skipped_ops = skipped_ops;
    out->total_ops = total_ops;
    out->passed = (
        isfinite(dev_after) && isfinite(ret_after) &&
        dev_after <= dev_before &&
        forgetting == 0 &&
        (!use_nullspace || max_leak <= 1e-10) &&
        (!use_bypass || bypass_eps > 0.0 || max_parity_err <= 1e-12)
    ) ? 1 : 0;
    out->elapsed_ns = now_ns() - t0;

    if (buf != stack_buf) free(buf);
    return 0;
}
