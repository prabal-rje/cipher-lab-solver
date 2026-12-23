// Pure-FP64 linear-space SRAM-resident fused CUDA/C++17 kernels for cipher inference.
// File map:
// - Helpers: warp/block reductions, clamp_logit.
// - fast_pr1_project: single-launch fused exact PR1 projection (closed-form singletons, sort/Newton).
// - fast_pr1_project_tile: unit-tiled exact PR1 projection without dense (B, O, U) posteriors.
// - fast_ngram_e_step: persistent-worker order-N backoff + null forward/backward E-step.
// - fast_ngram_probe: exact FP64 (m0, m1, m2) expectation and variance semiring for Newton lambda.
// - fast_ngram_logz: lightweight m0-only log-partition forward pass (3x less SRAM/FLOPs).
// - fast_ngram_viterbi: fused parallel-passage sparse-CSR order-N Viterbi decoder with backtrack.
// - tc_fwd_pad/tc_bwd_pad/tc_norm_pad/tc_init_end_pad/tc_check_finish/tc_post_tile: compact FP64 TC DP.
//
// Memory layout:
// - theta, counts, gradient: (B, S, U) contiguous along U for coalesced unit loads/stores.
// - tilt, posterior: (B, O, U) contiguous along U.
// - Working DP rings live in dynamic shared memory whenever they fit, with global fallback.

typedef long long I;
#ifdef __CUDACC_RTC__
#define NEG (-__longlong_as_double(0x7ff0000000000000LL))
#define POS (__longlong_as_double(0x7ff0000000000000LL))
#define FAST_SHARED extern __shared__ double dyn_smem[];
#define FAST_SYNC() do { if (blockDim.x > 32) { __syncthreads(); } else { __syncwarp(); } } while (0)
#define FAST_LDG(p) __ldg(p)
#else
#define NEG (-HUGE_VAL)
#define POS (HUGE_VAL)
#define FAST_SHARED double* dyn_smem = host_smem_ptr;
#define FAST_SYNC() ((void)0)
#define FAST_LDG(p) (*(p))
#endif

static constexpr double kUnderflowFloor = 1e-250;
static constexpr double kTcUnderflowFloor = 1e-295;
static constexpr double kScaleExpLimit = 500.0;
static constexpr double kPr1Low = 1e-300;
static constexpr double kPr1High = 1.0 - 1e-15;


// Exact Knuth TwoSum + double-double helpers for long-passage log-normalizer accumulation.
// Prevents O(L * ulp(|log_z|)) systematic rounding bias across long single passages (L >= 10^4).
__device__ inline void two_sum(double a, double b, double& s, double& e) {
#ifdef __CUDACC_RTC__
    s = __dadd_rn(a, b);
    double v = __dadd_rn(s, -a);
    e = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -v)), __dadd_rn(b, -v));
#else
    s = a + b;
    double v = s - a;
    e = (a - (s - v)) + (b - v);
#endif
}

__device__ inline void dd_add_scalar(
    double a_hi, double a_lo, double b, double& out_hi, double& out_lo
) {
    double s, e;
    two_sum(a_hi, b, s, e);
    double t = a_lo + e;
    two_sum(s, t, out_hi, out_lo);
}

__device__ inline void dd_add(
    double a_hi, double a_lo, double b_hi, double b_lo, double& out_hi, double& out_lo
) {
    double s1, s2, t1, t2, v1, v2;
    two_sum(a_hi, b_hi, s1, s2);
    two_sum(a_lo, b_lo, t1, t2);
    s2 += t1;
    two_sum(s1, s2, v1, v2);
    v2 += t2;
    two_sum(v1, v2, out_hi, out_lo);
}

__device__ inline double dd_diff(
    double a_hi, double a_lo, double b_hi, double b_lo
) {
    double d_hi, d_lo;
    dd_add(a_hi, a_lo, -b_hi, -b_lo, d_hi, d_lo);
    return d_hi + d_lo;
}

__device__ inline double dd_marginal_exponent(
    double sig_hi, double sig_lo,
    double tau_hi, double tau_lo,
    double logz_hi, double logz_lo,
    double lam
) {
    double st_hi, st_lo, d_hi, d_lo, r_hi, r_lo;
    dd_add(sig_hi, sig_lo, tau_hi, tau_lo, st_hi, st_lo);
    dd_add(st_hi, st_lo, -logz_hi, -logz_lo, d_hi, d_lo);
    dd_add_scalar(d_hi, d_lo, lam, r_hi, r_lo);
    return r_hi;
}


__device__ inline double block_sum(double val, double* reduce_buf) {
#ifdef __CUDACC_RTC__
    unsigned mask = 0xffffffffu;
    if (blockDim.x <= 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(mask, val, offset);
        }
        return val;
    }
    int lane = (int)(threadIdx.x & 31);
    int warp = (int)(threadIdx.x >> 5);
    int num_warps = (int)((blockDim.x + 31) >> 5);
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    if (lane == 0) reduce_buf[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double total = (lane < num_warps) ? reduce_buf[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(mask, total, offset);
        }
        if (lane == 0) reduce_buf[0] = total;
    }
    __syncthreads();
    double out = reduce_buf[0];
    __syncthreads();
    return out;
#else
    reduce_buf[0] = val;
    return val;
#endif
}

__device__ inline void block_sum2(
    double v0, double v1, double& o0, double& o1, double* reduce_buf
) {
#ifdef __CUDACC_RTC__
    unsigned mask = 0xffffffffu;
    if (blockDim.x <= 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            v0 += __shfl_xor_sync(mask, v0, offset);
            v1 += __shfl_xor_sync(mask, v1, offset);
        }
        o0 = v0; o1 = v1;
        return;
    }
    int lane = (int)(threadIdx.x & 31);
    int warp = (int)(threadIdx.x >> 5);
    int num_warps = (int)((blockDim.x + 31) >> 5);
    for (int offset = 16; offset > 0; offset >>= 1) {
        v0 += __shfl_down_sync(mask, v0, offset);
        v1 += __shfl_down_sync(mask, v1, offset);
    }
    if (lane == 0) {
        reduce_buf[warp] = v0;
        reduce_buf[16 + warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        double s0 = (lane < num_warps) ? reduce_buf[lane] : 0.0;
        double s1 = (lane < num_warps) ? reduce_buf[16 + lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down_sync(mask, s0, offset);
            s1 += __shfl_down_sync(mask, s1, offset);
        }
        if (lane == 0) {
            reduce_buf[0] = s0;
            reduce_buf[16] = s1;
        }
    }
    __syncthreads();
    o0 = reduce_buf[0];
    o1 = reduce_buf[16];
    __syncthreads();
#else
    reduce_buf[0] = v0; reduce_buf[16] = v1;
    o0 = v0; o1 = v1;
#endif
}

__device__ inline void block_sum4(
    double v0, double v1, double v2, double v3,
    double& o0, double& o1, double& o2, double& o3,
    double* reduce_buf
) {
#ifdef __CUDACC_RTC__
    unsigned mask = 0xffffffffu;
    if (blockDim.x <= 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            v0 += __shfl_xor_sync(mask, v0, offset);
            v1 += __shfl_xor_sync(mask, v1, offset);
            v2 += __shfl_xor_sync(mask, v2, offset);
            v3 += __shfl_xor_sync(mask, v3, offset);
        }
        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
        return;
    }
    int lane = (int)(threadIdx.x & 31);
    int warp = (int)(threadIdx.x >> 5);
    int num_warps = (int)((blockDim.x + 31) >> 5);
    for (int offset = 16; offset > 0; offset >>= 1) {
        v0 += __shfl_down_sync(mask, v0, offset);
        v1 += __shfl_down_sync(mask, v1, offset);
        v2 += __shfl_down_sync(mask, v2, offset);
        v3 += __shfl_down_sync(mask, v3, offset);
    }
    if (lane == 0) {
        reduce_buf[warp] = v0;
        reduce_buf[16 + warp] = v1;
        reduce_buf[32 + warp] = v2;
        reduce_buf[48 + warp] = v3;
    }
    __syncthreads();
    if (warp == 0) {
        double s0 = (lane < num_warps) ? reduce_buf[lane] : 0.0;
        double s1 = (lane < num_warps) ? reduce_buf[16 + lane] : 0.0;
        double s2 = (lane < num_warps) ? reduce_buf[32 + lane] : 0.0;
        double s3 = (lane < num_warps) ? reduce_buf[48 + lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down_sync(mask, s0, offset);
            s1 += __shfl_down_sync(mask, s1, offset);
            s2 += __shfl_down_sync(mask, s2, offset);
            s3 += __shfl_down_sync(mask, s3, offset);
        }
        if (lane == 0) {
            reduce_buf[0] = s0;
            reduce_buf[16] = s1;
            reduce_buf[32] = s2;
            reduce_buf[48] = s3;
        }
    }
    __syncthreads();
    o0 = reduce_buf[0];
    o1 = reduce_buf[16];
    o2 = reduce_buf[32];
    o3 = reduce_buf[48];
    __syncthreads();
#else
    reduce_buf[0] = v0; reduce_buf[16] = v1; reduce_buf[32] = v2; reduce_buf[48] = v3;
    o0 = v0; o1 = v1; o2 = v2; o3 = v3;
#endif
}

__device__ inline double block_max(double val, double* reduce_buf) {
#ifdef __CUDACC_RTC__
    unsigned mask = 0xffffffffu;
    if (blockDim.x <= 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fmax(val, __shfl_xor_sync(mask, val, offset));
        }
        return val;
    }
    int lane = (int)(threadIdx.x & 31);
    int warp = (int)(threadIdx.x >> 5);
    int num_warps = (int)((blockDim.x + 31) >> 5);
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(mask, val, offset));
    }
    if (lane == 0) reduce_buf[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double best = (lane < num_warps) ? reduce_buf[lane] : NEG;
        for (int offset = 16; offset > 0; offset >>= 1) {
            best = fmax(best, __shfl_down_sync(mask, best, offset));
        }
        if (lane == 0) reduce_buf[0] = best;
    }
    __syncthreads();
    double out = reduce_buf[0];
    __syncthreads();
    return out;
#else
    reduce_buf[0] = val;
    return val;
#endif
}


// ============================================================================
// 3. Single-launch fused exact FP64 PR1 projection across all (b, code, unit).
// ============================================================================
// One thread owns one (b, code, u) triple!
// - m == 0: skip.
// - m == 1: exact closed form, zero logit(), zero sort().
// - 2 <= m <= 32: register insertion sort + exact prefix level.
// - m > 64: exact piecewise-linear Newton on sum max(v_i - tau, 0) == sigma (3-6 scans, O(m)).
__device__ inline double clamp_logit(double p) {
    double c = (p < kPr1Low) ? kPr1Low : ((p > kPr1High) ? kPr1High : p);
    return log(c / (1.0 - c));
}

__device__ inline void pr1_project_one(
    I q,
    int b, int c, int u, int du,
    int S, int U, int O,
    int post_u_stride, int tilt_u_stride, int tilt_u_offset,
    double sigma,
    int use_code_sigma,
    const double* code_sigma,
    int pr1_mode,
    int null_unit,
    const double* theta,
    const double* null_prob_arr,
    const I* code_offsets,
    const I* code_occurrences,
    const double* tilt_in,
    const double* posterior,
    double* tilt_out,
    double* code_imbalance
) {
    const I begin = code_offsets[c];
    const I end = code_offsets[c + 1];
    const int m = (int)(end - begin);
    if (m <= 0) {
        code_imbalance[q] = 0.0;
        return;
    }

    const double sig = use_code_sigma ? code_sigma[c] : sigma;
    const bool use_face = (pr1_mode == 1) && (
        theta[((I)b * S + c) * U + u] == 0.0 ||
        (null_unit >= 0 && u == null_unit && null_prob_arr[b] == 0.0)
    );
    const bool use_logits = use_face || (pr1_mode == 2);
    const bool undamped = use_face;
    const I post_base = (I)b * O * post_u_stride + du;
    const I tilt_base = (I)b * O * tilt_u_stride + (tilt_u_offset + du);

    // Fast exact closed form for singleton codes (m == 1)
    if (m == 1) {
        const I occ = code_occurrences[begin];
        const I pat = post_base + occ * post_u_stride;
        const I tat = tilt_base + occ * tilt_u_stride;
        const double val = posterior[pat];
        const double old = tilt_in[tat];
        const bool valid = use_logits ? isfinite(val) : (val > 0.0);
        const double proj = (valid && sig > 0.0) ? sig : 0.0;
        tilt_out[tat] = undamped ? proj : (0.5 * (old + proj));
        code_imbalance[q] = use_logits ? 0.0 : ((sig - old) * val);
        return;
    }

    // Exact register-sorted projection for 2 <= m <= 32
    if (m <= 32) {
        double vals[32];
        double sorted[32];
        int n_pos = 0;
        double max_p = 0.0;
        double dot_op = 0.0;
        for (int i = 0; i < m; ++i) {
            const I occ = code_occurrences[begin + i];
            const double val = posterior[post_base + occ * post_u_stride];
            const double old = tilt_in[tilt_base + occ * tilt_u_stride];
            if (!use_logits) {
                if (val > max_p) max_p = val;
                dot_op += old * val;
            }
            const bool valid = use_logits ? isfinite(val) : (val > 0.0);
            if (valid) {
                double v = use_logits ? val : (clamp_logit(val) + old);
                vals[i] = v;
                int pos = n_pos;
                while (pos > 0 && sorted[pos - 1] < v) {
                    sorted[pos] = sorted[pos - 1];
                    --pos;
                }
                sorted[pos] = v;
                ++n_pos;
            } else {
                vals[i] = NEG;
            }
        }
        code_imbalance[q] = use_logits ? 0.0 : (sig * max_p - dot_op);
        if (n_pos == 0 || sig <= 0.0) {
            for (int i = 0; i < m; ++i) {
                const I tat = tilt_base + code_occurrences[begin + i] * tilt_u_stride;
                tilt_out[tat] = undamped ? 0.0 : (0.5 * tilt_in[tat]);
            }
            return;
        }
        double cum = 0.0;
        double level = sorted[0] - sig;
        for (int k = 0; k < n_pos; ++k) {
            cum += sorted[k];
            double cand = (cum - sig) / (double)(k + 1);
            if (sorted[k] > cand) level = cand;
        }
        for (int i = 0; i < m; ++i) {
            const I tat = tilt_base + code_occurrences[begin + i] * tilt_u_stride;
            const double old = tilt_in[tat];
            double proj = 0.0;
            if (vals[i] != NEG) {
                double diff = vals[i] - level;
                if (diff > 0.0) proj = diff;
            }
            tilt_out[tat] = undamped ? proj : (0.5 * (old + proj));
        }
        return;
    }

    // Exact piecewise-linear Newton for m > 32 (zero extra memory, exact active-set convergence!).
    const bool cache_in_out = (tilt_out != tilt_in);
    double max_p = 0.0;
    double dot_op = 0.0;
    double v_max = NEG;
    double v_min = POS;
    int n_pos = 0;
    for (int i = 0; i < m; ++i) {
        const I occ = code_occurrences[begin + i];
        const I tat = tilt_base + occ * tilt_u_stride;
        const double val = posterior[post_base + occ * post_u_stride];
        const double old = tilt_in[tat];
        if (!use_logits) {
            if (val > max_p) max_p = val;
            dot_op += old * val;
        }
        const bool valid = use_logits ? isfinite(val) : (val > 0.0);
        if (valid) {
            double v = use_logits ? val : (clamp_logit(val) + old);
            if (cache_in_out) tilt_out[tat] = v;
            if (v > v_max) v_max = v;
            if (v < v_min) v_min = v;
            ++n_pos;
        } else if (cache_in_out) {
            tilt_out[tat] = NEG;
        }
    }
    code_imbalance[q] = use_logits ? 0.0 : (sig * max_p - dot_op);
    if (n_pos == 0 || sig <= 0.0) {
        for (int i = 0; i < m; ++i) {
            const I tat = tilt_base + code_occurrences[begin + i] * tilt_u_stride;
            tilt_out[tat] = undamped ? 0.0 : (0.5 * tilt_in[tat]);
        }
        return;
    }

    double lo = v_min - sig / (double)n_pos;
    double hi = v_max;
    double tau = v_max - sig;
    if (tau < lo) tau = lo;
    if (tau > hi) tau = 0.5 * (lo + hi);

    for (int iter = 0; iter < 64; ++iter) {
        double active_sum = 0.0;
        int active_cnt = 0;
        double min_above = POS;
        double max_below = NEG;
        for (int i = 0; i < m; ++i) {
            const I occ = code_occurrences[begin + i];
            const I tat = tilt_base + occ * tilt_u_stride;
            double v;
            if (cache_in_out) {
                v = tilt_out[tat];
                if (v == NEG) continue;
            } else {
                const double val = posterior[post_base + occ * post_u_stride];
                const bool valid = use_logits ? isfinite(val) : (val > 0.0);
                if (!valid) continue;
                v = use_logits ? val : (clamp_logit(val) + tilt_in[tat]);
            }
            if (v > tau) {
                active_sum += v;
                ++active_cnt;
                if (v < min_above) min_above = v;
            } else {
                if (v > max_below) max_below = v;
            }
        }
        double excess = (active_sum - (double)active_cnt * tau) - sig;
        if (active_cnt > 0) {
            double cand = (active_sum - sig) / (double)active_cnt;
            if (cand <= min_above && cand >= max_below) {
                tau = cand;
                break;
            }
            if (excess > 0.0) {
                lo = fmax(lo, tau);
                tau = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
            } else {
                hi = fmin(hi, tau);
                tau = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
            }
        } else {
            hi = fmin(hi, tau);
            tau = 0.5 * (lo + hi);
        }
        if (hi - lo <= 1e-15 * fmax(1.0, fabs(tau))) break;
    }

    for (int i = 0; i < m; ++i) {
        const I occ = code_occurrences[begin + i];
        const I tat = tilt_base + occ * tilt_u_stride;
        const double old = tilt_in[tat];
        double proj = 0.0;
        if (cache_in_out) {
            const double v = tilt_out[tat];
            if (v != NEG) {
                double diff = v - tau;
                if (diff > 0.0) proj = diff;
            }
        } else {
            const double val = posterior[post_base + occ * post_u_stride];
            const bool valid = use_logits ? isfinite(val) : (val > 0.0);
            if (valid) {
                double v = use_logits ? val : (clamp_logit(val) + old);
                double diff = v - tau;
                if (diff > 0.0) proj = diff;
            }
        }
        tilt_out[tat] = undamped ? proj : (0.5 * (old + proj));
    }
}

extern "C" __global__ void fast_pr1_project(
    int total_items,
    int B, int S, int U, int O,
    double sigma,
    int use_code_sigma,
    const double* code_sigma,   // optional (S,) per-code PR1 budget when use_code_sigma != 0
    int pr1_mode,               // 0=standard, 1=zero_face Danskin, 2=precomputed logits damped
    int null_unit,              // >=0 when null unit is active, else -1
    const double* theta,        // (B, S, U) when pr1_mode == 1, else unused
    const double* null_prob_arr,// (B,) when pr1_mode == 1 && null_unit >= 0, else unused
    const I* code_offsets,
    const I* code_occurrences,
    const double* tilt_in,      // (B, O, U)
    const double* posterior,    // (B, O, U) (or log-scores on face / mode 2)
    double* tilt_out,           // (B, O, U) (may alias tilt_in!)
    double* code_imbalance      // (B, S * U) max reduced afterward, or directly per-code
) {
    I q = (I)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total_items) return;
    const int u = (int)(q % U);
    const int c = (int)((q / U) % S);
    const int b = (int)(q / ((I)S * U));
    pr1_project_one(
        q, b, c, u, u, S, U, O, U, U, 0,
        sigma, use_code_sigma, code_sigma, pr1_mode, null_unit,
        theta, null_prob_arr, code_offsets, code_occurrences,
        tilt_in, posterior, tilt_out, code_imbalance);
}

extern "C" __global__ void fast_pr1_project_tile(
    int total_items,
    int B, int S, int U, int O,
    int u_start, int u_tile,
    int tilt_u_stride, int tilt_u_offset,
    double sigma,
    int use_code_sigma,
    const double* code_sigma,
    int pr1_mode,
    int null_unit,
    const double* theta,
    const double* null_prob_arr,
    const I* code_offsets,
    const I* code_occurrences,
    const double* tilt_in,
    const double* posterior_tile,
    double* tilt_out,
    double* code_imbalance
) {
    I q = (I)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total_items) return;
    const int du = (int)(q % u_tile);
    const int u = u_start + du;
    const int c = (int)((q / u_tile) % S);
    const int b = (int)(q / ((I)S * u_tile));
    pr1_project_one(
        q, b, c, u, du, S, U, O, u_tile, tilt_u_stride, tilt_u_offset,
        sigma, use_code_sigma, code_sigma, pr1_mode, null_unit,
        theta, null_prob_arr, code_offsets, code_occurrences,
        tilt_in, posterior_tile, tilt_out, code_imbalance);
}

// ============================================================================
// 4. Silent-backoff exact absolute-discounting order-N HMM E-step (K=1..20).
// ============================================================================
// Every non-root state dst in 1..M-1 uniquely identifies its last emitted unit
// state_last_unit[dst] in 0..U-1. States are ordered by non-decreasing context
// length so backoff DAG sweeps run in parallel across depth levels with zero
// atomics and zero floating-point cancellation.
__device__ inline void ngram_forward_transition(
    int M, int max_depth,
    const int* depth_offsets, const int* bo_child_offsets, const int* bo_children,
    const double* bo_weight,
    const int* in_edge_offsets, const int* in_src, const double* in_prob,
    int n_in_heavy, const int* in_heavy_dst,
    int n_in_light, const int* in_light_dst,
    double* eff, double* a_tilde_out, int tid, int stride) {
    // 1) Parallel top-down silent backoff across context depths
    for (int d = max_depth - 1; d >= 0; --d) {
        const int begin = depth_offsets[d];
        const int end = depth_offsets[d + 1];
        for (int c = begin + tid; c < end; c += stride) {
            double add = 0.0;
            for (int at = bo_child_offsets[c]; at < bo_child_offsets[c + 1]; ++at) {
                int ch = bo_children[at];
                add += eff[ch] * bo_weight[ch];
            }
            eff[c] += add;
        }
        FAST_SYNC();
    }
    // 2) Incoming-CSR sparse transition into destination states 1..M-1
    if (tid == 0) a_tilde_out[0] = 0.0;
#ifdef __CUDACC_RTC__
    if (stride >= 32 && (stride & 31) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int num_warps = stride >> 5;
        for (int idx = warp; idx < n_in_heavy; idx += num_warps) {
            const int dst = in_heavy_dst[idx];
            const int beg = in_edge_offsets[dst];
            const int end = in_edge_offsets[dst + 1];
            double acc = 0.0;
            for (int e = beg + lane; e < end; e += 32) {
                acc += eff[in_src[e]] * in_prob[e];
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0) a_tilde_out[dst] = acc;
        }
        for (int idx = tid; idx < n_in_light; idx += stride) {
            const int dst = in_light_dst[idx];
            double acc = 0.0;
            for (int e = in_edge_offsets[dst]; e < in_edge_offsets[dst + 1]; ++e) {
                acc += eff[in_src[e]] * in_prob[e];
            }
            a_tilde_out[dst] = acc;
        }
        FAST_SYNC();
        return;
    }
#else
    (void)n_in_heavy; (void)in_heavy_dst; (void)n_in_light; (void)in_light_dst;
#endif
    for (int dst = tid + 1; dst < M; dst += stride) {
        double acc = 0.0;
        for (int e = in_edge_offsets[dst]; e < in_edge_offsets[dst + 1]; ++e) {
            acc += eff[in_src[e]] * in_prob[e];
        }
        a_tilde_out[dst] = acc;
    }
    FAST_SYNC();
}

__device__ inline void ngram_forward_transition3(
    int M, int max_depth,
    const int* depth_offsets, const int* bo_child_offsets, const int* bo_children,
    const double* bo_weight,
    const int* in_edge_offsets, const int* in_src, const double* in_prob,
    int n_in_heavy, const int* in_heavy_dst,
    int n_in_light, const int* in_light_dst,
    double* e0, double* e1, double* e2,
    double* o0, double* o1, double* o2,
    int tid, int stride) {
    for (int d = max_depth - 1; d >= 0; --d) {
        const int begin = depth_offsets[d];
        const int end = depth_offsets[d + 1];
        for (int c = begin + tid; c < end; c += stride) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int at = bo_child_offsets[c]; at < bo_child_offsets[c + 1]; ++at) {
                int ch = bo_children[at];
                double w = bo_weight[ch];
                a0 += e0[ch] * w;
                a1 += e1[ch] * w;
                a2 += e2[ch] * w;
            }
            e0[c] += a0;
            e1[c] += a1;
            e2[c] += a2;
        }
        FAST_SYNC();
    }
    if (tid == 0) { o0[0] = 0.0; o1[0] = 0.0; o2[0] = 0.0; }
#ifdef __CUDACC_RTC__
    if (stride >= 32 && (stride & 31) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int num_warps = stride >> 5;
        for (int idx = warp; idx < n_in_heavy; idx += num_warps) {
            const int dst = in_heavy_dst[idx];
            const int beg = in_edge_offsets[dst];
            const int end = in_edge_offsets[dst + 1];
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int e = beg + lane; e < end; e += 32) {
                const int src = in_src[e];
                const double p = in_prob[e];
                a0 += e0[src] * p;
                a1 += e1[src] * p;
                a2 += e2[src] * p;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, offset);
                a1 += __shfl_down_sync(0xffffffffu, a1, offset);
                a2 += __shfl_down_sync(0xffffffffu, a2, offset);
            }
            if (lane == 0) {
                o0[dst] = a0;
                o1[dst] = a1;
                o2[dst] = a2;
            }
        }
        for (int idx = tid; idx < n_in_light; idx += stride) {
            const int dst = in_light_dst[idx];
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int e = in_edge_offsets[dst]; e < in_edge_offsets[dst + 1]; ++e) {
                const int src = in_src[e];
                const double p = in_prob[e];
                a0 += e0[src] * p;
                a1 += e1[src] * p;
                a2 += e2[src] * p;
            }
            o0[dst] = a0;
            o1[dst] = a1;
            o2[dst] = a2;
        }
        FAST_SYNC();
        return;
    }
#else
    (void)n_in_heavy; (void)in_heavy_dst; (void)n_in_light; (void)in_light_dst;
#endif
    for (int dst = tid + 1; dst < M; dst += stride) {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        for (int e = in_edge_offsets[dst]; e < in_edge_offsets[dst + 1]; ++e) {
            int src = in_src[e];
            double p = in_prob[e];
            a0 += e0[src] * p;
            a1 += e1[src] * p;
            a2 += e2[src] * p;
        }
        o0[dst] = a0;
        o1[dst] = a1;
        o2[dst] = a2;
    }
    FAST_SYNC();
}

__device__ inline void ngram_backward_out_transition(
    int M,
    const int* out_edge_offsets, const int* out_dst, const double* out_prob,
    int n_out_heavy, const int* out_heavy_src,
    int n_out_light, const int* out_light_src,
    const double* b_tilde, double* eff, int tid, int stride) {
#ifdef __CUDACC_RTC__
    if (stride >= 32 && (stride & 31) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int num_warps = stride >> 5;
        for (int idx = warp; idx < n_out_heavy; idx += num_warps) {
            const int c = out_heavy_src[idx];
            const int beg = out_edge_offsets[c];
            const int end = out_edge_offsets[c + 1];
            double acc = 0.0;
            for (int e = beg + lane; e < end; e += 32) {
                acc += out_prob[e] * b_tilde[out_dst[e]];
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0) eff[c] = acc;
        }
        for (int idx = tid; idx < n_out_light; idx += stride) {
            const int c = out_light_src[idx];
            double acc = 0.0;
            for (int e = out_edge_offsets[c]; e < out_edge_offsets[c + 1]; ++e) {
                acc += out_prob[e] * b_tilde[out_dst[e]];
            }
            eff[c] = acc;
        }
        FAST_SYNC();
        return;
    }
#else
    (void)n_out_heavy; (void)out_heavy_src; (void)n_out_light; (void)out_light_src;
#endif
    for (int c = tid; c < M; c += stride) {
        double acc = 0.0;
        for (int e = out_edge_offsets[c]; e < out_edge_offsets[c + 1]; ++e) {
            acc += out_prob[e] * b_tilde[out_dst[e]];
        }
        eff[c] = acc;
    }
    FAST_SYNC();
}

__device__ inline double resolve_damp(int tilted, const double* damp_in_b, I idx) {
    if (tilted == 0) return 1.0;
    const double raw = damp_in_b[idx];
    return (tilted == 1) ? exp(-raw) : raw;
}

__device__ inline int resolve_damp_positive(int tilted, const double* damp_in_b, I idx) {
    if (tilted == 0) return 1;
    const double raw = damp_in_b[idx];
    return (tilted == 1) ? (isfinite(raw) ? 1 : 0) : ((raw > 0.0) ? 1 : 0);
}

__device__ inline double resolve_log_damp(int tilted, const double* damp_in_b, I idx) {
    if (tilted == 0) return 0.0;
    const double raw = damp_in_b[idx];
    if (tilted == 1) return isfinite(raw) ? (-raw) : NEG;
    return (raw > 0.0) ? log(raw) : NEG;
}

__device__ inline void load_ngram_emissions(
    int end_p, int max_w, int K, int U, int tilted,
    int null_unit, double s_real, double s_null,
    I row_offset, const I* windows, const I* occurrence,
    const double* theta_b, const double* damp_in_b,
    double* emit_buf, int tid, int stride) {
    int total = max_w * U;
    I win_row = (row_offset + end_p) * (K + 1);
    for (int idx = tid; idx < total; idx += stride) {
        int w = idx / U + 1;
        int u = idx % U;
        I occ = occurrence[win_row + w];
        if (occ < 0) {
            emit_buf[idx] = 0.0;
            continue;
        }
        I code = windows[win_row + w];
        double damp = resolve_damp(tilted, damp_in_b, occ * U + u);
        double scale = (u == null_unit) ? s_null : s_real;
        emit_buf[idx] = theta_b[code * U + u] * (damp * scale);
    }
}

__device__ inline void load_ngram_emissions_backward(
    int p, int L, int K, int U, int tilted,
    int null_unit, double s_real, double s_null,
    I row_offset, const I* windows, const I* occurrence,
    const double* theta_b, const double* damp_in_b,
    double* emit_buf, double* damp_buf, int tid, int stride) {
    int max_w = (L - p < K) ? (L - p) : K;
    int total = max_w * U;
    for (int idx = tid; idx < total; idx += stride) {
        int w = idx / U + 1;
        int u = idx % U;
        I win_row = (row_offset + p + w) * (K + 1);
        I occ = occurrence[win_row + w];
        if (occ < 0) {
            emit_buf[idx] = 0.0;
            damp_buf[idx] = 0.0;
            continue;
        }
        I code = windows[win_row + w];
        double damp = resolve_damp(tilted, damp_in_b, occ * U + u);
        double scale = (u == null_unit) ? s_null : s_real;
        emit_buf[idx] = theta_b[code * U + u] * (damp * scale);
        damp_buf[idx] = damp;
    }
}

__device__ inline double log_ngram_emission(
    I win_row, int w, int u, int U, int tilted,
    int null_unit, double s_real, double s_null,
    const I* windows, const I* occurrence,
    const double* theta_b, const double* damp_in_b) {
    I occ = occurrence[win_row + w];
    if (occ < 0) return NEG;
    I code = windows[win_row + w];
    double th = theta_b[code * U + u];
    double log_dp = resolve_log_damp(tilted, damp_in_b, occ * U + u);
    double sc = (u == null_unit) ? s_null : s_real;
    if (!(th > 0.0 && isfinite(log_dp) && sc > 0.0)) return NEG;
    return log(th) + log_dp + log(sc);
}

extern "C" __global__ void fast_ngram_e_step(
    int total_tasks,
    int U,
    int M,
    int max_depth,
    int S,
    int O,
    int B,
    int K,
    int tilted,
    int want_counts,
    int want_grad,
    int want_post,
    int u_tile_start,
    int u_tile_len,
    int zero_face,
    int use_smem,
    int max_L,
    int null_unit,
    double base_null_prob,
    const I* offsets,
    const I* lengths,
    const I* run_ids,
    const I* windows,
    const I* occurrence,
    const int* depth_offsets,
    const int* bo_parent,
    const double* bo_weight,
    const int* bo_child_offsets,
    const int* bo_children,
    const int* in_edge_offsets,
    const int* in_src,
    const double* in_prob,
    int n_in_heavy,
    const int* in_heavy_dst,
    int n_in_light,
    const int* in_light_dst,
    const int* out_edge_offsets,
    const int* out_dst,
    const double* out_prob,
    int n_out_heavy,
    const int* out_heavy_src,
    int n_out_light,
    const int* out_light_src,
    const int* state_last_unit,
    const int* unit_state_offsets,
    const int* unit_states,
    const double* theta,
    const double* damp_in,
    const double* lam_arr,
    const double* null_prob_arr,
    double* work_a_tilde,
    double* work_sig,
    double* work_sig_lo,
    int* work_live,
    double* work_global_tmp,
    double* counts,
    double* gradient,
    double* posterior,
    double* log_z_out,
    double* pieces_out,
    double* coverage_out,
    double* null_grad_out,
    int* flags_out
) {
    FAST_SHARED
    const int worker = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int ring_w = K + 1;
    const int tmp_doubles = 80 + 3 * ring_w + 3 * K * U + (K + 3) * M;
    double* ws = use_smem ? dyn_smem : (work_global_tmp + (I)worker * tmp_doubles);

    double* reduce_buf = ws;
    double* f_w = reduce_buf + 80;
    double* emit_buf = f_w + ring_w;
    double* damp_buf = emit_buf + K * U;
    double* dot_buf = damp_buf + K * U;
    double* eff = dot_buf + K * U;
    double* b_tilde = eff + M;
    double* beta_ring = b_tilde + M;
    double* tau_ring = beta_ring + (I)ring_w * M;
    double* tau_lo_ring = tau_ring + ring_w;
    const bool no_atomic_acc = (total_tasks == B) && (K == 1);

#ifdef __CUDACC_RTC__
    __shared__ int bs_live[24];
#else
    int bs_live[24];
#endif

    double* a_tilde_all = work_a_tilde + (I)worker * (max_L + 1) * M;
    double* sig = work_sig + (I)worker * (max_L + 1);
    double* sig_lo = work_sig_lo + (I)worker * (max_L + 1);
    int* live = work_live + (I)worker * (max_L + 1);

    for (int task = worker; task < total_tasks; task += (int)gridDim.x) {
        const int r_idx = task / B;
        const int b = task % B;
        const I run_id = run_ids[r_idx];
        const int L = (int)lengths[run_id];
        const I row_offset = offsets[run_id];
        const double lam = lam_arr[b];
        const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
        const double s_real = (null_unit >= 0) ? ((1.0 - p_null) / (1.0 - base_null_prob)) : 1.0;
        const double s_null = (null_unit >= 0) ? p_null : 1.0;
        const double* theta_b = theta + (I)b * S * U;
        const double* damp_in_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
        double* counts_b = want_counts ? (counts + (I)b * S * U) : nullptr;
        double* grad_b = want_grad ? (gradient + (I)b * S * U) : nullptr;
        double* post_b = (want_post == 1)
            ? (posterior + (I)b * O * U)
            : ((want_post == 2) ? (posterior + (I)b * O * u_tile_len) : nullptr);

        if (tid == 0) {
            sig[0] = 0.0;
            sig_lo[0] = 0.0;
            live[0] = 1;
            flags_out[task] = 0;
        }
        for (int c = tid; c < M; c += stride) eff[c] = (c == 0) ? 1.0 : 0.0;
        FAST_SYNC();
        ngram_forward_transition(
            M, max_depth, depth_offsets, bo_child_offsets, bo_children, bo_weight,
            in_edge_offsets, in_src, in_prob,
            n_in_heavy, in_heavy_dst, n_in_light, in_light_dst,
            eff, a_tilde_all, tid, stride);

        int task_flag = 0;
        for (int p = 1; p <= L; ++p) {
            const int max_w = (p < K) ? p : K;
            if (tid == 0) {
                double ref_hi = NEG;
                double ref_lo = 0.0;
                I win_row = (row_offset + p) * (K + 1);
                for (int w = 1; w <= max_w; ++w) {
                    if (windows[win_row + w] >= 0 && live[p - w]) {
                        double sh = sig[p - w];
                        double sl = sig_lo[p - w];
                        if (sh > ref_hi || (sh == ref_hi && sl > ref_lo)) {
                            ref_hi = sh;
                            ref_lo = sl;
                        }
                    }
                }
                f_w[0] = ref_hi;
                reduce_buf[65] = ref_lo;
                for (int w = 1; w <= max_w; ++w) {
                    if (windows[win_row + w] >= 0 && live[p - w] && isfinite(ref_hi)) {
                        f_w[w] = exp(dd_diff(sig[p - w], sig_lo[p - w], ref_hi, ref_lo));
                    } else {
                        f_w[w] = 0.0;
                    }
                }
            }
            FAST_SYNC();

            const double ref_hi = f_w[0];
            const double ref_lo = reduce_buf[65];
            if (!isfinite(ref_hi)) {
                if (tid == 0) { sig[p] = NEG; sig_lo[p] = 0.0; live[p] = 0; }
                double* at_p = a_tilde_all + (I)p * M;
                for (int c = tid; c < M; c += stride) at_p[c] = 0.0;
                FAST_SYNC();
                continue;
            }

            double eff_ref_hi = ref_hi;
            double eff_ref_lo = ref_lo;
            double total = 0.0;
            load_ngram_emissions(p, max_w, K, U, tilted, null_unit, s_real, s_null,
                                 row_offset, windows, occurrence,
                                 theta_b, damp_in_b, emit_buf, tid, stride);
            FAST_SYNC();

            double my_sum = 0.0;
            if (tid == 0) eff[0] = 0.0;
            for (int dst = tid + 1; dst < M; dst += stride) {
                const int u = state_last_unit[dst];
                double acc = 0.0;
                if (u >= 0) {
                    for (int w = 1; w <= max_w; ++w) {
                        double fw = f_w[w];
                        if (fw == 0.0) continue;
                        double e = emit_buf[(w - 1) * U + u];
                        if (e != 0.0) {
                            acc += fw * (e * a_tilde_all[(I)(p - w) * M + dst]);
                        }
                    }
                }
                eff[dst] = acc;
                my_sum += acc;
            }
            total = block_sum(my_sum, reduce_buf);
            if (total <= kUnderflowFloor && isfinite(total)) {
                // Exact log-space active-term rescue: handles both small emissions and
                // wide sig gaps when a higher-sig predecessor has zero emission support.
                double my_best = NEG;
                I win_row = (row_offset + p) * (K + 1);
                for (int dst = tid + 1; dst < M; dst += stride) {
                    const int u = state_last_unit[dst];
                    if (u < 0) continue;
                    for (int w = 1; w <= max_w; ++w) {
                        if (!live[p - w]) continue;
                        double log_e = log_ngram_emission(
                            win_row, w, u, U, tilted, null_unit, s_real, s_null,
                            windows, occurrence, theta_b, damp_in_b);
                        double prev = a_tilde_all[(I)(p - w) * M + dst];
                        if (isfinite(log_e) && prev > 0.0) {
                            double rel_s = dd_diff(sig[p - w], sig_lo[p - w], ref_hi, ref_lo);
                            my_best = fmax(my_best, rel_s + log_e + log(prev));
                        }
                    }
                }
                double best_rel = block_max(my_best, reduce_buf);
                if (isfinite(best_rel)) {
                    dd_add_scalar(ref_hi, ref_lo, best_rel, eff_ref_hi, eff_ref_lo);
                    double my_sum2 = 0.0;
                    if (tid == 0) eff[0] = 0.0;
                    for (int dst = tid + 1; dst < M; dst += stride) {
                        const int u = state_last_unit[dst];
                        double acc = 0.0;
                        if (u >= 0) {
                            for (int w = 1; w <= max_w; ++w) {
                                if (!live[p - w]) continue;
                                double log_e = log_ngram_emission(
                                    win_row, w, u, U, tilted, null_unit, s_real, s_null,
                                    windows, occurrence, theta_b, damp_in_b);
                                double prev = a_tilde_all[(I)(p - w) * M + dst];
                                if (isfinite(log_e) && prev > 0.0) {
                                    double rel_s = dd_diff(
                                        sig[p - w], sig_lo[p - w], ref_hi, ref_lo);
                                    acc += exp((rel_s + log_e + log(prev)) - best_rel);
                                }
                            }
                        }
                        eff[dst] = acc;
                        my_sum2 += acc;
                    }
                    total = block_sum(my_sum2, reduce_buf);
                }
            }

            if (!isfinite(total)) { task_flag = 8; break; }
            if (total > 0.0) {
                const double inv_t = 1.0 / total;
                const bool use_div = !isfinite(inv_t);
                for (int c = tid; c < M; c += stride) {
                    eff[c] = use_div ? (eff[c] / total) : (eff[c] * inv_t);
                }
                if (tid == 0) {
                    double tmp_hi, tmp_lo, s_hi, s_lo;
                    dd_add_scalar(eff_ref_hi, eff_ref_lo, lam, tmp_hi, tmp_lo);
                    dd_add_scalar(tmp_hi, tmp_lo, log(total), s_hi, s_lo);
                    sig[p] = s_hi;
                    sig_lo[p] = s_lo;
                    live[p] = 1;
                    if (!isfinite(s_hi)) flags_out[task] = 8;
                }
                FAST_SYNC();
                if (flags_out[task]) { task_flag = flags_out[task]; break; }
                if (p < L) {
                    ngram_forward_transition(
                        M, max_depth, depth_offsets, bo_child_offsets, bo_children, bo_weight,
                        in_edge_offsets, in_src, in_prob,
                        n_in_heavy, in_heavy_dst, n_in_light, in_light_dst,
                        eff, a_tilde_all + (I)p * M, tid, stride);
                }
            } else {
                if (tid == 0) { sig[p] = NEG; sig_lo[p] = 0.0; live[p] = 0; }
                if (p < L) {
                    double* at_p = a_tilde_all + (I)p * M;
                    for (int c = tid; c < M; c += stride) at_p[c] = 0.0;
                }
                FAST_SYNC();
            }
        }

        if (task_flag == 0 && !live[L]) task_flag = 1;
        if (task_flag != 0) {
            if (tid == 0) {
                atomicOr(flags_out + task, task_flag);
                log_z_out[task] = NEG;
                pieces_out[task] = 0.0;
                coverage_out[task] = 0.0;
                null_grad_out[task] = 0.0;
            }
            FAST_SYNC();
            continue;
        }

        const double log_z_hi = sig[L];
        const double log_z_lo = sig_lo[L];
        if (tid == 0) {
            log_z_out[task] = log_z_hi;
            for (int r = 0; r < ring_w; ++r) {
                tau_ring[r] = NEG;
                tau_lo_ring[r] = 0.0;
                bs_live[r] = 0;
            }
            tau_ring[L % ring_w] = 0.0;
            tau_lo_ring[L % ring_w] = 0.0;
            bs_live[L % ring_w] = 1;
        }
        double* b_end = beta_ring + (I)(L % ring_w) * M;
        for (int c = tid; c < M; c += stride) b_end[c] = 1.0;
        FAST_SYNC();

        double my_pieces = 0.0;
        double my_covered = 0.0;
        double my_g_null = 0.0;
        double my_real_pieces = 0.0;

        for (int p = L - 1; p >= 0; --p) {
            const int max_w = (L - p < K) ? (L - p) : K;
            if (tid == 0) {
                double ref_b_hi = NEG;
                double ref_b_lo = 0.0;
                for (int w = 1; w <= max_w; ++w) {
                    int after_slot = (p + w) % ring_w;
                    I win_row = (row_offset + p + w) * (K + 1);
                    if (windows[win_row + w] >= 0 && bs_live[after_slot]) {
                        double th_b = tau_ring[after_slot];
                        double tl_b = tau_lo_ring[after_slot];
                        if (th_b > ref_b_hi || (th_b == ref_b_hi && tl_b > ref_b_lo)) {
                            ref_b_hi = th_b;
                            ref_b_lo = tl_b;
                        }
                    }
                }
                f_w[0] = ref_b_hi;
                reduce_buf[65] = ref_b_lo;
                for (int w = 1; w <= max_w; ++w) {
                    int after_slot = (p + w) % ring_w;
                    I win_row = (row_offset + p + w) * (K + 1);
                    if (windows[win_row + w] >= 0 && bs_live[after_slot] && isfinite(ref_b_hi)) {
                        f_w[w] = exp(dd_diff(
                            tau_ring[after_slot], tau_lo_ring[after_slot], ref_b_hi, ref_b_lo));
                    } else {
                        f_w[w] = 0.0;
                    }
                }
            }
            FAST_SYNC();

            load_ngram_emissions_backward(p, L, K, U, tilted, null_unit, s_real, s_null,
                                          row_offset, windows, occurrence,
                                          theta_b, damp_in_b, emit_buf, damp_buf, tid, stride);
            FAST_SYNC();

            // 1) Exact marginals, pre-emission gradients & exact d log Z / d p_null
            if (live[p]) {
                const double sig_p_hi = sig[p];
                const double sig_p_lo = sig_lo[p];
                const double* at_p = a_tilde_all + (I)p * M;
                const int occ_pairs = max_w * U;
                unsigned int w_mask = 0u;
                for (int w = 1; w <= max_w; ++w) {
                    const int after_slot = (p + w) % ring_w;
                    const I win_row = (row_offset + p + w) * (K + 1);
                    if (bs_live[after_slot] && occurrence[win_row + w] >= 0) {
                        w_mask |= (1u << (w - 1));
                    }
                }
                if (w_mask != 0u) {
                    for (int idx = tid; idx < occ_pairs; idx += stride) {
                        dot_buf[idx] = 0.0;
                    }
                    FAST_SYNC();
                    for (int dst = tid + 1; dst < M; dst += stride) {
                        const int u = state_last_unit[dst];
                        if (u < 0 || u == null_unit) continue;
                        const double av = at_p[dst];
                        if (av == 0.0) continue;
                        for (int w = 1; w <= max_w; ++w) {
                            if (!(w_mask & (1u << (w - 1)))) continue;
                            const int after_slot = (p + w) % ring_w;
                            const double prod = av * beta_ring[(I)after_slot * M + dst];
                            if (prod != 0.0) {
                                atomicAdd(dot_buf + (w - 1) * U + u, prod);
                            }
                        }
                    }
                    if (null_unit >= 0) {
                        const int n_beg = unit_state_offsets[null_unit];
                        const int n_end = unit_state_offsets[null_unit + 1];
                        for (int w0 = 1; w0 <= max_w; w0 += 4) {
                            const int sl0 = (p + w0) % ring_w;
                            const int sl1 = (w0 + 1 <= max_w) ? ((p + w0 + 1) % ring_w) : -1;
                            const int sl2 = (w0 + 2 <= max_w) ? ((p + w0 + 2) % ring_w) : -1;
                            const int sl3 = (w0 + 3 <= max_w) ? ((p + w0 + 3) % ring_w) : -1;
                            const int l0 = (int)((w_mask >> (w0 - 1)) & 1u);
                            const int l1 = (sl1 >= 0) ? (int)((w_mask >> w0) & 1u) : 0;
                            const int l2 = (sl2 >= 0) ? (int)((w_mask >> (w0 + 1)) & 1u) : 0;
                            const int l3 = (sl3 >= 0) ? (int)((w_mask >> (w0 + 2)) & 1u) : 0;
                            if (!(l0 || l1 || l2 || l3)) continue;
                            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                            for (int at = n_beg + tid; at < n_end; at += stride) {
                                const int dst = unit_states[at];
                                const double av = at_p[dst];
                                if (av == 0.0) continue;
                                if (l0) s0 += av * beta_ring[(I)sl0 * M + dst];
                                if (l1) s1 += av * beta_ring[(I)sl1 * M + dst];
                                if (l2) s2 += av * beta_ring[(I)sl2 * M + dst];
                                if (l3) s3 += av * beta_ring[(I)sl3 * M + dst];
                            }
                            if (w0 + 1 > max_w) {
                                double t0 = block_sum(s0, reduce_buf);
                                if (tid == 0 && l0) dot_buf[(w0 - 1) * U + null_unit] = t0;
                            } else {
                                double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
                                block_sum4(s0, s1, s2, s3, t0, t1, t2, t3, reduce_buf);
                                if (tid == 0) {
                                    if (l0) dot_buf[(w0 - 1) * U + null_unit] = t0;
                                    if (l1) dot_buf[w0 * U + null_unit] = t1;
                                    if (l2) dot_buf[(w0 + 1) * U + null_unit] = t2;
                                    if (l3) dot_buf[(w0 + 2) * U + null_unit] = t3;
                                }
                            }
                        }
                    }
                    FAST_SYNC();
                }
                for (int idx = tid; idx < occ_pairs; idx += stride) {
                    const int w = idx / U + 1;
                    const int u = idx % U;
                    const int after_slot = (p + w) % ring_w;
                    I win_row = (row_offset + p + w) * (K + 1);
                    I occ = occurrence[win_row + w];
                    if (occ < 0) continue;
                    I code = windows[win_row + w];
                    double th_val = theta_b[code * U + u];
                    const bool is_face = zero_face && (
                        th_val == 0.0 || (u == null_unit && p_null == 0.0)
                    );
                    const bool write_post = (want_post == 1)
                        || (want_post == 2 && u >= u_tile_start && u < u_tile_start + u_tile_len);
                    const I post_slot = (want_post == 1)
                        ? (occ * U + u)
                        : (occ * u_tile_len + (u - u_tile_start));
                    if (!bs_live[after_slot]) {
                        if (write_post && is_face) post_b[post_slot] = NEG;
                        continue;
                    }
                    const double dot = dot_buf[idx];
                    if (!(dot > 0.0)) {
                        if (write_post && is_face) post_b[post_slot] = NEG;
                        continue;
                    }
                    double exp_arg = dd_marginal_exponent(
                        sig_p_hi, sig_p_lo,
                        tau_ring[after_slot], tau_lo_ring[after_slot],
                        log_z_hi, log_z_lo, lam);
                    double dp_val = damp_buf[idx];
                    double g_val = 0.0;
                    double post_val = 0.0;
                    if (u == null_unit) {
                        double g_unscaled_th = 0.0;
                        if (fabs(exp_arg) < kScaleExpLimit && dp_val > 0.0) {
                            double g_unscaled = dot * (exp(exp_arg) * dp_val);
                            g_unscaled_th = g_unscaled * th_val;
                            g_val = g_unscaled * p_null;
                            post_val = g_unscaled_th * p_null;
                        } else if (resolve_damp_positive(tilted, damp_in_b, occ * U + u)) {
                            double log_gu = log(dot) + exp_arg
                                + resolve_log_damp(tilted, damp_in_b, occ * U + u);
                            g_unscaled_th = (th_val > 0.0) ? exp(log_gu + log(th_val)) : 0.0;
                            g_val = (want_grad && p_null > 0.0) ? exp(log_gu + log(p_null)) : 0.0;
                            post_val = (th_val > 0.0 && p_null > 0.0)
                                ? exp(log_gu + log(th_val) + log(p_null))
                                : 0.0;
                        }
                        if (!isfinite(g_unscaled_th) || !isfinite(g_val) || !isfinite(post_val)) {
                            atomicOr(flags_out + task, 8);
                            continue;
                        }
                        my_g_null += g_unscaled_th;
                    } else {
                        if (fabs(exp_arg) < kScaleExpLimit && dp_val > 0.0) {
                            g_val = dot * (exp(exp_arg) * dp_val * s_real);
                            post_val = g_val * th_val;
                        } else if (resolve_damp_positive(tilted, damp_in_b, occ * U + u)
                                   && s_real > 0.0) {
                            double log_g = log(dot) + exp_arg
                                + resolve_log_damp(tilted, damp_in_b, occ * U + u) + log(s_real);
                            g_val = want_grad ? exp(log_g) : 0.0;
                            post_val = (th_val > 0.0) ? exp(log_g + log(th_val)) : 0.0;
                        }
                        if (!isfinite(g_val) || !isfinite(post_val)) {
                            atomicOr(flags_out + task, 8);
                            continue;
                        }
                        my_real_pieces += post_val;
                    }
                    if (post_val > 0.0) {
                        if (want_counts) {
                            if (no_atomic_acc) {
                                counts_b[code * U + u] += post_val;
                            } else {
                                atomicAdd(counts_b + code * U + u, post_val);
                            }
                        }
                        my_pieces += post_val;
                        my_covered += (double)w * post_val;
                    }
                    if (want_grad && g_val > 0.0) {
                        if (no_atomic_acc) {
                            grad_b[code * U + u] += g_val;
                        } else {
                            atomicAdd(grad_b + code * U + u, g_val);
                        }
                    }
                    if (write_post) {
                        if (is_face) {
                            const bool has_coeff = (u == null_unit)
                                ? ((th_val == 0.0 && p_null > 0.0) || (p_null == 0.0 && th_val > 0.0))
                                : (s_real > 0.0);
                            post_b[post_slot] = has_coeff ? (log(dot) + exp_arg) : NEG;
                        } else {
                            post_b[post_slot] = post_val;
                        }
                    }
                }
            } else if (want_post && zero_face) {
                const int occ_pairs = max_w * U;
                for (int idx = tid; idx < occ_pairs; idx += stride) {
                    const int w = idx / U + 1;
                    const int u = idx % U;
                    if (want_post == 2 && (u < u_tile_start || u >= u_tile_start + u_tile_len)) {
                        continue;
                    }
                    I win_row = (row_offset + p + w) * (K + 1);
                    I occ = occurrence[win_row + w];
                    if (occ < 0) continue;
                    I code = windows[win_row + w];
                    if (theta_b[code * U + u] == 0.0 || (u == null_unit && p_null == 0.0)) {
                        const I post_slot = (want_post == 1)
                            ? (occ * U + u)
                            : (occ * u_tile_len + (u - u_tile_start));
                        post_b[post_slot] = NEG;
                    }
                }
            }
            FAST_SYNC();
            if (flags_out[task]) { task_flag = flags_out[task]; break; }

            // 2) Propagate backward messages from p + w into beta_ring[p % ring_w]
            const int cur_slot = p % ring_w;
            double* b_cur = beta_ring + (I)cur_slot * M;
            const double ref_b_hi = f_w[0];
            const double ref_b_lo = reduce_buf[65];
            if (!isfinite(ref_b_hi)) {
                for (int c = tid; c < M; c += stride) b_cur[c] = 0.0;
                if (tid == 0) {
                    tau_ring[cur_slot] = NEG;
                    tau_lo_ring[cur_slot] = 0.0;
                    bs_live[cur_slot] = 0;
                }
                FAST_SYNC();
                continue;
            }

            double eff_ref_b_hi = ref_b_hi;
            double eff_ref_b_lo = ref_b_lo;
            double total_b = 0.0;
            if (tid == 0) b_tilde[0] = 0.0;
            for (int dst = tid + 1; dst < M; dst += stride) {
                const int u = state_last_unit[dst];
                double acc = 0.0;
                if (u >= 0) {
                    for (int w = 1; w <= max_w; ++w) {
                        double fw = f_w[w];
                        if (fw == 0.0) continue;
                        double e = emit_buf[(w - 1) * U + u];
                        if (e != 0.0) {
                            int after_slot = (p + w) % ring_w;
                            acc += fw * (e * beta_ring[(I)after_slot * M + dst]);
                        }
                    }
                }
                b_tilde[dst] = acc;
            }
            FAST_SYNC();

            // Outgoing CSR sparse transition
            ngram_backward_out_transition(
                M, out_edge_offsets, out_dst, out_prob,
                n_out_heavy, out_heavy_src, n_out_light, out_light_src,
                b_tilde, eff, tid, stride);

            // Parallel bottom-up reverse DAG silent backoff (depth 1..max_depth)
            for (int d = 1; d <= max_depth; ++d) {
                const int begin = depth_offsets[d];
                const int end = depth_offsets[d + 1];
                for (int c = begin + tid; c < end; c += stride) {
                    eff[c] += bo_weight[c] * eff[bo_parent[c]];
                }
                FAST_SYNC();
            }

            double my_tb = 0.0;
            for (int c = tid; c < M; c += stride) my_tb += eff[c];
            total_b = block_sum(my_tb, reduce_buf);
            if (total_b <= kUnderflowFloor && isfinite(total_b)) {
                double my_best_b = NEG;
                for (int dst = tid + 1; dst < M; dst += stride) {
                    const int u = state_last_unit[dst];
                    if (u < 0) continue;
                    for (int w = 1; w <= max_w; ++w) {
                        int after_slot = (p + w) % ring_w;
                        if (!bs_live[after_slot]) continue;
                        I win_row = (row_offset + p + w) * (K + 1);
                        double log_e = log_ngram_emission(
                            win_row, w, u, U, tilted, null_unit, s_real, s_null,
                            windows, occurrence, theta_b, damp_in_b);
                        double nxt_b = beta_ring[(I)after_slot * M + dst];
                        if (isfinite(log_e) && nxt_b > 0.0) {
                            double rel_t = dd_diff(
                                tau_ring[after_slot], tau_lo_ring[after_slot],
                                ref_b_hi, ref_b_lo);
                            my_best_b = fmax(my_best_b, rel_t + log_e + log(nxt_b));
                        }
                    }
                }
                double best_rel_b = block_max(my_best_b, reduce_buf);
                if (isfinite(best_rel_b)) {
                    dd_add_scalar(ref_b_hi, ref_b_lo, best_rel_b, eff_ref_b_hi, eff_ref_b_lo);
                    if (tid == 0) b_tilde[0] = 0.0;
                    for (int dst = tid + 1; dst < M; dst += stride) {
                        const int u = state_last_unit[dst];
                        double acc = 0.0;
                        if (u >= 0) {
                            for (int w = 1; w <= max_w; ++w) {
                                int after_slot = (p + w) % ring_w;
                                if (!bs_live[after_slot]) continue;
                                I win_row = (row_offset + p + w) * (K + 1);
                                double log_e = log_ngram_emission(
                                    win_row, w, u, U, tilted, null_unit, s_real, s_null,
                                    windows, occurrence, theta_b, damp_in_b);
                                double nxt_b = beta_ring[(I)after_slot * M + dst];
                                if (isfinite(log_e) && nxt_b > 0.0) {
                                    double rel_t = dd_diff(
                                        tau_ring[after_slot], tau_lo_ring[after_slot],
                                        ref_b_hi, ref_b_lo);
                                    acc += exp((rel_t + log_e + log(nxt_b)) - best_rel_b);
                                }
                            }
                        }
                        b_tilde[dst] = acc;
                    }
                    FAST_SYNC();
                    ngram_backward_out_transition(
                        M, out_edge_offsets, out_dst, out_prob,
                        n_out_heavy, out_heavy_src, n_out_light, out_light_src,
                        b_tilde, eff, tid, stride);
                    for (int d = 1; d <= max_depth; ++d) {
                        const int begin = depth_offsets[d];
                        const int end = depth_offsets[d + 1];
                        for (int c = begin + tid; c < end; c += stride) {
                            eff[c] += bo_weight[c] * eff[bo_parent[c]];
                        }
                        FAST_SYNC();
                    }
                    double my_tb2 = 0.0;
                    for (int c = tid; c < M; c += stride) my_tb2 += eff[c];
                    total_b = block_sum(my_tb2, reduce_buf);
                }
            }

            if (!isfinite(total_b)) { task_flag = 8; break; }
            if (total_b > 0.0) {
                const double inv_b = 1.0 / total_b;
                const bool use_div = !isfinite(inv_b);
                for (int c = tid; c < M; c += stride) {
                    b_cur[c] = use_div ? (eff[c] / total_b) : (eff[c] * inv_b);
                }
                if (tid == 0) {
                    double tmp_hi, tmp_lo, t_hi, t_lo;
                    dd_add_scalar(eff_ref_b_hi, eff_ref_b_lo, lam, tmp_hi, tmp_lo);
                    dd_add_scalar(tmp_hi, tmp_lo, log(total_b), t_hi, t_lo);
                    tau_ring[cur_slot] = t_hi;
                    tau_lo_ring[cur_slot] = t_lo;
                    bs_live[cur_slot] = 1;
                    if (!isfinite(t_hi)) flags_out[task] = 8;
                }
            } else {
                for (int c = tid; c < M; c += stride) b_cur[c] = 0.0;
                if (tid == 0) {
                    tau_ring[cur_slot] = NEG;
                    tau_lo_ring[cur_slot] = 0.0;
                    bs_live[cur_slot] = 0;
                }
            }
            FAST_SYNC();
            if (flags_out[task]) { task_flag = flags_out[task]; break; }
        }

        double total_pieces = 0.0, total_covered = 0.0, total_g_null = 0.0, total_real = 0.0;
        block_sum4(my_pieces, my_covered, my_g_null, my_real_pieces,
                   total_pieces, total_covered, total_g_null, total_real, reduce_buf);
        if (tid == 0) {
            if (task_flag) {
                atomicOr(flags_out + task, task_flag);
                null_grad_out[task] = 0.0;
            } else {
                pieces_out[task] = total_pieces;
                coverage_out[task] = total_covered;
                null_grad_out[task] = (null_unit >= 0)
                    ? (total_g_null - total_real / (1.0 - p_null))
                    : 0.0;
                double b0 = beta_ring[0];
                double bz_hi = NEG, bz_lo = 0.0;
                if (bs_live[0] && b0 > 0.0) {
                    dd_add_scalar(tau_ring[0], tau_lo_ring[0], log(b0), bz_hi, bz_lo);
                }
                double bz_err = isfinite(bz_hi)
                    ? fabs(dd_diff(bz_hi, bz_lo, log_z_hi, log_z_lo))
                    : POS;
                if (!(bz_err <= 1e-9 * fmax(1.0, fabs(log_z_hi)))) {
                    atomicOr(flags_out + task, 4);
                }
                if (!(fabs(total_covered - (double)L) <= 1e-9 * fmax(1.0, (double)L))) {
                    atomicOr(flags_out + task, 16);
                }
            }
        }
        FAST_SYNC();
    }
}

// ============================================================================
// 5. Silent-backoff absolute-discounting (m0, m1, m2) scalar probe (K=1..20, O(K*M) mem).
// ============================================================================
extern "C" __global__ void fast_ngram_probe(
    int total_tasks,
    int U,
    int M,
    int max_depth,
    int S,
    int O,
    int B,
    int K,
    int tilted,
    int use_smem,
    int null_unit,
    double base_null_prob,
    const I* offsets,
    const I* lengths,
    const I* run_ids,
    const I* windows,
    const I* occurrence,
    const int* depth_offsets,
    const int* bo_child_offsets,
    const int* bo_children,
    const double* bo_weight,
    const int* in_edge_offsets,
    const int* in_src,
    const double* in_prob,
    int n_in_heavy,
    const int* in_heavy_dst,
    int n_in_light,
    const int* in_light_dst,
    const int* state_last_unit,
    const double* theta,
    const double* damp_in,
    const double* lam_arr,
    const double* null_prob_arr,
    double* work_global_tmp,
    double* log_z_out,
    double* pieces_out,
    double* variance_out,
    int* flags_out
) {
    FAST_SHARED
    const int worker = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int ring_w = K + 1;
    const int probe_doubles = 80 + 4 * ring_w + K * U + 3 * (K + 2) * M;
    double* ws = use_smem ? dyn_smem : (work_global_tmp + (I)worker * probe_doubles);

    double* reduce_buf = ws;
    double* f_w = reduce_buf + 80;
    double* emit_buf = f_w + ring_w;
    double* sig_ring = emit_buf + K * U;
    double* sig_lo_ring = sig_ring + ring_w;
    double* mu_ring = sig_lo_ring + ring_w;
    double* m0_cur = mu_ring + ring_w;
    double* m1_cur = m0_cur + M;
    double* m2_cur = m1_cur + M;
    double* m0_ring = m2_cur + M;
    double* m1_ring = m0_ring + (I)ring_w * M;
    double* m2_ring = m1_ring + (I)ring_w * M;

#ifdef __CUDACC_RTC__
    __shared__ int live_ring[24];
#else
    int live_ring[24];
#endif

    for (int task = worker; task < total_tasks; task += (int)gridDim.x) {
        const int r_idx = task / B;
        const int b = task % B;
        const I run_id = run_ids[r_idx];
        const int L = (int)lengths[run_id];
        const I row_offset = offsets[run_id];
        const double lam = lam_arr[b];
        const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
        const double s_real = (null_unit >= 0) ? ((1.0 - p_null) / (1.0 - base_null_prob)) : 1.0;
        const double s_null = (null_unit >= 0) ? p_null : 1.0;
        const double* theta_b = theta + (I)b * S * U;
        const double* damp_in_b = tilted ? (damp_in + (I)b * O * U) : nullptr;

        if (tid == 0) {
            for (int r = 0; r < ring_w; ++r) {
                sig_ring[r] = NEG;
                sig_lo_ring[r] = 0.0;
                mu_ring[r] = 0.0;
                live_ring[r] = 0;
            }
            sig_ring[0] = 0.0;
            sig_lo_ring[0] = 0.0;
            mu_ring[0] = 0.0;
            live_ring[0] = 1;
            flags_out[task] = 0;
        }
        for (int c = tid; c < M; c += stride) {
            m0_cur[c] = (c == 0) ? 1.0 : 0.0;
            m1_cur[c] = 0.0;
            m2_cur[c] = 0.0;
            m1_ring[c] = 0.0;
            m2_ring[c] = 0.0;
        }
        FAST_SYNC();
        ngram_forward_transition(
            M, max_depth, depth_offsets, bo_child_offsets, bo_children, bo_weight,
            in_edge_offsets, in_src, in_prob,
            n_in_heavy, in_heavy_dst, n_in_light, in_light_dst,
            m0_cur, m0_ring, tid, stride);

        int task_flag = 0;
        for (int p = 1; p <= L; ++p) {
            const int max_w = (p < K) ? p : K;
            if (tid == 0) {
                double ref_hi = NEG;
                double ref_lo = 0.0;
                I win_row = (row_offset + p) * (K + 1);
                for (int w = 1; w <= max_w; ++w) {
                    int prev_slot = (p - w) % ring_w;
                    if (windows[win_row + w] >= 0 && live_ring[prev_slot]) {
                        double sh = sig_ring[prev_slot];
                        double sl = sig_lo_ring[prev_slot];
                        if (sh > ref_hi || (sh == ref_hi && sl > ref_lo)) {
                            ref_hi = sh;
                            ref_lo = sl;
                        }
                    }
                }
                f_w[0] = ref_hi;
                reduce_buf[65] = ref_lo;
                for (int w = 1; w <= max_w; ++w) {
                    int prev_slot = (p - w) % ring_w;
                    if (windows[win_row + w] >= 0 && live_ring[prev_slot] && isfinite(ref_hi)) {
                        f_w[w] = exp(dd_diff(
                            sig_ring[prev_slot], sig_lo_ring[prev_slot], ref_hi, ref_lo));
                    } else {
                        f_w[w] = 0.0;
                    }
                }
            }
            FAST_SYNC();

            const int cur_slot = p % ring_w;
            const double ref_hi = f_w[0];
            const double ref_lo = reduce_buf[65];
            if (!isfinite(ref_hi)) {
                if (tid == 0) {
                    sig_ring[cur_slot] = NEG;
                    sig_lo_ring[cur_slot] = 0.0;
                    live_ring[cur_slot] = 0;
                }
                for (int c = tid; c < M; c += stride) {
                    m0_cur[c] = 0.0; m1_cur[c] = 0.0; m2_cur[c] = 0.0;
                    m0_ring[(I)cur_slot * M + c] = 0.0;
                    m1_ring[(I)cur_slot * M + c] = 0.0;
                    m2_ring[(I)cur_slot * M + c] = 0.0;
                }
                FAST_SYNC();
                continue;
            }

            double eff_ref_hi = ref_hi;
            double eff_ref_lo = ref_lo;
            double total = 0.0;
            load_ngram_emissions(p, max_w, K, U, tilted, null_unit, s_real, s_null,
                                 row_offset, windows, occurrence,
                                 theta_b, damp_in_b, emit_buf, tid, stride);
            FAST_SYNC();

            if (tid == 0) {
                double best_sc = -1.0;
                double chosen_mu = 0.0;
                for (int w = 1; w <= max_w; ++w) {
                    double fw = f_w[w];
                    if (fw <= 0.0) continue;
                    double max_e = 0.0;
                    for (int u = 0; u < U; ++u) {
                        double ev = emit_buf[(w - 1) * U + u];
                        if (ev > max_e) max_e = ev;
                    }
                    double sc = fw * max_e;
                    if (sc > best_sc) {
                        best_sc = sc;
                        chosen_mu = mu_ring[(p - w) % ring_w] + 1.0;
                    }
                }
                reduce_buf[64] = chosen_mu;
            }
            FAST_SYNC();
            double mu_base = reduce_buf[64];

            double my_sum = 0.0;
            if (tid == 0) { m0_cur[0] = 0.0; m1_cur[0] = 0.0; m2_cur[0] = 0.0; }
            for (int dst = tid + 1; dst < M; dst += stride) {
                const int u = state_last_unit[dst];
                double a0 = 0.0, a1 = 0.0, a2 = 0.0;
                if (u >= 0) {
                    for (int w = 1; w <= max_w; ++w) {
                        double fw = f_w[w];
                        if (fw == 0.0) continue;
                        double e = emit_buf[(w - 1) * U + u];
                        if (e != 0.0) {
                            const double coef = fw * e;
                            const int prev_slot = (p - w) % ring_w;
                            const double dw = (mu_ring[prev_slot] + 1.0) - mu_base;
                            const I at = (I)prev_slot * M + dst;
                            const double p0 = m0_ring[at];
                            const double p1 = m1_ring[at];
                            const double p2 = m2_ring[at];
                            a0 += coef * p0;
                            a1 += coef * (p1 + dw * p0);
                            a2 += coef * (p2 + 2.0 * dw * p1 + (dw * dw) * p0);
                        }
                    }
                }
                m0_cur[dst] = a0;
                m1_cur[dst] = a1;
                m2_cur[dst] = a2;
                my_sum += a0;
            }
            total = block_sum(my_sum, reduce_buf);
            if (total <= kUnderflowFloor && isfinite(total)) {
                double my_best = NEG;
                double my_best_mu = 0.0;
                I win_row = (row_offset + p) * (K + 1);
                for (int dst = tid + 1; dst < M; dst += stride) {
                    const int u = state_last_unit[dst];
                    if (u < 0) continue;
                    for (int w = 1; w <= max_w; ++w) {
                        int prev_slot = (p - w) % ring_w;
                        if (!live_ring[prev_slot]) continue;
                        double log_e = log_ngram_emission(
                            win_row, w, u, U, tilted, null_unit, s_real, s_null,
                            windows, occurrence, theta_b, damp_in_b);
                        double p0 = m0_ring[(I)prev_slot * M + dst];
                        if (isfinite(log_e) && p0 > 0.0) {
                            double rel_s = dd_diff(
                                sig_ring[prev_slot], sig_lo_ring[prev_slot], ref_hi, ref_lo);
                            double cand = rel_s + log_e + log(p0);
                            if (cand > my_best) {
                                my_best = cand;
                                my_best_mu = mu_ring[prev_slot] + 1.0;
                            }
                        }
                    }
                }
                double best_rel = block_max(my_best, reduce_buf);
                if (isfinite(best_rel)) {
                    double win_mu = (my_best == best_rel) ? my_best_mu : NEG;
                    mu_base = block_max(win_mu, reduce_buf);
                    dd_add_scalar(ref_hi, ref_lo, best_rel, eff_ref_hi, eff_ref_lo);
                    double my_sum2 = 0.0;
                    if (tid == 0) { m0_cur[0] = 0.0; m1_cur[0] = 0.0; m2_cur[0] = 0.0; }
                    for (int dst = tid + 1; dst < M; dst += stride) {
                        const int u = state_last_unit[dst];
                        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
                        if (u >= 0) {
                            for (int w = 1; w <= max_w; ++w) {
                                int prev_slot = (p - w) % ring_w;
                                if (!live_ring[prev_slot]) continue;
                                double log_e = log_ngram_emission(
                                    win_row, w, u, U, tilted, null_unit, s_real, s_null,
                                    windows, occurrence, theta_b, damp_in_b);
                                const I at = (I)prev_slot * M + dst;
                                const double p0 = m0_ring[at];
                                if (isfinite(log_e) && p0 > 0.0) {
                                    const double rel_s = dd_diff(
                                        sig_ring[prev_slot], sig_lo_ring[prev_slot],
                                        ref_hi, ref_lo);
                                    const double w0 = exp((rel_s + log_e + log(p0)) - best_rel);
                                    const double dw = (mu_ring[prev_slot] + 1.0) - mu_base;
                                    const double r1 = m1_ring[at] / p0;
                                    const double r2 = m2_ring[at] / p0;
                                    a0 += w0;
                                    a1 += w0 * (r1 + dw);
                                    a2 += w0 * (r2 + 2.0 * dw * r1 + dw * dw);
                                }
                            }
                        }
                        m0_cur[dst] = a0;
                        m1_cur[dst] = a1;
                        m2_cur[dst] = a2;
                        my_sum2 += a0;
                    }
                    total = block_sum(my_sum2, reduce_buf);
                }
            }

            if (!isfinite(total)) { task_flag = 8; break; }
            if (total > 0.0) {
                const double inv_t = 1.0 / total;
                const bool use_div = !isfinite(inv_t);
                double my_m1 = 0.0;
                for (int c = tid; c < M; c += stride) {
                    m0_cur[c] = use_div ? (m0_cur[c] / total) : (m0_cur[c] * inv_t);
                    m1_cur[c] = use_div ? (m1_cur[c] / total) : (m1_cur[c] * inv_t);
                    m2_cur[c] = use_div ? (m2_cur[c] / total) : (m2_cur[c] * inv_t);
                    my_m1 += m1_cur[c];
                }
                double delta = block_sum(my_m1, reduce_buf);
                for (int c = tid; c < M; c += stride) {
                    double v0 = m0_cur[c];
                    double v1 = m1_cur[c];
                    double v2 = m2_cur[c] - 2.0 * delta * v1 + (delta * delta) * v0;
                    m1_cur[c] = v1 - delta * v0;
                    m2_cur[c] = (v2 > 0.0) ? v2 : 0.0;
                }
                if (tid == 0) {
                    double tmp_hi, tmp_lo, s_hi, s_lo;
                    dd_add_scalar(eff_ref_hi, eff_ref_lo, lam, tmp_hi, tmp_lo);
                    dd_add_scalar(tmp_hi, tmp_lo, log(total), s_hi, s_lo);
                    sig_ring[cur_slot] = s_hi;
                    sig_lo_ring[cur_slot] = s_lo;
                    mu_ring[cur_slot] = mu_base + delta;
                    live_ring[cur_slot] = 1;
                    if (!isfinite(s_hi)) flags_out[task] = 8;
                }
                FAST_SYNC();
                if (flags_out[task]) { task_flag = flags_out[task]; break; }
                if (p < L) {
                    ngram_forward_transition3(
                        M, max_depth, depth_offsets, bo_child_offsets, bo_children, bo_weight,
                        in_edge_offsets, in_src, in_prob,
                        n_in_heavy, in_heavy_dst, n_in_light, in_light_dst,
                        m0_cur, m1_cur, m2_cur,
                        m0_ring + (I)cur_slot * M,
                        m1_ring + (I)cur_slot * M,
                        m2_ring + (I)cur_slot * M,
                        tid, stride);
                }
            } else {
                if (tid == 0) {
                    sig_ring[cur_slot] = NEG;
                    sig_lo_ring[cur_slot] = 0.0;
                    live_ring[cur_slot] = 0;
                }
                for (int c = tid; c < M; c += stride) {
                    m0_cur[c] = 0.0; m1_cur[c] = 0.0; m2_cur[c] = 0.0;
                    m0_ring[(I)cur_slot * M + c] = 0.0;
                    m1_ring[(I)cur_slot * M + c] = 0.0;
                    m2_ring[(I)cur_slot * M + c] = 0.0;
                }
                FAST_SYNC();
            }
        }

        const int end_slot = L % ring_w;
        if (task_flag == 0 && !live_ring[end_slot]) task_flag = 1;
        if (task_flag != 0) {
            if (tid == 0) {
                atomicOr(flags_out + task, task_flag);
                log_z_out[task] = NEG;
                pieces_out[task] = 0.0;
                variance_out[task] = 0.0;
            }
            FAST_SYNC();
            continue;
        }

        double my_m2 = 0.0;
        for (int c = tid; c < M; c += stride) {
            my_m2 += m2_cur[c];
        }
        double tot_var = block_sum(my_m2, reduce_buf);
        if (tid == 0) {
            log_z_out[task] = sig_ring[end_slot];
            pieces_out[task] = mu_ring[end_slot];
            variance_out[task] = (tot_var > 0.0) ? tot_var : 0.0;
        }
        FAST_SYNC();
    }
}

// ============================================================================
// 6. Lightweight m0-only log-partition forward pass (3x smaller SRAM & FLOPs).
// ============================================================================
extern "C" __global__ void fast_ngram_logz(
    int total_tasks,
    int U,
    int M,
    int max_depth,
    int S,
    int O,
    int B,
    int K,
    int tilted,
    int use_smem,
    int null_unit,
    double base_null_prob,
    const I* offsets,
    const I* lengths,
    const I* run_ids,
    const I* windows,
    const I* occurrence,
    const int* depth_offsets,
    const int* bo_child_offsets,
    const int* bo_children,
    const double* bo_weight,
    const int* in_edge_offsets,
    const int* in_src,
    const double* in_prob,
    int n_in_heavy,
    const int* in_heavy_dst,
    int n_in_light,
    const int* in_light_dst,
    const int* state_last_unit,
    const double* theta,
    const double* damp_in,
    const double* lam_arr,
    const double* null_prob_arr,
    double* work_global_tmp,
    double* log_z_out,
    int* flags_out
) {
    FAST_SHARED
    const int worker = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int ring_w = K + 1;
    const int logz_doubles = 80 + 3 * ring_w + K * U + (K + 2) * M;
    double* ws = use_smem ? dyn_smem : (work_global_tmp + (I)worker * logz_doubles);

    double* reduce_buf = ws;
    double* f_w = reduce_buf + 80;
    double* emit_buf = f_w + ring_w;
    double* sig_ring = emit_buf + K * U;
    double* sig_lo_ring = sig_ring + ring_w;
    double* m0_cur = sig_lo_ring + ring_w;
    double* m0_ring = m0_cur + M;

#ifdef __CUDACC_RTC__
    __shared__ int live_ring[24];
#else
    int live_ring[24];
#endif

    for (int task = worker; task < total_tasks; task += (int)gridDim.x) {
        const int r_idx = task / B;
        const int b = task % B;
        const I run_id = run_ids[r_idx];
        const int L = (int)lengths[run_id];
        const I row_offset = offsets[run_id];
        const double lam = lam_arr[b];
        const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
        const double s_real = (null_unit >= 0) ? ((1.0 - p_null) / (1.0 - base_null_prob)) : 1.0;
        const double s_null = (null_unit >= 0) ? p_null : 1.0;
        const double* theta_b = theta + (I)b * S * U;
        const double* damp_in_b = tilted ? (damp_in + (I)b * O * U) : nullptr;

        if (tid == 0) {
            for (int r = 0; r < ring_w; ++r) {
                sig_ring[r] = NEG;
                sig_lo_ring[r] = 0.0;
                live_ring[r] = 0;
            }
            sig_ring[0] = 0.0;
            sig_lo_ring[0] = 0.0;
            live_ring[0] = 1;
            flags_out[task] = 0;
        }
        for (int c = tid; c < M; c += stride) {
            m0_cur[c] = (c == 0) ? 1.0 : 0.0;
        }
        FAST_SYNC();
        ngram_forward_transition(
            M, max_depth, depth_offsets, bo_child_offsets, bo_children, bo_weight,
            in_edge_offsets, in_src, in_prob,
            n_in_heavy, in_heavy_dst, n_in_light, in_light_dst,
            m0_cur, m0_ring, tid, stride);

        int task_flag = 0;
        for (int p = 1; p <= L; ++p) {
            const int max_w = (p < K) ? p : K;
            if (tid == 0) {
                double ref_hi = NEG;
                double ref_lo = 0.0;
                I win_row = (row_offset + p) * (K + 1);
                for (int w = 1; w <= max_w; ++w) {
                    int prev_slot = (p - w) % ring_w;
                    if (windows[win_row + w] >= 0 && live_ring[prev_slot]) {
                        double sh = sig_ring[prev_slot];
                        double sl = sig_lo_ring[prev_slot];
                        if (sh > ref_hi || (sh == ref_hi && sl > ref_lo)) {
                            ref_hi = sh;
                            ref_lo = sl;
                        }
                    }
                }
                f_w[0] = ref_hi;
                reduce_buf[65] = ref_lo;
                for (int w = 1; w <= max_w; ++w) {
                    int prev_slot = (p - w) % ring_w;
                    if (windows[win_row + w] >= 0 && live_ring[prev_slot] && isfinite(ref_hi)) {
                        f_w[w] = exp(dd_diff(
                            sig_ring[prev_slot], sig_lo_ring[prev_slot], ref_hi, ref_lo));
                    } else {
                        f_w[w] = 0.0;
                    }
                }
            }
            FAST_SYNC();

            const int cur_slot = p % ring_w;
            const double ref_hi = f_w[0];
            const double ref_lo = reduce_buf[65];
            if (!isfinite(ref_hi)) {
                if (tid == 0) {
                    sig_ring[cur_slot] = NEG;
                    sig_lo_ring[cur_slot] = 0.0;
                    live_ring[cur_slot] = 0;
                }
                for (int c = tid; c < M; c += stride) {
                    m0_cur[c] = 0.0;
                    m0_ring[(I)cur_slot * M + c] = 0.0;
                }
                FAST_SYNC();
                continue;
            }

            double eff_ref_hi = ref_hi;
            double eff_ref_lo = ref_lo;
            load_ngram_emissions(p, max_w, K, U, tilted, null_unit, s_real, s_null,
                                 row_offset, windows, occurrence,
                                 theta_b, damp_in_b, emit_buf, tid, stride);
            FAST_SYNC();

            double my_sum = 0.0;
            if (tid == 0) m0_cur[0] = 0.0;
            for (int dst = tid + 1; dst < M; dst += stride) {
                const int u = state_last_unit[dst];
                double a0 = 0.0;
                if (u >= 0) {
                    for (int w = 1; w <= max_w; ++w) {
                        double fw = f_w[w];
                        if (fw == 0.0) continue;
                        double e = emit_buf[(w - 1) * U + u];
                        if (e != 0.0) {
                            const int prev_slot = (p - w) % ring_w;
                            a0 += fw * (e * m0_ring[(I)prev_slot * M + dst]);
                        }
                    }
                }
                m0_cur[dst] = a0;
                my_sum += a0;
            }
            double total = block_sum(my_sum, reduce_buf);
            if (total <= kUnderflowFloor && isfinite(total)) {
                double my_best = NEG;
                I win_row = (row_offset + p) * (K + 1);
                for (int dst = tid + 1; dst < M; dst += stride) {
                    const int u = state_last_unit[dst];
                    if (u < 0) continue;
                    for (int w = 1; w <= max_w; ++w) {
                        int prev_slot = (p - w) % ring_w;
                        if (!live_ring[prev_slot]) continue;
                        double log_e = log_ngram_emission(
                            win_row, w, u, U, tilted, null_unit, s_real, s_null,
                            windows, occurrence, theta_b, damp_in_b);
                        double p0 = m0_ring[(I)prev_slot * M + dst];
                        if (isfinite(log_e) && p0 > 0.0) {
                            double rel_s = dd_diff(
                                sig_ring[prev_slot], sig_lo_ring[prev_slot], ref_hi, ref_lo);
                            my_best = fmax(my_best, rel_s + log_e + log(p0));
                        }
                    }
                }
                double best_rel = block_max(my_best, reduce_buf);
                if (isfinite(best_rel)) {
                    dd_add_scalar(ref_hi, ref_lo, best_rel, eff_ref_hi, eff_ref_lo);
                    double my_sum2 = 0.0;
                    if (tid == 0) m0_cur[0] = 0.0;
                    for (int dst = tid + 1; dst < M; dst += stride) {
                        const int u = state_last_unit[dst];
                        double a0 = 0.0;
                        if (u >= 0) {
                            for (int w = 1; w <= max_w; ++w) {
                                int prev_slot = (p - w) % ring_w;
                                if (!live_ring[prev_slot]) continue;
                                double log_e = log_ngram_emission(
                                    win_row, w, u, U, tilted, null_unit, s_real, s_null,
                                    windows, occurrence, theta_b, damp_in_b);
                                const double p0 = m0_ring[(I)prev_slot * M + dst];
                                if (isfinite(log_e) && p0 > 0.0) {
                                    const double rel_s = dd_diff(
                                        sig_ring[prev_slot], sig_lo_ring[prev_slot],
                                        ref_hi, ref_lo);
                                    a0 += exp((rel_s + log_e + log(p0)) - best_rel);
                                }
                            }
                        }
                        m0_cur[dst] = a0;
                        my_sum2 += a0;
                    }
                    total = block_sum(my_sum2, reduce_buf);
                }
            }

            if (!isfinite(total)) { task_flag = 8; break; }
            if (total > 0.0) {
                const double inv_t = 1.0 / total;
                const bool use_div = !isfinite(inv_t);
                for (int c = tid; c < M; c += stride) {
                    m0_cur[c] = use_div ? (m0_cur[c] / total) : (m0_cur[c] * inv_t);
                }
                if (tid == 0) {
                    double tmp_hi, tmp_lo, s_hi, s_lo;
                    dd_add_scalar(eff_ref_hi, eff_ref_lo, lam, tmp_hi, tmp_lo);
                    dd_add_scalar(tmp_hi, tmp_lo, log(total), s_hi, s_lo);
                    sig_ring[cur_slot] = s_hi;
                    sig_lo_ring[cur_slot] = s_lo;
                    live_ring[cur_slot] = 1;
                    if (!isfinite(s_hi)) flags_out[task] = 8;
                }
                FAST_SYNC();
                if (flags_out[task]) { task_flag = flags_out[task]; break; }
                if (p < L) {
                    ngram_forward_transition(
                        M, max_depth, depth_offsets, bo_child_offsets, bo_children, bo_weight,
                        in_edge_offsets, in_src, in_prob,
                        n_in_heavy, in_heavy_dst, n_in_light, in_light_dst,
                        m0_cur, m0_ring + (I)cur_slot * M, tid, stride);
                }
            } else {
                if (tid == 0) {
                    sig_ring[cur_slot] = NEG;
                    sig_lo_ring[cur_slot] = 0.0;
                    live_ring[cur_slot] = 0;
                }
                for (int c = tid; c < M; c += stride) {
                    m0_cur[c] = 0.0;
                    m0_ring[(I)cur_slot * M + c] = 0.0;
                }
                FAST_SYNC();
            }
        }

        const int end_slot = L % ring_w;
        if (task_flag == 0 && !live_ring[end_slot]) task_flag = 1;
        if (task_flag != 0) {
            if (tid == 0) {
                atomicOr(flags_out + task, task_flag);
                log_z_out[task] = NEG;
            }
            FAST_SYNC();
            continue;
        }
        if (tid == 0) {
            log_z_out[task] = sig_ring[end_slot];
        }
        FAST_SYNC();
    }
}

// ============================================================================
// 7. Fused parallel-passage sparse-CSR order-N Viterbi decoder with backtrack.
// ============================================================================
__device__ inline void viterbi_transition_step(
    int M,
    const int* v_in_offsets,
    const int* v_in_src,
    const double* v_in_logp,
    const double* dp_row,
    double* pre_score_slot,
    int* pre_src_slot,
    int tid,
    int stride
) {
    if (tid == 0) {
        pre_score_slot[0] = NEG;
        pre_src_slot[0] = -1;
    }
    for (int dst = tid + 1; dst < M; dst += stride) {
        double best_v = NEG;
        int best_s = -1;
        for (int e = v_in_offsets[dst]; e < v_in_offsets[dst + 1]; ++e) {
            const int src = v_in_src[e];
            const double d = dp_row[src];
            if (isfinite(d)) {
                const double cand = d + v_in_logp[e];
                if (cand > best_v) {
                    best_v = cand;
                    best_s = src;
                }
            }
        }
        pre_score_slot[dst] = best_v;
        pre_src_slot[dst] = best_s;
    }
    FAST_SYNC();
}

extern "C" __global__ void fast_ngram_viterbi(
    int num_runs,
    int U,
    int M,
    int S_ext,
    int K,
    int use_smem,
    int max_L,
    const I* offsets,
    const I* lengths,
    const I* path_offsets,
    const I* windows,
    const int* v_in_offsets,
    const int* v_in_src,
    const double* v_in_logp,
    const int* state_last_unit,
    const double* log_theta_ext,
    int* work_bp_state,
    int* work_bp_width,
    double* work_global_tmp,
    double* scores_out,
    int* out_counts,
    int* out_widths,
    int* out_units
) {
    FAST_SHARED
    const int worker = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int ring_w = K + 1;
    const int src_doubles = ((ring_w * M) + 1) / 2;
    const int vit_doubles = M + ring_w * M + src_doubles;
    double* ws = use_smem ? dyn_smem : (work_global_tmp + (I)worker * vit_doubles);

    double* dp_row = ws;
    double* pre_score = dp_row + M;
    int* pre_src = reinterpret_cast<int*>(pre_score + (I)ring_w * M);

    int* bp_state_w = work_bp_state + (I)worker * (max_L + 1) * M;
    int* bp_width_w = work_bp_width + (I)worker * (max_L + 1) * M;

    for (int r = worker; r < num_runs; r += (int)gridDim.x) {
        const int L = (int)lengths[r];
        const I row_offset = offsets[r];
        const I p_off = path_offsets[r];

        if (L <= 0) {
            if (tid == 0) {
                scores_out[r] = 0.0;
                out_counts[r] = 0;
            }
            FAST_SYNC();
            continue;
        }

        for (int c = tid; c < M; c += stride) {
            dp_row[c] = (c == 0) ? 0.0 : NEG;
        }
        FAST_SYNC();
        viterbi_transition_step(
            M, v_in_offsets, v_in_src, v_in_logp, dp_row, pre_score, pre_src, tid, stride);

        for (int p = 1; p <= L; ++p) {
            const int max_w = (p < K) ? p : K;
            const I win_row = (row_offset + p) * (K + 1);
            int* bp_st_p = bp_state_w + (I)p * M;
            int* bp_wd_p = bp_width_w + (I)p * M;

            if (tid == 0) {
                dp_row[0] = NEG;
                bp_st_p[0] = -1;
                bp_wd_p[0] = 0;
            }
            for (int dst = tid + 1; dst < M; dst += stride) {
                const int u = state_last_unit[dst];
                double best_dp = NEG;
                int best_st = -1;
                int best_wd = 0;
                if (u >= 0) {
                    for (int w = 1; w <= max_w; ++w) {
                        const I cid = windows[win_row + w];
                        if (cid < 0 || cid >= S_ext) continue;
                        const int slot = (p - w) % ring_w;
                        const double ps = pre_score[(I)slot * M + dst];
                        if (!isfinite(ps)) continue;
                        const double em = log_theta_ext[cid * U + u];
                        if (!isfinite(em)) continue;
                        const double cand = ps + em;
                        if (cand > best_dp) {
                            best_dp = cand;
                            best_st = pre_src[(I)slot * M + dst];
                            best_wd = w;
                        }
                    }
                }
                dp_row[dst] = best_dp;
                bp_st_p[dst] = best_st;
                bp_wd_p[dst] = best_wd;
            }
            FAST_SYNC();
            if (p < L) {
                const int cur_slot = p % ring_w;
                viterbi_transition_step(
                    M, v_in_offsets, v_in_src, v_in_logp, dp_row,
                    pre_score + (I)cur_slot * M, pre_src + (I)cur_slot * M, tid, stride);
            }
        }

        if (tid == 0) {
            int end_state = 0;
            double best_score = dp_row[0];
            for (int c = 1; c < M; ++c) {
                if (dp_row[c] > best_score) {
                    best_score = dp_row[c];
                    end_state = c;
                }
            }
            scores_out[r] = best_score;
            if (!isfinite(best_score)) {
                out_counts[r] = -1;
            } else {
                int cnt = 0;
                int pos = L;
                int st = end_state;
                while (pos > 0 && st > 0) {
                    const int w = bp_width_w[(I)pos * M + st];
                    const int prev_st = bp_state_w[(I)pos * M + st];
                    if (w <= 0 || w > pos) break;
                    out_widths[p_off + cnt] = w;
                    out_units[p_off + cnt] = state_last_unit[st];
                    ++cnt;
                    pos -= w;
                    st = prev_st;
                }
                for (int i = 0; i < cnt / 2; ++i) {
                    const int j = cnt - 1 - i;
                    const int tw = out_widths[p_off + i];
                    out_widths[p_off + i] = out_widths[p_off + j];
                    out_widths[p_off + j] = tw;
                    const int tu = out_units[p_off + i];
                    out_units[p_off + i] = out_units[p_off + j];
                    out_units[p_off + j] = tu;
                }
                out_counts[r] = cnt;
            }
        }
        FAST_SYNC();
    }
}

// ============================================================================
// 8. Aligned compact-state Tensor-Core DP kernels (R_pad % 8 == 0, N_pad % 8 == 0).
// ============================================================================
// Exact FP64 reduction for n-gram LMs whose emitting states collapse onto N_ctx = R + 1
// contexts, delegating the (N_act, N_pad) @ (N_pad, R_pad) and adjoint transitions to
// cuBLAS FP64 Tensor Cores (DMMA.1684.F64).
extern "C" __global__ void tc_fwd_pad(
    int N_act,
    int p,
    int B,
    int U,
    int R,
    int R_pad,
    int N_pad,
    int S,
    int O,
    int K,
    int tilted,
    int null_unit,
    double base_null_prob,
    int ring_w,
    int save_all,
    int stride_pos,
    const I* run_offsets,
    const I* windows,
    const I* occurrence,
    const int* real_unit,
    const double* theta,
    const double* damp_in,
    const double* lam_arr,
    const double* null_prob_arr,
    const double* a_real_buf,
    double* merged_buf,
    double* sig_buf,
    double* sig_lo_buf,
    int* live_buf,
    int* flags_out
) {
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int r = t / B;
    const int b = t % B;
    const int N_ctx = R + 1;
    const I row_offset = run_offsets[r];
    const int max_w = (p < K) ? p : K;
    const double lam = lam_arr[b];
    const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
    const double s_real = (null_unit >= 0) ? ((1.0 - p_null) / (1.0 - base_null_prob)) : 1.0;
    const double s_null = (null_unit >= 0) ? p_null : 1.0;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;

    double* reduce_buf = dyn_smem;
    double* f_w = reduce_buf + 80;
    double* sc_w_s = reduce_buf + 104;
    double* max_e_s = reduce_buf + 128;

    const I win_row = (row_offset + p) * (K + 1);
    double my_any_uf = 0.0;
    for (int w = 1; w <= max_w; ++w) {
        const int ps = save_all ? (p - w) : ((p - w) % ring_w);
        const I si = (I)ps * stride_pos + t;
        const I code = windows[win_row + w];
        const I occ = occurrence[win_row + w];
        double my_max = 0.0;
        if (code >= 0 && occ >= 0 && live_buf[si]) {
            const double* th_row = theta_b + code * U;
            for (int u = tid; u < U; u += stride) {
                const double th_v = th_row[u];
                if (!(th_v > 0.0)) continue;
                const double sc = (u == null_unit) ? s_null : s_real;
                if (!(sc > 0.0)) continue;
                const double dp = resolve_damp(tilted, damp_b, occ * U + u);
                const double ev = th_v * (dp * sc);
                if (ev > my_max) my_max = ev;
                else if (ev == 0.0 && resolve_damp_positive(tilted, damp_b, occ * U + u)) {
                    my_any_uf = 1.0;
                }
            }
        }
        const double wm = block_max(my_max, reduce_buf);
        if (tid == 0) max_e_s[w] = wm;
    }
    const double any_uf_tot = block_sum(my_any_uf, reduce_buf);
    FAST_SYNC();

    if (tid == 0) {
        double eh[21];
        double el[21];
        double ref_hi = NEG, ref_lo = 0.0;
        double orig_ref_hi = NEG, orig_ref_lo = 0.0;
        double best_max_e = 0.0;
        for (int w = 1; w <= max_w; ++w) {
            const int ps = save_all ? (p - w) : ((p - w) % ring_w);
            const I si = (I)ps * stride_pos + t;
            const double max_e = max_e_s[w];
            if (windows[win_row + w] >= 0 && live_buf[si]) {
                const double sh = sig_buf[si], sl = sig_lo_buf[si];
                if (sh > orig_ref_hi || (sh == orig_ref_hi && sl > orig_ref_lo)) {
                    orig_ref_hi = sh;
                    orig_ref_lo = sl;
                }
            }
            if (max_e > best_max_e) best_max_e = max_e;
            if (max_e > 0.0) {
                int e_exp = 0;
                frexp(max_e, &e_exp);
                if (e_exp < -1000) e_exp = -1000;
                else if (e_exp > 1000) e_exp = 1000;
                const double de = (double)e_exp;
                const double p_hi = de * 6.93147180559945286e-01;
                const double p_lo = fma(de, 6.93147180559945286e-01, -p_hi)
                                  + de * 2.31904681384629956e-17;
                dd_add(sig_buf[si], sig_lo_buf[si], p_hi, p_lo, eh[w], el[w]);
                sc_w_s[w] = ldexp(1.0, -e_exp);
                if (eh[w] > ref_hi || (eh[w] == ref_hi && el[w] > ref_lo)) {
                    ref_hi = eh[w];
                    ref_lo = el[w];
                }
            } else {
                eh[w] = NEG;
                el[w] = 0.0;
                sc_w_s[w] = 0.0;
            }
        }
        f_w[0] = ref_hi;
        reduce_buf[65] = ref_lo;
        reduce_buf[66] = orig_ref_hi;
        reduce_buf[67] = orig_ref_lo;
        reduce_buf[68] = (any_uf_tot > 0.0 && best_max_e <= kTcUnderflowFloor) ? 1.0 : 0.0;
        for (int w = 1; w <= max_w; ++w) {
            if (sc_w_s[w] > 0.0 && isfinite(ref_hi)) {
                f_w[w] = exp(dd_diff(eh[w], el[w], ref_hi, ref_lo));
            } else {
                f_w[w] = 0.0;
                sc_w_s[w] = 0.0;
            }
        }
    }
    FAST_SYNC();

    const int cur_slot = save_all ? p : (p % ring_w);
    const I cur_si = (I)cur_slot * stride_pos + t;
    double* m_dst = merged_buf + cur_si * N_pad;
    const double ref_hi = f_w[0];
    const double ref_lo = reduce_buf[65];
    const double orig_ref_hi = reduce_buf[66];
    const double orig_ref_lo = reduce_buf[67];
    const bool force_rescue = (reduce_buf[68] != 0.0);
    if (!isfinite(ref_hi) && !force_rescue) {
        if (tid == 0) {
            sig_buf[cur_si] = NEG;
            sig_lo_buf[cur_si] = 0.0;
            live_buf[cur_si] = 0;
        }
        for (int j = tid; j < N_pad; j += stride) m_dst[j] = 0.0;
        return;
    }

    double eff_ref_hi = ref_hi;
    double eff_ref_lo = ref_lo;
    double total = 0.0;
    if (!force_rescue) {
        double my_sum = 0.0;
        for (int j = tid; j < N_pad; j += stride) {
            if (j >= N_ctx) {
                m_dst[j] = 0.0;
                continue;
            }
            double a_null = 0.0, a_real = 0.0;
            const int u_r = (j > 0) ? FAST_LDG(real_unit + (j - 1)) : -1;
            for (int w = 1; w <= max_w; ++w) {
                const double fw = f_w[w];
                if (fw == 0.0) continue;
                const I code = windows[win_row + w];
                const I occ = occurrence[win_row + w];
                if (code < 0 || occ < 0) continue;
                const double sc_w = sc_w_s[w];
                const int ps = save_all ? (p - w) : ((p - w) % ring_w);
                const I pi = (I)ps * stride_pos + t;
                if (null_unit >= 0 && s_null > 0.0) {
                    const double th_n = theta_b[code * U + null_unit];
                    if (th_n > 0.0) {
                        const double dp_n = resolve_damp(tilted, damp_b, occ * U + null_unit);
                        const double en = (th_n * (dp_n * s_null)) * sc_w;
                        if (en != 0.0) a_null += fw * (en * merged_buf[pi * N_pad + j]);
                    }
                }
                if (u_r >= 0 && s_real > 0.0) {
                    const double th_r = theta_b[code * U + u_r];
                    if (th_r > 0.0) {
                        const double dp_r = resolve_damp(tilted, damp_b, occ * U + u_r);
                        const double er = (th_r * (dp_r * s_real)) * sc_w;
                        if (er != 0.0) a_real += fw * (er * a_real_buf[pi * R_pad + (j - 1)]);
                    }
                }
            }
            const double val = a_null + a_real;
            m_dst[j] = val;
            my_sum += val;
        }
        total = block_sum(my_sum, reduce_buf);
    }

    if ((force_rescue || (total <= kUnderflowFloor && isfinite(total))) && isfinite(orig_ref_hi)) {
        double my_best = NEG;
        const I win_row = (row_offset + p) * (K + 1);
        for (int j = tid; j < N_ctx; j += stride) {
            const int u_r = (j > 0) ? FAST_LDG(real_unit + (j - 1)) : -1;
            for (int w = 1; w <= max_w; ++w) {
                const int ps = save_all ? (p - w) : ((p - w) % ring_w);
                const I pi = (I)ps * stride_pos + t;
                if (!live_buf[pi]) continue;
                const double rel_s = dd_diff(sig_buf[pi], sig_lo_buf[pi], orig_ref_hi, orig_ref_lo);
                if (null_unit >= 0) {
                    const double log_en = log_ngram_emission(
                        win_row, w, null_unit, U, tilted, null_unit, s_real, s_null,
                        windows, occurrence, theta_b, damp_b);
                    const double pm = merged_buf[pi * N_pad + j];
                    if (isfinite(log_en) && pm > 0.0) {
                        my_best = fmax(my_best, rel_s + log_en + log(pm));
                    }
                }
                if (u_r >= 0) {
                    const double log_er = log_ngram_emission(
                        win_row, w, u_r, U, tilted, null_unit, s_real, s_null,
                        windows, occurrence, theta_b, damp_b);
                    const double pa = a_real_buf[pi * R_pad + (j - 1)];
                    if (isfinite(log_er) && pa > 0.0) {
                        my_best = fmax(my_best, rel_s + log_er + log(pa));
                    }
                }
            }
        }
        const double best_rel = block_max(my_best, reduce_buf);
        if (isfinite(best_rel)) {
            dd_add_scalar(orig_ref_hi, orig_ref_lo, best_rel, eff_ref_hi, eff_ref_lo);
            double my_sum2 = 0.0;
            for (int j = tid; j < N_pad; j += stride) {
                if (j >= N_ctx) {
                    m_dst[j] = 0.0;
                    continue;
                }
                const int u_r = (j > 0) ? FAST_LDG(real_unit + (j - 1)) : -1;
                double acc = 0.0;
                for (int w = 1; w <= max_w; ++w) {
                    const int ps = save_all ? (p - w) : ((p - w) % ring_w);
                    const I pi = (I)ps * stride_pos + t;
                    if (!live_buf[pi]) continue;
                    const double rel_s = dd_diff(sig_buf[pi], sig_lo_buf[pi], orig_ref_hi, orig_ref_lo);
                    if (null_unit >= 0) {
                        const double log_en = log_ngram_emission(
                            win_row, w, null_unit, U, tilted, null_unit, s_real, s_null,
                            windows, occurrence, theta_b, damp_b);
                        const double pm = merged_buf[pi * N_pad + j];
                        if (isfinite(log_en) && pm > 0.0) {
                            acc += exp((rel_s + log_en + log(pm)) - best_rel);
                        }
                    }
                    if (u_r >= 0) {
                        const double log_er = log_ngram_emission(
                            win_row, w, u_r, U, tilted, null_unit, s_real, s_null,
                            windows, occurrence, theta_b, damp_b);
                        const double pa = a_real_buf[pi * R_pad + (j - 1)];
                        if (isfinite(log_er) && pa > 0.0) {
                            acc += exp((rel_s + log_er + log(pa)) - best_rel);
                        }
                    }
                }
                m_dst[j] = acc;
                my_sum2 += acc;
            }
            total = block_sum(my_sum2, reduce_buf);
        }
    }

    if (!isfinite(total)) {
        if (tid == 0) {
            atomicOr(flags_out + t, 8);
            sig_buf[cur_si] = NEG;
            sig_lo_buf[cur_si] = 0.0;
            live_buf[cur_si] = 0;
        }
        for (int j = tid; j < N_pad; j += stride) m_dst[j] = 0.0;
        return;
    }
    if (total > 0.0) {
        const double inv_t = 1.0 / total;
        const bool use_div = !isfinite(inv_t);
        for (int j = tid; j < N_ctx; j += stride) {
            m_dst[j] = use_div ? (m_dst[j] / total) : (m_dst[j] * inv_t);
        }
        if (tid == 0) {
            double tmp_hi, tmp_lo, s_hi, s_lo;
            dd_add_scalar(eff_ref_hi, eff_ref_lo, lam, tmp_hi, tmp_lo);
            dd_add_scalar(tmp_hi, tmp_lo, log(total), s_hi, s_lo);
            sig_buf[cur_si] = s_hi;
            sig_lo_buf[cur_si] = s_lo;
            live_buf[cur_si] = 1;
            if (!isfinite(s_hi)) atomicOr(flags_out + t, 8);
        }
    } else {
        if (tid == 0) {
            sig_buf[cur_si] = NEG;
            sig_lo_buf[cur_si] = 0.0;
            live_buf[cur_si] = 0;
        }
        for (int j = tid; j < N_pad; j += stride) m_dst[j] = 0.0;
    }
}

extern "C" __global__ void tc_bwd_pad(
    int N_act,
    int p,
    int B,
    int U,
    int R,
    int R_pad,
    int N_pad,
    int S,
    int O,
    int K,
    int tilted,
    int want_grad,
    int want_post,
    int zero_face,
    int null_unit,
    double base_null_prob,
    int ring_w,
    int save_beta_all,
    int stride_pos,
    int single_run_k1,
    const I* run_offsets,
    const I* run_lengths,
    const I* windows,
    const I* occurrence,
    const int* real_unit,
    const int* unit_real_offsets,
    const int* unit_real_states,
    const double* theta,
    const double* damp_in,
    const double* lam_arr,
    const double* null_prob_arr,
    const double* a_real_all,
    const double* merged_all,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    const double* log_z_hi_arr,
    const double* log_z_lo_arr,
    const double* beta_ring,
    const double* tau_ring,
    const double* tau_lo_ring,
    const int* bs_live_ring,
    double* b_real_out,
    double* b_null_out,
    double* ref_b_hi_out,
    double* ref_b_lo_out,
    double* counts,
    double* gradient,
    double* posterior,
    double* pieces_acc,
    double* cov_acc,
    double* g_null_acc,
    double* real_pieces_acc,
    int* flags_out
) {
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    if (flags_out[t] != 0) {
        const int tid = (int)threadIdx.x;
        const int stride = (int)blockDim.x;
        double* br = b_real_out + (I)t * R_pad;
        double* bn = b_null_out + (I)t * N_pad;
        for (int j = tid; j < R_pad; j += stride) br[j] = 0.0;
        for (int j = tid; j < N_pad; j += stride) bn[j] = 0.0;
        if (tid == 0) { ref_b_hi_out[t] = NEG; ref_b_lo_out[t] = 0.0; }
        return;
    }
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int r = t / B, b = t % B;
    const int N_ctx = R + 1;
    const int L = (int)run_lengths[r];
    const I row_offset = run_offsets[r];
    const int max_w = (L - p < K) ? (L - p) : K;
    const double lam = lam_arr[b];
    const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
    const double s_real = (null_unit >= 0) ? ((1.0 - p_null) / (1.0 - base_null_prob)) : 1.0;
    const double s_null = (null_unit >= 0) ? p_null : 1.0;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
    double* counts_b = counts + (I)b * S * U;
    double* grad_b = want_grad ? (gradient + (I)b * S * U) : nullptr;
    double* post_b = want_post ? (posterior + (I)b * O * U) : nullptr;

    // Fixed 180-double (1,440 B) SMEM layout independent of U and valid for all K <= 20.
    double* reduce_buf = dyn_smem;
    double* f_w = reduce_buf + 80;
    double* sc_w_s = reduce_buf + 104;
    double* max_e_s = reduce_buf + 128;
    double* null_dot_s = reduce_buf + 152;

    double my_any_uf = 0.0;
    for (int w = 1; w <= max_w; ++w) {
        const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
        const I asi = (I)as * stride_pos + t;
        const I win_row = (row_offset + p + w) * (K + 1);
        const I code = windows[win_row + w];
        const I occ = occurrence[win_row + w];
        double my_max = 0.0;
        if (code >= 0 && occ >= 0 && bs_live_ring[asi]) {
            const double* th_row = theta_b + code * U;
            for (int u = tid; u < U; u += stride) {
                const double th_v = th_row[u];
                if (!(th_v > 0.0)) continue;
                const double sc = (u == null_unit) ? s_null : s_real;
                if (!(sc > 0.0)) continue;
                const double dp = resolve_damp(tilted, damp_b, occ * U + u);
                const double ev = th_v * (dp * sc);
                if (ev > my_max) my_max = ev;
                else if (ev == 0.0 && resolve_damp_positive(tilted, damp_b, occ * U + u)) {
                    my_any_uf = 1.0;
                }
            }
        }
        const double wm = block_max(my_max, reduce_buf);
        if (tid == 0) {
            max_e_s[w] = wm;
            null_dot_s[w] = 0.0;
        }
    }
    const double any_uf_tot = block_sum(my_any_uf, reduce_buf);
    FAST_SYNC();

    if (tid == 0) {
        double eh[21];
        double el[21];
        double ref_hi = NEG, ref_lo = 0.0;
        double best_max_e = 0.0;
        int any_fw_uf = 0;
        for (int w = 1; w <= max_w; ++w) {
            const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
            const I asi = (I)as * stride_pos + t;
            const double max_e = max_e_s[w];
            if (max_e > best_max_e) best_max_e = max_e;
            if (max_e > 0.0) {
                int e_exp = 0;
                frexp(max_e, &e_exp);
                if (e_exp < -1000) e_exp = -1000;
                else if (e_exp > 1000) e_exp = 1000;
                const double de = (double)e_exp;
                const double p_hi = de * 6.93147180559945286e-01;
                const double p_lo = fma(de, 6.93147180559945286e-01, -p_hi)
                                  + de * 2.31904681384629956e-17;
                dd_add(tau_ring[asi], tau_lo_ring[asi], p_hi, p_lo, eh[w], el[w]);
                sc_w_s[w] = ldexp(1.0, -e_exp);
                if (eh[w] > ref_hi || (eh[w] == ref_hi && el[w] > ref_lo)) {
                    ref_hi = eh[w];
                    ref_lo = el[w];
                }
            } else {
                eh[w] = NEG;
                el[w] = 0.0;
                sc_w_s[w] = 0.0;
            }
        }
        f_w[0] = ref_hi;
        reduce_buf[65] = ref_lo;
        ref_b_hi_out[t] = ref_hi;
        ref_b_lo_out[t] = ref_lo;
        for (int w = 1; w <= max_w; ++w) {
            if (sc_w_s[w] > 0.0 && isfinite(ref_hi)) {
                const double fw = exp(dd_diff(eh[w], el[w], ref_hi, ref_lo));
                f_w[w] = fw;
                if (fw == 0.0) any_fw_uf = 1;
            } else {
                f_w[w] = 0.0;
                sc_w_s[w] = 0.0;
            }
        }
        if (any_uf_tot > 0.0 && best_max_e <= kTcUnderflowFloor) {
            atomicOr(flags_out + t, 32);
        } else if (any_fw_uf) {
            atomicOr(flags_out + t, 64);
        }
    }
    FAST_SYNC();

    const I cur_si = (I)p * stride_pos + t;
    const int is_live = live_all[cur_si];
    const int occ_pairs = max_w * U;
    unsigned int w_mask = 0u;
    if (is_live) {
        for (int w = 1; w <= max_w; ++w) {
            const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
            const I asi = (I)as * stride_pos + t;
            if (bs_live_ring[asi] && occurrence[(row_offset + p + w) * (K + 1) + w] >= 0) {
                w_mask |= (1u << (w - 1));
            }
        }
    }

    // Pass 1 (zero atomics): compute b_null, b_real, and null_dot_s[w] from beta_ring.
    double* br = b_real_out + (I)t * R_pad;
    double* bn = b_null_out + (I)t * N_pad;
    const double* ar_p = is_live ? (a_real_all + cur_si * R_pad) : nullptr;
    const double* mg_p = is_live ? (merged_all + cur_si * N_pad) : nullptr;
    const bool has_ref = isfinite(f_w[0]);

    for (int w0 = 1; w0 <= max_w; w0 += 4) {
        const int w1 = w0 + 1, w2 = w0 + 2, w3 = w0 + 3;
        const int l0 = (is_live && null_unit >= 0) ? (int)((w_mask >> (w0 - 1)) & 1u) : 0;
        const int l1 = (is_live && null_unit >= 0 && w1 <= max_w) ? (int)((w_mask >> (w1 - 1)) & 1u) : 0;
        const int l2 = (is_live && null_unit >= 0 && w2 <= max_w) ? (int)((w_mask >> (w2 - 1)) & 1u) : 0;
        const int l3 = (is_live && null_unit >= 0 && w3 <= max_w) ? (int)((w_mask >> (w3 - 1)) & 1u) : 0;
        const double fw0 = has_ref ? f_w[w0] : 0.0;
        const double fw1 = (has_ref && w1 <= max_w) ? f_w[w1] : 0.0;
        const double fw2 = (has_ref && w2 <= max_w) ? f_w[w2] : 0.0;
        const double fw3 = (has_ref && w3 <= max_w) ? f_w[w3] : 0.0;
        const double sw0 = (fw0 != 0.0) ? (fw0 * sc_w_s[w0]) : 0.0;
        const double sw1 = (fw1 != 0.0) ? (fw1 * sc_w_s[w1]) : 0.0;
        const double sw2 = (fw2 != 0.0) ? (fw2 * sc_w_s[w2]) : 0.0;
        const double sw3 = (fw3 != 0.0) ? (fw3 * sc_w_s[w3]) : 0.0;
        const bool need0 = (l0 != 0) || (sw0 != 0.0);
        const bool need1 = (l1 != 0) || (sw1 != 0.0);
        const bool need2 = (l2 != 0) || (sw2 != 0.0);
        const bool need3 = (l3 != 0) || (sw3 != 0.0);
        const I a0 = need0 ? ((I)(save_beta_all ? (p + w0) : ((p + w0) % ring_w)) * stride_pos + t) * N_pad : 0;
        const I a1 = need1 ? ((I)(save_beta_all ? (p + w1) : ((p + w1) % ring_w)) * stride_pos + t) * N_pad : 0;
        const I a2 = need2 ? ((I)(save_beta_all ? (p + w2) : ((p + w2) % ring_w)) * stride_pos + t) * N_pad : 0;
        const I a3 = need3 ? ((I)(save_beta_all ? (p + w3) : ((p + w3) % ring_w)) * stride_pos + t) * N_pad : 0;
        const I c0 = (sw0 != 0.0) ? windows[(row_offset + p + w0) * (K + 1) + w0] : -1;
        const I o0 = (sw0 != 0.0) ? occurrence[(row_offset + p + w0) * (K + 1) + w0] : -1;
        const I c1 = (sw1 != 0.0) ? windows[(row_offset + p + w1) * (K + 1) + w1] : -1;
        const I o1 = (sw1 != 0.0) ? occurrence[(row_offset + p + w1) * (K + 1) + w1] : -1;
        const I c2 = (sw2 != 0.0) ? windows[(row_offset + p + w2) * (K + 1) + w2] : -1;
        const I o2 = (sw2 != 0.0) ? occurrence[(row_offset + p + w2) * (K + 1) + w2] : -1;
        const I c3 = (sw3 != 0.0) ? windows[(row_offset + p + w3) * (K + 1) + w3] : -1;
        const I o3 = (sw3 != 0.0) ? occurrence[(row_offset + p + w3) * (K + 1) + w3] : -1;
        const double en0 = (null_unit >= 0 && c0 >= 0 && o0 >= 0 && s_null > 0.0)
            ? (sw0 * (theta_b[c0 * U + null_unit] * (resolve_damp(tilted, damp_b, o0 * U + null_unit) * s_null)))
            : 0.0;
        const double en1 = (null_unit >= 0 && c1 >= 0 && o1 >= 0 && s_null > 0.0)
            ? (sw1 * (theta_b[c1 * U + null_unit] * (resolve_damp(tilted, damp_b, o1 * U + null_unit) * s_null)))
            : 0.0;
        const double en2 = (null_unit >= 0 && c2 >= 0 && o2 >= 0 && s_null > 0.0)
            ? (sw2 * (theta_b[c2 * U + null_unit] * (resolve_damp(tilted, damp_b, o2 * U + null_unit) * s_null)))
            : 0.0;
        const double en3 = (null_unit >= 0 && c3 >= 0 && o3 >= 0 && s_null > 0.0)
            ? (sw3 * (theta_b[c3 * U + null_unit] * (resolve_damp(tilted, damp_b, o3 * U + null_unit) * s_null)))
            : 0.0;

        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        const bool first_chunk = (w0 == 1);
        for (int j = tid; j < N_ctx; j += stride) {
            const int u_r = (j > 0) ? FAST_LDG(real_unit + (j - 1)) : -1;
            const double av_mg = (is_live && null_unit >= 0) ? mg_p[j] : 0.0;
            double vn = first_chunk ? 0.0 : bn[j];
            double vr = (j > 0) ? (first_chunk ? 0.0 : br[j - 1]) : 0.0;
            if (need0) {
                const double bv = beta_ring[a0 + j];
                if (bv != 0.0) {
                    if (en0 != 0.0) vn += en0 * bv;
                    if (c0 >= 0 && o0 >= 0 && u_r >= 0 && s_real > 0.0) {
                        const double th_v = theta_b[c0 * U + u_r];
                        if (th_v > 0.0) {
                            const double er = sw0 * (th_v * (resolve_damp(tilted, damp_b, o0 * U + u_r) * s_real));
                            if (er != 0.0) vr += er * bv;
                        }
                    }
                    if (l0 && av_mg != 0.0) s0 += av_mg * bv;
                }
            }
            if (need1) {
                const double bv = beta_ring[a1 + j];
                if (bv != 0.0) {
                    if (en1 != 0.0) vn += en1 * bv;
                    if (c1 >= 0 && o1 >= 0 && u_r >= 0 && s_real > 0.0) {
                        const double th_v = theta_b[c1 * U + u_r];
                        if (th_v > 0.0) {
                            const double er = sw1 * (th_v * (resolve_damp(tilted, damp_b, o1 * U + u_r) * s_real));
                            if (er != 0.0) vr += er * bv;
                        }
                    }
                    if (l1 && av_mg != 0.0) s1 += av_mg * bv;
                }
            }
            if (need2) {
                const double bv = beta_ring[a2 + j];
                if (bv != 0.0) {
                    if (en2 != 0.0) vn += en2 * bv;
                    if (c2 >= 0 && o2 >= 0 && u_r >= 0 && s_real > 0.0) {
                        const double th_v = theta_b[c2 * U + u_r];
                        if (th_v > 0.0) {
                            const double er = sw2 * (th_v * (resolve_damp(tilted, damp_b, o2 * U + u_r) * s_real));
                            if (er != 0.0) vr += er * bv;
                        }
                    }
                    if (l2 && av_mg != 0.0) s2 += av_mg * bv;
                }
            }
            if (need3) {
                const double bv = beta_ring[a3 + j];
                if (bv != 0.0) {
                    if (en3 != 0.0) vn += en3 * bv;
                    if (c3 >= 0 && o3 >= 0 && u_r >= 0 && s_real > 0.0) {
                        const double th_v = theta_b[c3 * U + u_r];
                        if (th_v > 0.0) {
                            const double er = sw3 * (th_v * (resolve_damp(tilted, damp_b, o3 * U + u_r) * s_real));
                            if (er != 0.0) vr += er * bv;
                        }
                    }
                    if (l3 && av_mg != 0.0) s3 += av_mg * bv;
                }
            }
            bn[j] = vn;
            if (j > 0) br[j - 1] = vr;
        }
        if (null_unit >= 0 && (l0 || l1 || l2 || l3)) {
            if (w1 > max_w) {
                double t0 = block_sum(s0, reduce_buf);
                if (tid == 0 && l0) null_dot_s[w0] = t0;
            } else {
                double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
                block_sum4(s0, s1, s2, s3, t0, t1, t2, t3, reduce_buf);
                if (tid == 0) {
                    if (l0) null_dot_s[w0] = t0;
                    if (l1) null_dot_s[w1] = t1;
                    if (l2) null_dot_s[w2] = t2;
                    if (l3) null_dot_s[w3] = t3;
                }
            }
        }
    }
    for (int j = N_ctx + tid; j < N_pad; j += stride) bn[j] = 0.0;
    for (int j = R + tid; j < R_pad; j += stride) br[j] = 0.0;
    FAST_SYNC();

    // Pass 2: unit-owned deterministic register dot products (zero dot_buf, zero SMEM atomics).
    if (is_live) {
        const double sig_p_hi = sig_all[cur_si], sig_p_lo = sig_lo_all[cur_si];
        const double log_z_hi = log_z_hi_arr[t], log_z_lo = log_z_lo_arr[t];
        double my_p = 0.0, my_c = 0.0, my_gn = 0.0, my_rp = 0.0;
        for (int idx = tid; idx < occ_pairs; idx += stride) {
            const int w = idx / U + 1, u = idx % U;
            const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
            const I asi = (I)as * stride_pos + t;
            const I win_row = (row_offset + p + w) * (K + 1);
            const I occ = occurrence[win_row + w];
            if (occ < 0) continue;
            const I code = windows[win_row + w];
            const double th_val = theta_b[code * U + u];
            const bool is_face = zero_face && (
                th_val == 0.0 || (u == null_unit && p_null == 0.0)
            );
            if (!bs_live_ring[asi]) {
                if (want_post && is_face) post_b[occ * U + u] = NEG;
                continue;
            }
            double dot = 0.0;
            if (u == null_unit) {
                dot = null_dot_s[w];
            } else {
                const int s_beg = FAST_LDG(unit_real_offsets + u);
                const int s_end = FAST_LDG(unit_real_offsets + (u + 1));
                const double* beta_after = beta_ring + asi * N_pad;
                for (int s_i = s_beg; s_i < s_end; ++s_i) {
                    const int rj = FAST_LDG(unit_real_states + s_i);
                    dot += ar_p[rj] * beta_after[rj + 1];
                }
            }
            if (!(dot > 0.0)) {
                if (want_post && is_face) post_b[occ * U + u] = NEG;
                continue;
            }
            const double exp_arg = dd_marginal_exponent(
                sig_p_hi, sig_p_lo, tau_ring[asi], tau_lo_ring[asi], log_z_hi, log_z_lo, lam);
            const double dp_val = resolve_damp(tilted, damp_b, occ * U + u);
            double g_val = 0.0, post_val = 0.0;
            if (u == null_unit) {
                double g_unscaled_th = 0.0;
                if (fabs(exp_arg) < kScaleExpLimit && dp_val > 0.0) {
                    double g_unscaled = dot * (exp(exp_arg) * dp_val);
                    g_unscaled_th = g_unscaled * th_val;
                    g_val = g_unscaled * p_null;
                    post_val = g_unscaled_th * p_null;
                } else if (resolve_damp_positive(tilted, damp_b, occ * U + u)) {
                    double log_gu = log(dot) + exp_arg
                        + resolve_log_damp(tilted, damp_b, occ * U + u);
                    g_unscaled_th = (th_val > 0.0) ? exp(log_gu + log(th_val)) : 0.0;
                    g_val = (want_grad && p_null > 0.0) ? exp(log_gu + log(p_null)) : 0.0;
                    post_val = (th_val > 0.0 && p_null > 0.0)
                        ? exp(log_gu + log(th_val) + log(p_null))
                        : 0.0;
                }
                if (!isfinite(g_unscaled_th) || !isfinite(g_val) || !isfinite(post_val)) {
                    atomicOr(flags_out + t, 8);
                    continue;
                }
                my_gn += g_unscaled_th;
            } else {
                if (fabs(exp_arg) < kScaleExpLimit && dp_val > 0.0) {
                    g_val = dot * (exp(exp_arg) * dp_val * s_real);
                    post_val = g_val * th_val;
                } else if (resolve_damp_positive(tilted, damp_b, occ * U + u) && s_real > 0.0) {
                    double log_g = log(dot) + exp_arg
                        + resolve_log_damp(tilted, damp_b, occ * U + u) + log(s_real);
                    g_val = want_grad ? exp(log_g) : 0.0;
                    post_val = (th_val > 0.0) ? exp(log_g + log(th_val)) : 0.0;
                }
                if (!isfinite(g_val) || !isfinite(post_val)) {
                    atomicOr(flags_out + t, 8);
                    continue;
                }
                my_rp += post_val;
            }
            if (post_val > 0.0) {
                if (single_run_k1) counts_b[code * U + u] += post_val;
                else atomicAdd(counts_b + code * U + u, post_val);
                my_p += post_val;
                my_c += (double)w * post_val;
            }
            if (want_grad && g_val > 0.0) {
                if (single_run_k1) grad_b[code * U + u] += g_val;
                else atomicAdd(grad_b + code * U + u, g_val);
            }
            if (want_post) {
                if (is_face) {
                    const bool has_c = (u == null_unit)
                        ? ((th_val == 0.0 && p_null > 0.0) || (p_null == 0.0 && th_val > 0.0))
                        : (s_real > 0.0);
                    post_b[occ * U + u] = has_c ? (log(dot) + exp_arg) : NEG;
                } else {
                    post_b[occ * U + u] = post_val;
                }
            }
        }
        double tp = 0.0, tc = 0.0, tgn = 0.0, trp = 0.0;
        block_sum4(my_p, my_c, my_gn, my_rp, tp, tc, tgn, trp, reduce_buf);
        if (tid == 0) {
            pieces_acc[t] += tp;
            cov_acc[t] += tc;
            g_null_acc[t] += tgn;
            real_pieces_acc[t] += trp;
        }
    } else if (want_post && zero_face) {
        for (int idx = tid; idx < occ_pairs; idx += stride) {
            const int w = idx / U + 1, u = idx % U;
            const I win_row = (row_offset + p + w) * (K + 1);
            const I occ = occurrence[win_row + w];
            if (occ < 0) continue;
            const I code = windows[win_row + w];
            if (theta_b[code * U + u] == 0.0 || (u == null_unit && p_null == 0.0)) {
                post_b[occ * U + u] = NEG;
            }
        }
    }
}

extern "C" __global__ void tc_norm_pad(
    int N_act,
    int p,
    int B,
    int R,
    int N_pad,
    int ring_w,
    int save_beta_all,
    int stride_pos,
    const double* lam_arr,
    const double* beta_unnorm,
    const double* ref_b_hi_arr,
    const double* ref_b_lo_arr,
    double* beta_ring,
    double* tau_ring,
    double* tau_lo_ring,
    int* bs_live_ring,
    int* flags_out
) {
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int b = t % B;
    const int N_ctx = R + 1;
    const int cur_slot = save_beta_all ? p : (p % ring_w);
    const I cur_si = (I)cur_slot * stride_pos + t;
    double* dst = beta_ring + cur_si * N_pad;
    const double ref_hi = ref_b_hi_arr[t];
    const int raw_fl = flags_out[t];
    const int had_uf = raw_fl & 64;
    const int hard_fl = raw_fl & ~64;
    FAST_SYNC();
    if (had_uf && tid == 0) flags_out[t] = hard_fl;
    if (!isfinite(ref_hi) || hard_fl != 0) {
        for (int j = tid; j < N_pad; j += stride) dst[j] = 0.0;
        if (tid == 0) {
            if (!isfinite(ref_hi) && had_uf && hard_fl == 0) {
                atomicOr(flags_out + t, 32);
            }
            tau_ring[cur_si] = NEG;
            tau_lo_ring[cur_si] = 0.0;
            bs_live_ring[cur_si] = 0;
        }
        return;
    }
    const double* src = beta_unnorm + (I)t * N_pad;
    double my_sum = 0.0;
    for (int j = tid; j < N_ctx; j += stride) my_sum += src[j];
    const double tot = block_sum(my_sum, dyn_smem);
    if (!isfinite(tot)) {
        for (int j = tid; j < N_pad; j += stride) dst[j] = 0.0;
        if (tid == 0) {
            atomicOr(flags_out + t, 8);
            tau_ring[cur_si] = NEG;
            tau_lo_ring[cur_si] = 0.0;
            bs_live_ring[cur_si] = 0;
        }
        return;
    }
    if (tot <= kTcUnderflowFloor) {
        for (int j = tid; j < N_pad; j += stride) dst[j] = 0.0;
        if (tid == 0) {
            if (tot > 0.0 || had_uf != 0) {
                atomicOr(flags_out + t, 32);
            }
            tau_ring[cur_si] = NEG;
            tau_lo_ring[cur_si] = 0.0;
            bs_live_ring[cur_si] = 0;
        }
        return;
    }
    const double inv_t = 1.0 / tot;
    const bool use_div = !isfinite(inv_t);
    for (int j = tid; j < N_pad; j += stride) {
        dst[j] = (j < N_ctx) ? (use_div ? (src[j] / tot) : (src[j] * inv_t)) : 0.0;
    }
    if (tid == 0) {
        double tmp_hi, tmp_lo, t_hi, t_lo;
        dd_add_scalar(ref_hi, ref_b_lo_arr[t], lam_arr[b], tmp_hi, tmp_lo);
        dd_add_scalar(tmp_hi, tmp_lo, log(tot), t_hi, t_lo);
        tau_ring[cur_si] = t_hi;
        tau_lo_ring[cur_si] = t_lo;
        bs_live_ring[cur_si] = 1;
        if (!isfinite(t_hi)) atomicOr(flags_out + t, 8);
    }
}

extern "C" __global__ void tc_init_end_pad(
    int n_end,
    int eb,
    int end_p,
    int B,
    int N_ctx,
    int N_pad,
    int ring_w,
    int save_beta_all,
    int stride_pos,
    const int* end_locs,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    double* log_z_hi_arr,
    double* log_z_lo_arr,
    double* beta_ring,
    double* tau_ring,
    double* tau_lo_ring,
    int* bs_live_ring,
    int* flags_out
) {
    const int idx = (int)blockIdx.x;
    const int r_i = idx / B, b = idx % B;
    if (r_i >= n_end) return;
    const int t = end_locs[eb + r_i] * B + b;
    const int tid = (int)threadIdx.x, stride = (int)blockDim.x;
    const I ring_si = (I)(save_beta_all ? end_p : (end_p % ring_w)) * stride_pos + t;
    const I fwd_si = (I)end_p * stride_pos + t;
    double* dst = beta_ring + ring_si * N_pad;
    const int is_live = live_all[fwd_si];
    for (int j = tid; j < N_pad; j += stride) dst[j] = (is_live && j < N_ctx) ? 1.0 : 0.0;
    if (tid == 0) {
        if (!is_live) {
            if (flags_out[t] == 0) atomicOr(flags_out + t, 1);
            log_z_hi_arr[t] = NEG;
            log_z_lo_arr[t] = 0.0;
            tau_ring[ring_si] = NEG;
            tau_lo_ring[ring_si] = 0.0;
            bs_live_ring[ring_si] = 0;
        } else {
            log_z_hi_arr[t] = sig_all[fwd_si];
            log_z_lo_arr[t] = sig_lo_all[fwd_si];
            tau_ring[ring_si] = 0.0;
            tau_lo_ring[ring_si] = 0.0;
            bs_live_ring[ring_si] = 1;
        }
    }
}

extern "C" __global__ void tc_check_finish(
    int stride_pos,
    int B,
    int N_pad,
    int null_unit,
    const I* run_lengths,
    const double* null_prob_arr,
    double* log_z_hi_arr,
    const double* log_z_lo_arr,
    const double* beta_ring,
    const double* tau_ring,
    const double* tau_lo_ring,
    const int* bs_live_ring,
    double* pieces_acc,
    double* cov_acc,
    const double* g_null_acc,
    const double* real_pieces_acc,
    double* null_grad_out,
    int* flags_out
) {
    const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= stride_pos) return;
    if (flags_out[t] != 0) {
        log_z_hi_arr[t] = NEG;
        pieces_acc[t] = 0.0;
        cov_acc[t] = 0.0;
        null_grad_out[t] = 0.0;
        return;
    }
    const int r = t / B, b = t % B;
    const int L = (int)run_lengths[r];
    const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
    null_grad_out[t] = (null_unit >= 0)
        ? (g_null_acc[t] - real_pieces_acc[t] / (1.0 - p_null))
        : 0.0;
    const double b0 = beta_ring[(I)t * N_pad];
    double bz_hi = NEG, bz_lo = 0.0;
    if (bs_live_ring[t] && b0 > 0.0) {
        dd_add_scalar(tau_ring[t], tau_lo_ring[t], log(b0), bz_hi, bz_lo);
    }
    const double log_z_hi = log_z_hi_arr[t];
    const double bz_err = isfinite(bz_hi)
        ? fabs(dd_diff(bz_hi, bz_lo, log_z_hi, log_z_lo_arr[t]))
        : POS;
    if (!(bz_err <= 1e-9 * fmax(1.0, fabs(log_z_hi)))) {
        atomicOr(flags_out + t, 4);
    }
    if (!(fabs(cov_acc[t] - (double)L) <= 1e-9 * fmax(1.0, (double)L))) {
        atomicOr(flags_out + t, 16);
    }
}

extern "C" __global__ void tc_post_tile(
    int max_Lc,
    int stride_pos,
    int B,
    int U,
    int R,
    int R_pad,
    int N_pad,
    int S,
    int O,
    int K,
    int u_start,
    int u_tile,
    int tilted,
    int zero_face,
    int null_unit,
    double base_null_prob,
    const I* run_offsets,
    const I* run_lengths,
    const I* windows,
    const I* occurrence,
    const int* unit_real_offsets,
    const int* unit_real_states,
    const double* theta,
    const double* damp_in,
    const double* lam_arr,
    const double* null_prob_arr,
    const double* a_real_all,
    const double* merged_all,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    const double* log_z_hi_arr,
    const double* log_z_lo_arr,
    const double* beta_all,
    const double* tau_all,
    const double* tau_lo_all,
    const int* bs_live_all,
    double* post_tile,
    int* flags_out
) {
    FAST_SHARED
    const I tp = (I)blockIdx.x;
    const int p = (int)(tp / stride_pos);
    const int t = (int)(tp % stride_pos);
    if (p >= max_Lc) return;
    const int r = t / B, b = t % B;
    const int L = (int)run_lengths[r];
    if (p >= L || flags_out[t] != 0) return;

    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int N_ctx = R + 1;
    const I row_offset = run_offsets[r];
    const int max_w = (L - p < K) ? (L - p) : K;
    const double lam = lam_arr[b];
    const double p_null = (null_unit >= 0) ? null_prob_arr[b] : 0.0;
    const double s_real = (null_unit >= 0) ? ((1.0 - p_null) / (1.0 - base_null_prob)) : 1.0;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
    double* post_b = post_tile + (I)b * O * u_tile;

    double* reduce_buf = dyn_smem;
    double* null_dot_s = reduce_buf + 80;

    const I cur_si = (I)p * stride_pos + t;
    const int is_live = live_all[cur_si];
    const int occ_pairs = max_w * u_tile;

    if (!is_live) {
        if (zero_face) {
            for (int idx = tid; idx < occ_pairs; idx += stride) {
                const int w = idx / u_tile + 1, du = idx % u_tile;
                const int u = u_start + du;
                const I win_row = (row_offset + p + w) * (K + 1);
                const I occ = occurrence[win_row + w];
                if (occ < 0) continue;
                const I code = windows[win_row + w];
                if (theta_b[code * U + u] == 0.0 || (u == null_unit && p_null == 0.0)) {
                    post_b[occ * u_tile + du] = NEG;
                }
            }
        }
        return;
    }

    const bool tile_has_null = (null_unit >= u_start && null_unit < u_start + u_tile);
    if (tile_has_null) {
        const double* mg_p = merged_all + cur_si * N_pad;
        for (int w = 1; w <= max_w; ++w) {
            const I asi = (I)(p + w) * stride_pos + t;
            double my_s = 0.0;
            if (bs_live_all[asi] && occurrence[(row_offset + p + w) * (K + 1) + w] >= 0) {
                const double* beta_after = beta_all + asi * N_pad;
                for (int j = tid; j < N_ctx; j += stride) {
                    const double av = mg_p[j];
                    if (av != 0.0) my_s += av * beta_after[j];
                }
            }
            const double tot = block_sum(my_s, reduce_buf);
            if (tid == 0) null_dot_s[w] = tot;
        }
        FAST_SYNC();
    }

    const double* ar_p = a_real_all + cur_si * R_pad;
    const double sig_p_hi = sig_all[cur_si], sig_p_lo = sig_lo_all[cur_si];
    const double log_z_hi = log_z_hi_arr[t], log_z_lo = log_z_lo_arr[t];
    for (int idx = tid; idx < occ_pairs; idx += stride) {
        const int w = idx / u_tile + 1, du = idx % u_tile;
        const int u = u_start + du;
        const I asi = (I)(p + w) * stride_pos + t;
        const I win_row = (row_offset + p + w) * (K + 1);
        const I occ = occurrence[win_row + w];
        if (occ < 0) continue;
        const I code = windows[win_row + w];
        const double th_val = theta_b[code * U + u];
        const bool is_face = zero_face && (
            th_val == 0.0 || (u == null_unit && p_null == 0.0)
        );
        if (!bs_live_all[asi]) {
            post_b[occ * u_tile + du] = is_face ? NEG : 0.0;
            continue;
        }
        double dot = 0.0;
        if (u == null_unit) {
            dot = null_dot_s[w];
        } else {
            const int s_beg = FAST_LDG(unit_real_offsets + u);
            const int s_end = FAST_LDG(unit_real_offsets + (u + 1));
            const double* beta_after = beta_all + asi * N_pad;
            for (int s_i = s_beg; s_i < s_end; ++s_i) {
                const int rj = FAST_LDG(unit_real_states + s_i);
                dot += ar_p[rj] * beta_after[rj + 1];
            }
        }
        if (!(dot > 0.0)) {
            post_b[occ * u_tile + du] = is_face ? NEG : 0.0;
            continue;
        }
        const double exp_arg = dd_marginal_exponent(
            sig_p_hi, sig_p_lo, tau_all[asi], tau_lo_all[asi], log_z_hi, log_z_lo, lam);
        if (is_face) {
            const bool has_c = (u == null_unit)
                ? ((th_val == 0.0 && p_null > 0.0) || (p_null == 0.0 && th_val > 0.0))
                : (s_real > 0.0);
            post_b[occ * u_tile + du] = has_c ? (log(dot) + exp_arg) : NEG;
            continue;
        }
        const double dp_val = resolve_damp(tilted, damp_b, occ * U + u);
        double post_val = 0.0;
        if (u == null_unit) {
            if (fabs(exp_arg) < kScaleExpLimit && dp_val > 0.0) {
                post_val = (dot * (exp(exp_arg) * dp_val)) * th_val * p_null;
            } else if (resolve_damp_positive(tilted, damp_b, occ * U + u)
                       && th_val > 0.0 && p_null > 0.0) {
                double log_gu = log(dot) + exp_arg
                    + resolve_log_damp(tilted, damp_b, occ * U + u);
                post_val = exp(log_gu + log(th_val) + log(p_null));
            }
        } else {
            if (fabs(exp_arg) < kScaleExpLimit && dp_val > 0.0) {
                post_val = (dot * (exp(exp_arg) * dp_val * s_real)) * th_val;
            } else if (resolve_damp_positive(tilted, damp_b, occ * U + u)
                       && s_real > 0.0 && th_val > 0.0) {
                double log_g = log(dot) + exp_arg
                    + resolve_log_damp(tilted, damp_b, occ * U + u) + log(s_real);
                post_val = exp(log_g + log(th_val));
            }
        }
        if (!isfinite(post_val)) {
            atomicOr(flags_out + t, 8);
            post_b[occ * u_tile + du] = 0.0;
            continue;
        }
        post_b[occ * u_tile + du] = post_val;
    }
}

// ============================================================================
// 9. Rectangular (C, Q) Char-Trie + Wall 2 (M1-M4) Tensor-Core DP kernels.
// ============================================================================
// Exact FP64 implementation of K_e = s b(e) I + N theta_null(e) + G (I + S) R_e
// with 8-aligned static shared operators P0 (Q_pad x C_pad) and sparse T_space
// (<= order-1 nonzeros/row), fixed < 2 KiB SMEM independent of C, Q, and U,
// and two-mode arrivals (saved when Q <= 512 fits VRAM, else ring + recompute).

static constexpr double kW2TiltSubnormalLimit = 680.0;
static constexpr double kW2ProductSafeFloor = 1e-290;

__device__ inline bool w2_damp_subnormal_risk(int tilted, const double* damp_b, I idx) {
    if (tilted == 1) {
        const double tv = damp_b[idx];
        return isfinite(tv) && tv >= kW2TiltSubnormalLimit;
    }
    if (tilted == 2) {
        const double dv = damp_b[idx];
        return dv > 0.0 && dv < kW2ProductSafeFloor;
    }
    return false;
}

__device__ inline double w2_compute_f_gs_at(
    int d,
    int has_space,
    double one_minus_pm,
    const int* sp_in_off,
    const int* sp_in_src,
    const double* sp_in_val,
    const double* alpha_row,
    const double* g_b,
    const double* inv_z_b
) {
    if (!has_space || !(one_minus_pm > 0.0)) return 0.0;
    const int beg = FAST_LDG(sp_in_off + d);
    const int end = FAST_LDG(sp_in_off + (d + 1));
    double acc = 0.0;
    for (int e = beg; e < end; ++e) {
        const int src = FAST_LDG(sp_in_src + e);
        acc += (alpha_row[src] * g_b[src] * inv_z_b[src]) * sp_in_val[e];
    }
    return one_minus_pm * acc;
}

extern "C" __global__ void w2_prepare_init(
    int stride_pos,
    int B,
    int C,
    int C_pad,
    int has_space,
    const int* sp_in_off,
    const int* sp_in_src,
    const double* sp_in_val,
    const double* inv_z,
    const double* g_vec,
    const double* p_mark_arr,
    double* alpha_buf,
    double* f_lex_d_buf,
    double* sig_buf,
    double* sig_lo_buf,
    int* live_buf,
    int* flags_out
) {
    const int t = (int)blockIdx.x;
    if (t >= stride_pos) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int b = t % B;
    const double* inv_z_b = inv_z + (I)b * C_pad;
    const double* g_b = g_vec + (I)b * C_pad;
    const double one_minus_pm = has_space ? (1.0 - p_mark_arr[b]) : 0.0;
    double* al0 = alpha_buf + (I)t * C_pad;
    double* fl0 = f_lex_d_buf + (I)t * C_pad;

    for (int d = tid; d < C_pad; d += stride) {
        al0[d] = (d == 0) ? 1.0 : 0.0;
    }
    if (tid == 0) {
        sig_buf[t] = 0.0;
        sig_lo_buf[t] = 0.0;
        live_buf[t] = 1;
        flags_out[t] = 0;
    }
    FAST_SYNC();
    for (int d = tid; d < C_pad; d += stride) {
        if (d < C) {
            const double fg = al0[d] * g_b[d];
            const double fgs = w2_compute_f_gs_at(
                d, has_space, one_minus_pm, sp_in_off, sp_in_src, sp_in_val, al0, g_b, inv_z_b);
            fl0[d] = (fg + fgs) * inv_z_b[d];
        } else {
            fl0[d] = 0.0;
        }
    }
}

extern "C" __global__ void w2_fwd_pad(
    int N_act,
    int p,
    int B,
    int U,
    int U_lex,
    int C,
    int C_pad,
    int Q,
    int Q_pad,
    int S,
    int O,
    int K,
    int tilted,
    int null_unit,
    int has_space,
    int ring_w,
    int save_a_slots,
    int save_alpha_all,
    int stride_pos,
    const I* run_offsets,
    const I* run_lengths,
    const I* windows,
    const I* occurrence,
    const double* escape_probs,
    const int* slot_unit,
    const int* dst_slot_offsets,
    const int* dst_slot_indices,
    const int* sp_in_off,
    const int* sp_in_src,
    const double* sp_in_val,
    const double* theta,
    const double* damp_in,
    const double* eff_w,
    const double* inv_z,
    const double* g_vec,
    const double* n_vec,
    const double* p_mark_arr,
    const double* s_esc_arr,
    const double* lam_arr,
    const double* a_slots_buf,
    double* alpha_buf,
    double* f_lex_d_buf,
    double* sig_buf,
    double* sig_lo_buf,
    int* live_buf,
    int* flags_out
) {
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int r = t / B, b = t % B;
    const I row_offset = run_offsets[r];
    const int L = (int)run_lengths[r];
    const int max_w = (p < K) ? p : K;
    const double lam = lam_arr[b];
    const double s_esc = s_esc_arr[b];
    const double one_minus_pm = has_space ? (1.0 - p_mark_arr[b]) : 0.0;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
    const double* ew_b = eff_w + (I)b * U_lex;
    const double* inv_z_b = inv_z + (I)b * C_pad;
    const double* g_b = g_vec + (I)b * C_pad;
    const double* n_b = n_vec + (I)b * C_pad;

    double* reduce_buf = dyn_smem;
    double* f_w = reduce_buf + 80;
    double* sc_w_s = reduce_buf + 104;
    double* max_e_s = reduce_buf + 128;

    const I win_row = (row_offset + p) * (K + 1);
    double my_any_uf = 0.0;
    double my_has_pos = 0.0;
    for (int w = 1; w <= max_w; ++w) {
        const int ps_al = save_alpha_all ? (p - w) : ((p - w) % ring_w);
        const I si = (I)ps_al * stride_pos + t;
        const I code = windows[win_row + w];
        const I occ = occurrence[win_row + w];
        double my_max = 0.0;
        if (live_buf[si]) {
            if (w == 1 && s_esc > 0.0 && tid == 0) {
                const double ep = escape_probs[row_offset + (p - 1)];
                if (ep > 0.0) {
                    my_has_pos = 1.0;
                    const double ev_e = s_esc * ep;
                    if (ev_e > my_max) my_max = ev_e;
                }
            }
            if (code >= 0 && occ >= 0) {
                const double* th_row = theta_b + code * U;
                for (int u = tid; u < U_lex; u += stride) {
                    const double th_v = th_row[u];
                    const double ew = ew_b[u];
                    if (!(th_v > 0.0 && ew > 0.0)) continue;
                    const I d_idx = occ * U + u;
                    if (resolve_damp_positive(tilted, damp_b, d_idx)) my_has_pos = 1.0;
                    const double dp = resolve_damp(tilted, damp_b, d_idx);
                    const double ev = th_v * (dp * ew);
                    if (ev > my_max) my_max = ev;
                    if (w2_damp_subnormal_risk(tilted, damp_b, d_idx)) my_any_uf = 1.0;
                }
                if (null_unit >= 0 && tid == 0) {
                    const double th_n = th_row[null_unit];
                    if (th_n > 0.0) {
                        const I d_idx = occ * U + null_unit;
                        if (resolve_damp_positive(tilted, damp_b, d_idx)) my_has_pos = 1.0;
                        const double dp_n = resolve_damp(tilted, damp_b, d_idx);
                        const double ev_n = th_n * dp_n;
                        if (ev_n > my_max) my_max = ev_n;
                        if (w2_damp_subnormal_risk(tilted, damp_b, d_idx)) my_any_uf = 1.0;
                    }
                }
            }
        }
        const double wm = block_max(my_max, reduce_buf);
        if (tid == 0) max_e_s[w] = wm;
    }
    const double any_uf_tot = block_sum(my_any_uf, reduce_buf);
    const double has_pos_tot = block_sum(my_has_pos, reduce_buf);
    FAST_SYNC();

    if (tid == 0) {
        double eh[21], el[21];
        double ref_hi = NEG, ref_lo = 0.0;
        for (int w = 1; w <= max_w; ++w) {
            const int ps_al = save_alpha_all ? (p - w) : ((p - w) % ring_w);
            const I si = (I)ps_al * stride_pos + t;
            const double max_e = max_e_s[w];
            if (max_e > 0.0 && live_buf[si]) {
                int e_exp = 0;
                frexp(max_e, &e_exp);
                if (e_exp < -1000) e_exp = -1000;
                else if (e_exp > 1000) e_exp = 1000;
                const double de = (double)e_exp;
                const double p_hi = de * 6.93147180559945286e-01;
                const double p_lo = fma(de, 6.93147180559945286e-01, -p_hi)
                                  + de * 2.31904681384629956e-17;
                dd_add(sig_buf[si], sig_lo_buf[si], p_hi, p_lo, eh[w], el[w]);
                sc_w_s[w] = ldexp(1.0, -e_exp);
                if (eh[w] > ref_hi || (eh[w] == ref_hi && el[w] > ref_lo)) {
                    ref_hi = eh[w]; ref_lo = el[w];
                }
            } else {
                eh[w] = NEG; el[w] = 0.0; sc_w_s[w] = 0.0;
            }
        }
        f_w[0] = ref_hi;
        reduce_buf[65] = ref_lo;
        for (int w = 1; w <= max_w; ++w) {
            if (isfinite(eh[w]) && isfinite(ref_hi)) {
                f_w[w] = exp(dd_diff(eh[w], el[w], ref_hi, ref_lo));
            } else {
                f_w[w] = 0.0;
            }
        }
    }
    FAST_SYNC();

    const int cur_al = save_alpha_all ? p : (p % ring_w);
    const I cur_si = (I)cur_al * stride_pos + t;
    double* al_cur = alpha_buf + cur_si * C_pad;
    double* fl_cur = f_lex_d_buf + cur_si * C_pad;
    const double ref_hi = f_w[0];
    const double ref_lo = reduce_buf[65];

    if (tid == 0 && any_uf_tot > 0.0) atomicOr(flags_out + t, 32);

    if (!isfinite(ref_hi)) {
        for (int d = tid; d < C_pad; d += stride) {
            al_cur[d] = 0.0;
            fl_cur[d] = 0.0;
        }
        if (tid == 0) {
            if (has_pos_tot > 0.0) atomicOr(flags_out + t, 32);
            sig_buf[cur_si] = NEG;
            sig_lo_buf[cur_si] = 0.0;
            live_buf[cur_si] = 0;
        }
        return;
    }

    double my_sum = 0.0;
    for (int d = tid; d < C; d += stride) {
        double acc = 0.0;
        const int d_beg = FAST_LDG(dst_slot_offsets + d);
        const int d_end = FAST_LDG(dst_slot_offsets + (d + 1));
        for (int w = 1; w <= max_w; ++w) {
            const double fw = f_w[w];
            if (fw == 0.0) continue;
            const double sc_w = sc_w_s[w];
            const int ps_al = save_alpha_all ? (p - w) : ((p - w) % ring_w);
            const double* al_prev = alpha_buf + ((I)ps_al * stride_pos + t) * C_pad;
            if (w == 1 && s_esc > 0.0) {
                const double ep = escape_probs[row_offset + (p - 1)];
                const double alp = al_prev[d];
                if (ep > 0.0 && alp > 0.0) {
                    const double e_sc = (s_esc * sc_w) * ep;
                    acc += (fw * e_sc) * alp;
                }
            }
            const I code = windows[win_row + w];
            const I occ = occurrence[win_row + w];
            if (code < 0 || occ < 0) continue;
            const double* th_row = theta_b + code * U;
            if (null_unit >= 0) {
                const double th_n = th_row[null_unit];
                const double nd = n_b[d];
                const double alp = al_prev[d];
                if (th_n > 0.0 && nd > 0.0 && alp > 0.0) {
                    const I d_idx = occ * U + null_unit;
                    const double dp_n = resolve_damp(tilted, damp_b, d_idx);
                    const double en = ((th_n * sc_w) * dp_n) * nd;
                    const double term = (fw * en) * alp;
                    if (term > 0.0) acc += term;
                }
            }
            if (d_beg < d_end) {
                const int ps_as = save_a_slots ? (p - w) : ((p - w) % ring_w);
                const double* as_prev = a_slots_buf + ((I)ps_as * stride_pos + t) * Q_pad;
                double lex_d = 0.0;
                for (int idx = d_beg; idx < d_end; ++idx) {
                    const int q = FAST_LDG(dst_slot_indices + idx);
                    const int u = FAST_LDG(slot_unit + q);
                    const double th_u = th_row[u];
                    const double ew = ew_b[u];
                    const double asp = as_prev[q];
                    if (th_u > 0.0 && ew > 0.0 && asp > 0.0) {
                        const I d_idx = occ * U + u;
                        const double dp = resolve_damp(tilted, damp_b, d_idx);
                        const double scaled_e = ((th_u * sc_w) * dp) * ew;
                        lex_d += asp * scaled_e;
                    }
                }
                acc += fw * lex_d;
            }
        }
        al_cur[d] = acc;
        my_sum += acc;
    }
    for (int d = C + tid; d < C_pad; d += stride) al_cur[d] = 0.0;
    const double tot = block_sum(my_sum, reduce_buf);

    if (!isfinite(tot)) {
        for (int d = tid; d < C_pad; d += stride) { al_cur[d] = 0.0; fl_cur[d] = 0.0; }
        if (tid == 0) {
            atomicOr(flags_out + t, 8);
            sig_buf[cur_si] = NEG; sig_lo_buf[cur_si] = 0.0; live_buf[cur_si] = 0;
        }
        return;
    }
    if (tot <= kTcUnderflowFloor) {
        for (int d = tid; d < C_pad; d += stride) { al_cur[d] = 0.0; fl_cur[d] = 0.0; }
        if (tid == 0) {
            if (tot > 0.0 || any_uf_tot > 0.0 || has_pos_tot > 0.0) atomicOr(flags_out + t, 32);
            sig_buf[cur_si] = NEG; sig_lo_buf[cur_si] = 0.0; live_buf[cur_si] = 0;
        }
        return;
    }
    const double inv_t = 1.0 / tot;
    const bool use_div = !isfinite(inv_t);
    for (int d = tid; d < C; d += stride) {
        al_cur[d] = use_div ? (al_cur[d] / tot) : (al_cur[d] * inv_t);
    }
    if (tid == 0) {
        double tmp_hi, tmp_lo, s_hi, s_lo;
        dd_add_scalar(ref_hi, ref_lo, lam, tmp_hi, tmp_lo);
        dd_add_scalar(tmp_hi, tmp_lo, log(tot), s_hi, s_lo);
        sig_buf[cur_si] = s_hi;
        sig_lo_buf[cur_si] = s_lo;
        live_buf[cur_si] = 1;
        if (!isfinite(s_hi)) atomicOr(flags_out + t, 8);
    }
    FAST_SYNC();
    if (p < L) {
        for (int d = tid; d < C_pad; d += stride) {
            if (d < C) {
                const double fg = al_cur[d] * g_b[d];
                const double fgs = w2_compute_f_gs_at(
                    d, has_space, one_minus_pm, sp_in_off, sp_in_src, sp_in_val,
                    al_cur, g_b, inv_z_b);
                fl_cur[d] = (fg + fgs) * inv_z_b[d];
            } else {
                fl_cur[d] = 0.0;
            }
        }
    }
}

extern "C" __global__ void w2_init_end_pad(
    int n_end,
    int eb,
    int end_p,
    int B,
    int C,
    int C_pad,
    int ring_w,
    int save_beta_all,
    int stride_pos,
    const int* end_locs,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    double* log_z_hi_arr,
    double* log_z_lo_arr,
    double* beta_ring,
    double* tau_ring,
    double* tau_lo_ring,
    int* bs_live_ring,
    int* flags_out
) {
    const int idx = (int)blockIdx.x;
    const int r_i = idx / B, b = idx % B;
    if (r_i >= n_end) return;
    const int t = end_locs[eb + r_i] * B + b;
    const int tid = (int)threadIdx.x, stride = (int)blockDim.x;
    const I ring_si = (I)(save_beta_all ? end_p : (end_p % ring_w)) * stride_pos + t;
    const I fwd_si = (I)end_p * stride_pos + t;
    double* dst = beta_ring + ring_si * C_pad;
    const int is_live = live_all[fwd_si];
    for (int j = tid; j < C_pad; j += stride) dst[j] = (is_live && j < C) ? 1.0 : 0.0;
    if (tid == 0) {
        if (!is_live) {
            if (flags_out[t] == 0) atomicOr(flags_out + t, 1);
            log_z_hi_arr[t] = NEG; log_z_lo_arr[t] = 0.0;
            tau_ring[ring_si] = NEG; tau_lo_ring[ring_si] = 0.0; bs_live_ring[ring_si] = 0;
        } else {
            log_z_hi_arr[t] = sig_all[fwd_si]; log_z_lo_arr[t] = sig_lo_all[fwd_si];
            tau_ring[ring_si] = 0.0; tau_lo_ring[ring_si] = 0.0; bs_live_ring[ring_si] = 1;
        }
    }
}

extern "C" __global__ void w2_bwd_pad(
    int N_act,
    int p,
    int B,
    int U,
    int U_lex,
    int C,
    int C_pad,
    int Q,
    int Q_pad,
    int S,
    int O,
    int K,
    int tilted,
    int want_grad,
    int want_post,
    int zero_face,
    int null_unit,
    int space_unit,
    int ring_w,
    int save_a_slots,
    int save_beta_all,
    int stride_pos,
    const I* run_offsets,
    const I* run_lengths,
    const I* windows,
    const I* occurrence,
    const double* escape_probs,
    const int* slot_unit,
    const int* slot_dst,
    const int* unit_slot_offsets,
    const int* ctx_ends_space,
    const double* theta,
    const double* damp_in,
    const double* eff_w,
    const double* n_vec,
    const double* r0_arr,
    const double* r1_arr,
    const double* p_mark_arr,
    const double* s_esc_arr,
    const double* lam_arr,
    const double* a_slots_src,
    const double* alpha_all,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    const double* log_z_hi_arr,
    const double* log_z_lo_arr,
    const double* beta_ring,
    const double* tau_ring,
    const double* tau_lo_ring,
    const int* bs_live_ring,
    double* b_slots_out,
    double* b_null_esc_out,
    double* ref_hi_out,
    double* ref_lo_out,
    double* counts,
    double* gradient,
    double* posterior,
    double* unit_counts,
    double* d_w_pos,
    double* b_scalars,
    double* pieces_acc,
    double* cov_acc,
    int* flags_out
) {
    // b_scalars layout per start b (16 doubles):
    // [0]=marked_space, [1]=silent_space, [2]=d_p_marked, [3]=d_p_silent,
    // [4]=null_mid_cnt, [5]=null_space_cnt, [6]=lex_mid_cnt, [7]=lex_space_cnt,
    // [8]=d_r0, [9]=d_r1, [10]=escape_cnt, [11]=d_s
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int r = t / B, b = t % B;
    if (flags_out[t] != 0) {
        if (tid == 0) { ref_hi_out[t] = NEG; ref_lo_out[t] = 0.0; }
        double* bs_o = b_slots_out + (I)t * Q_pad;
        double* bn_o = b_null_esc_out + (I)t * C_pad;
        for (int q = tid; q < Q_pad; q += stride) bs_o[q] = 0.0;
        for (int h = tid; h < C_pad; h += stride) bn_o[h] = 0.0;
        return;
    }

    const I row_offset = run_offsets[r];
    const int L = (int)run_lengths[r];
    const int max_w = (L - p < K) ? (L - p) : K;
    const double lam = lam_arr[b];
    const double r0 = r0_arr[b], r1 = r1_arr[b];
    const double pm = p_mark_arr[b], s_esc = s_esc_arr[b];
    const double keep_s = 1.0 - s_esc;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
    const double* ew_b = eff_w + (I)b * U_lex;
    const double* n_b = n_vec + (I)b * C_pad;
    double* counts_b = counts + (I)b * S * U;
    double* grad_b = want_grad ? (gradient + (I)b * S * U) : nullptr;
    double* post_b = want_post ? (posterior + (I)b * O * U) : nullptr;
    double* uc_b = unit_counts + (I)b * U_lex;
    double* dw_b = d_w_pos + (I)b * U_lex;
    double* sc_b = b_scalars + (I)b * 16;

    double* reduce_buf = dyn_smem;
    double* f_w = reduce_buf + 80;
    double* sc_w_s = reduce_buf + 104;
    double* max_e_s = reduce_buf + 128;
    double* null_dot0 = reduce_buf + 152;
    double* null_dot1 = reduce_buf + 176;
    double* esc_dot = reduce_buf + 200;

    double my_any_uf = 0.0;
    for (int w = 1; w <= max_w; ++w) {
        const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
        const I asi = (I)as * stride_pos + t;
        const I win_row = (row_offset + p + w) * (K + 1);
        const I code = windows[win_row + w];
        const I occ = occurrence[win_row + w];
        double my_max = 0.0;
        if (bs_live_ring[asi]) {
            if (w == 1 && s_esc > 0.0 && tid == 0) {
                const double ep = escape_probs[row_offset + p];
                if (ep > 0.0) {
                    const double ev_e = s_esc * ep;
                    if (ev_e > my_max) my_max = ev_e;
                }
            }
            if (code >= 0 && occ >= 0) {
                const double* th_row = theta_b + code * U;
                for (int u = tid; u < U_lex; u += stride) {
                    const double th_v = th_row[u];
                    const double ew = ew_b[u];
                    if (!(th_v > 0.0 && ew > 0.0)) continue;
                    const I d_idx = occ * U + u;
                    const double dp = resolve_damp(tilted, damp_b, d_idx);
                    const double ev = th_v * (dp * ew);
                    if (ev > my_max) my_max = ev;
                    if (w2_damp_subnormal_risk(tilted, damp_b, d_idx)) my_any_uf = 1.0;
                }
                if (null_unit >= 0 && tid == 0) {
                    const double th_n = th_row[null_unit];
                    if (th_n > 0.0) {
                        const I d_idx = occ * U + null_unit;
                        const double dp_n = resolve_damp(tilted, damp_b, d_idx);
                        const double ev_n = th_n * dp_n;
                        if (ev_n > my_max) my_max = ev_n;
                        if (w2_damp_subnormal_risk(tilted, damp_b, d_idx)) my_any_uf = 1.0;
                    }
                }
            }
        }
        const double wm = block_max(my_max, reduce_buf);
        if (tid == 0) max_e_s[w] = wm;
    }
    const double any_uf_tot = block_sum(my_any_uf, reduce_buf);
    FAST_SYNC();

    if (tid == 0) {
        double eh[21], el[21];
        double ref_hi = NEG, ref_lo = 0.0;
        for (int w = 1; w <= max_w; ++w) {
            const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
            const I asi = (I)as * stride_pos + t;
            const double max_e = max_e_s[w];
            if (max_e > 0.0 && bs_live_ring[asi]) {
                int e_exp = 0;
                frexp(max_e, &e_exp);
                if (e_exp < -1000) e_exp = -1000;
                else if (e_exp > 1000) e_exp = 1000;
                const double de = (double)e_exp;
                const double p_hi = de * 6.93147180559945286e-01;
                const double p_lo = fma(de, 6.93147180559945286e-01, -p_hi)
                                  + de * 2.31904681384629956e-17;
                dd_add(tau_ring[asi], tau_lo_ring[asi], p_hi, p_lo, eh[w], el[w]);
                sc_w_s[w] = ldexp(1.0, -e_exp);
                if (eh[w] > ref_hi || (eh[w] == ref_hi && el[w] > ref_lo)) {
                    ref_hi = eh[w]; ref_lo = el[w];
                }
            } else {
                eh[w] = NEG; el[w] = 0.0; sc_w_s[w] = 0.0;
            }
        }
        f_w[0] = ref_hi;
        ref_hi_out[t] = ref_hi;
        ref_lo_out[t] = ref_lo;
        if (any_uf_tot > 0.0) atomicOr(flags_out + t, 32);
        for (int w = 1; w <= max_w; ++w) {
            if (isfinite(eh[w]) && isfinite(ref_hi)) {
                f_w[w] = exp(dd_diff(eh[w], el[w], ref_hi, ref_lo));
            } else {
                f_w[w] = 0.0;
            }
            null_dot0[w] = 0.0;
            null_dot1[w] = 0.0;
            esc_dot[w] = 0.0;
        }
    }
    FAST_SYNC();

    const I cur_si = (I)p * stride_pos + t;
    const int is_live = live_all[cur_si];
    const double* al_p = alpha_all + cur_si * C_pad;
    const double* a_slot_p = save_a_slots
        ? (a_slots_src + cur_si * Q_pad)
        : (a_slots_src + (I)t * Q_pad);
    double* bs_o = b_slots_out + (I)t * Q_pad;
    double* bn_o = b_null_esc_out + (I)t * C_pad;
    const bool has_ref = isfinite(f_w[0]);

    // Pass 1A: b_slots[t, q] (zero atomics).
    for (int q = tid; q < Q; q += stride) {
        double acc = 0.0;
        if (has_ref) {
            const int u = FAST_LDG(slot_unit + q);
            const int dst_c = FAST_LDG(slot_dst + q);
            const double ew = ew_b[u];
            if (ew > 0.0) {
                for (int w = 1; w <= max_w; ++w) {
                    const double fw = f_w[w];
                    if (fw == 0.0) continue;
                    const I win_row = (row_offset + p + w) * (K + 1);
                    const I code = windows[win_row + w];
                    const I occ = occurrence[win_row + w];
                    if (code < 0 || occ < 0) continue;
                    const double th_u = theta_b[code * U + u];
                    if (!(th_u > 0.0)) continue;
                    const double dp = resolve_damp(tilted, damp_b, occ * U + u);
                    const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
                    const double bv = beta_ring[((I)as * stride_pos + t) * C_pad + dst_c];
                    acc += (fw * sc_w_s[w]) * (ew * th_u * dp) * bv;
                }
            }
        }
        bs_o[q] = acc;
    }
    for (int q = Q + tid; q < Q_pad; q += stride) bs_o[q] = 0.0;

    // Pass 1B: b_null_esc[t, h] + exact dot0/dot1/esc_dot per width.
    for (int h = tid; h < C_pad; h += stride) bn_o[h] = 0.0;
    for (int w = 1; w <= max_w; ++w) {
        const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
        const I asi = (I)as * stride_pos + t;
        const int b_ok = bs_live_ring[asi];
        const double sw = has_ref ? (f_w[w] * sc_w_s[w]) : 0.0;
        const I win_row = (row_offset + p + w) * (K + 1);
        const I code = windows[win_row + w];
        const I occ = occurrence[win_row + w];
        const double esc_w = (w == 1 && s_esc > 0.0) ? (sw * s_esc * escape_probs[row_offset + p]) : 0.0;
        const double null_w = (null_unit >= 0 && code >= 0 && occ >= 0 && sw != 0.0)
            ? (sw * theta_b[code * U + null_unit] * resolve_damp(tilted, damp_b, occ * U + null_unit))
            : 0.0;
        double my_d0 = 0.0, my_d1 = 0.0;
        if (b_ok) {
            const double* beta_nxt = beta_ring + asi * C_pad;
            for (int h = tid; h < C; h += stride) {
                const double bv = beta_nxt[h];
                if (bv == 0.0) continue;
                if (esc_w != 0.0 || null_w != 0.0) {
                    bn_o[h] += (esc_w + null_w * n_b[h]) * bv;
                }
                if (is_live) {
                    const double ab = al_p[h] * bv;
                    if (ctx_ends_space[h]) my_d1 += ab;
                    else my_d0 += ab;
                }
            }
        }
        if (is_live && b_ok) {
            const double tot0 = block_sum(my_d0, reduce_buf);
            const double tot1 = block_sum(my_d1, reduce_buf);
            if (tid == 0) {
                null_dot0[w] = tot0;
                null_dot1[w] = tot1;
                if (w == 1) esc_dot[w] = tot0 + tot1;
            }
        }
    }
    FAST_SYNC();

    // Pass 2: unit-owned lexical + null + escape counts, gradients, and derivatives.
    if (is_live) {
        const double sig_p_hi = sig_all[cur_si], sig_p_lo = sig_lo_all[cur_si];
        const double log_z_hi = log_z_hi_arr[t], log_z_lo = log_z_lo_arr[t];
        double my_p = 0.0, my_c = 0.0, my_msp = 0.0, my_dpm = 0.0;
        const int lex_pairs = max_w * U_lex;
        for (int idx = tid; idx < lex_pairs; idx += stride) {
            const int w = idx / U_lex + 1, u = idx % U_lex;
            const I win_row = (row_offset + p + w) * (K + 1);
            const I code = windows[win_row + w];
            const I occ = occurrence[win_row + w];
            if (code < 0 || occ < 0) continue;
            const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
            const I asi = (I)as * stride_pos + t;
            const double th_u = theta_b[code * U + u];
            const double ew = ew_b[u];
            const bool is_face = zero_face && (
                th_u == 0.0 || (u == space_unit && pm == 0.0) || ew == 0.0
            );
            if (!bs_live_ring[asi]) {
                if (want_post && is_face) post_b[occ * U + u] = NEG;
                continue;
            }
            const int q_beg = FAST_LDG(unit_slot_offsets + u);
            const int q_end = FAST_LDG(unit_slot_offsets + (u + 1));
            const double* beta_nxt = beta_ring + asi * C_pad;
            double u_dot = 0.0;
            for (int q = q_beg; q < q_end; ++q) {
                u_dot += a_slot_p[q] * beta_nxt[FAST_LDG(slot_dst + q)];
            }
            if (!(u_dot > 0.0)) {
                if (want_post && is_face) post_b[occ * U + u] = NEG;
                continue;
            }
            const double exp_arg = dd_marginal_exponent(
                sig_p_hi, sig_p_lo, tau_ring[asi], tau_lo_ring[asi], log_z_hi, log_z_lo, lam);
            const double dp = resolve_damp(tilted, damp_b, occ * U + u);
            double mult_dot = 0.0;
            if (fabs(exp_arg) < kScaleExpLimit) {
                mult_dot = exp(exp_arg) * u_dot;
            } else {
                mult_dot = exp(log(u_dot) + exp_arg);
            }
            const double g_raw = mult_dot * dp;
            const double g_val = g_raw * ew;
            const double q_val = g_val * th_u;
            const double dw_val = g_raw * th_u;
            if (!isfinite(g_val) || !isfinite(q_val) || !isfinite(dw_val)) {
                atomicOr(flags_out + t, 8);
                continue;
            }
            if (q_val > 0.0) {
                atomicAdd(counts_b + code * U + u, q_val);
                atomicAdd(uc_b + u, q_val);
                my_p += q_val;
                my_c += (double)w * q_val;
            }
            if (want_grad && g_val > 0.0) atomicAdd(grad_b + code * U + u, g_val);
            if (dw_val > 0.0) atomicAdd(dw_b + u, dw_val);
            if (u == space_unit) {
                my_msp += q_val;
                my_dpm += dw_val;
            }
            if (want_post) {
                if (is_face) {
                    const bool has_c = (ew > 0.0 && th_u == 0.0) || (ew == 0.0 && th_u > 0.0);
                    post_b[occ * U + u] = has_c ? (log(u_dot) + exp_arg) : NEG;
                } else {
                    post_b[occ * U + u] = q_val;
                }
            }
        }
        double tp = 0.0, tc = 0.0, tmsp = 0.0, tdpm = 0.0;
        block_sum4(my_p, my_c, my_msp, my_dpm, tp, tc, tmsp, tdpm, reduce_buf);
        if (tid == 0) {
            double add_p = tp, add_c = tc;
            double add_nm = 0.0, add_ns = 0.0, add_dr0 = 0.0, add_dr1 = 0.0;
            double add_esc = 0.0, add_ds = 0.0;
            for (int w = 1; w <= max_w; ++w) {
                const int as = save_beta_all ? (p + w) : ((p + w) % ring_w);
                const I asi = (I)as * stride_pos + t;
                const I win_row = (row_offset + p + w) * (K + 1);
                const I code = windows[win_row + w];
                const I occ = occurrence[win_row + w];
                if (!bs_live_ring[asi]) {
                    if (want_post && zero_face && code >= 0 && occ >= 0 && null_unit >= 0) {
                        const double th_n = theta_b[code * U + null_unit];
                        if (th_n == 0.0 || (r0 == 0.0 && r1 == 0.0)) {
                            post_b[occ * U + null_unit] = NEG;
                        }
                    }
                    continue;
                }
                const double exp_arg = dd_marginal_exponent(
                    sig_p_hi, sig_p_lo, tau_ring[asi], tau_lo_ring[asi], log_z_hi, log_z_lo, lam);
                const double mult = (fabs(exp_arg) < kScaleExpLimit) ? exp(exp_arg) : 0.0;
                if (w == 1 && esc_dot[w] > 0.0) {
                    const double b_ep = escape_probs[row_offset + p];
                    const double d_e = (mult > 0.0) ? (mult * esc_dot[w]) : exp(log(esc_dot[w]) + exp_arg);
                    const double q_e = d_e * (s_esc * b_ep);
                    add_esc += q_e;
                    add_ds += d_e * b_ep;
                    add_p += q_e;
                    add_c += q_e;
                }
                if (code >= 0 && occ >= 0 && null_unit >= 0) {
                    const double th_n = theta_b[code * U + null_unit];
                    const double dp_n = resolve_damp(tilted, damp_b, occ * U + null_unit);
                    const double d0 = null_dot0[w], d1 = null_dot1[w];
                    const double dot_w = keep_s * (r0 * d0 + r1 * d1);
                    const double m0 = (d0 > 0.0) ? ((mult > 0.0) ? mult * d0 : exp(log(d0) + exp_arg)) : 0.0;
                    const double m1 = (d1 > 0.0) ? ((mult > 0.0) ? mult * d1 : exp(log(d1) + exp_arg)) : 0.0;
                    const double g_n = keep_s * dp_n * (r0 * m0 + r1 * m1);
                    const double q_n = g_n * th_n;
                    if (!isfinite(g_n) || !isfinite(q_n)) {
                        atomicOr(flags_out + t, 8);
                        continue;
                    }
                    if (q_n > 0.0) {
                        atomicAdd(counts_b + code * U + null_unit, q_n);
                        add_p += q_n;
                        add_c += (double)w * q_n;
                    }
                    if (want_grad && g_n > 0.0) atomicAdd(grad_b + code * U + null_unit, g_n);
                    add_nm += th_n * dp_n * keep_s * r0 * m0;
                    add_ns += th_n * dp_n * keep_s * r1 * m1;
                    add_dr0 += th_n * dp_n * keep_s * m0;
                    add_dr1 += th_n * dp_n * keep_s * m1;
                    add_ds -= th_n * dp_n * (r0 * m0 + r1 * m1);
                    if (want_post) {
                        const bool is_nf = zero_face && (th_n == 0.0 || (r0 == 0.0 && r1 == 0.0));
                        if (is_nf) {
                            const bool has_c = (th_n == 0.0 && dot_w > 0.0)
                                || (th_n > 0.0 && (d0 + d1) > 0.0 && s_esc < 1.0);
                            const double base_d = (dot_w > 0.0) ? dot_w : (d0 + d1);
                            post_b[occ * U + null_unit] = has_c ? (log(base_d) + exp_arg) : NEG;
                        } else {
                            post_b[occ * U + null_unit] = q_n;
                        }
                    }
                }
            }
            pieces_acc[t] += add_p;
            cov_acc[t] += add_c;
            if (tmsp != 0.0) atomicAdd(sc_b + 0, tmsp);
            if (tdpm != 0.0) atomicAdd(sc_b + 2, tdpm);
            if (add_nm != 0.0) atomicAdd(sc_b + 4, add_nm);
            if (add_ns != 0.0) atomicAdd(sc_b + 5, add_ns);
            if (add_dr0 != 0.0) atomicAdd(sc_b + 8, add_dr0);
            if (add_dr1 != 0.0) atomicAdd(sc_b + 9, add_dr1);
            if (add_esc != 0.0) atomicAdd(sc_b + 10, add_esc);
            if (add_ds != 0.0) atomicAdd(sc_b + 11, add_ds);
        }
    } else if (want_post && zero_face) {
        const int all_pairs = max_w * U;
        for (int idx = tid; idx < all_pairs; idx += stride) {
            const int w = idx / U + 1, u = idx % U;
            const I win_row = (row_offset + p + w) * (K + 1);
            const I code = windows[win_row + w];
            const I occ = occurrence[win_row + w];
            if (code < 0 || occ < 0) continue;
            const double th_u = theta_b[code * U + u];
            const bool is_f = (th_u == 0.0)
                || (u == space_unit && pm == 0.0)
                || (u == null_unit && r0 == 0.0 && r1 == 0.0)
                || (u < U_lex && ew_b[u] == 0.0);
            if (is_f) post_b[occ * U + u] = NEG;
        }
    }
}

extern "C" __global__ void w2_norm_pad(
    int N_act,
    int p,
    int B,
    int C,
    int C_pad,
    int has_space,
    int ring_w,
    int save_beta_all,
    int stride_pos,
    const int* ctx_ends_space,
    const int* sp_out_off,
    const int* sp_out_col,
    const double* sp_out_val,
    const int* sp_in_off,
    const int* sp_in_src,
    const double* sp_in_val,
    const double* inv_z,
    const double* g_vec,
    const double* r0_arr,
    const double* r1_arr,
    const double* p_mark_arr,
    const double* s_esc_arr,
    const double* lam_arr,
    const double* alpha_all,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    const double* log_z_hi_arr,
    const double* log_z_lo_arr,
    double* b_raw,
    const double* b_null_esc,
    const double* ref_b_hi_arr,
    const double* ref_b_lo_arr,
    double* beta_ring,
    double* tau_ring,
    double* tau_lo_ring,
    int* bs_live_ring,
    double* lex_dep,
    double* b_scalars,
    int* flags_out
) {
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int b = t % B;
    const int cur_slot = save_beta_all ? p : (p % ring_w);
    const I cur_si = (I)cur_slot * stride_pos + t;
    const I fwd_si = (I)p * stride_pos + t;
    double* dst = beta_ring + cur_si * C_pad;
    const double ref_hi = ref_b_hi_arr[t];
    const int raw_fl = flags_out[t];
    const int had_uf = raw_fl & 64;
    const int hard_fl = raw_fl & ~64;
    FAST_SYNC();
    if (had_uf && tid == 0) flags_out[t] = hard_fl;
    if (!isfinite(ref_hi) || hard_fl != 0) {
        for (int j = tid; j < C_pad; j += stride) dst[j] = 0.0;
        if (tid == 0) {
            if (!isfinite(ref_hi) && had_uf && hard_fl == 0) atomicOr(flags_out + t, 32);
            tau_ring[cur_si] = NEG; tau_lo_ring[cur_si] = 0.0; bs_live_ring[cur_si] = 0;
        }
        return;
    }

    const double* inv_z_b = inv_z + (I)b * C_pad;
    const double* g_b = g_vec + (I)b * C_pad;
    const double r0 = r0_arr[b], r1 = r1_arr[b];
    const double pm = has_space ? p_mark_arr[b] : 0.0;
    const double one_minus_pm = has_space ? (1.0 - pm) : 0.0;
    const double keep_s = 1.0 - s_esc_arr[b];
    const double lam = lam_arr[b];
    double* br_row = b_raw + (I)t * C_pad;
    const double* bn_row = b_null_esc + (I)t * C_pad;

    // Step 1: convert b_raw[h] -> b_r[h] = b_raw[h] * inv_z[b, h] in place.
    for (int h = tid; h < C; h += stride) br_row[h] *= inv_z_b[h];
    FAST_SYNC();

    const int is_live = live_all[fwd_si];
    const double* al_p = alpha_all + fwd_si * C_pad;
    double scale_b = 0.0;
    if (is_live) {
        const double exp_b = dd_marginal_exponent(
            sig_all[fwd_si], sig_lo_all[fwd_si], ref_hi, ref_b_lo_arr[t],
            log_z_hi_arr[t], log_z_lo_arr[t], lam);
        if (!isfinite(exp_b) || exp_b >= kScaleExpLimit) {
            if (tid == 0) atomicOr(flags_out + t, 8);
            scale_b = 0.0;
        } else if (exp_b <= -kScaleExpLimit) {
            scale_b = 0.0;
        } else {
            scale_b = exp(exp_b);
        }
    }

    double* dep_b = lex_dep + (I)b * C_pad;
    double* sc_b = b_scalars + (I)b * 16;
    double my_sum = 0.0;
    double my_sil = 0.0, my_dps = 0.0, my_rmid = 0.0, my_rsp = 0.0;

    for (int h = tid; h < C; h += stride) {
        const double br = br_row[h];
        double b_s_d = 0.0;
        if (has_space) {
            const int o_beg = FAST_LDG(sp_out_off + h);
            const int o_end = FAST_LDG(sp_out_off + (h + 1));
            double t_sp_br = 0.0;
            for (int e = o_beg; e < o_end; ++e) {
                t_sp_br += sp_out_val[e] * br_row[FAST_LDG(sp_out_col + e)];
            }
            b_s_d = inv_z_b[h] * t_sp_br;
        }
        const double b_lex_tot = br + one_minus_pm * b_s_d;
        if (is_live && scale_b > 0.0) {
            const double fg = al_p[h] * g_b[h];
            const double fgs = w2_compute_f_gs_at(
                h, has_space, one_minus_pm, sp_in_off, sp_in_src, sp_in_val,
                al_p, g_b, inv_z_b);
            const double d_lex = scale_b * fg * br;
            const double s_from = scale_b * fg * one_minus_pm * b_s_d;
            const double a_sil = scale_b * fgs * br;
            const double tot_dep = d_lex + s_from + a_sil;
            if (tot_dep != 0.0) atomicAdd(dep_b + h, tot_dep);
            if (has_space) {
                my_sil += s_from;
                my_dps -= scale_b * fg * b_s_d;
            }
            const double raw_h = scale_b * al_p[h] * b_lex_tot;
            if (ctx_ends_space[h]) my_rsp += raw_h;
            else my_rmid += raw_h;
        }
        const double bu = g_b[h] * b_lex_tot + bn_row[h];
        dst[h] = bu;
        my_sum += bu;
    }
    for (int h = C + tid; h < C_pad; h += stride) dst[h] = 0.0;

    if (is_live) {
        double t_sil = 0.0, t_dps = 0.0, t_rmid = 0.0, t_rsp = 0.0;
        block_sum4(my_sil, my_dps, my_rmid, my_rsp, t_sil, t_dps, t_rmid, t_rsp, dyn_smem);
        if (tid == 0) {
            if (t_sil != 0.0) atomicAdd(sc_b + 1, t_sil);
            if (t_dps != 0.0) atomicAdd(sc_b + 3, t_dps);
            if (t_rmid != 0.0) {
                atomicAdd(sc_b + 6, keep_s * (1.0 - r0) * t_rmid);
                atomicAdd(sc_b + 8, -keep_s * t_rmid);
            }
            if (t_rsp != 0.0) {
                atomicAdd(sc_b + 7, keep_s * (1.0 - r1) * t_rsp);
                atomicAdd(sc_b + 9, -keep_s * t_rsp);
            }
            const double ds_lex = -((1.0 - r0) * t_rmid + (1.0 - r1) * t_rsp);
            if (ds_lex != 0.0) atomicAdd(sc_b + 11, ds_lex);
        }
    }
    const double tot = block_sum(my_sum, dyn_smem);
    if (!isfinite(tot)) {
        for (int j = tid; j < C_pad; j += stride) dst[j] = 0.0;
        if (tid == 0) {
            atomicOr(flags_out + t, 8);
            tau_ring[cur_si] = NEG; tau_lo_ring[cur_si] = 0.0; bs_live_ring[cur_si] = 0;
        }
        return;
    }
    if (tot <= kTcUnderflowFloor) {
        for (int j = tid; j < C_pad; j += stride) dst[j] = 0.0;
        if (tid == 0) {
            if (tot > 0.0 || had_uf != 0) atomicOr(flags_out + t, 32);
            tau_ring[cur_si] = NEG; tau_lo_ring[cur_si] = 0.0; bs_live_ring[cur_si] = 0;
        }
        return;
    }
    const double inv_t = 1.0 / tot;
    const bool use_div = !isfinite(inv_t);
    for (int j = tid; j < C; j += stride) {
        dst[j] = use_div ? (dst[j] / tot) : (dst[j] * inv_t);
    }
    if (tid == 0) {
        double tmp_hi, tmp_lo, t_hi, t_lo;
        dd_add_scalar(ref_hi, ref_b_lo_arr[t], lam, tmp_hi, tmp_lo);
        dd_add_scalar(tmp_hi, tmp_lo, log(tot), t_hi, t_lo);
        tau_ring[cur_si] = t_hi; tau_lo_ring[cur_si] = t_lo; bs_live_ring[cur_si] = 1;
        if (!isfinite(t_hi)) atomicOr(flags_out + t, 8);
    }
}

extern "C" __global__ void w2_post_tile(
    int p_start,
    int p_count,
    int stride_pos,
    int B,
    int U,
    int U_lex,
    int C,
    int C_pad,
    int Q_pad,
    int S,
    int O,
    int K,
    int u_start,
    int u_tile,
    int tilted,
    int zero_face,
    int null_unit,
    int space_unit,
    int a_slots_local,
    const I* run_offsets,
    const I* run_lengths,
    const I* windows,
    const I* occurrence,
    const int* slot_dst,
    const int* unit_slot_offsets,
    const int* ctx_ends_space,
    const double* theta,
    const double* damp_in,
    const double* eff_w,
    const double* r0_arr,
    const double* r1_arr,
    const double* p_mark_arr,
    const double* s_esc_arr,
    const double* lam_arr,
    const double* a_slots_buf,
    const double* alpha_all,
    const double* sig_all,
    const double* sig_lo_all,
    const int* live_all,
    const double* log_z_hi_arr,
    const double* log_z_lo_arr,
    const double* beta_all,
    const double* tau_all,
    const double* tau_lo_all,
    const int* bs_live_all,
    double* post_tile,
    const int* flags_in,
    int* tile_flags_out
) {
    FAST_SHARED
    const I tp = (I)blockIdx.x;
    const int dp_i = (int)(tp / stride_pos);
    const int t = (int)(tp % stride_pos);
    if (dp_i >= p_count) return;
    const int p = p_start + dp_i;
    const int r = t / B, b = t % B;
    const int L = (int)run_lengths[r];
    if (p >= L || flags_in[t] != 0) return;

    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const I row_offset = run_offsets[r];
    const int max_w = (L - p < K) ? (L - p) : K;
    const double lam = lam_arr[b];
    const double r0 = r0_arr[b], r1 = r1_arr[b], pm = p_mark_arr[b], s_esc = s_esc_arr[b];
    const double keep_s = 1.0 - s_esc;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
    const double* ew_b = eff_w + (I)b * U_lex;
    double* post_b = post_tile + (I)b * O * u_tile;

    double* reduce_buf = dyn_smem;
    double* null_dot0 = reduce_buf + 80;
    double* null_dot1 = reduce_buf + 104;

    const I cur_si = (I)p * stride_pos + t;
    const int is_live = live_all[cur_si];
    const int occ_pairs = max_w * u_tile;

    if (!is_live) {
        if (zero_face) {
            for (int idx = tid; idx < occ_pairs; idx += stride) {
                const int w = idx / u_tile + 1, du = idx % u_tile;
                const int u = u_start + du;
                const I win_row = (row_offset + p + w) * (K + 1);
                const I occ = occurrence[win_row + w];
                if (occ < 0) continue;
                const I code = windows[win_row + w];
                const double th_u = theta_b[code * U + u];
                const bool is_f = (th_u == 0.0)
                    || (u == space_unit && pm == 0.0)
                    || (u == null_unit && r0 == 0.0 && r1 == 0.0)
                    || (u < U_lex && ew_b[u] == 0.0);
                if (is_f) post_b[occ * u_tile + du] = NEG;
            }
        }
        return;
    }

    const bool tile_has_null = (null_unit >= u_start && null_unit < u_start + u_tile);
    if (tile_has_null) {
        const double* al_p = alpha_all + cur_si * C_pad;
        for (int w = 1; w <= max_w; ++w) {
            const I asi = (I)(p + w) * stride_pos + t;
            double d0 = 0.0, d1 = 0.0;
            if (bs_live_all[asi] && occurrence[(row_offset + p + w) * (K + 1) + w] >= 0) {
                const double* beta_nxt = beta_all + asi * C_pad;
                for (int h = tid; h < C; h += stride) {
                    const double ab = al_p[h] * beta_nxt[h];
                    if (ctx_ends_space[h]) d1 += ab;
                    else d0 += ab;
                }
            }
            const double t0 = block_sum(d0, reduce_buf);
            const double t1 = block_sum(d1, reduce_buf);
            if (tid == 0) { null_dot0[w] = t0; null_dot1[w] = t1; }
        }
        FAST_SYNC();
    }

    const double* a_slot_p = a_slots_buf + (I)(a_slots_local ? dp_i : p) * stride_pos * Q_pad + (I)t * Q_pad;
    const double sig_p_hi = sig_all[cur_si], sig_p_lo = sig_lo_all[cur_si];
    const double log_z_hi = log_z_hi_arr[t], log_z_lo = log_z_lo_arr[t];

    for (int idx = tid; idx < occ_pairs; idx += stride) {
        const int w = idx / u_tile + 1, du = idx % u_tile;
        const int u = u_start + du;
        const I win_row = (row_offset + p + w) * (K + 1);
        const I occ = occurrence[win_row + w];
        if (occ < 0) continue;
        const I code = windows[win_row + w];
        const I asi = (I)(p + w) * stride_pos + t;
        const double th_u = theta_b[code * U + u];
        const bool is_face = zero_face && (
            th_u == 0.0
            || (u == space_unit && pm == 0.0)
            || (u == null_unit && r0 == 0.0 && r1 == 0.0)
            || (u < U_lex && ew_b[u] == 0.0)
        );
        if (!bs_live_all[asi]) {
            post_b[occ * u_tile + du] = is_face ? NEG : 0.0;
            continue;
        }
        const double exp_arg = dd_marginal_exponent(
            sig_p_hi, sig_p_lo, tau_all[asi], tau_lo_all[asi], log_z_hi, log_z_lo, lam);
        if (u == null_unit) {
            const double d0 = null_dot0[w], d1 = null_dot1[w];
            const double dot_w = keep_s * (r0 * d0 + r1 * d1);
            if (is_face) {
                const bool has_c = (th_u == 0.0 && dot_w > 0.0)
                    || (th_u > 0.0 && (d0 + d1) > 0.0 && s_esc < 1.0);
                const double base_d = (dot_w > 0.0) ? dot_w : (d0 + d1);
                post_b[occ * u_tile + du] = has_c ? (log(base_d) + exp_arg) : NEG;
            } else if (dot_w > 0.0 && th_u > 0.0) {
                const double dp = resolve_damp(tilted, damp_b, occ * U + u);
                const double pv = (fabs(exp_arg) < kScaleExpLimit && dp > 0.0)
                    ? (dot_w * exp(exp_arg) * dp * th_u)
                    : exp(log(dot_w) + exp_arg + resolve_log_damp(tilted, damp_b, occ * U + u) + log(th_u));
                if (!isfinite(pv)) {
                    atomicOr(tile_flags_out + t, 8);
                    post_b[occ * u_tile + du] = 0.0;
                } else {
                    post_b[occ * u_tile + du] = pv;
                }
            } else {
                post_b[occ * u_tile + du] = 0.0;
            }
            continue;
        }
        const int q_beg = FAST_LDG(unit_slot_offsets + u);
        const int q_end = FAST_LDG(unit_slot_offsets + (u + 1));
        const double* beta_nxt = beta_all + asi * C_pad;
        double u_dot = 0.0;
        for (int q = q_beg; q < q_end; ++q) {
            u_dot += a_slot_p[q] * beta_nxt[FAST_LDG(slot_dst + q)];
        }
        if (!(u_dot > 0.0)) {
            post_b[occ * u_tile + du] = is_face ? NEG : 0.0;
            continue;
        }
        if (is_face) {
            const double ew_f = ew_b[u];
            const bool has_c = (ew_f > 0.0 && th_u == 0.0) || (ew_f == 0.0 && th_u > 0.0);
            post_b[occ * u_tile + du] = has_c ? (log(u_dot) + exp_arg) : NEG;
            continue;
        }
        const double dp = resolve_damp(tilted, damp_b, occ * U + u);
        const double ew = ew_b[u];
        const double pv = (fabs(exp_arg) < kScaleExpLimit && dp > 0.0)
            ? (u_dot * exp(exp_arg) * dp * ew * th_u)
            : ((th_u > 0.0 && ew > 0.0 && resolve_damp_positive(tilted, damp_b, occ * U + u))
               ? exp(log(u_dot) + exp_arg + resolve_log_damp(tilted, damp_b, occ * U + u) + log(ew) + log(th_u))
               : 0.0);
        if (!isfinite(pv)) {
            atomicOr(tile_flags_out + t, 8);
            post_b[occ * u_tile + du] = 0.0;
        } else {
            post_b[occ * u_tile + du] = pv;
        }
    }
}

extern "C" __global__ void w2_probe_fwd_pad(
    int N_act,
    int p,
    int B,
    int U,
    int U_lex,
    int C,
    int C_pad,
    int Q_pad,
    int S,
    int O,
    int K,
    int tilted,
    int null_unit,
    int has_space,
    int ring_w,
    int stride_pos,
    const I* run_offsets,
    const I* run_lengths,
    const I* windows,
    const I* occurrence,
    const double* escape_probs,
    const int* slot_unit,
    const int* dst_slot_offsets,
    const int* dst_slot_indices,
    const int* sp_in_off,
    const int* sp_in_src,
    const double* sp_in_val,
    const double* theta,
    const double* damp_in,
    const double* eff_w,
    const double* inv_z,
    const double* g_vec,
    const double* n_vec,
    const double* p_mark_arr,
    const double* s_esc_arr,
    const double* lam_arr,
    const double* s0_ring,
    const double* s1_ring,
    const double* s2_ring,
    double* m0_ring,
    double* m1_ring,
    double* m2_ring,
    double* f0_out,
    double* f1_out,
    double* f2_out,
    double* sig_ring,
    double* sig_lo_ring,
    double* mu_ring,
    int* live_ring,
    int* flags_out
) {
    FAST_SHARED
    const int t = (int)blockIdx.x;
    if (t >= N_act) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    const int r = t / B, b = t % B;
    const I row_offset = run_offsets[r];
    const int L = (int)run_lengths[r];
    const int max_w = (p < K) ? p : K;
    const double lam = lam_arr[b];
    const double s_esc = s_esc_arr[b];
    const double one_minus_pm = has_space ? (1.0 - p_mark_arr[b]) : 0.0;
    const double* theta_b = theta + (I)b * S * U;
    const double* damp_b = tilted ? (damp_in + (I)b * O * U) : nullptr;
    const double* ew_b = eff_w + (I)b * U_lex;
    const double* inv_z_b = inv_z + (I)b * C_pad;
    const double* g_b = g_vec + (I)b * C_pad;
    const double* n_b = n_vec + (I)b * C_pad;

    double* reduce_buf = dyn_smem;
    double* f_w = reduce_buf + 80;
    double* sc_w_s = reduce_buf + 104;
    double* max_e_s = reduce_buf + 128;

    const I win_row = (row_offset + p) * (K + 1);
    double my_any_uf = 0.0;
    double my_has_pos = 0.0;
    for (int w = 1; w <= max_w; ++w) {
        const int ps = (p - w) % ring_w;
        const I si = (I)ps * stride_pos + t;
        const I code = windows[win_row + w];
        const I occ = occurrence[win_row + w];
        double my_max = 0.0;
        if (live_ring[si]) {
            if (w == 1 && s_esc > 0.0 && tid == 0) {
                const double ep = escape_probs[row_offset + (p - 1)];
                if (ep > 0.0) {
                    my_has_pos = 1.0;
                    const double ev_e = s_esc * ep;
                    if (ev_e > my_max) my_max = ev_e;
                }
            }
            if (code >= 0 && occ >= 0) {
                const double* th_row = theta_b + code * U;
                for (int u = tid; u < U_lex; u += stride) {
                    const double th_v = th_row[u], ew = ew_b[u];
                    if (!(th_v > 0.0 && ew > 0.0)) continue;
                    const I d_idx = occ * U + u;
                    if (resolve_damp_positive(tilted, damp_b, d_idx)) my_has_pos = 1.0;
                    const double dp = resolve_damp(tilted, damp_b, d_idx);
                    const double ev = th_v * (dp * ew);
                    if (ev > my_max) my_max = ev;
                    if (w2_damp_subnormal_risk(tilted, damp_b, d_idx)) my_any_uf = 1.0;
                }
                if (null_unit >= 0 && tid == 0 && th_row[null_unit] > 0.0) {
                    const I d_idx = occ * U + null_unit;
                    if (resolve_damp_positive(tilted, damp_b, d_idx)) my_has_pos = 1.0;
                    const double dp_n = resolve_damp(tilted, damp_b, d_idx);
                    const double ev_n = th_row[null_unit] * dp_n;
                    if (ev_n > my_max) my_max = ev_n;
                    if (w2_damp_subnormal_risk(tilted, damp_b, d_idx)) my_any_uf = 1.0;
                }
            }
        }
        const double wm = block_max(my_max, reduce_buf);
        if (tid == 0) max_e_s[w] = wm;
    }
    const double any_uf_tot = block_sum(my_any_uf, reduce_buf);
    const double has_pos_tot = block_sum(my_has_pos, reduce_buf);
    FAST_SYNC();

    if (tid == 0) {
        double eh[21], el[21];
        double ref_hi = NEG, ref_lo = 0.0, mu_base = 0.0;
        for (int w = 1; w <= max_w; ++w) {
            const int ps = (p - w) % ring_w;
            const I si = (I)ps * stride_pos + t;
            const double max_e = max_e_s[w];
            if (max_e > 0.0 && live_ring[si]) {
                int e_exp = 0;
                frexp(max_e, &e_exp);
                if (e_exp < -1000) e_exp = -1000;
                else if (e_exp > 1000) e_exp = 1000;
                const double de = (double)e_exp;
                const double p_hi = de * 6.93147180559945286e-01;
                const double p_lo = fma(de, 6.93147180559945286e-01, -p_hi)
                                  + de * 2.31904681384629956e-17;
                dd_add(sig_ring[si], sig_lo_ring[si], p_hi, p_lo, eh[w], el[w]);
                sc_w_s[w] = ldexp(1.0, -e_exp);
                if (eh[w] > ref_hi || (eh[w] == ref_hi && el[w] > ref_lo)) {
                    ref_hi = eh[w]; ref_lo = el[w]; mu_base = mu_ring[si] + 1.0;
                }
            } else {
                eh[w] = NEG; el[w] = 0.0; sc_w_s[w] = 0.0;
            }
        }
        f_w[0] = ref_hi; reduce_buf[65] = ref_lo; reduce_buf[66] = mu_base;
        for (int w = 1; w <= max_w; ++w) {
            f_w[w] = (isfinite(eh[w]) && isfinite(ref_hi)) ? exp(dd_diff(eh[w], el[w], ref_hi, ref_lo)) : 0.0;
        }
    }
    FAST_SYNC();

    const int cs = p % ring_w;
    const I cur_si = (I)cs * stride_pos + t;
    double* m0_c = m0_ring + cur_si * C_pad;
    double* m1_c = m1_ring + cur_si * C_pad;
    double* m2_c = m2_ring + cur_si * C_pad;
    double* f0_c = f0_out + (I)t * C_pad;
    double* f1_c = f1_out + (I)t * C_pad;
    double* f2_c = f2_out + (I)t * C_pad;
    const double ref_hi = f_w[0], ref_lo = reduce_buf[65], mu_base = reduce_buf[66];

    if (tid == 0 && any_uf_tot > 0.0) atomicOr(flags_out + t, 32);

    if (!isfinite(ref_hi)) {
        for (int d = tid; d < C_pad; d += stride) {
            m0_c[d] = 0.0; m1_c[d] = 0.0; m2_c[d] = 0.0;
            f0_c[d] = 0.0; f1_c[d] = 0.0; f2_c[d] = 0.0;
        }
        if (tid == 0) {
            if (has_pos_tot > 0.0) atomicOr(flags_out + t, 32);
            sig_ring[cur_si] = NEG; sig_lo_ring[cur_si] = 0.0; live_ring[cur_si] = 0;
        }
        return;
    }

    double my_s0 = 0.0;
    for (int d = tid; d < C; d += stride) {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        const int d_beg = FAST_LDG(dst_slot_offsets + d);
        const int d_end = FAST_LDG(dst_slot_offsets + (d + 1));
        for (int w = 1; w <= max_w; ++w) {
            const double fw = f_w[w];
            if (fw == 0.0) continue;
            const double sc_w = sc_w_s[w];
            const int ps = (p - w) % ring_w;
            const I psi = (I)ps * stride_pos + t;
            const double dm = (mu_ring[psi] + 1.0) - mu_base;
            const double dm2 = dm * dm;
            double v0 = 0.0, v1 = 0.0, v2 = 0.0;
            const double* p0 = m0_ring + psi * C_pad;
            const double* p1 = m1_ring + psi * C_pad;
            const double* p2 = m2_ring + psi * C_pad;
            if (w == 1 && s_esc > 0.0) {
                const double ep = escape_probs[row_offset + (p - 1)];
                if (ep > 0.0 && p0[d] > 0.0) {
                    const double e_sc = fw * ((s_esc * sc_w) * ep);
                    v0 += e_sc * p0[d]; v1 += e_sc * p1[d]; v2 += e_sc * p2[d];
                }
            }
            const I code = windows[win_row + w];
            const I occ = occurrence[win_row + w];
            if (code >= 0 && occ >= 0) {
                const double* th_row = theta_b + code * U;
                if (null_unit >= 0 && th_row[null_unit] > 0.0 && n_b[d] > 0.0 && p0[d] > 0.0) {
                    const I d_idx = occ * U + null_unit;
                    const double dp_n = resolve_damp(tilted, damp_b, d_idx);
                    const double en = fw * (((th_row[null_unit] * sc_w) * dp_n) * n_b[d]);
                    if (en > 0.0) { v0 += en * p0[d]; v1 += en * p1[d]; v2 += en * p2[d]; }
                }
                if (d_beg < d_end) {
                    const double* sp0 = s0_ring + psi * Q_pad;
                    const double* sp1 = s1_ring + psi * Q_pad;
                    const double* sp2 = s2_ring + psi * Q_pad;
                    double l0 = 0.0, l1 = 0.0, l2 = 0.0;
                    for (int idx = d_beg; idx < d_end; ++idx) {
                        const int q = FAST_LDG(dst_slot_indices + idx);
                        const int u = FAST_LDG(slot_unit + q);
                        const double th_u = th_row[u], ew = ew_b[u];
                        if (th_u > 0.0 && ew > 0.0 && sp0[q] > 0.0) {
                            const I d_idx = occ * U + u;
                            const double dp = resolve_damp(tilted, damp_b, d_idx);
                            const double e_u = ((th_u * sc_w) * dp) * ew;
                            l0 += sp0[q] * e_u; l1 += sp1[q] * e_u; l2 += sp2[q] * e_u;
                        }
                    }
                    v0 += fw * l0; v1 += fw * l1; v2 += fw * l2;
                }
            }
            a0 += v0;
            a1 += v1 + dm * v0;
            a2 += v2 + 2.0 * dm * v1 + dm2 * v0;
        }
        m0_c[d] = a0; m1_c[d] = a1; m2_c[d] = a2;
        my_s0 += a0;
    }
    for (int d = C + tid; d < C_pad; d += stride) { m0_c[d] = 0.0; m1_c[d] = 0.0; m2_c[d] = 0.0; }
    const double tot = block_sum(my_s0, reduce_buf);
    if (!isfinite(tot) || tot <= kTcUnderflowFloor) {
        for (int d = tid; d < C_pad; d += stride) {
            m0_c[d] = 0.0; m1_c[d] = 0.0; m2_c[d] = 0.0;
            f0_c[d] = 0.0; f1_c[d] = 0.0; f2_c[d] = 0.0;
        }
        if (tid == 0) {
            if (!isfinite(tot)) atomicOr(flags_out + t, 8);
            else if (tot > 0.0 || any_uf_tot > 0.0 || has_pos_tot > 0.0) atomicOr(flags_out + t, 32);
            sig_ring[cur_si] = NEG; sig_lo_ring[cur_si] = 0.0; live_ring[cur_si] = 0;
        }
        return;
    }
    const double inv_t = 1.0 / tot;
    const bool use_div = !isfinite(inv_t);
    double my_m1 = 0.0;
    for (int d = tid; d < C; d += stride) {
        m0_c[d] = use_div ? (m0_c[d] / tot) : (m0_c[d] * inv_t);
        m1_c[d] = use_div ? (m1_c[d] / tot) : (m1_c[d] * inv_t);
        m2_c[d] = use_div ? (m2_c[d] / tot) : (m2_c[d] * inv_t);
        my_m1 += m1_c[d];
    }
    const double delta = block_sum(my_m1, reduce_buf);
    for (int d = tid; d < C; d += stride) {
        const double v0 = m0_c[d], v1 = m1_c[d];
        const double v2 = m2_c[d] - 2.0 * delta * v1 + (delta * delta) * v0;
        m1_c[d] = v1 - delta * v0;
        m2_c[d] = (v2 > 0.0) ? v2 : 0.0;
    }
    if (tid == 0) {
        double tmp_hi, tmp_lo, s_hi, s_lo;
        dd_add_scalar(ref_hi, ref_lo, lam, tmp_hi, tmp_lo);
        dd_add_scalar(tmp_hi, tmp_lo, log(tot), s_hi, s_lo);
        sig_ring[cur_si] = s_hi; sig_lo_ring[cur_si] = s_lo;
        mu_ring[cur_si] = mu_base + delta;
        live_ring[cur_si] = 1;
        if (!isfinite(s_hi)) atomicOr(flags_out + t, 8);
    }
    FAST_SYNC();
    if (p < L) {
        for (int d = tid; d < C_pad; d += stride) {
            if (d < C) {
                const double g0 = m0_c[d] * g_b[d], g1 = m1_c[d] * g_b[d], g2 = m2_c[d] * g_b[d];
                const double s0 = w2_compute_f_gs_at(d, has_space, one_minus_pm, sp_in_off, sp_in_src, sp_in_val, m0_c, g_b, inv_z_b);
                const double s1 = w2_compute_f_gs_at(d, has_space, one_minus_pm, sp_in_off, sp_in_src, sp_in_val, m1_c, g_b, inv_z_b);
                const double s2 = w2_compute_f_gs_at(d, has_space, one_minus_pm, sp_in_off, sp_in_src, sp_in_val, m2_c, g_b, inv_z_b);
                f0_c[d] = (g0 + s0) * inv_z_b[d];
                f1_c[d] = (g1 + s1) * inv_z_b[d];
                f2_c[d] = (g2 + s2) * inv_z_b[d];
            } else {
                f0_c[d] = 0.0; f1_c[d] = 0.0; f2_c[d] = 0.0;
            }
        }
    }
}
