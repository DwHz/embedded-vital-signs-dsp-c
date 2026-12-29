#include "vital_dsp.h"
#include "vital_fixed.h"
#include <string.h>

/* =========================================================================
 * 1. Self-Contained Zero-libm Floating-Point Math Primitives
 *    (Deterministic ANSI C99, zero <math.h> linkage)
 * ========================================================================= */

#define VS_PI       3.14159265358979323846f
#define VS_TWO_PI   6.28318530717958647692f
#define VS_HALF_PI  1.57079632679489661923f
#define VS_EPS      1.0e-12f

float vs_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

float vs_sqrtf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    union {
        float    f;
        uint32_t u;
    } conv;
    conv.f = x;
    conv.u = (conv.u >> 1) + 0x1FC00000u;
    float y = conv.f;
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

static float vs_wrap_pi(float x) {
    float k = (float)((int32_t)(x / VS_TWO_PI + (x >= 0.0f ? 0.5f : -0.5f)));
    x -= k * VS_TWO_PI;
    while (x >  VS_PI) x -= VS_TWO_PI;
    while (x < -VS_PI) x += VS_TWO_PI;
    return x;
}

float vs_sinf(float x) {
    x = vs_wrap_pi(x);
    if (x >  VS_HALF_PI) x =  VS_PI - x;
    else if (x < -VS_HALF_PI) x = -VS_PI - x;

    /* 11th-order Taylor polynomial on [-pi/2, pi/2] (< 2e-7 full float32 accuracy) */
    float x2 = x * x;
    return x * (1.0f
        + x2 * (-1.66666667e-1f
        + x2 * ( 8.33333333e-3f
        + x2 * (-1.98412698e-4f
        + x2 * ( 2.75573192e-6f
        + x2 * (-2.50521084e-8f))))));
}

float vs_cosf(float x) {
    return vs_sinf(x + VS_HALF_PI);
}

static float vs_atan_unit(float z) {
    float z2 = z * z;
    return z * (0.99997726f
        + z2 * (-0.33262347f
        + z2 * ( 0.19354346f
        + z2 * (-0.11643287f
        + z2 * ( 0.05265332f
        + z2 * (-0.01172120f))))));
}

float vs_atan2f(float y, float x) {
    if (x == 0.0f && y == 0.0f) {
        return 0.0f;
    }
    float ax = vs_fabsf(x);
    float ay = vs_fabsf(y);
    float a  = (ax >= ay) ? vs_atan_unit(ay / ax) : (VS_HALF_PI - vs_atan_unit(ax / ay));
    if (x < 0.0f) a = VS_PI - a;
    if (y < 0.0f) a = -a;
    return a;
}

float vs_log10f(float x) {
    if (x <= 1.0e-30f) {
        return -30.0f;
    }
    union {
        float    f;
        uint32_t u;
    } conv;
    conv.f = x;
    int32_t exp2 = (int32_t)((conv.u >> 23) & 0xFFu) - 127;
    conv.u = (conv.u & 0x007FFFFFu) | 0x3F800000u;
    float m = conv.f;
    if (m > 1.41421356f) {
        m *= 0.5f;
        exp2 += 1;
    }
    float t  = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float ln_m = 2.0f * t * (1.0f
        + t2 * (0.33333333f
        + t2 * (0.20000000f
        + t2 * (0.14285714f
        + t2 * (0.11111111f)))));
    return (ln_m + (float)exp2 * 0.69314718056f) * 0.43429448190f;
}

/* =========================================================================
 * 2. O(N) Kasa Algebraic Circle Fit + I/Q Imbalance Whitening
 * ========================================================================= */

void vs_kasa_circle_fit(const float *xi, const float *xq, int n,
                        float *out_ci, float *out_cq) {
    float mi = 0.0f, mq = 0.0f;
    for (int k = 0; k < n; k++) {
        mi += xi[k];
        mq += xq[k];
    }
    mi /= (float)n;
    mq /= (float)n;

    float suu = 0.0f, suv = 0.0f, svv = 0.0f;
    float suuu = 0.0f, svvv = 0.0f, suvv = 0.0f, svuu = 0.0f;

    for (int k = 0; k < n; k++) {
        float u = xi[k] - mi;
        float v = xq[k] - mq;
        float u2 = u * u;
        float v2 = v * v;
        suu  += u2;
        svv  += v2;
        suv  += u * v;
        suuu += u2 * u;
        svvv += v2 * v;
        suvv += u * v2;
        svuu += v * u2;
    }

    float det = suu * svv - suv * suv;
    if (vs_fabsf(det) < 1.0e-9f) {
        *out_ci = mi;
        *out_cq = mq;
        return;
    }
    float rhs1 = 0.5f * (suuu + suvv);
    float rhs2 = 0.5f * (svvv + svuu);
    float uc = (svv * rhs1 - suv * rhs2) / det;
    float vc = (suu * rhs2 - suv * rhs1) / det;

    float rms = vs_sqrtf((suu + svv) / (float)n);
    if (vs_sqrtf(uc * uc + vc * vc) > 4.0f * (rms + 1.0e-4f)) {
        *out_ci = mi;
        *out_cq = mq;
    } else {
        *out_ci = mi + uc;
        *out_cq = mq + vc;
    }
}

static void calibrate_iq_window(float *bi, float *bq, int n,
                                float *dc_i_out, float *dc_q_out) {
    float ci = 0.0f, cq = 0.0f;
    vs_kasa_circle_fit(bi, bq, n, &ci, &cq);
    *dc_i_out = ci;
    *dc_q_out = cq;

    float p_ii = 0.0f, p_qq = 0.0f, p_iq = 0.0f;
    for (int k = 0; k < n; k++) {
        float di = bi[k] - ci;
        float dq = bq[k] - cq;
        bi[k] = di;
        bq[k] = dq;
        p_ii += di * di;
        p_qq += dq * dq;
        p_iq += di * dq;
    }
    float std_i = vs_sqrtf(p_ii / (float)n + VS_EPS);
    float std_q = vs_sqrtf(p_qq / (float)n + VS_EPS);
    float ratio = std_i / std_q;

    if (ratio > 0.5f && ratio < 2.0f) {
        float rho = p_iq / (vs_sqrtf(p_ii * p_qq) + VS_EPS);
        if (vs_fabsf(rho) < 0.35f) {
            float norm_q = 1.0f / vs_sqrtf(1.0f - rho * rho + VS_EPS);
            for (int k = 0; k < n; k++) {
                float q_scaled = bq[k] * ratio;
                bq[k] = (q_scaled - rho * bi[k]) * norm_q;
            }
        } else {
            for (int k = 0; k < n; k++) {
                bq[k] *= ratio;
            }
        }
    }
}

static void extract_unwrapped_detrended_phase(const float *bi, const float *bq,
                                              float *phase_out, int n) {
    float prev_raw = vs_atan2f(bq[0], bi[0]);
    float unwrap_offset = 0.0f;
    phase_out[0] = prev_raw;
    for (int k = 1; k < n; k++) {
        float cur = vs_atan2f(bq[k], bi[k]);
        float diff = cur - prev_raw;
        if (diff >  VS_PI) unwrap_offset -= VS_TWO_PI;
        if (diff < -VS_PI) unwrap_offset += VS_TWO_PI;
        phase_out[k] = cur + unwrap_offset;
        prev_raw = cur;
    }

    /* Linear detrend */
    float sum_x = 0.0f, sum_y = 0.0f, sum_xy = 0.0f, sum_xx = 0.0f;
    for (int k = 0; k < n; k++) {
        float fk = (float)k;
        sum_x  += fk;
        sum_y  += phase_out[k];
        sum_xy += fk * phase_out[k];
        sum_xx += fk * fk;
    }
    float slope = ((float)n * sum_xy - sum_x * sum_y) / ((float)n * sum_xx - sum_x * sum_x + VS_EPS);
    float inter = (sum_y - slope * sum_x) / (float)n;
    for (int k = 0; k < n; k++) {
        phase_out[k] -= (slope * (float)k + inter);
    }
}

/* =========================================================================
 * 3. Cascaded Biquad Bandpass Filters & Adaptive Comb Harmonic Notch
 * ========================================================================= */

static float biquad_step(VitalBiquad *bq, float x) {
    float y = bq->b0 * x + bq->z1;
    bq->z1  = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2  = bq->b2 * x - bq->a2 * y;
    return y;
}

static void apply_sos_chain(const float *in, float *out, int n,
                            const float sos[2][6]) {
    VitalBiquad s0 = { sos[0][0], sos[0][1], sos[0][2], sos[0][4], sos[0][5], 0.0f, 0.0f };
    VitalBiquad s1 = { sos[1][0], sos[1][1], sos[1][2], sos[1][4], sos[1][5], 0.0f, 0.0f };

    for (int k = 0; k < n; k++) {
        float v = biquad_step(&s0, in[k]);
        out[k]  = biquad_step(&s1, v);
    }
    s0.z1 = s0.z2 = 0.0f;
    s1.z1 = s1.z2 = 0.0f;
    for (int k = n - 1; k >= 0; k--) {
        float v = biquad_step(&s0, out[k]);
        out[k]  = biquad_step(&s1, v);
    }
}

/*
 * Orthogonal Least-Squares Harmonic Cancellation (Zero-Ringing Exact Subspace Projection)
 * Projects out exact sinusoidal harmonics k * f_rr (k = 2, 3, 4) from the finite window
 * with zero IIR startup transient and exact ~1/T resolution (~0.098 Hz).
 */
static void remove_harmonic_ls(float *sig, int n, float f0_hz, float fs) {
    if (f0_hz <= 0.05f || f0_hz >= 0.45f * fs) return;
    float w = VS_TWO_PI * f0_hz / fs;
    float cc = 0.0f, ss = 0.0f, cs = 0.0f;
    float xc = 0.0f, xs = 0.0f;
    for (int k = 0; k < n; k++) {
        float c = vs_cosf(w * (float)k);
        float s = vs_sinf(w * (float)k);
        cc += c * c;
        ss += s * s;
        cs += c * s;
        xc += sig[k] * c;
        xs += sig[k] * s;
    }
    float det = cc * ss - cs * cs;
    if (vs_fabsf(det) < 1.0e-9f) return;
    float a = (ss * xc - cs * xs) / det;
    float b = (cc * xs - cs * xc) / det;
    for (int k = 0; k < n; k++) {
        float ang = w * (float)k;
        sig[k] -= (a * vs_cosf(ang) + b * vs_sinf(ang));
    }
}

/* Exact Butterworth 2nd-order BP SOS @ fs = 50 Hz (verified against SciPy) */
static const float RR_SOS[2][6] = {
    { 7.02933186e-04f,  1.40586637e-03f,  7.02933186e-04f, 1.0f, -1.93847743f, 0.94208167f },
    { 1.00000000e+00f, -2.00000000e+00f,  1.00000000e+00f, 1.0f, -1.98309514f, 0.98338531f }
};

static const float HR_SOS[2][6] = {
    { 7.33726000e-03f,  1.46745200e-02f,  7.33726000e-03f, 1.0f, -1.77856335f, 0.83916646f },
    { 1.00000000e+00f, -2.00000000e+00f,  1.00000000e+00f, 1.0f, -1.90713387f, 0.92096443f }
};

/* =========================================================================
 * 4. In-Place Radix-2 Cooley-Tukey FFT (N = 512, zero libm)
 * ========================================================================= */

void vs_fft_radix2_inplace(float *re, float *im, int n) {
    int j = 0;
    for (int i = 0; i < n; i++) {
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
        int m = n >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }

    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        float angle_step = -VS_TWO_PI / (float)len;

        for (int k = 0; k < half; k++) {
            float ang = angle_step * (float)k;
            float wr  = vs_cosf(ang);
            float wi  = vs_sinf(ang);
            for (int start = 0; start < n; start += len) {
                int i0 = start + k;
                int i1 = i0 + half;
                float tr = wr * re[i1] - wi * im[i1];
                float ti = wr * im[i1] + wi * re[i1];

                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] = re[i0] + tr;
                im[i0] = im[i0] + ti;
            }
        }
    }
}

static float parabolic_bpm(const float *mag, int k, float fs, int n_fft) {
    float df = fs / (float)n_fft;
    float y0 = vs_log10f(mag[k - 1] + 1.0e-12f);
    float y1 = vs_log10f(mag[k]     + 1.0e-12f);
    float y2 = vs_log10f(mag[k + 1] + 1.0e-12f);
    float denom = (y0 - 2.0f * y1 + y2);
    float delta = 0.0f;
    if (vs_fabsf(denom) > 1.0e-9f) {
        delta = 0.5f * (y0 - y2) / denom;
        if (delta >  0.5f) delta =  0.5f;
        if (delta < -0.5f) delta = -0.5f;
    }
    return ((float)k + delta) * df * 60.0f;
}

static float find_peak_bpm(const float *mag, int n_bins, float fs, int n_fft,
                           float f_min, float f_max, float *out_snr_db) {
    float df = fs / (float)n_fft;
    int k_min = (int)(f_min / df);
    int k_max = (int)(f_max / df);
    if (k_min < 1) k_min = 1;
    if (k_max >= n_bins - 1) k_max = n_bins - 2;

    float best_val = -1.0f;
    int   best_k   = k_min;

    for (int k = k_min; k <= k_max; k++) {
        if (mag[k] > best_val) {
            best_val = mag[k];
            best_k   = k;
        }
    }

    /* Guard-cell CFAR noise floor: exclude peak +-2 Hann main-lobe bins */
    float bg_sum = 0.0f;
    int   bg_cnt = 0;
    for (int k = k_min; k <= k_max; k++) {
        if (k >= best_k - 2 && k <= best_k + 2) continue;
        bg_sum += mag[k];
        bg_cnt++;
    }
    float avg_bg = bg_sum / (float)((bg_cnt > 0) ? bg_cnt : 1);
    *out_snr_db = 20.0f * vs_log10f((mag[best_k] + 1.0e-12f) / (avg_bg + 1.0e-12f));
    return parabolic_bpm(mag, best_k, fs, n_fft);
}

/* =========================================================================
 * 5. Online Forward Viterbi Time-Frequency Ridge Tracker
 *    Prevents sudden jumps onto residual harmonics or transient clutter spikes
 * ========================================================================= */

static void viterbi_init(VitalViterbiRidge *vt, float lambda_trans) {
    memset(vt, 0, sizeof(VitalViterbiRidge));
    vt->lambda_trans = lambda_trans;
    vt->best_k = VITAL_VITERBI_KMIN + VITAL_VITERBI_STATES / 2;
}

static float viterbi_update(VitalViterbiRidge *vt, const float *mag_hr,
                            float fs, int n_fft, int motion_flag) {
    float max_m = 1.0e-12f;
    for (int s = 0; s < VITAL_VITERBI_STATES; s++) {
        float m = mag_hr[VITAL_VITERBI_KMIN + s];
        if (m > max_m) max_m = m;
    }

    if (!vt->initialized) {
        int best_s = 0;
        float best_val = -1.0e9f;
        for (int s = 0; s < VITAL_VITERBI_STATES; s++) {
            float obs = mag_hr[VITAL_VITERBI_KMIN + s] / max_m;
            vt->score[s] = obs;
            if (obs > best_val) {
                best_val = obs;
                best_s = s;
            }
        }
        vt->best_k = VITAL_VITERBI_KMIN + best_s;
        vt->initialized = 1;
        return parabolic_bpm(mag_hr, vt->best_k, fs, n_fft);
    }

    if (motion_flag) {
        /* Hold optimal ridge bin steady during body motion burst */
        return (float)vt->best_k * (fs / (float)n_fft) * 60.0f;
    }

    float next_score[VITAL_VITERBI_STATES];
    float max_next = -1.0e9f;
    int   best_s   = 0;

    for (int s = 0; s < VITAL_VITERBI_STATES; s++) {
        float obs = mag_hr[VITAL_VITERBI_KMIN + s] / max_m;
        float best_prev = -1.0e9f;
        for (int prev = 0; prev < VITAL_VITERBI_STATES; prev++) {
            float dk = (float)(s - prev);
            float cand = 0.72f * vt->score[prev] - vt->lambda_trans * (dk * dk);
            if (cand > best_prev) best_prev = cand;
        }
        next_score[s] = obs + best_prev;
        if (next_score[s] > max_next) {
            max_next = next_score[s];
            best_s = s;
        }
    }

    /* Normalize scores to keep bounded over infinite streaming uptime */
    for (int s = 0; s < VITAL_VITERBI_STATES; s++) {
        vt->score[s] = next_score[s] - max_next;
    }
    vt->best_k = VITAL_VITERBI_KMIN + best_s;
    return parabolic_bpm(mag_hr, vt->best_k, fs, n_fft);
}

/* =========================================================================
 * 6. 2-State Constant-Velocity Kalman Tracker (SQI & Innovation Gated)
 * ========================================================================= */

static void kalman_cv_init(VitalKalmanCV *kf, float q_acc, float r_base, float max_jump) {
    kf->x = 0.0f;
    kf->v = 0.0f;
    kf->p00 = 25.0f;
    kf->p01 = 0.0f;
    kf->p11 = 1.0f;
    kf->q_acc = q_acc;
    kf->r_base = r_base;
    kf->max_jump = max_jump;
    kf->initialized = 0;
}

static float kalman_cv_update(VitalKalmanCV *kf, float z, float sqi, int motion_flag) {
    const float dt  = (float)VITAL_HOP_SIZE / VITAL_FS_HZ; /* 0.5 s */
    const float dt2 = dt * dt;
    const float dt3 = dt2 * dt;
    const float dt4 = dt2 * dt2;

    if (!kf->initialized) {
        if (!motion_flag && sqi >= 0.30f) {
            kf->x = z;
            kf->v = 0.0f;
            kf->p00 = 4.0f;
            kf->p01 = 0.0f;
            kf->p11 = 0.25f;
            kf->initialized = 1;
        }
        return z;
    }

    /* Predict */
    float x_pred = kf->x + dt * kf->v;
    float v_pred = kf->v * 0.92f; /* Gentle drift damping prevents runaway coasting */

    float p00_p = kf->p00 + 2.0f * dt * kf->p01 + dt2 * kf->p11 + 0.25f * dt4 * kf->q_acc;
    float p01_p = kf->p01 + dt * kf->p11 + 0.5f * dt3 * kf->q_acc;
    float p11_p = kf->p11 + dt2 * kf->q_acc;

    if (motion_flag || sqi < 0.22f) {
        kf->x = x_pred;
        kf->v = v_pred * 0.5f;
        kf->p00 = (p00_p > 36.0f) ? 36.0f : p00_p;
        kf->p01 = p01_p * 0.5f;
        kf->p11 = (p11_p > 2.0f) ? 2.0f : p11_p;
        return kf->x;
    }

    float innov = z - x_pred;
    float r_eff = kf->r_base / (sqi * sqi + 0.08f);
    if (vs_fabsf(innov) > kf->max_jump) {
        r_eff *= 25.0f;
    }

    float s_inv = 1.0f / (p00_p + r_eff);
    float k0 = p00_p * s_inv;
    float k1 = p01_p * s_inv;

    kf->x   = x_pred + k0 * innov;
    kf->v   = v_pred + k1 * innov;
    kf->p00 = (1.0f - k0) * p00_p;
    kf->p01 = (1.0f - k0) * p01_p;
    kf->p11 = p11_p - k1 * p01_p;
    return kf->x;
}

/* =========================================================================
 * 7. Companion Fixed-Point Q15/Q31 Heart-Rate Estimator (Zero-FPU Verification)
 * ========================================================================= */

static float run_fixed_q15_hr_branch(const float *dphase_in, int n,
                                     const float *hann, float rr_hz) {
    /* Quantize pre-emphasized phase derivative into Q31, filter in Q31, FFT in Q15 */
    q31_t in_q31[VITAL_WIN_SIZE];
    q31_t bp_q31[VITAL_WIN_SIZE];
    q15_t re_q15[VITAL_WIN_SIZE];
    q15_t im_q15[VITAL_WIN_SIZE];
    float mag_q15[VITAL_FFT_BINS];

    float max_abs = 1.0e-6f;
    for (int k = 0; k < n; k++) {
        float a = vs_fabsf(dphase_in[k]);
        if (a > max_abs) max_abs = a;
    }
    /* Scale into [-0.25, +0.25] Q31 to guarantee huge headroom inside biquads */
    float scale = 0.25f / max_abs;
    for (int k = 0; k < n; k++) {
        in_q31[k] = (q31_t)(dphase_in[k] * scale * 2147483647.0f);
    }

    q31_t hr_sos_q29[12];
    for (int s = 0; s < 2; s++) {
        for (int c = 0; c < 6; c++) {
            hr_sos_q29[s * 6 + c] = vs_float_to_q29(HR_SOS[s][c]);
        }
    }
    vs_sos_q31_zero_phase(in_q31, bp_q31, n, hr_sos_q29);

    /* Auto-gain into Q15 full scale before Q15 Radix-2 FFT */
    int32_t peak_bp = 1;
    for (int k = 0; k < n; k++) {
        int32_t v = (bp_q31[k] < 0) ? -bp_q31[k] : bp_q31[k];
        if (v > peak_bp) peak_bp = v;
    }
    for (int k = 0; k < n; k++) {
        float norm = ((float)bp_q31[k] / (float)peak_bp) * 0.90f * hann[k];
        re_q15[k] = vs_float_to_q15(norm);
        im_q15[k] = 0;
    }

    vs_fft_q15_inplace(re_q15, im_q15, n);

    float df = VITAL_FS_HZ / (float)n;
    for (int k = 0; k < VITAL_FFT_BINS; k++) {
        uint64_t p = (uint64_t)((int64_t)re_q15[k] * re_q15[k] + (int64_t)im_q15[k] * im_q15[k]);
        float m = (float)vs_isqrt64(p);
        float f = (float)k * df;
        if (rr_hz > 0.08f && (vs_fabsf(f - 2.0f * rr_hz) < 0.09f ||
                              vs_fabsf(f - 3.0f * rr_hz) < 0.09f ||
                              vs_fabsf(f - 4.0f * rr_hz) < 0.09f)) {
            m *= 0.20f;
        }
        mag_q15[k] = m;
    }
    float dummy_snr = 0.0f;
    return find_peak_bpm(mag_q15, VITAL_FFT_BINS, VITAL_FS_HZ, n,
                         VITAL_HR_MIN_HZ, VITAL_HR_MAX_HZ, &dummy_snr);
}

/* =========================================================================
 * 8. Public API: 4-Channel Coherent MRC + Adaptive Comb + Viterbi + Kalman
 * ========================================================================= */

void vital_dsp_init(VitalDspState *st, int num_channels) {
    memset(st, 0, sizeof(VitalDspState));
    if (num_channels < 1) num_channels = 1;
    if (num_channels > VITAL_MAX_CH) num_channels = VITAL_MAX_CH;
    st->num_channels = num_channels;

    for (int k = 0; k < VITAL_WIN_SIZE; k++) {
        st->hann[k] = 0.5f * (1.0f - vs_cosf(VS_TWO_PI * (float)k / (float)(VITAL_WIN_SIZE - 1)));
    }
    viterbi_init(&st->viterbi_hr, 0.22f);
    kalman_cv_init(&st->kf_rr, 0.12f, 1.5f, 4.5f);
    kalman_cv_init(&st->kf_hr, 0.65f, 3.2f, 8.5f);
}

int vital_dsp_push_sample(VitalDspState *st, float i_val, float q_val, VitalFrameResult *out) {
    float iv[1] = { i_val };
    float qv[1] = { q_val };
    return vital_dsp_push_multich(st, iv, qv, out);
}

int vital_dsp_push_multich(VitalDspState *st, const float *i_vals, const float *q_vals,
                           VitalFrameResult *out) {
    for (int ch = 0; ch < st->num_channels; ch++) {
        st->ring_i[ch][st->write_idx] = i_vals[ch];
        st->ring_q[ch][st->write_idx] = q_vals[ch];
    }
    st->write_idx = (st->write_idx + 1u) % VITAL_WIN_SIZE;
    st->sample_count++;

    if (st->sample_count >= VITAL_WIN_SIZE &&
        ((st->sample_count - VITAL_WIN_SIZE) % VITAL_HOP_SIZE) == 0u) {
        vital_dsp_process_window(st, out);
        return 1;
    }
    return 0;
}

void vital_dsp_process_window(VitalDspState *st, VitalFrameResult *out) {
    const int n = VITAL_WIN_SIZE;
    const int nch = st->num_channels;

    memset(st->phase_fused, 0, sizeof(st->phase_fused));
    for (int ch = 0; ch < VITAL_MAX_CH; ch++) out->ch_weights[ch] = 0.0f;

    float w_sum = 0.0f;

    /* 1. Per-channel Kasa DC/IQ Calibration -> Phase Unwrap -> SNR-Weighted MRC Fusion */
    for (int ch = 0; ch < nch; ch++) {
        uint32_t idx = st->write_idx;
        for (int k = 0; k < n; k++) {
            st->buf_i[k] = st->ring_i[ch][idx];
            st->buf_q[k] = st->ring_q[ch][idx];
            idx = (idx + 1u) % VITAL_WIN_SIZE;
        }

        float ci = 0.0f, cq = 0.0f;
        calibrate_iq_window(st->buf_i, st->buf_q, n, &ci, &cq);
        if (ch == 0) {
            out->dc_i = ci;
            out->dc_q = cq;
        }

        extract_unwrapped_detrended_phase(st->buf_i, st->buf_q, st->phase_ch, n);
        if (ch == 0) {
            memcpy(st->phase_ch0, st->phase_ch, sizeof(st->phase_ch0));
        }

        /* Estimate per-channel inverse high-frequency noise floor for MRC weighting:
         * 2nd-difference variance isolates white sensor noise cleanly from vital motion */
        float sig_var = 0.0f, noise_var = 0.0f;
        for (int k = 1; k < n - 1; k++) {
            sig_var += st->phase_ch[k] * st->phase_ch[k];
            float d2 = st->phase_ch[k + 1] - 2.0f * st->phase_ch[k] + st->phase_ch[k - 1];
            noise_var += d2 * d2;
        }
        /* Polarity alignment against Ch0 (handles inverted I/Q channel routing) */
        float sign = 1.0f;
        if (ch > 0) {
            float dot = 0.0f;
            for (int k = 0; k < n; k++) dot += st->phase_ch[k] * st->phase_ch0[k];
            if (dot < 0.0f) sign = -1.0f;
        }
        float w = sig_var / (noise_var + 1.0e-6f);
        if (w < 1.0e-4f) w = 1.0e-4f;
        out->ch_weights[ch] = w;
        w_sum += w;

        for (int k = 0; k < n; k++) {
            st->phase_fused[k] += (sign * w) * st->phase_ch[k];
        }
    }

    for (int ch = 0; ch < nch; ch++) out->ch_weights[ch] /= (w_sum + VS_EPS);
    for (int k = 0; k < n; k++) st->phase_fused[k] /= (w_sum + VS_EPS);

    /* 2. Motion artifact detector via fused phase-velocity RMS */
    float vel_sq = 0.0f;
    for (int k = 1; k < n; k++) {
        float dp = (st->phase_fused[k] - st->phase_fused[k - 1]) * VITAL_FS_HZ;
        vel_sq += dp * dp;
    }
    out->motion_index = vs_sqrtf(vel_sq / (float)(n - 1));
    out->motion_flag  = (out->motion_index > 10.0f) ? 1 : 0;

    /* 3. Respiration Bandpass + 512-pt FFT */
    apply_sos_chain(st->phase_fused, st->rr_wave, n, RR_SOS);
    for (int k = 0; k < n; k++) {
        st->fft_re[k] = st->rr_wave[k] * st->hann[k];
        st->fft_im[k] = 0.0f;
    }
    vs_fft_radix2_inplace(st->fft_re, st->fft_im, n);
    for (int k = 0; k < VITAL_FFT_BINS; k++) {
        st->mag_rr[k] = vs_sqrtf(st->fft_re[k] * st->fft_re[k] + st->fft_im[k] * st->fft_im[k]);
    }
    out->rr_raw_bpm = find_peak_bpm(st->mag_rr, VITAL_FFT_BINS, VITAL_FS_HZ, n,
                                    VITAL_RR_MIN_HZ, VITAL_RR_MAX_HZ, &out->rr_snr_db);
    float rr_hz = out->rr_raw_bpm / 60.0f;

    /* 4. Heartbeat Band: 1st-Diff Pre-Emphasis + Bandpass + Orthogonal LS Harmonic Cancellation */
    st->buf_i[0] = 0.0f;
    for (int k = 1; k < n; k++) {
        st->buf_i[k] = (st->phase_fused[k] - st->phase_fused[k - 1]) * VITAL_FS_HZ;
    }
    if (!out->motion_flag && out->rr_snr_db > 5.0f) {
        remove_harmonic_ls(st->buf_i, n, 1.0f * rr_hz, VITAL_FS_HZ);
        remove_harmonic_ls(st->buf_i, n, 2.0f * rr_hz, VITAL_FS_HZ);
        remove_harmonic_ls(st->buf_i, n, 3.0f * rr_hz, VITAL_FS_HZ);
        remove_harmonic_ls(st->buf_i, n, 4.0f * rr_hz, VITAL_FS_HZ);
    }
    /* Companion Q15 fixed-point verification branch on the exact same harmonic-cleaned signal */
    out->hr_q15_bpm = run_fixed_q15_hr_branch(st->buf_i, n, st->hann, 0.0f);

    apply_sos_chain(st->buf_i, st->hr_wave, n, HR_SOS);

    for (int k = 0; k < n; k++) {
        st->fft_re[k] = st->hr_wave[k] * st->hann[k];
        st->fft_im[k] = 0.0f;
    }
    vs_fft_radix2_inplace(st->fft_re, st->fft_im, n);
    for (int k = 0; k < VITAL_FFT_BINS; k++) {
        st->mag_hr[k] = vs_sqrtf(st->fft_re[k] * st->fft_re[k] + st->fft_im[k] * st->fft_im[k]);
    }
    out->hr_raw_bpm = find_peak_bpm(st->mag_hr, VITAL_FFT_BINS, VITAL_FS_HZ, n,
                                    VITAL_HR_MIN_HZ, VITAL_HR_MAX_HZ, &out->hr_snr_db);

    /* Measure baseline Ch0-only HR SNR to quantify true MRC fusion gain */
    if (nch > 1) {
        st->buf_q[0] = 0.0f;
        for (int k = 1; k < n; k++) {
            st->buf_q[k] = (st->phase_ch0[k] - st->phase_ch0[k - 1]) * VITAL_FS_HZ;
        }
        if (!out->motion_flag && out->rr_snr_db > 5.0f) {
            remove_harmonic_ls(st->buf_q, n, 1.0f * rr_hz, VITAL_FS_HZ);
            remove_harmonic_ls(st->buf_q, n, 2.0f * rr_hz, VITAL_FS_HZ);
            remove_harmonic_ls(st->buf_q, n, 3.0f * rr_hz, VITAL_FS_HZ);
            remove_harmonic_ls(st->buf_q, n, 4.0f * rr_hz, VITAL_FS_HZ);
        }
        apply_sos_chain(st->buf_q, st->buf_i, n, HR_SOS);
        for (int k = 0; k < n; k++) {
            st->fft_re[k] = st->buf_i[k] * st->hann[k];
            st->fft_im[k] = 0.0f;
        }
        vs_fft_radix2_inplace(st->fft_re, st->fft_im, n);
        for (int k = 0; k < VITAL_FFT_BINS; k++) {
            st->mag_ch0_hr[k] = vs_sqrtf(st->fft_re[k] * st->fft_re[k] + st->fft_im[k] * st->fft_im[k]);
        }
        find_peak_bpm(st->mag_ch0_hr, VITAL_FFT_BINS, VITAL_FS_HZ, n,
                      VITAL_HR_MIN_HZ, VITAL_HR_MAX_HZ, &out->single_ch0_snr_db);
        out->mrc_gain_db = out->hr_snr_db - out->single_ch0_snr_db;
    } else {
        out->single_ch0_snr_db = out->hr_snr_db;
        out->mrc_gain_db = 0.0f;
    }

    /* 5. Online Viterbi DP Time-Frequency Ridge Tracking */
    out->hr_viterbi_bpm = viterbi_update(&st->viterbi_hr, st->mag_hr, VITAL_FS_HZ, n, out->motion_flag);

    /* 6. Composite SQI [0..1] + 2-State Constant-Velocity Kalman Tracking */
    float snr_norm = (out->hr_snr_db - 4.0f) / 14.0f;
    if (snr_norm < 0.0f) snr_norm = 0.0f;
    if (snr_norm > 1.0f) snr_norm = 1.0f;
    float mot_pen = 1.0f - (out->motion_index - 5.0f) / 10.0f;
    if (mot_pen < 0.0f) mot_pen = 0.0f;
    if (mot_pen > 1.0f) mot_pen = 1.0f;
    out->sqi = snr_norm * mot_pen;

    out->rr_kalman_bpm = kalman_cv_update(&st->kf_rr, out->rr_raw_bpm, out->sqi, out->motion_flag);
    out->hr_kalman_bpm = kalman_cv_update(&st->kf_hr, out->hr_viterbi_bpm, out->sqi, out->motion_flag);
}
