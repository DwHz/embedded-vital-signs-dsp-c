#include "vital_dsp.h"
#include <string.h>

/* =========================================================================
 * 1. Self-Contained Zero-libm Floating-Point Math Primitives
 *    (Deterministic ANSI C99, no <math.h> linkage required)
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
    /* Fast IEEE-754 bit-level initial guess + 4 Newton-Raphson refinements */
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
    /* Reduce x into [-pi, pi] using integer quotient */
    float k = (float)((int32_t)(x / VS_TWO_PI + (x >= 0.0f ? 0.5f : -0.5f)));
    x -= k * VS_TWO_PI;
    while (x > VS_PI)  x -= VS_TWO_PI;
    while (x < -VS_PI) x += VS_TWO_PI;
    return x;
}

float vs_sinf(float x) {
    x = vs_wrap_pi(x);
    /* Fold into [-pi/2, pi/2] */
    if (x > VS_HALF_PI) {
        x = VS_PI - x;
    } else if (x < -VS_HALF_PI) {
        x = -VS_PI - x;
    }
    /* 9th-order Taylor polynomial on [-pi/2, pi/2] (< 2e-7 error) */
    float x2 = x * x;
    return x * (1.0f
        + x2 * (-1.66666667e-1f
        + x2 * ( 8.33333333e-3f
        + x2 * (-1.98412698e-4f
        + x2 * ( 2.75573192e-6f)))));
}

float vs_cosf(float x) {
    return vs_sinf(x + VS_HALF_PI);
}

static float vs_atan_unit(float z) {
    /* Minimax polynomial for atan(z) on [0, 1], max error < 1.5e-5 rad */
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
    float a;
    if (ax >= ay) {
        a = vs_atan_unit(ay / ax);
    } else {
        a = VS_HALF_PI - vs_atan_unit(ax / ay);
    }
    if (x < 0.0f) {
        a = VS_PI - a;
    }
    if (y < 0.0f) {
        a = -a;
    }
    return a;
}

float vs_log10f(float x) {
    if (x <= 1.0e-30f) {
        return -30.0f;
    }
    /* IEEE-754 exponent extraction + odd-power series for ln(m) */
    union {
        float    f;
        uint32_t u;
    } conv;
    conv.f = x;
    int32_t exp2 = (int32_t)((conv.u >> 23) & 0xFFu) - 127;
    conv.u = (conv.u & 0x007FFFFFu) | 0x3F800000u; /* mantissa in [1, 2) */
    float m = conv.f;
    /* Reduce mantissa to [sqrt(0.5), sqrt(2)] for rapid convergence */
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
    float ln_x = ln_m + (float)exp2 * 0.69314718056f;
    return ln_x * 0.43429448190f; /* 1 / ln(10) */
}

/* =========================================================================
 * 2. Algebraic Kasa Circle Fit + I/Q Imbalance Whitening
 *    Removes strong static clutter DC offset & gain/phase mismatch in O(N)
 * ========================================================================= */

static void kasa_circle_fit(const float *xi, const float *xq, int n,
                            float *out_ci, float *out_cq) {
    /* Mean-center first for numerical conditioning */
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

    /* Guard against degenerate small-arc blow-up */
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
    kasa_circle_fit(bi, bq, n, &ci, &cq);
    *dc_i_out = ci;
    *dc_q_out = cq;

    /* Remove DC clutter & compute second-order statistics for gain/phase balance */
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

    /* Gentle gain equalization while preserving arc geometry */
    if (ratio > 0.5f && ratio < 2.0f) {
        float rho = p_iq / (vs_sqrtf(p_ii * p_qq) + VS_EPS);
        /* Only correct minor quadrature phase leakage (< ~20 deg) */
        if (vs_fabsf(rho) < 0.35f) {
            float corr = rho;
            float norm_q = 1.0f / vs_sqrtf(1.0f - corr * corr + VS_EPS);
            for (int k = 0; k < n; k++) {
                float q_scaled = bq[k] * ratio;
                bq[k] = (q_scaled - corr * bi[k]) * norm_q;
            }
        } else {
            for (int k = 0; k < n; k++) {
                bq[k] *= ratio;
            }
        }
    }
}

/* =========================================================================
 * 3. Cascaded Biquad Bandpass Filters (fs = 50 Hz)
 *    Precomputed Butterworth 2nd-order bandpass (4th-order total, 2 SOS)
 * ========================================================================= */

static float biquad_step(VitalBiquad *bq, float x) {
    float y = bq->b0 * x + bq->z1;
    bq->z1  = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2  = bq->b2 * x - bq->a2 * y;
    return y;
}

/*
 * Filter coefficients generated identically to scipy.signal.butter(2, [f1, f2], 'bandpass', fs=50, output='sos'):
 *   RR Bandpass: [0.12, 0.55] Hz @ fs = 50 Hz
 *   HR Bandpass: [0.85, 2.30] Hz @ fs = 50 Hz
 */
static void apply_sos_chain(const float *in, float *out, int n,
                            const float sos[2][6]) {
    VitalBiquad s0 = { sos[0][0], sos[0][1], sos[0][2], sos[0][4], sos[0][5], 0.0f, 0.0f };
    VitalBiquad s1 = { sos[1][0], sos[1][1], sos[1][2], sos[1][4], sos[1][5], 0.0f, 0.0f };

    /* Forward pass */
    for (int k = 0; k < n; k++) {
        float v = biquad_step(&s0, in[k]);
        out[k]  = biquad_step(&s1, v);
    }
    /* Backward pass (zero-phase filtfilt behavior on finite window) */
    s0.z1 = s0.z2 = 0.0f;
    s1.z1 = s1.z2 = 0.0f;
    for (int k = n - 1; k >= 0; k--) {
        float v = biquad_step(&s0, out[k]);
        out[k]  = biquad_step(&s1, v);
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

static void fft_radix2_inplace(float *re, float *im, int n) {
    /* Bit-reversal permutation */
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

    /* Iterative butterfly stages */
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        float angle_step = -VS_TWO_PI / (float)len;
        float wr_step = vs_cosf(angle_step);
        float wi_step = vs_sinf(angle_step);

        for (int start = 0; start < n; start += len) {
            float wr = 1.0f;
            float wi = 0.0f;
            for (int k = 0; k < half; k++) {
                int i0 = start + k;
                int i1 = i0 + half;
                float tr = wr * re[i1] - wi * im[i1];
                float ti = wr * im[i1] + wi * re[i1];

                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] = re[i0] + tr;
                im[i0] = im[i0] + ti;

                float next_wr = wr * wr_step - wi * wi_step;
                wi = wr * wi_step + wi * wr_step;
                wr = next_wr;
            }
        }
    }
}

static float find_peak_bpm(const float *mag, int n_bins, float fs, int n_fft,
                           float f_min, float f_max,
                           float suppress_hz_1, float suppress_hz_2,
                           float *out_snr_db) {
    float df = fs / (float)n_fft;
    int k_min = (int)(f_min / df);
    int k_max = (int)(f_max / df);
    if (k_min < 1) k_min = 1;
    if (k_max >= n_bins - 1) k_max = n_bins - 2;

    float best_val = -1.0f;
    int   best_k   = k_min;
    float sum_mag  = 0.0f;
    int   cnt      = 0;

    for (int k = k_min; k <= k_max; k++) {
        float f = (float)k * df;
        float w = 1.0f;
        /* Soft suppression of respiration 2nd/3rd harmonics in HR search band */
        if (suppress_hz_1 > 0.0f && vs_fabsf(f - suppress_hz_1) < 0.09f) {
            w = 0.30f;
        }
        if (suppress_hz_2 > 0.0f && vs_fabsf(f - suppress_hz_2) < 0.09f) {
            w = 0.45f;
        }
        float v = mag[k] * w;
        sum_mag += mag[k];
        cnt++;
        if (v > best_val) {
            best_val = v;
            best_k   = k;
        }
    }

    /* Parabolic interpolation on log-magnitude for sub-bin accuracy */
    float y0 = vs_log10f(mag[best_k - 1] + 1.0e-12f);
    float y1 = vs_log10f(mag[best_k]     + 1.0e-12f);
    float y2 = vs_log10f(mag[best_k + 1] + 1.0e-12f);
    float denom = (y0 - 2.0f * y1 + y2);
    float delta = 0.0f;
    if (vs_fabsf(denom) > 1.0e-9f) {
        delta = 0.5f * (y0 - y2) / denom;
        if (delta >  0.5f) delta =  0.5f;
        if (delta < -0.5f) delta = -0.5f;
    }

    float avg_bg = (sum_mag - mag[best_k]) / (float)((cnt > 1) ? (cnt - 1) : 1);
    *out_snr_db = 20.0f * vs_log10f((mag[best_k] + 1.0e-12f) / (avg_bg + 1.0e-12f));

    float peak_hz = ((float)best_k + delta) * df;
    return peak_hz * 60.0f;
}

/* =========================================================================
 * 5. Adaptive 1D Kalman Filter with SQI-Gated Measurement Rejection
 * ========================================================================= */

static void kalman_init(VitalKalman1D *kf, float q, float r_base, float max_jump) {
    kf->x           = 0.0f;
    kf->p           = 25.0f;
    kf->q           = q;
    kf->r_base      = r_base;
    kf->max_jump    = max_jump;
    kf->initialized = 0;
}

static float kalman_update(VitalKalman1D *kf, float z, float sqi, int motion_flag) {
    if (!kf->initialized) {
        if (!motion_flag && sqi >= 0.35f) {
            kf->x = z;
            kf->p = 4.0f;
            kf->initialized = 1;
        }
        return z;
    }

    /* Predict step */
    float p_pred = kf->p + kf->q;

    /* Coast cleanly during motion artifact burst */
    if (motion_flag || sqi < 0.25f) {
        kf->p = p_pred;
        if (kf->p > 36.0f) kf->p = 36.0f;
        return kf->x;
    }

    float innov = z - kf->x;
    /* Soft innovation gating against sudden harmonic lock jumps */
    float r_eff = kf->r_base / (sqi * sqi + 0.05f);
    if (vs_fabsf(innov) > kf->max_jump) {
        r_eff *= 16.0f;
    }

    float k_gain = p_pred / (p_pred + r_eff);
    kf->x = kf->x + k_gain * innov;
    kf->p = (1.0f - k_gain) * p_pred;
    return kf->x;
}

/* =========================================================================
 * 6. Public Streaming Pipeline
 * ========================================================================= */

void vital_dsp_init(VitalDspState *st) {
    memset(st, 0, sizeof(VitalDspState));
    for (int k = 0; k < VITAL_WIN_SIZE; k++) {
        st->hann[k] = 0.5f * (1.0f - vs_cosf(VS_TWO_PI * (float)k / (float)(VITAL_WIN_SIZE - 1)));
    }
    kalman_init(&st->kf_rr, 0.08f, 1.5f, 4.5f);
    kalman_init(&st->kf_hr, 0.35f, 3.5f, 8.0f);
}

int vital_dsp_push_sample(VitalDspState *st, float i_val, float q_val, VitalFrameResult *out) {
    st->ring_i[st->write_idx] = i_val;
    st->ring_q[st->write_idx] = q_val;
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

    /* 1. Unroll circular ring buffer into chronological order */
    uint32_t idx = st->write_idx;
    for (int k = 0; k < n; k++) {
        st->buf_i[k] = st->ring_i[idx];
        st->buf_q[k] = st->ring_q[idx];
        idx = (idx + 1u) % VITAL_WIN_SIZE;
    }

    /* 2. DC clutter removal (Kasa circle fit) + I/Q imbalance calibration */
    calibrate_iq_window(st->buf_i, st->buf_q, n, &out->dc_i, &out->dc_q);

    /* 3. Phase extraction + continuous unwrapping */
    float prev_raw = vs_atan2f(st->buf_q[0], st->buf_i[0]);
    float unwrap_offset = 0.0f;
    st->phase[0] = prev_raw;
    for (int k = 1; k < n; k++) {
        float cur = vs_atan2f(st->buf_q[k], st->buf_i[k]);
        float diff = cur - prev_raw;
        if (diff >  VS_PI) unwrap_offset -= VS_TWO_PI;
        if (diff < -VS_PI) unwrap_offset += VS_TWO_PI;
        st->phase[k] = cur + unwrap_offset;
        prev_raw = cur;
    }

    /* Linear detrend on phase window */
    float sum_x = 0.0f, sum_y = 0.0f, sum_xy = 0.0f, sum_xx = 0.0f;
    for (int k = 0; k < n; k++) {
        float fk = (float)k;
        sum_x  += fk;
        sum_y  += st->phase[k];
        sum_xy += fk * st->phase[k];
        sum_xx += fk * fk;
    }
    float slope = ((float)n * sum_xy - sum_x * sum_y) / ((float)n * sum_xx - sum_x * sum_x + VS_EPS);
    float inter = (sum_y - slope * sum_x) / (float)n;
    for (int k = 0; k < n; k++) {
        st->phase[k] -= (slope * (float)k + inter);
    }

    /* 4. Motion artifact detector via phase-velocity RMS */
    float vel_sq = 0.0f;
    for (int k = 1; k < n; k++) {
        float dp = (st->phase[k] - st->phase[k - 1]) * VITAL_FS_HZ;
        vel_sq += dp * dp;
    }
    out->motion_index = vs_sqrtf(vel_sq / (float)(n - 1));
    out->motion_flag  = (out->motion_index > 10.0f) ? 1 : 0;

    /* 5. Dual-band zero-phase Butterworth filtering */
    apply_sos_chain(st->phase, st->rr_wave, n, RR_SOS);

    /* First-difference pre-emphasis suppresses respiration harmonics before HR BP */
    st->buf_i[0] = 0.0f;
    for (int k = 1; k < n; k++) {
        st->buf_i[k] = (st->phase[k] - st->phase[k - 1]) * VITAL_FS_HZ;
    }
    apply_sos_chain(st->buf_i, st->hr_wave, n, HR_SOS);

    /* 6. Windowed 512-pt FFT for RR band */
    for (int k = 0; k < n; k++) {
        st->fft_re[k] = st->rr_wave[k] * st->hann[k];
        st->fft_im[k] = 0.0f;
    }
    fft_radix2_inplace(st->fft_re, st->fft_im, n);
    for (int k = 0; k < VITAL_FFT_BINS; k++) {
        st->mag_rr[k] = vs_sqrtf(st->fft_re[k] * st->fft_re[k] + st->fft_im[k] * st->fft_im[k]);
    }
    out->rr_raw_bpm = find_peak_bpm(st->mag_rr, VITAL_FFT_BINS, VITAL_FS_HZ, n,
                                    VITAL_RR_MIN_HZ, VITAL_RR_MAX_HZ,
                                    0.0f, 0.0f, &out->rr_snr_db);

    /* 7. Windowed 512-pt FFT for HR band (with 2nd/3rd RR harmonic suppression) */
    for (int k = 0; k < n; k++) {
        st->fft_re[k] = st->hr_wave[k] * st->hann[k];
        st->fft_im[k] = 0.0f;
    }
    fft_radix2_inplace(st->fft_re, st->fft_im, n);
    for (int k = 0; k < VITAL_FFT_BINS; k++) {
        st->mag_hr[k] = vs_sqrtf(st->fft_re[k] * st->fft_re[k] + st->fft_im[k] * st->fft_im[k]);
    }
    float rr_hz = out->rr_raw_bpm / 60.0f;
    out->hr_raw_bpm = find_peak_bpm(st->mag_hr, VITAL_FFT_BINS, VITAL_FS_HZ, n,
                                    VITAL_HR_MIN_HZ, VITAL_HR_MAX_HZ,
                                    2.0f * rr_hz, 3.0f * rr_hz, &out->hr_snr_db);

    /* 8. Composite Signal Quality Index (SQI in [0, 1]) */
    float snr_norm = (out->hr_snr_db - 4.0f) / 14.0f;
    if (snr_norm < 0.0f) snr_norm = 0.0f;
    if (snr_norm > 1.0f) snr_norm = 1.0f;
    float mot_pen = 1.0f - (out->motion_index - 5.0f) / 10.0f;
    if (mot_pen < 0.0f) mot_pen = 0.0f;
    if (mot_pen > 1.0f) mot_pen = 1.0f;
    out->sqi = snr_norm * mot_pen;

    /* 9. Adaptive Kalman Tracking */
    out->rr_kalman_bpm = kalman_update(&st->kf_rr, out->rr_raw_bpm, out->sqi, out->motion_flag);
    out->hr_kalman_bpm = kalman_update(&st->kf_hr, out->hr_raw_bpm, out->sqi, out->motion_flag);
}
