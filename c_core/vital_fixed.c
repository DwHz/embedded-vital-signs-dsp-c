#include "vital_fixed.h"
#include "vital_dsp.h"

/* =========================================================================
 * Fixed-Point Q15 / Q31 Conversion & Saturating Helpers
 * ========================================================================= */

q15_t vs_float_to_q15(float x) {
    if (x >=  0.99996948f) return  32767;
    if (x <= -1.0f)        return -32768;
    float scaled = x * 32768.0f;
    return vs_sat16((int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f)));
}

float vs_q15_to_float(q15_t x) {
    return (float)x / 32768.0f;
}

q31_t vs_float_to_q29(float x) {
    double scaled = (double)x * 536870912.0; /* 2^29 */
    if (scaled >  2147483647.0) return  2147483647;
    if (scaled < -2147483648.0) return (-2147483647 - 1);
    return (q31_t)(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
}

uint32_t vs_isqrt64(uint64_t x) {
    uint64_t res = 0;
    uint64_t bit = (uint64_t)1u << 62;
    while (bit > x) {
        bit >>= 2;
    }
    while (bit != 0) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (uint32_t)res;
}

/* =========================================================================
 * Q31 Direct-Form-II Transposed Biquad (Q2.29 Coefficients, 64-bit MAC)
 * ========================================================================= */

static q31_t biquad_q31_step(VitalBiquadQ31 *bq, q31_t x) {
    /* All products are Q31 * Q29 = Q60 -> shift right by 29 to restore Q31 */
    int64_t acc = ((int64_t)bq->b0 * (int64_t)x + (1LL << 28)) >> 29;
    q31_t y = vs_sat32(acc + (int64_t)bq->z1);

    int64_t nz1 = (((int64_t)bq->b1 * (int64_t)x - (int64_t)bq->a1 * (int64_t)y + (1LL << 28)) >> 29)
                  + (int64_t)bq->z2;
    int64_t nz2 = (((int64_t)bq->b2 * (int64_t)x - (int64_t)bq->a2 * (int64_t)y + (1LL << 28)) >> 29);

    bq->z1 = vs_sat32(nz1);
    bq->z2 = vs_sat32(nz2);
    return y;
}

void vs_sos_q31_zero_phase(const q31_t *in, q31_t *out, int n,
                           const q31_t sos_q29[2][6]) {
    VitalBiquadQ31 s0 = { sos_q29[0][0], sos_q29[0][1], sos_q29[0][2], sos_q29[0][4], sos_q29[0][5], 0, 0 };
    VitalBiquadQ31 s1 = { sos_q29[1][0], sos_q29[1][1], sos_q29[1][2], sos_q29[1][4], sos_q29[1][5], 0, 0 };

    for (int k = 0; k < n; k++) {
        q31_t v = biquad_q31_step(&s0, in[k]);
        out[k]  = biquad_q31_step(&s1, v);
    }

    s0.z1 = s0.z2 = 0;
    s1.z1 = s1.z2 = 0;
    for (int k = n - 1; k >= 0; k--) {
        q31_t v = biquad_q31_step(&s0, out[k]);
        out[k]  = biquad_q31_step(&s1, v);
    }
}

/* =========================================================================
 * Integer-Only Radix-2 Q15 FFT (N <= 512, 1/2 Scaling per Stage)
 * ========================================================================= */

static q15_t g_twiddle_cos[VITAL_WIN_SIZE / 2];
static q15_t g_twiddle_sin[VITAL_WIN_SIZE / 2];
static int   g_twiddle_ready = 0;

static void init_q15_twiddles(void) {
    if (g_twiddle_ready) return;
    const float two_pi = 6.28318530717958647692f;
    for (int k = 0; k < VITAL_WIN_SIZE / 2; k++) {
        float ang = -two_pi * (float)k / (float)VITAL_WIN_SIZE;
        g_twiddle_cos[k] = vs_float_to_q15(vs_cosf(ang));
        g_twiddle_sin[k] = vs_float_to_q15(vs_sinf(ang));
    }
    g_twiddle_ready = 1;
}

void vs_fft_q15_inplace(q15_t *re, q15_t *im, int n) {
    init_q15_twiddles();

    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 0; i < n; i++) {
        if (i < j) {
            q15_t tr = re[i]; re[i] = re[j]; re[j] = tr;
            q15_t ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
        int m = n >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }

    /* Butterfly stages with deterministic right-shift by 1 to prevent Q15 overflow */
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int stride = VITAL_WIN_SIZE / len;

        for (int start = 0; start < n; start += len) {
            for (int k = 0; k < half; k++) {
                int i0 = start + k;
                int i1 = i0 + half;
                int tw = k * stride;
                int32_t wr = (int32_t)g_twiddle_cos[tw];
                int32_t wi = (int32_t)g_twiddle_sin[tw];

                int32_t r1 = (int32_t)re[i1];
                int32_t m1 = (int32_t)im[i1];

                int32_t tr = (wr * r1 - wi * m1 + (1 << 14)) >> 15;
                int32_t ti = (wr * m1 + wi * r1 + (1 << 14)) >> 15;

                int32_t r0 = (int32_t)re[i0];
                int32_t m0 = (int32_t)im[i0];

                re[i0] = vs_sat16((r0 + tr) >> 1);
                im[i0] = vs_sat16((m0 + ti) >> 1);
                re[i1] = vs_sat16((r0 - tr) >> 1);
                im[i1] = vs_sat16((m0 - ti) >> 1);
            }
        }
    }
}
