/*
 * Automated Bare-Metal C99 Unit Test Suite (tests/test_vital_dsp.c)
 * Verifies:
 *   1. Zero-libm math primitives vs <math.h> (sqrtf, sinf, cosf, atan2f, log10f)
 *   2. Kasa algebraic circle-fit accuracy on partial arcs (150 deg)
 *   3. Radix-2 float32 FFT Parseval energy conservation & tone bin accuracy
 *   4. Fixed-point Q15/Q31 saturation guards & Q15 FFT tone detection
 *   5. 4-Channel Coherent MRC fusion SNR gain over single noisy channel
 */

#include "vital_dsp.h"
#include "vital_fixed.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_MSG(cond, msg) do { \
    if (cond) { \
        g_pass++; \
        printf("  [PASS] %s\n", (msg)); \
    } else { \
        g_fail++; \
        printf("  [FAIL] %s\n", (msg)); \
    } \
} while (0)

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
        printf("  [PASS] " fmt "\n", __VA_ARGS__); \
    } else { \
        g_fail++; \
        printf("  [FAIL] " fmt "\n", __VA_ARGS__); \
    } \
} while (0)

static void test_zero_libm_math(void) {
    printf("\n[1/5] Zero-libm Math Kernel Precision vs <math.h>:\n");
    float max_sqrt = 0.0f, max_sin = 0.0f, max_cos = 0.0f, max_atan2 = 0.0f, max_log10 = 0.0f;

    for (int i = 1; i <= 1000; i++) {
        float x = (float)i * 0.037f;
        float e = fabsf(vs_sqrtf(x) - sqrtf(x)) / (sqrtf(x) + 1e-9f);
        if (e > max_sqrt) max_sqrt = e;

        float l = fabsf(vs_log10f(x) - log10f(x));
        if (l > max_log10) max_log10 = l;
    }
    for (int i = -500; i <= 500; i++) {
        float ang = (float)i * 0.025f;
        float es = fabsf(vs_sinf(ang) - sinf(ang));
        float ec = fabsf(vs_cosf(ang) - cosf(ang));
        if (es > max_sin) max_sin = es;
        if (ec > max_cos) max_cos = ec;

        float y = sinf(ang) * 2.3f;
        float x = cosf(ang) * 2.3f;
        float ea = fabsf(vs_atan2f(y, x) - atan2f(y, x));
        if (ea > max_atan2) max_atan2 = ea;
    }

    CHECK(max_sqrt  < 1.0e-6f, "vs_sqrtf  max rel err = %.2e (< 1e-6)", max_sqrt);
    CHECK(max_sin   < 2.0e-6f, "vs_sinf   max abs err = %.2e (< 2e-6)", max_sin);
    CHECK(max_cos   < 2.0e-6f, "vs_cosf   max abs err = %.2e (< 2e-6)", max_cos);
    CHECK(max_atan2 < 2.0e-5f, "vs_atan2f max abs err = %.2e rad (< 2e-5)", max_atan2);
    CHECK(max_log10 < 1.0e-5f, "vs_log10f max abs err = %.2e (< 1e-5)", max_log10);
}

static void test_kasa_circle_fit(void) {
    printf("\n[2/5] Kasa Algebraic Circle-Fit on Partial Arc (140 deg):\n");
    float xi[256], xq[256];
    const float true_ci = 1.65f, true_cq = -1.12f, rad = 0.48f;
    for (int k = 0; k < 256; k++) {
        float th = -0.3f + 2.44f * ((float)k / 255.0f); /* 140 deg arc */
        xi[k] = true_ci + rad * cosf(th);
        xq[k] = true_cq + rad * sinf(th);
    }
    float ci = 0.0f, cq = 0.0f;
    vs_kasa_circle_fit(xi, xq, 256, &ci, &cq);
    float err = hypotf(ci - true_ci, cq - true_cq);
    CHECK(err < 1.0e-4f, "Recovered clutter center (%.4f, %.4f), err = %.2e", ci, cq, err);
}

static void test_fft_parseval(void) {
    printf("\n[3/5] 512-pt Radix-2 Zero-libm FFT Parseval & Bin Accuracy:\n");
    float re[VITAL_WIN_SIZE], im[VITAL_WIN_SIZE];
    float e_time = 0.0f;
    const int target_bin = 17;
    for (int k = 0; k < VITAL_WIN_SIZE; k++) {
        re[k] = cosf(2.0f * 3.14159265f * (float)target_bin * (float)k / (float)VITAL_WIN_SIZE);
        im[k] = 0.0f;
        e_time += re[k] * re[k];
    }
    vs_fft_radix2_inplace(re, im, VITAL_WIN_SIZE);
    float e_freq = 0.0f;
    int peak_k = 0;
    float peak_m = -1.0f;
    for (int k = 0; k < VITAL_WIN_SIZE; k++) {
        float m2 = re[k] * re[k] + im[k] * im[k];
        e_freq += m2;
        if (k < VITAL_WIN_SIZE / 2 && m2 > peak_m) {
            peak_m = m2;
            peak_k = k;
        }
    }
    e_freq /= (float)VITAL_WIN_SIZE;
    float rel = fabsf(e_time - e_freq) / e_time;
    CHECK(peak_k == target_bin, "Peak detected at exact bin %d", peak_k);
    CHECK(rel < 1.0e-5f, "Parseval energy rel err = %.2e (< 1e-5)", rel);
}

static void test_fixed_q15_kernel(void) {
    printf("\n[4/5] Zero-FPU Q15/Q31 Saturating Math & Q15 FFT:\n");
    CHECK_MSG(vs_sat16(50000) == 32767 && vs_sat16(-50000) == -32768, "Q15 saturation bounds verified");
    CHECK_MSG(vs_isqrt64(100000000ULL) == 10000u, "64-bit integer sqrt exact");

    q15_t re[VITAL_WIN_SIZE], im[VITAL_WIN_SIZE];
    const int target_bin = 13;
    for (int k = 0; k < VITAL_WIN_SIZE; k++) {
        float v = 0.85f * cosf(2.0f * 3.14159265f * (float)target_bin * (float)k / (float)VITAL_WIN_SIZE);
        re[k] = vs_float_to_q15(v);
        im[k] = 0;
    }
    vs_fft_q15_inplace(re, im, VITAL_WIN_SIZE);
    int peak_k = 0;
    uint64_t peak_p = 0;
    for (int k = 1; k < VITAL_WIN_SIZE / 2; k++) {
        uint64_t p = (uint64_t)((int64_t)re[k] * re[k] + (int64_t)im[k] * im[k]);
        if (p > peak_p) { peak_p = p; peak_k = k; }
    }
    CHECK(peak_k == target_bin, "Zero-FPU Q15 FFT peak detected at exact bin %d", peak_k);
}

static void test_multich_mrc_gain(void) {
    printf("\n[5/5] 4-Channel Coherent MRC Fusion Gain & Static RAM Guard:\n");
    static VitalDspState st;
    vital_dsp_init(&st, 4);
    size_t ram_bytes = sizeof(VitalDspState);
    CHECK(ram_bytes < 40960u, "Static 4-RX RAM footprint = %zu bytes (< 40 KB)", ram_bytes);

    /* Deterministic LCG noise across 4 channels (Ch0 noisier, coherent 75 BPM HR) */
    uint32_t seed = 1234567u;
    VitalFrameResult res;
    memset(&res, 0, sizeof(res));
    int got_frame = 0;
    const float ch_noise[4] = { 0.42f, 0.22f, 0.30f, 0.22f };
    for (int n = 0; n < VITAL_WIN_SIZE; n++) {
        float t = (float)n / VITAL_FS_HZ;
        float phi = 1.6f * sinf(2.0f * 3.14159265f * 0.27f * t)
                  + 0.28f * sinf(2.0f * 3.14159265f * 1.25f * t);
        float iv[4], qv[4];
        for (int ch = 0; ch < 4; ch++) {
            float ch_phi = phi + 0.7f * (float)ch;
            seed = seed * 1664525u + 1013904223u;
            float n1 = ((float)(seed >> 8) / 16777216.0f - 0.5f) * ch_noise[ch];
            seed = seed * 1664525u + 1013904223u;
            float n2 = ((float)(seed >> 8) / 16777216.0f - 0.5f) * ch_noise[ch];
            iv[ch] = 1.2f + 0.5f * cosf(ch_phi) + n1;
            qv[ch] = -0.8f + 0.5f * sinf(ch_phi) + n2;
        }
        if (vital_dsp_push_multich(&st, iv, qv, &res)) got_frame = 1;
    }
    CHECK_MSG(got_frame == 1, "4-RX streaming window processed cleanly");
    CHECK(fabsf(res.hr_raw_bpm - 75.0f) < 1.5f, "4-RX MRC HR = %.2f BPM (true 75.0 BPM)", res.hr_raw_bpm);
    CHECK(res.mrc_gain_db > 2.0f, "4-RX MRC SNR gain = %+.2f dB (> +2.0 dB over Ch0)", res.mrc_gain_db);
}

int main(void) {
    printf("==========================================================\n");
    printf(" Running Bare-Metal C99 Vital-Signs DSP Unit Test Suite\n");
    printf("==========================================================\n");
    test_zero_libm_math();
    test_kasa_circle_fit();
    test_fft_parseval();
    test_fixed_q15_kernel();
    test_multich_mrc_gain();
    printf("\n==========================================================\n");
    printf(" Summary: %d PASSED, %d FAILED\n", g_pass, g_fail);
    printf("==========================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
