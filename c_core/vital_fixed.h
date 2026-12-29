#ifndef VITAL_FIXED_H
#define VITAL_FIXED_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Zero-FPU Fixed-Point Q15 / Q31 DSP Kernel (ANSI C99)
 * ----------------------------------------------------
 * Targeted at low-cost MCUs without hardware FPU (Cortex-M0/M0+/M3, RISC-V RV32IM).
 * Uses deterministic saturating integer arithmetic only (zero float, zero libm).
 */

typedef int16_t q15_t;
typedef int32_t q31_t;

typedef struct {
    /* Q2.29 biquad coefficients (allows |a1| up to ~2.0 without overflow) */
    q31_t b0, b1, b2;
    q31_t a1, a2;
    q31_t z1, z2;
} VitalBiquadQ31;

static inline q15_t vs_sat16(int32_t x) {
    if (x >  32767) return  32767;
    if (x < -32768) return -32768;
    return (q15_t)x;
}

static inline q31_t vs_sat32(int64_t x) {
    if (x >  2147483647LL) return  2147483647;
    if (x < -2147483648LL) return (-2147483647 - 1);
    return (q31_t)x;
}

/* Convert float <-> Q15 / Q29 (used only at host testbench boundaries) */
q15_t vs_float_to_q15(float x);
float vs_q15_to_float(q15_t x);
q31_t vs_float_to_q29(float x);

/* Saturating Q31 (Q2.29 coeff) cascaded 2nd-order SOS filter (zero-phase fwd+bwd) */
void vs_sos_q31_zero_phase(const q31_t *in, q31_t *out, int n,
                           const q31_t sos_q29[2][6]);

/*
 * In-place Radix-2 Fixed-Point Q15 FFT with per-stage 1/2 scaling (block floating-point
 * overflow guard). Uses integer Q15 twiddle table; zero floating-point ops inside loop.
 */
void vs_fft_q15_inplace(q15_t *re, q15_t *im, int n);

/* Integer square root for 64-bit magnitude: floor(sqrt(x)) */
uint32_t vs_isqrt64(uint64_t x);

#ifdef __cplusplus
}
#endif

#endif /* VITAL_FIXED_H */
