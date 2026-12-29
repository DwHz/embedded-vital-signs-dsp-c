#ifndef VITAL_DSP_H
#define VITAL_DSP_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Embedded Vital Signs DSP Engine (Bare-Metal ANSI C99)
 * -----------------------------------------------------
 * - ZERO libm (<math.h>) runtime dependency
 * - ZERO dynamic memory allocation (malloc-free)
 * - Fixed static/caller-owned state footprint (< 24 KB RAM)
 *
 * Target: Non-contact RF/Radar baseband I/Q vital-signs extraction
 *         (Respiration Rate & Heart Rate with motion-artifact gating).
 */

#define VITAL_FS_HZ            50.0f
#define VITAL_WIN_SIZE         512
#define VITAL_HOP_SIZE         25
#define VITAL_FFT_BINS         (VITAL_WIN_SIZE / 2)

#define VITAL_RR_MIN_HZ        0.12f   /*  7.2 BPM */
#define VITAL_RR_MAX_HZ        0.55f   /* 33.0 BPM */
#define VITAL_HR_MIN_HZ        0.85f   /* 51.0 BPM */
#define VITAL_HR_MAX_HZ        2.30f   /* 138.0 BPM */

/* Second-order IIR biquad section (Direct Form II Transposed) */
typedef struct {
    float b0, b1, b2;
    float a1, a2;
    float z1, z2;
} VitalBiquad;

/* 1D Adaptive Scalar Kalman Filter with innovation gating */
typedef struct {
    float x;            /* Estimated BPM */
    float p;            /* Error covariance */
    float q;            /* Process noise variance */
    float r_base;       /* Nominal measurement noise variance */
    float max_jump;     /* Innovation gate threshold (BPM) */
    int   initialized;
} VitalKalman1D;

/* Per-frame diagnostic output (updated every VITAL_HOP_SIZE samples) */
typedef struct {
    float rr_raw_bpm;       /* Unsmoothed FFT respiration rate (BPM) */
    float hr_raw_bpm;       /* Unsmoothed FFT heart rate (BPM) */
    float rr_kalman_bpm;    /* Kalman-tracked respiration rate (BPM) */
    float hr_kalman_bpm;    /* Kalman-tracked heart rate (BPM) */
    float rr_snr_db;        /* Spectral peak-to-median SNR in RR band (dB) */
    float hr_snr_db;        /* Spectral peak-to-median SNR in HR band (dB) */
    float motion_index;     /* Phase-velocity burst metric (rad/s RMS) */
    float sqi;              /* Signal Quality Index in [0.0, 1.0] */
    int   motion_flag;      /* 1 if motion artifact burst detected, else 0 */
    float dc_i;             /* Estimated clutter DC offset (I) */
    float dc_q;             /* Estimated clutter DC offset (Q) */
} VitalFrameResult;

/* Caller-owned engine state (~21 KB total, zero heap allocation) */
typedef struct {
    /* Circular I/Q ring buffers */
    float ring_i[VITAL_WIN_SIZE];
    float ring_q[VITAL_WIN_SIZE];
    uint32_t write_idx;
    uint32_t sample_count;

    /* Scratch buffers for deterministic single-thread processing */
    float buf_i[VITAL_WIN_SIZE];
    float buf_q[VITAL_WIN_SIZE];
    float phase[VITAL_WIN_SIZE];
    float rr_wave[VITAL_WIN_SIZE];
    float hr_wave[VITAL_WIN_SIZE];
    float fft_re[VITAL_WIN_SIZE];
    float fft_im[VITAL_WIN_SIZE];
    float mag_rr[VITAL_FFT_BINS];
    float mag_hr[VITAL_FFT_BINS];

    /* Precomputed Hann window */
    float hann[VITAL_WIN_SIZE];

    /* Trackers */
    VitalKalman1D kf_rr;
    VitalKalman1D kf_hr;
} VitalDspState;

/* Self-contained zero-libm math primitives (exposed for unit verification) */
float vs_fabsf(float x);
float vs_sqrtf(float x);
float vs_sinf(float x);
float vs_cosf(float x);
float vs_atan2f(float y, float x);
float vs_log10f(float x);

/* Engine lifecycle and streaming API */
void vital_dsp_init(VitalDspState *st);

/*
 * Push one raw I/Q baseband sample into the streaming ring buffer.
 * Returns 1 when a new window frame has been processed and `out` is populated,
 * or 0 while accumulating samples between hops.
 */
int vital_dsp_push_sample(VitalDspState *st, float i_val, float q_val, VitalFrameResult *out);

/* Process the current 512-sample window directly (useful for offline benchmarks) */
void vital_dsp_process_window(VitalDspState *st, VitalFrameResult *out);

#ifdef __cplusplus
}
#endif

#endif /* VITAL_DSP_H */
