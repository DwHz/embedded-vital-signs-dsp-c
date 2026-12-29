#ifndef VITAL_DSP_H
#define VITAL_DSP_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Embedded Vital-Signs DSP Engine v2.0 (Bare-Metal ANSI C99)
 * ----------------------------------------------------------
 * Production-grade radar/RF baseband vital-signs architecture:
 *   - ZERO libm (<math.h>) runtime dependency
 *   - ZERO dynamic heap allocation (malloc-free, caller-owned static state)
 *   - 4-Channel Coherent Maximal Ratio Combining (MRC) with phase alignment
 *   - O(N) Kasa Algebraic Circle-Fit DC clutter & I/Q imbalance calibration
 *   - Adaptive Respiration Harmonic Comb Suppression (2x / 3x / 4x f_RR)
 *   - Online Viterbi Dynamic-Programming Time-Frequency Ridge Tracker
 *   - SQI-Gated 2-State Constant-Velocity Kalman Tracker (motion coasting)
 *   - Companion Zero-FPU Fixed-Point Q15/Q31 benchmark path (`vital_fixed.h`)
 */

#define VITAL_FS_HZ            50.0f
#define VITAL_WIN_SIZE         512
#define VITAL_HOP_SIZE         25
#define VITAL_FFT_BINS         (VITAL_WIN_SIZE / 2)
#define VITAL_MAX_CH           4

#define VITAL_RR_MIN_HZ        0.12f   /*   7.2 BPM */
#define VITAL_RR_MAX_HZ        0.55f   /*  33.0 BPM */
#define VITAL_HR_MIN_HZ        0.85f   /*  51.0 BPM */
#define VITAL_HR_MAX_HZ        2.30f   /* 138.0 BPM */

/* Discrete HR frequency grid for online Viterbi DP ridge tracking (bin 9..24 -> 52.7..140.6 BPM) */
#define VITAL_VITERBI_KMIN     9
#define VITAL_VITERBI_KMAX     24
#define VITAL_VITERBI_STATES   (VITAL_VITERBI_KMAX - VITAL_VITERBI_KMIN + 1)

/* Second-order IIR biquad section (Direct Form II Transposed) */
typedef struct {
    float b0, b1, b2;
    float a1, a2;
    float z1, z2;
} VitalBiquad;

/* 2-State Constant-Velocity Scalar Kalman Filter [rate_bpm, drift_bpm_per_s] */
typedef struct {
    float x;            /* Estimated rate (BPM) */
    float v;            /* Estimated rate drift (BPM/s) */
    float p00, p01, p11;/* 2x2 symmetric error covariance */
    float q_acc;        /* Process drift acceleration noise */
    float r_base;       /* Nominal measurement variance */
    float max_jump;     /* Mahalanobis / hard innovation gate (BPM) */
    int   initialized;
} VitalKalmanCV;

/* Online Forward Viterbi Time-Frequency Ridge Tracker (O(S^2) per frame, S=16) */
typedef struct {
    float score[VITAL_VITERBI_STATES];
    float lambda_trans; /* Transition penalty weight per bin^2 jump */
    int   best_k;       /* Current optimal bin index */
    int   initialized;
} VitalViterbiRidge;

/* Per-frame diagnostic output (updated every VITAL_HOP_SIZE samples = 0.5 s) */
typedef struct {
    float rr_raw_bpm;         /* Unsmoothed FFT respiration rate (BPM) */
    float hr_raw_bpm;         /* Unsmoothed single-frame FFT heart rate (BPM) */
    float hr_viterbi_bpm;     /* DP Viterbi ridge-tracked heart rate (BPM) */
    float rr_kalman_bpm;      /* Kalman-tracked respiration rate (BPM) */
    float hr_kalman_bpm;      /* Final SQI-gated Kalman + Viterbi HR (BPM) */
    float hr_q15_bpm;         /* Companion zero-FPU Q15/Q31 fixed-point HR (BPM) */
    float rr_snr_db;          /* Spectral SNR in RR band (dB) */
    float hr_snr_db;          /* Spectral SNR in HR band after 4ch MRC (dB) */
    float single_ch0_snr_db;  /* Baseline Ch0-only HR SNR (dB) to measure MRC gain */
    float mrc_gain_db;        /* Realized multi-channel coherent fusion SNR gain (dB) */
    float motion_index;       /* Phase-velocity RMS burst metric (rad/s) */
    float sqi;                /* Composite Signal Quality Index in [0.0, 1.0] */
    int   motion_flag;        /* 1 if motion artifact burst detected, else 0 */
    float dc_i;               /* Estimated clutter DC center (Ch0 I) */
    float dc_q;               /* Estimated clutter DC center (Ch0 Q) */
    float ch_weights[VITAL_MAX_CH]; /* Normalized MRC channel fusion weights */
} VitalFrameResult;

/* Caller-owned static engine state (zero heap allocation, ~34 KB for 4-RX MIMO!) */
typedef struct {
    int num_channels;

    /* Circular multi-channel I/Q ring buffers */
    float ring_i[VITAL_MAX_CH][VITAL_WIN_SIZE];
    float ring_q[VITAL_MAX_CH][VITAL_WIN_SIZE];
    uint32_t write_idx;
    uint32_t sample_count;

    /* Deterministic scratch buffers (reused across channels & stages) */
    float buf_i[VITAL_WIN_SIZE];
    float buf_q[VITAL_WIN_SIZE];
    float phase_ch[VITAL_WIN_SIZE];
    float phase_fused[VITAL_WIN_SIZE];
    float phase_ch0[VITAL_WIN_SIZE];
    float rr_wave[VITAL_WIN_SIZE];
    float hr_wave[VITAL_WIN_SIZE];
    float fft_re[VITAL_WIN_SIZE];
    float fft_im[VITAL_WIN_SIZE];
    float mag_rr[VITAL_FFT_BINS];
    float mag_hr[VITAL_FFT_BINS];
    float mag_ch0_hr[VITAL_FFT_BINS];

    /* Precomputed Hann window */
    float hann[VITAL_WIN_SIZE];

    /* Trackers */
    VitalViterbiRidge viterbi_hr;
    VitalKalmanCV     kf_rr;
    VitalKalmanCV     kf_hr;
} VitalDspState;

/* Self-contained zero-libm math primitives (verified in unit tests) */
float vs_fabsf(float x);
float vs_sqrtf(float x);
float vs_sinf(float x);
float vs_cosf(float x);
float vs_atan2f(float y, float x);
float vs_log10f(float x);

/* Exposed low-level building blocks for unit testing */
void vs_kasa_circle_fit(const float *xi, const float *xq, int n,
                        float *out_ci, float *out_cq);
void vs_fft_radix2_inplace(float *re, float *im, int n);

/* Engine lifecycle & streaming API */
void vital_dsp_init(VitalDspState *st, int num_channels);

/* Push 1-channel sample (convenience wrapper around multichannel API) */
int vital_dsp_push_sample(VitalDspState *st, float i_val, float q_val, VitalFrameResult *out);

/* Push N-channel simultaneous RX I/Q sample (1 <= num_channels <= VITAL_MAX_CH) */
int vital_dsp_push_multich(VitalDspState *st, const float *i_vals, const float *q_vals,
                           VitalFrameResult *out);

/* Process the current 512-sample window directly */
void vital_dsp_process_window(VitalDspState *st, VitalFrameResult *out);

#ifdef __cplusplus
}
#endif

#endif /* VITAL_DSP_H */
