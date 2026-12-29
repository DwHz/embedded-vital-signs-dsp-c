#include "vital_dsp.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
static double now_us(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1.0e6 / (double)freq.QuadPart;
}
#else
#include <sys/time.h>
static double now_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1.0e6 + (double)tv.tv_usec;
}
#endif

static VitalDspState g_state; /* Static allocation: zero heap usage */

int main(int argc, char **argv) {
    const char *in_csv  = (argc > 1) ? argv[1] : "data/synthetic_iq_motion.csv";
    const char *out_csv = (argc > 2) ? argv[2] : "outputs/c_trace.csv";

    FILE *fin = fopen(in_csv, "r");
    if (!fin) {
        fprintf(stderr, "[ERROR] Cannot open input CSV: %s\n", in_csv);
        return 1;
    }
    FILE *fout = fopen(out_csv, "w");
    if (!fout) {
        fprintf(stderr, "[ERROR] Cannot open output CSV: %s\n", out_csv);
        fclose(fin);
        return 1;
    }

    vital_dsp_init(&g_state);
    fprintf(fout, "time_s,rr_raw,hr_raw,rr_kf,hr_kf,rr_snr_db,hr_snr_db,motion_idx,sqi,motion_flag,dc_i,dc_q\n");

    char line[256];
    /* Skip header */
    if (!fgets(line, sizeof(line), fin)) {
        fclose(fin);
        fclose(fout);
        return 1;
    }

    uint32_t sample_idx = 0;
    uint32_t frame_cnt  = 0;
    double   total_us   = 0.0;

    while (fgets(line, sizeof(line), fin)) {
        float t_s = 0.0f, i_val = 0.0f, q_val = 0.0f;
        if (sscanf(line, "%f,%f,%f", &t_s, &i_val, &q_val) < 3) {
            continue;
        }
        VitalFrameResult res;
        double t0 = now_us();
        int ready = vital_dsp_push_sample(&g_state, i_val, q_val, &res);
        double t1 = now_us();
        sample_idx++;

        if (ready) {
            total_us += (t1 - t0);
            frame_cnt++;
            fprintf(fout, "%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%d,%.5f,%.5f\n",
                    t_s,
                    res.rr_raw_bpm, res.hr_raw_bpm,
                    res.rr_kalman_bpm, res.hr_kalman_bpm,
                    res.rr_snr_db, res.hr_snr_db,
                    res.motion_index, res.sqi, res.motion_flag,
                    res.dc_i, res.dc_q);
        }
    }

    fclose(fin);
    fclose(fout);

    double avg_us = (frame_cnt > 0) ? (total_us / (double)frame_cnt) : 0.0;
    printf("============================================================\n");
    printf(" Bare-Metal C99 Vital-Signs DSP Benchmark (ZERO libm/malloc)\n");
    printf("============================================================\n");
    printf(" Static State RAM Footprint : %zu bytes (%.2f KB)\n",
           sizeof(VitalDspState), (double)sizeof(VitalDspState) / 1024.0);
    printf(" Samples Processed          : %u (%.1f s @ %.0f Hz)\n",
           sample_idx, (double)sample_idx / VITAL_FS_HZ, VITAL_FS_HZ);
    printf(" Windows Evaluated          : %u\n", frame_cnt);
    printf(" Avg Processing Latency     : %.2f us / window (PC x64)\n", avg_us);
    printf(" Output Trace               : %s\n", out_csv);
    printf("============================================================\n");
    return 0;
}
