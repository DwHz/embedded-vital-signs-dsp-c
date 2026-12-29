#include "vital_dsp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_us(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1.0e6 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_us(void) {
    return (double)clock() * 1.0e6 / (double)CLOCKS_PER_SEC;
}
#endif

static VitalDspState g_state; /* Static allocation: zero heap usage */

int main(int argc, char **argv) {
    const char *in_csv  = (argc > 1) ? argv[1] : "data/synthetic_4ch_iq_motion.csv";
    const char *out_csv = (argc > 2) ? argv[2] : "outputs/c_trace_v2.csv";
    int nch             = (argc > 3) ? atoi(argv[3]) : 4;
    if (nch < 1) nch = 1;
    if (nch > VITAL_MAX_CH) nch = VITAL_MAX_CH;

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

    vital_dsp_init(&g_state, nch);
    fprintf(fout,
            "time_s,rr_raw,hr_raw,hr_viterbi,rr_kf,hr_kf,hr_q15,"
            "rr_snr_db,hr_snr_db,ch0_snr_db,mrc_gain_db,motion_idx,sqi,motion_flag,dc_i,dc_q\n");

    char line[512];
    if (!fgets(line, sizeof(line), fin)) {
        fclose(fin);
        fclose(fout);
        return 1;
    }

    uint32_t sample_idx = 0;
    uint32_t frame_cnt  = 0;
    double   total_us   = 0.0;
    double   sum_mrc_db = 0.0;
    uint32_t steady_cnt = 0;

    while (fgets(line, sizeof(line), fin)) {
        float vals[1 + 2 * VITAL_MAX_CH];
        char *p = line;
        int parsed = 0;
        for (int k = 0; k < 1 + 2 * nch; k++) {
            char *endp = NULL;
            vals[k] = strtof(p, &endp);
            if (endp == p) break;
            parsed++;
            if (*endp == ',') p = endp + 1;
            else p = endp;
        }
        if (parsed < 1 + 2 * nch) continue;

        float t_s = vals[0];
        float iv[VITAL_MAX_CH], qv[VITAL_MAX_CH];
        for (int ch = 0; ch < nch; ch++) {
            iv[ch] = vals[1 + 2 * ch];
            qv[ch] = vals[2 + 2 * ch];
        }

        VitalFrameResult res;
        memset(&res, 0, sizeof(res));
        double t0 = now_us();
        int ready = vital_dsp_push_multich(&g_state, iv, qv, &res);
        double t1 = now_us();
        sample_idx++;

        if (ready) {
            total_us += (t1 - t0);
            frame_cnt++;
            if (!res.motion_flag) {
                sum_mrc_db += res.mrc_gain_db;
                steady_cnt++;
            }
            fprintf(fout,
                    "%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%d,%.5f,%.5f\n",
                    t_s,
                    res.rr_raw_bpm, res.hr_raw_bpm, res.hr_viterbi_bpm,
                    res.rr_kalman_bpm, res.hr_kalman_bpm, res.hr_q15_bpm,
                    res.rr_snr_db, res.hr_snr_db, res.single_ch0_snr_db, res.mrc_gain_db,
                    res.motion_index, res.sqi, res.motion_flag,
                    res.dc_i, res.dc_q);
        }
    }

    fclose(fin);
    fclose(fout);

    double avg_us = (frame_cnt > 0) ? (total_us / (double)frame_cnt) : 0.0;
    double avg_mrc = (steady_cnt > 0) ? (sum_mrc_db / (double)steady_cnt) : 0.0;
    printf("==================================================================\n");
    printf(" Bare-Metal C99 Vital-Signs DSP v2.0 (%d-RX MRC | ZERO libm/malloc)\n", nch);
    printf("==================================================================\n");
    printf(" Static State RAM Footprint : %zu bytes (%.2f KB)\n",
           sizeof(VitalDspState), (double)sizeof(VitalDspState) / 1024.0);
    printf(" Samples Processed          : %u (%.1f s @ %.0f Hz)\n",
           sample_idx, (double)sample_idx / VITAL_FS_HZ, VITAL_FS_HZ);
    printf(" Windows Evaluated          : %u\n", frame_cnt);
    printf(" Avg Processing Latency     : %.2f us / window (PC x64)\n", avg_us);
    if (nch > 1) {
        printf(" Avg 4-RX MRC SNR Gain      : %+.2f dB over Single Channel\n", avg_mrc);
    }
    printf(" Output Trace               : %s\n", out_csv);
    printf("==================================================================\n");
    return 0;
}
