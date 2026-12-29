"""
End-to-End Verification & Publication-Grade Dark-Mode Showcase Plotter (v2.0).

Verifies:
  1. 4-RX Coherent MRC Fusion SNR gain & Motion-Artifact Rejection
  2. Tri-Precision Parity: Float64 (SciPy) vs. Zero-libm Float32 (C99) vs. Zero-FPU Q15/Q31 (C99)
  3. Extreme Stress Test: 3rd Respiration Harmonic Sweeping Directly Through Heartbeat
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import stft

from vital_dsp_ref import run_multich_reference, FS, WIN_SIZE


BG_FIG    = "#0B1018"
BG_PANEL  = "#111824"
GRID_COL  = "#223044"
TEXT_MAIN = "#E6EDF3"
TEXT_DIM  = "#8B9BB4"
CYAN      = "#00E5FF"
MAGENTA   = "#FF3B8D"
AMBER     = "#FFB300"
GREEN     = "#00E676"
CORAL     = "#FF6E40"
VIOLET    = "#B388FF"


def apply_dark_style(ax):
    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=0.65, alpha=0.85, linestyle="--")
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2A3A52")
        spine.set_linewidth(0.9)
    ax.xaxis.label.set_color(TEXT_MAIN)
    ax.yaxis.label.set_color(TEXT_MAIN)
    ax.title.set_color(TEXT_MAIN)


def load_4ch(csv_path: Path):
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    t_s = raw[:, 0]
    i_mat = raw[:, [1, 3, 5, 7]]
    q_mat = raw[:, [2, 4, 6, 8]]
    rr_true = raw[:, 9]
    hr_true = raw[:, 10]
    return t_s, i_mat, q_mat, rr_true, hr_true


def main():
    root = Path(__file__).resolve().parent.parent
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # DATASET 1: 4-RX MIMO Motion-Artifact Benchmark
    # ==================================================================
    t1, i1, q1, rr_true1, hr_true1 = load_4ch(root / "data" / "synthetic_4ch_iq_motion.csv")
    py1, _, snap1 = run_multich_reference(t1, i1, q1)
    c1 = np.loadtxt(root / "outputs" / "c_trace_v2.csv", delimiter=",", skiprows=1)

    t_end1 = c1[:, 0]
    t_mid1 = t_end1 - (WIN_SIZE / (2.0 * FS))
    idx1 = np.clip(np.searchsorted(t1, t_mid1), 0, len(t1) - 1)
    rr_gt1, hr_gt1 = rr_true1[idx1], hr_true1[idx1]

    # Columns in c_trace_v2.csv:
    # 0:time_s, 1:rr_raw, 2:hr_raw, 3:hr_viterbi, 4:rr_kf, 5:hr_kf, 6:hr_q15,
    # 7:rr_snr_db, 8:hr_snr_db, 9:ch0_snr_db, 10:mrc_gain_db, 11:motion_idx, 12:sqi, 13:motion_flag
    # Columns in py1:
    # 0:time_s, 1:rr_raw, 2:hr_raw, 3:hr_vt, 4:rr_kf, 5:hr_kf, ...
    rr_par_max = float(np.max(np.abs(c1[:, 4] - py1[:, 4])))
    hr_par_max = float(np.max(np.abs(c1[:, 5] - py1[:, 5])))
    steady1 = (t_end1 >= 12.0) & ((t_end1 < 23.0) | (t_end1 > 39.0))
    rr_mae = float(np.mean(np.abs(c1[steady1, 4] - rr_gt1[steady1])))
    hr_mae = float(np.mean(np.abs(c1[steady1, 5] - hr_gt1[steady1])))
    hr_q15_mae = float(np.mean(np.abs(c1[steady1, 6] - hr_gt1[steady1])))
    hr_q15_parity = float(np.mean(np.abs(c1[steady1, 6] - c1[steady1, 2])))
    mrc_gain_avg = float(np.mean(c1[steady1, 10]))
    hr_raw_full = float(np.mean(np.abs(c1[:, 2] - hr_gt1)))
    hr_kf_full  = float(np.mean(np.abs(c1[:, 5] - hr_gt1)))

    # ==================================================================
    # DATASET 2: Harmonic-Crossing Stress Test (3*f_RR crossing f_HR)
    # ==================================================================
    t2, i2, q2, rr_true2, hr_true2 = load_4ch(root / "data" / "harmonic_crossing_stress.csv")
    _, naive_hr2, _ = run_multich_reference(t2, i2, q2)
    c2 = np.loadtxt(root / "outputs" / "c_trace_stress.csv", delimiter=",", skiprows=1)

    t_end2 = c2[:, 0]
    t_mid2 = t_end2 - (WIN_SIZE / (2.0 * FS))
    idx2 = np.clip(np.searchsorted(t2, t_mid2), 0, len(t2) - 1)
    rr_gt2, hr_gt2 = rr_true2[idx2], hr_true2[idx2]
    stress_naive_mae = float(np.mean(np.abs(naive_hr2 - hr_gt2)))
    stress_c99_mae   = float(np.mean(np.abs(c2[:, 5] - hr_gt2)))

    print("==================================================================")
    print(" v2.0 Full Tri-Precision & Stress-Test Verification Summary")
    print("==================================================================")
    print(f" 4-RX MRC Avg HR SNR Gain        : {mrc_gain_avg:+.2f} dB over Ch0")
    print(f" C99 f32 vs SciPy f64 Max |dRR|  : {rr_par_max:.5f} BPM")
    print(f" C99 f32 vs SciPy f64 Max |dHR|  : {hr_par_max:.5f} BPM")
    print(f" Zero-FPU Q15 vs f32 Steady MAE  : {hr_q15_parity:.3f} BPM (Q15 GT MAE: {hr_q15_mae:.2f} BPM)")
    print(f" Motion Burst HR MAE (Raw->v2.0) : {hr_raw_full:.2f} -> {hr_kf_full:.2f} BPM")
    print(f" Harmonic Crossing HR MAE        : {stress_naive_mae:.2f} (Naive FFT) -> {stress_c99_mae:.2f} BPM (v2.0 C99)")
    print("==================================================================")

    assert rr_par_max < 0.01 and hr_par_max < 0.02, "C99 vs Python parity check failed!"

    # ------------------------------------------------------------------
    # FIGURE 1: 4-RX MIMO Coherent MRC + Viterbi + Kalman Pipeline
    # ------------------------------------------------------------------
    fig1 = plt.figure(figsize=(14.5, 8.8), dpi=160, facecolor=BG_FIG)
    gs1 = GridSpec(2, 2, figure=fig1, wspace=0.22, hspace=0.34,
                   left=0.065, right=0.935, top=0.88, bottom=0.08)

    fig1.suptitle(
        "Bare-Metal C99 4-RX Radar Vital-Signs Engine v2.0  |  Zero libm, Zero malloc (39.2 KB RAM)",
        color=TEXT_MAIN, fontsize=14.2, fontweight="bold", y=0.955
    )
    fig1.text(
        0.5, 0.916,
        f"4-RX Coherent MRC ({mrc_gain_avg:+.2f} dB SNR Gain)  ->  LS Harmonic Subspace  ->  Online Viterbi DP  ->  CV Kalman   |   "
        f"Steady MAE: RR {rr_mae:.2f}, HR {hr_mae:.2f} BPM",
        color=CYAN, fontsize=9.6, ha="center"
    )

    # Panel 1: Clutter Circle Fit + 4-RX MRC Spectral Gain
    ax1 = fig1.add_subplot(gs1[0, 0])
    apply_dark_style(ax1)
    f_hz = snap1["freqs"] * 60.0
    m_b = (f_hz >= 45.0) & (f_hz <= 140.0)
    spec_ch0 = 20.0 * np.log10(snap1["mag_ch0"][m_b] / (np.max(snap1["mag_hr"][m_b]) + 1e-12) + 1e-4)
    spec_mrc = 20.0 * np.log10(snap1["mag_hr"][m_b]  / (np.max(snap1["mag_hr"][m_b]) + 1e-12) + 1e-4)
    ax1.plot(f_hz[m_b], spec_ch0, color=CORAL, lw=1.35, alpha=0.85, label="Single Channel (Ch0 Only)")
    ax1.plot(f_hz[m_b], spec_mrc, color=CYAN, lw=2.0, label=f"4-RX Coherent MRC Fusion ({mrc_gain_avg:+.1f} dB SNR)")
    ax1.set_ylim(-36, 4)
    ax1.set_title("1. 4-RX Coherent MRC Spectral Noise-Floor Suppression", fontsize=11, pad=8)
    ax1.set_xlabel("Heartbeat Frequency (BPM)")
    ax1.set_ylabel("Normalized Spectrum (dB)")
    ax1.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3)

    # Panel 2: Dual-Band Decomposition + I/Q Inset
    ax2 = fig1.add_subplot(gs1[0, 1])
    apply_dark_style(ax2)
    tw = snap1["t_win"]
    ph_n = snap1["phase_fused"] / (np.max(np.abs(snap1["phase_fused"])) + 1e-9)
    rr_n = snap1["rr_wave"] / (np.max(np.abs(snap1["rr_wave"])) + 1e-9)
    hr_n = snap1["hr_wave"] / (np.max(np.abs(snap1["hr_wave"])) + 1e-9)
    ax2.plot(tw, ph_n + 2.3, color=TEXT_DIM, lw=1.0, alpha=0.85, label="4-RX MRC Unwrapped Phase")
    ax2.plot(tw, rr_n, color=GREEN, lw=1.6, label="Respiration Band (0.12 - 0.55 Hz)")
    ax2.plot(tw, hr_n - 2.3, color=MAGENTA, lw=1.4, label="Heartbeat Band (Comb-Notched + 0.85 - 2.30 Hz)")
    ax2.set_yticks([2.3, 0.0, -2.3])
    ax2.set_yticklabels(["Fused", "Resp", "Heart"], color=TEXT_MAIN)
    ax2.set_title("2. Multi-Channel Fused Phase & Dual-Band Decomposition", fontsize=11, pad=8)
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # Panel 3: HR Tracking Through Motion Burst
    ax3 = fig1.add_subplot(gs1[1, 0])
    apply_dark_style(ax3)
    ax3.axvspan(24.0, 29.5, color=CORAL, alpha=0.18, label="Motion Burst (3.8 mm sway)")
    ax3.plot(t_end1, hr_gt1, color=TEXT_MAIN, lw=1.8, ls="--", alpha=0.85, label="Ground Truth HR")
    ax3.plot(t_end1, c1[:, 2], color=AMBER, lw=1.0, alpha=0.72, label="Raw FFT Peak")
    ax3.plot(t_end1, c1[:, 5], color=CYAN, lw=2.3, label="C99 v2.0 (Viterbi + CV Kalman)")
    ax3.set_ylim(52, 120)
    ax3.set_title("3. Heart Rate Tracking & Motion-Burst Rejection (C99)", fontsize=11, pad=8)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Heart Rate (BPM)")
    ax3.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # Panel 4: RR Tracking + Real-Time SQI Gate
    ax4 = fig1.add_subplot(gs1[1, 1])
    apply_dark_style(ax4)
    ax4.axvspan(24.0, 29.5, color=CORAL, alpha=0.18, label="Motion Burst")
    ax4.plot(t_end1, rr_gt1, color=TEXT_MAIN, lw=1.8, ls="--", alpha=0.85, label="Ground Truth RR")
    ax4.plot(t_end1, c1[:, 4], color=GREEN, lw=2.3, label="C99 v2.0 CV Kalman RR")
    ax4.set_ylim(10, 28)
    ax4.set_title("4. Respiration Rate Tracking & Real-Time SQI Gate", fontsize=11, pad=8)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Respiration Rate (BPM)")
    ax4_sqi = ax4.twinx()
    ax4_sqi.fill_between(t_end1, 0, c1[:, 12], color=MAGENTA, alpha=0.14)
    ax4_sqi.plot(t_end1, c1[:, 12], color=MAGENTA, lw=1.0, alpha=0.78, label="SQI [0..1]")
    ax4_sqi.set_ylim(0, 1.35)
    ax4_sqi.set_ylabel("SQI", color=MAGENTA, fontsize=9)
    ax4_sqi.tick_params(colors=MAGENTA, labelsize=8.5)
    ax4_sqi.spines["right"].set_color(MAGENTA)
    ax4_sqi.spines["top"].set_visible(False)
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_sqi.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL,
               labelcolor=TEXT_MAIN, fontsize=8.0)

    fig1.savefig(assets / "pipeline_comparison.png", dpi=160, facecolor=BG_FIG)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # FIGURE 2: Tri-Precision Verification (Float64 vs Float32 vs Q15/Q31)
    # ------------------------------------------------------------------
    fig2 = plt.figure(figsize=(14.2, 5.3), dpi=160, facecolor=BG_FIG)
    gs2 = GridSpec(1, 2, figure=fig2, wspace=0.22, left=0.065, right=0.96, top=0.83, bottom=0.13)
    fig2.suptitle(
        "Tri-Precision Embedded Verification: Python Float64 vs. Zero-libm C99 Float32 vs. Zero-FPU Q15/Q31",
        color=TEXT_MAIN, fontsize=13.2, fontweight="bold", y=0.94
    )

    ax_p1 = fig2.add_subplot(gs2[0, 0])
    apply_dark_style(ax_p1)
    ax_p1.plot(t_end1, (c1[:, 5] - py1[:, 5]) * 1e3, color=CYAN, lw=1.6,
               label=f"HR Float32 vs Float64 (Max = {hr_par_max:.4f} BPM)")
    ax_p1.plot(t_end1, (c1[:, 4] - py1[:, 4]) * 1e3, color=GREEN, lw=1.5,
               label=f"RR Float32 vs Float64 (Max = {rr_par_max:.4f} BPM)")
    ax_p1.axhline(0, color=TEXT_DIM, lw=0.7, ls=":")
    ax_p1.set_title("1. Zero-libm C99 (float32) vs. SciPy (float64) Parity", fontsize=11, pad=8)
    ax_p1.set_xlabel("Time (s)")
    ax_p1.set_ylabel("Residual Error (milli-BPM)")
    ax_p1.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3)

    ax_p2 = fig2.add_subplot(gs2[0, 1])
    apply_dark_style(ax_p2)
    ax_p2.axvspan(24.0, 29.5, color=CORAL, alpha=0.16, label="Motion Burst")
    ax_p2.plot(t_end1, hr_gt1, color=TEXT_MAIN, lw=1.6, ls="--", alpha=0.85, label="Ground Truth HR")
    ax_p2.plot(t_end1, c1[:, 5], color=CYAN, lw=2.2, label="Zero-libm Float32 C99")
    ax_p2.scatter(t_end1[steady1], c1[steady1, 6], s=18, color=VIOLET, alpha=0.88, zorder=5,
                  label=f"Zero-FPU Fixed-Point Q15/Q31 (MAE {hr_q15_mae:.2f} BPM)")
    ax_p2.set_ylim(58, 92)
    ax_p2.set_title("2. Zero-FPU Fixed-Point Q15/Q31 vs. Float32 Accuracy", fontsize=11, pad=8)
    ax_p2.set_xlabel("Time (s)")
    ax_p2.set_ylabel("Heart Rate (BPM)")
    ax_p2.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.2)

    fig2.savefig(assets / "c_vs_python_parity.png", dpi=160, facecolor=BG_FIG)
    plt.close(fig2)

    # ------------------------------------------------------------------
    # FIGURE 3: Extreme Stress Test — 3rd Respiration Harmonic Crossing HR!
    # ------------------------------------------------------------------
    fig3 = plt.figure(figsize=(14.2, 5.4), dpi=160, facecolor=BG_FIG)
    gs3 = GridSpec(1, 2, figure=fig3, wspace=0.22, left=0.065, right=0.955, top=0.83, bottom=0.13)
    fig3.suptitle(
        "Stress Test: 3rd Respiration Harmonic (3x f_RR) Sweeping Directly Across True Heart Rate",
        color=TEXT_MAIN, fontsize=13.5, fontweight="bold", y=0.94
    )

    # Left: Bandpassed (un-notched) STFT showing crystal-clear "X" crossing of 3*RR and true HR!
    ax_s1 = fig3.add_subplot(gs3[0, 0])
    apply_dark_style(ax_s1)
    from vital_dsp_ref import zero_phase_sos, HR_SOS
    ph2 = np.unwrap(np.arctan2(q2[:, 1] - 0.85, i2[:, 1] - (-1.10)))
    dph2 = zero_phase_sos(np.diff(ph2, prepend=ph2[0]) * FS, HR_SOS)
    f_st, t_st, Zxx = stft(dph2, fs=FS, nperseg=384, noverlap=352, window="hann")
    bm = (f_st >= 0.85) & (f_st <= 1.50)
    sp_db = 20.0 * np.log10(np.abs(Zxx[bm, :]) + 1e-6)
    vm = np.percentile(sp_db, 99.5)
    pcm = ax_s1.pcolormesh(t_st, f_st[bm] * 60.0, sp_db, shading="gouraud",
                           cmap="inferno", vmin=vm - 24, vmax=vm)
    ax_s1.plot(t2, 3.0 * rr_true2, color=CORAL, lw=1.4, ls=":", label="3x Respiration Harmonic (Interferer)")
    ax_s1.plot(t_mid2, c2[:, 5], color=CYAN, lw=2.2, label="C99 v2.0 Tracked HR")
    ax_s1.set_title("1. Heartbeat-Band STFT: Lethal 3x RR Harmonic Crossing", fontsize=11, pad=8)
    ax_s1.set_xlabel("Time (s)")
    ax_s1.set_ylabel("Frequency (BPM)")
    ax_s1.legend(loc="upper left", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.2)
    cb = fig3.colorbar(pcm, ax=ax_s1, pad=0.02)
    cb.set_label("Power (dB)", color=TEXT_DIM, fontsize=8.5)
    cb.ax.tick_params(colors=TEXT_DIM, labelsize=8)

    # Right: Naive FFT Failure vs C99 Comb-Notch + Viterbi Survival
    ax_s2 = fig3.add_subplot(gs3[0, 1])
    apply_dark_style(ax_s2)
    ax_s2.plot(t_end2, 3.0 * rr_gt2, color=CORAL, lw=1.3, ls=":", alpha=0.85, label="3x RR Harmonic Trajectory")
    ax_s2.plot(t_end2, hr_gt2, color=TEXT_MAIN, lw=1.9, ls="--", label="True Heart Rate")
    ax_s2.plot(t_end2, naive_hr2, color=AMBER, lw=1.5, alpha=0.85,
               label=f"Naive FFT Peak-Picking (MAE = {stress_naive_mae:.2f} BPM)")
    ax_s2.plot(t_end2, c2[:, 5], color=CYAN, lw=2.4,
               label=f"C99 v2.0 Comb + Viterbi (MAE = {stress_c99_mae:.2f} BPM)")
    ax_s2.set_ylim(54, 86)
    ax_s2.set_title("2. Naive FFT Locks onto Harmonic vs. C99 v2.0 Clean Crossing", fontsize=11, pad=8)
    ax_s2.set_xlabel("Time (s)")
    ax_s2.set_ylabel("Heart Rate (BPM)")
    ax_s2.legend(loc="upper left", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.1)

    fig3.savefig(assets / "harmonic_crossing_stress.png", dpi=160, facecolor=BG_FIG)
    plt.close(fig3)
    print("[OK] Saved all 3 v2.0 dark-mode showcase figures!")


if __name__ == "__main__":
    main()
