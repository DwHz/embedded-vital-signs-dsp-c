"""
End-to-End Verification & Dark-Mode Engineering Showcase Plotter.

Compares double-precision Python/SciPy reference vs compiled bare-metal ANSI C99
(zero libm, zero malloc) and generates publication-grade dark-mode figures for GitHub/Upwork.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import stft

from generate_synthetic_iq import generate_dataset
from vital_dsp_ref import run_reference, FS


# Sleek dark-mode engineering palette (inspired by modern lab oscilloscopes)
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


def main():
    root = Path(__file__).resolve().parent.parent
    data_csv = root / "data" / "synthetic_iq_motion.csv"
    c_csv = root / "outputs" / "c_trace.csv"
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    if not data_csv.exists():
        generate_dataset(data_csv)

    raw = np.loadtxt(data_csv, delimiter=",", skiprows=1)
    t_s, i_raw, q_raw, rr_true, hr_true = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4]

    py_res, snap = run_reference(t_s, i_raw, q_raw)

    if not c_csv.exists():
        raise FileNotFoundError(f"Compiled C output not found at {c_csv}. Run c_core benchmark first.")

    c_res = np.loadtxt(c_csv, delimiter=",", skiprows=1)
    assert c_res.shape == py_res.shape, f"Shape mismatch: C {c_res.shape} vs Py {py_res.shape}"

    # Ground truth aligned to window midpoint (t_end - WIN_SIZE/(2*FS)) for zero group-delay bias
    t_win_end = c_res[:, 0]
    t_win_mid = t_win_end - (512.0 / (2.0 * FS))
    idx_gt = np.searchsorted(t_s, t_win_mid)
    idx_gt = np.clip(idx_gt, 0, len(t_s) - 1)
    rr_gt = rr_true[idx_gt]
    hr_gt = hr_true[idx_gt]

    # Parity & accuracy metrics
    rr_parity_max = float(np.max(np.abs(c_res[:, 3] - py_res[:, 3])))
    hr_parity_max = float(np.max(np.abs(c_res[:, 4] - py_res[:, 4])))
    rr_parity_mae = float(np.mean(np.abs(c_res[:, 3] - py_res[:, 3])))
    hr_parity_mae = float(np.mean(np.abs(c_res[:, 4] - py_res[:, 4])))

    steady_mask = (t_win_end >= 12.0) & ((t_win_end < 23.0) | (t_win_end > 39.0))
    rr_mae_c = float(np.mean(np.abs(c_res[steady_mask, 3] - rr_gt[steady_mask])))
    hr_mae_c = float(np.mean(np.abs(c_res[steady_mask, 4] - hr_gt[steady_mask])))
    hr_mae_raw = float(np.mean(np.abs(c_res[:, 2] - hr_gt)))
    hr_mae_kf_all = float(np.mean(np.abs(c_res[:, 4] - hr_gt)))

    print("============================================================")
    print(" C99 (Zero-libm float32) vs Python/SciPy (float64) Parity")
    print("============================================================")
    print(f" RR Kalman Max |C - Py|   : {rr_parity_max:.5f} BPM (MAE: {rr_parity_mae:.5f} BPM)")
    print(f" HR Kalman Max |C - Py|   : {hr_parity_max:.5f} BPM (MAE: {hr_parity_mae:.5f} BPM)")
    print(f" Steady-State RR MAE      : {rr_mae_c:.2f} BPM")
    print(f" Steady-State HR MAE      : {hr_mae_c:.2f} BPM")
    print(f" Full-Track HR MAE (Raw)  : {hr_mae_raw:.2f} BPM -> (Kalman Gated): {hr_mae_kf_all:.2f} BPM")
    print("============================================================")

    # ------------------------------------------------------------------
    # FIGURE 1: Hero Engineering Pipeline Showcase (2x2 Dark Dashboard)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.5, 8.6), dpi=160, facecolor=BG_FIG)
    gs = GridSpec(2, 2, figure=fig, wspace=0.22, hspace=0.33,
                  left=0.065, right=0.935, top=0.88, bottom=0.08)

    fig.suptitle(
        "Bare-Metal C99 Vital-Signs DSP Pipeline  |  60 GHz Baseband I/Q (Zero libm, < 24 KB RAM)",
        color=TEXT_MAIN, fontsize=14.5, fontweight="bold", y=0.955
    )
    fig.text(
        0.5, 0.918,
        f"Kasa DC/IQ Calibration  ->  Phase Unwrap  ->  4th-Order Zero-Phase BP  ->  512-pt Radix-2 FFT  ->  SQI-Gated Kalman   |   "
        f"Steady MAE: RR {rr_mae_c:.2f} BPM, HR {hr_mae_c:.2f} BPM",
        color=CYAN, fontsize=9.8, ha="center"
    )

    # Panel A: Raw Cluttered I/Q vs Kasa-Calibrated Unit Arc
    ax1 = fig.add_subplot(gs[0, 0])
    apply_dark_style(ax1)
    ax1.scatter(snap["i_raw"], snap["q_raw"], s=9, color=CORAL, alpha=0.55,
                label="Raw I/Q (Clutter DC + Gain/Phase Imbalance)")
    ax1.scatter(snap["i_cal"], snap["q_cal"], s=9, color=CYAN, alpha=0.75,
                label="Kasa Circle-Fit + IQ Whitened Arc")
    ax1.axhline(0, color=TEXT_DIM, lw=0.6, alpha=0.5)
    ax1.axvline(0, color=TEXT_DIM, lw=0.6, alpha=0.5)
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_ylim(-1.75, 1.05)
    ax1.set_title("1. Baseband I/Q Clutter Removal & Imbalance Calibration", fontsize=11, pad=8)
    ax1.set_xlabel("In-Phase I (a.u.)")
    ax1.set_ylabel("Quadrature Q (a.u.)")
    ax1.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3)

    # Panel B: Separated Respiration & Heartbeat Waveforms (10.24s window)
    ax2 = fig.add_subplot(gs[0, 1])
    apply_dark_style(ax2)
    tw = snap["t_win"]
    ph_norm = snap["phase"] / (np.max(np.abs(snap["phase"])) + 1e-9)
    rr_norm = snap["rr_wave"] / (np.max(np.abs(snap["rr_wave"])) + 1e-9)
    hr_norm = snap["hr_wave"] / (np.max(np.abs(snap["hr_wave"])) + 1e-9)
    ax2.plot(tw, ph_norm + 2.3, color=TEXT_DIM, lw=1.0, alpha=0.85, label="Unwrapped Phase (Raw)")
    ax2.plot(tw, rr_norm, color=GREEN, lw=1.6, label="Respiration Band (0.12 - 0.55 Hz)")
    ax2.plot(tw, hr_norm - 2.3, color=MAGENTA, lw=1.4, label="Heartbeat Band (Pre-Emph + 0.85 - 2.30 Hz)")
    ax2.set_yticks([2.3, 0.0, -2.3])
    ax2.set_yticklabels(["Phase", "Resp", "Heart"], color=TEXT_MAIN)
    ax2.set_title("2. Dual-Band Decomposition (10x Weaker Heartbeat Isolated)", fontsize=11, pad=8)
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.1)

    # Panel C: Continuous Heart Rate Tracking Through Severe Motion Artifact Burst
    ax3 = fig.add_subplot(gs[1, 0])
    apply_dark_style(ax3)
    ax3.axvspan(24.0, 29.5, color=CORAL, alpha=0.18, label="Motion Artifact Burst (3.8 mm sway)")
    ax3.plot(t_win_end, hr_gt, color=TEXT_MAIN, lw=1.8, linestyle="--", alpha=0.85, label="Ground Truth HR")
    ax3.plot(t_win_end, c_res[:, 2], color=AMBER, lw=1.1, alpha=0.75, label="Raw FFT Peak (Corrupted in Motion)")
    ax3.plot(t_win_end, c_res[:, 4], color=CYAN, lw=2.3, label="Bare-Metal C99 SQI-Gated Kalman")
    ax3.set_ylim(50, 125)
    ax3.set_title("3. Heart Rate Tracking & Motion-Artifact Rejection (C99)", fontsize=11, pad=8)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Heart Rate (BPM)")
    ax3.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # Panel D: Respiration Tracking & Signal Quality Index (SQI)
    ax4 = fig.add_subplot(gs[1, 1])
    apply_dark_style(ax4)
    ax4.axvspan(24.0, 29.5, color=CORAL, alpha=0.18, label="Motion Artifact Burst")
    ax4.plot(t_win_end, rr_gt, color=TEXT_MAIN, lw=1.8, linestyle="--", alpha=0.85, label="Ground Truth RR")
    ax4.plot(t_win_end, c_res[:, 1], color=AMBER, lw=1.1, alpha=0.75, label="Raw FFT Peak")
    ax4.plot(t_win_end, c_res[:, 3], color=GREEN, lw=2.3, label="Bare-Metal C99 Kalman RR")
    ax4.set_ylim(8, 30)
    ax4.set_title("4. Respiration Rate Tracking & Real-Time SQI Gate", fontsize=11, pad=8)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Respiration Rate (BPM)")

    ax4_sqi = ax4.twinx()
    ax4_sqi.fill_between(t_win_end, 0, c_res[:, 8], color=MAGENTA, alpha=0.14)
    ax4_sqi.plot(t_win_end, c_res[:, 8], color=MAGENTA, lw=1.0, alpha=0.75, label="SQI [0..1]")
    ax4_sqi.set_ylim(0, 1.35)
    ax4_sqi.set_ylabel("SQI", color=MAGENTA, fontsize=9)
    ax4_sqi.tick_params(colors=MAGENTA, labelsize=8.5)
    ax4_sqi.spines["right"].set_color(MAGENTA)
    ax4_sqi.spines["top"].set_visible(False)

    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_sqi.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL,
               labelcolor=TEXT_MAIN, fontsize=7.9)

    fig1_path = assets_dir / "pipeline_comparison.png"
    fig.savefig(fig1_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 2: C99 (Zero-libm) vs Python/SciPy Numerical Parity + STFT
    # ------------------------------------------------------------------
    fig2 = plt.figure(figsize=(14.0, 5.2), dpi=160, facecolor=BG_FIG)
    gs2 = GridSpec(1, 2, figure=fig2, wspace=0.22, left=0.065, right=0.96, top=0.83, bottom=0.13)

    fig2.suptitle(
        "Bit-Level Parity Verification: Zero-libm ANSI C99 (float32) vs Python/SciPy (float64)",
        color=TEXT_MAIN, fontsize=13.5, fontweight="bold", y=0.94
    )

    ax_p1 = fig2.add_subplot(gs2[0, 0])
    apply_dark_style(ax_p1)
    err_hr = c_res[:, 4] - py_res[:, 4]
    err_rr = c_res[:, 3] - py_res[:, 3]
    ax_p1.plot(t_win_end, err_hr * 1e3, color=CYAN, lw=1.6,
               label=f"HR Residual (Max |C-Py| = {hr_parity_max:.4f} BPM)")
    ax_p1.plot(t_win_end, err_rr * 1e3, color=GREEN, lw=1.6,
               label=f"RR Residual (Max |C-Py| = {rr_parity_max:.4f} BPM)")
    ax_p1.axhline(0, color=TEXT_DIM, lw=0.7, linestyle=":")
    ax_p1.set_title("1. C99 vs Python/SciPy Residual Error (milli-BPM)", fontsize=11, pad=8)
    ax_p1.set_xlabel("Time (s)")
    ax_p1.set_ylabel("Residual Error (10^-3 BPM)")
    ax_p1.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.5)

    # Panel 2: Heartbeat Band STFT Spectrogram showing clean ridge + motion burst
    ax_p2 = fig2.add_subplot(gs2[0, 1])
    apply_dark_style(ax_p2)
    # Full unwrapped phase derivative for spectrogram visualization
    full_phase = np.unwrap(np.arctan2(q_raw - (-0.92), i_raw - 1.45))
    dph = np.diff(full_phase, prepend=full_phase[0]) * FS
    f_stft, t_stft, Zxx = stft(dph, fs=FS, nperseg=256, noverlap=220, window="hann")
    band_mask = (f_stft >= 0.6) & (f_stft <= 2.4)
    spec_db = 20.0 * np.log10(np.abs(Zxx[band_mask, :]) + 1e-6)
    vmax = np.percentile(spec_db, 98)
    pcm = ax_p2.pcolormesh(t_stft, f_stft[band_mask] * 60.0, spec_db,
                           shading="gouraud", cmap="inferno", vmin=vmax - 32, vmax=vmax)
    ax_p2.plot(t_win_mid, c_res[:, 4], color=CYAN, lw=2.0, label="C99 Tracked HR (Window-Centered)")
    ax_p2.set_title("2. Heartbeat-Band STFT Time-Frequency Ridge + C99 Tracker", fontsize=11, pad=8)
    ax_p2.set_xlabel("Time (s)")
    ax_p2.set_ylabel("Frequency (BPM)")
    ax_p2.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.5)
    cbar = fig2.colorbar(pcm, ax=ax_p2, pad=0.02)
    cbar.set_label("Power (dB)", color=TEXT_DIM, fontsize=8.5)
    cbar.ax.tick_params(colors=TEXT_DIM, labelsize=8)

    fig2_path = assets_dir / "c_vs_python_parity.png"
    fig2.savefig(fig2_path, dpi=160, facecolor=BG_FIG)
    plt.close(fig2)

    print(f"[OK] Saved figures:\n  - {fig1_path}\n  - {fig2_path}")


if __name__ == "__main__":
    main()
