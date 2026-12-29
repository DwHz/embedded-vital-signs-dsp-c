"""
Synthetic 60 GHz Baseband Radar I/Q Generator for Vital Signs DSP Benchmarking.

100% synthetic physical simulation (no proprietary hardware or private datasets).
Includes:
  - Slowly varying Respiration Rate (15.5 -> 17.5 BPM) + 2nd harmonic leakage
  - Slowly varying Heart Rate (71.0 -> 77.0 BPM, realistic HRV)
  - Strong static clutter DC offset (I_dc = +1.45, Q_dc = -0.92)
  - RF I/Q gain imbalance (+16%) and quadrature phase mismatch (8.5 deg)
  - Severe transient body-motion artifact burst (t = 24.0s .. 29.0s)
  - Additive White Gaussian Noise (AWGN)
"""

from pathlib import Path
import numpy as np


def generate_dataset(out_csv: Path, fs: float = 50.0, duration_s: float = 65.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)
    t = np.arange(n) / fs

    # 60 GHz carrier => lambda = 5.0 mm => 4*pi/lambda = 2.51327 rad/mm
    lam_mm = 5.0
    k_phase = 4.0 * np.pi / lam_mm

    # Smoothly drifting true physiological frequencies (Hz)
    f_rr = (15.5 + 2.0 * (t / duration_s) + 0.4 * np.sin(2.0 * np.pi * 0.03 * t)) / 60.0
    f_hr = (72.0 + 4.5 * np.sin(2.0 * np.pi * 0.025 * t) + 1.5 * (t / duration_s)) / 60.0

    # Integrate instantaneous frequency to obtain continuous phase
    phi_rr = 2.0 * np.pi * np.cumsum(f_rr) / fs
    phi_hr = 2.0 * np.pi * np.cumsum(f_hr) / fs

    # Chest wall micro-displacement (mm)
    disp_rr = 0.85 * np.sin(phi_rr) + 0.07 * np.sin(2.0 * phi_rr + 0.4)
    disp_hr = 0.14 * np.sin(phi_hr)

    # Severe body-sway motion artifact burst (t = 24s .. 29s)
    motion_env = np.exp(-0.5 * ((t - 26.5) / 1.15) ** 2)
    disp_motion = (
        motion_env
        * (3.8 * np.sin(2.0 * np.pi * 1.45 * t + 0.7) + 2.1 * np.cos(2.0 * np.pi * 2.15 * t))
    )

    disp_total_mm = disp_rr + disp_hr + disp_motion
    radar_phase = 0.65 + k_phase * disp_total_mm

    # Baseband I/Q with RF impairments (clutter DC + gain/phase imbalance + AWGN)
    amp = 0.55
    dc_i, dc_q = 1.45, -0.92
    gain_q = 1.16
    quad_err_rad = np.deg2rad(8.5)

    i_sig = dc_i + amp * np.cos(radar_phase) + rng.normal(0.0, 0.035, size=n)
    q_sig = dc_q + amp * gain_q * np.sin(radar_phase + quad_err_rad) + rng.normal(0.0, 0.035, size=n)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = "time_s,i_raw,q_raw,rr_true_bpm,hr_true_bpm,disp_mm,motion_mm"
    data = np.column_stack([t, i_sig, q_sig, f_rr * 60.0, f_hr * 60.0, disp_total_mm, disp_motion])
    np.savetxt(out_csv, data, delimiter=",", header=header, comments="", fmt="%.6f")
    print(f"[OK] Generated synthetic 60GHz I/Q dataset: {out_csv} ({n} samples @ {fs:.0f} Hz)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_dataset(root / "data" / "synthetic_iq_motion.csv")
