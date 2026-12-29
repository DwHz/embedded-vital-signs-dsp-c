"""
Synthetic 4-RX MIMO 60 GHz Baseband Radar I/Q Dataset Generator (v2.0)

Generates two 100% synthetic physical-simulation benchmarks:
  1. data/synthetic_4ch_iq_motion.csv:
     4-RX channels with heterogeneous SNR, independent clutter DC offsets,
     inverted polarity on Ch3, RF I/Q imbalance, and a severe 3.8 mm body-motion burst.
  2. data/harmonic_crossing_stress.csv:
     Extreme stress test where strong 3rd respiration harmonic (3 * f_RR: 57 -> 78 BPM)
     sweeps directly across the true heartbeat frequency (~69 -> 72 BPM).
"""

from pathlib import Path
import numpy as np


def synthesize_4ch_iq(t: np.ndarray, disp_mm: np.ndarray, rng: np.random.Generator,
                      noise_stds=(0.115, 0.045, 0.145, 0.050)):
    lam_mm = 5.0
    k_phase = 4.0 * np.pi / lam_mm

    dc_list    = [(1.45, -0.92), (-1.10, 0.85), (0.95, 1.30), (-0.75, -1.25)]
    phase0     = [0.65, 1.95, -0.80, 2.40]
    polarities = [1.0, 1.0, 1.0, -1.0]  # Ch3 inverted polarity tests MRC alignment
    gains_q    = [1.16, 1.08, 1.12, 0.91]
    quad_errs  = [8.5, -5.0, 6.0, -7.0]
    amp        = 0.55

    cols = [t]
    for ch in range(4):
        phi = phase0[ch] + polarities[ch] * k_phase * disp_mm
        dc_i, dc_q = dc_list[ch]
        sig_i = dc_i + amp * np.cos(phi) + rng.normal(0.0, noise_stds[ch], size=len(t))
        sig_q = dc_q + amp * gains_q[ch] * np.sin(phi + np.deg2rad(quad_errs[ch])) + rng.normal(0.0, noise_stds[ch], size=len(t))
        cols.extend([sig_i, sig_q])
    return cols


def generate_motion_dataset(out_csv: Path, fs: float = 50.0, duration_s: float = 65.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)
    t = np.arange(n) / fs

    f_rr = (15.5 + 2.0 * (t / duration_s) + 0.4 * np.sin(2.0 * np.pi * 0.03 * t)) / 60.0
    f_hr = (72.0 + 4.5 * np.sin(2.0 * np.pi * 0.025 * t) + 1.5 * (t / duration_s)) / 60.0

    phi_rr = 2.0 * np.pi * np.cumsum(f_rr) / fs
    phi_hr = 2.0 * np.pi * np.cumsum(f_hr) / fs

    disp_rr = 0.85 * np.sin(phi_rr) + 0.08 * np.sin(2.0 * phi_rr + 0.4) + 0.04 * np.sin(3.0 * phi_rr - 0.2)
    disp_hr = 0.14 * np.sin(phi_hr)

    motion_env = np.exp(-0.5 * ((t - 26.5) / 1.15) ** 2)
    disp_motion = motion_env * (
        3.8 * np.sin(2.0 * np.pi * 1.45 * t + 0.7) + 2.1 * np.cos(2.0 * np.pi * 2.15 * t)
    )
    disp_total = disp_rr + disp_hr + disp_motion

    cols = synthesize_4ch_iq(t, disp_total, rng)
    cols.extend([f_rr * 60.0, f_hr * 60.0, disp_total, disp_motion])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = "time_s,i0,q0,i1,q1,i2,q2,i3,q3,rr_true_bpm,hr_true_bpm,disp_mm,motion_mm"
    np.savetxt(out_csv, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.6f")
    print(f"[OK] Generated 4-RX motion dataset: {out_csv} ({n} samples @ {fs:.0f} Hz)")


def generate_harmonic_crossing_dataset(out_csv: Path, fs: float = 50.0, duration_s: float = 65.0, seed: int = 99):
    """Strong non-sinusoidal breathing whose 3rd harmonic sweeps straight through HR."""
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)
    t = np.arange(n) / fs

    # RR ramps 19.5 -> 26.5 BPM => 3*RR sweeps 58.5 -> 79.5 BPM right through HR (~70 BPM)!
    f_rr = (19.5 + 7.0 * (t / duration_s)) / 60.0
    f_hr = (69.5 + 2.5 * np.sin(2.0 * np.pi * 0.02 * t)) / 60.0

    phi_rr = 2.0 * np.pi * np.cumsum(f_rr) / fs
    phi_hr = 2.0 * np.pi * np.cumsum(f_hr) / fs

    # Strong 2nd & 3rd breathing harmonics (3rd harmonic amplitude 0.22 mm > 0.13 mm HR!)
    disp_rr = (
        0.90 * np.sin(phi_rr)
        + 0.24 * np.sin(2.0 * phi_rr + 0.3)
        + 0.22 * np.sin(3.0 * phi_rr - 0.5)
    )
    disp_hr = 0.13 * np.sin(phi_hr)
    disp_total = disp_rr + disp_hr

    cols = synthesize_4ch_iq(t, disp_total, rng, noise_stds=(0.045, 0.030, 0.070, 0.035))
    cols.extend([f_rr * 60.0, f_hr * 60.0, disp_total, np.zeros_like(t)])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = "time_s,i0,q0,i1,q1,i2,q2,i3,q3,rr_true_bpm,hr_true_bpm,disp_mm,motion_mm"
    np.savetxt(out_csv, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.6f")
    print(f"[OK] Generated 4-RX harmonic-crossing stress dataset: {out_csv}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_motion_dataset(root / "data" / "synthetic_4ch_iq_motion.csv")
    generate_harmonic_crossing_dataset(root / "data" / "harmonic_crossing_stress.csv")
