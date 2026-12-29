"""
Double-precision Python/SciPy reference implementation of the exact same
Vital-Signs DSP pipeline implemented in bare-metal ANSI C99 (`c_core/vital_dsp.c`).

Used for:
  1. Verifying exact SOS filter coefficients against SciPy Butterworth design.
  2. Bit/numerical parity testing against the zero-libm C99 implementation.
  3. Exporting intermediate waveforms for engineering showcase visualizations.
"""

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfilt


FS = 50.0
WIN_SIZE = 512
HOP_SIZE = 25
RR_BAND = (0.12, 0.55)
HR_BAND = (0.85, 2.30)

RR_SOS = butter(2, RR_BAND, btype="bandpass", fs=FS, output="sos")
HR_SOS = butter(2, HR_BAND, btype="bandpass", fs=FS, output="sos")


@dataclass
class Kalman1D:
    q: float
    r_base: float
    max_jump: float
    x: float = 0.0
    p: float = 25.0
    initialized: bool = False

    def update(self, z: float, sqi: float, motion_flag: int) -> float:
        if not self.initialized:
            if not motion_flag and sqi >= 0.35:
                self.x = z
                self.p = 4.0
                self.initialized = True
            return z
        p_pred = self.p + self.q
        if motion_flag or sqi < 0.25:
            self.p = min(p_pred, 36.0)
            return self.x
        innov = z - self.x
        r_eff = self.r_base / (sqi * sqi + 0.05)
        if abs(innov) > self.max_jump:
            r_eff *= 16.0
        k_gain = p_pred / (p_pred + r_eff)
        self.x = self.x + k_gain * innov
        self.p = (1.0 - k_gain) * p_pred
        return self.x


def kasa_circle_fit(xi: np.ndarray, xq: np.ndarray):
    mi, mq = np.mean(xi), np.mean(xq)
    u, v = xi - mi, xq - mq
    suu, svv, suv = np.sum(u * u), np.sum(v * v), np.sum(u * v)
    det = suu * svv - suv * suv
    if abs(det) < 1e-9:
        return mi, mq
    rhs1 = 0.5 * np.sum(u * u * u + u * v * v)
    rhs2 = 0.5 * np.sum(v * v * v + v * u * u)
    uc = (svv * rhs1 - suv * rhs2) / det
    vc = (suu * rhs2 - suv * rhs1) / det
    rms = np.sqrt((suu + svv) / len(xi))
    if np.hypot(uc, vc) > 4.0 * (rms + 1e-4):
        return mi, mq
    return mi + uc, mq + vc


def calibrate_iq(bi: np.ndarray, bq: np.ndarray):
    ci, cq = kasa_circle_fit(bi, bq)
    di, dq = bi - ci, bq - cq
    p_ii, p_qq, p_iq = np.sum(di * di), np.sum(dq * dq), np.sum(di * dq)
    std_i = np.sqrt(p_ii / len(di) + 1e-12)
    std_q = np.sqrt(p_qq / len(dq) + 1e-12)
    ratio = std_i / std_q
    if 0.5 < ratio < 2.0:
        rho = p_iq / (np.sqrt(p_ii * p_qq) + 1e-12)
        if abs(rho) < 0.35:
            norm_q = 1.0 / np.sqrt(1.0 - rho * rho + 1e-12)
            dq = (dq * ratio - rho * di) * norm_q
        else:
            dq = dq * ratio
    return di, dq, ci, cq


def zero_phase_sos(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    y = sosfilt(sos, x)
    y = sosfilt(sos, y[::-1])[::-1]
    return y


def find_peak_bpm(mag: np.ndarray, f_min: float, f_max: float,
                  suppress_1: float = 0.0, suppress_2: float = 0.0):
    df = FS / WIN_SIZE
    k_min = max(1, int(f_min / df))
    k_max = min(len(mag) - 2, int(f_max / df))
    best_val, best_k = -1.0, k_min
    ks = np.arange(k_min, k_max + 1)
    for k in ks:
        f = k * df
        w = 1.0
        if suppress_1 > 0.0 and abs(f - suppress_1) < 0.09:
            w = 0.30
        if suppress_2 > 0.0 and abs(f - suppress_2) < 0.09:
            w = 0.45
        if mag[k] * w > best_val:
            best_val = mag[k] * w
            best_k = k

    y0 = np.log10(mag[best_k - 1] + 1e-12)
    y1 = np.log10(mag[best_k] + 1e-12)
    y2 = np.log10(mag[best_k + 1] + 1e-12)
    denom = y0 - 2.0 * y1 + y2
    delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5) if abs(denom) > 1e-9 else 0.0

    avg_bg = (np.sum(mag[k_min:k_max + 1]) - mag[best_k]) / max(1, len(ks) - 1)
    snr_db = 20.0 * np.log10((mag[best_k] + 1e-12) / (avg_bg + 1e-12))
    return (best_k + delta) * df * 60.0, snr_db


def run_reference(t: np.ndarray, i_raw: np.ndarray, q_raw: np.ndarray):
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(WIN_SIZE) / (WIN_SIZE - 1)))
    kf_rr = Kalman1D(q=0.08, r_base=1.5, max_jump=4.5)
    kf_hr = Kalman1D(q=0.35, r_base=3.5, max_jump=8.0)

    records = []
    sample_snap = None

    for end_idx in range(WIN_SIZE, len(t) + 1, HOP_SIZE):
        start_idx = end_idx - WIN_SIZE
        di, dq, ci, cq = calibrate_iq(i_raw[start_idx:end_idx], q_raw[start_idx:end_idx])
        phase = np.unwrap(np.arctan2(dq, di))

        # Linear detrend
        x_idx = np.arange(WIN_SIZE, dtype=np.float64)
        slope, inter = np.polyfit(x_idx, phase, 1)
        phase = phase - (slope * x_idx + inter)

        vel = np.diff(phase) * FS
        motion_idx = float(np.sqrt(np.mean(vel * vel)))
        motion_flag = 1 if motion_idx > 10.0 else 0

        rr_wave = zero_phase_sos(phase, RR_SOS)
        dphase = np.concatenate([[0.0], vel])
        hr_wave = zero_phase_sos(dphase, HR_SOS)

        mag_rr = np.abs(np.fft.rfft(rr_wave * hann))[:WIN_SIZE // 2]
        mag_hr = np.abs(np.fft.rfft(hr_wave * hann))[:WIN_SIZE // 2]

        rr_raw, rr_snr = find_peak_bpm(mag_rr, *RR_BAND)
        rr_hz = rr_raw / 60.0
        hr_raw, hr_snr = find_peak_bpm(mag_hr, *HR_BAND, 2.0 * rr_hz, 3.0 * rr_hz)

        snr_norm = float(np.clip((hr_snr - 4.0) / 14.0, 0.0, 1.0))
        mot_pen = float(np.clip(1.0 - (motion_idx - 5.0) / 10.0, 0.0, 1.0))
        sqi = snr_norm * mot_pen

        rr_kf = kf_rr.update(rr_raw, sqi, motion_flag)
        hr_kf = kf_hr.update(hr_raw, sqi, motion_flag)

        records.append([
            t[end_idx - 1], rr_raw, hr_raw, rr_kf, hr_kf,
            rr_snr, hr_snr, motion_idx, sqi, motion_flag, ci, cq
        ])

        # Capture a clean steady-state window snapshot around t = 45s for visualization
        if sample_snap is None and t[end_idx - 1] >= 45.0:
            sample_snap = {
                "t_win": t[start_idx:end_idx],
                "i_raw": i_raw[start_idx:end_idx],
                "q_raw": q_raw[start_idx:end_idx],
                "i_cal": di,
                "q_cal": dq,
                "phase": phase,
                "rr_wave": rr_wave,
                "hr_wave": hr_wave,
                "freqs": np.arange(WIN_SIZE // 2) * (FS / WIN_SIZE),
                "mag_rr": mag_rr,
                "mag_hr": mag_hr,
            }

    return np.asarray(records, dtype=np.float64), sample_snap


if __name__ == "__main__":
    print("RR_SOS:\n", repr(RR_SOS))
    print("HR_SOS:\n", repr(HR_SOS))
