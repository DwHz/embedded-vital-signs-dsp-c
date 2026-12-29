"""
Double-precision Python/SciPy Reference Implementation (v2.0)
Mirrors c_core/vital_dsp.c bit-for-bit:
  - 4-Channel Coherent MRC Fusion with polarity alignment
  - O(N) Kasa Circle-Fit + I/Q Imbalance Whitening
  - Adaptive Zero-Phase Comb Harmonic Notch (2x/3x/4x f_RR)
  - Online Forward Viterbi Time-Frequency Ridge Tracker
  - 2-State Constant-Velocity SQI-Gated Kalman Tracker
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.signal import butter, sosfilt


FS = 50.0
WIN_SIZE = 512
HOP_SIZE = 25
RR_BAND = (0.12, 0.55)
HR_BAND = (0.85, 2.30)
VITERBI_KMIN = 9
VITERBI_KMAX = 24
VITERBI_STATES = VITERBI_KMAX - VITERBI_KMIN + 1

RR_SOS = butter(2, RR_BAND, btype="bandpass", fs=FS, output="sos")
HR_SOS = butter(2, HR_BAND, btype="bandpass", fs=FS, output="sos")


@dataclass
class ViterbiRidge:
    lambda_trans: float = 0.22
    score: np.ndarray = field(default_factory=lambda: np.zeros(VITERBI_STATES))
    best_k: int = VITERBI_KMIN + VITERBI_STATES // 2
    initialized: bool = False

    def update(self, mag_hr: np.ndarray, motion_flag: int) -> float:
        sub = mag_hr[VITERBI_KMIN:VITERBI_KMAX + 1]
        max_m = max(float(np.max(sub)), 1e-12)
        obs = sub / max_m

        if not self.initialized:
            self.score = obs.copy()
            best_s = int(np.argmax(obs))
            self.best_k = VITERBI_KMIN + best_s
            self.initialized = True
            return parabolic_bpm(mag_hr, self.best_k)

        if motion_flag:
            return self.best_k * (FS / WIN_SIZE) * 60.0

        next_score = np.empty(VITERBI_STATES, dtype=np.float64)
        idx = np.arange(VITERBI_STATES, dtype=np.float64)
        for s in range(VITERBI_STATES):
            cand = 0.72 * self.score - self.lambda_trans * ((s - idx) ** 2)
            next_score[s] = obs[s] + float(np.max(cand))
        max_next = float(np.max(next_score))
        best_s = int(np.argmax(next_score))
        self.score = next_score - max_next
        self.best_k = VITERBI_KMIN + best_s
        return parabolic_bpm(mag_hr, self.best_k)


@dataclass
class KalmanCV:
    q_acc: float
    r_base: float
    max_jump: float
    x: float = 0.0
    v: float = 0.0
    p00: float = 25.0
    p01: float = 0.0
    p11: float = 1.0
    initialized: bool = False

    def update(self, z: float, sqi: float, motion_flag: int) -> float:
        dt = HOP_SIZE / FS
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4

        if not self.initialized:
            if not motion_flag and sqi >= 0.30:
                self.x, self.v = z, 0.0
                self.p00, self.p01, self.p11 = 4.0, 0.0, 0.25
                self.initialized = True
            return z

        x_pred = self.x + dt * self.v
        v_pred = self.v * 0.92
        p00_p = self.p00 + 2.0 * dt * self.p01 + dt2 * self.p11 + 0.25 * dt4 * self.q_acc
        p01_p = self.p01 + dt * self.p11 + 0.5 * dt3 * self.q_acc
        p11_p = self.p11 + dt2 * self.q_acc

        if motion_flag or sqi < 0.22:
            self.x, self.v = x_pred, v_pred * 0.5
            self.p00 = min(p00_p, 36.0)
            self.p01 = p01_p * 0.5
            self.p11 = min(p11_p, 2.0)
            return self.x

        innov = z - x_pred
        r_eff = self.r_base / (sqi * sqi + 0.08)
        if abs(innov) > self.max_jump:
            r_eff *= 25.0

        s_inv = 1.0 / (p00_p + r_eff)
        k0 = p00_p * s_inv
        k1 = p01_p * s_inv
        self.x = x_pred + k0 * innov
        self.v = v_pred + k1 * innov
        self.p00 = (1.0 - k0) * p00_p
        self.p01 = (1.0 - k0) * p01_p
        self.p11 = p11_p - k1 * p01_p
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
    return sosfilt(sos, y[::-1])[::-1]


def remove_harmonic_ls(sig: np.ndarray, f0_hz: float) -> np.ndarray:
    if f0_hz <= 0.05 or f0_hz >= 0.45 * FS:
        return sig
    k = np.arange(len(sig), dtype=np.float64)
    w = 2.0 * np.pi * f0_hz / FS
    c = np.cos(w * k)
    s = np.sin(w * k)
    cc, ss, cs = float(np.dot(c, c)), float(np.dot(s, s)), float(np.dot(c, s))
    det = cc * ss - cs * cs
    if abs(det) < 1e-9:
        return sig
    xc, xs = float(np.dot(sig, c)), float(np.dot(sig, s))
    a = (ss * xc - cs * xs) / det
    b = (cc * xs - cs * xc) / det
    return sig - (a * c + b * s)


def parabolic_bpm(mag: np.ndarray, k: int) -> float:
    df = FS / WIN_SIZE
    y0 = np.log10(mag[k - 1] + 1e-12)
    y1 = np.log10(mag[k] + 1e-12)
    y2 = np.log10(mag[k + 1] + 1e-12)
    denom = y0 - 2.0 * y1 + y2
    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-9 else 0.0
    return (k + delta) * df * 60.0


def find_peak_bpm(mag: np.ndarray, f_min: float, f_max: float):
    df = FS / WIN_SIZE
    k_min = max(1, int(f_min / df))
    k_max = min(len(mag) - 2, int(f_max / df))
    sub = mag[k_min:k_max + 1]
    rel_k = int(np.argmax(sub))
    best_k = k_min + rel_k
    bg_vals = [float(mag[k]) for k in range(k_min, k_max + 1) if abs(k - best_k) > 2]
    avg_bg = float(np.mean(bg_vals)) if bg_vals else 1e-12
    snr_db = 20.0 * np.log10((float(mag[best_k]) + 1e-12) / (avg_bg + 1e-12))
    return parabolic_bpm(mag, best_k), snr_db


def run_multich_reference(t: np.ndarray, i_mat: np.ndarray, q_mat: np.ndarray):
    nch = i_mat.shape[1]
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(WIN_SIZE) / (WIN_SIZE - 1)))
    vt_hr = ViterbiRidge(lambda_trans=0.22)
    kf_rr = KalmanCV(q_acc=0.12, r_base=1.5, max_jump=4.5)
    kf_hr = KalmanCV(q_acc=0.65, r_base=3.2, max_jump=8.5)
    x_idx = np.arange(WIN_SIZE, dtype=np.float64)

    records = []
    naive_hr_no_comb = []
    snap = None

    for end_idx in range(WIN_SIZE, len(t) + 1, HOP_SIZE):
        start_idx = end_idx - WIN_SIZE
        phase_fused = np.zeros(WIN_SIZE, dtype=np.float64)
        phase_ch0 = None
        w_sum = 0.0
        weights = []
        ci0, cq0 = 0.0, 0.0
        di0, dq0 = None, None

        for ch in range(nch):
            di, dq, ci, cq = calibrate_iq(i_mat[start_idx:end_idx, ch], q_mat[start_idx:end_idx, ch])
            ph = np.unwrap(np.arctan2(dq, di))
            slope, inter = np.polyfit(x_idx, ph, 1)
            ph = ph - (slope * x_idx + inter)
            if ch == 0:
                phase_ch0 = ph.copy()
                ci0, cq0 = ci, cq
                di0, dq0 = di.copy(), dq.copy()

            sig_var = float(np.sum(ph[1:-1] ** 2))
            d2 = ph[2:] - 2.0 * ph[1:-1] + ph[:-2]
            noise_var = float(np.sum(d2 ** 2))
            sign = -1.0 if (ch > 0 and float(np.dot(ph, phase_ch0)) < 0.0) else 1.0
            w = max(sig_var / (noise_var + 1e-6), 1e-4)
            weights.append(w)
            w_sum += w
            phase_fused += (sign * w) * ph

        phase_fused /= (w_sum + 1e-12)
        weights = [w / (w_sum + 1e-12) for w in weights]

        vel = np.diff(phase_fused) * FS
        motion_idx = float(np.sqrt(np.mean(vel ** 2)))
        motion_flag = 1 if motion_idx > 10.0 else 0

        rr_wave = zero_phase_sos(phase_fused, RR_SOS)
        mag_rr = np.abs(np.fft.rfft(rr_wave * hann))[:WIN_SIZE // 2]
        rr_raw, rr_snr = find_peak_bpm(mag_rr, *RR_BAND)
        rr_hz = rr_raw / 60.0

        dphase = np.concatenate([[0.0], vel])
        hr_wave_unnotched = zero_phase_sos(dphase, HR_SOS)
        mag_naive = np.abs(np.fft.rfft(hr_wave_unnotched * hann))[:WIN_SIZE // 2]
        hr_naive, _ = find_peak_bpm(mag_naive, *HR_BAND)
        naive_hr_no_comb.append(hr_naive)

        dph_clean = dphase.copy()
        if not motion_flag and rr_snr > 5.0:
            for mult in (1.0, 2.0, 3.0, 4.0):
                dph_clean = remove_harmonic_ls(dph_clean, mult * rr_hz)
        hr_wave = zero_phase_sos(dph_clean, HR_SOS)

        mag_hr = np.abs(np.fft.rfft(hr_wave * hann))[:WIN_SIZE // 2]
        hr_raw, hr_snr = find_peak_bpm(mag_hr, *HR_BAND)

        # Ch0 baseline SNR
        dph0 = np.concatenate([[0.0], np.diff(phase_ch0) * FS])
        if not motion_flag and rr_snr > 5.0:
            for mult in (1.0, 2.0, 3.0, 4.0):
                dph0 = remove_harmonic_ls(dph0, mult * rr_hz)
        hr0 = zero_phase_sos(dph0, HR_SOS)
        mag_ch0 = np.abs(np.fft.rfft(hr0 * hann))[:WIN_SIZE // 2]
        _, ch0_snr = find_peak_bpm(mag_ch0, *HR_BAND)
        mrc_gain = hr_snr - ch0_snr

        hr_vt = vt_hr.update(mag_hr, motion_flag)
        snr_norm = float(np.clip((hr_snr - 4.0) / 14.0, 0.0, 1.0))
        mot_pen = float(np.clip(1.0 - (motion_idx - 5.0) / 10.0, 0.0, 1.0))
        sqi = snr_norm * mot_pen

        rr_kf = kf_rr.update(rr_raw, sqi, motion_flag)
        hr_kf = kf_hr.update(hr_vt, sqi, motion_flag)

        records.append([
            t[end_idx - 1], rr_raw, hr_raw, hr_vt, rr_kf, hr_kf,
            rr_snr, hr_snr, ch0_snr, mrc_gain, motion_idx, sqi, motion_flag, ci0, cq0
        ])

        if snap is None and t[end_idx - 1] >= 48.0:
            snap = {
                "t_win": t[start_idx:end_idx],
                "i0_raw": i_mat[start_idx:end_idx, 0],
                "q0_raw": q_mat[start_idx:end_idx, 0],
                "i0_cal": di0,
                "q0_cal": dq0,
                "phase_fused": phase_fused,
                "rr_wave": rr_wave,
                "hr_wave": hr_wave,
                "freqs": np.arange(WIN_SIZE // 2) * (FS / WIN_SIZE),
                "mag_hr": mag_hr,
                "mag_ch0": mag_ch0,
                "weights": weights,
            }

    return np.asarray(records, dtype=np.float64), np.asarray(naive_hr_no_comb, dtype=np.float64), snap
