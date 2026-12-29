# Embedded 4-RX Radar Vital-Signs DSP Engine v2.0 (`embedded-vital-signs-dsp-c`)

[![CI](https://github.com/DwHz/embedded-vital-signs-dsp-c/actions/workflows/ci.yml/badge.svg)](https://github.com/DwHz/embedded-vital-signs-dsp-c/actions/workflows/ci.yml)
[![C99](https://img.shields.io/badge/Standard-ANSI%20C99%20%28-Werror%20-pedantic%29-00599C?style=flat-square&logo=c)](c_core/vital_dsp.c)
[![Zero libm](https://img.shields.io/badge/Runtime-Zero%20libm%20%7C%20Zero%20malloc-00E676?style=flat-square)](c_core/vital_dsp.h)
[![Fixed-Point](https://img.shields.io/badge/Fixed--Point-Zero--FPU%20Q15%2FQ31-B388FF?style=flat-square)](c_core/vital_fixed.c)
[![RAM](https://img.shields.io/badge/4--RX%20Static%20RAM-39.16%20KB-00E5FF?style=flat-square)](c_core/main_bench.c)
[![License: MIT](https://img.shields.io/badge/License-MIT-FFB300?style=flat-square)](LICENSE)

A **production-grade, dependency-free bare-metal ANSI C99 digital signal processing (DSP) engine** for multi-channel (`4-RX MIMO`) non-contact RF/mmWave/UWB radar vital-signs extraction (**Respiration Rate & Heart Rate**), featuring **zero-`libm` `float32` + zero-FPU fixed-point `Q15/Q31` execution paths**, **orthogonal harmonic subspace cancellation**, **online Viterbi time-frequency ridge tracking**, and **GitHub Actions CI bit-level parity verification** against `float64` Python/SciPy.

> **Why v2.0 is built this way:** Production radar/sensor firmware fails on real MCUs (STM32 / ESP32-S3 / Cortex-M / DSPs) because of static clutter arcs, I/Q gain/phase mismatch, heterogeneous antenna SNR, **respiration harmonics crossing directly over the heartbeat frequency**, sudden body-motion bursts, heap fragmentation, and heavy `libm`/FPU bottlenecks. Every stage in this repo solves one of those real hardware failure modes inside a deterministic, `malloc`-free C99 architecture with 15 automated unit tests.

---

## Visual Verification Results

### 1. 4-RX Coherent MRC Fusion (+4.25 dB SNR) & Motion-Burst Rejection

![Bare-Metal C99 4-RX Vital-Signs DSP Pipeline](assets/pipeline_comparison.png)

### 2. Tri-Precision Verification: `float64` SciPy vs. Zero-`libm` `float32` C99 vs. Zero-FPU `Q15/Q31`

![Tri-Precision Parity Verification](assets/c_vs_python_parity.png)

### 3. Stress Test: 3rd Respiration Harmonic (`3 × f_RR`) Sweeping Directly Across Heart Rate

Naive FFT peak-picking locks onto the stronger 3rd breathing harmonic (`58.5 → 79.5 BPM`), failing with `4.42 BPM` MAE. Orthogonal Least-Squares harmonic projection + online Viterbi DP ridge tracking slices cleanly across the crossing (`1.35 BPM` MAE, **-69.5% error reduction**):

![Harmonic Crossing Stress Test](assets/harmonic_crossing_stress.png)

---

## Verified Benchmark & Unit-Test Summary

Compiled cleanly with **zero warnings** under strict `-Wall -Wextra -Werror -pedantic -std=c99` (GCC) and `/W4 /O2` (MSVC), linking **zero `-lm`** for the production benchmark binary:

| Category | Metric | Verified Result |
| :--- | :--- | :--- |
| **Memory & Footprint** | Dynamic Heap (`malloc`) | **0 bytes** (`malloc`-free) |
| | Static 4-RX Engine State (`VitalDspState`) | **40,096 bytes (39.16 KB)** |
| | Math Library Dependency (`-lm`) | **Zero `libm`** (`<math.h>` unused in `c_core/`) |
| **Compute Latency** | 4-RX MRC + LS Comb + Viterbi + Q15 + CV Kalman | **101.5 µs / 512-pt window** (PC x64 `/O2`) |
| **Zero-`libm` Math Kernel** | `vs_sqrtf` / `vs_sinf` / `vs_cosf` / `vs_atan2f` / `vs_log10f` | **`1.19e-7` / `3.58e-7` / `6.67e-7` / `1.91e-6 rad` / `1.19e-7`** |
| **FFT & Calibration** | 512-pt Zero-`libm` Radix-2 FFT Parseval Error | **`5.96e-7`** |
| | `O(N)` Kasa Circle Fit on 140° Partial Arc | **`4.30e-7`** center recovery error |
| **Multi-Channel Gain** | 4-RX Coherent MRC vs. Single Channel (Ch0) | **`+4.25 dB` average HR spectral SNR gain** |
| **Tri-Precision Parity** | C99 `float32` vs. SciPy `float64` Max `\|ΔRR\|` / `\|ΔHR\|` | **`0.00012 BPM` / `0.00032 BPM`** |
| | Zero-FPU `Q15/Q31` vs. `float32` Steady-State MAE | **`0.001 BPM`** (`0.64 BPM` vs. Ground Truth) |
| **Robustness Benchmarks** | Steady-State Accuracy (4-RX C99) | **RR: `0.31 BPM` \| HR: `0.60 BPM`** |
| | 3.8 mm Motion Burst Full-Track HR MAE | **`3.90 BPM` (Raw) → `1.31 BPM` (-66.4%)** |
| | `3×f_RR` Harmonic-Crossing Stress Test HR MAE | **`4.42 BPM` (Naive FFT) → `1.35 BPM` (-69.5%)** |
| **Automated CI Tests** | `tests/test_vital_dsp.c` | **15 / 15 PASSED** (GitHub Actions CI) |

---

## Signal Processing Architecture

```mermaid
flowchart LR
    A["4-RX Raw Baseband I/Q\n(50 Hz Ring Buffers)"] --> B["Per-Ch Kasa Circle Fit\n+ I/Q Imbalance Whitening"]
    B --> C["Polarity-Aligned\n4-RX Coherent MRC Fusion"]
    C --> D["Phase-Velocity RMS\nMotion Burst Detector"]
    C --> E["4th-Order Zero-Phase\nRR Bandpass + 512-pt FFT"]
    C --> F["1st-Diff Pre-Emphasis +\nOrthogonal LS Harmonic\nSubspace Removal (1x-4x RR)"]
    F --> G["Float32 Zero-libm Branch\n4th-Order BP + 512-pt FFT"]
    F --> H["Zero-FPU Fixed-Point Branch\nQ31 SOS + Q15 Radix-2 FFT"]
    G --> I["Online Forward Viterbi DP\nTime-Frequency Ridge Tracker"]
    E --> J["SQI-Gated 2-State CV\nKalman Trackers (RR & HR)"]
    I --> J
    D --> J
```

### Key Production Engineering Modules
- **Zero-`libm` Math Kernel (`c_core/vital_dsp.c`)**: Self-contained IEEE-754 bit-level Newton-Raphson `vs_sqrtf`, 11th-order range-reduced `vs_sinf`/`vs_cosf`, minimax `vs_atan2f`, and mantissa-split `vs_log10f` achieving full single-precision accuracy without linking `-lm`.
- **Zero-FPU Fixed-Point Q15/Q31 Engine (`c_core/vital_fixed.c`)**: Saturating `Q2.29` 64-bit MAC Direct-Form-II Transposed biquads + per-stage `1/2`-scaled integer-only Q15 Radix-2 FFT + 64-bit integer square root (`vs_isqrt64`) for Cortex-M0/M3/RISC-V cores without FPU.
- **4-RX Polarity-Aligned MRC Fusion**: Estimates per-channel high-frequency noise floor via 2nd-difference variance, aligns inverted antenna phase polarity via inner-product correlation, and weights channels by inverse noise variance (`+4.25 dB` HR SNR gain).
- **Orthogonal Least-Squares Harmonic Cancellation**: Projects out exact sinusoidal harmonics (`1×, 2×, 3×, 4× f_RR`) in `O(N)` with zero IIR edge-ringing transient and razor-sharp `~1/T` spectral width.
- **Online Forward Viterbi DP Ridge Tracker + 2-State CV Kalman**: Penalizes non-physiological inter-frame bin jumps (`O(S^2)` per hop, `S = 16`) and smoothly coasts through severe motion bursts via real-time SQI gating.

---

## Repository Layout

```text
embedded-vital-signs-dsp-c/
├── .github/workflows/ci.yml    # Automated GCC (-Werror -pedantic, zero -lm) + Python CI
├── c_core/
│   ├── vital_dsp.h / .c        # Zero-libm 4-RX MRC + LS Comb + Viterbi + CV Kalman engine
│   ├── vital_fixed.h / .c      # Zero-FPU saturating Q15/Q31 biquad & Q15 Radix-2 FFT kernel
│   └── main_bench.c            # Standalone CLI multi-channel benchmark & CSV trace exporter
├── tests/
│   └── test_vital_dsp.c        # 15 automated unit tests (math, Kasa, Parseval, Q15, 4-RX MRC)
├── python_ref/
│   ├── generate_synthetic_iq.py # 4-RX motion + 3x harmonic-crossing physical datasets
│   ├── vital_dsp_ref.py        # Bit-aligned float64 Python/SciPy reference
│   └── verify_and_plot.py      # Tri-precision parity verifier & 3 dark-mode showcase plotters
├── assets/
│   ├── pipeline_comparison.png
│   ├── c_vs_python_parity.png
│   └── harmonic_crossing_stress.png
├── CMakeLists.txt
└── LICENSE (MIT)
```

---

## Quick Start (Build, Unit-Test & Reproduce All 3 Figures)

```bash
# 1. Generate both 4-RX synthetic benchmarks (motion burst + harmonic crossing)
python python_ref/generate_synthetic_iq.py

# 2. Compile bare-metal C99 engine (ZERO -lm!) & unit test suite (GCC / Clang)
mkdir -p build outputs
gcc -O2 -Wall -Wextra -Werror -pedantic -std=c99 -Ic_core \
    c_core/vital_dsp.c c_core/vital_fixed.c c_core/main_bench.c -o build/vital_bench
gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic_core \
    c_core/vital_dsp.c c_core/vital_fixed.c tests/test_vital_dsp.c -lm -o build/test_vital_dsp

# 3. Run all 15 unit tests & both 4-RX benchmarks
./build/test_vital_dsp
./build/vital_bench data/synthetic_4ch_iq_motion.csv outputs/c_trace_v2.csv 4
./build/vital_bench data/harmonic_crossing_stress.csv outputs/c_trace_stress.csv 4

# 4. Run tri-precision parity checks & regenerate dark-mode showcase figures
pip install numpy scipy matplotlib
python python_ref/verify_and_plot.py
```

---

## About the Author & Engineering Services

Built by **Hongzhou Du (`DwHz`)** — Ph.D. Candidate in Signal Processing & Automotive mmWave/THz Radar, based in the **Shenzhen / Zhuhai hardware corridor, China**.

Available for international hardware startups, R&D teams, and research labs:
- **Algorithm-to-Embedded-C Porting**: MATLAB/Python DSP → zero-`libm`, `malloc`-free `float32` or fixed-point `Q15/Q31` C99/C++ for STM32, ESP32-S3, Cortex-M, FreeRTOS, and DSPs with bit-exact parity harnesses.
- **Radar & Sensor Signal Processing**: 60/77 GHz mmWave, UWB, IMU, industrial vibration/PHM, acoustic arrays, and biomedical PPG/ECG.
- **China Lab-Grade Bench Testing & Prototyping**: Rapid local sensor/module procurement, instrument-verified noise/waveform testing, and firmware bring-up.

- **LinkedIn:** [linkedin.com/in/hongzhou-du](https://www.linkedin.com/in/hongzhou-du/)
- **Contact:** `duhz4106@tju.edu.cn`
