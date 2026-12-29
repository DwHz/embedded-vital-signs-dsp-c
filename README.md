# Embedded Vital-Signs DSP in Bare-Metal ANSI C99 (`embedded-vital-signs-dsp-c`)

[![C99](https://img.shields.io/badge/Standard-ANSI%20C99-00599C?style=flat-square&logo=c)](c_core/vital_dsp.c)
[![Zero libm](https://img.shields.io/badge/Dependencies-Zero%20libm%20%7C%20Zero%20malloc-00E676?style=flat-square)](c_core/vital_dsp.h)
[![RAM](https://img.shields.io/badge/Static%20RAM-22.05%20KB-00E5FF?style=flat-square)](c_core/main_bench.c)
[![License: MIT](https://img.shields.io/badge/License-MIT-FFB300?style=flat-square)](LICENSE)

A **production-style, dependency-free bare-metal C99 digital signal processing (DSP) engine** for non-contact RF/mmWave/UWB radar vital-signs extraction (**Respiration Rate & Heart Rate**), paired with a double-precision Python/SciPy reference implementation for bit-level parity verification.

> **Why this repository exists:** Moving a radar/sensor DSP algorithm from MATLAB or Python onto a resource-constrained microcontroller (STM32 / ESP32 / Cortex-M / DSP) fails in the real world because of static clutter, I/Q imbalance, respiration harmonic leakage, body motion bursts, heap fragmentation, and `libm` overhead. This codebase demonstrates a clean, deterministic, MCU-ready pipeline verified to **< 0.0002 BPM** numerical parity against `float64` SciPy.

---

## Visual Verification Results

### 1. Full DSP Pipeline & Motion-Artifact Rejection (Bare-Metal C99 Output)

![Bare-Metal C99 Vital-Signs DSP Pipeline](assets/pipeline_comparison.png)

### 2. Zero-`libm` ANSI C99 (`float32`) vs. Python/SciPy (`float64`) Numerical Parity

![C99 vs Python Parity and STFT Spectrogram](assets/c_vs_python_parity.png)

---

## Verified Benchmark Summary

Evaluated on a 65-second synthetic 60 GHz baseband I/Q stream (`fs = 50 Hz`, 3,250 samples, strong static DC clutter `(+1.45, -0.92)`, +16% gain imbalance, 8.5° quadrature phase error, AWGN, and a 3.8 mm body-motion burst at `t = 24–29 s`):

| Metric | Verified Result | Notes |
| :--- | :--- | :--- |
| **Dynamic Heap Allocation** | **0 bytes (`malloc`-free)** | 100% caller-owned static struct |
| **Static RAM Footprint** | **22,584 bytes (22.05 KB)** | Fits comfortably inside STM32 / ESP32-S3 SRAM |
| **Runtime Math Library** | **Zero `libm` (`<math.h>`)** | Custom `sqrtf`, `sinf`, `cosf`, `atan2f`, `log10f` |
| **Avg. Processing Latency** | **18.50 µs / 512-pt window** | MSVC `/O2` x64 (typically ~1.5–4 ms on Cortex-M4F/ESP32-S3) |
| **C99 vs. Python/SciPy Max `\|ΔRR\|`** | **0.00012 BPM** | MAE: `0.00005 BPM` across 110 windows |
| **C99 vs. Python/SciPy Max `\|ΔHR\|`** | **0.00008 BPM** | MAE: `0.00004 BPM` across 110 windows |
| **Steady-State Accuracy (C99)** | **RR: 0.36 BPM \| HR: 0.49 BPM** | Window-midpoint aligned ground truth |
| **Motion Burst Rejection (Full Track HR MAE)** | **3.69 BPM → 1.43 BPM** | **61.2% error reduction** via SQI-gated Kalman coasting |

---

## Signal Processing Architecture

```mermaid
flowchart LR
    A["Raw Baseband I/Q\n(50 Hz Streaming Ring)"] --> B["Kasa Algebraic Circle Fit\n+ I/Q Imbalance Whitening"]
    B --> C["Custom atan2 Phase\nUnwrap & Linear Detrend"]
    C --> D["Phase-Velocity RMS\nMotion Burst Detector"]
    C --> E["4th-Order Zero-Phase\nSOS BP (0.12-0.55 Hz)"]
    C --> F["1st-Diff Pre-Emphasis +\nSOS BP (0.85-2.30 Hz)"]
    E --> G["512-pt In-Place Radix-2 FFT\n+ Parabolic Peak Interp"]
    F --> H["512-pt FFT + 2nd/3rd RR\nHarmonic Suppression"]
    G --> I["SQI-Gated 1D Kalman\nRR & HR Trackers"]
    H --> I
    D --> I
```

### Engineering Highlights (`c_core/vital_dsp.c`)
- **Zero-`libm` Math Kernel**: Self-contained IEEE-754 bit-level Newton-Raphson `vs_sqrtf`, range-reduced 9th-order `vs_sinf`/`vs_cosf`, minimax `vs_atan2f`, and IEEE-754 mantissa-split `vs_log10f` — zero `-lm` linkage required.
- **Kasa Algebraic Circle Fitting**: Recovers true static clutter DC center `(c_I, c_Q)` in `O(N)` even on partial phase arcs where naive mean subtraction introduces severe distortion.
- **Respiration Harmonic Suppression**: Combines first-difference pre-emphasis (`+6 dB/octave` high-pass slope) with dynamic spectral attenuation around `2 * f_RR` and `3 * f_RR` to prevent heartbeat lock onto breathing harmonics.
- **SQI-Gated Kalman Coasting**: Fuses band spectral SNR and phase-velocity RMS into a real-time Signal Quality Index (`SQI ∈ [0, 1]`), cleanly rejecting transient motion bursts without corrupting the tracker state.

---

## Repository Layout

```text
embedded-vital-signs-dsp-c/
├── c_core/
│   ├── vital_dsp.h             # Public streaming API & zero-heap state struct
│   ├── vital_dsp.c             # Pure ANSI C99 zero-libm DSP engine
│   └── main_bench.c            # Standalone CLI benchmark & CSV trace dumper
├── python_ref/
│   ├── generate_synthetic_iq.py # 60 GHz synthetic I/Q + clutter + motion generator
│   ├── vital_dsp_ref.py        # Double-precision Python/SciPy reference pipeline
│   └── verify_and_plot.py      # C99 vs Python parity checker & dark-mode plotter
├── assets/
│   ├── pipeline_comparison.png # 4-panel dark-mode engineering showcase
│   └── c_vs_python_parity.png  # Residual parity & STFT ridge plot
├── CMakeLists.txt
└── LICENSE (MIT)
```

---

## Quick Start (Build & Reproduce Parity Verification)

### 1. Generate Synthetic 60 GHz Baseband I/Q Dataset
```bash
python python_ref/generate_synthetic_iq.py
```

### 2. Compile & Run Bare-Metal C99 Benchmark (No `-lm` Needed!)
**Linux / macOS (GCC / Clang):**
```bash
mkdir -p build outputs
gcc -O2 -Wall -Wextra -std=c99 c_core/vital_dsp.c c_core/main_bench.c -o build/vital_bench
./build/vital_bench data/synthetic_iq_motion.csv outputs/c_trace.csv
```

**Windows (MSVC Developer Command Prompt):**
```bat
mkdir build outputs
cl /O2 /W4 /D_CRT_SECURE_NO_WARNINGS c_core\vital_dsp.c c_core\main_bench.c /Fo:build\ /Fe:build\vital_bench.exe
build\vital_bench.exe data\synthetic_iq_motion.csv outputs\c_trace.csv
```

**Or via CMake:**
```bash
cmake -B build && cmake --build build --config Release
```

### 3. Verify Bit-Level Parity & Regenerate Plots
```bash
pip install numpy scipy matplotlib
python python_ref/verify_and_plot.py
```

---

## About the Author & Engineering Consulting

Built by **Hongzhou Du** (`DwHz`) — Ph.D. Candidate in Signal Processing & Automotive mmWave/THz Radar, based in the **Shenzhen / Zhuhai hardware corridor, China**.

I help hardware startups, R&D teams, and research labs worldwide with:
- **Algorithm-to-Embedded-C Porting**: Converting MATLAB/Python DSP & sensing pipelines (mmWave, UWB, IMU, acoustics, bio-signals) into deterministic, low-RAM bare-metal C/C++ for STM32, ESP32, Cortex-M, and DSPs.
- **Radar & Sensor Signal Processing**: Clutter removal, DoA/beamforming, VMD/EMD/STFT time-frequency analysis, Kalman/sensor fusion, and edge AI compression.
- **China Lab-Grade Hardware Testing & Prototyping**: Rapid local sensor/module procurement, instrument-verified noise/power/waveform benchmarking, and prototype firmware delivery.

*For consulting, custom DSP prototyping, or technical verification inquiries, reach out via GitHub or Upwork.*
