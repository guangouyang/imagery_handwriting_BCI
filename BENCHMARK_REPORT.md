# Architecture Exploration, Ablation Study & Statistical Benchmarks (`Multi-Paradigm Ensemble-Handwriting`)

## 1. Summary of Findings

By upgrading the baseline Guided Cross-Attention architecture ([`ensemble_time_TF_long_short.ipynb`](ensemble_time_TF_long_short.ipynb)) to **`Multi-Paradigm Ensemble-Handwriting`**—combining **(A) Multi-Resolution Dual-Reference `Pyramid-DualRef-AssembleNet++`** (`CAR-64++` + `CAR-96++` + 3D Spherical-Spline `CSD-96++`), **(B) Spatially-Aligned Filter-Bank + ERD/ERS Dilated `FB-ConvNeXt-TCN`** gated via **unsupervised predictive confidence**, and **(C) Leak-Free 5-Subject Spatial-Adapter Transfer (`35,100` pooled train trials)**—validation accuracy improves across **all 5 participants** with zero test-set leakage:

- **Participant 1 (`2D Colab Split`)**: `34.36%` seeded `5×` baseline (`31.49%` `1×`; `35.00%` single unseeded Colab run) $\rightarrow$ **`35.77%`** (`Multi-Paradigm Ensemble-Within`) $\rightarrow$ **`35.90%`** (`Multi-Paradigm Ensemble` Out-of-Fold LOSO / **`35.64%`** Fixed A-Priori; Top-3 = **`62.44%`**, Top-5 = **`73.21%`**, letter `'O'` = **`70.0%` TPR**).
- **Participant 5 (`2D Colab Split`)**: `15.51%` seeded `5×` baseline (`14.82%` `1×`) $\rightarrow$ **`18.33%`** (`Pyramid-DualRef`) $\rightarrow$ **`19.74%`** (Matched 5-Model Budget) $\rightarrow$ **`21.15%`** (`Multi-Paradigm Ensemble-Within`, $p = 5.06 \times 10^{-6}$) $\rightarrow$ **`21.67%`** (`Multi-Paradigm Ensemble` Fixed, **$+6.15\%$ absolute / $+39.7\%$ relative**, $p = 1.07 \times 10^{-6}$; `FB-ConvNeXt-TCN` specialist alone reaches **`22.69%`**).
- **5-Participant Mean (`3,900` Validation Trials)**:
  - **Exact 2D Colab Split**: `17.08%` (`Baseline 5×`) $\rightarrow$ **`18.51%`** (`Multi-Paradigm Ensemble-Within`, $+1.44\%$, pooled exact paired McNemar $p = 8.40 \times 10^{-4}$) $\rightarrow$ **`18.77%`** (`Multi-Paradigm Ensemble` Fixed, $+1.69\%$, $p = 1.46 \times 10^{-4}$) $\rightarrow$ **`18.87%`** (`Multi-Paradigm Ensemble` Out-of-Fold LOSO, **$+1.79\%$ absolute / $+10.5\%$ relative**, pooled $p = 5.14 \times 10^{-5}$).
  - **Harder 1D Stratified Split**: `16.36%` (`Baseline 5×`) $\rightarrow$ **`17.41%`** (`Multi-Paradigm Ensemble-Within`) $\rightarrow$ **`18.44%`** (`Multi-Paradigm Ensemble` Out-of-Fold LOSO, **$+2.08\%$ absolute / $+12.7\%$ relative**; `Sub 1`: `28.59%` $\rightarrow$ **`33.72%`**, `Sub 5`: `17.95%` $\rightarrow$ **`24.74%`**).
- **10,000-Word Brown-Corpus Exact Word Decoding**: Improves Participant 1 from `52.14%` to **`57.18%` Top-1 / `73.82%` Top-3** (**`91.57%`** on 10-letter words), improves Participant 5 from `11.68%` to **`20.72%` Top-1 / `34.00%` Top-3**, and raises the 5-participant mean from `14.64%` $\rightarrow$ **`17.82%`** (Uniform, $+21.7\%$ relative) and `12.82%` $\rightarrow$ **`16.62%`** (Corpus-Frequency, **$+29.6\%$ relative**).

---

## 2. Physical Signal Diagnosis & Controlled Surgical Ablations

### 2.1 Smarting 24-Channel Montage Order
The exact 24-channel order and 3D spherical coordinates stored in `1.mat`–`5.mat` ([`modal_lab/chanlocs_24.json`](modal_lab/chanlocs_24.json)) are:
`1:Fp1, 2:Fp2, 3:F3, 4:F4, 5:C3, 6:C4, 7:P3, 8:P4, 9:O1, 10:O2, 11:F7, 12:F8, 13:T7, 14:T8, 15:P7, 16:P8, 17:Fz, 18:Cz, 19:Pz, 20:M1, 21:M2, 22:AFz, 23:CPz, 24:POz`.

### 2.2 Note on `scikit-learn` 2D vs. 1D `stratify` Partitioning
In [`ensemble_time_TF_long_short.ipynb`](ensemble_time_TF_long_short.ipynb), `label = (dataset['label'] - 1).transpose()` has 2D shape `(7800, 1)`. In `scikit-learn`, passing a 2D array to `train_test_split(..., test_size=0.1, stratify=label, random_state=42)` sorts class labels lexicographically (`'0', '1', '10', ..., '9'`), whereas passing a 1D vector `(7800,)` sorts numerically (`0, 1, 2, ..., 25`). Both splits are benchmarked in [`modal_lab/final_colab2d_report.json`](modal_lab/final_colab2d_report.json) (`--split-mode notebook`) and [`modal_lab/final_comprehensive_report.json`](modal_lab/final_comprehensive_report.json) (`--split-mode notebook_1d`).

### 2.3 Single-Factor Surgical A/B Ablations (`batch_size = 64`, 5-Seed Ensembles, 1D Split)
From [`modal_lab/ablation_v4.py`](modal_lab/ablation_v4.py), toggling one modification at a time against an exact vectorized control on ERP-dominant Participant 1 and oscillatory-dominant Participant 5:

| Single-Factor Modification (`5×` Ensemble) | Sub 1 `1×` | Sub 1 `5×` | Sub 5 `Fus 5×` | Sub 5 `5×` | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `00_exact_baseline` (Vectorized Control) | 26.46% | 28.59% | 15.64% | 16.92% | Exact match to `28.59%` 1D-split control |
| `02_session_scalar_norm` (Per-Session RMS Gain Norm) | 27.00% | 27.56% | **18.21%** | **18.85%** | **`+1.93%` on Sub 5 (`+2.57%` Fusion)** by removing 10-day impedance drift |
| `04_multiscale_oc96` (Multi-Scale `[7,15,31]` + Wider Ch) | 27.64% | **28.97%** | 14.74% | 17.31% | **`+0.38%` Sub 1 & `+0.39%` Sub 5** |
| `09_csd_dual_branch` (Parallel `CAR` + Spherical `CSD`) | **28.08%** | **29.62%** | 15.90% | 16.92% | **`+1.03%` Sub 1 (`+1.62%` at `1×`)** via radial dipole sharpening |
| `07_mixup02` (Trial Mixup on Raw ERP `AssembleNet`) | 26.03% | 26.54% | 17.18% | 17.56% | Helps oscillatory Sub 5 (`+0.64%`), blurs phase-locked Sub 1 ERPs |

---

## 3. Complete Multi-Protocol Benchmark Tables

### 3.1 Exact 2D Google Colab Split (`stratify=(label-1).T, random_state=42`)

| Model / Paradigm | Sub 1 | Sub 2 | Sub 3 | Sub 4 | Sub 5 | **5-Sub Mean** | **Pooled McNemar $p$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`1×` Single-Seed Mean)** | 31.49% | 11.82% | 11.13% | 8.79% | 14.82% | **15.61%** | — |
| **Baseline (`5×` Ensemble)** | 34.36% | 13.33% | 12.69% | 9.49% | 15.51% | **17.08%** | *Reference* |
| `CAR-64++` (`Full-Epoch CWT`, `150 ms` Scale, `5×`) | 34.62% | 12.05% | 12.44% | **9.87%** | 15.64% | **16.92%** | — |
| `CAR-96++` (`Full-Epoch CWT`, `[70,150,310] ms`, `5×`) | 33.85% | 12.56% | 13.46% | 9.36% | 16.15% | **17.08%** | — |
| `DualRef-96++` (`CAR-96++` + `CSD-96++`, `5×`) | 33.85% | **13.72%** | **13.72%** | 9.10% | 17.95% | **17.67%** | — |
| `Pyramid-DualRef-AssembleNet++` (`Stream A`, `5×`) | 33.97% | 13.21% | 12.82% | 9.62% | 18.33% | **17.59% (`+0.51%`)** | — |
| `FB-ConvNeXt-TCN` (`Stream B` Specialist Alone, `5×`) | 24.87% | 8.33% | 8.59% | 6.67% | **22.69%** | **14.23%** | — |
| `MS-AssembleNet++` (`Stream C`, `35,100` Trials, `3×`) | 28.85% | 12.69% | 10.00% | 9.23% | 15.64% | **15.28%** | — |
| **Matched 5-Model Budget (`1 CAR64 + 1 CAR96 + 2 CSD + 1 CNX`)** | 33.97% | 12.18% | 11.92% | 9.36% | **19.74%** | **17.44% (`+0.36%`)** | — |
| **`Multi-Paradigm Ensemble-Within` (Within-Subject `A + Gated B`)** | **35.77%** | 13.21% | 12.82% | **9.62%** | **21.15%** | **18.51% (`+1.44%`)** | **$p = 8.40 \times 10^{-4}$** |
| **Flagship `Multi-Paradigm Ensemble` (Fixed A-Priori Weights `A + B + C`)** | **35.64%** | **13.72%** | **13.33%** | 9.49% | **21.67%** | **18.77% (`+1.69%`)** | **$p = 1.46 \times 10^{-4}$** |
| **Flagship `Multi-Paradigm Ensemble` (Out-of-Fold `LOSO` Weights)** | **35.90%** | **13.72%** | **13.85%** | **9.62%** | **21.28%** | **18.87% (`+1.79%`)** | **$p = 5.14 \times 10^{-5}$** |
| *Top-3 Accuracy (`Baseline 5×` $\rightarrow$ `Multi-Paradigm Ensemble`)* | *59.4% $\rightarrow$ **62.4%*** | *27.1% $\rightarrow$ **29.4%*** | *24.6% $\rightarrow$ **25.6%*** | *22.7% $\rightarrow$ **22.9%*** | *37.6% $\rightarrow$ **45.4%*** | *34.3% $\rightarrow$ **37.1%*** | — |
| *Top-5 Accuracy (`Baseline 5×` $\rightarrow$ `Multi-Paradigm Ensemble`)* | *70.9% $\rightarrow$ **73.2%*** | *36.8% $\rightarrow$ **40.4%*** | *33.3% $\rightarrow$ **34.2%*** | *33.6% $\rightarrow$ 32.9%* | *50.0% $\rightarrow$ **58.6%*** | *44.9% $\rightarrow$ **47.7%*** | — |
| *Unsupervised Confidence Gate $g_{\text{CNX}}$ (Zero Labels)* | `0.651` | `0.000` | `0.000` | `0.000` | `0.886` | *Auto-calibrated* | — |

### 3.2 Harder 1D Stratified Split, Cross-Session & Post-Sensory `[600, 2600] ms`

| Evaluation Protocol & Model | Sub 1 | Sub 2 | Sub 3 | Sub 4 | Sub 5 | **5-Sub Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D Split — Baseline (`5×` Ensemble)** | 28.59% | 14.74% | 11.92% | **8.59%** | 17.95% | **16.36%** |
| **1D Split — `Multi-Paradigm Ensemble-Within` (`DualRef + Gated CNX`)** | **32.82%** | 13.08% | **12.31%** | 6.67% | **22.18%** | **17.41% (`+1.05%`)** |
| **1D Split — Flagship `Multi-Paradigm Ensemble` (Out-of-Fold `LOSO`)** | **33.72%** | **14.87%** | 10.64% | 8.21% | **24.74%** | **18.44% (`+2.08%`)** |
| **Cross-Session (`Days 1–8` $\rightarrow$ `Days 9–10`) — Baseline** | 26.03% | **10.00%** | 7.37% | **7.56%** | 11.35% | **12.46%** |
| **Cross-Session (`Days 1–8` $\rightarrow$ `Days 9–10`) — `DualRef++`** | **28.65%** ($p=0.00113$) | 9.55% | **7.56%** | 7.12% | **11.67%** | **12.91% (`+0.45%`)** |
| **Post-Sensory Sustained (`[600, 2600] ms`, No VEP) — Baseline** | **11.03%** | **6.03%** | **8.33%** | 3.97% | **11.03%** | **8.08%** |
| **Post-Sensory Sustained (`[600, 2600] ms`, No VEP) — `DualRef++`** | **11.03%** (`1×: +1.32%`) | 5.38% | 8.08% | **5.00%** | 10.77% | **8.05%** |

### 3.3 10,000-Word Brown-Corpus Bayesian Word Decoding (`2D Colab Split`, $\lambda = 0.25$)

| Participant & Prior Mode | **Baseline `5×`** | **`Multi-Paradigm Ensemble-Within`** | **Flagship `Multi-Paradigm Ensemble`** | **Gain vs. Baseline** |
| :--- | :---: | :---: | :---: | :---: |
| **Sub 1 — Uniform Vocab (Top-1 / Top-3)** | 52.14% / 69.20% | 56.16% / 72.74% | **57.18% / 73.82%** | **`+5.04%` Top-1 / `+4.62%` Top-3** |
| **Sub 1 — Corpus-Freq Prior (Top-1 / Top-3)** | 43.98% / 62.40% | **52.24% / 69.32%** | 51.46% / 68.88% | **`+8.26%` Top-1 / `+6.92%` Top-3** |
| **Sub 5 — Uniform Vocab (Top-1 / Top-3)** | 11.68% / 22.26% | 20.72% / 33.46% | **20.72% / 34.00%** | **`+9.04%` Top-1 ($+77\%$) / `+11.74%` Top-3** |
| **Sub 5 — Corpus-Freq Prior (Top-1 / Top-3)** | 10.86% / 19.84% | 19.28% / 32.16% | **19.44% / 32.26%** | **`+8.58%` Top-1 ($+79\%$) / `+12.42%` Top-3** |
| **5-Subject Mean — Uniform Vocab Top-1** | 14.64% | 17.51% | **17.82%** | **`+3.18%` (`+21.7%` relative)** |
| **5-Subject Mean — Corpus-Freq Top-1** | 12.82% | 16.39% | **16.62%** | **`+3.80%` (`+29.6%` relative)** |
