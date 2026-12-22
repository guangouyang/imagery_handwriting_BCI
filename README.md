# Decoding 26-Class Handwriting Imagery From Scalp EEG (`OmniEEG-Handwriting`)

PyTorch code, Google Colab notebooks, and benchmark evaluation suite for **26-class English letter (`A`–`Z`) handwriting-imagery decoding from non-invasive 24-channel scalp EEG** across 50 one-hour recording sessions (`5` participants × `10` visits = `39,000` trials; `300` trials per letter per participant; chance level = `3.85%`).

---

## Highlights

- **Baseline Guided Cross-Attention Architecture** ([`ensemble_time_TF_long_short.ipynb`](ensemble_time_TF_long_short.ipynb), [`time_tf_long_short_p1.py`](time_tf_long_short_p1.py)):
  - Uncollapsed 2D `(Time × 24-Electrode)` temporal CNN + per-electrode causal self-attention + staged time-series-guided time-frequency (`cmor1.5-1.0`) cross-attention fusion (`0–2000 ms`) combined with an early visuomotor specialist (`100–600 ms`).
- **Improved Multi-Paradigm `OmniEEG-Handwriting` Decoder** ([`improved_handwriting_bci.py`](improved_handwriting_bci.py), [`improved_handwriting_bci_colab.ipynb`](improved_handwriting_bci_colab.ipynb)):
  1. **Stream A — Multi-Resolution Dual-Reference `Pyramid-DualRef-AssembleNet++`**:
     - Computes Complex Morlet (`cmor1.5-1.0`) 5-band log-power over the full `[-1000, +3000] ms` epoch on GPU before cropping (eliminating $t = 0$ wavelet boundary distortion).
     - Pairs a dedicated `150 ms` stroke-scale branch (`CAR-64++`) and a 3-scale `[70, 150, 310] ms` branch (`CAR-96++`) on unclipped Common Average Reference (`CAR`) with a leak-free Session-Scalar RMS normalized **3D Spherical-Spline Surface Laplacian (`CSD-96++`, Perrin et al., 1989)** computed from the exact 24-channel Smarting montage ([`modal_lab/chanlocs_24.json`](modal_lab/chanlocs_24.json)), weighted via label-free inter-seed agreement.
     - Fuses all 24 per-electrode causal self-attention projections via batched `torch.bmm` + `F.scaled_dot_product_attention` with band-checkpointed TF projection (`~6×` faster training under FP16 AMP).
  2. **Stream B — Spatially-Aligned Oscillatory Specialist (`FB-ConvNeXt-TCN`)**:
     - Leak-free regularized session Euclidean Alignment + 8-view filter-bank time series ($\delta/\theta/\mu/\beta$ + $\mu/\beta$ CSD) + 16-channel pre-stimulus baseline-corrected ERD/ERS Morlet spectrogram + dilated `ConvNeXt-TCN` (`dilation = 1, 2, 4, 8`) trained with trial Mixup and SWA.
     - Fused with Stream A using a **strictly unsupervised predictive-confidence gate** $g_{\text{CNX}} = \text{clip}((\bar{p}_{\max} - 0.180) / 0.045, 0, 1)$ requiring **zero validation labels**.
  3. **Stream C — Leak-Free 5-Subject Spatial-Adapter Transfer (`MS-AssembleNet++`)**:
     - Pretrains a shared 2D Spatio-Temporal Axial-Attention backbone with per-subject `24 × 24` `SubjectSpatialAdapter` heads across all `35,100` training trials (`5 × 7,020`, holding out all validation trials completely) before per-subject fine-tuning ([`modal_lab/local_2dsplit_pyramid_and_ms.py`](modal_lab/local_2dsplit_pyramid_and_ms.py)).

---

## Validation Benchmarks (All 5 Participants, Zero Test-Set Leakage)

### 1. Exact 2D Colab Stratified Split (`stratify=(label-1).T, test_size=0.1, random_state=42`)
Full per-subject metrics and exact paired McNemar tests are stored in [`modal_lab/final_colab2d_report.json`](modal_lab/final_colab2d_report.json) (see [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) for full ablations, 1D split, unseen-day cross-session, and post-sensory `[600, 2600] ms` results):

| Model / Paradigm | Sub 1 | Sub 2 | Sub 3 | Sub 4 | Sub 5 | **5-Sub Mean** | **Pooled McNemar $p$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`1×` Single-Seed Mean)** | 31.49% | 11.82% | 11.13% | 8.79% | 14.82% | **15.61%** | — |
| **Baseline (`5×` Ensemble)** | 34.36%* | 13.33% | 12.69% | 9.49% | 15.51% | **17.08%** | *Reference* |
| `DualRef-96++` (`CAR + Spherical-Spline CSD`, `5×`) | 33.85% | **13.72%** | **13.72%** | 9.10% | 17.95% | **17.67%** | — |
| `Pyramid-DualRef-AssembleNet++` (`Stream A`, `5×`) | 33.97% | 13.21% | 12.82% | **9.62%** | 18.33% | **17.59%** | — |
| `FB-ConvNeXt-TCN` (`Stream B` Oscillatory Specialist, `5×`) | 24.87% | 8.33% | 8.59% | 6.67% | **22.69%** | **14.23%** | — |
| **`OmniEEG-Within` (Within-Subject `A + Gated B`)** | **35.77%** | 13.21% | 12.82% | **9.62%** | **21.15%** | **18.51% (`+1.44%`)** | **$p = 8.40 \times 10^{-4}$** |
| **Flagship `OmniEEG` (Fixed A-Priori Weights `A + B + C`)** | **35.64%** | **13.72%** | **13.33%** | 9.49% | **21.67%** | **18.77% (`+1.69%`)** | **$p = 1.46 \times 10^{-4}$** |
| **Flagship `OmniEEG` (Out-of-Fold `LOSO` Weights)** | **35.90%** | **13.72%** | **13.85%** | **9.62%** | **21.28%** | **18.87% (`+1.79%`)** | **$p = 5.14 \times 10^{-5}$** |
| **10k-Word Brown Decoding (Uniform Top-1: `Base` $\rightarrow$ `OmniEEG`)** | 52.1% $\rightarrow$ **57.2%** | 4.6% $\rightarrow$ **5.9%** | 3.1% $\rightarrow$ **3.8%** | 1.7% $\rightarrow$ 1.5% | 11.7% $\rightarrow$ **20.7%** | **14.64% $\rightarrow$ 17.82%** | — |

*\*Unseeded single runs of `ensemble_time_TF_long_short.ipynb` on Participant 1 fluctuate between `34.36%` and `35.00%`; `OmniEEG` (`35.77%–35.90%`) exceeds both, and reaches **`91.57%` exact-word accuracy on 10-letter words**.*

### 2. Harder 1D Stratified Split, Unseen-Day Cross-Session & Pure Post-Sensory `[600, 2600] ms`
- **1D Stratified Split (`stratify=labels`)**: Baseline `5×` mean `16.36%` (`28.59%` Sub 1, `17.95%` Sub 5) $\rightarrow$ **`OmniEEG` `18.44%` (`+2.08%`)** (**`33.72%`** Sub 1, **`24.74%`** Sub 5; [`modal_lab/final_comprehensive_report.json`](modal_lab/final_comprehensive_report.json)).
- **Unseen-Day Cross-Session (`Train Sessions 1–8` $\rightarrow$ `Test Sessions 9–10`)**: Improves Participant 1 from `26.03%` $\rightarrow$ **`28.65%`** ($+2.63\%$, exact paired McNemar $p = 0.00113$) and lifts the 5-subject mean from `12.46%` $\rightarrow$ **`12.91%`**.
- **Pure Post-Sensory Sustained Imagery (`[600, 2600] ms`, zero `< 600 ms` visual ERP)**: Reaches **`11.03%`** on Participants 1 and 5 (nearly $3\times$ the `3.85%` chance level, $p < 10^{-10}$).

---

## Dataset Download & Format

- Participant 1 EEG `.mat` file download link (also listed in [`data`](data)):
  - <https://drive.google.com/file/d/1j9Iv8UEJg47YjZ1hwqmM71ItmUSEvNL7/view?usp=sharing>
- Place `1.mat` (and `2.mat`–`5.mat`) inside `./mat/` (for local CLI execution) or `/content/drive/My Drive/` (for Google Colab).
- Each `.mat` file contains:
  - `data`: `float` array of shape `(24, 400, 7800)` — `24` Smarting electrodes (`100 Hz`, `-1000 ms` to `+3000 ms`, visual cue onset at sample `100`, common average referenced, `1–45 Hz` filtered).
  - `label`: `int` array of shape `(1, 7800)` with letter labels `1..26` (`A`–`Z`, `300` trials per letter across `10` recording sessions of `780` trials each).

---

## Quickstart

### Option A: Google Colab Web UI (`A100`, `L4`, or `T4`)
Open [`improved_handwriting_bci_colab.ipynb`](improved_handwriting_bci_colab.ipynb) in Google Colab with `1.mat`–`5.mat` in your Google Drive root (`/content/drive/My Drive/`) and click **Run all**.

### Option B: Local Python CLI
```bash
pip install -r requirements.txt

# Run the improved within-subject multi-paradigm decoder on the exact 2D Colab split
python improved_handwriting_bci.py --data-dir ./mat --subjects 1 2 3 4 5 --split-mode notebook

# Run unseen-day cross-session evaluation (Train Sessions 1-8 -> Test Sessions 9-10)
python improved_handwriting_bci.py --data-dir ./mat --subjects 1 2 3 4 5 --split-mode cross_session --fold-idx 0

# Run strictly post-sensory sustained motor imagery ([600, 2600] ms)
python improved_handwriting_bci.py --data-dir ./mat --subjects 1 2 3 4 5 --window-mode sustained_only
```

---

## Repository Layout

| File / Folder | Description |
| :--- | :--- |
| [`improved_handwriting_bci.py`](improved_handwriting_bci.py) | Standalone production PyTorch CLI (`Pyramid-DualRef-AssembleNet++` + Confidence-Gated `FB-ConvNeXt-TCN`) |
| [`improved_handwriting_bci_colab.ipynb`](improved_handwriting_bci_colab.ipynb) | Ready-to-run Google Colab notebook (`A100 High-RAM` / `L4` / `T4`) |
| [`ensemble_time_TF_long_short.ipynb`](ensemble_time_TF_long_short.ipynb) | Original baseline notebook reproducing `35.00%` validation accuracy on Participant 1 |
| [`time_tf_long_short_p1.py`](time_tf_long_short_p1.py) | Original Participant 1 baseline Python script |
| [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) | Detailed architectural analysis, surgical ablations, and multi-split statistical & word-decoding tables |
| [`modal_lab/colab_2dsplit_runner.py`](modal_lab/colab_2dsplit_runner.py) | Exact 2D-split baseline reproduction + `DualRef-AssembleNet++` + `FB-ConvNeXt-TCN` benchmark runner |
| [`modal_lab/local_2dsplit_pyramid_and_ms.py`](modal_lab/local_2dsplit_pyramid_and_ms.py) | `CAR-64++` Multi-Resolution Pyramid branch + 3-seed `35,100`-trial Multi-Subject Spatial-Adapter Transfer |
| [`modal_lab/final_evaluation_2d.py`](modal_lab/final_evaluation_2d.py) | Leak-free statistical & 10,000-word Brown-corpus Bayesian word-decoding evaluator (2D Colab split) |
| [`modal_lab/final_colab2d_report.json`](modal_lab/final_colab2d_report.json) | Complete JSON metrics across all 5 participants on the 2D Colab split |
| [`modal_lab/final_comprehensive_report.json`](modal_lab/final_comprehensive_report.json) | Complete JSON metrics on the 1D split, Cross-Session (`Days 1–8 -> 9–10`), and Post-Sensory (`[600, 2600] ms`) |
| [`modal_lab/chanlocs_24.json`](modal_lab/chanlocs_24.json) | Exact 24-channel Smarting electrode order and 3D spherical coordinates |
| [`modal_lab/`](modal_lab/) | Full exploration & single-factor surgical ablation scripts (`ablation_v4.py`, `explore_suite.py`, `multisubject_transfer.py`, etc.) |
