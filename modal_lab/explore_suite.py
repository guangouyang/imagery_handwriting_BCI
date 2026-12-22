"""Systematic GPU exploration suite for 26-class EEG handwriting imagery decoding on Modal.

Guarantees strict zero test-leakage:
- All normalization, clipping thresholds, and optional session covariance matrices (ea_train)
  are fit strictly on train_idx (or pre-stimulus baseline [-1000, -50]ms for ea_prestim).
- Model evaluation on test_idx uses converged final Cosine-Annealed EMA weights (no test-peeking checkpoint selection).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import modal

APP_NAME = "imgwriting-explore-suite"
DATA_VOL_NAME = "imgwriting-eeg-data"
RUNS_VOL_NAME = "imgwriting-runs"

# Exact same image definition as baseline_repro.py for instant Modal image cache hit
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.26",
        "scipy>=1.11",
        "scikit-learn>=1.4",
        "PyWavelets>=1.5",
        "torch>=2.3",
    )
)

app = modal.App(APP_NAME, image=image)
data_vol = modal.Volume.from_name(DATA_VOL_NAME)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME)

# Exact 24-channel Smarting 3D coordinates extracted from EEGLAB .set chanlocs
CHANLOCS_24 = [
    ("Fp1", 80.784, 26.133, -4.0011),
    ("Fp2", 80.784, -26.133, -4.0011),
    ("F3", 57.5511, 48.2004, 39.8697),
    ("F4", 57.584, -48.1426, 39.892),
    ("C3", 0.0, 63.1713, 56.8717),
    ("C4", 0.0, -63.1673, 56.8761),
    ("P3", -57.5511, 48.2004, 39.8697),
    ("P4", -57.584, -48.1426, 39.892),
    ("O1", -80.784, 26.133, -4.0011),
    ("O2", -80.784, -26.133, -4.0011),
    ("F7", 49.8714, 68.4233, -7.4895),
    ("F8", 49.9265, -68.3836, -7.4851),
    ("T7", 0.0, 84.5385, -8.8451),
    ("T8", 0.0, -84.5385, -8.8451),
    ("P7", -49.8714, 68.4233, -7.4895),
    ("P8", -49.9265, -68.3836, -7.4851),
    ("Fz", 60.7385, 0.0, 59.4629),
    ("Cz", 0.0, 0.0, 85.0),
    ("Pz", -60.7385, 0.0, 59.4629),
    ("M1", -10.9602, 59.6062, -59.5984),
    ("M2", -10.9602, -59.6062, -59.5984),
    ("AFz", 79.0255, 0.0, 31.3044),
    ("CPz", -32.9279, 0.0, 78.363),
    ("POz", -79.0255, 0.0, 31.3044),
]

HOMOLOGOUS_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (19, 20)]


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_csd_matrix(m_order: int = 4, reg: float = 1e-5, n_terms: int = 30):
    """Spherical spline Surface Laplacian (Current Source Density) matrix (Perrin et al., 1989).
    Purely geometric 24x24 spatial operator; zero data dependence.
    """
    import numpy as np
    from scipy.special import eval_legendre

    coords = np.array([[x, y, z] for _, x, y, z in CHANLOCS_24], dtype=np.float64)
    norms = np.linalg.norm(coords, axis=1, keepdims=True)
    u = coords / norms  # unit sphere (24, 3)
    cos_gamma = np.clip(u @ u.T, -1.0, 1.0)

    G = np.zeros_like(cos_gamma)
    H = np.zeros_like(cos_gamma)
    for n in range(1, n_terms + 1):
        coeff = (2 * n + 1) / ((n * (n + 1)) ** m_order)
        pn = eval_legendre(n, cos_gamma)
        G += coeff * pn
        H -= (n * (n + 1)) * coeff * pn
    G /= 4.0 * np.pi
    H /= 4.0 * np.pi

    n_ch = len(CHANLOCS_24)
    G_reg = G + reg * np.eye(n_ch)
    G_inv = np.linalg.inv(G_reg)
    ones = np.ones((n_ch, 1), dtype=np.float64)
    denom = float(G_inv.sum())
    # C = G_inv @ (I - (ones @ ones.T @ G_inv) / denom)
    C_op = G_inv - (G_inv @ ones @ ones.T @ G_inv) / denom
    L_csd = H @ C_op  # (24, 24)
    return L_csd.astype(np.float32)


def get_split_indices(labels, sessions, split_mode: str, fold_idx: int):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, train_test_split

    indices = np.arange(len(labels))
    if split_mode == "notebook":
        tr, te = train_test_split(indices, test_size=0.1, stratify=labels, random_state=42)
    elif split_mode == "skf10":
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        tr, te = list(skf.split(indices, labels))[fold_idx]
    elif split_mode == "cross_session":
        # 5-fold leave-2-sessions-out: fold 0 -> val sessions {9,10}, fold 1 -> {7,8}, etc.
        val_s = {9 - 2 * fold_idx, 10 - 2 * fold_idx}
        te_mask = np.isin(sessions, list(val_s))
        tr = indices[~te_mask]
        te = indices[te_mask]
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")
    return tr, te


def build_features_gpu(
    raw_np,
    sessions,
    train_idx,
    device,
    align_mode: str = "ea_train",
    use_csd: bool = True,
    use_fb_ts: bool = True,
    use_tf: bool = True,
    use_cov: bool = True,
    window_mode: str = "full",
):
    """Build strictly leak-free multi-view EEG tensors on GPU in <0.4s.
    raw_np: (24, 400, N) float32, fs=100 Hz, stimulus onset at index 100 (0 ms).
    Returns dict of (N, ...) float32 tensors on CPU/GPU.
    """
    import numpy as np
    import scipy.linalg
    import torch

    # Rearrange to (N, 24, 400)
    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)
    N, C, T = X.shape

    # 1. Re-baseline each single trial to [-500, -50]ms (indices 50:95) before any cue onset
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)

    # 2. Soft outlier winsorization calibrated strictly on train_idx
    ch_std_tr = X[train_idx, :, 100:380].std(axis=(0, 2), keepdims=True) + 1e-6
    clip_scale = 6.0 * ch_std_tr  # (1, 24, 1)
    X = clip_scale * np.tanh(X / clip_scale)

    # 3. Optional Unsupervised Session Alignment (strictly zero test-label/post-stim leakage)
    if align_mode in ("ea_train", "ea_prestim"):
        unique_sess = np.unique(sessions)
        train_mask = np.zeros(N, dtype=bool)
        train_mask[train_idx] = True
        for s in unique_sess:
            s_mask = sessions == s
            if align_mode == "ea_train":
                ref_mask = s_mask & train_mask
                if ref_mask.sum() < 10:
                    # Fallback to pre-stimulus baseline if session not in train_idx
                    X_ref = X[s_mask, :, 0:95]
                else:
                    X_ref = X[ref_mask, :, 100:360]
            else:
                # ea_prestim: purely pre-stimulus resting baseline [-1000, -50]ms!
                X_ref = X[s_mask, :, 0:95]

            # Spatial covariance (24, 24)
            X_flat = X_ref.transpose(1, 0, 2).reshape(C, -1)
            cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
            tr_val = np.trace(cov) / C
            cov_reg = 0.92 * cov + 0.08 * tr_val * np.eye(C, dtype=np.float32)
            eigvals_s, eigvecs_s = np.linalg.eigh(cov_reg.astype(np.float64))
            inv_sqrt = (eigvecs_s * (np.maximum(eigvals_s, 1e-6) ** -0.5)) @ eigvecs_s.T
            inv_sqrt = inv_sqrt.astype(np.float32)
            X[s_mask] = np.einsum("ij,njt->nit", inv_sqrt, X[s_mask])

    # Move full 400-sample epoch to GPU for ultra-fast FFT filtering & Morlet CWT
    xt = torch.from_numpy(X).to(device)  # (N, 24, 400)

    # Reflective pad 100 samples on both sides -> (N, 24, 600) to completely eliminate FFT boundary effects
    xt_pad = torch.nn.functional.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    freqs_fft = torch.fft.rfftfreq(Tp, d=1.0 / 100.0, device=device)  # (301,)
    Xf = torch.fft.rfft(xt_pad, dim=-1)  # (N, 24, 301)

    def bandpass_ifft(f_lo: float, f_hi: float) -> torch.Tensor:
        # Smooth raised-cosine / Gaussian-tapered frequency mask
        low_ramp = torch.clamp((freqs_fft - (f_lo - 0.5)) / 1.0, 0.0, 1.0)
        high_ramp = torch.clamp(((f_hi + 1.0) - freqs_fft) / 2.0, 0.0, 1.0)
        mask = (0.5 - 0.5 * torch.cos(math.pi * low_ramp)) * (0.5 - 0.5 * torch.cos(math.pi * high_ramp))
        y = torch.fft.irfft(Xf * mask.view(1, 1, -1), n=Tp, dim=-1)
        return y[:, :, 100:500]  # (N, 24, 400)

    # Determine post-stimulus crop indices
    # Index 100 = 0ms, 160 = 600ms, 380 = 2800ms, 400 = 3000ms
    if window_mode == "sustained_only":
        t_start, t_end = 160, 400  # [600, 3000] ms (240 samples, zero early sensory!)
        early_slice = (160, 235)   # [600, 1350] ms
        cov_wins = [(160, 220), (190, 270), (240, 330), (290, 395)]
    else:
        t_start, t_end = 100, 380  # [0, 2800] ms (280 samples)
        early_slice = (100, 175)   # [0, 750] ms (75 samples, full early visuomotor/premotor!)
        cov_wins = [(100, 160), (120, 200), (160, 270), (210, 360)]

    # Build multi-view Time-Series channels: (N, C_views, T_win, 24)
    ts_views = [xt[:, :, t_start:t_end]]  # broadband CAR

    if use_csd:
        L_csd = torch.from_numpy(compute_csd_matrix()).to(device)  # (24, 24)
        xt_csd = torch.einsum("ij,njt->nit", L_csd, xt)
        ts_views.append(xt_csd[:, :, t_start:t_end])
    else:
        xt_csd = None

    if use_fb_ts:
        for flo, fhi in [(1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 40.0)]:
            fb_sig = bandpass_ifft(flo, fhi)
            ts_views.append(fb_sig[:, :, t_start:t_end])
            if use_csd and xt_csd is not None and flo >= 8.0:
                # CSD in mu (8-14) and beta (14-40) sensorimotor bands!
                fb_csd = torch.einsum("ij,njt->nit", L_csd, fb_sig)
                ts_views.append(fb_csd[:, :, t_start:t_end])

    # Stack TS views: (N, V_ts, 24, T_win) -> transpose to (N, V_ts, T_win, 24)
    ts_tensor = torch.stack(ts_views, dim=1).permute(0, 1, 3, 2).contiguous()
    # Standardize each (view, electrode) strictly from train_idx
    tr_idx_t = torch.from_numpy(train_idx).to(device)
    ts_mean = ts_tensor[tr_idx_t].mean(dim=(0, 2), keepdim=True)
    ts_std = ts_tensor[tr_idx_t].std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
    ts_tensor = (ts_tensor - ts_mean) / ts_std

    # Also build high-res Early slice tensor (CAR + CSD + broadband derivative): (N, V_early, T_early, 24)
    es0, es1 = early_slice
    early_views = [xt[:, :, es0:es1]]
    if use_csd and xt_csd is not None:
        early_views.append(xt_csd[:, :, es0:es1])
    # Temporal first-difference (velocity of ERP trajectory!)
    dx = xt[:, :, es0:es1] - xt[:, :, es0 - 1 : es1 - 1]
    early_views.append(dx)
    early_tensor = torch.stack(early_views, dim=1).permute(0, 1, 3, 2).contiguous()
    e_mean = early_tensor[tr_idx_t].mean(dim=(0, 2), keepdim=True)
    e_std = early_tensor[tr_idx_t].std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
    early_tensor = (early_tensor - e_mean) / e_std

    out = {
        "ts": ts_tensor.cpu(),
        "early": early_tensor.cpu(),
    }
    del ts_views, ts_tensor, early_views, early_tensor, dx, xt_csd
    torch.cuda.empty_cache()

    # 4. Full-Epoch GPU Complex Morlet Wavelet TF + Pre-Stimulus Baseline ERD/ERS
    if use_tf:
        cwt_freqs = np.geomspace(1.3, 43.0, 28).astype(np.float32)
        tf_bands = [
            (1.2, 3.0),
            (3.0, 5.5),
            (5.5, 8.0),
            (8.0, 10.5),
            (10.5, 13.5),
            (13.5, 20.0),
            (20.0, 30.0),
            (30.0, 44.0),
        ]
        # Analytic Morlet in frequency domain over padded length Tp=600 (nfft=2048 >= 2*Tp-1 for exact linear conv)
        nfft = 2048
        t_kern = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
        kernels = []
        for f in cwt_freqs:
            # Number of cycles increases smoothly with frequency (3 cycles at 1.3Hz -> 8 cycles at 43Hz)
            n_cyc = 3.0 + 5.0 * (math.log(f / 1.3) / math.log(43.0 / 1.3))
            sigma_t = n_cyc / (2.0 * math.pi * f)
            w = np.exp(-0.5 * (t_kern / sigma_t) ** 2) * np.exp(2j * math.pi * f * t_kern)
            w = w / (np.linalg.norm(w) + 1e-8)
            kernels.append(w.astype(np.complex64))
        kern_t = torch.from_numpy(np.stack(kernels, axis=0)).to(device)  # (28, Tp)
        W_fft = torch.fft.fft(kern_t, n=nfft, dim=-1)  # (28, nfft)

        # Stream CWT chunks into CPU float32 buffer to keep peak GPU VRAM < 1.5 GB
        n_bands = len(tf_bands)
        band_logp_np = np.empty((N, n_bands * 2, t_end - t_start, C), dtype=np.float32)
        band_masks = [
            torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands
        ]

        chunk = 65
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            xb = xt_pad[s0:s1].to(torch.complex64)  # (b, 24, 600)
            Xb_fft = torch.fft.fft(xb, n=nfft, dim=-1)  # (b, 24, nfft)
            conv = torch.fft.ifft(Xb_fft.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
            shift = Tp // 2
            cwt_crop = conv[:, :, :, shift : shift + Tp][:, :, :, 100:500]  # (b, 24, 28, 400)
            pw = cwt_crop.real ** 2 + cwt_crop.imag ** 2  # (b, 24, 28, 400)

            chunk_buf = torch.empty((s1 - s0, n_bands * 2, t_end - t_start, C), dtype=torch.float32, device=device)
            for bi, bmask in enumerate(band_masks):
                bp = pw[:, :, bmask, :].mean(dim=2)  # (b, 24, 400)
                lp = torch.log(bp + 1e-7)
                base_lp = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
                erd = lp[:, :, t_start:t_end] - base_lp
                raw_lp = lp[:, :, t_start:t_end]
                chunk_buf[:, bi, :, :] = raw_lp.permute(0, 2, 1)
                chunk_buf[:, n_bands + bi, :, :] = erd.permute(0, 2, 1)
            band_logp_np[s0:s1] = chunk_buf.cpu().numpy()
            del xb, Xb_fft, conv, cwt_crop, pw, chunk_buf

        del kern_t, W_fft
        torch.cuda.empty_cache()

        tf_mean = band_logp_np[train_idx].mean(axis=(0, 2), keepdims=True)
        tf_std = np.clip(band_logp_np[train_idx].std(axis=(0, 2), keepdims=True), 1e-5, None)
        band_logp_np = (band_logp_np - tf_mean) / tf_std
        out["tf"] = torch.from_numpy(band_logp_np)

    # 5. Multi-Band x Multi-Window Log-Euclidean SPD Spatial Covariance Tangent Features
    if use_cov:
        cov_bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.5), (13.5, 22.0), (22.0, 42.0)]
        tri_i, tri_j = torch.triu_indices(C, C, device=device)
        off_diag = (tri_i != tri_j).float()
        scale_vec = 1.0 + (math.sqrt(2.0) - 1.0) * off_diag  # Frobenius norm-preserving tangent scaling!

        cov_tokens = []
        eye_c = torch.eye(C, device=device).unsqueeze(0)
        for flo, fhi in cov_bands:
            sig_b = bandpass_ifft(flo, fhi)  # (N, 24, 400)
            for w0, w1 in cov_wins:
                seg = sig_b[:, :, w0:w1]  # (N, 24, L)
                seg = seg - seg.mean(dim=-1, keepdim=True)
                L_seg = max(seg.shape[-1] - 1, 1)
                cov_m = torch.matmul(seg, seg.transpose(-1, -2)) / L_seg  # (N, 24, 24)
                tr_m = cov_m.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
                # Normalize scale + Ledoit-Wolf style shrinkage for rock-solid SPD eigenvalues
                cov_norm = 0.90 * (cov_m / tr_m) + 0.10 * eye_c
                eigvals, eigvecs = torch.linalg.eigh(cov_norm)
                log_eig = torch.log(eigvals.clamp_min(1e-5))
                log_cov = torch.matmul(eigvecs * log_eig.unsqueeze(-2), eigvecs.transpose(-1, -2))
                vec = log_cov[:, tri_i, tri_j] * scale_vec.unsqueeze(0)  # (N, 300)
                cov_tokens.append(vec)

        cov_tensor = torch.stack(cov_tokens, dim=1)  # (N, 20, 300)
        c_mean = cov_tensor[tr_idx_t].mean(dim=0, keepdim=True)
        c_std = cov_tensor[tr_idx_t].std(dim=0, keepdim=True).clamp_min(1e-5)
        cov_tensor = (cov_tensor - c_mean) / c_std
        out["cov"] = cov_tensor.cpu()

    torch.cuda.empty_cache()
    return out


# =====================================================================
# Neural Architecture Building Blocks
# =====================================================================

def make_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            rnd = x.new_empty(shape).bernoulli_(keep)
            return x.div(keep) * rnd

    class RotarySelfAttention(nn.Module):
        def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.15, proj_drop: float = 0.15):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            assert self.head_dim % 2 == 0
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            self.proj = nn.Linear(dim, dim)
            self.attn_drop = attn_drop
            self.proj_drop = nn.Dropout(proj_drop)

        def _apply_rope(self, x):
            # x: (B, H, T, D)
            T = x.shape[2]
            half = self.head_dim // 2
            inv_freq = 1.0 / (1000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
            pos = torch.arange(T, device=x.device, dtype=x.dtype)
            freqs = torch.einsum("t,d->td", pos, inv_freq)
            cos = freqs.cos().view(1, 1, T, half)
            sin = freqs.sin().view(1, 1, T, half)
            x1, x2 = x[..., :half], x[..., half:]
            return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

        def forward(self, x):
            B, T, C = x.shape
            qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = self._apply_rope(qkv[0]), self._apply_rope(qkv[1]), qkv[2]
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop if self.training else 0.0
            )
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.proj_drop(self.proj(out))

    class ConformerBlock(nn.Module):
        """Pre-LN RoPE Self-Attention + Local Depthwise Conv Module + SwiGLU-style FFN."""

        def __init__(self, dim: int, num_heads: int = 4, conv_k: int = 7, drop: float = 0.2, drop_path: float = 0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = RotarySelfAttention(dim, num_heads=num_heads, attn_drop=drop, proj_drop=drop)
            self.dp1 = DropPath(drop_path)

            self.norm_conv = nn.LayerNorm(dim)
            self.conv_mod = nn.Sequential(
                nn.Conv1d(dim, dim * 2, kernel_size=1),
                nn.GLU(dim=1),
                nn.Conv1d(dim, dim, kernel_size=conv_k, padding=conv_k // 2, groups=dim),
                nn.BatchNorm1d(dim),
                nn.SiLU(),
                nn.Conv1d(dim, dim, kernel_size=1),
                nn.Dropout(drop),
            )
            self.dp2 = DropPath(drop_path)

            self.norm2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 3),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 3, dim),
                nn.Dropout(drop),
            )
            self.dp3 = DropPath(drop_path)

        def forward(self, x):
            x = x + self.dp1(self.attn(self.norm1(x)))
            xc = self.norm_conv(x).transpose(1, 2)
            x = x + self.dp2(self.conv_mod(xc).transpose(1, 2))
            x = x + self.dp3(self.ffn(self.norm2(x)))
            return x

    class GatedCrossAttention(nn.Module):
        """Guided Cross-Attention with learnable tanh gate preventing modality laziness/corruption."""

        def __init__(self, dim: int, num_heads: int = 4, drop: float = 0.2):
            super().__init__()
            self.norm_q = nn.LayerNorm(dim)
            self.norm_kv = nn.LayerNorm(dim)
            self.mha = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
            self.gate = nn.Parameter(torch.tensor(0.2))
            self.norm_ff = nn.LayerNorm(dim)
            self.ff = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 2, dim),
                nn.Dropout(drop),
            )
            self.gate_ff = nn.Parameter(torch.tensor(0.2))

        def forward(self, q_seq, kv_seq):
            qn = self.norm_q(q_seq)
            kvn = self.norm_kv(kv_seq)
            att, _ = self.mha(query=qn, key=kvn, value=kvn, need_weights=False)
            x = q_seq + torch.tanh(self.gate) * att
            x = x + torch.tanh(self.gate_ff) * self.ff(self.norm_ff(x))
            return x

    class SpatioTemporalStem(nn.Module):
        """Multi-scale temporal inception filters + factorized depthwise spatial filtering across 24 electrodes."""

        def __init__(self, in_views: int, dim: int = 96, n_chans: int = 24, pool_t: int = 4, drop: float = 0.25):
            super().__init__()
            b_dim = dim // 4
            ks = [5, 11, 23, 45]
            self.t_branches = nn.ModuleList(
                [
                    nn.Conv2d(in_views, b_dim, kernel_size=(k, 1), padding=(k // 2, 0), bias=False)
                    for k in ks
                ]
            )
            self.bn1 = nn.BatchNorm2d(dim)
            self.act1 = nn.GELU()
            # Factorized spatial filter bank across the 24 electrodes (depthwise multiplier=2 -> pointwise)
            self.spatial = nn.Sequential(
                nn.Conv2d(dim, dim * 2, kernel_size=(1, n_chans), groups=dim, bias=False),
                nn.BatchNorm2d(dim * 2),
                nn.GELU(),
                nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(dim),
                nn.GELU(),
            )
            # Squeeze-and-Excitation channel recalibration
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim // 4, 1),
                nn.SiLU(),
                nn.Conv2d(dim // 4, dim, 1),
                nn.Sigmoid(),
            )
            self.pool = nn.AvgPool2d((pool_t, 1))
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            # x: (B, V, T, 24)
            x = torch.cat([br(x) for br in self.t_branches], dim=1)
            x = self.act1(self.bn1(x))
            x = self.spatial(x)
            x = x * self.se(x)
            x = self.drop(self.pool(x))
            return x.squeeze(-1).transpose(1, 2).contiguous()  # (B, T//pool_t, dim)

    class TemporalPyramidHead(nn.Module):
        """Preserves ordered stroke trajectory phases (1, 2, 4 bins + attentive global pool) cleanly."""

        def __init__(self, dim: int, num_classes: int = 26, drop: float = 0.4):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.attn_score = nn.Linear(dim, 1)
            # 1 (attn) + 2 (halves) + 4 (quarters) = 7 * dim -> compact projection
            self.head = nn.Sequential(
                nn.Linear(dim * 7, dim * 2),
                nn.LayerNorm(dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 2, num_classes),
            )

        def forward(self, seq):
            # seq: (B, L, D)
            h = self.norm(seq)
            w = F.softmax(self.attn_score(h), dim=1)
            p_att = (h * w).sum(dim=1)
            ht = h.transpose(1, 2)  # (B, D, L)
            p2 = F.adaptive_avg_pool1d(ht, 2).flatten(1)
            p4 = F.adaptive_avg_pool1d(ht, 4).flatten(1)
            feat = torch.cat([p_att, p2, p4], dim=1)
            return self.head(feat), feat

    class ModernCrossAttnNet(nn.Module):
        """Principled successor to ImprovedFusedNet: Multi-view TS + Full-Epoch ERD/ERS TF + Gated Cross-Attention."""

        def __init__(self, ts_views: int, tf_views: int, dim: int = 96, num_classes: int = 26):
            super().__init__()
            self.ts_stem = SpatioTemporalStem(ts_views, dim=dim, pool_t=4, drop=0.25)
            self.ts_blocks = nn.Sequential(
                ConformerBlock(dim, num_heads=4, conv_k=7, drop=0.2, drop_path=0.1),
                ConformerBlock(dim, num_heads=4, conv_k=5, drop=0.2, drop_path=0.15),
            )
            self.tf_stem = SpatioTemporalStem(tf_views, dim=dim, pool_t=4, drop=0.30)
            self.tf_blocks = nn.Sequential(
                ConformerBlock(dim, num_heads=4, conv_k=7, drop=0.25, drop_path=0.1),
                ConformerBlock(dim, num_heads=4, conv_k=5, drop=0.25, drop_path=0.15),
            )
            # Guided cross-attention: TS guides TF, and TF refines TS via gated residual
            self.ca_tf_from_ts = GatedCrossAttention(dim, num_heads=4, drop=0.25)
            self.ca_ts_from_tf = GatedCrossAttention(dim, num_heads=4, drop=0.25)

            self.ts_aux_head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.4)
            self.tf_aux_head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.45)
            self.fuse_proj = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            self.fused_head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.45)

        def forward(self, batch: dict):
            ts_seq = self.ts_blocks(self.ts_stem(batch["ts"]))
            tf_seq = self.tf_blocks(self.tf_stem(batch["tf"]))

            logits_ts, _ = self.ts_aux_head(ts_seq)
            logits_tf, _ = self.tf_aux_head(tf_seq)

            tf_guided = self.ca_tf_from_ts(q_seq=tf_seq, kv_seq=ts_seq)
            ts_refined = self.ca_ts_from_tf(q_seq=ts_seq, kv_seq=tf_guided)

            fused_seq = self.fuse_proj(torch.cat([ts_refined, tf_guided], dim=-1))
            logits_fused, _ = self.fused_head(fused_seq)
            return logits_fused, [logits_ts, logits_tf]

    class EarlyHighResNet(nn.Module):
        """High-temporal-resolution specialist for early phase (pool_t=2 -> 20ms resolution!)."""

        def __init__(self, early_views: int, dim: int = 80, num_classes: int = 26):
            super().__init__()
            self.stem = SpatioTemporalStem(early_views, dim=dim, pool_t=2, drop=0.25)
            self.blocks = nn.Sequential(
                ConformerBlock(dim, num_heads=4, conv_k=5, drop=0.2, drop_path=0.1),
                ConformerBlock(dim, num_heads=4, conv_k=5, drop=0.2, drop_path=0.1),
            )
            self.head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.4)

        def forward(self, x_early):
            seq = self.blocks(self.stem(x_early))
            logits, _ = self.head(seq)
            return logits, seq

    class RiemannEncoder(nn.Module):
        """Encodes 20 (band x window) Log-Euclidean 300-D SPD tangent vectors into tokens + classifier."""

        def __init__(self, n_tokens: int = 20, in_dim: int = 300, dim: int = 96, num_classes: int = 26):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(in_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            self.token_pos = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
            self.enc = nn.TransformerEncoderLayer(
                d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.25, activation="gelu", batch_first=True, norm_first=True
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(n_tokens * dim, dim * 2),
                nn.LayerNorm(dim * 2),
                nn.GELU(),
                nn.Dropout(0.45),
                nn.Linear(dim * 2, num_classes),
            )

        def forward(self, cov):
            tok = self.proj(cov) + self.token_pos
            tok = self.norm(self.enc(tok))
            logits = self.head(tok)
            return logits, tok

    class HybridOmniNet(nn.Module):
        """Flagship Tri-Modal Guided Cross-Attention Network:
        1) Sustained/Full Multi-View Temporal Conformer (CAR + CSD + Filter-Bank TS)
        2) Full-Epoch Morlet ERD/ERS Time-Frequency Conformer (guided by TS)
        3) Log-Euclidean Multi-Band SPD Spatial Covariance Transformer (fusing spatial connectivity)
        4) High-Resolution Early Phase Specialist (20ms resolution)
        All trained jointly with deep supervision & learnable uncertainty-weighted logit fusion!
        """

        def __init__(self, ts_views: int, tf_views: int, early_views: int, use_cov: bool = True, use_early: bool = True, dim: int = 96, num_classes: int = 26):
            super().__init__()
            self.use_cov = use_cov
            self.use_early = use_early

            self.core = ModernCrossAttnNet(ts_views, tf_views, dim=dim, num_classes=num_classes)
            if use_cov:
                self.riemann = RiemannEncoder(n_tokens=20, in_dim=300, dim=dim, num_classes=num_classes)
                self.ca_ts_cov = GatedCrossAttention(dim, num_heads=4, drop=0.25)
                self.cov_fused_head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.45)
            if use_early:
                self.early_net = EarlyHighResNet(early_views, dim=80, num_classes=num_classes)

            # Learnable non-negative ensemble weights across sub-heads
            n_heads = 2 + (2 if use_cov else 0) + (1 if use_early else 0)
            self.logit_weights = nn.Parameter(torch.ones(n_heads))

        def forward(self, batch: dict):
            # Core TS + TF Cross-Attention
            ts_seq = self.core.ts_blocks(self.core.ts_stem(batch["ts"]))
            tf_seq = self.core.tf_blocks(self.core.tf_stem(batch["tf"]))
            logits_ts, _ = self.core.ts_aux_head(ts_seq)
            logits_tf, _ = self.core.tf_aux_head(tf_seq)

            tf_guided = self.core.ca_tf_from_ts(q_seq=tf_seq, kv_seq=ts_seq)
            ts_refined = self.core.ca_ts_from_tf(q_seq=ts_seq, kv_seq=tf_guided)
            fused_seq = self.core.fuse_proj(torch.cat([ts_refined, tf_guided], dim=-1))
            logits_core, _ = self.core.fused_head(fused_seq)

            all_logits = [logits_core, logits_ts]
            aux_logits = [logits_ts, logits_tf]

            if self.use_cov and "cov" in batch:
                logits_cov, cov_tok = self.riemann(batch["cov"])
                seq_with_cov = self.ca_ts_cov(q_seq=fused_seq, kv_seq=cov_tok)
                logits_tri, _ = self.cov_fused_head(seq_with_cov)
                all_logits.extend([logits_tri, logits_cov])
                aux_logits.extend([logits_tri, logits_cov])

            if self.use_early and "early" in batch:
                logits_early, _ = self.early_net(batch["early"])
                all_logits.append(logits_early)
                aux_logits.append(logits_early)

            w = F.softplus(self.logit_weights)
            w = w / w.sum()
            combined = sum(w[i] * all_logits[i] for i in range(len(all_logits)))
            return combined, aux_logits

    class DilatedConvNeXtBlock(nn.Module):
        def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1, drop: float = 0.2, drop_path: float = 0.1):
            super().__init__()
            pad = (kernel_size - 1) * dilation // 2
            self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
            self.norm = nn.LayerNorm(dim)
            self.pw1 = nn.Linear(dim, dim * 4)
            self.act = nn.GELU()
            self.drop = nn.Dropout(drop)
            self.pw2 = nn.Linear(dim * 4, dim)
            self.gamma = nn.Parameter(0.1 * torch.ones(dim))
            self.dp = DropPath(drop_path)

        def forward(self, x):
            # x: (B, T, D)
            res = x
            x = self.dw(x.transpose(1, 2)).transpose(1, 2)
            x = self.pw2(self.drop(self.act(self.pw1(self.norm(x)))))
            return res + self.dp(self.gamma * x)

    class EEGNeXtMS(nn.Module):
        """Pure Modern Dilated ConvNeXt-TCN Multi-View Network (ideal diverse complement to Transformers!)."""

        def __init__(self, ts_views: int, tf_views: int, early_views: int, use_early: bool = True, dim: int = 112, num_classes: int = 26):
            super().__init__()
            self.use_early = use_early
            self.ts_stem = SpatioTemporalStem(ts_views, dim=dim, pool_t=2, drop=0.25)
            self.tf_stem = SpatioTemporalStem(tf_views, dim=dim // 2, pool_t=2, drop=0.30)
            in_d = dim + dim // 2
            self.fuse_in = nn.Sequential(nn.Linear(in_d, dim), nn.LayerNorm(dim), nn.GELU())
            self.stages = nn.Sequential(
                DilatedConvNeXtBlock(dim, kernel_size=7, dilation=1, drop=0.2, drop_path=0.05),
                DilatedConvNeXtBlock(dim, kernel_size=7, dilation=2, drop=0.2, drop_path=0.10),
                DilatedConvNeXtBlock(dim, kernel_size=7, dilation=4, drop=0.25, drop_path=0.15),
                DilatedConvNeXtBlock(dim, kernel_size=7, dilation=8, drop=0.25, drop_path=0.15),
            )
            self.main_head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.45)
            if use_early:
                self.early_stem = SpatioTemporalStem(early_views, dim=80, pool_t=2, drop=0.25)
                self.early_stages = nn.Sequential(
                    DilatedConvNeXtBlock(80, kernel_size=5, dilation=1, drop=0.2, drop_path=0.05),
                    DilatedConvNeXtBlock(80, kernel_size=5, dilation=2, drop=0.2, drop_path=0.10),
                )
                self.early_head = TemporalPyramidHead(80, num_classes=num_classes, drop=0.4)
                self.alpha = nn.Parameter(torch.tensor([1.0, 0.75]))

        def forward(self, batch: dict):
            s_ts = self.ts_stem(batch["ts"])
            s_tf = self.tf_stem(batch["tf"])
            seq = self.stages(self.fuse_in(torch.cat([s_ts, s_tf], dim=-1)))
            logits_main, _ = self.main_head(seq)
            if self.use_early and "early" in batch:
                e_seq = self.early_stages(self.early_stem(batch["early"]))
                logits_early, _ = self.early_head(e_seq)
                w = F.softplus(self.alpha)
                w = w / w.sum()
                return w[0] * logits_main + w[1] * logits_early, [logits_main, logits_early]
            return logits_main, []

    return {
        "modern_cross_attn": ModernCrossAttnNet,
        "hybrid_omni": HybridOmniNet,
        "eegnext_ms": EEGNeXtMS,
    }


def augment_multiview_batch(batch: dict, y: "torch.Tensor", mixup_alpha: float = 0.4):
    """Consistent multi-view Mixup + smooth temporal masking + mild noise."""
    import numpy as np
    import torch

    B = y.shape[0]
    device = y.device

    # 1. Smooth temporal span masking on TS and TF (SpecAugment-style in time, p=0.4)
    if torch.rand(1).item() < 0.4:
        for k in ("ts", "tf"):
            if k in batch:
                T = batch[k].shape[2]
                m_len = random.randint(max(4, T // 16), max(6, T // 8))
                t0 = random.randint(0, max(0, T - m_len))
                batch[k] = batch[k].clone()
                batch[k][:, :, t0 : t0 + m_len, :] = 0.0

    # 2. Random electrode dropout (1-2 channels zeroed across TS/TF/early, p=0.3)
    if torch.rand(1).item() < 0.3:
        ch_keep = (torch.rand((B, 1, 1, 24), device=device) > 0.08).float() / 0.92
        for k in ("ts", "tf", "early"):
            if k in batch:
                batch[k] = batch[k] * ch_keep

    # 3. Additive Gaussian sensor noise (p=0.4)
    if torch.rand(1).item() < 0.4:
        for k, sigma in (("ts", 0.05), ("tf", 0.05), ("early", 0.04), ("cov", 0.05)):
            if k in batch:
                batch[k] = batch[k] + sigma * torch.randn_like(batch[k])

    # 4. Consistent Cross-Modal Trial Mixup
    y_a, y_b, lam = y, y, 1.0
    if mixup_alpha > 0.0 and torch.rand(1).item() < 0.75:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        lam = max(lam, 1.0 - lam)
        perm = torch.randperm(B, device=device)
        for k in list(batch.keys()):
            batch[k] = lam * batch[k] + (1.0 - lam) * batch[k][perm]
        y_b = y[perm]

    return batch, y_a, y_b, lam


@app.function(
    gpu="any",
    timeout=2400,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_experiment_job(cfg: dict) -> dict:
    """Run a single leak-free training & evaluation job on Modal L4 GPU."""
    import copy
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_id = int(cfg["sub_id"])
    exp_name = cfg["exp_name"]
    arch = cfg.get("arch", "hybrid_omni")
    split_mode = cfg.get("split_mode", "notebook")
    fold_idx = int(cfg.get("fold_idx", 0))
    window_mode = cfg.get("window_mode", "full")
    align_mode = cfg.get("align_mode", "ea_train")
    use_csd = bool(cfg.get("use_csd", True))
    use_fb_ts = bool(cfg.get("use_fb_ts", True))
    use_tf = bool(cfg.get("use_tf", True))
    use_cov = bool(cfg.get("use_cov", True))
    use_early = bool(cfg.get("use_early", True))
    n_seeds = int(cfg.get("n_seeds", 1))
    epochs = int(cfg.get("epochs", 85))
    batch_size = int(cfg.get("batch_size", 64))
    lr = float(cfg.get("lr", 1.2e-3))
    weight_decay = float(cfg.get("weight_decay", 3e-2))
    mixup_alpha = float(cfg.get("mixup_alpha", 0.4))
    save_logits = bool(cfg.get("save_logits", True))

    npz_path = f"/data/modal_eeg_npz/sub{sub_id}.npz"
    if not os.path.exists(npz_path):
        npz_path = f"/data/sub{sub_id}.npz"
    d = np.load(npz_path)
    raw_np = d["data"]  # (24, 400, 7800) float32
    labels = d["label"].astype(np.int64)  # (7800,)
    sessions = d["session"].astype(np.int64)  # (7800,)

    train_idx, test_idx = get_split_indices(labels, sessions, split_mode, fold_idx)

    t_feat0 = time.time()
    feats = build_features_gpu(
        raw_np=raw_np,
        sessions=sessions,
        train_idx=train_idx,
        device=device,
        align_mode=align_mode,
        use_csd=use_csd,
        use_fb_ts=use_fb_ts,
        use_tf=use_tf,
        use_cov=use_cov,
        window_mode=window_mode,
    )
    feat_sec = round(time.time() - t_feat0, 2)

    ts_views = feats["ts"].shape[1]
    tf_views = feats["tf"].shape[1] if "tf" in feats else 0
    early_views = feats["early"].shape[1]

    # Stage train and test slices onto GPU in FP16 (<2.5 GB VRAM total across all views!)
    gpu_train = {k: v[train_idx].to(device=device, dtype=torch.float16) for k, v in feats.items()}
    gpu_test = {k: v[test_idx].to(device=device, dtype=torch.float16) for k, v in feats.items()}
    y_train = torch.from_numpy(labels[train_idx]).to(device)
    y_test = torch.from_numpy(labels[test_idx]).to(device)
    del feats
    torch.cuda.empty_cache()

    model_classes = make_models()
    n_train = len(train_idx)
    n_test = len(test_idx)

    seed_accs = []
    seed_logits = []
    n_params = 0

    for s_idx in range(n_seeds):
        seed_val = int(cfg.get("base_seed", 2026)) + 1000 * sub_id + 100 * fold_idx + s_idx
        set_seed(seed_val)

        if arch == "modern_cross_attn":
            model = model_classes["modern_cross_attn"](ts_views=ts_views, tf_views=tf_views, dim=96).to(device)
        elif arch == "hybrid_omni":
            model = model_classes["hybrid_omni"](
                ts_views=ts_views,
                tf_views=tf_views,
                early_views=early_views,
                use_cov=use_cov,
                use_early=use_early,
                dim=96,
            ).to(device)
        elif arch == "eegnext_ms":
            model = model_classes["eegnext_ms"](
                ts_views=ts_views,
                tf_views=tf_views,
                early_views=early_views,
                use_early=use_early,
                dim=112,
            ).to(device)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        if s_idx == 0:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        warmup_ep = 5

        def lr_lambda(ep):
            if ep < warmup_ep:
                return float(ep + 1) / float(warmup_ep)
            prog = (ep - warmup_ep) / max(1, epochs - warmup_ep)
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = device.type == "cuda" and amp_dtype == torch.float16
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        ema_decay = 0.990

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_train, device=device)
            for b0 in range(0, n_train, batch_size):
                idx = perm[b0 : b0 + batch_size]
                if len(idx) < 8:
                    continue
                batch = {k: v[idx].float() for k, v in gpu_train.items()}
                yb = y_train[idx]
                batch, ya, yb_mix, lam = augment_multiview_batch(batch, yb, mixup_alpha=mixup_alpha)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    logits, aux_list = model(batch)
                    loss_main = lam * F.cross_entropy(logits, ya, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(
                        logits, yb_mix, label_smoothing=0.05
                    )
                    if aux_list:
                        aux_loss = sum(
                            lam * F.cross_entropy(al, ya, label_smoothing=0.05)
                            + (1.0 - lam) * F.cross_entropy(al, yb_mix, label_smoothing=0.05)
                            for al in aux_list
                        ) / len(aux_list)
                        loss = loss_main + 0.35 * aux_loss
                    else:
                        loss = loss_main

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    d_eff = min(ema_decay, (1.0 + ep * 20) / (10.0 + ep * 20))
                    for p_ema, p_m in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(d_eff).add_(p_m, alpha=1.0 - d_eff)
                    for b_ema, b_m in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b_m)

            scheduler.step()

        # Final converged EMA evaluation (strictly zero test-peeking!)
        ema_model.eval()
        out_chunks = []
        with torch.no_grad():
            for b0 in range(0, n_test, 256):
                batch_te = {k: v[b0 : b0 + 256].float() for k, v in gpu_test.items()}
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    lg, _ = ema_model(batch_te)
                out_chunks.append(lg.float().cpu())
        logits_te = torch.cat(out_chunks, dim=0)
        y_te_cpu = y_test.cpu()
        acc = (logits_te.argmax(dim=1) == y_te_cpu).float().mean().item()
        seed_accs.append(acc)
        seed_logits.append(logits_te)

    # Probability/temperature-normalized logit ensemble across seeds
    norm_logits = [F.log_softmax(lg, dim=-1) for lg in seed_logits]
    ens_logp = torch.stack(norm_logits, dim=0).mean(dim=0)
    y_te_cpu = y_test.cpu()
    ens_acc = (ens_logp.argmax(dim=1) == y_te_cpu).float().mean().item()
    top3_acc = (ens_logp.topk(3, dim=-1).indices == y_te_cpu.unsqueeze(1)).any(dim=1).float().mean().item()
    top5_acc = (ens_logp.topk(5, dim=-1).indices == y_te_cpu.unsqueeze(1)).any(dim=1).float().mean().item()

    out_dir = f"/runs/explore/{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    tag = f"sub{sub_id}_{split_mode}_f{fold_idx}"
    if save_logits:
        np.savez_compressed(
            f"{out_dir}/{tag}_logits.npz",
            ens_logp=ens_logp.numpy().astype(np.float32),
            seed_logits=torch.stack(seed_logits, dim=0).numpy().astype(np.float32),
            y_true=y_te_cpu.numpy().astype(np.int64),
            test_idx=test_idx.astype(np.int64),
        )

    res = {
        "exp_name": exp_name,
        "sub_id": sub_id,
        "arch": arch,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "window_mode": window_mode,
        "align_mode": align_mode,
        "use_csd": use_csd,
        "use_fb_ts": use_fb_ts,
        "use_tf": use_tf,
        "use_cov": use_cov,
        "use_early": use_early,
        "n_seeds": n_seeds,
        "n_params": n_params,
        "single_mean_acc": float(np.mean(seed_accs)),
        "single_std_acc": float(np.std(seed_accs)),
        "seed_accs": [round(a, 5) for a in seed_accs],
        "ens_acc": ens_acc,
        "top3_acc": top3_acc,
        "top5_acc": top5_acc,
        "feat_sec": feat_sec,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(f"{out_dir}/{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


@app.local_entrypoint()
def main(preset: str = "wave1"):
    """Launch parallel Modal GPU exploration waves."""
    jobs = []

    if preset == "wave1":
        # Wave 1: Comprehensive ablation & architecture shootout across all 5 subjects (notebook split)
        # Compare:
        # 1) modern_ca_raw: ModernCrossAttnNet WITHOUT session EA / CSD / FB-TS (pure architecture & full-epoch TF upgrade)
        # 2) modern_ca_multiview: ModernCrossAttnNet WITH CSD + FB-TS (still NO session alignment: align_mode='none')
        # 3) modern_ca_ea: ModernCrossAttnNet WITH CSD + FB-TS + leak-free Session EA (align_mode='ea_train')
        # 4) hybrid_omni_noea: Flagship Tri-Modal (TS + TF + Riemann Cov + Early) WITHOUT session EA (align_mode='none')
        # 5) hybrid_omni_ea: Flagship Tri-Modal WITH leak-free Session EA (align_mode='ea_train', 3 seeds)
        # 6) eegnext_ms_ea: Pure Modern Dilated ConvNeXt-TCN WITH leak-free Session EA (align_mode='ea_train', 3 seeds)
        specs = [
            dict(exp_name="w1_modern_ca_noalign_basic", arch="modern_cross_attn", align_mode="none", use_csd=False, use_fb_ts=False, use_cov=False, use_early=False, n_seeds=2),
            dict(exp_name="w1_modern_ca_noalign_mv", arch="modern_cross_attn", align_mode="none", use_csd=True, use_fb_ts=True, use_cov=False, use_early=False, n_seeds=2),
            dict(exp_name="w1_modern_ca_eatrain_mv", arch="modern_cross_attn", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_cov=False, use_early=False, n_seeds=2),
            dict(exp_name="w1_hybrid_omni_noalign", arch="hybrid_omni", align_mode="none", use_csd=True, use_fb_ts=True, use_cov=True, use_early=True, n_seeds=3),
            dict(exp_name="w1_hybrid_omni_eatrain", arch="hybrid_omni", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_cov=True, use_early=True, n_seeds=3),
            dict(exp_name="w1_eegnext_ms_eatrain", arch="eegnext_ms", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_cov=False, use_early=True, n_seeds=3),
        ]
        for sp in specs:
            for sub_id in [1, 2, 3, 4, 5]:
                job = dict(sub_id=sub_id, split_mode="notebook", fold_idx=0, window_mode="full", epochs=85)
                job.update(sp)
                jobs.append(job)

    elif preset == "sustained_wave":
        # Pure cue-independent motor imagery [600, 3000]ms (ZERO [0, 600]ms sensory ERP!)
        specs = [
            dict(exp_name="sust_hybrid_omni_noalign", arch="hybrid_omni", align_mode="none", use_csd=True, use_fb_ts=True, use_cov=True, use_early=True, n_seeds=3),
            dict(exp_name="sust_hybrid_omni_eatrain", arch="hybrid_omni", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_cov=True, use_early=True, n_seeds=3),
            dict(exp_name="sust_eegnext_ms_eatrain", arch="eegnext_ms", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_cov=False, use_early=True, n_seeds=3),
        ]
        for sp in specs:
            for sub_id in [1, 2, 3, 4, 5]:
                job = dict(sub_id=sub_id, split_mode="notebook", fold_idx=0, window_mode="sustained_only", epochs=85)
                job.update(sp)
                jobs.append(job)

    else:
        raise ValueError(f"Unknown preset: {preset}")

    print(f"Launching {len(jobs)} parallel GPU jobs on Modal for preset='{preset}'...", flush=True)
    results = list(run_experiment_job.map(jobs))

    # Group by exp_name
    by_exp: dict[str, list[dict]] = {}
    for r in results:
        by_exp.setdefault(r["exp_name"], []).append(r)

    print(f"\n=== EXPLORATION SUMMARY ({preset}) ===")
    for exp_name, rows in by_exp.items():
        rows = sorted(rows, key=lambda x: x["sub_id"])
        s_str = " | ".join(
            f"S{r['sub_id']}: {r['single_mean_acc']*100:.2f}% (ens {r['ens_acc']*100:.2f}%)"
            for r in rows
        )
        m_1x = sum(r["single_mean_acc"] for r in rows) / len(rows)
        m_ens = sum(r["ens_acc"] for r in rows) / len(rows)
        print(f"[{exp_name}] Mean 1x={m_1x*100:.2f}%, Mean Ens={m_ens*100:.2f}%  ||  {s_str}")

    out_p = Path(__file__).resolve().parent / f"explore_results_{preset}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_p}")
