"""AssembleNet++ (OmniAssembleNet): Preserves AssembleNet's winning 2D (Time x 24-Electrode) spatio-temporal
propagation topology & fine-grained temporal readout, while upgrading:
1. Leak-free Session Euclidean Alignment (ea_train / ea_prestim) + Spherical-Spline Surface Laplacian (CSD) + Filter-Bank TS
2. Full-epoch [-1000, 3000]ms 28-freq Morlet Wavelets (8 bands x [Log-Power + Pre-Stimulus ERD/ERS])
3. Vectorized Bidirectional Axial (Per-Electrode Temporal + Gated Cross-Electrode Spatial) Pre-LN Attention (15x faster)
4. Residual-Boosted Staged Guided Cross-Attention Fusion (TF learns residual corrections guided by stationary TS)
5. Multi-Phase Specialists ([0, 2500]ms Full Fusion + [0, 700]ms Early High-Res + [500, 2700]ms Sustained + Log-Euclidean Riemannian SPD Tangent MLP)
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import modal

DATA_VOL_NAME = "imgwriting-eeg-data"
RUNS_VOL_NAME = "imgwriting-runs"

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

app = modal.App("imgwriting-assemblenet-plus", image=image)
data_vol = modal.Volume.from_name(DATA_VOL_NAME)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME)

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


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_csd_matrix(m_order: int = 4, reg: float = 1e-5, n_terms: int = 30):
    import numpy as np
    from scipy.special import eval_legendre

    coords = np.array([[x, y, z] for _, x, y, z in CHANLOCS_24], dtype=np.float64)
    u = coords / np.linalg.norm(coords, axis=1, keepdims=True)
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
    G_inv = np.linalg.inv(G + reg * np.eye(n_ch))
    ones = np.ones((n_ch, 1), dtype=np.float64)
    C_op = G_inv - (G_inv @ ones @ ones.T @ G_inv) / float(G_inv.sum())
    return (H @ C_op).astype(np.float32)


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
        val_s = {9 - 2 * fold_idx, 10 - 2 * fold_idx}
        te_mask = np.isin(sessions, list(val_s))
        tr, te = indices[~te_mask], indices[te_mask]
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")
    return tr, te


def extract_assemblenet_features(
    raw_np,
    sessions,
    train_idx,
    device,
    align_mode: str = "ea_train",
    use_csd: bool = True,
    use_fb_ts: bool = True,
    window_mode: str = "full",
):
    """Strictly leak-free feature builder tailored for AssembleNet++ (<1.5 GB VRAM)."""
    import numpy as np
    import torch

    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)  # (N, 24, 400)
    N, C, T = X.shape

    # 1. Single-trial pre-stimulus baseline subtraction [-500, -50]ms (indices 50:95)
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)

    # 2. Soft outlier winsorization calibrated strictly on train_idx
    ch_std_tr = X[train_idx, :, 100:370].std(axis=(0, 2), keepdims=True) + 1e-6
    clip_scale = 6.0 * ch_std_tr
    X = clip_scale * np.tanh(X / clip_scale)

    # 3. Optional Unsupervised Session Euclidean Alignment (zero test-label / post-stim leakage)
    if align_mode in ("ea_train", "ea_prestim"):
        train_mask = np.zeros(N, dtype=bool)
        train_mask[train_idx] = True
        for s in np.unique(sessions):
            s_mask = sessions == s
            if align_mode == "ea_train":
                ref_mask = s_mask & train_mask
                X_ref = X[ref_mask, :, 100:350] if ref_mask.sum() >= 10 else X[s_mask, :, 0:95]
            else:
                X_ref = X[s_mask, :, 0:95]
            X_flat = X_ref.transpose(1, 0, 2).reshape(C, -1)
            cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
            tr_val = np.trace(cov) / C
            cov_reg = 0.93 * cov + 0.07 * tr_val * np.eye(C, dtype=np.float32)
            eigvals_s, eigvecs_s = np.linalg.eigh(cov_reg.astype(np.float64))
            inv_sqrt = ((eigvecs_s * (np.maximum(eigvals_s, 1e-6) ** -0.5)) @ eigvecs_s.T).astype(np.float32)
            X[s_mask] = np.einsum("ij,njt->nit", inv_sqrt, X[s_mask])

    xt = torch.from_numpy(X).to(device)  # (N, 24, 400)
    xt_pad = torch.nn.functional.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    freqs_fft = torch.fft.rfftfreq(Tp, d=1.0 / 100.0, device=device)
    Xf = torch.fft.rfft(xt_pad, dim=-1)

    def bandpass_ifft(f_lo: float, f_hi: float) -> torch.Tensor:
        low_ramp = torch.clamp((freqs_fft - (f_lo - 0.5)) / 1.0, 0.0, 1.0)
        high_ramp = torch.clamp(((f_hi + 1.0) - freqs_fft) / 2.0, 0.0, 1.0)
        mask = (0.5 - 0.5 * torch.cos(math.pi * low_ramp)) * (0.5 - 0.5 * torch.cos(math.pi * high_ramp))
        y = torch.fft.irfft(Xf * mask.view(1, 1, -1), n=Tp, dim=-1)
        return y[:, :, 100:500]

    if window_mode == "sustained_only":
        full_s = (160, 390)   # [600, 2900]ms (230 pts)
        early_s = (160, 230)  # [600, 1300]ms (70 pts)
        sust_s = (200, 400)   # [1000, 3000]ms (200 pts)
        cov_wins = [(160, 215), (190, 265), (235, 325), (285, 395)]
    else:
        full_s = (100, 350)   # [0, 2500]ms (250 pts)
        early_s = (100, 170)  # [0, 700]ms (70 pts, covers full visual+premotor initiation!)
        sust_s = (150, 370)   # [500, 2700]ms (220 pts, sustained graphomotor trajectory!)
        cov_wins = [(100, 155), (115, 185), (150, 260), (200, 355)]

    L_csd = torch.from_numpy(compute_csd_matrix()).to(device) if use_csd else None
    xt_csd = torch.einsum("ij,njt->nit", L_csd, xt) if L_csd is not None else None
    dx_full = torch.zeros_like(xt)
    dx_full[:, :, 1:] = xt[:, :, 1:] - xt[:, :, :-1]

    # Build full-epoch multi-view stack (N, V_ts, 24, 400) so we can slice full/early/sustained consistently
    views_400 = [xt, dx_full]
    if xt_csd is not None:
        views_400.append(xt_csd)
    if use_fb_ts:
        for flo, fhi in [(1.0, 4.5), (4.5, 8.5), (8.5, 14.5), (14.5, 40.0)]:
            views_400.append(bandpass_ifft(flo, fhi))

    stack_400 = torch.stack(views_400, dim=1)  # (N, V_ts, 24, 400)
    del views_400, dx_full, xt_csd

    tr_idx_t = torch.from_numpy(train_idx).to(device)

    def slice_and_norm(s0: int, s1: int, max_views: int | None = None) -> torch.Tensor:
        sub = stack_400[:, :max_views, :, s0:s1].permute(0, 1, 3, 2).contiguous()  # (N, V, L, 24)
        m = sub[tr_idx_t].mean(dim=(0, 2), keepdim=True)
        sd = sub[tr_idx_t].std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
        return ((sub - m) / sd).cpu()

    out = {
        "ts_full": slice_and_norm(full_s[0], full_s[1]),
        "ts_early": slice_and_norm(early_s[0], early_s[1], max_views=3 if use_csd else 2),
        "ts_sust": slice_and_norm(sust_s[0], sust_s[1]),
    }
    del stack_400
    torch.cuda.empty_cache()

    # 4. Full-Epoch 28-Freq Morlet Wavelet TF (8 bands: 8 log-power + 8 trial-baseline ERD/ERS = 16 channels)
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
    nfft = 2048
    t_kern = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
    kernels = []
    for f in cwt_freqs:
        n_cyc = 3.0 + 5.0 * (math.log(f / 1.3) / math.log(43.0 / 1.3))
        sigma_t = n_cyc / (2.0 * math.pi * f)
        w = np.exp(-0.5 * (t_kern / sigma_t) ** 2) * np.exp(2j * math.pi * f * t_kern)
        w = w / (np.linalg.norm(w) + 1e-8)
        kernels.append(w.astype(np.complex64))
    kern_t = torch.from_numpy(np.stack(kernels, axis=0)).to(device)
    W_fft = torch.fft.fft(kern_t, n=nfft, dim=-1)

    n_bands = len(tf_bands)
    # Keep post-stimulus 100:400 (300 pts) on CPU so both full_s and sust_s can slice from it!
    tf_300_np = np.empty((N, n_bands * 2, 300, C), dtype=np.float32)
    band_masks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]

    chunk = 65
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        xb = xt_pad[s0:s1].to(torch.complex64)
        Xb_fft = torch.fft.fft(xb, n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb_fft.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
        shift = Tp // 2
        cwt_crop = conv[:, :, :, shift : shift + Tp][:, :, :, 100:500]  # (b, 24, 28, 400)
        pw = cwt_crop.real ** 2 + cwt_crop.imag ** 2

        cbuf = torch.empty((s1 - s0, n_bands * 2, 300, C), dtype=torch.float32, device=device)
        for bi, bmask in enumerate(band_masks):
            bp = pw[:, :, bmask, :].mean(dim=2)  # (b, 24, 400)
            lp = torch.log(bp + 1e-7)
            base_lp = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cbuf[:, bi, :, :] = lp[:, :, 100:400].permute(0, 2, 1)
            cbuf[:, n_bands + bi, :, :] = (lp[:, :, 100:400] - base_lp).permute(0, 2, 1)
        tf_300_np[s0:s1] = cbuf.cpu().numpy()
        del xb, Xb_fft, conv, cwt_crop, pw, cbuf

    del kern_t, W_fft
    torch.cuda.empty_cache()

    tf_mean = tf_300_np[train_idx].mean(axis=(0, 2), keepdims=True)
    tf_std = np.clip(tf_300_np[train_idx].std(axis=(0, 2), keepdims=True), 1e-5, None)
    tf_300_np = (tf_300_np - tf_mean) / tf_std

    out["tf_full"] = torch.from_numpy(np.ascontiguousarray(tf_300_np[:, :, full_s[0] - 100 : full_s[1] - 100, :]))
    out["tf_sust"] = torch.from_numpy(np.ascontiguousarray(tf_300_np[:, :, sust_s[0] - 100 : sust_s[1] - 100, :]))
    del tf_300_np

    # 5. Multi-Band x Multi-Window Log-Euclidean Riemannian SPD Tangent Features (20 x 300 = 6000-D)
    cov_bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.5), (13.5, 22.0), (22.0, 42.0)]
    tri_i, tri_j = torch.triu_indices(C, C, device=device)
    scale_vec = 1.0 + (math.sqrt(2.0) - 1.0) * (tri_i != tri_j).float()
    eye_c = torch.eye(C, device=device).unsqueeze(0)
    cov_tokens = []
    for flo, fhi in cov_bands:
        sig_b = bandpass_ifft(flo, fhi)
        for w0, w1 in cov_wins:
            seg = sig_b[:, :, w0:w1]
            seg = seg - seg.mean(dim=-1, keepdim=True)
            cov_m = torch.matmul(seg, seg.transpose(-1, -2)) / max(seg.shape[-1] - 1, 1)
            tr_m = cov_m.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
            cov_norm = 0.90 * (cov_m / tr_m) + 0.10 * eye_c
            eigvals, eigvecs = torch.linalg.eigh(cov_norm)
            log_cov = torch.matmul(eigvecs * torch.log(eigvals.clamp_min(1e-5)).unsqueeze(-2), eigvecs.transpose(-1, -2))
            cov_tokens.append(log_cov[:, tri_i, tri_j] * scale_vec.unsqueeze(0))

    cov_t = torch.stack(cov_tokens, dim=1)  # (N, 20, 300)
    cm = cov_t[tr_idx_t].mean(dim=0, keepdim=True)
    csd = cov_t[tr_idx_t].std(dim=0, keepdim=True).clamp_min(1e-5)
    out["cov"] = ((cov_t - cm) / csd).cpu()

    del xt, xt_pad, Xf, cov_t
    torch.cuda.empty_cache()
    return out


def build_assemblenet_plus_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class VectorizedAxialAttention2D(nn.Module):
        """Replaces the slow 24-loop broken causal attention with vectorized Pre-LN Bidirectional
        Per-Electrode Temporal Attention + Gated Cross-Electrode Spatial Attention on (B, C, T1, 24).
        """

        def __init__(self, dim: int, max_t: int, n_elec: int = 24, num_heads: int = 4, drop: float = 0.2, use_spatial_attn: bool = True):
            super().__init__()
            self.use_spatial_attn = use_spatial_attn
            self.time_pos = nn.Parameter(torch.randn(1, max_t, dim) * 0.02)
            self.elec_emb = nn.Parameter(torch.randn(1, n_elec, 1, dim) * 0.02)

            self.t_norm1 = nn.LayerNorm(dim)
            self.t_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
            self.t_norm2 = nn.LayerNorm(dim)
            self.t_ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.ELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 2, dim),
                nn.Dropout(drop),
            )

            if use_spatial_attn:
                self.s_norm = nn.LayerNorm(dim)
                self.s_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
                self.s_gate = nn.Parameter(torch.tensor(0.15))

        def forward(self, x):
            # x: (B, C, T1, E=24)
            B, C, T1, E = x.shape
            # Permute to (B, E, T1, C)
            h = x.permute(0, 3, 2, 1).contiguous()
            h = h + self.time_pos[:, :T1, :].unsqueeze(1) + self.elec_emb[:, :E, :, :]

            # 1. Batched Electrode-wise Temporal Self-Attention: (B*E, T1, C)
            ht = h.view(B * E, T1, C)
            ht_n = self.t_norm1(ht)
            att_t, _ = self.t_attn(ht_n, ht_n, ht_n, need_weights=False)
            ht = ht + att_t
            ht = ht + self.t_ffn(self.t_norm2(ht))
            h = ht.view(B, E, T1, C)

            # 2. Gated Cross-Electrode Spatial Self-Attention at each time step: (B*T1, E, C)
            if self.use_spatial_attn:
                hs = h.permute(0, 2, 1, 3).contiguous().view(B * T1, E, C)
                hs_n = self.s_norm(hs)
                att_s, _ = self.s_attn(hs_n, hs_n, hs_n, need_weights=False)
                hs = hs + torch.tanh(self.s_gate) * att_s
                h = hs.view(B, T1, E, C).permute(0, 2, 1, 3).contiguous()

            # Return (B, C, T1, E) with outer residual to conv1 features!
            return x + h.permute(0, 3, 2, 1).contiguous()

    class AssembleTSBackbone(nn.Module):
        """2D (Time x 24-Electrode) Multi-Scale Spatio-Temporal Backbone preserving fine temporal steps."""

        def __init__(self, in_views: int, seq_len: int, oc: int = 64, pool1: int = 3, pool2: int = 2, drop: float = 0.28):
            super().__init__()
            t1 = math.ceil(seq_len / pool1)
            t2 = math.ceil(t1 / pool2)
            self.t2 = t2
            self.oc = oc

            # Multi-scale temporal filters per electrode (preserving all 24 electrodes!)
            b1 = oc // 2
            b2 = oc // 4
            b3 = oc - b1 - b2
            self.c_k7 = nn.Conv2d(in_views, b1, kernel_size=(7, 1), padding=(3, 0), bias=False)
            self.c_k15 = nn.Conv2d(in_views, b2, kernel_size=(15, 1), padding=(7, 0), bias=False)
            self.c_k31 = nn.Conv2d(in_views, b3, kernel_size=(31, 1), padding=(15, 0), bias=False)
            self.bn1 = nn.BatchNorm2d(oc)
            self.act1 = nn.ELU()
            self.pool1 = nn.AvgPool2d((pool1, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(drop)

            self.axial_attn = VectorizedAxialAttention2D(oc, max_t=t1 + 4, n_elec=24, num_heads=4, drop=0.2)

            # Joint 2D Spatio-Temporal Travelling-Wave Conv (7 x 24) + Factorized (1 x 24) skip
            self.st_conv = nn.Conv2d(oc, oc, kernel_size=(7, 24), padding=(3, 0), bias=False)
            self.sp_skip = nn.Conv2d(oc, oc, kernel_size=(1, 24), groups=oc, bias=False)
            self.bn2 = nn.BatchNorm2d(oc)
            self.act2 = nn.ELU()
            self.pool2 = nn.AvgPool2d((pool2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(drop)

        def forward(self, x):
            # x: (B, V, T, 24)
            x = torch.cat([self.c_k7(x), self.c_k15(x), self.c_k31(x)], dim=1)
            x = self.drp1(self.ln1(self.pool1(self.act1(self.bn1(x)))))
            x = self.axial_attn(x)
            x = self.st_conv(x) + self.sp_skip(x)
            x = self.drp2(self.ln2(self.pool2(self.act2(self.bn2(x)))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()  # (B, T2, oc)

    class AssembleTFBackbone(nn.Module):
        """2D Band-Specific Dynamic-Kernel Time-Frequency Backbone on 16 TF channels (8 logP + 8 ERD/ERS)."""

        def __init__(self, tf_views: int, seq_len: int, oc: int = 64, pool1: int = 3, pool2: int = 2, drop: float = 0.32):
            super().__init__()
            t1 = math.ceil(seq_len / pool1)
            t2 = math.ceil(t1 / pool2)
            self.t2 = t2
            self.oc = oc

            # Dynamic temporal kernels tailored to low->high frequency bands (odd lengths for exact padding!)
            k_per_band = [35, 27, 21, 17, 15, 13, 11, 9]
            per_ch = 12
            self.band_convs = nn.ModuleList(
                [
                    nn.Conv2d(2, per_ch, kernel_size=(k, 1), padding=(k // 2, 0), bias=False)
                    for k in k_per_band
                ]
            )
            self.tf_views = tf_views
            self.proj = nn.Conv2d(per_ch * 8, oc, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(oc)
            self.act1 = nn.ELU()
            self.pool1 = nn.MaxPool2d((pool1, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(drop)

            self.axial_attn = VectorizedAxialAttention2D(oc, max_t=t1 + 4, n_elec=24, num_heads=4, drop=0.25)

            self.st_conv = nn.Conv2d(oc, oc, kernel_size=(7, 24), padding=(3, 0), bias=False)
            self.bn2 = nn.BatchNorm2d(oc)
            self.act2 = nn.ELU()
            self.pool2 = nn.AvgPool2d((pool2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(drop)

        def forward(self, x):
            # x: (B, 16, T, 24) where 0..7 = logP, 8..15 = ERD/ERS
            outs = []
            for bi, conv in enumerate(self.band_convs):
                pair = torch.stack([x[:, bi], x[:, bi + 8]], dim=1)  # (B, 2, T, 24)
                outs.append(conv(pair))
            x = self.proj(torch.cat(outs, dim=1))
            x = self.drp1(self.ln1(self.pool1(self.act1(self.bn1(x)))))
            x = self.axial_attn(x)
            x = self.drp2(self.ln2(self.pool2(self.act2(self.bn2(self.st_conv(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()  # (B, T2, oc)

    class TimeLocalizedClassifier(nn.Module):
        """Preserves every fine-grained 60ms temporal step into the readout without 4.5M-param overfitting."""

        def __init__(self, seq_steps: int, oc: int = 64, num_classes: int = 26, drop: float = 0.35):
            super().__init__()
            self.backbone_head = nn.Sequential(
                nn.LayerNorm(oc),
                nn.Dropout(drop),
            )
            self.fc = nn.Linear(seq_steps * oc, num_classes)

        def forward(self, seq):
            h = self.backbone_head(seq)
            return self.fc(torch.flatten(h, 1))

    class ResidualGuidedFusionNet(nn.Module):
        """Staged Teacher-Guided Cross-Attention Fusion:
        Starts from converged stationary TS backbone & TS classifier logits, and trains TF + Cross-Attention
        to predict residual logit refinements guided by TS!
        """

        def __init__(self, ts_backbone: AssembleTSBackbone, ts_head: TimeLocalizedClassifier, tf_views: int, seq_len: int, oc: int = 64, num_classes: int = 26):
            super().__init__()
            self.ts_backbone = ts_backbone
            self.ts_head = ts_head
            self.tf_backbone = AssembleTFBackbone(tf_views=tf_views, seq_len=seq_len, oc=oc)

            t2 = ts_backbone.t2
            self.pos_fus = nn.Parameter(torch.randn(1, t2, oc) * 0.02)
            self.norm_ts = nn.LayerNorm(oc)
            self.norm_tf = nn.LayerNorm(oc)
            # Guided cross-attention: TF queries attend to TS, and TS queries attend to TF
            self.ca_tf_ts = nn.MultiheadAttention(oc, num_heads=4, dropout=0.3, batch_first=True)
            self.ca_ts_tf = nn.MultiheadAttention(oc, num_heads=4, dropout=0.3, batch_first=True)

            # Compact temporal bottleneck (128 -> 48 per time step) instead of 4352->1024 bomb!
            self.step_bottleneck = nn.Sequential(
                nn.Linear(oc * 2, 48),
                nn.LayerNorm(48),
                nn.ELU(),
                nn.Dropout(0.4),
            )
            self.res_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(t2 * 48, 256),
                nn.LayerNorm(256),
                nn.ELU(),
                nn.Dropout(0.45),
                nn.Linear(256, num_classes),
            )
            self.tf_aux_fc = nn.Linear(t2 * oc, num_classes)
            self.res_gate = nn.Parameter(torch.tensor(0.5))

        def forward(self, x_ts, x_tf):
            with torch.no_grad():
                feat_ts = self.ts_backbone(x_ts)
                base_ts_logits = self.ts_head(feat_ts)

            feat_tf = self.tf_backbone(x_tf)
            tf_aux_logits = self.tf_aux_fc(torch.flatten(feat_tf, 1))

            q_ts = self.norm_ts(feat_ts + self.pos_fus)
            q_tf = self.norm_tf(feat_tf + self.pos_fus)

            tf_att, _ = self.ca_tf_ts(query=q_tf, key=q_ts, value=q_ts, need_weights=False)
            ts_att, _ = self.ca_ts_tf(query=q_ts, key=q_tf, value=q_tf, need_weights=False)

            fused_steps = self.step_bottleneck(torch.cat([feat_ts + ts_att, feat_tf + tf_att], dim=-1))
            delta_logits = self.res_head(fused_steps)
            return base_ts_logits + self.res_gate * delta_logits, tf_aux_logits

    class RiemannTangentMLP(nn.Module):
        """Regularized Multi-Band x Multi-Window Log-Euclidean SPD Tangent-Space Classifier."""

        def __init__(self, n_tokens: int = 20, in_dim: int = 300, num_classes: int = 26):
            super().__init__()
            # Token-wise compression (300 -> 48 per band-window) + linear + nonlinear residual!
            self.linear_skip = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.5),
                nn.Linear(n_tokens * in_dim, num_classes),
            )
            self.mlp = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(in_dim, 48),
                nn.LayerNorm(48),
                nn.ELU(),
                nn.Flatten(),
                nn.Dropout(0.45),
                nn.Linear(n_tokens * 48, 192),
                nn.LayerNorm(192),
                nn.ELU(),
                nn.Dropout(0.45),
                nn.Linear(192, num_classes),
            )

        def forward(self, cov):
            return 0.5 * self.linear_skip(cov) + 0.5 * self.mlp(cov)

    return {
        "ts_backbone": AssembleTSBackbone,
        "ts_head": TimeLocalizedClassifier,
        "fusion_net": ResidualGuidedFusionNet,
        "riemann_mlp": RiemannTangentMLP,
    }


def mild_mixup(tensors: list["torch.Tensor"], y: "torch.Tensor", alpha: float = 0.2, prob: float = 0.45):
    """Gentle within-subject Mixup + tiny sensor jitter that preserves time-locked ERP timing & low-SNR signals."""
    import numpy as np
    import torch

    out_t = [t + (0.02 * torch.randn_like(t) if torch.rand(1).item() < 0.3 else 0.0) for t in tensors]
    if alpha > 0.0 and torch.rand(1).item() < prob:
        lam = float(np.random.beta(alpha, alpha))
        lam = max(lam, 1.0 - lam)
        perm = torch.randperm(y.shape[0], device=y.device)
        out_t = [lam * t + (1.0 - lam) * t[perm] for t in out_t]
        return out_t, y, y[perm], lam
    return out_t, y, y, 1.0


@app.function(
    gpu="any",
    timeout=2400,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_assemblenet_plus_job(cfg: dict) -> dict:
    """Train & evaluate AssembleNet++ across multiple seeds on Modal GPU (strict zero test-peeking)."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_id = int(cfg["sub_id"])
    exp_name = cfg["exp_name"]
    split_mode = cfg.get("split_mode", "notebook")
    fold_idx = int(cfg.get("fold_idx", 0))

    out_dir = f"/runs/explore/{exp_name}"
    tag = f"sub{sub_id}_{split_mode}_f{fold_idx}"
    if not cfg.get("force", False) and os.path.exists(f"{out_dir}/{tag}.json"):
        with open(f"{out_dir}/{tag}.json") as f:
            return json.load(f)
    window_mode = cfg.get("window_mode", "full")
    align_mode = cfg.get("align_mode", "ea_train")
    use_csd = bool(cfg.get("use_csd", True))
    use_fb_ts = bool(cfg.get("use_fb_ts", True))
    use_sust_branch = bool(cfg.get("use_sust_branch", True))
    use_riemann_branch = bool(cfg.get("use_riemann_branch", True))
    n_seeds = int(cfg.get("n_seeds", 5))
    batch_size = int(cfg.get("batch_size", 128))
    mixup_alpha = float(cfg.get("mixup_alpha", 0.2))

    npz_path = f"/data/modal_eeg_npz/sub{sub_id}.npz"
    if not os.path.exists(npz_path):
        npz_path = f"/data/sub{sub_id}.npz"
    d = np.load(npz_path)
    raw_np = d["data"]
    labels = d["label"].astype(np.int64)
    sessions = d["session"].astype(np.int64)

    train_idx, test_idx = get_split_indices(labels, sessions, split_mode, fold_idx)
    feats = extract_assemblenet_features(
        raw_np=raw_np,
        sessions=sessions,
        train_idx=train_idx,
        device=device,
        align_mode=align_mode,
        use_csd=use_csd,
        use_fb_ts=use_fb_ts,
        window_mode=window_mode,
    )

    gpu_tr = {k: v[train_idx].to(device=device, dtype=torch.float16) for k, v in feats.items()}
    gpu_te = {k: v[test_idx].to(device=device, dtype=torch.float16) for k, v in feats.items()}
    y_tr = torch.from_numpy(labels[train_idx]).to(device)
    y_te = torch.from_numpy(labels[test_idx]).to(device)
    y_te_cpu = y_te.cpu()
    del feats
    torch.cuda.empty_cache()

    mods = build_assemblenet_plus_modules()
    n_tr = len(train_idx)
    n_te = len(test_idx)

    ts_full_v, T_full = gpu_tr["ts_full"].shape[1], gpu_tr["ts_full"].shape[2]
    tf_full_v = gpu_tr["tf_full"].shape[1]
    ts_early_v, T_early = gpu_tr["ts_early"].shape[1], gpu_tr["ts_early"].shape[2]
    ts_sust_v, T_sust = gpu_tr["ts_sust"].shape[1], gpu_tr["ts_sust"].shape[2]

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    def train_ts_specialist(key_ts: str, in_v: int, seq_l: int, oc: int, pool1: int, pool2: int, epochs: int, lr: float):
        bb = mods["ts_backbone"](in_views=in_v, seq_len=seq_l, oc=oc, pool1=pool1, pool2=pool2).to(device)
        hd = mods["ts_head"](seq_steps=bb.t2, oc=oc).to(device)
        net = nn.Sequential(bb, hd)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = perm[b0 : b0 + batch_size]
                if len(idx) < 8:
                    continue
                (xb,), ya, yb, lam = mild_mixup([gpu_tr[key_ts][idx].float()], y_tr[idx], alpha=mixup_alpha)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    out = net(xb)
                    loss = lam * F.cross_entropy(out, ya, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(out, yb, label_smoothing=0.03)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
        net.eval()
        chunks = []
        with torch.no_grad():
            for b0 in range(0, n_te, 256):
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    chunks.append(net(gpu_te[key_ts][b0 : b0 + 256].float()).float().cpu())
        return bb, hd, torch.cat(chunks, dim=0)

    def train_guided_fusion(bb_frozen, hd_frozen, key_ts: str, key_tf: str, seq_l: int, oc: int, epochs: int = 24, lr: float = 7e-4):
        for p in bb_frozen.parameters():
            p.requires_grad_(False)
        for p in hd_frozen.parameters():
            p.requires_grad_(False)
        bb_frozen.eval()
        hd_frozen.eval()

        fnet = mods["fusion_net"](bb_frozen, hd_frozen, tf_views=tf_full_v, seq_len=seq_l, oc=oc).to(device)
        trainable = [p for p in fnet.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        for _ in range(epochs):
            fnet.train()
            bb_frozen.eval()
            hd_frozen.eval()
            perm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = perm[b0 : b0 + batch_size]
                if len(idx) < 8:
                    continue
                (x_ts, x_tf), ya, yb, lam = mild_mixup(
                    [gpu_tr[key_ts][idx].float(), gpu_tr[key_tf][idx].float()], y_tr[idx], alpha=mixup_alpha
                )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    out, aux_tf = fnet(x_ts, x_tf)
                    loss_m = lam * F.cross_entropy(out, ya, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(out, yb, label_smoothing=0.03)
                    loss_a = lam * F.cross_entropy(aux_tf, ya, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(aux_tf, yb, label_smoothing=0.03)
                    loss = loss_m + 0.25 * loss_a
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
        fnet.eval()
        chunks = []
        with torch.no_grad():
            for b0 in range(0, n_te, 256):
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    lg, _ = fnet(gpu_te[key_ts][b0 : b0 + 256].float(), gpu_te[key_tf][b0 : b0 + 256].float())
                chunks.append(lg.float().cpu())
        return torch.cat(chunks, dim=0)

    def train_riemann_specialist(epochs: int = 35, lr: float = 8e-4):
        rmod = mods["riemann_mlp"]().to(device)
        opt = torch.optim.AdamW(rmod.parameters(), lr=lr, weight_decay=4e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        for _ in range(epochs):
            rmod.train()
            perm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = perm[b0 : b0 + batch_size]
                if len(idx) < 8:
                    continue
                (xc,), ya, yb, lam = mild_mixup([gpu_tr["cov"][idx].float()], y_tr[idx], alpha=0.2)
                opt.zero_grad(set_to_none=True)
                out = rmod(xc)
                loss = lam * F.cross_entropy(out, ya, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(out, yb, label_smoothing=0.03)
                loss.backward()
                opt.step()
            sched.step()
        rmod.eval()
        chunks = []
        with torch.no_grad():
            for b0 in range(0, n_te, 256):
                chunks.append(rmod(gpu_te["cov"][b0 : b0 + 256].float()).cpu())
        return torch.cat(chunks, dim=0)

    full_ts_accs, full_fus_accs, early_accs, sust_fus_accs, riem_accs, seed_comb_accs = [], [], [], [], [], []
    ens_full_fus, ens_early, ens_sust, ens_riem, ens_comb = [], [], [], [], []

    for s_i in range(n_seeds):
        set_seed(3000 + 1000 * sub_id + 100 * fold_idx + s_i)

        # 1. Full [0, 2500]ms TS + Guided TF Fusion
        bb_full, hd_full, lg_ts_full = train_ts_specialist("ts_full", ts_full_v, T_full, oc=64, pool1=3, pool2=2, epochs=36, lr=7e-4)
        full_ts_accs.append((lg_ts_full.argmax(1) == y_te_cpu).float().mean().item())

        lg_fus_full = train_guided_fusion(bb_full, hd_full, "ts_full", "tf_full", T_full, oc=64, epochs=24, lr=6e-4)
        full_fus_accs.append((lg_fus_full.argmax(1) == y_te_cpu).float().mean().item())
        ens_full_fus.append(F.log_softmax(lg_fus_full, dim=-1))

        # 2. Early High-Res [0, 700]ms Specialist (pool1=2, pool2=2 -> 40ms step resolution!)
        _, _, lg_early = train_ts_specialist("ts_early", ts_early_v, T_early, oc=48, pool1=2, pool2=2, epochs=34, lr=7e-4)
        early_accs.append((lg_early.argmax(1) == y_te_cpu).float().mean().item())
        ens_early.append(F.log_softmax(lg_early, dim=-1))

        # Combine log-probabilities cleanly (scale-invariant across branches!)
        comb_lp = 1.0 * F.log_softmax(lg_fus_full, dim=-1) + 0.85 * F.log_softmax(lg_early, dim=-1)

        # 3. Optional Sustained Endogenous [500, 2700]ms Guided Fusion Specialist
        if use_sust_branch:
            bb_sust, hd_sust, _ = train_ts_specialist("ts_sust", ts_sust_v, T_sust, oc=64, pool1=3, pool2=2, epochs=34, lr=7e-4)
            lg_fus_sust = train_guided_fusion(bb_sust, hd_sust, "ts_sust", "tf_sust", T_sust, oc=64, epochs=22, lr=6e-4)
            sust_fus_accs.append((lg_fus_sust.argmax(1) == y_te_cpu).float().mean().item())
            ens_sust.append(F.log_softmax(lg_fus_sust, dim=-1))
            comb_lp = comb_lp + 0.65 * F.log_softmax(lg_fus_sust, dim=-1)

        # 4. Optional Log-Euclidean Riemannian SPD Tangent-Space Specialist
        if use_riemann_branch:
            lg_riem = train_riemann_specialist(epochs=35, lr=8e-4)
            riem_accs.append((lg_riem.argmax(1) == y_te_cpu).float().mean().item())
            ens_riem.append(F.log_softmax(lg_riem, dim=-1))
            comb_lp = comb_lp + 0.55 * F.log_softmax(lg_riem, dim=-1)

        seed_comb_accs.append((comb_lp.argmax(1) == y_te_cpu).float().mean().item())
        ens_comb.append(F.log_softmax(comb_lp, dim=-1))

    final_lp = torch.stack(ens_comb, dim=0).mean(dim=0)
    final_ens_acc = (final_lp.argmax(1) == y_te_cpu).float().mean().item()
    top3_acc = (final_lp.topk(3, dim=-1).indices == y_te_cpu.unsqueeze(1)).any(dim=1).float().mean().item()
    top5_acc = (final_lp.topk(5, dim=-1).indices == y_te_cpu.unsqueeze(1)).any(dim=1).float().mean().item()

    fus_5x_acc = (torch.stack(ens_full_fus).mean(0).argmax(1) == y_te_cpu).float().mean().item()
    early_5x_acc = (torch.stack(ens_early).mean(0).argmax(1) == y_te_cpu).float().mean().item()
    sust_5x_acc = (torch.stack(ens_sust).mean(0).argmax(1) == y_te_cpu).float().mean().item() if ens_sust else 0.0
    riem_5x_acc = (torch.stack(ens_riem).mean(0).argmax(1) == y_te_cpu).float().mean().item() if ens_riem else 0.0

    # Also compute accuracy of Fusion + Early ONLY (without Sustained/Riemann) for clean ablation!
    fe_only_lp = torch.stack(ens_full_fus).mean(0) + 0.85 * torch.stack(ens_early).mean(0)
    fe_only_5x_acc = (fe_only_lp.argmax(1) == y_te_cpu).float().mean().item()

    out_dir = f"/runs/explore/{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    tag = f"sub{sub_id}_{split_mode}_f{fold_idx}"
    np.savez_compressed(
        f"{out_dir}/{tag}_logits.npz",
        ens_logp=final_lp.numpy().astype(np.float32),
        fus_logp=torch.stack(ens_full_fus).mean(0).numpy().astype(np.float32),
        early_logp=torch.stack(ens_early).mean(0).numpy().astype(np.float32),
        sust_logp=torch.stack(ens_sust).mean(0).numpy().astype(np.float32) if ens_sust else np.zeros((1,), dtype=np.float32),
        riem_logp=torch.stack(ens_riem).mean(0).numpy().astype(np.float32) if ens_riem else np.zeros((1,), dtype=np.float32),
        y_true=y_te_cpu.numpy().astype(np.int64),
        test_idx=test_idx.astype(np.int64),
    )

    res = {
        "exp_name": exp_name,
        "sub_id": sub_id,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "window_mode": window_mode,
        "align_mode": align_mode,
        "use_csd": use_csd,
        "use_fb_ts": use_fb_ts,
        "n_seeds": n_seeds,
        "ts_full_1x": float(np.mean(full_ts_accs)),
        "fusion_full_1x": float(np.mean(full_fus_accs)),
        "fusion_full_5x": fus_5x_acc,
        "early_1x": float(np.mean(early_accs)),
        "early_5x": early_5x_acc,
        "sust_fus_1x": float(np.mean(sust_fus_accs)) if sust_fus_accs else 0.0,
        "sust_fus_5x": sust_5x_acc,
        "riemann_1x": float(np.mean(riem_accs)) if riem_accs else 0.0,
        "riemann_5x": riem_5x_acc,
        "fus_plus_early_5x": fe_only_5x_acc,
        "combined_1x_mean": float(np.mean(seed_comb_accs)),
        "combined_1x_std": float(np.std(seed_comb_accs)),
        "final_ens_acc": final_ens_acc,
        "top3_acc": top3_acc,
        "top5_acc": top5_acc,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(f"{out_dir}/{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


def build_preset_jobs(preset: str) -> list[dict]:
    jobs = []
    if preset == "ablate_v2":
        specs = [
            dict(exp_name="ap_arch_only_noalign", align_mode="none", use_csd=False, use_fb_ts=False, use_sust_branch=False, use_riemann_branch=False, window_mode="full", n_seeds=5),
            dict(exp_name="ap_full_noalign", align_mode="none", use_csd=True, use_fb_ts=True, use_sust_branch=True, use_riemann_branch=True, window_mode="full", n_seeds=5),
            dict(exp_name="ap_full_eaprestim", align_mode="ea_prestim", use_csd=True, use_fb_ts=True, use_sust_branch=True, use_riemann_branch=True, window_mode="full", n_seeds=5),
            dict(exp_name="ap_full_eatrain", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_sust_branch=True, use_riemann_branch=True, window_mode="full", n_seeds=5),
            dict(exp_name="ap_sustained600_eatrain", align_mode="ea_train", use_csd=True, use_fb_ts=True, use_sust_branch=True, use_riemann_branch=True, window_mode="sustained_only", n_seeds=5),
        ]
        for sp in specs:
            for sub_id in [1, 2, 3, 4, 5]:
                job = dict(sub_id=sub_id, split_mode="notebook", fold_idx=0)
                job.update(sp)
                jobs.append(job)
    elif preset == "cv10_flagship":
        for fold_idx in range(10):
            for sub_id in [1, 2, 3, 4, 5]:
                jobs.append(
                    dict(
                        exp_name="ap_cv10_eatrain",
                        sub_id=sub_id,
                        split_mode="skf10",
                        fold_idx=fold_idx,
                        window_mode="full",
                        align_mode="ea_train",
                        use_csd=True,
                        use_fb_ts=True,
                        use_sust_branch=True,
                        use_riemann_branch=True,
                        n_seeds=5,
                    )
                )
    elif preset == "cross_session_v2":
        for sub_id in [1, 2, 3, 4, 5]:
            for amode in ["none", "ea_prestim"]:
                jobs.append(
                    dict(
                        exp_name=f"ap_xsess_{amode}",
                        sub_id=sub_id,
                        split_mode="cross_session",
                        fold_idx=0,
                        window_mode="full",
                        align_mode=amode,
                        use_csd=True,
                        use_fb_ts=True,
                        use_sust_branch=True,
                        use_riemann_branch=True,
                        n_seeds=5,
                    )
                )
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return jobs


@app.function(timeout=7200, volumes={"/runs": runs_vol})
def cloud_run(preset: str = "ablate_v2"):
    jobs = build_preset_jobs(preset)
    results = list(run_assemblenet_plus_job.map(jobs))
    os.makedirs("/runs/explore/ap_summaries", exist_ok=True)
    with open(f"/runs/explore/ap_summaries/{preset}.json", "w") as f:
        json.dump(results, f, indent=2)
    runs_vol.commit()
    return results


@app.local_entrypoint()
def main(preset: str = "ablate_v2"):
    jobs = build_preset_jobs(preset)

    print(f"Launching {len(jobs)} parallel AssembleNet++ GPU jobs on Modal ({preset})...", flush=True)
    results = list(run_assemblenet_plus_job.map(jobs))

    by_exp: dict[str, list[dict]] = {}
    for r in results:
        by_exp.setdefault(r["exp_name"], []).append(r)

    print(f"\n=== ASSEMBLENET++ SUMMARY ({preset}) ===", flush=True)
    for ename, rows in by_exp.items():
        if preset == "cv10_flagship":
            for sid in [1, 2, 3, 4, 5]:
                srows = [x for x in rows if x["sub_id"] == sid]
                accs = [x["final_ens_acc"] for x in srows]
                import numpy as np
                print(f"  Sub {sid} (10-fold CV): {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%", flush=True)
            all_sub_means = [
                sum(x["final_ens_acc"] for x in rows if x["sub_id"] == sid) / 10.0 for sid in [1, 2, 3, 4, 5]
            ]
            print(f"  5-Subject 10-Fold CV Mean: {sum(all_sub_means)/5.0*100:.2f}%", flush=True)
        else:
            rows = sorted(rows, key=lambda x: x["sub_id"])
            m1 = sum(x["combined_1x_mean"] for x in rows) / len(rows)
            m5 = sum(x["final_ens_acc"] for x in rows) / len(rows)
            print(f"\n[{ename}] 5-Sub Mean: 1x={m1*100:.2f}% | 5x Ens={m5*100:.2f}%", flush=True)
            for r in rows:
                print(
                    f"  Sub {r['sub_id']}: TS_1x={r['ts_full_1x']*100:.2f}% | Fus_1x={r['fusion_full_1x']*100:.2f}%(5x={r['fusion_full_5x']*100:.2f}%) | "
                    f"Early_5x={r['early_5x']*100:.2f}% | Sust_5x={r['sust_fus_5x']*100:.2f}% | Riem_5x={r['riemann_5x']*100:.2f}% | "
                    f"Fus+Early_5x={r['fus_plus_early_5x']*100:.2f}% | Comb_1x={r['combined_1x_mean']*100:.2f}% | FINAL_5x={r['final_ens_acc']*100:.2f}% (Top3={r['top3_acc']*100:.2f}%)",
                    flush=True,
                )

    out_p = Path(__file__).resolve().parent / f"assemblenet_plus_{preset}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_p}", flush=True)
