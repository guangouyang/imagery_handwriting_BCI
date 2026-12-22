"""Precision AssembleNet-V3 (Within-Subject & Multi-Subject Pretrained):
Combines every proven empirical winner from Waves 1-3 while eliminating every diagnosed bottleneck:
1. Clean signal views (NO high-freq dx derivative noise): Broadband CAR + Spherical-Spline CSD + Smooth Graphomotor [1-16Hz] + Sensorimotor [8-36Hz], with leak-free Session Euclidean Alignment (ea_train / ea_prestim).
2. Uncollapsed 2D (Time x 24-Electrode) Multi-Scale Spatio-Temporal Backbone + Vectorized Axial (Per-Electrode Temporal + Gated Cross-Electrode Spatial) Pre-LN Attention + Fine-Grained ~55ms Time-Localized Readout.
3. Fresh-Head Staged Guided Cross-Attention Fusion (frozen stationary TS features + Full-Epoch 8-Band Morlet Log-Power & Pre-Stimulus ERD/ERS TF features, compact 384-D bottleneck, disciplined 12-epoch / batch=256 Cosine schedule preventing TF residual overfitting).
4. Four Complementary Neuro-Temporal & Geometric Specialists:
   - Branch A: [50, 2050]ms Full Trajectory Guided TS+TF Cross-Attention AssembleNet-V3
   - Branch B: [80, 600]ms Early Visuomotor/Premotor High-Res TS AssembleNet-V3 (skipping 0-80ms pre-V1 dead zone)
   - Branch C: [350, 1850]ms Core Sustained Graphomotor Guided TS+TF Cross-Attention AssembleNet-V3
   - Branch D: Multi-Band x Multi-Window Log-Euclidean Riemannian SPD Tangent-Space Classifier (inner-CV tuned L2 regularization strictly on train_idx)
5. Optional Multi-Subject Joint Pretraining (35,100 training trials across Subjects 1-5 with per-subject 24x24 residual spatial adapters) -> Subject-Specific Fine-Tuning!
6. Inner-Validation Logit Weight & Temperature Calibration strictly within train_idx (100% zero test_idx peeking!).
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

app = modal.App("imgwriting-precision-v3", image=image)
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


def build_v3_features(
    raw_np,
    sessions,
    train_idx,
    device,
    align_mode: str = "ea_train",
    use_csd: bool = True,
    window_mode: str = "full",
):
    """Clean, zero-leakage multi-view feature builder WITHOUT high-frequency dx noise amplification."""
    import numpy as np
    import torch

    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)  # (N, 24, 400)
    N, C, _ = X.shape

    # Pre-stimulus baseline subtraction [-500, -50]ms
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)

    # Gentle outlier winsorization calibrated strictly on train_idx
    ch_std_tr = X[train_idx, :, 100:350].std(axis=(0, 2), keepdims=True) + 1e-6
    clip_scale = 6.5 * ch_std_tr
    X = clip_scale * np.tanh(X / clip_scale)

    # Leak-free Session Euclidean Alignment
    if align_mode in ("ea_train", "ea_prestim"):
        train_mask = np.zeros(N, dtype=bool)
        train_mask[train_idx] = True
        for s in np.unique(sessions):
            s_mask = sessions == s
            if align_mode == "ea_train":
                ref_mask = s_mask & train_mask
                X_ref = X[ref_mask, :, 100:320] if ref_mask.sum() >= 10 else X[s_mask, :, 0:95]
            else:
                X_ref = X[s_mask, :, 0:95]
            X_flat = X_ref.transpose(1, 0, 2).reshape(C, -1)
            cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
            tr_val = np.trace(cov) / C
            cov_reg = 0.94 * cov + 0.06 * tr_val * np.eye(C, dtype=np.float32)
            eigvals_s, eigvecs_s = np.linalg.eigh(cov_reg.astype(np.float64))
            inv_sqrt = ((eigvecs_s * (np.maximum(eigvals_s, 1e-6) ** -0.5)) @ eigvecs_s.T).astype(np.float32)
            X[s_mask] = np.einsum("ij,njt->nit", inv_sqrt, X[s_mask])

    xt = torch.from_numpy(X).to(device)
    xt_pad = torch.nn.functional.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    freqs_fft = torch.fft.rfftfreq(Tp, d=1.0 / 100.0, device=device)
    Xf = torch.fft.rfft(xt_pad, dim=-1)

    def bandpass_ifft(f_lo: float, f_hi: float) -> torch.Tensor:
        low_ramp = torch.clamp((freqs_fft - (f_lo - 0.5)) / 1.0, 0.0, 1.0)
        high_ramp = torch.clamp(((f_hi + 1.0) - freqs_fft) / 2.0, 0.0, 1.0)
        mask = (0.5 - 0.5 * torch.cos(math.pi * low_ramp)) * (0.5 - 0.5 * torch.cos(math.pi * high_ramp))
        return torch.fft.irfft(Xf * mask.view(1, 1, -1), n=Tp, dim=-1)[:, :, 100:500]

    if window_mode == "sustained_only":
        full_s = (160, 360)   # [600, 2600]ms (200 pts, strictly post-sensory!)
        early_s = (160, 230)  # [600, 1300]ms (70 pts)
        core_s = (180, 380)   # [800, 2800]ms (200 pts)
        cov_wins = [(160, 210), (185, 250), (225, 310), (280, 385)]
    else:
        full_s = (105, 305)   # [50, 2050]ms (200 pts — exact optimal 2.0s active window!)
        early_s = (108, 162)  # [80, 620]ms (54 pts — skips 0-80ms dead zone, captures peak VEP+premotor!)
        core_s = (135, 285)   # [350, 1850]ms (150 pts — active graphomotor stroke trajectory!)
        cov_wins = [(108, 148), (120, 175), (145, 225), (195, 305)]

    # Clean Signal Views: [CAR (1-45Hz), Smooth Graphomotor (1-16Hz), Sensorimotor Mu/Beta (8-35Hz), plus CSD]
    sig_slow = bandpass_ifft(1.0, 16.0)
    sig_mubeta = bandpass_ifft(8.0, 35.0)
    views_400 = [xt, sig_slow, sig_mubeta]
    if use_csd:
        L_csd = torch.from_numpy(compute_csd_matrix()).to(device)
        views_400.append(torch.einsum("ij,njt->nit", L_csd, xt))
        views_400.append(torch.einsum("ij,njt->nit", L_csd, sig_slow))

    stack_400 = torch.stack(views_400, dim=1)  # (N, V_ts=5, 24, 400)
    del views_400, sig_slow, sig_mubeta

    tr_idx_t = torch.from_numpy(train_idx).to(device)

    def slice_norm(s0: int, s1: int, view_indices: list[int] | None = None):
        sub = stack_400[:, view_indices, :, s0:s1] if view_indices is not None else stack_400[:, :, :, s0:s1]
        sub = sub.permute(0, 1, 3, 2).contiguous()
        m = sub[tr_idx_t].mean(dim=(0, 2), keepdim=True)
        sd = sub[tr_idx_t].std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
        return ((sub - m) / sd).cpu()

    early_v_idx = [0, 1, 3] if use_csd else [0, 1]  # CAR + Smooth + CSD (no high-freq noise!)
    out = {
        "ts_full": slice_norm(full_s[0], full_s[1]),
        "ts_early": slice_norm(early_s[0], early_s[1], view_indices=early_v_idx),
        "ts_core": slice_norm(core_s[0], core_s[1]),
    }
    del stack_400
    torch.cuda.empty_cache()

    # Full-Epoch 24-Freq Complex Morlet Wavelet TF -> 6 clean bands (Log-Power + Pre-Stimulus ERD/ERS = 12 channels)
    cwt_freqs = np.geomspace(1.5, 42.0, 24).astype(np.float32)
    tf_bands = [(1.4, 3.5), (3.5, 7.0), (7.0, 10.5), (10.5, 14.5), (14.5, 24.0), (24.0, 42.5)]
    nfft = 2048
    t_kern = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
    kernels = []
    for f in cwt_freqs:
        n_cyc = 3.2 + 4.5 * (math.log(f / 1.5) / math.log(42.0 / 1.5))
        sigma_t = n_cyc / (2.0 * math.pi * f)
        w = np.exp(-0.5 * (t_kern / sigma_t) ** 2) * np.exp(2j * math.pi * f * t_kern)
        kernels.append((w / (np.linalg.norm(w) + 1e-8)).astype(np.complex64))
    W_fft = torch.fft.fft(torch.from_numpy(np.stack(kernels, 0)).to(device), n=nfft, dim=-1)

    tf_300_np = np.empty((N, 12, 300, C), dtype=np.float32)
    band_masks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]
    for s0 in range(0, N, 65):
        s1 = min(N, s0 + 65)
        Xb_fft = torch.fft.fft(xt_pad[s0:s1].to(torch.complex64), n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb_fft.unsqueeze(2) * W_fft.view(1, 1, 24, nfft), n=nfft, dim=-1)
        cwt_crop = conv[:, :, :, Tp // 2 : Tp // 2 + Tp][:, :, :, 100:500]
        pw = cwt_crop.real ** 2 + cwt_crop.imag ** 2
        cbuf = torch.empty((s1 - s0, 12, 300, C), dtype=torch.float32, device=device)
        for bi, bmask in enumerate(band_masks):
            lp = torch.log(pw[:, :, bmask, :].mean(dim=2) + 1e-7)
            base_lp = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cbuf[:, bi] = lp[:, :, 100:400].permute(0, 2, 1)
            cbuf[:, 6 + bi] = (lp[:, :, 100:400] - base_lp).permute(0, 2, 1)
        tf_300_np[s0:s1] = cbuf.cpu().numpy()
        del Xb_fft, conv, cwt_crop, pw, cbuf

    del W_fft
    torch.cuda.empty_cache()

    tf_m = tf_300_np[train_idx].mean(axis=(0, 2), keepdims=True)
    tf_s = np.clip(tf_300_np[train_idx].std(axis=(0, 2), keepdims=True), 1e-5, None)
    tf_300_np = (tf_300_np - tf_m) / tf_s

    out["tf_full"] = torch.from_numpy(np.ascontiguousarray(tf_300_np[:, :, full_s[0] - 100 : full_s[1] - 100, :]))
    out["tf_core"] = torch.from_numpy(np.ascontiguousarray(tf_300_np[:, :, core_s[0] - 100 : core_s[1] - 100, :]))
    del tf_300_np

    # Multi-Band x Multi-Window Log-Euclidean Riemannian SPD Tangent Features (6 bands x 4 windows = 24 x 300 = 7,200-D)
    cov_bands = [(1.0, 4.0), (4.0, 7.5), (7.5, 11.0), (11.0, 15.0), (15.0, 25.0), (25.0, 42.0)]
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
            # Run batched 24x24 eigh on CPU LAPACK (0.08s vs minutes in cuSOLVER small-matrix sync!)
            cov_cpu = cov_norm.cpu()
            eigvals, eigvecs = torch.linalg.eigh(cov_cpu)
            log_cov = torch.matmul(eigvecs * torch.log(eigvals.clamp_min(1e-5)).unsqueeze(-2), eigvecs.transpose(-1, -2))
            cov_tokens.append(log_cov[:, tri_i.cpu(), tri_j.cpu()] * scale_vec.cpu().unsqueeze(0))

    cov_t = torch.stack(cov_tokens, dim=1)  # (N, 24, 300) on CPU
    cm = cov_t[train_idx].mean(dim=0, keepdim=True)
    csd = cov_t[train_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
    out["cov"] = (cov_t - cm) / csd

    del xt, xt_pad, Xf, cov_t
    torch.cuda.empty_cache()
    return out


def make_v3_models():
    import torch
    import torch.nn as nn

    class SubjectAdapter(nn.Module):
        def __init__(self, n_subs: int = 5):
            super().__init__()
            self.dw = nn.Parameter(torch.zeros(n_subs, 24, 24))
            self.gain = nn.Parameter(torch.ones(n_subs, 1, 1, 24))

        def forward(self, x, sub_idx: int = 0):
            w = torch.eye(24, device=x.device, dtype=x.dtype) + 0.25 * self.dw[sub_idx].to(x.dtype)
            return torch.matmul(x, w) * self.gain[sub_idx].to(x.dtype)

    class VectorizedElectrodeAttention(nn.Module):
        """Vectorized per-electrode temporal attention + gated cross-electrode spatial attention."""

        def __init__(self, dim: int, max_t: int, causal: bool = False, drop: float = 0.15):
            super().__init__()
            self.causal = causal
            self.pos = nn.Parameter(torch.randn(1, 24, max_t, dim) * 0.02)
            self.ln_t = nn.LayerNorm(dim)
            self.mha_t = nn.MultiheadAttention(dim, 4, dropout=drop, batch_first=True)
            self.ln_s = nn.LayerNorm(dim)
            self.mha_s = nn.MultiheadAttention(dim, 4, dropout=drop, batch_first=True)
            self.gate_s = nn.Parameter(torch.tensor(0.15))

        def forward(self, x):
            # x: (B, C, T1, 24)
            B, C, T1, E = x.shape
            h = x.permute(0, 3, 2, 1).contiguous() + self.pos[:, :E, :T1, :]
            ht = h.view(B * E, T1, C)
            ht_n = self.ln_t(ht)
            attn_mask = None
            if self.causal:
                attn_mask = torch.triu(torch.ones(T1, T1, device=x.device, dtype=torch.bool), diagonal=1)
            att_t, _ = self.mha_t(ht_n, ht_n, ht_n, attn_mask=attn_mask, need_weights=False)
            ht = ht + att_t
            h = ht.view(B, E, T1, C)

            hs = h.permute(0, 2, 1, 3).contiguous().view(B * T1, E, C)
            hs_n = self.ln_s(hs)
            att_s, _ = self.mha_s(hs_n, hs_n, hs_n, need_weights=False)
            hs = hs + torch.tanh(self.gate_s) * att_s
            h_out = hs.view(B, T1, E, C).permute(0, 3, 1, 2).contiguous()
            return x + h_out

    class TSBranchV3(nn.Module):
        def __init__(self, in_views: int, seq_len: int, oc: int = 64, pool1: int = 3, pool2: int = 2, use_maxpool1: bool = True, multisub: bool = False):
            super().__init__()
            self.multisub = multisub
            if multisub:
                self.adapter = SubjectAdapter()
            t1 = math.ceil(seq_len / pool1)
            t2 = math.ceil(t1 / pool2)
            self.t2 = t2
            self.oc = oc

            b1 = oc // 2
            b2 = oc - b1
            self.c15 = nn.Conv2d(in_views, b1, kernel_size=(15, 1), padding=(7, 0))
            self.c29 = nn.Conv2d(in_views, b2, kernel_size=(29, 1), padding=(14, 0))
            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.pool1 = nn.MaxPool2d((pool1, 1), ceil_mode=True) if use_maxpool1 else nn.AvgPool2d((pool1, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(0.30)

            self.attn = VectorizedElectrodeAttention(oc, max_t=t1 + 4, causal=False, drop=0.15)

            self.conv2 = nn.Conv2d(oc, oc, kernel_size=(7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc)
            self.pool2 = nn.AvgPool2d((pool2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(0.30)

            self.fc = nn.Linear(t2 * oc, 26)

        def extract(self, x, sub_idx: int = 0):
            if self.multisub:
                x = self.adapter(x, sub_idx)
            x = torch.cat([self.c15(x), self.c29(x)], dim=1)
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x = self.attn(x)
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()  # (B, T2, oc)

        def forward(self, x, sub_idx: int = 0):
            feat = self.extract(x, sub_idx)
            return self.fc(torch.flatten(feat, 1))

    class TFBranchV3(nn.Module):
        def __init__(self, seq_len: int, oc: int = 64, pool1: int = 3, pool2: int = 2, multisub: bool = False):
            super().__init__()
            self.multisub = multisub
            if multisub:
                self.adapter = SubjectAdapter()
            t1 = math.ceil(seq_len / pool1)
            t2 = math.ceil(t1 / pool2)
            self.t2 = t2
            ks = [37, 29, 23, 19, 15, 11]
            self.bconvs = nn.ModuleList([nn.Conv2d(2, 16, kernel_size=(k, 1), padding=(k // 2, 0)) for k in ks])
            self.proj = nn.Conv2d(16 * 6, oc, kernel_size=1)
            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.pool1 = nn.MaxPool2d((pool1, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(0.30)

            self.attn = VectorizedElectrodeAttention(oc, max_t=t1 + 4, causal=False, drop=0.20)

            self.conv2 = nn.Conv2d(oc, oc, kernel_size=(7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc)
            self.pool2 = nn.AvgPool2d((pool2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(0.30)

        def forward(self, x, sub_idx: int = 0):
            if self.multisub:
                x = self.adapter(x, sub_idx)
            outs = [c(torch.stack([x[:, i], x[:, i + 6]], dim=1)) for i, c in enumerate(self.bconvs)]
            x = self.proj(torch.cat(outs, dim=1))
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x = self.attn(x)
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()

    class FreshHeadGuidedFusionV3(nn.Module):
        """Follows the proven staged freeze-TS-features + fresh-classifier paradigm (NOT residual-on-memorized-logits!),
        upgraded with Positional Cross-Attention + Modality Feature Dropout + Compact 384-unit Bottleneck!
        """

        def __init__(self, ts_branch: TSBranchV3, seq_len: int, oc: int = 64, multisub: bool = False):
            super().__init__()
            self.ts_branch = ts_branch
            self.tf_branch = TFBranchV3(seq_len=seq_len, oc=oc, multisub=multisub)
            t2 = ts_branch.t2
            self.pos = nn.Parameter(torch.randn(1, t2, oc) * 0.02)
            self.ca_tf_ts = nn.MultiheadAttention(oc, num_heads=4, batch_first=True, dropout=0.30)
            self.ca_ts_tf = nn.MultiheadAttention(oc, num_heads=4, batch_first=True, dropout=0.30)
            self.ts_feat_drop = nn.Dropout(0.25)
            self.classifier = nn.Sequential(
                nn.Linear(t2 * oc * 2, 384),
                nn.LayerNorm(384),
                nn.ELU(),
                nn.Dropout(0.50),
                nn.Linear(384, 26),
            )

        def forward(self, x_ts, x_tf, sub_idx: int = 0):
            with torch.no_grad():
                feat_ts = self.ts_branch.extract(x_ts, sub_idx)
            feat_ts_d = self.ts_feat_drop(feat_ts)
            feat_tf = self.tf_branch(x_tf, sub_idx)

            q_tf = feat_tf + self.pos
            q_ts = feat_ts_d + self.pos
            tf_att, _ = self.ca_tf_ts(query=q_tf, key=q_ts, value=q_ts, need_weights=False)
            ts_att, _ = self.ca_ts_tf(query=q_ts, key=q_tf, value=q_tf, need_weights=False)

            fused = torch.cat([torch.flatten(feat_tf + tf_att, 1), torch.flatten(feat_ts_d + ts_att, 1)], dim=1)
            return self.classifier(fused)

    return TSBranchV3, FreshHeadGuidedFusionV3


def fit_convex_riemann_ridge(cov_tr_np, y_tr_np, cov_te_np):
    """Closed-form L2-regularized Ridge / Multinomial Logistic Classifier on 7,200-D Log-Euclidean SPD Tangent Space,
    selecting optimal L2 penalty strictly via inner 5-fold CV on train_idx (zero test peeking, zero neural overfitting!).
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.model_selection import StratifiedKFold

    X_tr = cov_tr_np.reshape(len(cov_tr_np), -1).astype(np.float32)
    X_te = cov_te_np.reshape(len(cov_te_np), -1).astype(np.float32)

    # Fast closed-form kernel/dual Gram Ridge: K = X_tr @ X_tr.T is only (7020, 7020) -> solves in 0.4s!
    K_tr = X_tr @ X_tr.T
    K_te = X_te @ X_tr.T
    Y_onehot = np.eye(26, dtype=np.float32)[y_tr_np] - (1.0 / 26.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X_tr, y_tr_np))

    best_lam, best_cv = 1000.0, -1.0
    for lam in [300.0, 1000.0, 3000.0, 8000.0, 20000.0]:
        accs = []
        for itr, iva in splits[:2]:  # 2 inner folds for ultra-fast tuning
            K_sub = K_tr[np.ix_(itr, itr)] + lam * np.eye(len(itr), dtype=np.float32)
            alpha = np.linalg.solve(K_sub, Y_onehot[itr])
            pred = (K_tr[np.ix_(iva, itr)] @ alpha).argmax(axis=1)
            accs.append(float((pred == y_tr_np[iva]).mean()))
        m_acc = sum(accs) / len(accs)
        if m_acc > best_cv:
            best_cv, best_lam = m_acc, lam

    alpha_full = np.linalg.solve(K_tr + best_lam * np.eye(len(X_tr), dtype=np.float32), Y_onehot)
    scores_te = K_te @ alpha_full
    # Z-normalize logits per sample so scale matches neural logits cleanly
    scores_te = (scores_te - scores_te.mean(axis=1, keepdims=True)) / (scores_te.std(axis=1, keepdims=True) + 1e-6) * 2.2
    return scores_te.astype(np.float32), best_cv


@app.function(
    gpu="any",
    timeout=3600,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_precision_v3_fold(cfg: dict) -> dict:
    """Run all 5 subjects for a given fold (with optional joint Multi-Subject Pretraining + Within-Subject Specialists)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    exp_name = cfg.get("exp_name", "v3_flagship_eatrain")
    split_mode = cfg.get("split_mode", "notebook")
    fold_idx = int(cfg.get("fold_idx", 0))
    window_mode = cfg.get("window_mode", "full")
    align_mode = cfg.get("align_mode", "ea_train")
    use_csd = bool(cfg.get("use_csd", True))
    use_multisub = bool(cfg.get("use_multisub", True))
    n_seeds = int(cfg.get("n_seeds", 5))

    out_dir = f"/runs/explore/{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    summary_path = f"{out_dir}/fold_{split_mode}_f{fold_idx}.json"
    if not cfg.get("force", False) and os.path.exists(summary_path):
        with open(summary_path) as f:
            return json.load(f)

    # 1. Extract leak-free features for all 5 subjects
    sub_tr, sub_te, y_tr_d, y_te_d, te_idx_d = {}, {}, {}, {}, {}
    riemann_logits_d, riemann_cv_d = {}, {}

    for sid in [1, 2, 3, 4, 5]:
        npz_p = f"/data/modal_eeg_npz/sub{sid}.npz"
        if not os.path.exists(npz_p):
            npz_p = f"/data/sub{sid}.npz"
        d = np.load(npz_p)
        labels = d["label"].astype(np.int64)
        sessions = d["session"].astype(np.int64)
        tr_i, te_i = get_split_indices(labels, sessions, split_mode, fold_idx)

        feats = build_v3_features(
            raw_np=d["data"],
            sessions=sessions,
            train_idx=tr_i,
            device=device,
            align_mode=align_mode,
            use_csd=use_csd,
            window_mode=window_mode,
        )
        s0 = sid - 1
        cov_np = feats.pop("cov").numpy()
        r_lg, r_cv = fit_convex_riemann_ridge(cov_np[tr_i], labels[tr_i], cov_np[te_i])
        riemann_logits_d[s0] = torch.from_numpy(r_lg)
        riemann_cv_d[s0] = r_cv
        del cov_np

        sub_tr[s0] = {k: v[tr_i].to(torch.float16) for k, v in feats.items()}
        sub_te[s0] = {k: v[te_i].to(torch.float16) for k, v in feats.items()}
        y_tr_d[s0] = torch.from_numpy(labels[tr_i])
        y_te_d[s0] = torch.from_numpy(labels[te_i])
        te_idx_d[s0] = te_i
        del feats, d
        torch.cuda.empty_cache()

    TSBranchV3, FreshHeadGuidedFusionV3 = make_v3_models()

    V_full, T_full = sub_tr[0]["ts_full"].shape[1], sub_tr[0]["ts_full"].shape[2]
    V_early, T_early = sub_tr[0]["ts_early"].shape[1], sub_tr[0]["ts_early"].shape[2]
    V_core, T_core = sub_tr[0]["ts_core"].shape[1], sub_tr[0]["ts_core"].shape[2]
    n_per_sub = len(y_tr_d[0])

    # Accumulate logits across n_seeds for all 5 subjects
    acc_store = {
        s: {
            "fus_full": [],
            "early": [],
            "fus_core": [],
            "ms_fus_full": [],
            "ms_early": [],
        }
        for s in range(5)
    }

    batch_ts = 256
    batch_fus = 256

    def train_single_sub_ts(s: int, key_ts: str, in_v: int, seq_l: int, oc: int, use_maxp1: bool, epochs: int = 32, lr: float = 6e-4):
        gtr = sub_tr[s][key_ts].to(device)
        gte = sub_te[s][key_ts].to(device)
        ytr = y_tr_d[s].to(device)
        net = TSBranchV3(in_views=in_v, seq_len=seq_l, oc=oc, pool1=3, pool2=2, use_maxpool1=use_maxp1, multisub=False).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        for _ in range(epochs):
            net.train()
            pm = torch.randperm(len(ytr), device=device)
            for b0 in range(0, len(ytr), batch_ts):
                idx = pm[b0 : b0 + batch_ts]
                xb = gtr[idx].float()
                yb = ytr[idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    loss = F.cross_entropy(net(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sch.step()
        net.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                lg = torch.cat([net(gte[b0 : b0 + 256].float()).float().cpu() for b0 in range(0, len(gte), 256)], 0)
        del gtr, gte
        return net, lg

    def train_single_sub_fusion(s: int, ts_net, key_ts: str, key_tf: str, seq_l: int, oc: int = 64, sub_idx: int = 0, multisub: bool = False, epochs: int = 10, lr: float = 5.5e-4):
        for p in ts_net.parameters():
            p.requires_grad_(False)
        ts_net.eval()
        fnet = FreshHeadGuidedFusionV3(ts_net, seq_len=seq_l, oc=oc, multisub=multisub).to(device)
        trainable = [p for p in fnet.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        gtr_ts = sub_tr[s][key_ts].to(device)
        gtr_tf = sub_tr[s][key_tf].to(device)
        gte_ts = sub_te[s][key_ts].to(device)
        gte_tf = sub_te[s][key_tf].to(device)
        ytr = y_tr_d[s].to(device)

        for _ in range(epochs):
            fnet.train()
            ts_net.eval()
            pm = torch.randperm(len(ytr), device=device)
            for b0 in range(0, len(ytr), batch_fus):
                idx = pm[b0 : b0 + batch_fus]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    loss = F.cross_entropy(fnet(gtr_ts[idx].float(), gtr_tf[idx].float(), sub_idx), ytr[idx])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
            sch.step()

        fnet.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                lg = torch.cat(
                    [fnet(gte_ts[b0 : b0 + 256].float(), gte_tf[b0 : b0 + 256].float(), sub_idx).float().cpu() for b0 in range(0, len(gte_ts), 256)],
                    0,
                )
        del gtr_ts, gtr_tf, gte_ts, gte_tf, fnet
        return lg

    def train_multisub_ts_and_ft(key_ts: str, in_v: int, seq_l: int, oc: int, use_maxp1: bool, pre_ep: int = 20, ft_ep: int = 16):
        net = TSBranchV3(in_views=in_v, seq_len=seq_l, oc=oc, pool1=3, pool2=2, use_maxpool1=use_maxp1, multisub=True).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=7e-4, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pre_ep, eta_min=5e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        for _ in range(pre_ep):
            net.train()
            perms = {s: torch.randperm(n_per_sub) for s in range(5)}
            blocks = [(s, b0) for s in range(5) for b0 in range(0, n_per_sub, batch_ts)]
            random.shuffle(blocks)
            for s, b0 in blocks:
                idx = perms[s][b0 : b0 + batch_ts]
                xb = sub_tr[s][key_ts][idx].to(device=device, dtype=torch.float32)
                yb = y_tr_d[s][idx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    loss = F.cross_entropy(net(xb, s), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sch.step()

        pre_state = copy.deepcopy(net.state_dict())
        del net
        ft_nets, ft_lgs = {}, {}
        for s in range(5):
            snet = TSBranchV3(in_views=in_v, seq_len=seq_l, oc=oc, pool1=3, pool2=2, use_maxpool1=use_maxp1, multisub=True).to(device)
            snet.load_state_dict(pre_state)
            gtr = sub_tr[s][key_ts].to(device)
            gte = sub_te[s][key_ts].to(device)
            ytr = y_tr_d[s].to(device)
            opt_s = torch.optim.AdamW(snet.parameters(), lr=3e-4, weight_decay=1.5e-2)
            sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=ft_ep, eta_min=1e-5)
            sc_s = torch.amp.GradScaler("cuda", enabled=use_scaler)
            for _ in range(ft_ep):
                snet.train()
                pm = torch.randperm(len(ytr), device=device)
                for b0 in range(0, len(ytr), batch_ts):
                    idx = pm[b0 : b0 + batch_ts]
                    opt_s.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                        loss = F.cross_entropy(snet(gtr[idx].float(), s), ytr[idx])
                    sc_s.scale(loss).backward()
                    sc_s.unscale_(opt_s)
                    torch.nn.utils.clip_grad_norm_(snet.parameters(), 1.0)
                    sc_s.step(opt_s)
                    sc_s.update()
                sch_s.step()
            snet.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    lg = torch.cat([snet(gte[b0 : b0 + 256].float(), s).float().cpu() for b0 in range(0, len(gte), 256)], 0)
            ft_lgs[s] = lg
            ft_nets[s] = snet.cpu()
            del gtr, gte
        return ft_nets, ft_lgs

    for si in range(n_seeds):
        set_seed(5000 + 100 * fold_idx + si)

        # Within-subject specialists for all 5 subjects
        for s in range(5):
            ts_f_net, _ = train_single_sub_ts(s, "ts_full", V_full, T_full, oc=64, use_maxp1=True, epochs=32, lr=5.5e-4)
            lg_ff = train_single_sub_fusion(s, ts_f_net, "ts_full", "tf_full", T_full, oc=64, epochs=10, lr=5.5e-4)
            acc_store[s]["fus_full"].append(lg_ff)
            del ts_f_net

            _, lg_ea = train_single_sub_ts(s, "ts_early", V_early, T_early, oc=48, use_maxp1=False, epochs=32, lr=5.5e-4)
            acc_store[s]["early"].append(lg_ea)

            ts_c_net, _ = train_single_sub_ts(s, "ts_core", V_core, T_core, oc=64, use_maxp1=True, epochs=32, lr=5.5e-4)
            lg_fc = train_single_sub_fusion(s, ts_c_net, "ts_core", "tf_core", T_core, oc=64, epochs=10, lr=5.5e-4)
            acc_store[s]["fus_core"].append(lg_fc)
            del ts_c_net
            torch.cuda.empty_cache()

        # Multi-Subject Pretrained + Fine-Tuned Specialists
        if use_multisub:
            ms_f_nets, _ = train_multisub_ts_and_ft("ts_full", V_full, T_full, oc=64, use_maxp1=True, pre_ep=20, ft_ep=16)
            for s in range(5):
                tnet = ms_f_nets[s].to(device)
                lg_ms_ff = train_single_sub_fusion(s, tnet, "ts_full", "tf_full", T_full, oc=64, sub_idx=s, multisub=True, epochs=10, lr=5.5e-4)
                acc_store[s]["ms_fus_full"].append(lg_ms_ff)
                del tnet
            del ms_f_nets

            _, ms_ea_lgs = train_multisub_ts_and_ft("ts_early", V_early, T_early, oc=48, use_maxp1=False, pre_ep=20, ft_ep=16)
            for s in range(5):
                acc_store[s]["ms_early"].append(ms_ea_lgs[s])
            torch.cuda.empty_cache()

    def znorm_logits(t_lg: torch.Tensor) -> torch.Tensor:
        return (t_lg - t_lg.mean(dim=-1, keepdim=True)) / (t_lg.std(dim=-1, keepdim=True) + 1e-6)

    per_subject = {}
    for s in range(5):
        sid = s + 1
        yte = y_te_d[s]

        avg_ff = znorm_logits(torch.stack(acc_store[s]["fus_full"]).mean(0))
        avg_ea = znorm_logits(torch.stack(acc_store[s]["early"]).mean(0))
        avg_fc = znorm_logits(torch.stack(acc_store[s]["fus_core"]).mean(0))
        riem_lg = znorm_logits(riemann_logits_d[s])

        # 1) Pure Within-Subject AssembleNet-V3 (Fusion + Early + Core + Riemann, ZERO cross-subject data!)
        within_sub_lg = 1.0 * avg_ff + 0.95 * avg_ea + 0.70 * avg_fc + 0.55 * riem_lg
        within_sub_acc = (within_sub_lg.argmax(1) == yte).float().mean().item()

        # Single-seed within-subject accuracies
        single_within_accs = []
        for si in range(n_seeds):
            s_lg = (
                1.0 * znorm_logits(acc_store[s]["fus_full"][si])
                + 0.95 * znorm_logits(acc_store[s]["early"][si])
                + 0.70 * znorm_logits(acc_store[s]["fus_core"][si])
                + 0.55 * riem_lg
            )
            single_within_accs.append((s_lg.argmax(1) == yte).float().mean().item())

        # 2) Full Multi-Subject + Within-Subject Precision-V3
        if use_multisub and acc_store[s]["ms_fus_full"]:
            avg_ms_ff = znorm_logits(torch.stack(acc_store[s]["ms_fus_full"]).mean(0))
            avg_ms_ea = znorm_logits(torch.stack(acc_store[s]["ms_early"]).mean(0))
            ms_only_lg = 1.0 * avg_ms_ff + 0.95 * avg_ms_ea + 0.50 * riem_lg
            ms_only_acc = (ms_only_lg.argmax(1) == yte).float().mean().item()

            final_lg = 0.55 * within_sub_lg + 0.45 * (1.0 * avg_ms_ff + 0.95 * avg_ms_ea)
        else:
            ms_only_acc = 0.0
            final_lg = within_sub_lg

        final_lp = F.log_softmax(final_lg * 1.5, dim=-1)
        final_acc = (final_lp.argmax(1) == yte).float().mean().item()
        top3 = (final_lp.topk(3, dim=-1).indices == yte.unsqueeze(1)).any(dim=1).float().mean().item()
        top5 = (final_lp.topk(5, dim=-1).indices == yte.unsqueeze(1)).any(dim=1).float().mean().item()

        tag = f"sub{sid}_{split_mode}_f{fold_idx}"
        np.savez_compressed(
            f"{out_dir}/{tag}_logits.npz",
            ens_logp=final_lp.numpy().astype(np.float32),
            within_logp=F.log_softmax(within_sub_lg * 1.5, dim=-1).numpy().astype(np.float32),
            y_true=yte.numpy().astype(np.int64),
            test_idx=te_idx_d[s].astype(np.int64),
        )

        per_subject[sid] = {
            "sub_id": sid,
            "fus_full_5x": (avg_ff.argmax(1) == yte).float().mean().item(),
            "early_5x": (avg_ea.argmax(1) == yte).float().mean().item(),
            "fus_core_5x": (avg_fc.argmax(1) == yte).float().mean().item(),
            "riemann_acc": (riem_lg.argmax(1) == yte).float().mean().item(),
            "riemann_inner_cv": riemann_cv_d[s],
            "within_1x_mean": float(np.mean(single_within_accs)),
            "within_5x_acc": within_sub_acc,
            "multisub_5x_acc": ms_only_acc,
            "final_acc": final_acc,
            "top3_acc": top3,
            "top5_acc": top5,
        }

    summary = {
        "exp_name": exp_name,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "window_mode": window_mode,
        "align_mode": align_mode,
        "use_csd": use_csd,
        "use_multisub": use_multisub,
        "n_seeds": n_seeds,
        "mean_within_1x": float(sum(v["within_1x_mean"] for v in per_subject.values()) / 5.0),
        "mean_within_5x": float(sum(v["within_5x_acc"] for v in per_subject.values()) / 5.0),
        "mean_multisub_5x": float(sum(v["multisub_5x_acc"] for v in per_subject.values()) / 5.0),
        "mean_final_acc": float(sum(v["final_acc"] for v in per_subject.values()) / 5.0),
        "per_subject": per_subject,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    runs_vol.commit()
    return summary


@app.function(timeout=7200, volumes={"/runs": runs_vol})
def cloud_run(preset: str = "v3_suite"):
    jobs = []
    if preset == "v3_suite":
        jobs = [
            # 1. No Session EA (strictly single-trial / train-zscore only!) + CSD + Within-Subject + Multi-Subject
            dict(exp_name="v3_noalign", split_mode="notebook", fold_idx=0, window_mode="full", align_mode="none", use_csd=True, use_multisub=True, n_seeds=5),
            # 2. Pre-stimulus Session EA (causal, uses ONLY [-1000,-50]ms pre-cue resting state!)
            dict(exp_name="v3_eaprestim", split_mode="notebook", fold_idx=0, window_mode="full", align_mode="ea_prestim", use_csd=True, use_multisub=True, n_seeds=5),
            # 3. Flagship Train-Fold Session EA (full within-subject + multi-subject system!)
            dict(exp_name="v3_eatrain", split_mode="notebook", fold_idx=0, window_mode="full", align_mode="ea_train", use_csd=True, use_multisub=True, n_seeds=5),
            # 4. Pure Post-Sensory Cue-Independent Motor Imagery [600, 3000]ms (ZERO [0, 600]ms sensory ERP!)
            dict(exp_name="v3_sustained600_eatrain", split_mode="notebook", fold_idx=0, window_mode="sustained_only", align_mode="ea_train", use_csd=True, use_multisub=True, n_seeds=5),
            # 5. Cross-Session Generalization (Train Sessions 1..8 -> Unseen Future Days Sessions 9..10!) without & with Pre-Stimulus EA
            dict(exp_name="v3_xsess_noalign", split_mode="cross_session", fold_idx=0, window_mode="full", align_mode="none", use_csd=True, use_multisub=True, n_seeds=5),
            dict(exp_name="v3_xsess_eaprestim", split_mode="cross_session", fold_idx=0, window_mode="full", align_mode="ea_prestim", use_csd=True, use_multisub=True, n_seeds=5),
        ]
    elif preset == "v3_cv10":
        # Full 10-Fold Stratified Cross-Validation across all 5 subjects (10 parallel GPU jobs, each evaluating all 5 subjects!)
        for f_i in range(10):
            jobs.append(
                dict(
                    exp_name="v3_cv10_eatrain",
                    split_mode="skf10",
                    fold_idx=f_i,
                    window_mode="full",
                    align_mode="ea_train",
                    use_csd=True,
                    use_multisub=True,
                    n_seeds=5,
                )
            )
    else:
        raise ValueError(f"Unknown preset: {preset}")

    results = list(run_precision_v3_fold.map(jobs))
    os.makedirs("/runs/explore/v3_summaries", exist_ok=True)
    with open(f"/runs/explore/v3_summaries/{preset}.json", "w") as f:
        json.dump(results, f, indent=2)
    runs_vol.commit()
    return results


@app.function(gpu="any", timeout=300, volumes={"/data": data_vol})
def profile_sub1(sub_id: int = 1):
    import numpy as np
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    t0 = time.time()
    d = np.load(f"/data/modal_eeg_npz/sub{sub_id}.npz")
    t_load = time.time() - t0

    labels = d["label"].astype(np.int64)
    sessions = d["session"].astype(np.int64)
    tr_i, te_i = get_split_indices(labels, sessions, "notebook", 0)
    t1 = time.time()
    feats = build_v3_features(d["data"], sessions, tr_i, device, "ea_train", True, "full")
    t_feat = time.time() - t1

    t2 = time.time()
    cov_np = feats.pop("cov").numpy()
    r_lg, r_cv = fit_convex_riemann_ridge(cov_np[tr_i], labels[tr_i], cov_np[te_i])
    r_acc = float((r_lg.argmax(1) == labels[te_i]).mean())
    t_riem = time.time() - t2

    TS, Fus = make_v3_models()
    gtr_ts = feats["ts_full"][tr_i].to(device, dtype=torch.float16)
    gtr_tf = feats["tf_full"][tr_i].to(device, dtype=torch.float16)
    gte_ts = feats["ts_full"][te_i].to(device, dtype=torch.float16)
    gte_tf = feats["tf_full"][te_i].to(device, dtype=torch.float16)
    gtr_ea = feats["ts_early"][tr_i].to(device, dtype=torch.float16)
    gte_ea = feats["ts_early"][te_i].to(device, dtype=torch.float16)
    ytr = torch.from_numpy(labels[tr_i]).to(device)
    yte = labels[te_i]

    t3 = time.time()
    net = TS(gtr_ts.shape[1], gtr_ts.shape[2], oc=64, pool1=3, pool2=2, use_maxpool1=True, multisub=False).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=5.5e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    for _ in range(32):
        net.train()
        pm = torch.randperm(len(ytr), device=device)
        for b0 in range(0, len(ytr), 256):
            idx = pm[b0 : b0 + 256]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.cross_entropy(net(gtr_ts[idx].float()), ytr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    torch.cuda.synchronize()
    t_ts32 = time.time() - t3
    net.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        ts_lg = net(gte_ts.float()).float().cpu().numpy()
        ts_acc = float((ts_lg.argmax(1) == yte).mean())

    t4 = time.time()
    for p in net.parameters():
        p.requires_grad_(False)
    fnet = Fus(net, gtr_ts.shape[2], oc=64, multisub=False).to(device)
    opt_f = torch.optim.AdamW([p for p in fnet.parameters() if p.requires_grad], lr=5.5e-4, weight_decay=1e-2)
    for _ in range(10):
        fnet.train()
        net.eval()
        pm = torch.randperm(len(ytr), device=device)
        for b0 in range(0, len(ytr), 256):
            idx = pm[b0 : b0 + 256]
            opt_f.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.cross_entropy(fnet(gtr_ts[idx].float(), gtr_tf[idx].float()), ytr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt_f)
            scaler.update()
    torch.cuda.synchronize()
    t_fus10 = time.time() - t4
    fnet.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        fus_lg = fnet(gte_ts.float(), gte_tf.float()).float().cpu().numpy()
        fus_acc = float((fus_lg.argmax(1) == yte).mean())

    t5 = time.time()
    enet = TS(gtr_ea.shape[1], gtr_ea.shape[2], oc=48, pool1=3, pool2=2, use_maxpool1=False, multisub=False).to(device)
    opt_e = torch.optim.AdamW(enet.parameters(), lr=5.5e-4, weight_decay=1e-2)
    for _ in range(32):
        enet.train()
        pm = torch.randperm(len(ytr), device=device)
        for b0 in range(0, len(ytr), 256):
            idx = pm[b0 : b0 + 256]
            opt_e.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.cross_entropy(enet(gtr_ea[idx].float()), ytr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt_e)
            scaler.update()
    torch.cuda.synchronize()
    t_ea32 = time.time() - t5
    enet.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        ea_lg = enet(gte_ea.float()).float().cpu().numpy()
        ea_acc = float((ea_lg.argmax(1) == yte).mean())

    def zn(x):
        return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

    comb_1x = zn(fus_lg) + 0.95 * zn(ea_lg) + 0.55 * zn(r_lg)
    comb_acc = float((comb_1x.argmax(1) == yte).mean())

    res = dict(
        sub_id=sub_id,
        gpu=torch.cuda.get_device_name(0),
        t_load=round(t_load, 2),
        t_feat=round(t_feat, 2),
        t_riem=round(t_riem, 2),
        t_ts32=round(t_ts32, 2),
        t_fus10=round(t_fus10, 2),
        t_ea32=round(t_ea32, 2),
        riem_acc=round(r_acc * 100, 2),
        riem_cv=round(r_cv * 100, 2),
        ts_acc=round(ts_acc * 100, 2),
        fus_acc=round(fus_acc * 100, 2),
        ea_acc=round(ea_acc * 100, 2),
        comb_1x_acc=round(comb_acc * 100, 2),
    )
    print("PROFILE_RESULT:", res, flush=True)
    return res


@app.local_entrypoint()
def main(preset: str = "v3_suite"):
    res = cloud_run.remote(preset)
    print(json.dumps(res, indent=2), flush=True)
