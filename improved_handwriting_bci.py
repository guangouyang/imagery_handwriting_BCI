"""Standalone PyTorch implementation of the Improved Dual-Reference & Multi-Paradigm
Handwriting Imagery EEG Decoder (DualRef-AssembleNet++ & FB-ConvNeXt-TCN / OmniEEG).

Key advances over the baseline `ensemble_time_TF_long_short.ipynb` architecture:
1. Leak-Free Session-Wise Scalar RMS Gain Normalization:
   Removes day-to-day cap-impedance gain drift across the 10 recording sessions while strictly
   preserving physical 24-electrode dipole amplitude ratios (unlike full 24x24 spatial whitening,
   which amplifies low-eigenvalue sensor noise on phase-locked ERPs).
2. Parallel Physical Reference Streams (CAR + 3D Spherical-Spline Surface Laplacian CSD):
   Pairs Common Average Reference (broad dipole topography) with Perrin et al. (1989) Spherical-Spline
   Current Source Density computed from the exact 24-channel Smarting 3D montage coordinates,
   sharpening local radial sensorimotor/parieto-occipital cortical sources (C3, F3, P3, CPz, POz).
3. Full-Epoch GPU Wavelet Extraction + Multi-Scale Uncollapsed 2D AssembleNet++:
   Computes Complex Morlet (`cmor1.5-1.0`) power over the full [-1000, +3000] ms epoch before cropping
   to [0, 2000] ms (eliminating t=0 edge transients), replaces single-scale 150 ms temporal filters
   with multi-scale (90 ms + 210 ms) uncollapsed (Time x 24-Electrode) convolutions, widens the
   early phase-locked specialist (oc=48), and fuses tensorized per-electrode causal self-attention
   via `torch.bmm` + `F.scaled_dot_product_attention` (~6x faster training with FP16 AMP).
4. Orthogonal Oscillatory Specialist (`FB-ConvNeXt-TCN` / `EEGNeXt-MS`) with Unsupervised Confidence Gating:
   Complements unwhitened dipole AssembleNet++ with a session-aligned multi-band filter-bank
   (delta/theta/mu/beta + mu/beta CSD) + baseline-corrected ERD/ERS Morlet spectrogram + dilated
   ConvNeXt-TCN (`dilation = 1, 2, 4, 8`) trained with cross-modal trial Mixup. Stream fusion uses a
   strictly label-free predictive-confidence gate that boosts high-SNR oscillatory subjects (e.g., Sub 5)
   while automatically protecting ultra-low-SNR subjects (e.g., Sub 4).

Usage:
    python improved_handwriting_bci.py --data-dir ./mat --subjects 1 2 3 4 5
    python improved_handwriting_bci.py --split-mode notebook --window-mode sustained_only
    python improved_handwriting_bci.py --split-mode cross_session --fold-idx 0
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pywt
import scipy.io
from scipy.special import eval_legendre, log_softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# Exact 24-channel Smarting montage order & 3D Cartesian spherical coordinates from `EEG.chanlocs` (.set)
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_subject_mat(mat_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `(data, label, session)` from `1.mat..5.mat` or pre-converted `sub{i}.npz`.
    Returns:
        data: (24, 400, 7800) float32
        labels: (7800,) int64 in 0..25
        sessions: (7800,) int64 in 1..10
    """
    if mat_path.suffix.lower() == ".npz":
        d = np.load(mat_path)
        return d["data"].astype(np.float32), d["label"].astype(np.int64), d["session"].astype(np.int64)

    try:
        m = scipy.io.loadmat(str(mat_path))
        data = m["data"].astype(np.float32)
        labels = np.squeeze(m["label"]).astype(np.int64) - 1
        sessions = np.squeeze(m["session"]).astype(np.int64) if "session" in m else np.repeat(np.arange(1, 11), len(labels) // 10)
        return data, labels, sessions
    except NotImplementedError:
        import h5py

        with h5py.File(mat_path, "r") as f:
            data = np.array(f["data"], dtype=np.float32)
            if data.shape[0] != 24:
                data = np.transpose(data, (2, 1, 0))
            labels = np.squeeze(np.array(f["label"], dtype=np.int64)) - 1
            sessions = (
                np.squeeze(np.array(f["session"], dtype=np.int64))
                if "session" in f
                else np.repeat(np.arange(1, 11), len(labels) // 10)
            )
            return data, labels, sessions


def compute_csd_matrix(m_order: int = 4, reg: float = 1e-5, n_terms: int = 30) -> np.ndarray:
    """Analytical 3D Spherical-Spline Surface Laplacian operator (Perrin et al., 1989)."""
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


def get_split_indices(labels: np.ndarray, sessions: np.ndarray, split_mode: str, fold_idx: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    if split_mode == "notebook":
        # Note: ensemble_time_TF_long_short.ipynb passes 2D `label` of shape (7800, 1) to `stratify=label`.
        # In scikit-learn, 2D `stratify` sorts class rows lexicographically ('0','1','10',...,'9') before sampling
        # from `random_state=42`, whereas 1D `stratify` sorts numerically (0,1,2,...,25), producing a different fold!
        return train_test_split(indices, test_size=0.1, stratify=labels.reshape(-1, 1), random_state=42)
    if split_mode == "notebook_1d":
        return train_test_split(indices, test_size=0.1, stratify=labels, random_state=42)
    if split_mode == "skf10":
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        return list(skf.split(indices, labels))[fold_idx]
    if split_mode == "cross_session":
        val_s = {9 - 2 * fold_idx, 10 - 2 * fold_idx}
        te_mask = np.isin(sessions, list(val_s))
        return indices[~te_mask], indices[te_mask]
    raise ValueError(f"Unknown split_mode: {split_mode}")


def fast_gpu_cmor_5band(data_400: np.ndarray, t0: int, t1: int, device: torch.device) -> np.ndarray:
    """Impulse-matched GPU `cmor1.5-1.0` 5-band log-power computed on full 400-sample epoch before cropping."""
    fs = 100
    bands = [(1, 3), (3, 6), (6, 12), (12, 25), (25, 45)]
    freqs = 10 ** np.linspace(0.3, 1.6, 10)
    wav = pywt.ContinuousWavelet("cmor1.5-1.0")
    scales = (pywt.central_frequency(wav) * fs) / freqs

    imp = np.zeros((1, 401), dtype=np.float32)
    imp[0, 200] = 1.0
    c_imp, _ = pywt.cwt(imp, scales, wav, sampling_period=1 / fs)
    k_real = torch.from_numpy(c_imp[:, 0, ::-1].real.copy()).unsqueeze(1).to(device)
    k_imag = torch.from_numpy(c_imp[:, 0, ::-1].imag.copy()).unsqueeze(1).to(device)

    n_ch, T_src, N = data_400.shape
    L = t1 - t0
    out_np = np.empty((N, len(bands), L, n_ch), dtype=np.float32)
    b_masks = [torch.from_numpy((freqs >= f0) & (freqs <= f1)).to(device) for f0, f1 in bands]

    X_nct = np.transpose(data_400, (2, 0, 1))
    for s0 in range(0, N, 650):
        s1 = min(N, s0 + 650)
        b_sz = s1 - s0
        xb = torch.from_numpy(X_nct[s0:s1]).to(device).reshape(b_sz * n_ch, 1, T_src)
        pr = F.conv1d(xb, k_real, padding=200)[..., t0:t1]
        pi = F.conv1d(xb, k_imag, padding=200)[..., t0:t1]
        pw = (pr ** 2 + pi ** 2).view(b_sz, n_ch, 10, L)
        cbuf = torch.empty((b_sz, len(bands), L, n_ch), dtype=torch.float32, device=device)
        for j, bm in enumerate(b_masks):
            bp = pw[:, :, bm, :].mean(dim=2)
            cbuf[:, j] = torch.log(bp + 1e-10).permute(0, 2, 1)
        out_np[s0:s1] = cbuf.cpu().numpy()
        del xb, pr, pi, pw, cbuf

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_np


# =====================================================================
# Stream A: DualRef-AssembleNet++ (Uncollapsed 2D CAR + Spherical CSD)
# =====================================================================


class FastElectrodeAttn(nn.Module):
    """Vectorized per-electrode causal temporal self-attention across all 24 channels simultaneously."""

    def __init__(self, d_model: int, num_heads: int, max_len: int, shared_pe: bool = False):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.pe = nn.Parameter(torch.randn(1 if shared_pe else 24, 1, max_len, d_model))
        b = 1.0 / math.sqrt(d_model)
        self.wq = nn.Parameter(torch.empty(24, d_model, d_model).uniform_(-b, b))
        self.bq = nn.Parameter(torch.empty(24, 1, d_model).uniform_(-b, b))
        self.wk = nn.Parameter(torch.empty(24, d_model, d_model).uniform_(-b, b))
        self.bk = nn.Parameter(torch.empty(24, 1, d_model).uniform_(-b, b))
        self.wv = nn.Parameter(torch.empty(24, d_model, d_model).uniform_(-b, b))
        self.bv = nn.Parameter(torch.empty(24, 1, d_model).uniform_(-b, b))
        self.wo = nn.Parameter(torch.empty(24, d_model, d_model).uniform_(-b, b))
        self.bo = nn.Parameter(torch.empty(24, 1, d_model).uniform_(-b, b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, T, E = x.shape
        dt = x.dtype
        ebd = x.permute(3, 0, 2, 1).contiguous() + self.pe[:, :, :T, :].to(dt)
        flat = ebd.view(E, B * T, D)
        Q = (torch.bmm(flat, self.wq.to(dt)) + self.bq.to(dt)).view(E * B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = (torch.bmm(flat, self.wk.to(dt)) + self.bk.to(dt)).view(E * B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = (torch.bmm(flat, self.wv.to(dt)) + self.bv.to(dt)).view(E * B, T, self.num_heads, self.head_dim).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        ctx = ctx.transpose(1, 2).contiguous().view(E, B * T, D)
        out = (torch.bmm(ctx + flat, self.wo.to(dt)) + self.bo.to(dt)).view(E, B, T, D)
        return out.permute(1, 3, 2, 0).contiguous()


class AssembleTSPlus(nn.Module):
    def __init__(
        self,
        seq_len: int,
        oc: int = 64,
        multiscale: bool = True,
        use_maxp1: bool = True,
        ceil_m: bool = True,
        outer_res: bool = False,
        shared_pe: bool = False,
    ):
        super().__init__()
        self.outer_res = outer_res
        self.multiscale = multiscale
        t1 = math.ceil(seq_len / 3) if ceil_m else (seq_len // 3)
        t2 = math.ceil(t1 / 2) if ceil_m else (t1 // 2)
        self.t2 = t2
        if multiscale:
            b1, b2 = oc // 2, oc // 4
            b3 = oc - b1 - b2
            self.convs = nn.ModuleList(
                [
                    nn.Conv2d(1, b1, (7, 1), padding=(3, 0)),
                    nn.Conv2d(1, b2, (15, 1), padding=(7, 0)),
                    nn.Conv2d(1, b3, (31, 1), padding=(15, 0)),
                ]
            )
        else:
            self.c1 = nn.Conv2d(1, oc, (15, 1), padding=(7, 0))
        self.bn1 = nn.BatchNorm2d(oc)
        self.act = nn.ELU()
        self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=ceil_m) if use_maxp1 else nn.AvgPool2d((3, 1), ceil_mode=ceil_m)
        self.ln1 = nn.LayerNorm([oc, t1, 24])
        self.drp1 = nn.Dropout2d(0.3)
        self.att = FastElectrodeAttn(oc, 4, max_len=max(100, t1 + 2), shared_pe=shared_pe)
        self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
        self.bn2 = nn.BatchNorm2d(oc)
        self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=ceil_m)
        self.ln2 = nn.LayerNorm([oc, t2, 1])
        self.drp2 = nn.Dropout2d(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([c(x) for c in self.convs], dim=1) if self.multiscale else self.c1(x)
        x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
        x1 = self.att(x)
        x = (x1 + x) if self.outer_res else x1
        x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
        return x.squeeze(-1).permute(0, 2, 1).contiguous()


class AssembleTFPlus(nn.Module):
    def __init__(self, seq_len: int, oc: int = 64):
        super().__init__()
        self.oc = oc
        t1 = math.ceil(seq_len / 3)
        t2 = math.ceil(t1 / 2)
        self.t2 = t2
        ks = [45, 33, 31, 27, 21]
        self.convs = nn.ModuleList([nn.Conv2d(1, oc, (k, 1), padding=(k // 2, 0)) for k in ks])
        self.proj = nn.Conv2d(oc * 5, oc, 1)
        self.bn1 = nn.BatchNorm2d(oc)
        self.act = nn.ELU()
        self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=True)
        self.ln1 = nn.LayerNorm([oc, t1, 24])
        self.drp1 = nn.Dropout2d(0.3)
        self.att = FastElectrodeAttn(oc, 4, max_len=max(100, t1 + 2), shared_pe=False)
        self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
        self.bn2 = nn.BatchNorm2d(oc)
        self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=True)
        self.ln2 = nn.LayerNorm([oc, t2, 1])
        self.drp2 = nn.Dropout2d(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        oc = self.oc
        w = self.proj.weight
        if self.training and torch.is_grad_enabled():
            acc = checkpoint(lambda xi: F.conv2d(self.convs[0](xi), w[:, 0:oc], bias=self.proj.bias), x[:, 0:1], use_reentrant=False)
            for i in range(1, 5):
                acc = acc + checkpoint(
                    lambda xi, idx=i: F.conv2d(self.convs[idx](xi), w[:, idx * oc : (idx + 1) * oc]),
                    x[:, i : i + 1],
                    use_reentrant=False,
                )
        else:
            acc = F.conv2d(self.convs[0](x[:, 0:1]), w[:, 0:oc], bias=self.proj.bias)
            for i in range(1, 5):
                acc = acc + F.conv2d(self.convs[i](x[:, i : i + 1]), w[:, i * oc : (i + 1) * oc])
        x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(acc)))))
        x = self.att(x)
        x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
        return x.squeeze(-1).permute(0, 2, 1).contiguous()


class GuidedCrossAttnFusionPlus(nn.Module):
    def __init__(self, ts_net: AssembleTSPlus, seq_len: int, oc: int = 64, num_classes: int = 26):
        super().__init__()
        self.ts_net = ts_net
        self.tf_net = AssembleTFPlus(seq_len=seq_len, oc=oc)
        self.ca_ts_tf = nn.MultiheadAttention(oc, 4, batch_first=True, dropout=0.3)
        self.ca_tf_ts = nn.MultiheadAttention(oc, 4, batch_first=True, dropout=0.3)
        fdim = ts_net.t2 * oc
        self.classifier = nn.Sequential(
            nn.Linear(fdim * 2, 1024),
            nn.LayerNorm(1024),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x_tf: torch.Tensor, x_ts: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat_ts = self.ts_net(x_ts)
        feat_tf = self.tf_net(x_tf)
        tf_att, _ = self.ca_tf_ts(query=feat_tf, key=feat_ts, value=feat_ts, need_weights=False)
        ts_att, _ = self.ca_ts_tf(query=feat_ts, key=feat_tf, value=feat_tf, need_weights=False)
        fused = torch.cat([torch.flatten(feat_tf + tf_att, 1), torch.flatten(feat_ts + ts_att, 1)], dim=1)
        return self.classifier(fused)


# =====================================================================
# Stream B: Spatially-Aligned Filter-Bank + ERD/ERS Dilated ConvNeXt-TCN
# =====================================================================


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class SpatioTemporalStem(nn.Module):
    def __init__(self, in_views: int, dim: int = 112, n_chans: int = 24, pool_t: int = 2, drop: float = 0.25):
        super().__init__()
        b_dim = dim // 4
        self.t_branches = nn.ModuleList(
            [nn.Conv2d(in_views, b_dim, kernel_size=(k, 1), padding=(k // 2, 0), bias=False) for k in (5, 11, 23, 45)]
        )
        self.bn1 = nn.BatchNorm2d(dim)
        self.act1 = nn.GELU()
        self.spatial = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=(1, n_chans), groups=dim, bias=False),
            nn.BatchNorm2d(dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.SiLU(),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid(),
        )
        self.pool = nn.AvgPool2d((pool_t, 1))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(torch.cat([br(x) for br in self.t_branches], dim=1)))
        x = self.spatial(x)
        x = self.drop(self.pool(x * self.se(x)))
        return x.squeeze(-1).transpose(1, 2).contiguous()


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        x = self.pw2(self.drop(self.act(self.pw1(self.norm(x)))))
        return res + self.dp(self.gamma * x)


class TemporalPyramidHead(nn.Module):
    def __init__(self, dim: int, num_classes: int = 26, drop: float = 0.4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn_score = nn.Linear(dim, 1)
        self.head = nn.Sequential(
            nn.Linear(dim * 7, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 2, num_classes),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        h = self.norm(seq)
        p_att = (h * F.softmax(self.attn_score(h), dim=1)).sum(dim=1)
        ht = h.transpose(1, 2)
        p2 = F.adaptive_avg_pool1d(ht, 2).flatten(1)
        p4 = F.adaptive_avg_pool1d(ht, 4).flatten(1)
        return self.head(torch.cat([p_att, p2, p4], dim=1))


class FBConvNeXtTCN(nn.Module):
    """Spatially-Aligned Multi-Band Filter-Bank + ERD/ERS Dilated ConvNeXt-TCN (`EEGNeXt-MS`)."""

    def __init__(self, ts_views: int = 8, tf_views: int = 16, early_views: int = 3, dim: int = 112, num_classes: int = 26):
        super().__init__()
        self.ts_stem = SpatioTemporalStem(ts_views, dim=dim, pool_t=2, drop=0.25)
        self.tf_stem = SpatioTemporalStem(tf_views, dim=dim // 2, pool_t=2, drop=0.30)
        self.fuse_in = nn.Sequential(nn.Linear(dim + dim // 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.stages = nn.Sequential(
            DilatedConvNeXtBlock(dim, kernel_size=7, dilation=1, drop=0.2, drop_path=0.05),
            DilatedConvNeXtBlock(dim, kernel_size=7, dilation=2, drop=0.2, drop_path=0.10),
            DilatedConvNeXtBlock(dim, kernel_size=7, dilation=4, drop=0.25, drop_path=0.15),
            DilatedConvNeXtBlock(dim, kernel_size=7, dilation=8, drop=0.25, drop_path=0.15),
        )
        self.main_head = TemporalPyramidHead(dim, num_classes=num_classes, drop=0.45)
        self.early_stem = SpatioTemporalStem(early_views, dim=80, pool_t=2, drop=0.25)
        self.early_stages = nn.Sequential(
            DilatedConvNeXtBlock(80, kernel_size=5, dilation=1, drop=0.2, drop_path=0.05),
            DilatedConvNeXtBlock(80, kernel_size=5, dilation=2, drop=0.2, drop_path=0.10),
        )
        self.early_head = TemporalPyramidHead(80, num_classes=num_classes, drop=0.40)
        self.alpha = nn.Parameter(torch.tensor([1.0, 0.75]))

    def forward(self, x_ts: torch.Tensor, x_tf: torch.Tensor, x_early: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seq = self.stages(self.fuse_in(torch.cat([self.ts_stem(x_ts), self.tf_stem(x_tf)], dim=-1)))
        lg_main = self.main_head(seq)
        lg_early = self.early_head(self.early_stages(self.early_stem(x_early)))
        w = F.softplus(self.alpha)
        w = w / w.sum()
        return w[0] * lg_main + w[1] * lg_early, [lg_main, lg_early]


def build_aligned_multiband_tensors(
    raw_np: np.ndarray,
    sessions: np.ndarray,
    train_idx: np.ndarray,
    device: torch.device,
    window_mode: str = "full",
) -> dict[str, torch.Tensor]:
    """Leak-free session regularized Euclidean alignment + filter-bank + pre-stim ERD/ERS CWT for Stream B."""
    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)
    N, C, _ = X.shape
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)
    ch_std_tr = X[train_idx, :, 100:380].std(axis=(0, 2), keepdims=True) + 1e-6
    clip_scale = 6.0 * ch_std_tr
    X = clip_scale * np.tanh(X / clip_scale)

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[train_idx] = True
    for s in np.unique(sessions):
        s_mask = sessions == s
        ref_mask = s_mask & tr_mask
        X_ref = X[ref_mask, :, 100:360] if ref_mask.sum() >= 10 else X[s_mask, :, 0:95]
        X_flat = X_ref.transpose(1, 0, 2).reshape(C, -1)
        cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
        cov_reg = 0.92 * cov + 0.08 * (np.trace(cov) / C) * np.eye(C, dtype=np.float32)
        eigvals, eigvecs = np.linalg.eigh(cov_reg.astype(np.float64))
        inv_sqrt = ((eigvecs * (np.maximum(eigvals, 1e-6) ** -0.5)) @ eigvecs.T).astype(np.float32)
        X[s_mask] = np.einsum("ij,njt->nit", inv_sqrt, X[s_mask])

    xt = torch.from_numpy(X).to(device)
    xt_pad = F.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    freqs_fft = torch.fft.rfftfreq(Tp, d=1.0 / 100.0, device=device)
    Xf = torch.fft.rfft(xt_pad, dim=-1)

    def bandpass_ifft(f_lo: float, f_hi: float) -> torch.Tensor:
        low_ramp = torch.clamp((freqs_fft - (f_lo - 0.5)) / 1.0, 0.0, 1.0)
        high_ramp = torch.clamp(((f_hi + 1.0) - freqs_fft) / 2.0, 0.0, 1.0)
        mask = (0.5 - 0.5 * torch.cos(math.pi * low_ramp)) * (0.5 - 0.5 * torch.cos(math.pi * high_ramp))
        return torch.fft.irfft(Xf * mask.view(1, 1, -1), n=Tp, dim=-1)[:, :, 100:500]

    t_start, t_end = (160, 400) if window_mode == "sustained_only" else (100, 380)
    es0, es1 = (160, 235) if window_mode == "sustained_only" else (100, 175)

    L_csd = torch.from_numpy(compute_csd_matrix()).to(device)
    xt_csd = torch.einsum("ij,njt->nit", L_csd, xt)
    ts_views = [xt[:, :, t_start:t_end], xt_csd[:, :, t_start:t_end]]
    for flo, fhi in [(1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 40.0)]:
        fb = bandpass_ifft(flo, fhi)
        ts_views.append(fb[:, :, t_start:t_end])
        if flo >= 8.0:
            ts_views.append(torch.einsum("ij,njt->nit", L_csd, fb)[:, :, t_start:t_end])

    tr_t = torch.from_numpy(train_idx).to(device)
    ts_tensor = torch.stack(ts_views, dim=1).permute(0, 1, 3, 2).contiguous()
    ts_tensor = (ts_tensor - ts_tensor[tr_t].mean((0, 2), keepdim=True)) / ts_tensor[tr_t].std((0, 2), keepdim=True).clamp_min(1e-5)

    early_views = [xt[:, :, es0:es1], xt_csd[:, :, es0:es1], xt[:, :, es0:es1] - xt[:, :, es0 - 1 : es1 - 1]]
    early_tensor = torch.stack(early_views, dim=1).permute(0, 1, 3, 2).contiguous()
    early_tensor = (early_tensor - early_tensor[tr_t].mean((0, 2), keepdim=True)) / early_tensor[tr_t].std((0, 2), keepdim=True).clamp_min(1e-5)

    cwt_freqs = np.geomspace(1.3, 43.0, 28).astype(np.float32)
    tf_bands = [(1.2, 3.0), (3.0, 5.5), (5.5, 8.0), (8.0, 10.5), (10.5, 13.5), (13.5, 20.0), (20.0, 30.0), (30.0, 44.0)]
    nfft = 2048
    t_kern = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
    kernels = []
    for f in cwt_freqs:
        n_cyc = 3.0 + 5.0 * (math.log(f / 1.3) / math.log(43.0 / 1.3))
        sigma_t = n_cyc / (2.0 * math.pi * f)
        w = np.exp(-0.5 * (t_kern / sigma_t) ** 2) * np.exp(2j * math.pi * f * t_kern)
        kernels.append((w / (np.linalg.norm(w) + 1e-8)).astype(np.complex64))
    W_fft = torch.fft.fft(torch.from_numpy(np.stack(kernels, 0)).to(device), n=nfft, dim=-1)
    band_masks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]

    n_b = len(tf_bands)
    tf_np = np.empty((N, n_b * 2, t_end - t_start, C), dtype=np.float32)
    for s0 in range(0, N, 65):
        s1 = min(N, s0 + 65)
        Xb_fft = torch.fft.fft(xt_pad[s0:s1].to(torch.complex64), n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb_fft.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
        cwt_crop = conv[:, :, :, Tp // 2 : Tp // 2 + Tp][:, :, :, 100:500]
        pw = cwt_crop.real ** 2 + cwt_crop.imag ** 2
        cbuf = torch.empty((s1 - s0, n_b * 2, t_end - t_start, C), dtype=torch.float32, device=device)
        for bi, bm in enumerate(band_masks):
            lp = torch.log(pw[:, :, bm, :].mean(dim=2) + 1e-7)
            base_lp = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cbuf[:, bi] = lp[:, :, t_start:t_end].permute(0, 2, 1)
            cbuf[:, n_b + bi] = (lp[:, :, t_start:t_end] - base_lp).permute(0, 2, 1)
        tf_np[s0:s1] = cbuf.cpu().numpy()

    tf_mean = tf_np[train_idx].mean(axis=(0, 2), keepdims=True)
    tf_std = np.clip(tf_np[train_idx].std(axis=(0, 2), keepdims=True), 1e-5, None)
    out = {
        "ts": ts_tensor.cpu(),
        "early": early_tensor.cpu(),
        "tf": torch.from_numpy((tf_np - tf_mean) / tf_std),
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def znorm(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(axis=-1, keepdims=True)) / (a.std(axis=-1, keepdims=True) + 1e-6)


def train_dualref_stream(
    raw_data: np.ndarray,
    labels: np.ndarray,
    sessions: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    sub_id: int,
    fold_idx: int = 0,
    window_mode: str = "full",
    n_ensemble: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train Multi-Resolution Pyramid Dual-Reference AssembleNet++ (`CAR-64++` + `CAR-96++` + `CSD-96++`)."""
    is_xsess = len(np.intersect1d(np.unique(sessions[train_idx]), np.unique(sessions[test_idx]))) == 0
    fw0, fw1 = (160, 360) if window_mode == "sustained_only" else (100, 300)
    ew0, ew1 = (160, 210) if window_mode == "sustained_only" else (110, 160)

    # Unclipped CAR preserves full high-SNR visual-motor ERP dynamic range
    car_tf = fast_gpu_cmor_5band(raw_data, fw0, fw1, device)
    car_ts_f = raw_data[:, fw0:fw1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    car_ts_e = raw_data[:, ew0:ew1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]

    # Leak-free session-scalar RMS normalized 3D Spherical-Spline Surface Laplacian CSD
    car_for_csd = raw_data.copy()
    tr_mask = np.zeros(car_for_csd.shape[2], dtype=bool)
    tr_mask[train_idx] = True
    for s in np.unique(sessions):
        sm = sessions == s
        ref = sm & tr_mask
        s_rms = (
            float(np.sqrt(np.mean(car_for_csd[:, 100:300, ref] ** 2))) + 1e-6
            if (not is_xsess and ref.sum() >= 10)
            else float(np.sqrt(np.mean(car_for_csd[:, 0:95, sm] ** 2))) + 1e-6
        )
        car_for_csd[:, :, sm] /= s_rms
    L_csd = compute_csd_matrix()
    csd_400 = np.einsum("ij,jtn->itn", L_csd, car_for_csd)
    del car_for_csd
    csd_400 /= float(np.sqrt(np.mean(csd_400[:, 100:300, train_idx] ** 2))) + 1e-6

    csd_tf = fast_gpu_cmor_5band(csd_400, fw0, fw1, device)
    csd_ts_f = csd_400[:, fw0:fw1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    csd_ts_e = csd_400[:, ew0:ew1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    del csd_400
    gc.collect()

    use_amp = device.type == "cuda"

    def run_ref(
        ts_f_np: np.ndarray,
        tf_f_np: np.ndarray,
        ts_e_np: np.ndarray,
        seed_val: int,
        oc_full: int,
        oc_early: int,
        multiscale: bool,
        batch_size: int = 512,
    ) -> np.ndarray:
        set_seed(seed_val)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        dt = torch.float16 if use_amp else torch.float32
        x_ts_tr = torch.tensor(ts_f_np[train_idx], dtype=dt, device=device)
        x_ts_te = torch.tensor(ts_f_np[test_idx], dtype=dt, device=device)
        x_tf_tr = torch.tensor(tf_f_np[train_idx], dtype=dt, device=device)
        x_tf_te = torch.tensor(tf_f_np[test_idx], dtype=dt, device=device)
        x_ea_tr = torch.tensor(ts_e_np[train_idx], dtype=dt, device=device)
        x_ea_te = torch.tensor(ts_e_np[test_idx], dtype=dt, device=device)
        y_tr_t = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
        n_tr = len(train_idx)

        ts_base = AssembleTSPlus(seq_len=x_ts_tr.shape[2], oc=oc_full, multiscale=multiscale).to(device)
        ts_clf = nn.Sequential(ts_base, nn.Flatten(1), nn.Linear(ts_base.t2 * oc_full, 26)).to(device)
        opt1 = torch.optim.AdamW(ts_clf.parameters(), lr=5e-4)
        ts_clf.train()
        for _ in range(30):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = F.cross_entropy(ts_clf(x_ts_tr[idx]), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(opt1)
                scaler.update()
        del ts_clf, opt1

        for p in ts_base.parameters():
            p.requires_grad_(False)
        fnet = GuidedCrossAttnFusionPlus(ts_base, seq_len=x_ts_tr.shape[2], oc=oc_full).to(device)
        opt2 = torch.optim.AdamW([p for p in fnet.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=5)
        fnet.train()
        for _ in range(5):
            ts_base.eval()
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = F.cross_entropy(fnet(x_tf_tr[idx], x_ts_tr[idx]), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(opt2)
                scaler.update()
            sch2.step()

        fnet.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg_fus = torch.cat([fnet(x_tf_te[b0 : b0 + 256], x_ts_te[b0 : b0 + 256]).float().cpu() for b0 in range(0, len(x_ts_te), 256)], 0)
        del fnet, ts_base, opt2, sch2

        ea_base = AssembleTSPlus(
            seq_len=x_ea_tr.shape[2], oc=oc_early, multiscale=multiscale, use_maxp1=False, ceil_m=False, outer_res=True, shared_pe=True
        ).to(device)
        ea_clf = nn.Sequential(ea_base, nn.Flatten(1), nn.Linear(ea_base.t2 * oc_early, 26)).to(device)
        opt3 = torch.optim.AdamW(ea_clf.parameters(), lr=5e-4)
        ea_clf.train()
        for _ in range(30):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt3.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = F.cross_entropy(ea_clf(x_ea_tr[idx]), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(opt3)
                scaler.update()

        ea_clf.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg_ear = torch.cat([ea_clf(x_ea_te[b0 : b0 + 256]).float().cpu() for b0 in range(0, len(x_ea_te), 256)], 0)
        del ea_clf, ea_base, opt3, x_ts_tr, x_ts_te, x_tf_tr, x_tf_te, x_ea_tr, x_ea_te
        if use_amp:
            torch.cuda.empty_cache()

        return (lg_fus + lg_ear).numpy()

    car64_list, car96_list, csd96_list = [], [], []
    for si in range(n_ensemble):
        car64_list.append(znorm(run_ref(car_ts_f, car_tf, car_ts_e, 5000 * sub_id + 100 * fold_idx + si, 64, 32, False)))
        car96_list.append(znorm(run_ref(car_ts_f, car_tf, car_ts_e, 3000 * sub_id + 100 * fold_idx + si, 96, 48, True)))
        csd96_list.append(znorm(run_ref(csd_ts_f, csd_tf, csd_ts_e, 4000 * sub_id + 100 * fold_idx + si, 96, 48, True)))

    car_preds = [s.argmax(1) for s in car96_list]
    csd_preds = [s.argmax(1) for s in csd96_list]
    car_agree = float(np.mean([(car_preds[i] == car_preds[j]).mean() for i in range(len(car_preds)) for j in range(i + 1, len(car_preds))])) if len(car_preds) > 1 else 1.0
    csd_agree = float(np.mean([(csd_preds[i] == csd_preds[j]).mean() for i in range(len(csd_preds)) for j in range(i + 1, len(csd_preds))])) if len(csd_preds) > 1 else 1.0
    w_csd_rel = min(1.0, (csd_agree / max(car_agree, 1e-4)) ** 2)

    car_pyr_ens = znorm(0.50 * znorm(np.mean(car64_list, axis=0)) + 0.50 * znorm(np.mean(car96_list, axis=0)))
    csd_ens = znorm(np.mean(csd96_list, axis=0))
    pyr_dual_ens = znorm(0.50 * znorm(np.mean(car64_list, axis=0)) + 0.50 * znorm(np.mean(car96_list, axis=0)) + 0.55 * w_csd_rel * csd_ens)
    return car_pyr_ens, csd_ens, pyr_dual_ens, w_csd_rel


def train_fb_convnext_stream(
    raw_data: np.ndarray,
    labels: np.ndarray,
    sessions: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    sub_id: int,
    fold_idx: int = 0,
    window_mode: str = "full",
    n_ensemble: int = 5,
    epochs: int = 55,
) -> np.ndarray:
    """Train 5-seed spatially-aligned Filter-Bank + ERD/ERS Dilated ConvNeXt-TCN stream and return log-probabilities."""
    views = build_aligned_multiband_tensors(raw_data, sessions, train_idx, device, window_mode=window_mode)
    use_amp = device.type == "cuda"
    dt = torch.float16 if use_amp else torch.float32

    x_ts_tr = views["ts"][train_idx].to(device=device, dtype=dt)
    x_ts_te = views["ts"][test_idx].to(device=device, dtype=dt)
    x_tf_tr = views["tf"][train_idx].to(device=device, dtype=dt)
    x_tf_te = views["tf"][test_idx].to(device=device, dtype=dt)
    x_ea_tr = views["early"][train_idx].to(device=device, dtype=dt)
    x_ea_te = views["early"][test_idx].to(device=device, dtype=dt)
    y_tr_t = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    n_tr = len(train_idx)

    seed_lps = []
    for si in range(n_ensemble):
        set_seed(2000 * sub_id + 100 * fold_idx + si)
        model = FBConvNeXtTCN(
            ts_views=x_ts_tr.shape[1], tf_views=x_tf_tr.shape[1], early_views=x_ea_tr.shape[1]
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        swa_logits = []
        for ep in range(epochs):
            model.train()
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 128):
                idx = pm[b0 : b0 + 128]
                bts, btf, bea, by = x_ts_tr[idx], x_tf_tr[idx], x_ea_tr[idx], y_tr_t[idx]
                ya, yb, lam = by, by, 1.0
                if torch.rand(1).item() < 0.75:
                    lam = float(np.random.beta(0.4, 0.4))
                    lam = max(lam, 1.0 - lam)
                    p2 = torch.randperm(len(by), device=device)
                    bts = lam * bts + (1.0 - lam) * bts[p2]
                    btf = lam * btf + (1.0 - lam) * btf[p2]
                    bea = lam * bea + (1.0 - lam) * bea[p2]
                    yb = by[p2]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out, auxs = model(bts, btf, bea)
                    loss = lam * F.cross_entropy(out, ya, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(out, yb, label_smoothing=0.05)
                    for ax in auxs:
                        loss = loss + 0.25 * (
                            lam * F.cross_entropy(ax, ya, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(ax, yb, label_smoothing=0.05)
                        )
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            if ep >= epochs - 5:
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lgs = [
                        model(x_ts_te[b0 : b0 + 256], x_tf_te[b0 : b0 + 256], x_ea_te[b0 : b0 + 256])[0].float().cpu()
                        for b0 in range(0, len(x_ts_te), 256)
                    ]
                swa_logits.append(torch.cat(lgs, 0).numpy())

        seed_lps.append(log_softmax(np.mean(swa_logits, axis=0), axis=-1))

    return log_softmax(np.mean(seed_lps, axis=0), axis=-1)


def fuse_heterogeneous_streams(pyr_dual_ens: np.ndarray, lp_cnx: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Label-free confidence-gated log-posterior fusion between Pyramid-DualRef-AssembleNet++ and FB-ConvNeXt-TCN."""
    lp_dual = log_softmax(pyr_dual_ens * 1.4, axis=-1)
    if lp_cnx is None:
        return lp_dual, 0.0
    top1_p = float(np.exp(lp_cnx).max(axis=-1).mean())
    cnx_gate = max(0.0, min(1.0, (top1_p - 0.180) / 0.045))
    return log_softmax(lp_dual + 0.65 * cnx_gate * lp_cnx, axis=-1), cnx_gate


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved Dual-Reference & Multi-Paradigm Handwriting Imagery BCI Decoder")
    parser.add_argument("--data-dir", type=str, default="./mat", help="Directory containing 1.mat..5.mat or sub1.npz..sub5.npz")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--split-mode", type=str, choices=["notebook", "notebook_1d", "skf10", "cross_session"], default="notebook")
    parser.add_argument("--fold-idx", type=int, default=0)
    parser.add_argument("--window-mode", type=str, choices=["full", "sustained_only"], default="full")
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--include-convnext", action="store_true", default=True)
    parser.add_argument("--dualref-only", action="store_true", help="Run only DualRef-AssembleNet++ (CAR + CSD) without FB-ConvNeXt-TCN")
    parser.add_argument("--out-json", type=str, default="improved_bci_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    results = []

    for sid in args.subjects:
        t0 = time.time()
        cand_mat = data_dir / f"{sid}.mat"
        cand_npz = data_dir / f"sub{sid}.npz"
        src_path = cand_mat if cand_mat.exists() else cand_npz
        raw_data, labels, sessions = load_subject_mat(src_path)
        train_idx, test_idx = get_split_indices(labels, sessions, args.split_mode, args.fold_idx)
        y_true = labels[test_idx]

        car_ens, csd_ens, pyr_dual_ens, w_csd_rel = train_dualref_stream(
            raw_data,
            labels,
            sessions,
            train_idx,
            test_idx,
            device,
            sub_id=sid,
            fold_idx=args.fold_idx,
            window_mode=args.window_mode,
            n_ensemble=args.n_ensemble,
        )
        lp_cnx = None
        if args.include_convnext and not args.dualref_only:
            lp_cnx = train_fb_convnext_stream(
                raw_data,
                labels,
                sessions,
                train_idx,
                test_idx,
                device,
                sub_id=sid,
                fold_idx=args.fold_idx,
                window_mode=args.window_mode,
                n_ensemble=args.n_ensemble,
            )

        lp_final, gate = fuse_heterogeneous_streams(pyr_dual_ens, lp_cnx)
        preds = lp_final.argmax(axis=-1)
        acc_car = float((car_ens.argmax(1) == y_true).mean())
        acc_csd = float((csd_ens.argmax(1) == y_true).mean())
        acc_dual = float((pyr_dual_ens.argmax(1) == y_true).mean())
        acc_final = float((preds == y_true).mean())
        top3 = float(np.any(np.argsort(lp_final, axis=-1)[:, -3:] == y_true[:, None], axis=-1).mean())
        top5 = float(np.any(np.argsort(lp_final, axis=-1)[:, -5:] == y_true[:, None], axis=-1).mean())
        macro_f1 = float(f1_score(y_true, preds, average="macro"))

        row = {
            "sub_id": sid,
            "split_mode": args.split_mode,
            "fold_idx": args.fold_idx,
            "window_mode": args.window_mode,
            "car_pyramid_acc": acc_car,
            "csd_plus_acc": acc_csd,
            "w_csd_rel": round(w_csd_rel, 3),
            "pyramid_dualref_acc": acc_dual,
            "cnx_gate": round(gate, 3),
            "final_acc": acc_final,
            "top3_acc": top3,
            "top5_acc": top5,
            "macro_f1": macro_f1,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        results.append(row)
        print(
            f"Subject {sid}: CAR-Pyr={acc_car*100:.2f}% | CSD++={acc_csd*100:.2f}% (w={w_csd_rel:.2f}) | "
            f"PyrDualRef={acc_dual*100:.2f}% | Final={acc_final*100:.2f}% (gate={gate:.2f}, Top3={top3*100:.1f}%, Top5={top5*100:.1f}%) "
            f"[{row['elapsed_sec']}s]",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
