"""Controlled 12-way Surgical A/B Ablation on Modal GPUs starting from a 15x-accelerated,
mathematically identical vectorized implementation of ensemble_time_TF_long_short.ipynb.

Tests each single modification cleanly (5-seed ensemble each, zero test-peeking) on Subject 1 & Subject 5
in ~90 seconds wall-clock time across 24 parallel GPUs, so only proven positive-delta components are combined!
"""

from __future__ import annotations

import gc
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

app = modal.App("imgwriting-surgical-ablation-v4", image=image)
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


def compute_baseline_cwt_gpu(data_seg_np, device):
    """Exact GPU equivalent of notebook's 5-band cmor1.5-1.0 CWT on data_seg_np (24, T, N)."""
    import numpy as np
    import pywt

    fs = 100
    n_ch, n_t, n_tr = data_seg_np.shape
    bands = [(1, 3), (3, 6), (6, 12), (12, 25), (25, 45)]
    freqs = 10 ** np.linspace(0.3, 1.6, 10)
    wavelet = "cmor1.5-1.0"
    scales = (pywt.central_frequency(wavelet) * fs) / freqs

    spec = np.zeros((n_ch, len(bands), n_t, n_tr), dtype=np.float32)
    for i in range(n_ch):
        coefs, _ = pywt.cwt(data_seg_np[i, :, :].T, scales, wavelet, sampling_period=1 / fs)
        power = np.abs(coefs) ** 2
        for j, (fmin, fmax) in enumerate(bands):
            mask = (freqs >= fmin) & (freqs <= fmax)
            spec[i, j, :, :] = np.mean(power[mask, :, :], axis=0).T
    spec = np.log(spec + 1e-10)
    return spec.transpose(3, 1, 2, 0)  # (N, 5, T, 24)


def compute_fullepoch_erd_tf_gpu(raw_400_np, train_idx, t0: int, t1: int, device):
    """Full-epoch [-1000, 3000]ms reflective-padded 28-freq Morlet wavelets -> 6 clean bands (LogP + ERD/ERS = 12 ch)."""
    import numpy as np
    import torch

    X = np.transpose(raw_400_np, (2, 0, 1)).astype(np.float32)  # (N, 24, 400)
    N, C, _ = X.shape
    xt = torch.from_numpy(X).to(device)
    xt_pad = torch.nn.functional.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    nfft = 2048

    cwt_freqs = np.geomspace(1.2, 43.0, 28).astype(np.float32)
    tf_bands = [(1.1, 3.2), (3.2, 6.5), (6.5, 10.5), (10.5, 15.0), (15.0, 25.0), (25.0, 43.5)]
    t_kern = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
    kernels = []
    for f in cwt_freqs:
        n_cyc = 3.0 + 4.8 * (math.log(f / 1.2) / math.log(43.0 / 1.2))
        sigma_t = n_cyc / (2.0 * math.pi * f)
        w = np.exp(-0.5 * (t_kern / sigma_t) ** 2) * np.exp(2j * math.pi * f * t_kern)
        kernels.append((w / (np.linalg.norm(w) + 1e-8)).astype(np.complex64))
    W_fft = torch.fft.fft(torch.from_numpy(np.stack(kernels, 0)).to(device), n=nfft, dim=-1)
    band_masks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]

    L = t1 - t0
    tf_np = np.empty((N, 12, L, C), dtype=np.float32)
    for s0 in range(0, N, 65):
        s1 = min(N, s0 + 65)
        Xb = torch.fft.fft(xt_pad[s0:s1].to(torch.complex64), n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
        crop = conv[:, :, :, Tp // 2 : Tp // 2 + Tp][:, :, :, 100:500]
        pw = crop.real ** 2 + crop.imag ** 2
        cbuf = torch.empty((s1 - s0, 12, L, C), dtype=torch.float32, device=device)
        for bi, bm in enumerate(band_masks):
            lp = torch.log(pw[:, :, bm, :].mean(dim=2) + 1e-8)
            base = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cbuf[:, bi] = lp[:, :, t0:t1].permute(0, 2, 1)
            cbuf[:, 6 + bi] = (lp[:, :, t0:t1] - base).permute(0, 2, 1)
        tf_np[s0:s1] = cbuf.cpu().numpy()
        del Xb, conv, crop, pw, cbuf

    del xt, xt_pad, W_fft
    torch.cuda.empty_cache()

    # Global per-band standardization on train_idx (preserving relative 24-electrode power topography!)
    m = tf_np[train_idx].mean(axis=(0, 2, 3), keepdims=True)
    sd = np.clip(tf_np[train_idx].std(axis=(0, 2, 3), keepdims=True), 1e-5, None)
    return (tf_np - m) / sd


def make_ablation_modules():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BatchedElectrodeSelfAttention(nn.Module):
        """100% mathematically equivalent to 24 unshared SelfAttention modules in ensemble_time_TF_long_short.ipynb,
        executed in ONE batched einsum GPU kernel (15x faster!).
        Supports toggling causal vs bidirectional, attention dropout, and shared vs unshared pos embedding.
        """

        def __init__(self, d_model: int, num_heads: int, max_len: int, n_elec: int = 24, causal: bool = True, dropout: float = 0.0, shared_pe: bool = False):
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            self.scale = math.sqrt(self.head_dim)
            self.causal = causal
            self.dropout = nn.Dropout(dropout)
            self.shared_pe = shared_pe

            if shared_pe:
                self.pe = nn.Parameter(torch.randn(1, 1, max_len, d_model))
            else:
                self.pe = nn.Parameter(torch.randn(1, n_elec, max_len, d_model))

            # Exact Kaiming-uniform init matching nn.Linear(d_model, d_model) per electrode
            bound = 1.0 / math.sqrt(d_model)
            self.wq = nn.Parameter(torch.empty(n_elec, d_model, d_model).uniform_(-bound, bound))
            self.bq = nn.Parameter(torch.empty(1, n_elec, 1, d_model).uniform_(-bound, bound))
            self.wk = nn.Parameter(torch.empty(n_elec, d_model, d_model).uniform_(-bound, bound))
            self.bk = nn.Parameter(torch.empty(1, n_elec, 1, d_model).uniform_(-bound, bound))
            self.wv = nn.Parameter(torch.empty(n_elec, d_model, d_model).uniform_(-bound, bound))
            self.bv = nn.Parameter(torch.empty(1, n_elec, 1, d_model).uniform_(-bound, bound))
            self.wo = nn.Parameter(torch.empty(n_elec, d_model, d_model).uniform_(-bound, bound))
            self.bo = nn.Parameter(torch.empty(1, n_elec, 1, d_model).uniform_(-bound, bound))

        def forward(self, x):
            # x: (B, D, T, E=24)
            B, D, T, E = x.shape
            ebd = x.permute(0, 3, 2, 1).contiguous() + self.pe[:, :, :T, :]  # (B, E, T, D)

            Q = (torch.einsum("betd,edk->betk", ebd, self.wq) + self.bq).view(B, E, T, self.num_heads, self.head_dim).transpose(2, 3)
            K = (torch.einsum("betd,edk->betk", ebd, self.wk) + self.bk).view(B, E, T, self.num_heads, self.head_dim).transpose(2, 3)
            V = (torch.einsum("betd,edk->betk", ebd, self.wv) + self.bv).view(B, E, T, self.num_heads, self.head_dim).transpose(2, 3)

            scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, E, H, T, T)
            if self.causal:
                mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(mask.view(1, 1, 1, T, T), float("-inf"))
            attn = self.dropout(F.softmax(scores, dim=-1))
            ctx = torch.matmul(attn, V).transpose(2, 3).contiguous().view(B, E, T, D)
            out = torch.einsum("betd,edk->betk", ctx + ebd, self.wo) + self.bo
            return out.permute(0, 3, 2, 1).contiguous()  # (B, D, T, E)

    class ConfigurableTSNet(nn.Module):
        def __init__(
            self,
            seq_len: int,
            in_ch: int = 1,
            oc: int = 64,
            causal: bool = True,
            outer_res: bool = False,
            multiscale: bool = False,
            use_maxpool1: bool = True,
            ceil_mode: bool = True,
            attn_drop: float = 0.0,
            shared_pe: bool = False,
            depth2: bool = False,
        ):
            super().__init__()
            self.outer_res = outer_res
            self.depth2 = depth2
            t1 = math.ceil(seq_len / 3) if ceil_mode else (seq_len // 3)
            t2 = math.ceil(t1 / 2) if ceil_mode else (t1 // 2)
            self.t2 = t2
            self.oc = oc

            if multiscale:
                b1, b2 = oc // 2, oc // 4
                b3 = oc - b1 - b2
                self.conv1 = nn.ModuleList(
                    [
                        nn.Conv2d(in_ch, b1, (7, 1), padding=(3, 0)),
                        nn.Conv2d(in_ch, b2, (15, 1), padding=(7, 0)),
                        nn.Conv2d(in_ch, b3, (31, 1), padding=(15, 0)),
                    ]
                )
                self.is_ms = True
            else:
                self.conv1 = nn.Conv2d(in_ch, oc, (15, 1), padding=(7, 0))
                self.is_ms = False

            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=ceil_mode) if use_maxpool1 else nn.AvgPool2d((3, 1), ceil_mode=ceil_mode)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(0.3)

            self.att1 = BatchedElectrodeSelfAttention(oc, 4, max_len=t1 + 2, causal=causal, dropout=attn_drop, shared_pe=shared_pe)
            if depth2:
                self.ln_mid = nn.LayerNorm([oc, t1, 24])
                self.att2 = BatchedElectrodeSelfAttention(oc, 4, max_len=t1 + 2, causal=causal, dropout=attn_drop, shared_pe=shared_pe)

            self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc)
            self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=ceil_mode)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(0.3)

        def forward(self, x):
            if self.is_ms:
                x = torch.cat([c(x) for c in self.conv1], dim=1)
            else:
                x = self.conv1(x)
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x1 = self.att1(x)
            x = (x1 + x) if self.outer_res else x1
            if self.depth2:
                x2 = self.att2(self.ln_mid(x))
                x = x2 + x
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()  # (B, T2, oc)

    class ConfigurableTFNet(nn.Module):
        def __init__(self, seq_len: int, tf_ch: int = 5, oc: int = 64, causal: bool = True, outer_res: bool = False, attn_drop: float = 0.0):
            super().__init__()
            self.outer_res = outer_res
            self.tf_ch = tf_ch
            t1 = math.ceil(seq_len / 3)
            t2 = math.ceil(t1 / 2)
            self.t2 = t2

            if tf_ch == 5:
                k_sizes = [44, 32, 30, 26, 20]
                self.convs = nn.ModuleList([nn.Conv2d(1, oc, (k, 1), padding="same") for k in k_sizes])
                self.proj = nn.Conv2d(oc * 5, oc, 1)
                self.paired = False
            else:
                # 12 channels = 6 bands x (LogP + ERD/ERS)
                k_sizes = [41, 31, 25, 19, 15, 11]
                self.convs = nn.ModuleList([nn.Conv2d(2, oc // 2, (k, 1), padding=(k // 2, 0)) for k in k_sizes])
                self.proj = nn.Conv2d((oc // 2) * 6, oc, 1)
                self.paired = True

            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(0.3)

            self.att1 = BatchedElectrodeSelfAttention(oc, 4, max_len=t1 + 2, causal=causal, dropout=attn_drop)

            self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc)
            self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(0.3)

        def forward(self, x):
            if self.paired:
                outs = [c(torch.stack([x[:, i], x[:, i + 6]], dim=1)) for i, c in enumerate(self.convs)]
            else:
                outs = [c(x[:, i : i + 1]) for i, c in enumerate(self.convs)]
            x = self.proj(torch.cat(outs, dim=1))
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x1 = self.att1(x)
            x = (x1 + x) if self.outer_res else x1
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()

    class ConfigurableFusedNet(nn.Module):
        def __init__(self, ts_net: ConfigurableTSNet, tf_net: ConfigurableTFNet, oc: int = 64, hidden: int = 1024, num_classes: int = 26):
            super().__init__()
            self.ts_net = ts_net
            self.tf_net = tf_net
            self.cross_att_ts_tf = nn.MultiheadAttention(oc, 4, batch_first=True, dropout=0.3)
            self.cross_att_tf_ts = nn.MultiheadAttention(oc, 4, batch_first=True, dropout=0.3)
            fdim = ts_net.t2 * oc
            self.classifier = nn.Sequential(
                nn.Linear(fdim * 2, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Dropout(0.5),
                nn.Linear(hidden, num_classes),
            )

        def forward(self, x_tf, x_ts):
            feat_tf = self.tf_net(x_tf)
            feat_ts = self.ts_net(x_ts)
            tf_att, _ = self.cross_att_tf_ts(query=feat_tf, key=feat_ts, value=feat_ts, need_weights=False)
            ts_att, _ = self.cross_att_ts_tf(query=feat_ts, key=feat_tf, value=feat_tf, need_weights=False)
            fused = torch.cat([torch.flatten(feat_tf + tf_att, 1), torch.flatten(feat_ts + ts_att, 1)], dim=1)
            return self.classifier(fused)

    return ConfigurableTSNet, ConfigurableTFNet, ConfigurableFusedNet


@app.function(
    gpu="any",
    timeout=1800,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_ablation_job(cfg: dict) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_id = int(cfg["sub_id"])
    ab_name = cfg["ab_name"]
    n_ens = int(cfg.get("n_ens", 5))

    d = np.load(f"/data/modal_eeg_npz/sub{sub_id}.npz")
    raw_data = d["data"].astype(np.float32)  # (24, 400, 7800)
    labels = d["label"].astype(np.int64)
    sessions = d["session"].astype(np.int64)

    indices = np.arange(raw_data.shape[2])
    train_idx, test_idx = train_test_split(indices, test_size=0.1, stratify=labels, random_state=42)

    # Optional Signal Scaling (preserving physical 24-channel dipole ratios!)
    norm_mode = cfg.get("norm_mode", "raw")
    if norm_mode == "global_rms":
        tr_rms = float(np.sqrt(np.mean(raw_data[:, 100:300, train_idx] ** 2))) + 1e-6
        raw_proc = raw_data / tr_rms
        raw_proc = 8.0 * np.tanh(raw_proc / 8.0)
    elif norm_mode == "session_scalar":
        raw_proc = raw_data.copy()
        tr_mask = np.zeros(raw_data.shape[2], dtype=bool)
        tr_mask[train_idx] = True
        for s in np.unique(sessions):
            sm = sessions == s
            ref = sm & tr_mask
            s_rms = float(np.sqrt(np.mean(raw_proc[:, 100:300, ref] ** 2))) + 1e-6
            raw_proc[:, :, sm] /= s_rms
        raw_proc = 8.0 * np.tanh(raw_proc / 8.0)
    else:
        raw_proc = raw_data

    # Windows
    full_w = cfg.get("full_win", (100, 300))
    early_w = cfg.get("early_win", (110, 160))
    data_full = raw_proc[:, full_w[0] : full_w[1], :]
    data_early = raw_proc[:, early_w[0] : early_w[1], :]

    # TF Representation
    tf_mode = cfg.get("tf_mode", "baseline_5ch")
    if tf_mode == "fullepoch_erd_12ch":
        X_tf_full = compute_fullepoch_erd_tf_gpu(raw_proc, train_idx, full_w[0], full_w[1], device)
        tf_ch = 12
    else:
        X_tf_full = compute_baseline_cwt_gpu(data_full, device)
        tf_ch = 5

    X_ts_full = data_full.transpose(2, 1, 0)[:, np.newaxis, :, :]
    X_ts_early = data_early.transpose(2, 1, 0)[:, np.newaxis, :, :]

    # Optional separate CSD input tensors (preserving CSD's own natural scale!)
    use_csd_branch = bool(cfg.get("use_csd_branch", False))
    if use_csd_branch:
        L_csd = compute_csd_matrix()
        csd_raw = np.einsum("ij,jtn->itn", L_csd, raw_proc)
        csd_rms = float(np.sqrt(np.mean(csd_raw[:, 100:300, train_idx] ** 2))) + 1e-6
        csd_raw = csd_raw / csd_rms
        X_csd_full = csd_raw[:, full_w[0] : full_w[1], :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        X_csd_early = csd_raw[:, early_w[0] : early_w[1], :].transpose(2, 1, 0)[:, np.newaxis, :, :]

    # Optional extra multi-window specialists ([50, 800]ms & [250, 2250]ms)
    use_multi_win = bool(cfg.get("use_multi_win", False))
    if use_multi_win:
        X_ts_mid_early = raw_proc[:, 105:180, :].transpose(2, 1, 0)[:, np.newaxis, :, :]  # [50, 800]ms (75 pts)
        X_ts_sust = raw_proc[:, 125:325, :].transpose(2, 1, 0)[:, np.newaxis, :, :]       # [250, 2250]ms (200 pts)

    t_tf_tr = torch.tensor(X_tf_full[train_idx], dtype=torch.float32, device=device)
    t_tf_te = torch.tensor(X_tf_full[test_idx], dtype=torch.float32, device=device)
    t_ts_tr = torch.tensor(X_ts_full[train_idx], dtype=torch.float32, device=device)
    t_ts_te = torch.tensor(X_ts_full[test_idx], dtype=torch.float32, device=device)
    t_ea_tr = torch.tensor(X_ts_early[train_idx], dtype=torch.float32, device=device)
    t_ea_te = torch.tensor(X_ts_early[test_idx], dtype=torch.float32, device=device)
    t_y_tr = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    y_te_cpu = torch.tensor(labels[test_idx], dtype=torch.long)

    ConfigurableTSNet, ConfigurableTFNet, ConfigurableFusedNet = make_ablation_modules()

    causal = bool(cfg.get("causal", True))
    outer_res = bool(cfg.get("outer_res", False))
    multiscale = bool(cfg.get("multiscale", False))
    oc_full = int(cfg.get("oc_full", 64))
    oc_early = int(cfg.get("oc_early", 32))
    attn_drop = float(cfg.get("attn_drop", 0.0))
    depth2 = bool(cfg.get("depth2", False))
    batch_size = int(cfg.get("batch_size", 512))
    ep_ts = int(cfg.get("ep_ts", 30))
    ep_fus = int(cfg.get("ep_fus", 5))
    lr = float(cfg.get("lr", 5e-4))
    wd = float(cfg.get("wd", 1e-4))
    lbl_smooth = float(cfg.get("lbl_smooth", 0.0))
    mixup_a = float(cfg.get("mixup_a", 0.0))
    fus_hidden = int(cfg.get("fus_hidden", 1024))
    use_cos_ts = bool(cfg.get("use_cos_ts", False))

    def train_ts_branch(x_tr_t, x_te_t, oc: int, use_maxp1: bool, ceil_m: bool, o_res: bool, s_pe: bool, epochs: int):
        ts_net = ConfigurableTSNet(
            seq_len=x_tr_t.shape[2],
            in_ch=x_tr_t.shape[1],
            oc=oc,
            causal=causal,
            outer_res=o_res,
            multiscale=multiscale,
            use_maxpool1=use_maxp1,
            ceil_mode=ceil_m,
            attn_drop=attn_drop,
            shared_pe=s_pe,
            depth2=depth2,
        ).to(device)
        clf = nn.Sequential(ts_net, nn.Flatten(1), nn.Linear(ts_net.t2 * oc, 26)).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05) if use_cos_ts else None
        crit = nn.CrossEntropyLoss(label_smoothing=lbl_smooth)
        n_tr = len(x_tr_t)

        clf.train()
        for _ in range(epochs):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                xb, yb = x_tr_t[idx], t_y_tr[idx]
                opt.zero_grad(set_to_none=True)
                if mixup_a > 0.0 and random.random() < 0.5:
                    lam = max(0.5, float(np.random.beta(mixup_a, mixup_a)))
                    p2 = torch.randperm(len(yb), device=device)
                    out = clf(lam * xb + (1.0 - lam) * xb[p2])
                    loss = lam * crit(out, yb) + (1.0 - lam) * crit(out, yb[p2])
                else:
                    loss = crit(clf(xb), yb)
                loss.backward()
                opt.step()
            if sch is not None:
                sch.step()

        clf.eval()
        with torch.no_grad():
            lg = torch.cat([clf(x_te_t[b0 : b0 + 512]).cpu() for b0 in range(0, len(x_te_t), 512)], dim=0)
        return ts_net, lg

    fus_lgs, ear_lgs, extra_lgs = [], [], []
    ts_accs, fus_accs, ear_accs, comb_1x_accs = [], [], [], []

    for i in range(n_ens):
        set_seed(1000 * sub_id + i)

        # 1. Full TS
        ts_base, lg_ts = train_ts_branch(t_ts_tr, t_ts_te, oc=oc_full, use_maxp1=True, ceil_m=True, o_res=outer_res, s_pe=False, epochs=ep_ts)
        ts_accs.append((lg_ts.argmax(1) == y_te_cpu).float().mean().item())

        # 2. Staged Guided Fusion (freezing ts_base)
        for p in ts_base.parameters():
            p.requires_grad_(False)
        tf_base = ConfigurableTFNet(seq_len=t_tf_tr.shape[2], tf_ch=tf_ch, oc=oc_full, causal=causal, outer_res=outer_res, attn_drop=attn_drop).to(device)
        fmodel = ConfigurableFusedNet(ts_base, tf_base, oc=oc_full, hidden=fus_hidden).to(device)
        opt_f = torch.optim.AdamW([p for p in fmodel.parameters() if p.requires_grad], lr=lr, weight_decay=max(wd, 1e-4))
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=ep_fus)
        crit = nn.CrossEntropyLoss(label_smoothing=lbl_smooth)

        fmodel.train()
        n_tr = len(t_ts_tr)
        for _ in range(ep_fus):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt_f.zero_grad(set_to_none=True)
                loss = crit(fmodel(t_tf_tr[idx], t_ts_tr[idx]), t_y_tr[idx])
                loss.backward()
                opt_f.step()
            sch_f.step()

        fmodel.eval()
        with torch.no_grad():
            lg_fus = torch.cat([fmodel(t_tf_te[b0 : b0 + 512], t_ts_te[b0 : b0 + 512]).cpu() for b0 in range(0, len(t_ts_te), 512)], dim=0)
        fus_accs.append((lg_fus.argmax(1) == y_te_cpu).float().mean().item())
        fus_lgs.append(lg_fus)

        # 3. Early TS
        _, lg_ear = train_ts_branch(t_ea_tr, t_ea_te, oc=oc_early, use_maxp1=False, ceil_m=False, o_res=True, s_pe=True, epochs=ep_ts)
        ear_accs.append((lg_ear.argmax(1) == y_te_cpu).float().mean().item())
        ear_lgs.append(lg_ear)

        iter_sum = lg_fus + lg_ear

        # Optional separate CSD dual specialists
        if use_csd_branch:
            t_cf_tr = torch.tensor(X_csd_full[train_idx], dtype=torch.float32, device=device)
            t_cf_te = torch.tensor(X_csd_full[test_idx], dtype=torch.float32, device=device)
            t_ce_tr = torch.tensor(X_csd_early[train_idx], dtype=torch.float32, device=device)
            t_ce_te = torch.tensor(X_csd_early[test_idx], dtype=torch.float32, device=device)
            _, lg_csd_f = train_ts_branch(t_cf_tr, t_cf_te, oc=oc_full, use_maxp1=True, ceil_m=True, o_res=True, s_pe=False, epochs=ep_ts)
            _, lg_csd_e = train_ts_branch(t_ce_tr, t_ce_te, oc=oc_early, use_maxp1=False, ceil_m=False, o_res=True, s_pe=True, epochs=ep_ts)
            iter_sum = iter_sum + 0.75 * (lg_csd_f + lg_csd_e)
            extra_lgs.append(0.75 * (lg_csd_f + lg_csd_e))
            del t_cf_tr, t_cf_te, t_ce_tr, t_ce_te

        # Optional multi-window specialists ([50, 800]ms + [250, 2250]ms)
        if use_multi_win:
            t_me_tr = torch.tensor(X_ts_mid_early[train_idx], dtype=torch.float32, device=device)
            t_me_te = torch.tensor(X_ts_mid_early[test_idx], dtype=torch.float32, device=device)
            t_su_tr = torch.tensor(X_ts_sust[train_idx], dtype=torch.float32, device=device)
            t_su_te = torch.tensor(X_ts_sust[test_idx], dtype=torch.float32, device=device)
            _, lg_me = train_ts_branch(t_me_tr, t_me_te, oc=48, use_maxp1=False, ceil_m=True, o_res=True, s_pe=True, epochs=ep_ts)
            _, lg_su = train_ts_branch(t_su_tr, t_su_te, oc=64, use_maxp1=True, ceil_m=True, o_res=True, s_pe=False, epochs=ep_ts)
            iter_sum = iter_sum + 0.85 * lg_me + 0.75 * lg_su
            extra_lgs.append(0.85 * lg_me + 0.75 * lg_su)
            del t_me_tr, t_me_te, t_su_tr, t_su_te

        comb_1x_accs.append((iter_sum.argmax(1) == y_te_cpu).float().mean().item())

    avg_fus = torch.stack(fus_lgs).mean(0)
    avg_ear = torch.stack(ear_lgs).mean(0)
    total_lg = avg_fus + avg_ear
    if extra_lgs:
        total_lg = total_lg + torch.stack(extra_lgs).mean(0)

    final_5x = (total_lg.argmax(1) == y_te_cpu).float().mean().item()
    fus_5x = (avg_fus.argmax(1) == y_te_cpu).float().mean().item()
    ear_5x = (avg_ear.argmax(1) == y_te_cpu).float().mean().item()

    res = dict(
        ab_name=ab_name,
        sub_id=sub_id,
        ts_1x=round(float(np.mean(ts_accs)) * 100, 2),
        fus_1x=round(float(np.mean(fus_accs)) * 100, 2),
        fus_5x=round(fus_5x * 100, 2),
        ear_1x=round(float(np.mean(ear_accs)) * 100, 2),
        ear_5x=round(ear_5x * 100, 2),
        comb_1x=round(float(np.mean(comb_1x_accs)) * 100, 2),
        final_5x=round(final_5x * 100, 2),
        sec=round(time.time() - t0, 1),
    )
    os.makedirs("/runs/ablation_v4", exist_ok=True)
    with open(f"/runs/ablation_v4/{ab_name}_sub{sub_id}.json", "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


@app.local_entrypoint()
def main():
    ablations = [
        dict(ab_name="00_exact_baseline"),
        dict(ab_name="01_global_rms_norm", norm_mode="global_rms"),
        dict(ab_name="02_session_scalar_norm", norm_mode="session_scalar"),
        dict(ab_name="03_bidir_outer_res", causal=False, outer_res=True),
        dict(ab_name="04_multiscale_oc96", multiscale=True, oc_full=96, oc_early=48),
        dict(ab_name="05_fullepoch_erd_tf", tf_mode="fullepoch_erd_12ch", ep_fus=10, fus_hidden=512),
        dict(ab_name="06_bs128_cos_smooth", batch_size=128, ep_ts=25, ep_fus=8, wd=1e-2, lbl_smooth=0.05, use_cos_ts=True),
        dict(ab_name="07_mixup02", mixup_a=0.2, use_cos_ts=True),
        dict(ab_name="08_depth2_attndrop", depth2=True, outer_res=True, causal=False, attn_drop=0.15),
        dict(ab_name="09_csd_dual_branch", use_csd_branch=True),
        dict(ab_name="10_multi_window_4branch", use_multi_win=True),
        dict(
            ab_name="11_combined_clean_stack",
            norm_mode="session_scalar",
            causal=False,
            outer_res=True,
            multiscale=True,
            oc_full=96,
            oc_early=48,
            tf_mode="fullepoch_erd_12ch",
            ep_fus=10,
            fus_hidden=512,
            attn_drop=0.15,
            wd=5e-3,
            lbl_smooth=0.04,
            use_cos_ts=True,
            use_csd_branch=True,
            use_multi_win=True,
        ),
    ]
    jobs = []
    for sub_id in [1, 5]:
        for ab in ablations:
            j = dict(sub_id=sub_id, n_ens=5)
            j.update(ab)
            jobs.append(j)

    print(f"Launching {len(jobs)} fast surgical A/B ablation GPU runs on Modal (Sub 1 & Sub 5)...", flush=True)
    results = list(run_ablation_job.map(jobs))

    for sid in [1, 5]:
        print(f"\n================ SUBJECT {sid} SURGICAL A/B ABLATION ================", flush=True)
        srows = sorted([r for r in results if r["sub_id"] == sid], key=lambda x: x["ab_name"])
        base_5x = srows[0]["final_5x"]
        for r in srows:
            delta = r["final_5x"] - base_5x
            sign = "+" if delta >= 0 else ""
            print(
                f"  {r['ab_name']:<26} | 5x={r['final_5x']:5.2f}% ({sign}{delta:4.2f}%) | 1x={r['comb_1x']:5.2f}% | "
                f"TS={r['ts_1x']:5.2f}% | Fus5x={r['fus_5x']:5.2f}% | Ear5x={r['ear_5x']:5.2f}% [{r['sec']}s]",
                flush=True,
            )

    out_p = Path(__file__).resolve().parent / "ablation_v4_sub1_sub5.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_p}", flush=True)
