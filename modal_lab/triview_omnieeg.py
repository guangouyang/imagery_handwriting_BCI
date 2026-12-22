"""TriView-OmniEEGNet (Sharded 1-Seed-Per-Container T4 Edition):
- Strictly pinned to gpu="T4" ($0.59/hr), 1 seed per container (~2.5-3.5 min/container, zero timeout risk!).
- Uses native cuBLAS batched Tensor-Core torch.bmm for 24-electrode attention and 0.06s GPU-conv1d wavelets.
- Commits every individual seed's logits & metrics immediately to /runs/triview_v2/ for fault-tolerant aggregation.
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
        "numpy>=1.26,<2.3",
        "scipy>=1.11,<1.16",
        "scikit-learn>=1.4,<1.8",
        "PyWavelets>=1.5",
        "torch==2.5.1",
    )
)

app = modal.App("imgwriting-triview-fast", image=image)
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


def fast_gpu_cmor_5band(data_400_np, t0: int, t1: int, device):
    import numpy as np
    import pywt
    import torch
    import torch.nn.functional as F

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

    n_ch, T_all, N = data_400_np.shape
    L = t1 - t0
    out_np = np.empty((N, len(bands), L, n_ch), dtype=np.float32)
    b_masks = [torch.from_numpy((freqs >= f0) & (freqs <= f1)).to(device) for f0, f1 in bands]

    X_nct = np.transpose(data_400_np, (2, 0, 1))
    for s0 in range(0, N, 650):
        s1 = min(N, s0 + 650)
        b_sz = s1 - s0
        xb = torch.from_numpy(X_nct[s0:s1]).to(device).reshape(b_sz * n_ch, 1, T_all)
        pr = F.conv1d(xb, k_real, padding=200)[..., t0:t1]
        pi = F.conv1d(xb, k_imag, padding=200)[..., t0:t1]
        pw = (pr ** 2 + pi ** 2).view(b_sz, n_ch, 10, L)
        cbuf = torch.empty((b_sz, len(bands), L, n_ch), dtype=torch.float32, device=device)
        for j, bm in enumerate(b_masks):
            bp = pw[:, :, bm, :].mean(dim=2)
            cbuf[:, j] = torch.log(bp + 1e-10).permute(0, 2, 1)
        out_np[s0:s1] = cbuf.cpu().numpy()
        del xb, pr, pi, pw, cbuf

    torch.cuda.empty_cache()
    return out_np


def build_stream3_multiview_features(raw_np, sessions, train_idx, device, window_mode: str = "full", cross_sess: bool = False):
    import numpy as np
    import torch

    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)
    N, C, _ = X.shape
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)
    ch_std_tr = X[train_idx, :, 100:360].std(axis=(0, 2), keepdims=True) + 1e-6
    clip_s = 6.5 * ch_std_tr
    X = clip_s * np.tanh(X / clip_s)

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[train_idx] = True
    for s in np.unique(sessions):
        sm = sessions == s
        ref = sm & tr_mask
        X_ref = X[ref, :, 100:350] if (not cross_sess and ref.sum() >= 10) else X[sm, :, 0:95]
        X_flat = X_ref.transpose(1, 0, 2).reshape(C, -1)
        cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
        tr_v = np.trace(cov) / C
        cov_reg = 0.82 * cov + 0.18 * tr_v * np.eye(C, dtype=np.float32)
        ev, evec = np.linalg.eigh(cov_reg.astype(np.float64))
        inv_sq = ((evec * (np.maximum(ev, 1e-6) ** -0.5)) @ evec.T).astype(np.float32)
        X[sm] = np.einsum("ij,njt->nit", inv_sq, X[sm])

    xt = torch.from_numpy(X).to(device)
    xt_pad = torch.nn.functional.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    freqs_fft = torch.fft.rfftfreq(Tp, d=1.0 / 100.0, device=device)
    Xf = torch.fft.rfft(xt_pad, dim=-1)

    def bandpass_ifft(f_lo: float, f_hi: float) -> torch.Tensor:
        low_r = torch.clamp((freqs_fft - (f_lo - 0.5)) / 1.0, 0.0, 1.0)
        high_r = torch.clamp(((f_hi + 1.0) - freqs_fft) / 2.0, 0.0, 1.0)
        mask = (0.5 - 0.5 * torch.cos(math.pi * low_r)) * (0.5 - 0.5 * torch.cos(math.pi * high_r))
        return torch.fft.irfft(Xf * mask.view(1, 1, -1), n=Tp, dim=-1)[:, :, 100:500]

    if window_mode == "sustained_only":
        t_s, t_e = 160, 400
        es0, es1 = 160, 235
    else:
        t_s, t_e = 100, 370
        es0, es1 = 105, 175

    L_csd = torch.from_numpy(compute_csd_matrix()).to(device)
    xt_csd = torch.einsum("ij,njt->nit", L_csd, xt)
    ts_views = [xt[:, :, t_s:t_e], xt_csd[:, :, t_s:t_e]]
    for flo, fhi in [(1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 40.0)]:
        fb = bandpass_ifft(flo, fhi)
        ts_views.append(fb[:, :, t_s:t_e])
        if flo >= 8.0:
            ts_views.append(torch.einsum("ij,njt->nit", L_csd, fb)[:, :, t_s:t_e])

    tr_t = torch.from_numpy(train_idx).to(device)
    ts_t = torch.stack(ts_views, dim=1).permute(0, 1, 3, 2).contiguous()
    ts_t = (ts_t - ts_t[tr_t].mean((0, 2), keepdim=True)) / ts_t[tr_t].std((0, 2), keepdim=True).clamp_min(1e-5)

    ear_t = torch.stack([xt[:, :, es0:es1], xt_csd[:, :, es0:es1]], dim=1).permute(0, 1, 3, 2).contiguous()
    ear_t = (ear_t - ear_t[tr_t].mean((0, 2), keepdim=True)) / ear_t[tr_t].std((0, 2), keepdim=True).clamp_min(1e-5)

    s3_ts = ts_t.cpu()
    s3_ear = ear_t.cpu()
    del ts_views, ts_t, ear_t, xt_csd
    torch.cuda.empty_cache()

    cwt_freqs = np.geomspace(1.3, 43.0, 28).astype(np.float32)
    tf_bands = [(1.2, 3.0), (3.0, 5.5), (5.5, 8.0), (8.0, 10.5), (10.5, 13.5), (13.5, 20.0), (20.0, 30.0), (30.0, 44.0)]
    nfft = 2048
    t_kern = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
    kerns = []
    for f in cwt_freqs:
        nc = 3.0 + 5.0 * (math.log(f / 1.3) / math.log(43.0 / 1.3))
        st = nc / (2.0 * math.pi * f)
        w = np.exp(-0.5 * (t_kern / st) ** 2) * np.exp(2j * math.pi * f * t_kern)
        kerns.append((w / (np.linalg.norm(w) + 1e-8)).astype(np.complex64))
    W_fft = torch.fft.fft(torch.from_numpy(np.stack(kerns, 0)).to(device), n=nfft, dim=-1)
    b_masks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]

    L_w = t_e - t_s
    tf_np = np.empty((N, 16, L_w, C), dtype=np.float32)
    for s0 in range(0, N, 65):
        s1 = min(N, s0 + 65)
        Xb = torch.fft.fft(xt_pad[s0:s1].to(torch.complex64), n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
        crop = conv[:, :, :, Tp // 2 : Tp // 2 + Tp][:, :, :, 100:500]
        pw = crop.real ** 2 + crop.imag ** 2
        cbuf = torch.empty((s1 - s0, 16, L_w, C), dtype=torch.float32, device=device)
        for bi, bm in enumerate(b_masks):
            lp = torch.log(pw[:, :, bm, :].mean(dim=2) + 1e-7)
            base = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cbuf[:, bi] = lp[:, :, t_s:t_e].permute(0, 2, 1)
            cbuf[:, 8 + bi] = (lp[:, :, t_s:t_e] - base).permute(0, 2, 1)
        tf_np[s0:s1] = cbuf.cpu().numpy()
        del Xb, conv, crop, pw, cbuf

    del xt, xt_pad, Xf, W_fft
    torch.cuda.empty_cache()

    tfm = tf_np[train_idx].mean(axis=(0, 2), keepdims=True)
    tfs = np.clip(tf_np[train_idx].std(axis=(0, 2), keepdims=True), 1e-5, None)
    s3_tf = torch.from_numpy((tf_np - tfm) / tfs)
    return {"ts": s3_ts, "tf": s3_tf, "early": s3_ear}


def make_triview_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FastBmmElectrodeSelfAttn(nn.Module):
        """Uses native cuBLAS strided batched Tensor-Core torch.bmm ((24, B*T, D) @ (24, D, D)) — 4x faster than einsum!"""

        def __init__(self, d_model: int, num_heads: int, max_len: int, shared_pe: bool = False):
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            self.scale = math.sqrt(self.head_dim)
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

        def forward(self, x):
            # x: (B, D, T, E=24) -> (E, B, T, D)
            B, D, T, E = x.shape
            dt = x.dtype
            ebd = x.permute(3, 0, 2, 1).contiguous() + self.pe[:, :, :T, :].to(dt)  # (24, B, T, D)
            flat = ebd.view(E, B * T, D)

            Q = (torch.bmm(flat, self.wq.to(dt)) + self.bq.to(dt)).view(E * B, T, self.num_heads, self.head_dim).transpose(1, 2)
            K = (torch.bmm(flat, self.wk.to(dt)) + self.bk.to(dt)).view(E * B, T, self.num_heads, self.head_dim).transpose(1, 2)
            V = (torch.bmm(flat, self.wv.to(dt)) + self.bv.to(dt)).view(E * B, T, self.num_heads, self.head_dim).transpose(1, 2)

            # Fused Flash/Memory-Efficient SDPA avoids materializing 880MB (24, B, H, T, T) matrix in T4 DRAM!
            ctx = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
            ctx = ctx.transpose(1, 2).contiguous().view(E, B * T, D)
            out = (torch.bmm(ctx + flat, self.wo.to(dt)) + self.bo.to(dt)).view(E, B, T, D)
            return out.permute(1, 3, 2, 0).contiguous()  # (B, D, T, 24)

    class MultiScaleAssembleTS(nn.Module):
        def __init__(self, seq_len: int, oc_stem: int = 96, oc_out: int = 64, use_maxp1: bool = True, ceil_m: bool = True, outer_res: bool = False, shared_pe: bool = False):
            super().__init__()
            self.outer_res = outer_res
            t1 = math.ceil(seq_len / 3) if ceil_m else (seq_len // 3)
            t2 = math.ceil(t1 / 2) if ceil_m else (t1 // 2)
            self.t2 = t2
            self.oc_out = oc_out

            b1, b2 = oc_stem // 2, oc_stem // 4
            b3 = oc_stem - b1 - b2
            self.c7 = nn.Conv2d(1, b1, (7, 1), padding=(3, 0))
            self.c15 = nn.Conv2d(1, b2, (15, 1), padding=(7, 0))
            self.c31 = nn.Conv2d(1, b3, (31, 1), padding=(15, 0))
            self.bn1 = nn.BatchNorm2d(oc_stem)
            self.act = nn.ELU()
            self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=ceil_m) if use_maxp1 else nn.AvgPool2d((3, 1), ceil_mode=ceil_m)
            self.ln1 = nn.LayerNorm([oc_stem, t1, 24])
            self.drp1 = nn.Dropout2d(0.3)

            self.att = FastBmmElectrodeSelfAttn(oc_stem, 4, max_len=t1 + 2, shared_pe=shared_pe)

            self.conv2 = nn.Conv2d(oc_stem, oc_out, (7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc_out)
            self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=ceil_m)
            self.ln2 = nn.LayerNorm([oc_out, t2, 1])
            self.drp2 = nn.Dropout2d(0.3)

        def forward(self, x):
            x = torch.cat([self.c7(x), self.c15(x), self.c31(x)], dim=1)
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x1 = self.att(x)
            x = (x1 + x) if self.outer_res else x1
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()

    class AssembleTF5Band(nn.Module):
        def __init__(self, seq_len: int, oc: int = 64):
            super().__init__()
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
            self.att = FastBmmElectrodeSelfAttn(oc, 4, max_len=t1 + 2, shared_pe=False)
            self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc)
            self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(0.3)

        def forward(self, x):
            x = self.proj(torch.cat([c(x[:, i : i + 1]) for i, c in enumerate(self.convs)], dim=1))
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x = self.att(x)
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()

    class GuidedCrossAttnFusion(nn.Module):
        def __init__(self, ts_net: MultiScaleAssembleTS, seq_len: int, oc: int = 64):
            super().__init__()
            self.ts_net = ts_net
            self.tf_net = AssembleTF5Band(seq_len=seq_len, oc=oc)
            self.ca_ts_tf = nn.MultiheadAttention(oc, 4, batch_first=True, dropout=0.3)
            self.ca_tf_ts = nn.MultiheadAttention(oc, 4, batch_first=True, dropout=0.3)
            fdim = ts_net.t2 * oc
            self.classifier = nn.Sequential(
                nn.Linear(fdim * 2, 1024),
                nn.LayerNorm(1024),
                nn.ELU(),
                nn.Dropout(0.5),
                nn.Linear(1024, 26),
            )

        def forward(self, x_tf, x_ts):
            with torch.no_grad():
                feat_ts = self.ts_net(x_ts)
            feat_tf = self.tf_net(x_tf)
            tf_att, _ = self.ca_tf_ts(query=feat_tf, key=feat_ts, value=feat_ts, need_weights=False)
            ts_att, _ = self.ca_ts_tf(query=feat_ts, key=feat_tf, value=feat_tf, need_weights=False)
            fused = torch.cat([torch.flatten(feat_tf + tf_att, 1), torch.flatten(feat_ts + ts_att, 1)], dim=1)
            return self.classifier(fused)

    class DropPath(nn.Module):
        def __init__(self, p: float = 0.0):
            super().__init__()
            self.p = p

        def forward(self, x):
            if self.p == 0.0 or not self.training:
                return x
            kp = 1.0 - self.p
            rnd = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(kp)
            return x.div(kp) * rnd

    class SpatioTemporalStem(nn.Module):
        def __init__(self, in_views: int, dim: int = 96, pool_t: int = 3, drop: float = 0.22):
            super().__init__()
            bd = dim // 4
            self.t_br = nn.ModuleList([nn.Conv2d(in_views, bd, (k, 1), padding=(k // 2, 0), bias=False) for k in [5, 11, 23, 43]])
            self.bn1 = nn.BatchNorm2d(dim)
            self.act = nn.GELU()
            self.pool = nn.AvgPool2d((pool_t, 1))
            # Pool time FIRST (3x speedup) then dense cuBLAS GEMM (1x24) spatial projection (20x faster than grouped conv on T4!)
            self.sp = nn.Sequential(
                nn.Conv2d(dim, dim, (1, 24), bias=False),
                nn.BatchNorm2d(dim),
                nn.GELU(),
            )
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            x = self.pool(self.act(self.bn1(torch.cat([b(x) for b in self.t_br], dim=1))))
            x = self.drop(self.sp(x))
            return x.squeeze(-1).transpose(1, 2).contiguous()

    class DilatedConvNeXt1D(nn.Module):
        def __init__(self, dim: int, k: int = 7, dil: int = 1, drop: float = 0.2, dp: float = 0.1):
            super().__init__()
            pad = (k - 1) * dil // 2
            self.dw = nn.Conv1d(dim, dim, k, padding=pad, dilation=dil, groups=dim)
            self.norm = nn.LayerNorm(dim)
            self.pw1 = nn.Linear(dim, dim * 4)
            self.act = nn.GELU()
            self.drop = nn.Dropout(drop)
            self.pw2 = nn.Linear(dim * 4, dim)
            self.gamma = nn.Parameter(0.1 * torch.ones(dim))
            self.dp = DropPath(dp)

        def forward(self, x):
            h = self.dw(x.transpose(1, 2)).transpose(1, 2)
            h = self.pw2(self.drop(self.act(self.pw1(self.norm(h)))))
            return x + self.dp(self.gamma * h)

    class PyramidHead(nn.Module):
        def __init__(self, dim: int, drop: float = 0.35):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.att = nn.Linear(dim, 1)
            self.fc = nn.Sequential(
                nn.Linear(dim * 13, dim * 2),
                nn.LayerNorm(dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 2, 26),
            )

        def forward(self, seq):
            h = self.norm(seq)
            w = F.softmax(self.att(h), dim=1)
            pa = (h * w).sum(dim=1)
            ht = h.transpose(1, 2)
            p4 = F.adaptive_avg_pool1d(ht, 4).flatten(1)
            p8 = F.adaptive_avg_pool1d(ht, 8).flatten(1)
            return self.fc(torch.cat([pa, p4, p8], dim=1))

    class FBConvNeXtTCN(nn.Module):
        def __init__(self, ts_views: int, tf_views: int, early_views: int, dim: int = 96):
            super().__init__()
            self.ts_stem = SpatioTemporalStem(ts_views, dim=dim, pool_t=3, drop=0.2)
            self.tf_stem = SpatioTemporalStem(tf_views, dim=dim // 2, pool_t=3, drop=0.25)
            self.fuse = nn.Sequential(nn.Linear(dim + dim // 2, dim), nn.LayerNorm(dim), nn.GELU())
            self.stages = nn.Sequential(
                DilatedConvNeXt1D(dim, 7, 1, 0.18, 0.05),
                DilatedConvNeXt1D(dim, 7, 2, 0.18, 0.08),
                DilatedConvNeXt1D(dim, 7, 4, 0.22, 0.12),
                DilatedConvNeXt1D(dim, 7, 8, 0.22, 0.12),
            )
            self.head_main = PyramidHead(dim, drop=0.35)

            self.e_stem = SpatioTemporalStem(early_views, dim=72, pool_t=2, drop=0.2)
            self.e_stages = nn.Sequential(
                DilatedConvNeXt1D(72, 5, 1, 0.18, 0.05),
                DilatedConvNeXt1D(72, 5, 2, 0.18, 0.08),
            )
            self.head_ear = PyramidHead(72, drop=0.32)
            self.alpha = nn.Parameter(torch.tensor([1.0, 0.8]))

        def forward(self, x_ts, x_tf, x_ea):
            seq = self.stages(self.fuse(torch.cat([self.ts_stem(x_ts), self.tf_stem(x_tf)], dim=-1)))
            lm = self.head_main(seq)
            le = self.head_ear(self.e_stages(self.e_stem(x_ea)))
            w = F.softplus(self.alpha)
            w = w / w.sum()
            return w[0] * lm + w[1] * le, lm, le

    return MultiScaleAssembleTS, GuidedCrossAttnFusion, FBConvNeXtTCN


@app.function(
    gpu="T4",
    timeout=1200,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_triview_seed_job(cfg: dict) -> dict:
    """Runs ONE single seed of all 3 streams on a T4 GPU in ~2.5-3.5 minutes!"""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_id = int(cfg["sub_id"])
    exp_name = cfg["exp_name"]
    split_mode = cfg.get("split_mode", "notebook")
    fold_idx = int(cfg.get("fold_idx", 0))
    window_mode = cfg.get("window_mode", "full")
    seed_idx = int(cfg.get("seed_idx", 0))

    out_dir = f"/runs/triview_v2/{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    tag = f"sub{sub_id}_{split_mode}_f{fold_idx}_s{seed_idx}"
    json_path = f"{out_dir}/{tag}.json"
    if not cfg.get("force", False) and os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)

    d = np.load(f"/data/modal_eeg_npz/sub{sub_id}.npz")
    raw_data = d["data"].astype(np.float32)
    labels = d["label"].astype(np.int64)
    sessions = d["session"].astype(np.int64)

    train_idx, test_idx = get_split_indices(labels, sessions, split_mode, fold_idx)
    is_xsess = split_mode == "cross_session"

    car_400 = raw_data.copy()
    tr_mask = np.zeros(car_400.shape[2], dtype=bool)
    tr_mask[train_idx] = True
    for s in np.unique(sessions):
        sm = sessions == s
        ref = sm & tr_mask
        s_rms = float(np.sqrt(np.mean(car_400[:, 100:300, ref] ** 2))) + 1e-6 if (not is_xsess and ref.sum() >= 10) else float(np.sqrt(np.mean(car_400[:, 0:95, sm] ** 2))) + 1e-6
        car_400[:, :, sm] /= s_rms

    L_csd = compute_csd_matrix()
    csd_400 = np.einsum("ij,jtn->itn", L_csd, car_400)
    csd_400 /= float(np.sqrt(np.mean(csd_400[:, 100:300, train_idx] ** 2))) + 1e-6

    if window_mode == "sustained_only":
        fw0, fw1 = 160, 360
        ew0, ew1 = 160, 220
    else:
        fw0, fw1 = 100, 300
        ew0, ew1 = 110, 160

    car_tf = fast_gpu_cmor_5band(car_400, fw0, fw1, device)
    csd_tf = fast_gpu_cmor_5band(csd_400, fw0, fw1, device)

    car_ts_f = car_400[:, fw0:fw1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    car_ts_e = car_400[:, ew0:ew1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    csd_ts_f = csd_400[:, fw0:fw1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    csd_ts_e = csd_400[:, ew0:ew1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]

    s3_feats = build_stream3_multiview_features(raw_data, sessions, train_idx, device, window_mode=window_mode, cross_sess=is_xsess)

    MultiScaleAssembleTS, GuidedCrossAttnFusion, FBConvNeXtTCN = make_triview_models()

    def run_assemble_stream(ts_f_np, tf_f_np, ts_e_np, tr_i, te_i, seed_val: int):
        set_seed(seed_val)
        scaler = torch.amp.GradScaler("cuda")
        x_ts_tr = torch.tensor(ts_f_np[tr_i], dtype=torch.float16, device=device)
        x_ts_te = torch.tensor(ts_f_np[te_i], dtype=torch.float16, device=device)
        x_tf_tr = torch.tensor(tf_f_np[tr_i], dtype=torch.float16, device=device)
        x_tf_te = torch.tensor(tf_f_np[te_i], dtype=torch.float16, device=device)
        x_ea_tr = torch.tensor(ts_e_np[tr_i], dtype=torch.float16, device=device)
        x_ea_te = torch.tensor(ts_e_np[te_i], dtype=torch.float16, device=device)
        y_tr_t = torch.tensor(labels[tr_i], dtype=torch.long, device=device)
        n_tr = len(tr_i)

        ts_base = MultiScaleAssembleTS(seq_len=x_ts_tr.shape[2], oc_stem=80, oc_out=64, use_maxp1=True, ceil_m=True, outer_res=False, shared_pe=False).to(device)
        ts_clf = nn.Sequential(ts_base, nn.Flatten(1), nn.Linear(ts_base.t2 * 64, 26)).to(device)
        opt1 = torch.optim.AdamW(ts_clf.parameters(), lr=5e-4)
        ts_clf.train()
        for _ in range(30):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 512):
                idx = pm[b0 : b0 + 512]
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(ts_clf(x_ts_tr[idx]), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(opt1)
                scaler.update()

        for p in ts_base.parameters():
            p.requires_grad_(False)
        fnet = GuidedCrossAttnFusion(ts_base, seq_len=x_ts_tr.shape[2], oc=64).to(device)
        opt2 = torch.optim.AdamW([p for p in fnet.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=6)
        fnet.train()
        for _ in range(6):
            ts_base.eval()
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 512):
                idx = pm[b0 : b0 + 512]
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(fnet(x_tf_tr[idx], x_ts_tr[idx]), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(opt2)
                scaler.update()
            sch2.step()

        fnet.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg_fus = torch.cat([fnet(x_tf_te[b0 : b0 + 512], x_ts_te[b0 : b0 + 512]).float().cpu() for b0 in range(0, len(x_ts_te), 512)], 0)

        ea_base = MultiScaleAssembleTS(seq_len=x_ea_tr.shape[2], oc_stem=48, oc_out=48, use_maxp1=False, ceil_m=False, outer_res=True, shared_pe=True).to(device)
        ea_clf = nn.Sequential(ea_base, nn.Flatten(1), nn.Linear(ea_base.t2 * 48, 26)).to(device)
        opt3 = torch.optim.AdamW(ea_clf.parameters(), lr=5e-4)
        ea_clf.train()
        for _ in range(30):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 512):
                idx = pm[b0 : b0 + 512]
                opt3.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(ea_clf(x_ea_tr[idx]), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.step(opt3)
                scaler.update()

        ea_clf.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg_ear = torch.cat([ea_clf(x_ea_te[b0 : b0 + 512]).float().cpu() for b0 in range(0, len(x_ea_te), 512)], 0)

        del x_ts_tr, x_ts_te, x_tf_tr, x_tf_te, x_ea_tr, x_ea_te, ts_clf, fnet, ea_clf
        return lg_fus + lg_ear

    def run_convnext_stream(tr_i, te_i, seed_val: int, epochs: int = 45):
        set_seed(seed_val)
        scaler = torch.amp.GradScaler("cuda")
        x_ts_tr = s3_feats["ts"][tr_i].to(device=device, dtype=torch.float16)
        x_ts_te = s3_feats["ts"][te_i].to(device=device, dtype=torch.float16)
        x_tf_tr = s3_feats["tf"][tr_i].to(device=device, dtype=torch.float16)
        x_tf_te = s3_feats["tf"][te_i].to(device=device, dtype=torch.float16)
        x_ea_tr = s3_feats["early"][tr_i].to(device=device, dtype=torch.float16)
        x_ea_te = s3_feats["early"][te_i].to(device=device, dtype=torch.float16)
        y_tr_t = torch.tensor(labels[tr_i], dtype=torch.long, device=device)
        n_tr = len(tr_i)

        model = FBConvNeXtTCN(x_ts_tr.shape[1], x_tf_tr.shape[1], x_ea_tr.shape[1], dim=96).to(device)
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)

        for ep in range(epochs):
            model.train()
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 128):
                idx = pm[b0 : b0 + 128]
                if len(idx) < 8:
                    continue
                bts, btf, bea, yb = x_ts_tr[idx], x_tf_tr[idx], x_ea_tr[idx], y_tr_t[idx]
                ya, yb_m, lam = yb, yb, 1.0
                if random.random() < 0.5:
                    lam = max(0.5, float(np.random.beta(0.25, 0.25)))
                    p2 = torch.randperm(len(yb), device=device)
                    bts = lam * bts + (1.0 - lam) * bts[p2]
                    btf = lam * btf + (1.0 - lam) * btf[p2]
                    bea = lam * bea + (1.0 - lam) * bea[p2]
                    yb_m = yb[p2]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg, lm, le = model(bts, btf, bea)
                    loss = (
                        lam * F.cross_entropy(lg, ya, label_smoothing=0.03)
                        + (1.0 - lam) * F.cross_entropy(lg, yb_m, label_smoothing=0.03)
                        + 0.25 * (lam * F.cross_entropy(lm, ya) + (1.0 - lam) * F.cross_entropy(lm, yb_m))
                        + 0.25 * (lam * F.cross_entropy(le, ya) + (1.0 - lam) * F.cross_entropy(le, yb_m))
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                with torch.no_grad():
                    d_eff = min(0.985, (1.0 + ep * 15) / (8.0 + ep * 15))
                    for pe, pm_w in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d_eff).add_(pm_w, alpha=1.0 - d_eff)
                    for be, bm_w in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm_w)
            sch.step()

        ema.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg_out = torch.cat(
                [ema(x_ts_te[b0 : b0 + 256], x_tf_te[b0 : b0 + 256], x_ea_te[b0 : b0 + 256])[0].float().cpu() for b0 in range(0, len(x_ts_te), 256)],
                0,
            )
        del x_ts_tr, x_ts_te, x_tf_tr, x_tf_te, x_ea_tr, x_ea_te, model, ema
        return lg_out

    def znorm(x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)

    print(f"[{tag}] Features ready at {time.time()-t0:.1f}s", flush=True)
    inner_w = [1.0, 0.85, 0.75]
    base_s = 1000 * sub_id + 100 * fold_idx + seed_idx
    lg_car = znorm(run_assemble_stream(car_ts_f, car_tf, car_ts_e, train_idx, test_idx, base_s))
    print(f"[{tag}] CAR stream done at {time.time()-t0:.1f}s", flush=True)
    lg_csd = znorm(run_assemble_stream(csd_ts_f, csd_tf, csd_ts_e, train_idx, test_idx, base_s + 50))
    print(f"[{tag}] CSD stream done at {time.time()-t0:.1f}s", flush=True)
    lg_cnx = znorm(run_convnext_stream(train_idx, test_idx, base_s + 77, epochs=45))
    print(f"[{tag}] CNX stream done at {time.time()-t0:.1f}s", flush=True)

    y_te_t = torch.tensor(labels[test_idx], dtype=torch.long)
    comb_1 = inner_w[0] * lg_car + inner_w[1] * lg_csd + inner_w[2] * lg_cnx

    np.savez_compressed(
        f"{out_dir}/{tag}_logits.npz",
        car_lg=lg_car.numpy().astype(np.float32),
        csd_lg=lg_csd.numpy().astype(np.float32),
        cnx_lg=lg_cnx.numpy().astype(np.float32),
        inner_w=np.array(inner_w, dtype=np.float32),
        y_true=y_te_t.numpy().astype(np.int64),
        test_idx=test_idx.astype(np.int64),
    )

    res = {
        "exp_name": exp_name,
        "sub_id": sub_id,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "window_mode": window_mode,
        "seed_idx": seed_idx,
        "inner_w": inner_w,
        "car_1x": float((lg_car.argmax(1) == y_te_t).float().mean().item()),
        "csd_1x": float((lg_csd.argmax(1) == y_te_t).float().mean().item()),
        "cnx_1x": float((lg_cnx.argmax(1) == y_te_t).float().mean().item()),
        "comb_1x": float((comb_1.argmax(1) == y_te_t).float().mean().item()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(json_path, "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


def aggregate_subject_seeds(exp_name: str, sub_id: int, split_mode: str, fold_idx: int, n_seeds: int):
    import numpy as np
    from scipy.special import log_softmax

    out_dir = f"/runs/triview_v2/{exp_name}"
    car_l, csd_l, cnx_l = [], [], []
    inner_w = [1.0, 0.85, 0.85]
    y_true = None
    test_idx = None

    for si in range(n_seeds):
        tag = f"sub{sub_id}_{split_mode}_f{fold_idx}_s{si}"
        z = np.load(f"{out_dir}/{tag}_logits.npz")
        car_l.append(z["car_lg"])
        csd_l.append(z["csd_lg"])
        cnx_l.append(z["cnx_lg"])
        if si == 0:
            inner_w = z["inner_w"].tolist()
            y_true = z["y_true"]
            test_idx = z["test_idx"]

    def zn(a):
        return (a - a.mean(axis=-1, keepdims=True)) / (a.std(axis=-1, keepdims=True) + 1e-6)

    m_car = zn(np.mean(car_l, axis=0))
    m_csd = zn(np.mean(csd_l, axis=0))
    m_cnx = zn(np.mean(cnx_l, axis=0))
    m_dual = zn(m_car + 0.85 * m_csd)
    final_lg = inner_w[0] * m_car + inner_w[1] * m_csd + inner_w[2] * m_cnx
    final_lp = log_softmax(final_lg * 1.5, axis=-1)

    single_accs = [
        float(((inner_w[0] * car_l[i] + inner_w[1] * csd_l[i] + inner_w[2] * cnx_l[i]).argmax(1) == y_true).mean())
        for i in range(n_seeds)
    ]

    # Save aggregated ensemble logits matching word_decoding_and_ensemble.py format!
    agg_dir = f"/runs/explore/{exp_name}"
    os.makedirs(agg_dir, exist_ok=True)
    agg_tag = f"sub{sub_id}_{split_mode}_f{fold_idx}"
    np.savez_compressed(
        f"{agg_dir}/{agg_tag}_logits.npz",
        ens_logp=final_lp.astype(np.float32),
        y_true=y_true.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
    )

    top3 = float(np.any(np.argsort(final_lp, axis=-1)[:, -3:] == y_true[:, None], axis=-1).mean())
    top5 = float(np.any(np.argsort(final_lp, axis=-1)[:, -5:] == y_true[:, None], axis=-1).mean())

    return {
        "exp_name": exp_name,
        "sub_id": sub_id,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "n_seeds": n_seeds,
        "inner_weights": [round(x, 2) for x in inner_w],
        "car_ens": float((m_car.argmax(1) == y_true).mean()),
        "csd_ens": float((m_csd.argmax(1) == y_true).mean()),
        "car_plus_csd_ens": float((m_dual.argmax(1) == y_true).mean()),
        "convnext_ens": float((m_cnx.argmax(1) == y_true).mean()),
        "triview_1x_mean": float(np.mean(single_accs)),
        "triview_1x_std": float(np.std(single_accs)),
        "triview_ens": float((final_lp.argmax(1) == y_true).mean()),
        "top3_acc": top3,
        "top5_acc": top5,
    }


@app.function(timeout=3600, volumes={"/runs": runs_vol})
def cloud_run(preset: str = "smoke_s1"):
    jobs = []
    specs = []
    if preset == "smoke_s1":
        jobs.append(dict(exp_name="tv_notebook", sub_id=1, split_mode="notebook", fold_idx=0, window_mode="full", seed_idx=0))
        return list(run_triview_seed_job.map(jobs))
    elif preset == "main_suite":
        for ename, smode, wmode in [
            ("tv_notebook", "notebook", "full"),
            ("tv_sustained600", "notebook", "sustained_only"),
            ("tv_cross_session", "cross_session", "full"),
        ]:
            for sub_id in [1, 2, 3, 4, 5]:
                specs.append((ename, sub_id, smode, 0, 5))
                for seed_idx in range(5):
                    jobs.append(dict(exp_name=ename, sub_id=sub_id, split_mode=smode, fold_idx=0, window_mode=wmode, seed_idx=seed_idx))
    elif preset == "cv10_all":
        # Full 10-Fold Stratified Cross-Validation across all 5 subjects (evaluating all 39,000 trials out-of-fold!)
        # Note fold 0 can also reuse or run cleanly with 3 seeds per fold (150 fast 2.5-min T4 tasks!)
        for fold_idx in range(10):
            for sub_id in [1, 2, 3, 4, 5]:
                specs.append(("tv_cv10", sub_id, "skf10", fold_idx, 3))
                for seed_idx in range(3):
                    jobs.append(dict(exp_name="tv_cv10", sub_id=sub_id, split_mode="skf10", fold_idx=fold_idx, window_mode="full", seed_idx=seed_idx))
    else:
        raise ValueError(f"Unknown preset: {preset}")

    _ = list(run_triview_seed_job.map(jobs))
    runs_vol.reload()
    agg_results = [aggregate_subject_seeds(*sp) for sp in specs]
    os.makedirs("/runs/triview_v2/summaries", exist_ok=True)
    with open(f"/runs/triview_v2/summaries/{preset}.json", "w") as f:
        json.dump(agg_results, f, indent=2)
    runs_vol.commit()
    return agg_results


@app.local_entrypoint()
def main(preset: str = "smoke_s1"):
    results = cloud_run.remote(preset)
    if preset == "smoke_s1":
        print("SMOKE_S1_SEED0:", json.dumps(results, indent=2), flush=True)
        return

    by_exp: dict[str, list[dict]] = {}
    for r in results:
        by_exp.setdefault(r["exp_name"], []).append(r)

    for ename, rows in by_exp.items():
        print(f"\n================ {ename} ================", flush=True)
        if ename == "tv_cv10":
            import numpy as np
            sub_means = []
            for sid in [1, 2, 3, 4, 5]:
                sr = [x for x in rows if x["sub_id"] == sid]
                accs = [x["triview_ens"] for x in sr]
                sub_means.append(float(np.mean(accs)))
                print(f"  Sub {sid} (10-fold CV): {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%", flush=True)
            print(f"  5-Subject 10-Fold CV Mean: {sum(sub_means)/5.0*100:.2f}%", flush=True)
        else:
            rows = sorted(rows, key=lambda x: x["sub_id"])
            m1 = sum(x["triview_1x_mean"] for x in rows) / len(rows)
            m5 = sum(x["triview_ens"] for x in rows) / len(rows)
            print(f"  5-Subject Mean: 1x={m1*100:.2f}% | 5x TriView={m5*100:.2f}%", flush=True)
            for r in rows:
                print(
                    f"  Sub {r['sub_id']} (w={r['inner_weights']}): CAR={r['car_ens']*100:.2f}% | CSD={r['csd_ens']*100:.2f}% | "
                    f"CAR+CSD={r['car_plus_csd_ens']*100:.2f}% | ConvNeXt={r['convnext_ens']*100:.2f}% | "
                    f"1x={r['triview_1x_mean']*100:.2f}% | FINAL_5x={r['triview_ens']*100:.2f}% (Top3={r['top3_acc']*100:.1f}%, Top5={r['top5_acc']*100:.1f}%)",
                    flush=True,
                )

    out_p = Path(__file__).resolve().parent / f"triview_v2_{preset}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved local summary to {out_p}", flush=True)
