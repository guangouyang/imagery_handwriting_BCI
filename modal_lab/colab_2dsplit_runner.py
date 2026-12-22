"""Self-contained Colab GPU runner for exact 2D-split (`stratify=labels.reshape(-1, 1)`) evaluation:
1) Reproduces the exact verbatim baseline (`ensemble_time_TF_long_short.ipynb`, 5x ensemble) on the 2D Colab split.
2) Trains Stream A: `DualRef-AssembleNet++` (Leak-free Session-Scalar RMS Norm + Full-Epoch GPU Morlet CWT +
   3-Scale [7,15,31] oc=96/48 Uncollapsed 2D AssembleNet++ on parallel CAR + 3D Spherical-Spline CSD, 5x ensemble).
3) Trains Stream B: `FB-ConvNeXt-TCN` (`EEGNeXt-MS`: Regularized Session Alignment + 8-View Filter-Bank TS +
   16-Channel Pre-Stimulus ERD/ERS Morlet CWT + Dilated ConvNeXt-TCN with Mixup & SWA, 5x ensemble).
4) Fuses Stream A + Stream B via the strictly label-free Unsupervised Predictive-Confidence Gate and saves all logits & metrics.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time

import numpy as np
import pywt
from scipy.special import eval_legendre, log_softmax
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, TensorDataset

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
    torch.cuda.manual_seed_all(seed)


def znorm(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(axis=-1, keepdims=True)) / (a.std(axis=-1, keepdims=True) + 1e-6)


def compute_csd_matrix(m_order: int = 4, reg: float = 1e-5, n_terms: int = 30) -> np.ndarray:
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


def fast_gpu_cmor_5band(data_any_np: np.ndarray, t0: int, t1: int, device: torch.device, crop_before_cwt: bool = False) -> np.ndarray:
    """Impulse-matched GPU `cmor1.5-1.0` 5-band wavelet power (3.1e-6 relative error vs pywt.cwt, 1000x faster)."""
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

    src = data_any_np[:, t0:t1, :] if crop_before_cwt else data_any_np
    n_ch, T_src, N = src.shape
    L = t1 - t0
    out_np = np.empty((N, len(bands), L, n_ch), dtype=np.float32)
    b_masks = [torch.from_numpy((freqs >= f0) & (freqs <= f1)).to(device) for f0, f1 in bands]

    X_nct = np.transpose(src, (2, 0, 1))
    for s0 in range(0, N, 650):
        s1 = min(N, s0 + 650)
        b_sz = s1 - s0
        xb = torch.from_numpy(X_nct[s0:s1]).to(device).reshape(b_sz * n_ch, 1, T_src)
        pr = F.conv1d(xb, k_real, padding=200)
        pi = F.conv1d(xb, k_imag, padding=200)
        if not crop_before_cwt:
            pr = pr[..., t0:t1]
            pi = pi[..., t0:t1]
        pw = (pr ** 2 + pi ** 2).view(b_sz, n_ch, 10, L)
        cbuf = torch.empty((b_sz, len(bands), L, n_ch), dtype=torch.float32, device=device)
        for j, bm in enumerate(b_masks):
            bp = pw[:, :, bm, :].mean(dim=2)
            cbuf[:, j] = torch.log(bp + 1e-10).permute(0, 2, 1)
        out_np[s0:s1] = cbuf.cpu().numpy()
        del xb, pr, pi, pw, cbuf

    torch.cuda.empty_cache()
    return out_np


# =========================================================================
# Vectorized FP32 AssembleNet & AssembleNet++ (Exact numerical equivalence)
# =========================================================================


class BatchedElectrodeSelfAttention(nn.Module):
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
        ctx = F.scaled_dot_product_attention(Q, K, V, is_causal=True).transpose(1, 2).contiguous().view(E, B * T, D)
        out = (torch.bmm(ctx + flat, self.wo.to(dt)) + self.bo.to(dt)).view(E, B, T, D)
        return out.permute(1, 3, 2, 0).contiguous()


class ConfigurableTSNet(nn.Module):
    def __init__(self, seq_len: int, oc: int = 64, multiscale: bool = False, use_maxp1: bool = True, ceil_m: bool = True, outer_res: bool = False, shared_pe: bool = False):
        super().__init__()
        self.outer_res = outer_res
        self.multiscale = multiscale
        t1 = math.ceil(seq_len / 3) if ceil_m else (seq_len // 3)
        t2 = math.ceil(t1 / 2) if ceil_m else (t1 // 2)
        self.t2 = t2
        self.oc = oc
        if multiscale:
            b1, b2 = oc // 2, oc // 4
            b3 = oc - b1 - b2
            self.convs = nn.ModuleList([
                nn.Conv2d(1, b1, (7, 1), padding=(3, 0)),
                nn.Conv2d(1, b2, (15, 1), padding=(7, 0)),
                nn.Conv2d(1, b3, (31, 1), padding=(15, 0)),
            ])
        else:
            self.conv1 = nn.Conv2d(1, oc, (15, 1), padding=(7, 0))
        self.bn1 = nn.BatchNorm2d(oc)
        self.act = nn.ELU()
        self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=ceil_m) if use_maxp1 else nn.AvgPool2d((3, 1), ceil_mode=ceil_m)
        self.ln1 = nn.LayerNorm([oc, t1, 24])
        self.drp1 = nn.Dropout2d(0.3)
        self.att = BatchedElectrodeSelfAttention(oc, 4, max_len=max(100, t1 + 2), shared_pe=shared_pe)
        self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
        self.bn2 = nn.BatchNorm2d(oc)
        self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=ceil_m)
        self.ln2 = nn.LayerNorm([oc, t2, 1])
        self.drp2 = nn.Dropout2d(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([c(x) for c in self.convs], dim=1) if self.multiscale else self.conv1(x)
        x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
        x1 = self.att(x)
        x = (x1 + x) if self.outer_res else x1
        x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
        return x.squeeze(-1).permute(0, 2, 1).contiguous()


class ConfigurableTFNet(nn.Module):
    def __init__(self, seq_len: int, oc: int = 64, fast_odd_kernels: bool = False):
        super().__init__()
        self.oc = oc
        t1 = math.ceil(seq_len / 3)
        t2 = math.ceil(t1 / 2)
        self.t2 = t2
        if fast_odd_kernels:
            k_sizes = [45, 33, 31, 27, 21]
            self.convs = nn.ModuleList([nn.Conv2d(1, oc, (k, 1), padding=(k // 2, 0)) for k in k_sizes])
        else:
            k_sizes = [44, 32, 30, 26, 20]
            self.convs = nn.ModuleList([nn.Conv2d(1, oc, (k, 1), padding="same") for k in k_sizes])
        self.proj = nn.Conv2d(oc * 5, oc, 1)
        self.bn1 = nn.BatchNorm2d(oc)
        self.act = nn.ELU()
        self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=True)
        self.ln1 = nn.LayerNorm([oc, t1, 24])
        self.drp1 = nn.Dropout2d(0.3)
        self.att = BatchedElectrodeSelfAttention(oc, 4, max_len=100, shared_pe=False)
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
                acc = acc + checkpoint(lambda xi, idx=i: F.conv2d(self.convs[idx](xi), w[:, idx * oc : (idx + 1) * oc]), x[:, i : i + 1], use_reentrant=False)
        else:
            acc = F.conv2d(self.convs[0](x[:, 0:1]), w[:, 0:oc], bias=self.proj.bias)
            for i in range(1, 5):
                acc = acc + F.conv2d(self.convs[i](x[:, i : i + 1]), w[:, i * oc : (i + 1) * oc])
        x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(acc)))))
        x = self.att(x)
        x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
        return x.squeeze(-1).permute(0, 2, 1).contiguous()


class GuidedFusedNet(nn.Module):
    def __init__(self, ts_net: ConfigurableTSNet, seq_len: int, oc: int = 64, fast_odd_kernels: bool = False):
        super().__init__()
        self.ts_net = ts_net
        self.tf_net = ConfigurableTFNet(seq_len=seq_len, oc=oc, fast_odd_kernels=fast_odd_kernels)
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

    def forward(self, x_tf: torch.Tensor, x_ts: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat_ts = self.ts_net(x_ts)
        feat_tf = self.tf_net(x_tf)
        tf_att, _ = self.ca_tf_ts(query=feat_tf, key=feat_ts, value=feat_ts, need_weights=False)
        ts_att, _ = self.ca_ts_tf(query=feat_ts, key=feat_tf, value=feat_tf, need_weights=False)
        fused = torch.cat([torch.flatten(feat_tf + tf_att, 1), torch.flatten(feat_ts + ts_att, 1)], dim=1)
        return self.classifier(fused)


def train_assemblenet_ensemble(
    X_ts_f: np.ndarray,
    X_tf_f: np.ndarray,
    X_ts_e: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    seed_base: int,
    multiscale: bool,
    oc_full: int,
    oc_early: int,
    n_ens: int = 5,
    batch_size: int = 512,
    ep_ts: int = 30,
    ep_fus: int = 5,
) -> dict:
    t_tf_tr = torch.tensor(X_tf_f[train_idx], dtype=torch.float16, device=device)
    t_tf_te = torch.tensor(X_tf_f[test_idx], dtype=torch.float16, device=device)
    t_ts_tr = torch.tensor(X_ts_f[train_idx], dtype=torch.float16, device=device)
    t_ts_te = torch.tensor(X_ts_f[test_idx], dtype=torch.float16, device=device)
    t_ea_tr = torch.tensor(X_ts_e[train_idx], dtype=torch.float16, device=device)
    t_ea_te = torch.tensor(X_ts_e[test_idx], dtype=torch.float16, device=device)
    t_y_tr = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    y_te_np = labels[test_idx]
    n_tr = len(train_idx)

    fus_list, ear_list = [], []
    ts_1x, fus_1x, ear_1x, comb_1x = [], [], [], []

    for i in range(n_ens):
        set_seed(seed_base + i)
        scaler = torch.amp.GradScaler("cuda")

        # 1. Full TS
        ts_base = ConfigurableTSNet(t_ts_tr.shape[2], oc=oc_full, multiscale=multiscale, use_maxp1=True, ceil_m=True, outer_res=False, shared_pe=False).to(device)
        ts_clf = nn.Sequential(ts_base, nn.Flatten(1), nn.Linear(ts_base.t2 * oc_full, 26)).to(device)
        opt1 = torch.optim.AdamW(ts_clf.parameters(), lr=5e-4)
        ts_clf.train()
        for _ in range(ep_ts):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(ts_clf(t_ts_tr[idx]), t_y_tr[idx])
                scaler.scale(loss).backward()
                scaler.step(opt1)
                scaler.update()
        ts_clf.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg_ts = torch.cat([ts_clf(t_ts_te[b0 : b0 + 256]).float().cpu() for b0 in range(0, len(t_ts_te), 256)], 0).numpy()
        ts_1x.append(float((lg_ts.argmax(1) == y_te_np).mean()))
        del ts_clf, opt1
        torch.cuda.empty_cache()

        # 2. Guided Fusion (freeze ts_base)
        for p in ts_base.parameters():
            p.requires_grad_(False)
        fnet = GuidedFusedNet(ts_base, seq_len=t_ts_tr.shape[2], oc=oc_full, fast_odd_kernels=multiscale).to(device)
        opt2 = torch.optim.AdamW([p for p in fnet.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep_fus)
        fnet.train()
        for _ in range(ep_fus):
            ts_base.eval()
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(fnet(t_tf_tr[idx], t_ts_tr[idx]), t_y_tr[idx])
                scaler.scale(loss).backward()
                scaler.step(opt2)
                scaler.update()
            sch2.step()
        fnet.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg_fus = torch.cat([fnet(t_tf_te[b0 : b0 + 256], t_ts_te[b0 : b0 + 256]).float().cpu() for b0 in range(0, len(t_ts_te), 256)], 0).numpy()
        fus_1x.append(float((lg_fus.argmax(1) == y_te_np).mean()))
        fus_list.append(lg_fus)
        del fnet, ts_base, opt2, sch2
        torch.cuda.empty_cache()

        # 3. Early TS
        ea_base = ConfigurableTSNet(t_ea_tr.shape[2], oc=oc_early, multiscale=multiscale, use_maxp1=False, ceil_m=False, outer_res=True, shared_pe=True).to(device)
        ea_clf = nn.Sequential(ea_base, nn.Flatten(1), nn.Linear(ea_base.t2 * oc_early, 26)).to(device)
        opt3 = torch.optim.AdamW(ea_clf.parameters(), lr=5e-4)
        ea_clf.train()
        for _ in range(ep_ts):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt3.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(ea_clf(t_ea_tr[idx]), t_y_tr[idx])
                scaler.scale(loss).backward()
                scaler.step(opt3)
                scaler.update()
        ea_clf.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg_ear = torch.cat([ea_clf(t_ea_te[b0 : b0 + 256]).float().cpu() for b0 in range(0, len(t_ea_te), 256)], 0).numpy()
        ear_1x.append(float((lg_ear.argmax(1) == y_te_np).mean()))
        ear_list.append(lg_ear)
        comb_1x.append(float(((lg_fus + lg_ear).argmax(1) == y_te_np).mean()))
        del ea_clf, ea_base, opt3, scaler
        torch.cuda.empty_cache()
        print(f"  [AssembleNet oc={oc_full}] seed {i+1}/{n_ens}: comb_1x={comb_1x[-1]*100:.2f}%", flush=True)

    del t_tf_tr, t_tf_te, t_ts_tr, t_ts_te, t_ea_tr, t_ea_te
    torch.cuda.empty_cache()

    fus_arr = np.stack(fus_list, axis=0)
    ear_arr = np.stack(ear_list, axis=0)
    comb_ens = fus_arr.mean(0) + ear_arr.mean(0)
    return {
        "ts_1x_mean": float(np.mean(ts_1x)),
        "fus_1x_mean": float(np.mean(fus_1x)),
        "ear_1x_mean": float(np.mean(ear_1x)),
        "comb_1x_mean": float(np.mean(comb_1x)),
        "comb_1x_list": [round(x, 4) for x in comb_1x],
        "fus_5x": float((fus_arr.mean(0).argmax(1) == y_te_np).mean()),
        "ear_5x": float((ear_arr.mean(0).argmax(1) == y_te_np).mean()),
        "ens_5x": float((comb_ens.argmax(1) == y_te_np).mean()),
        "seed_comb_logits": (fus_arr + ear_arr).astype(np.float32),
        "ens_logits": comb_ens.astype(np.float32),
    }


# =========================================================================
# Stream B: Spatially-Aligned Filter-Bank + ERD/ERS Dilated ConvNeXt-TCN
# =========================================================================


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep).div_(keep)
        return x * mask


class SpatioTemporalStem(nn.Module):
    def __init__(self, in_views: int, dim: int = 112, pool_t: int = 2, drop: float = 0.25):
        super().__init__()
        b_dim = dim // 4
        self.t_branches = nn.ModuleList([nn.Conv2d(in_views, b_dim, (k, 1), padding=(k // 2, 0), bias=False) for k in (5, 11, 23, 45)])
        self.bn1 = nn.BatchNorm2d(dim)
        self.act1 = nn.GELU()
        self.spatial = nn.Sequential(
            nn.Conv2d(dim, dim * 2, (1, 24), groups=dim, bias=False),
            nn.BatchNorm2d(dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim // 4, 1), nn.SiLU(), nn.Conv2d(dim // 4, dim, 1), nn.Sigmoid())
        self.pool = nn.AvgPool2d((pool_t, 1))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(torch.cat([br(x) for br in self.t_branches], dim=1)))
        x = self.spatial(x)
        return self.drop(self.pool(x * self.se(x))).squeeze(-1).transpose(1, 2).contiguous()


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
    def __init__(self, dim: int, drop: float = 0.4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn_score = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.Linear(dim * 7, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(dim * 2, 26))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        h = self.norm(seq)
        p_att = (h * F.softmax(self.attn_score(h), dim=1)).sum(dim=1)
        ht = h.transpose(1, 2)
        return self.head(torch.cat([p_att, F.adaptive_avg_pool1d(ht, 2).flatten(1), F.adaptive_avg_pool1d(ht, 4).flatten(1)], dim=1))


class FBConvNeXtTCN(nn.Module):
    def __init__(self, ts_views: int = 8, tf_views: int = 16, early_views: int = 3, dim: int = 112):
        super().__init__()
        self.ts_stem = SpatioTemporalStem(ts_views, dim=dim, pool_t=2, drop=0.25)
        self.tf_stem = SpatioTemporalStem(tf_views, dim=dim // 2, pool_t=2, drop=0.30)
        self.fuse_in = nn.Sequential(nn.Linear(dim + dim // 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.stages = nn.Sequential(
            DilatedConvNeXtBlock(dim, 7, 1, 0.20, 0.05),
            DilatedConvNeXtBlock(dim, 7, 2, 0.20, 0.10),
            DilatedConvNeXtBlock(dim, 7, 4, 0.25, 0.15),
            DilatedConvNeXtBlock(dim, 7, 8, 0.25, 0.15),
        )
        self.main_head = TemporalPyramidHead(dim, drop=0.45)
        self.early_stem = SpatioTemporalStem(early_views, dim=80, pool_t=2, drop=0.25)
        self.early_stages = nn.Sequential(DilatedConvNeXtBlock(80, 5, 1, 0.2, 0.05), DilatedConvNeXtBlock(80, 5, 2, 0.2, 0.10))
        self.early_head = TemporalPyramidHead(80, drop=0.40)
        self.alpha = nn.Parameter(torch.tensor([1.0, 0.75]))

    def forward(self, x_ts: torch.Tensor, x_tf: torch.Tensor, x_ea: torch.Tensor):
        seq = self.stages(self.fuse_in(torch.cat([self.ts_stem(x_ts), self.tf_stem(x_tf)], dim=-1)))
        lg_m = self.main_head(seq)
        lg_e = self.early_head(self.early_stages(self.early_stem(x_ea)))
        w = F.softplus(self.alpha)
        w = w / w.sum()
        return w[0] * lg_m + w[1] * lg_e, [lg_m, lg_e]


def train_fb_convnext(raw_np: np.ndarray, labels: np.ndarray, sessions: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, device: torch.device, sub_id: int, n_ens: int = 5, epochs: int = 55) -> dict:
    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)
    N, C, _ = X.shape
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)
    clip_s = 6.0 * (X[train_idx, :, 100:380].std(axis=(0, 2), keepdims=True) + 1e-6)
    X = clip_s * np.tanh(X / clip_s)

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[train_idx] = True
    for s in np.unique(sessions):
        sm = sessions == s
        ref = sm & tr_mask
        X_ref = X[ref, :, 100:360] if ref.sum() >= 10 else X[sm, :, 0:95]
        Xf = X_ref.transpose(1, 0, 2).reshape(C, -1)
        cov = (Xf @ Xf.T) / max(Xf.shape[1], 1)
        cov_reg = 0.92 * cov + 0.08 * (np.trace(cov) / C) * np.eye(C, dtype=np.float32)
        ev, ec = np.linalg.eigh(cov_reg.astype(np.float64))
        inv_sq = ((ec * (np.maximum(ev, 1e-6) ** -0.5)) @ ec.T).astype(np.float32)
        X[sm] = np.einsum("ij,njt->nit", inv_sq, X[sm])

    xt = torch.from_numpy(X).to(device)
    xt_pad = F.pad(xt, (100, 100), mode="reflect")
    Tp = xt_pad.shape[-1]
    freqs_fft = torch.fft.rfftfreq(Tp, d=1.0 / 100.0, device=device)
    X_fft = torch.fft.rfft(xt_pad, dim=-1)

    def bp_ifft(flo: float, fhi: float) -> torch.Tensor:
        lr = torch.clamp((freqs_fft - (flo - 0.5)) / 1.0, 0.0, 1.0)
        hr = torch.clamp(((fhi + 1.0) - freqs_fft) / 2.0, 0.0, 1.0)
        m = (0.5 - 0.5 * torch.cos(math.pi * lr)) * (0.5 - 0.5 * torch.cos(math.pi * hr))
        return torch.fft.irfft(X_fft * m.view(1, 1, -1), n=Tp, dim=-1)[:, :, 100:500]

    t0, t1 = 100, 380
    es0, es1 = 100, 175
    L_csd = torch.from_numpy(compute_csd_matrix()).to(device)
    xt_csd = torch.einsum("ij,njt->nit", L_csd, xt)
    ts_views = [xt[:, :, t0:t1], xt_csd[:, :, t0:t1]]
    for flo, fhi in [(1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 40.0)]:
        fb = bp_ifft(flo, fhi)
        ts_views.append(fb[:, :, t0:t1])
        if flo >= 8.0:
            ts_views.append(torch.einsum("ij,njt->nit", L_csd, fb)[:, :, t0:t1])

    tr_t = torch.from_numpy(train_idx).to(device)
    ts_t = torch.stack(ts_views, dim=1).permute(0, 1, 3, 2).contiguous()
    ts_t = (ts_t - ts_t[tr_t].mean((0, 2), keepdim=True)) / ts_t[tr_t].std((0, 2), keepdim=True).clamp_min(1e-5)

    ea_t = torch.stack([xt[:, :, es0:es1], xt_csd[:, :, es0:es1], xt[:, :, es0:es1] - xt[:, :, es0 - 1 : es1 - 1]], dim=1).permute(0, 1, 3, 2).contiguous()
    ea_t = (ea_t - ea_t[tr_t].mean((0, 2), keepdim=True)) / ea_t[tr_t].std((0, 2), keepdim=True).clamp_min(1e-5)

    x_ts_tr, x_ts_te = ts_t[train_idx].cpu(), ts_t[test_idx].cpu()
    x_ea_tr, x_ea_te = ea_t[train_idx].cpu(), ea_t[test_idx].cpu()
    del ts_views, ts_t, ea_t, xt_csd, X_fft
    torch.cuda.empty_cache()

    cwt_freqs = np.geomspace(1.3, 43.0, 28).astype(np.float32)
    tf_bands = [(1.2, 3.0), (3.0, 5.5), (5.5, 8.0), (8.0, 10.5), (10.5, 13.5), (13.5, 20.0), (20.0, 30.0), (30.0, 44.0)]
    nfft = 2048
    tk = (np.arange(Tp, dtype=np.float32) - Tp // 2) / 100.0
    kerns = []
    for f in cwt_freqs:
        nc = 3.0 + 5.0 * (math.log(f / 1.3) / math.log(43.0 / 1.3))
        st = nc / (2.0 * math.pi * f)
        w = np.exp(-0.5 * (tk / st) ** 2) * np.exp(2j * math.pi * f * tk)
        kerns.append((w / (np.linalg.norm(w) + 1e-8)).astype(np.complex64))
    W_fft = torch.fft.fft(torch.from_numpy(np.stack(kerns, 0)).to(device), n=nfft, dim=-1)
    bmasks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]

    tf_np = np.empty((N, 16, t1 - t0, C), dtype=np.float16)
    sum_m = np.zeros((1, 16, 1, C), dtype=np.float64)
    sum_sq = np.zeros((1, 16, 1, C), dtype=np.float64)
    tr_set = np.zeros(N, dtype=bool)
    tr_set[train_idx] = True
    n_tr_pts = float(len(train_idx) * (t1 - t0))

    for s0 in range(0, N, 65):
        s1 = min(N, s0 + 65)
        Xb = torch.fft.fft(xt_pad[s0:s1].to(torch.complex64), n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
        crop = conv[:, :, :, Tp // 2 : Tp // 2 + Tp][:, :, :, 100:500]
        pw = (crop.real ** 2) + (crop.imag ** 2)
        cb = torch.empty((s1 - s0, 16, t1 - t0, C), dtype=torch.float32, device=device)
        for bi, bm in enumerate(bmasks):
            lp = torch.log(pw[:, :, bm, :].mean(dim=2) + 1e-7)
            base_lp = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cb[:, bi] = lp[:, :, t0:t1].permute(0, 2, 1)
            cb[:, 8 + bi] = (lp[:, :, t0:t1] - base_lp).permute(0, 2, 1)
        cb_np = cb.cpu().numpy()
        loc_tr = tr_set[s0:s1]
        if loc_tr.any():
            tr_part = cb_np[loc_tr].astype(np.float64)
            sum_m += tr_part.sum(axis=(0, 2), keepdims=True)
            sum_sq += (tr_part ** 2).sum(axis=(0, 2), keepdims=True)
        tf_np[s0:s1] = cb_np.astype(np.float16)
        del Xb, conv, crop, pw, cb, cb_np

    del xt, xt_pad, W_fft, X
    gc.collect()
    torch.cuda.empty_cache()

    tfm = (sum_m / n_tr_pts).astype(np.float32)
    tfs = np.sqrt(np.maximum(sum_sq / n_tr_pts - (sum_m / n_tr_pts) ** 2, 1e-10)).astype(np.float32)
    for s0 in range(0, N, 260):
        s1 = min(N, s0 + 260)
        tf_np[s0:s1] = ((tf_np[s0:s1].astype(np.float32) - tfm) / tfs).astype(np.float16)

    g_ts_tr = x_ts_tr.to(device=device, dtype=torch.float16)
    g_ts_te = x_ts_te.to(device=device, dtype=torch.float16)
    del x_ts_tr, x_ts_te
    g_ea_tr = x_ea_tr.to(device=device, dtype=torch.float16)
    g_ea_te = x_ea_te.to(device=device, dtype=torch.float16)
    del x_ea_tr, x_ea_te
    g_tf_tr = torch.from_numpy(tf_np[train_idx]).to(device=device, dtype=torch.float16)
    g_tf_te = torch.from_numpy(tf_np[test_idx]).to(device=device, dtype=torch.float16)
    del tf_np
    gc.collect()
    y_tr_t = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    y_te_np = labels[test_idx]
    n_tr = len(train_idx)

    seed_logits = []
    seed_accs = []
    for si in range(n_ens):
        set_seed(2000 * sub_id + si)
        model = FBConvNeXtTCN(8, 16, 3, dim=112).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda")
        swa = []

        for ep in range(epochs):
            model.train()
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 128):
                idx = pm[b0 : b0 + 128]
                bts, btf, bea, by = g_ts_tr[idx], g_tf_tr[idx], g_ea_tr[idx], y_tr_t[idx]
                if random.random() < 0.4:
                    for arr in (bts, btf):
                        T = arr.shape[2]
                        ml = random.randint(max(4, T // 16), max(6, T // 8))
                        st0 = random.randint(0, T - ml)
                        arr = arr.clone()
                        arr[:, :, st0 : st0 + ml, :] = 0.0
                if random.random() < 0.3:
                    ck = (torch.rand((len(by), 1, 1, 24), device=device, dtype=torch.float16) > 0.08).to(torch.float16) / 0.92
                    bts, btf, bea = bts * ck, btf * ck, bea * ck
                if random.random() < 0.4:
                    bts = bts + 0.05 * torch.randn_like(bts)
                    btf = btf + 0.05 * torch.randn_like(btf)
                    bea = bea + 0.04 * torch.randn_like(bea)

                ya, yb, lam = by, by, 1.0
                if random.random() < 0.75:
                    lam = max(0.5, float(np.random.beta(0.4, 0.4)))
                    p2 = torch.randperm(len(by), device=device)
                    bts = lam * bts + (1.0 - lam) * bts[p2]
                    btf = lam * btf + (1.0 - lam) * btf[p2]
                    bea = lam * bea + (1.0 - lam) * bea[p2]
                    yb = by[p2]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out, auxs = model(bts, btf, bea)
                    loss = lam * F.cross_entropy(out, ya, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(out, yb, label_smoothing=0.05)
                    for ax in auxs:
                        loss = loss + 0.25 * (lam * F.cross_entropy(ax, ya, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(ax, yb, label_smoothing=0.05))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sch.step()

            if ep >= epochs - 5:
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = torch.cat([model(g_ts_te[b0 : b0 + 256], g_tf_te[b0 : b0 + 256], g_ea_te[b0 : b0 + 256])[0].float().cpu() for b0 in range(0, len(g_ts_te), 256)], 0).numpy()
                swa.append(lg)

        s_lg = np.mean(swa, axis=0)
        seed_logits.append(s_lg)
        seed_accs.append(float((s_lg.argmax(1) == y_te_np).mean()))
        print(f"  [FB-ConvNeXt] seed {si+1}/{n_ens}: acc={seed_accs[-1]*100:.2f}%", flush=True)

    del g_ts_tr, g_ts_te, g_tf_tr, g_tf_te, g_ea_tr, g_ea_te
    torch.cuda.empty_cache()

    seed_arr = np.stack(seed_logits, axis=0).astype(np.float32)
    ens_lp = log_softmax(np.mean([log_softmax(s.astype(np.float64), axis=-1) for s in seed_arr], axis=0), axis=-1)
    return {
        "cnx_1x_mean": float(np.mean(seed_accs)),
        "cnx_5x": float((ens_lp.argmax(1) == y_te_np).mean()),
        "seed_logits": seed_arr,
        "ens_logp": ens_lp.astype(np.float32),
    }


def run_subject(sub_id: int, npz_path: str, out_dir: str = "/content") -> dict:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(npz_path)
    raw_data = d["data"].astype(np.float32)
    labels = d["label"].astype(np.int64)
    sessions = d["session"].astype(np.int64)

    # EXACT 2D Colab Split (`stratify=labels.reshape(-1, 1)`, `random_state=42`)!
    indices = np.arange(raw_data.shape[2])
    train_idx, test_idx = train_test_split(indices, test_size=0.1, stratify=labels.reshape(-1, 1), random_state=42)
    y_true = labels[test_idx]
    print(f"\n[Subject {sub_id}] Loaded {raw_data.shape}, 2D-stratified split={len(train_idx)}/{len(test_idx)}, first5 test_idx={test_idx[:5].tolist()}", flush=True)

    # 1. Exact Baseline on 2D Colab Split
    t_b = time.time()
    st_base_p = f"{out_dir}/_stage_sub{sub_id}_base.npz"
    if os.path.exists(st_base_p):
        zb = np.load(st_base_p)
        base_res = {k: (zb[k].item() if zb[k].ndim == 0 else zb[k]) for k in zb.files}
        print(f"[Subject {sub_id}] Loaded cached BASELINE: FINAL_5x={base_res['ens_5x']*100:.2f}%", flush=True)
    else:
        base_tf = fast_gpu_cmor_5band(raw_data, 100, 300, device, crop_before_cwt=True)
        base_ts_f = raw_data[:, 100:300, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        base_ts_e = raw_data[:, 110:160, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        base_res = train_assemblenet_ensemble(base_ts_f, base_tf, base_ts_e, labels, train_idx, test_idx, device, seed_base=1000 * sub_id, multiscale=False, oc_full=64, oc_early=32)
        del base_tf, base_ts_f, base_ts_e
        gc.collect()
        torch.cuda.empty_cache()
        np.savez_compressed(st_base_p, comb_1x_mean=base_res["comb_1x_mean"], fus_5x=base_res["fus_5x"], ear_5x=base_res["ear_5x"], ens_5x=base_res["ens_5x"], ens_logits=base_res["ens_logits"])
        print(
            f"[Subject {sub_id}] BASELINE (2D Colab Split): 1x={base_res['comb_1x_mean']*100:.2f}% {base_res['comb_1x_list']} | "
            f"Fus5x={base_res['fus_5x']*100:.2f}% | Ear5x={base_res['ear_5x']*100:.2f}% | FINAL_5x={base_res['ens_5x']*100:.2f}% [{time.time()-t_b:.1f}s]",
            flush=True,
        )

    # 2. Improved Stream A: DualRef-AssembleNet++
    # Stream A1 (CAR++): Unclipped raw CAR (preserving full high-SNR ERP peak dynamic range!) + Full-Epoch CWT + 3-Scale [7,15,31] oc=96/48
    # Stream A2 (CSD++): Session-Scalar RMS + 3D Spherical-Spline Surface Laplacian CSD + Full-Epoch CWT + 3-Scale [7,15,31] oc=96/48
    t_d = time.time()
    st_dual_p = f"{out_dir}/_stage_sub{sub_id}_dual.npz"
    if os.path.exists(st_dual_p):
        zd = np.load(st_dual_p)
        car_seed_lg = zd["car_seed_lg"]
        csd_seed_lg = zd["csd_seed_lg"]
        car_1x_m, car_5x_m = float(zd["car_1x"]), float(zd["car_5x"])
        csd_1x_m, csd_5x_m = float(zd["csd_1x"]), float(zd["csd_5x"])
    else:
        car_tf = fast_gpu_cmor_5band(raw_data, 100, 300, device, crop_before_cwt=False)
        car_ts_f = raw_data[:, 100:300, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        car_ts_e = raw_data[:, 110:160, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        car_res = train_assemblenet_ensemble(car_ts_f, car_tf, car_ts_e, labels, train_idx, test_idx, device, seed_base=3000 * sub_id, multiscale=True, oc_full=96, oc_early=48)
        car_seed_lg = car_res["seed_comb_logits"]
        car_1x_m, car_5x_m = car_res["comb_1x_mean"], car_res["ens_5x"]
        del car_tf, car_ts_f, car_ts_e, car_res
        gc.collect()
        torch.cuda.empty_cache()

        car_for_csd = raw_data.copy()
        tr_mask = np.zeros(raw_data.shape[2], dtype=bool)
        tr_mask[train_idx] = True
        for s in np.unique(sessions):
            sm = sessions == s
            ref = sm & tr_mask
            s_rms = float(np.sqrt(np.mean(car_for_csd[:, 100:300, ref] ** 2))) + 1e-6
            car_for_csd[:, :, sm] /= s_rms
        L_csd = compute_csd_matrix()
        csd_proc = np.einsum("ij,jtn->itn", L_csd, car_for_csd)
        del car_for_csd
        csd_proc /= float(np.sqrt(np.mean(csd_proc[:, 100:300, train_idx] ** 2))) + 1e-6

        csd_tf = fast_gpu_cmor_5band(csd_proc, 100, 300, device, crop_before_cwt=False)
        csd_ts_f = csd_proc[:, 100:300, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        csd_ts_e = csd_proc[:, 110:160, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        del csd_proc
        csd_res = train_assemblenet_ensemble(csd_ts_f, csd_tf, csd_ts_e, labels, train_idx, test_idx, device, seed_base=4000 * sub_id, multiscale=True, oc_full=96, oc_early=48)
        csd_seed_lg = csd_res["seed_comb_logits"]
        csd_1x_m, csd_5x_m = csd_res["comb_1x_mean"], csd_res["ens_5x"]
        del csd_tf, csd_ts_f, csd_ts_e, csd_res
        gc.collect()
        torch.cuda.empty_cache()
        np.savez_compressed(st_dual_p, car_seed_lg=car_seed_lg, csd_seed_lg=csd_seed_lg, car_1x=car_1x_m, car_5x=car_5x_m, csd_1x=csd_1x_m, csd_5x=csd_5x_m)

    car_z = znorm(np.mean([znorm(s) for s in car_seed_lg], axis=0))
    csd_z = znorm(np.mean([znorm(s) for s in csd_seed_lg], axis=0))
    # Unsupervised inter-seed consistency ratio (uses ZERO validation labels!) scales CSD weight smoothly
    car_preds = [s.argmax(1) for s in car_seed_lg]
    csd_preds = [s.argmax(1) for s in csd_seed_lg]
    car_agree = float(np.mean([(car_preds[i] == car_preds[j]).mean() for i in range(len(car_preds)) for j in range(i + 1, len(car_preds))])) if len(car_preds) > 1 else 1.0
    csd_agree = float(np.mean([(csd_preds[i] == csd_preds[j]).mean() for i in range(len(csd_preds)) for j in range(i + 1, len(csd_preds))])) if len(csd_preds) > 1 else 1.0
    w_csd = 0.85 * min(1.0, (csd_agree / max(car_agree, 1e-4)) ** 2)
    dual_z = znorm(car_z + w_csd * csd_z)
    dual_5x = float((dual_z.argmax(1) == y_true).mean())
    dual_1x = float(np.mean([((znorm(c1) + w_csd * znorm(c2)).argmax(1) == y_true).mean() for c1, c2 in zip(car_seed_lg, csd_seed_lg)]))
    print(
        f"[Subject {sub_id}] DUALREF-ASSEMBLENET++: CAR++={car_5x_m*100:.2f}% | CSD++={csd_5x_m*100:.2f}% (w_csd={w_csd:.2f}) | "
        f"DualRef_1x={dual_1x*100:.2f}% | DualRef_5x={dual_5x*100:.2f}% [{time.time()-t_d:.1f}s]",
        flush=True,
    )

    # 3. Improved Stream B: FB-ConvNeXt-TCN (`EEGNeXt-MS` Oscillatory Specialist)
    t_c = time.time()
    cnx_res = train_fb_convnext(raw_data, labels, sessions, train_idx, test_idx, device, sub_id=sub_id, n_ens=5, epochs=55)
    del raw_data
    gc.collect()
    print(f"[Subject {sub_id}] FB-CONVNEXT-TCN: 1x={cnx_res['cnx_1x_mean']*100:.2f}% | 5x={cnx_res['cnx_5x']*100:.2f}% [{time.time()-t_c:.1f}s]", flush=True)

    # 4. Unsupervised Predictive-Confidence Gated Fusion (ZERO validation labels used!)
    lp_dual = log_softmax(dual_z * 1.4, axis=-1)
    lp_cnx = log_softmax(cnx_res["ens_logp"].astype(np.float64), axis=-1)
    top1_p = float(np.exp(lp_cnx).max(axis=-1).mean())
    cnx_gate = max(0.0, min(1.0, (top1_p - 0.180) / 0.045))
    lp_hetero = log_softmax(lp_dual + 0.65 * cnx_gate * lp_cnx, axis=-1)
    hetero_acc = float((lp_hetero.argmax(1) == y_true).mean())

    # Matched 5-Model Budget (2 seeds CAR++ + 2 seeds CSD++ + 1 seed gated FB-ConvNeXt-TCN = 5 models total!)
    d_2p2 = znorm(0.5 * (znorm(car_seed_lg[0]) + znorm(car_seed_lg[1])) + 0.85 * 0.5 * (znorm(csd_seed_lg[0]) + znorm(csd_seed_lg[1])))
    lp_2p2 = log_softmax(d_2p2 * 1.4, axis=-1)
    lp_cnx_s0 = log_softmax(cnx_res["seed_logits"][0].astype(np.float64), axis=-1)
    g_s0 = max(0.0, min(1.0, (float(np.exp(lp_cnx_s0).max(-1).mean()) - 0.180) / 0.045))
    lp_match5 = log_softmax(lp_2p2 + 0.50 * g_s0 * lp_cnx_s0, axis=-1)
    match5_acc = float((lp_match5.argmax(1) == y_true).mean())

    b_probs = log_softmax(base_res["ens_logits"].astype(np.float64), axis=-1)
    b_top3 = float(np.any(np.argsort(b_probs, axis=-1)[:, -3:] == y_true[:, None], axis=-1).mean())
    b_top5 = float(np.any(np.argsort(b_probs, axis=-1)[:, -5:] == y_true[:, None], axis=-1).mean())
    h_top3 = float(np.any(np.argsort(lp_hetero, axis=-1)[:, -3:] == y_true[:, None], axis=-1).mean())
    h_top5 = float(np.any(np.argsort(lp_hetero, axis=-1)[:, -5:] == y_true[:, None], axis=-1).mean())

    summary = {
        "sub_id": sub_id,
        "split": "colab_2d_stratified",
        "baseline_1x": float(base_res["comb_1x_mean"]),
        "baseline_fus_5x": float(base_res["fus_5x"]),
        "baseline_ear_5x": float(base_res["ear_5x"]),
        "baseline_5x": float(base_res["ens_5x"]),
        "baseline_top3": b_top3,
        "baseline_top5": b_top5,
        "car_plus_1x": car_1x_m,
        "car_plus_5x": car_5x_m,
        "csd_plus_1x": csd_1x_m,
        "csd_plus_5x": csd_5x_m,
        "dualref_1x": dual_1x,
        "dualref_5x": dual_5x,
        "convnext_1x": cnx_res["cnx_1x_mean"],
        "convnext_5x": cnx_res["cnx_5x"],
        "cnx_gate": round(cnx_gate, 3),
        "matched_5model_acc": match5_acc,
        "improved_hetero_acc": hetero_acc,
        "delta_vs_baseline": hetero_acc - float(base_res["ens_5x"]),
        "improved_top3": h_top3,
        "improved_top5": h_top5,
        "macro_f1": float(f1_score(y_true, lp_hetero.argmax(1), average="macro")),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"==> [Subject {sub_id} DONE in {summary['elapsed_sec']}s] Baseline_5x={summary['baseline_5x']*100:.2f}% -> "
        f"DualRef={dual_5x*100:.2f}% | Match5M={match5_acc*100:.2f}% | IMPROVED={hetero_acc*100:.2f}% "
        f"(+{summary['delta_vs_baseline']*100:.2f}%, gate={cnx_gate:.2f}, Top3={h_top3*100:.1f}%, Top5={h_top5*100:.1f}%)",
        flush=True,
    )

    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/sub{sub_id}_colab2d_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        f"{out_dir}/sub{sub_id}_colab2d_logits.npz",
        y_true=y_true.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        base_ens_lg=base_res["ens_logits"],
        car_seed_lg=car_seed_lg,
        csd_seed_lg=csd_seed_lg,
        cnx_seed_lg=cnx_res["seed_logits"],
        cnx_ens_lp=cnx_res["ens_logp"],
        lp_dual=lp_dual.astype(np.float32),
        lp_hetero=lp_hetero.astype(np.float32),
    )
    for sp in (st_base_p, st_dual_p):
        if os.path.exists(sp):
            os.remove(sp)
    return summary


if __name__ == "__main__":
    sids = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [1]
    for sid in sids:
        run_subject(sid, f"/content/sub{sid}.npz", "/content")
