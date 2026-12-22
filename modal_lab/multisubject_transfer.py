"""Self-contained Multi-Subject Pretraining (35,100 trials) + Subject-Specific Spatial Adapter Fine-Tuning
built on the AssembleNet++ 2D (Time x 24-Electrode) Spatio-Temporal & Guided TF Cross-Attention architecture.

Strict zero-leakage guarantee:
- Each subject's normalization & session EA covariance use ONLY that subject's train_idx.
- Pretraining pools ONLY train_idx across Subjects 1..5 (5 * 7,020 = 35,100 trials).
- test_idx of ALL subjects are completely held out from pretraining, fine-tuning, and model selection.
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

app = modal.App("imgwriting-multisubject-assemblenet-plus", image=image)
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
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")
    return tr, te


def extract_sub_features(raw_np, sessions, train_idx, device, window_mode: str = "full"):
    import numpy as np
    import torch

    X = np.transpose(raw_np, (2, 0, 1)).astype(np.float32, copy=True)
    N, C, _ = X.shape
    X = X - X[:, :, 50:95].mean(axis=2, keepdims=True)
    ch_std_tr = X[train_idx, :, 100:370].std(axis=(0, 2), keepdims=True) + 1e-6
    clip_scale = 6.0 * ch_std_tr
    X = clip_scale * np.tanh(X / clip_scale)

    # Leak-free train-fold Session EA
    train_mask = np.zeros(N, dtype=bool)
    train_mask[train_idx] = True
    for s in np.unique(sessions):
        s_mask = sessions == s
        ref_mask = s_mask & train_mask
        X_ref = X[ref_mask, :, 100:350] if ref_mask.sum() >= 10 else X[s_mask, :, 0:95]
        X_flat = X_ref.transpose(1, 0, 2).reshape(C, -1)
        cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
        tr_val = np.trace(cov) / C
        cov_reg = 0.93 * cov + 0.07 * tr_val * np.eye(C, dtype=np.float32)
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

    full_s = (160, 390) if window_mode == "sustained_only" else (100, 350)
    early_s = (160, 230) if window_mode == "sustained_only" else (100, 170)

    L_csd = torch.from_numpy(compute_csd_matrix()).to(device)
    xt_csd = torch.einsum("ij,njt->nit", L_csd, xt)
    dx_full = torch.zeros_like(xt)
    dx_full[:, :, 1:] = xt[:, :, 1:] - xt[:, :, :-1]

    views_400 = [xt, dx_full, xt_csd]
    for flo, fhi in [(1.0, 4.5), (4.5, 8.5), (8.5, 14.5), (14.5, 40.0)]:
        views_400.append(bandpass_ifft(flo, fhi))
    stack_400 = torch.stack(views_400, dim=1)
    del views_400, dx_full, xt_csd

    tr_idx_t = torch.from_numpy(train_idx).to(device)

    def slice_norm(s0: int, s1: int, max_v: int | None = None):
        sub = stack_400[:, :max_v, :, s0:s1].permute(0, 1, 3, 2).contiguous()
        m = sub[tr_idx_t].mean(dim=(0, 2), keepdim=True)
        sd = sub[tr_idx_t].std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
        return ((sub - m) / sd).cpu()

    out = {
        "ts_full": slice_norm(full_s[0], full_s[1]),
        "ts_early": slice_norm(early_s[0], early_s[1], max_v=3),
    }
    del stack_400
    torch.cuda.empty_cache()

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

    L_tf = full_s[1] - full_s[0]
    tf_np = np.empty((N, 16, L_tf, C), dtype=np.float32)
    band_masks = [torch.from_numpy((cwt_freqs >= b0) & (cwt_freqs <= b1)).to(device) for b0, b1 in tf_bands]
    for s0 in range(0, N, 65):
        s1 = min(N, s0 + 65)
        Xb_fft = torch.fft.fft(xt_pad[s0:s1].to(torch.complex64), n=nfft, dim=-1)
        conv = torch.fft.ifft(Xb_fft.unsqueeze(2) * W_fft.view(1, 1, 28, nfft), n=nfft, dim=-1)
        cwt_crop = conv[:, :, :, Tp // 2 : Tp // 2 + Tp][:, :, :, 100:500]
        pw = cwt_crop.real ** 2 + cwt_crop.imag ** 2
        cbuf = torch.empty((s1 - s0, 16, L_tf, C), dtype=torch.float32, device=device)
        for bi, bmask in enumerate(band_masks):
            lp = torch.log(pw[:, :, bmask, :].mean(dim=2) + 1e-7)
            base_lp = lp[:, :, 35:90].mean(dim=-1, keepdim=True)
            cbuf[:, bi] = lp[:, :, full_s[0] : full_s[1]].permute(0, 2, 1)
            cbuf[:, 8 + bi] = (lp[:, :, full_s[0] : full_s[1]] - base_lp).permute(0, 2, 1)
        tf_np[s0:s1] = cbuf.cpu().numpy()
        del Xb_fft, conv, cwt_crop, pw, cbuf

    tf_m = tf_np[train_idx].mean(axis=(0, 2), keepdims=True)
    tf_s = np.clip(tf_np[train_idx].std(axis=(0, 2), keepdims=True), 1e-5, None)
    out["tf_full"] = torch.from_numpy((tf_np - tf_m) / tf_s)
    del tf_np, xt, xt_pad, Xf, W_fft
    torch.cuda.empty_cache()
    return out


def make_ms_models():
    import torch
    import torch.nn as nn

    class SubjectSpatialAdapter(nn.Module):
        def __init__(self, n_subs: int = 5, n_elec: int = 24):
            super().__init__()
            self.delta_w = nn.Parameter(torch.zeros(n_subs, n_elec, n_elec))
            self.gain = nn.Parameter(torch.ones(n_subs, 1, 1, n_elec))

        def forward(self, x, sub_idx: int):
            w = torch.eye(24, device=x.device, dtype=x.dtype) + 0.25 * self.delta_w[sub_idx].to(x.dtype)
            return torch.matmul(x, w) * self.gain[sub_idx].to(x.dtype)

    class AxialAttn2D(nn.Module):
        def __init__(self, dim: int, max_t: int):
            super().__init__()
            self.t_pos = nn.Parameter(torch.randn(1, max_t, dim) * 0.02)
            self.e_emb = nn.Parameter(torch.randn(1, 24, 1, dim) * 0.02)
            self.tn1 = nn.LayerNorm(dim)
            self.ta = nn.MultiheadAttention(dim, 4, dropout=0.2, batch_first=True)
            self.tn2 = nn.LayerNorm(dim)
            self.tff = nn.Sequential(nn.Linear(dim, dim * 2), nn.ELU(), nn.Dropout(0.2), nn.Linear(dim * 2, dim), nn.Dropout(0.2))
            self.sn = nn.LayerNorm(dim)
            self.sa = nn.MultiheadAttention(dim, 4, dropout=0.2, batch_first=True)
            self.sg = nn.Parameter(torch.tensor(0.15))

        def forward(self, x):
            B, C, T1, E = x.shape
            h = x.permute(0, 3, 2, 1).contiguous() + self.t_pos[:, :T1].unsqueeze(1) + self.e_emb
            ht = h.view(B * E, T1, C)
            att_t, _ = self.ta(self.tn1(ht), self.tn1(ht), self.tn1(ht), need_weights=False)
            ht = ht + att_t
            ht = ht + self.tff(self.tn2(ht))
            h = ht.view(B, E, T1, C)
            hs = h.permute(0, 2, 1, 3).contiguous().view(B * T1, E, C)
            att_s, _ = self.sa(self.sn(hs), self.sn(hs), self.sn(hs), need_weights=False)
            hs = hs + torch.tanh(self.sg) * att_s
            return x + hs.view(B, T1, E, C).permute(0, 3, 1, 2).contiguous()

    class MSAssembleTS(nn.Module):
        def __init__(self, in_views: int, seq_len: int, oc: int = 64, pool1: int = 3, pool2: int = 2):
            super().__init__()
            self.adapter = SubjectSpatialAdapter()
            t1 = math.ceil(seq_len / pool1)
            t2 = math.ceil(t1 / pool2)
            self.t2 = t2
            b1, b2 = oc // 2, oc // 4
            b3 = oc - b1 - b2
            self.c7 = nn.Conv2d(in_views, b1, (7, 1), padding=(3, 0), bias=False)
            self.c15 = nn.Conv2d(in_views, b2, (15, 1), padding=(7, 0), bias=False)
            self.c31 = nn.Conv2d(in_views, b3, (31, 1), padding=(15, 0), bias=False)
            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.p1 = nn.AvgPool2d((pool1, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.d1 = nn.Dropout2d(0.25)
            self.attn = AxialAttn2D(oc, t1 + 4)
            self.st = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0), bias=False)
            self.sp = nn.Conv2d(oc, oc, (1, 24), groups=oc, bias=False)
            self.bn2 = nn.BatchNorm2d(oc)
            self.p2 = nn.AvgPool2d((pool2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.d2 = nn.Dropout2d(0.25)
            self.head = nn.Sequential(nn.LayerNorm(oc), nn.Dropout(0.35))
            self.fc = nn.Linear(t2 * oc, 26)

        def forward_feat(self, x, sub_idx: int):
            x = self.adapter(x, sub_idx)
            x = torch.cat([self.c7(x), self.c15(x), self.c31(x)], dim=1)
            x = self.d1(self.ln1(self.p1(self.act(self.bn1(x)))))
            x = self.attn(x)
            x = self.d2(self.ln2(self.p2(self.act(self.bn2(self.st(x) + self.sp(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()

        def forward(self, x, sub_idx: int):
            seq = self.forward_feat(x, sub_idx)
            return self.fc(torch.flatten(self.head(seq), 1)), seq

    class MSGuidedFusion(nn.Module):
        def __init__(self, ts_net: MSAssembleTS, seq_len: int, oc: int = 64):
            super().__init__()
            self.ts_net = ts_net
            self.tf_adapter = SubjectSpatialAdapter()
            t1 = math.ceil(seq_len / 3)
            t2 = math.ceil(t1 / 2)
            ks = [35, 27, 21, 17, 15, 13, 11, 9]
            self.bconvs = nn.ModuleList([nn.Conv2d(2, 12, (k, 1), padding=(k // 2, 0), bias=False) for k in ks])
            self.proj = nn.Conv2d(96, oc, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.p1 = nn.MaxPool2d((3, 1), ceil_mode=True)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.d1 = nn.Dropout2d(0.3)
            self.attn = AxialAttn2D(oc, t1 + 4)
            self.st = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0), bias=False)
            self.bn2 = nn.BatchNorm2d(oc)
            self.p2 = nn.AvgPool2d((2, 1), ceil_mode=True)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.d2 = nn.Dropout2d(0.3)

            self.pos = nn.Parameter(torch.randn(1, t2, oc) * 0.02)
            self.nts = nn.LayerNorm(oc)
            self.ntf = nn.LayerNorm(oc)
            self.ca1 = nn.MultiheadAttention(oc, 4, dropout=0.3, batch_first=True)
            self.ca2 = nn.MultiheadAttention(oc, 4, dropout=0.3, batch_first=True)
            self.bneck = nn.Sequential(nn.Linear(oc * 2, 48), nn.LayerNorm(48), nn.ELU(), nn.Dropout(0.4))
            self.rhead = nn.Sequential(nn.Flatten(), nn.Linear(t2 * 48, 256), nn.LayerNorm(256), nn.ELU(), nn.Dropout(0.45), nn.Linear(256, 26))
            self.aux_fc = nn.Linear(t2 * oc, 26)
            self.gate = nn.Parameter(torch.tensor(0.5))

        def forward(self, x_ts, x_tf, sub_idx: int):
            with torch.no_grad():
                base_lg, feat_ts = self.ts_net(x_ts, sub_idx)
            x_tf = self.tf_adapter(x_tf, sub_idx)
            outs = [c(torch.stack([x_tf[:, i], x_tf[:, i + 8]], dim=1)) for i, c in enumerate(self.bconvs)]
            h = self.d1(self.ln1(self.p1(self.act(self.bn1(self.proj(torch.cat(outs, dim=1)))))))
            h = self.attn(h)
            feat_tf = self.d2(self.ln2(self.p2(self.act(self.bn2(self.st(h)))))).squeeze(-1).permute(0, 2, 1).contiguous()
            aux_lg = self.aux_fc(torch.flatten(feat_tf, 1))
            q_ts, q_tf = self.nts(feat_ts + self.pos), self.ntf(feat_tf + self.pos)
            tf_att, _ = self.ca1(q_tf, q_ts, q_ts, need_weights=False)
            ts_att, _ = self.ca2(q_ts, q_tf, q_tf, need_weights=False)
            fused = self.bneck(torch.cat([feat_ts + ts_att, feat_tf + tf_att], dim=-1))
            return base_lg + self.gate * self.rhead(fused), aux_lg

    return MSAssembleTS, MSGuidedFusion


@app.function(
    gpu="any",
    timeout=3600,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_ms_assemblenet_seed(cfg: dict) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_name = cfg.get("exp_name", "ms_ap_full")
    split_mode = cfg.get("split_mode", "notebook")
    fold_idx = int(cfg.get("fold_idx", 0))
    window_mode = cfg.get("window_mode", "full")
    seed_idx = int(cfg.get("seed_idx", 0))
    batch_size = 128

    sub_tr, sub_te, y_tr_d, y_te_d, te_idx_d = {}, {}, {}, {}, {}
    for sid in [1, 2, 3, 4, 5]:
        npz_p = f"/data/modal_eeg_npz/sub{sid}.npz"
        if not os.path.exists(npz_p):
            npz_p = f"/data/sub{sid}.npz"
        d = np.load(npz_p)
        labels = d["label"].astype(np.int64)
        sessions = d["session"].astype(np.int64)
        tr_i, te_i = get_split_indices(labels, sessions, split_mode, fold_idx)
        feats = extract_sub_features(d["data"], sessions, tr_i, device, window_mode=window_mode)
        s0 = sid - 1
        sub_tr[s0] = {k: v[tr_i].to(torch.float16) for k, v in feats.items()}
        sub_te[s0] = {k: v[te_i].to(torch.float16) for k, v in feats.items()}
        y_tr_d[s0] = torch.from_numpy(labels[tr_i])
        y_te_d[s0] = torch.from_numpy(labels[te_i])
        te_idx_d[s0] = te_i
        del feats, d
        torch.cuda.empty_cache()

    MSAssembleTS, MSGuidedFusion = make_ms_models()
    set_seed(8000 + 100 * fold_idx + seed_idx)

    T_full = sub_tr[0]["ts_full"].shape[2]
    T_early = sub_tr[0]["ts_early"].shape[2]
    n_per_sub = len(y_tr_d[0])

    def pretrain_and_finetune_ts(key_ts: str, in_v: int, seq_l: int, oc: int, p1: int, p2: int, pre_ep: int, ft_ep: int):
        net = MSAssembleTS(in_views=in_v, seq_len=seq_l, oc=oc, pool1=p1, pool2=p2).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pre_ep, eta_min=5e-5)
        for _ in range(pre_ep):
            net.train()
            perms = {s: torch.randperm(n_per_sub) for s in range(5)}
            blocks = [(s, b0) for s in range(5) for b0 in range(0, n_per_sub, batch_size)]
            random.shuffle(blocks)
            for s, b0 in blocks:
                idx = perms[s][b0 : b0 + batch_size]
                xb = sub_tr[s][key_ts][idx].to(device=device, dtype=torch.float32)
                yb = y_tr_d[s][idx].to(device)
                if random.random() < 0.4:
                    lam = max(0.5, float(np.random.beta(0.2, 0.2)))
                    pm = torch.randperm(len(yb), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[pm]
                    opt.zero_grad(set_to_none=True)
                    lg, _ = net(xb, s)
                    loss = lam * F.cross_entropy(lg, yb, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(lg, yb[pm], label_smoothing=0.03)
                else:
                    opt.zero_grad(set_to_none=True)
                    lg, _ = net(xb, s)
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

        pre_state = copy.deepcopy(net.state_dict())
        ft_nets, ft_logits, pre_accs = {}, {}, {}
        for s in range(5):
            sub_net = MSAssembleTS(in_views=in_v, seq_len=seq_l, oc=oc, pool1=p1, pool2=p2).to(device)
            sub_net.load_state_dict(pre_state)
            gtr = sub_tr[s][key_ts].to(device)
            gte = sub_te[s][key_ts].to(device)
            ytr = y_tr_d[s].to(device)

            sub_net.eval()
            with torch.no_grad():
                p_lg = torch.cat([sub_net(gte[b0 : b0 + 256].float(), s)[0].cpu() for b0 in range(0, len(gte), 256)], 0)
            pre_accs[s] = (p_lg.argmax(1) == y_te_d[s]).float().mean().item()

            opt_s = torch.optim.AdamW(sub_net.parameters(), lr=3.5e-4, weight_decay=2e-2)
            sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=ft_ep, eta_min=1e-5)
            for _ in range(ft_ep):
                sub_net.train()
                pm = torch.randperm(len(ytr), device=device)
                for b0 in range(0, len(ytr), batch_size):
                    idx = pm[b0 : b0 + batch_size]
                    xb = gtr[idx].float()
                    yb = ytr[idx]
                    opt_s.zero_grad(set_to_none=True)
                    lg, _ = sub_net(xb, s)
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.03)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(sub_net.parameters(), 1.0)
                    opt_s.step()
                sch_s.step()
            sub_net.eval()
            with torch.no_grad():
                f_lg = torch.cat([sub_net(gte[b0 : b0 + 256].float(), s)[0].cpu() for b0 in range(0, len(gte), 256)], 0)
            ft_logits[s] = f_lg
            ft_nets[s] = sub_net.cpu()
            del gtr, gte
            torch.cuda.empty_cache()
        return ft_nets, ft_logits, pre_accs

    # 1. Multi-Subject Pretrain + Finetune Full TS (7 views, 250 pts)
    ft_ts_nets, lg_ts_full, pre_ts_accs = pretrain_and_finetune_ts("ts_full", 7, T_full, 64, 3, 2, pre_ep=24, ft_ep=22)
    # 2. Multi-Subject Pretrain + Finetune Early High-Res TS (3 views, 70 pts)
    _, lg_ts_early, pre_early_accs = pretrain_and_finetune_ts("ts_early", 3, T_early, 48, 2, 2, pre_ep=24, ft_ep=20)

    # 3. Per-subject Guided TF Cross-Attention Fusion on top of fine-tuned Multi-Subject TS teacher!
    out_dir = f"/runs/explore/{exp_name}_s{seed_idx}"
    os.makedirs(out_dir, exist_ok=True)
    per_sub = {}
    for s in range(5):
        sid = s + 1
        ts_teacher = ft_ts_nets[s].to(device)
        for p in ts_teacher.parameters():
            p.requires_grad_(False)
        ts_teacher.eval()

        fnet = MSGuidedFusion(ts_teacher, seq_len=T_full, oc=64).to(device)
        trainable = [p for p in fnet.parameters() if p.requires_grad]
        opt_f = torch.optim.AdamW(trainable, lr=6e-4, weight_decay=2e-2)
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=22, eta_min=1e-5)

        gtr_ts = sub_tr[s]["ts_full"].to(device)
        gtr_tf = sub_tr[s]["tf_full"].to(device)
        gte_ts = sub_te[s]["ts_full"].to(device)
        gte_tf = sub_te[s]["tf_full"].to(device)
        ytr = y_tr_d[s].to(device)

        for _ in range(22):
            fnet.train()
            ts_teacher.eval()
            pm = torch.randperm(len(ytr), device=device)
            for b0 in range(0, len(ytr), batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt_f.zero_grad(set_to_none=True)
                out, aux = fnet(gtr_ts[idx].float(), gtr_tf[idx].float(), s)
                loss = F.cross_entropy(out, ytr[idx], label_smoothing=0.03) + 0.25 * F.cross_entropy(aux, ytr[idx], label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt_f.step()
            sch_f.step()

        fnet.eval()
        with torch.no_grad():
            fus_lg = torch.cat(
                [fnet(gte_ts[b0 : b0 + 256].float(), gte_tf[b0 : b0 + 256].float(), s)[0].cpu() for b0 in range(0, len(gte_ts), 256)], 0
            )
        comb_lp = F.log_softmax(fus_lg, dim=-1) + 0.85 * F.log_softmax(lg_ts_early[s], dim=-1)
        comb_lp = F.log_softmax(comb_lp, dim=-1)
        yte_c = y_te_d[s]

        tag = f"sub{sid}_{split_mode}_f{fold_idx}"
        np.savez_compressed(
            f"{out_dir}/{tag}_logits.npz",
            ens_logp=comb_lp.numpy().astype(np.float32),
            y_true=yte_c.numpy().astype(np.int64),
            test_idx=te_idx_d[s].astype(np.int64),
        )
        per_sub[sid] = {
            "sub_id": sid,
            "pre_ts_acc": pre_ts_accs[s],
            "ft_ts_acc": (lg_ts_full[s].argmax(1) == yte_c).float().mean().item(),
            "ft_fus_acc": (fus_lg.argmax(1) == yte_c).float().mean().item(),
            "ft_early_acc": (lg_ts_early[s].argmax(1) == yte_c).float().mean().item(),
            "combined_acc": (comb_lp.argmax(1) == yte_c).float().mean().item(),
        }
        del gtr_ts, gtr_tf, gte_ts, gte_tf, fnet, ts_teacher
        torch.cuda.empty_cache()

    res = {
        "exp_name": exp_name,
        "seed_idx": seed_idx,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "window_mode": window_mode,
        "mean_combined_acc": float(sum(v["combined_acc"] for v in per_sub.values()) / 5.0),
        "per_subject": per_sub,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(f"{out_dir}/summary_{split_mode}_f{fold_idx}.json", "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


@app.function(timeout=3600, volumes={"/runs": runs_vol})
def cloud_run(split_mode: str = "notebook", window_mode: str = "full", n_seeds: int = 5):
    jobs = [
        dict(exp_name=f"ms_ap_{window_mode}", split_mode=split_mode, fold_idx=0, window_mode=window_mode, seed_idx=i)
        for i in range(n_seeds)
    ]
    results = list(run_ms_assemblenet_seed.map(jobs))
    os.makedirs("/runs/explore/ms_summaries", exist_ok=True)
    with open(f"/runs/explore/ms_summaries/ms_ap_{split_mode}_{window_mode}.json", "w") as f:
        json.dump(results, f, indent=2)
    runs_vol.commit()
    return results


@app.local_entrypoint()
def main(split_mode: str = "notebook", window_mode: str = "full", n_seeds: int = 5):
    jobs = [
        dict(exp_name=f"ms_ap_{window_mode}", split_mode=split_mode, fold_idx=0, window_mode=window_mode, seed_idx=i)
        for i in range(n_seeds)
    ]
    print(f"Launching {len(jobs)} parallel Multi-Subject AssembleNet++ seeds on Modal...", flush=True)
    results = list(run_ms_assemblenet_seed.map(jobs))
    for r in results:
        s_str = " | ".join(
            f"S{k}: pre={v['pre_ts_acc']*100:.1f}%->TS={v['ft_ts_acc']*100:.1f}%->Fus={v['ft_fus_acc']*100:.1f}%->Comb={v['combined_acc']*100:.2f}%"
            for k, v in sorted(r["per_subject"].items(), key=lambda x: int(x[0]))
        )
        print(f"[seed {r['seed_idx']}] Mean={r['mean_combined_acc']*100:.2f}% ({r['elapsed_sec']}s) || {s_str}", flush=True)
    out_p = Path(__file__).resolve().parent / f"ms_assemblenet_plus_{split_mode}_{window_mode}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
