"""Fast, Cost-Optimized Dual-Reference (CAR + Spherical-Spline CSD) Multi-Scale AssembleNet++ Suite on T4 GPUs.
Reuses cached torch==2.5.1 (CUDA 12.4) image with native Turing sm_75 FP16 Tensor-Core kernels + 0.06s GPU-conv1d CWT.
Each 1-seed container runs in ~2.2 minutes (~$0.021/container on T4).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import modal

DATA_VOL_NAME = "imgwriting-eeg-data"
RUNS_VOL_NAME = "imgwriting-runs"

# Exact same image definition as triview_omnieeg.py for 0.0s Modal image cache hit!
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

app = modal.App("imgwriting-dualref-fast-t4", image=image)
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


def fast_gpu_cmor_5band(data_any_np, t0: int, t1: int, device, crop_before_cwt: bool = False):
    """0.06s GPU impulse-matched cmor1.5-1.0 5-band wavelet power."""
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


def make_fast_dualref_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FastElectrodeAttn(nn.Module):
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

        def forward(self, x):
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

    class AssembleTSFast(nn.Module):
        def __init__(self, seq_len: int, oc: int = 64, multiscale: bool = True, use_maxp1: bool = True, ceil_m: bool = True, outer_res: bool = False, shared_pe: bool = False):
            super().__init__()
            self.outer_res = outer_res
            self.multiscale = multiscale
            t1 = math.ceil(seq_len / 3) if ceil_m else (seq_len // 3)
            t2 = math.ceil(t1 / 2) if ceil_m else (t1 // 2)
            self.t2 = t2
            if multiscale:
                self.c1 = nn.Conv2d(1, oc // 2, (9, 1), padding=(4, 0))
                self.c2 = nn.Conv2d(1, oc - oc // 2, (21, 1), padding=(10, 0))
            else:
                self.c1 = nn.Conv2d(1, oc, (15, 1), padding=(7, 0))
            self.bn1 = nn.BatchNorm2d(oc)
            self.act = nn.ELU()
            self.pool1 = nn.MaxPool2d((3, 1), ceil_mode=ceil_m) if use_maxp1 else nn.AvgPool2d((3, 1), ceil_mode=ceil_m)
            self.ln1 = nn.LayerNorm([oc, t1, 24])
            self.drp1 = nn.Dropout2d(0.3)
            self.att = FastElectrodeAttn(oc, 4, max_len=t1 + 2, shared_pe=shared_pe)
            self.conv2 = nn.Conv2d(oc, oc, (7, 24), padding=(3, 0))
            self.bn2 = nn.BatchNorm2d(oc)
            self.pool2 = nn.AvgPool2d((2, 1), ceil_mode=ceil_m)
            self.ln2 = nn.LayerNorm([oc, t2, 1])
            self.drp2 = nn.Dropout2d(0.3)

        def forward(self, x):
            x = torch.cat([self.c1(x), self.c2(x)], dim=1) if self.multiscale else self.c1(x)
            x = self.drp1(self.ln1(self.pool1(self.act(self.bn1(x)))))
            x1 = self.att(x)
            x = (x1 + x) if self.outer_res else x1
            x = self.drp2(self.ln2(self.pool2(self.act(self.bn2(self.conv2(x))))))
            return x.squeeze(-1).permute(0, 2, 1).contiguous()

    class AssembleTFFast(nn.Module):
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
            self.att = FastElectrodeAttn(oc, 4, max_len=t1 + 2, shared_pe=False)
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

    class GuidedFusionFast(nn.Module):
        def __init__(self, ts_net: AssembleTSFast, seq_len: int, oc: int = 64):
            super().__init__()
            self.ts_net = ts_net
            self.tf_net = AssembleTFFast(seq_len=seq_len, oc=oc)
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

    return AssembleTSFast, GuidedFusionFast


@app.function(
    gpu="T4",
    timeout=1200,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_dualref_seed(cfg: dict) -> dict:
    """Runs 1 seed of DualRef (CAR + CSD) OR Exact Baseline on T4 in ~2.5-4.5 min."""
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
    window_mode = cfg.get("window_mode", "full")
    seed_idx = int(cfg.get("seed_idx", 0))
    is_baseline_ctrl = bool(cfg.get("is_baseline_ctrl", False))

    out_dir = f"/runs/dualref/{exp_name}"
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

    if window_mode == "sustained_only":
        fw0, fw1 = 160, 360  # [600, 2600]ms (strictly >= 600ms, zero cue VEP!)
        ew0, ew1 = 160, 210  # [600, 1100]ms (50 pts)
    else:
        fw0, fw1 = 100, 300  # [0, 2000]ms
        ew0, ew1 = 110, 160  # [100, 600]ms

    if is_baseline_ctrl:
        # Exact unnormalized raw CAR + post-crop CWT + single-scale oc=64/32 matching notebook!
        car_400 = raw_data
        car_tf = fast_gpu_cmor_5band(car_400, fw0, fw1, device, crop_before_cwt=True)
    else:
        # Leak-free Session-Scalar RMS Gain Normalization + Full-Epoch CWT + Dual CAR & Spherical-Spline CSD!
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

        car_tf = fast_gpu_cmor_5band(car_400, fw0, fw1, device, crop_before_cwt=False)
        csd_tf = fast_gpu_cmor_5band(csd_400, fw0, fw1, device, crop_before_cwt=False)
        csd_ts_f = csd_400[:, fw0:fw1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
        csd_ts_e = csd_400[:, ew0:ew1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]

    car_ts_f = car_400[:, fw0:fw1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    car_ts_e = car_400[:, ew0:ew1, :].transpose(2, 1, 0)[:, np.newaxis, :, :]

    AssembleTSFast, GuidedFusionFast = make_fast_dualref_models()

    def train_one_ref(ts_f_np, tf_f_np, ts_e_np, seed_val: int, mscale: bool, oc_e: int, ep_f: int):
        set_seed(seed_val)
        scaler = torch.amp.GradScaler("cuda")
        x_ts_tr = torch.tensor(ts_f_np[train_idx], dtype=torch.float16, device=device)
        x_ts_te = torch.tensor(ts_f_np[test_idx], dtype=torch.float16, device=device)
        x_tf_tr = torch.tensor(tf_f_np[train_idx], dtype=torch.float16, device=device)
        x_tf_te = torch.tensor(tf_f_np[test_idx], dtype=torch.float16, device=device)
        x_ea_tr = torch.tensor(ts_e_np[train_idx], dtype=torch.float16, device=device)
        x_ea_te = torch.tensor(ts_e_np[test_idx], dtype=torch.float16, device=device)
        y_tr_t = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
        n_tr = len(train_idx)

        ts_base = AssembleTSFast(seq_len=x_ts_tr.shape[2], oc=64, multiscale=mscale, use_maxp1=True, ceil_m=True, outer_res=False, shared_pe=False).to(device)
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
        fnet = GuidedFusionFast(ts_base, seq_len=x_ts_tr.shape[2], oc=64).to(device)
        opt2 = torch.optim.AdamW([p for p in fnet.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep_f)
        fnet.train()
        for _ in range(ep_f):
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

        ea_base = AssembleTSFast(seq_len=x_ea_tr.shape[2], oc=oc_e, multiscale=mscale, use_maxp1=False, ceil_m=False, outer_res=True, shared_pe=True).to(device)
        ea_clf = nn.Sequential(ea_base, nn.Flatten(1), nn.Linear(ea_base.t2 * oc_e, 26)).to(device)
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
        return lg_fus, lg_ear

    base_s = 1000 * sub_id + 100 * fold_idx + seed_idx
    y_te_t = torch.tensor(labels[test_idx], dtype=torch.long)

    if is_baseline_ctrl:
        lg_fus_car, lg_ear_car = train_one_ref(car_ts_f, car_tf, car_ts_e, base_s, mscale=False, oc_e=32, ep_f=5)
        comb = lg_fus_car + lg_ear_car
        np.savez_compressed(
            f"{out_dir}/{tag}_logits.npz",
            car_lg=comb.numpy().astype(np.float32),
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
            "car_1x": float((comb.argmax(1) == y_te_t).float().mean().item()),
            "csd_1x": 0.0,
            "dual_1x": float((comb.argmax(1) == y_te_t).float().mean().item()),
            "elapsed_sec": round(time.time() - t0, 1),
        }
    else:
        lg_fus_car, lg_ear_car = train_one_ref(car_ts_f, car_tf, car_ts_e, base_s, mscale=True, oc_e=48, ep_f=6)
        lg_fus_csd, lg_ear_csd = train_one_ref(csd_ts_f, csd_tf, csd_ts_e, base_s + 50, mscale=True, oc_e=48, ep_f=6)
        car_sum = lg_fus_car + lg_ear_car
        csd_sum = lg_fus_csd + lg_ear_csd
        dual_sum = car_sum + 0.85 * csd_sum

        np.savez_compressed(
            f"{out_dir}/{tag}_logits.npz",
            car_lg=car_sum.numpy().astype(np.float32),
            csd_lg=csd_sum.numpy().astype(np.float32),
            car_fus_lg=lg_fus_car.numpy().astype(np.float32),
            car_ear_lg=lg_ear_car.numpy().astype(np.float32),
            csd_fus_lg=lg_fus_csd.numpy().astype(np.float32),
            csd_ear_lg=lg_ear_csd.numpy().astype(np.float32),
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
            "car_1x": float((car_sum.argmax(1) == y_te_t).float().mean().item()),
            "csd_1x": float((csd_sum.argmax(1) == y_te_t).float().mean().item()),
            "dual_1x": float((dual_sum.argmax(1) == y_te_t).float().mean().item()),
            "elapsed_sec": round(time.time() - t0, 1),
        }

    with open(json_path, "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


@app.function(timeout=3600, volumes={"/runs": runs_vol})
def cloud_run(preset: str = "all_benchmarks"):
    jobs = []
    if preset == "all_benchmarks":
        # 1) DualRef-AssembleNet++ on exact notebook split (5 subjects x 5 seeds = 25 fast T4 jobs)
        for sid in [1, 2, 3, 4, 5]:
            for si in range(5):
                jobs.append(dict(exp_name="dr_notebook", sub_id=sid, split_mode="notebook", fold_idx=0, window_mode="full", seed_idx=si))
        # 2) Pure Cue-Independent Sustained Imagery [600, 2600]ms: Baseline (5x3=15) vs DualRef-AssembleNet++ (5x3=15)
        for sid in [1, 2, 3, 4, 5]:
            for si in range(3):
                jobs.append(dict(exp_name="base_sustained600", sub_id=sid, split_mode="notebook", fold_idx=0, window_mode="sustained_only", seed_idx=si, is_baseline_ctrl=True))
                jobs.append(dict(exp_name="dr_sustained600", sub_id=sid, split_mode="notebook", fold_idx=0, window_mode="sustained_only", seed_idx=si))
        # 3) Unseen-Day Cross-Session Generalization (Sessions 1-8 -> 9-10): Baseline (5x3=15) vs DualRef-AssembleNet++ (5x3=15)
        for sid in [1, 2, 3, 4, 5]:
            for si in range(3):
                jobs.append(dict(exp_name="base_xsess", sub_id=sid, split_mode="cross_session", fold_idx=0, window_mode="full", seed_idx=si, is_baseline_ctrl=True))
                jobs.append(dict(exp_name="dr_xsess", sub_id=sid, split_mode="cross_session", fold_idx=0, window_mode="full", seed_idx=si))
    elif preset == "cv10_dualref":
        # Full 10-Fold Stratified CV across all 5 subjects (50 folds x 3 seeds = 150 fast ~3-min T4 jobs)
        for fi in range(10):
            for sid in [1, 2, 3, 4, 5]:
                for si in range(3):
                    jobs.append(dict(exp_name="dr_cv10", sub_id=sid, split_mode="skf10", fold_idx=fi, window_mode="full", seed_idx=si))
    else:
        raise ValueError(f"Unknown preset: {preset}")

    return list(run_dualref_seed.map(jobs))


@app.local_entrypoint()
def main(preset: str = "all_benchmarks"):
    print(f"Launching DualRef-AssembleNet++ T4 jobs ({preset})...", flush=True)
    results = cloud_run.remote(preset)
    out_p = Path(__file__).resolve().parent / f"dualref_raw_{preset}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Completed {len(results)} seed jobs! Saved raw seed metrics to {out_p}", flush=True)
