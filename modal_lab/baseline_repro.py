"""Exact reproduction of ensemble_time_TF_long_short.ipynb baseline on Modal GPUs across all 5 subjects."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path

import modal

APP_NAME = "imgwriting-baseline-repro"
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

app = modal.App(APP_NAME, image=image)
data_vol = modal.Volume.from_name(DATA_VOL_NAME)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME)


def set_seed(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@app.function(
    gpu="any",
    timeout=1800,
    volumes={"/data": data_vol, "/runs": runs_vol},
)
def run_subject_baseline(sub_id: int, split_mode: str = "notebook", fold_idx: int = 0, n_ensemble: int = 5) -> dict:
    import numpy as np
    import pywt
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    npz_path = f"/data/modal_eeg_npz/sub{sub_id}.npz"
    if not os.path.exists(npz_path):
        npz_path = f"/data/sub{sub_id}.npz"
    d = np.load(npz_path)
    raw_data = d["data"].astype(np.float64)  # (24, 400, 7800), matching loadmat float64
    label = d["label"].astype(np.int64).reshape(-1, 1)  # (7800, 1), 0..25

    # Exact windows from ensemble_time_TF_long_short.ipynb:
    # data_full = raw_data[:, 100:300, :]  (0 to 2000ms)
    # data_early = raw_data[:, 110:160, :] (100 to 600ms)
    data_full = raw_data[:, 100:300, :]
    data_early = raw_data[:, 110:160, :]

    indices = np.arange(raw_data.shape[2])
    if split_mode == "notebook":
        train_idx, test_idx = train_test_split(
            indices, test_size=0.1, stratify=label[:, 0], random_state=42
        )
    elif split_mode == "skf10":
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        splits = list(skf.split(indices, label[:, 0]))
        train_idx, test_idx = splits[fold_idx]
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    # Exact Wavelet Transform from notebook
    fs = 100
    n_channels, n_times, n_trials = data_full.shape
    bands = [(1, 3), (3, 6), (6, 12), (12, 25), (25, 45)]
    freqs = 10 ** np.linspace(0.3, 1.6, 10)
    wavelet = "cmor1.5-1.0"
    center_freq = pywt.central_frequency(wavelet)
    scales = (center_freq * fs) / freqs

    data_spec = np.zeros((n_channels, len(bands), n_times, n_trials), dtype=np.float32)
    for i in range(n_channels):
        ch_data_t = data_full[i, :, :].T
        coefs, _ = pywt.cwt(ch_data_t, scales, wavelet, sampling_period=1 / fs)
        power = np.abs(coefs) ** 2
        for j, (fmin, fmax) in enumerate(bands):
            mask = (freqs >= fmin) & (freqs <= fmax)
            band_power = np.mean(power[mask, :, :], axis=0)
            data_spec[i, j, :, :] = band_power.T
        del coefs, power
        gc.collect()
    data_spec = np.log(data_spec + 1e-10)

    X_tf_full = data_spec.transpose(3, 1, 2, 0)
    X_ts_full = data_full.transpose(2, 1, 0)[:, np.newaxis, :, :].astype(np.float32)
    X_ts_early_full = data_early.transpose(2, 1, 0)[:, np.newaxis, :, :].astype(np.float32)

    t_tf_train = torch.tensor(X_tf_full[train_idx], dtype=torch.float32, device=device)
    t_ts_full_train = torch.tensor(X_ts_full[train_idx], dtype=torch.float32, device=device)
    t_y_train = torch.tensor(label[train_idx], dtype=torch.long, device=device)

    t_tf_test = torch.tensor(X_tf_full[test_idx], dtype=torch.float32, device=device)
    t_ts_full_test = torch.tensor(X_ts_full[test_idx], dtype=torch.float32, device=device)
    t_y_test = torch.tensor(label[test_idx], dtype=torch.long, device=device)

    t_ts_early_train = torch.tensor(X_ts_early_full[train_idx], dtype=torch.float32, device=device)
    t_ts_early_test = torch.tensor(X_ts_early_full[test_idx], dtype=torch.float32, device=device)

    batch_size = 512

    n_full_t = data_full.shape[1]

    class SelfAttention(nn.Module):
        def __init__(self, d_model, num_heads, dropout=0.0):
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            self.wq = nn.Linear(d_model, d_model)
            self.wk = nn.Linear(d_model, d_model)
            self.wv = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.dropout = nn.Dropout(dropout)
            self.scale = math.sqrt(self.head_dim)
            self.causal = True

        def forward(self, x1, x2, x3):
            b, seq_len, _ = x1.shape
            Q = self.wq(x1).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            K = self.wk(x2).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            V = self.wv(x3).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
            if self.causal:
                mask = torch.triu(torch.ones(seq_len, seq_len, device=x1.device), diagonal=1)
                scores = scores.masked_fill((1 - mask).view(1, 1, seq_len, seq_len).bool() == 0, float("-inf"))
            attn = self.dropout(F.softmax(scores, dim=-1))
            ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
            return self.out_proj(ctx + x3)

    class LearnedPositionalEmbedding(nn.Module):
        def __init__(self, d_model, max_len):
            super().__init__()
            self.pe = nn.Embedding(max_len, d_model)

        def forward(self, x):
            pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand(x.shape[0], -1)
            return x + self.pe(pos)

    class TF_conv1(nn.Module):
        def __init__(self):
            super().__init__()
            oc = 64
            k_sizes = (np.array([22, 16, 15, 13, 10, 6]) * 2)[:5]
            self.convs = nn.ModuleList(
                [nn.Conv2d(1, oc, kernel_size=(int(k), 1), padding="same") for k in k_sizes]
            )
            self.channel_projection = nn.Conv2d(oc * len(self.convs), oc, kernel_size=1)
            self.bn = nn.BatchNorm2d(oc)
            self.relu = nn.ELU()
            self.pool = nn.MaxPool2d((3, 1), ceil_mode=True)
            self.drp = nn.Dropout2d(0.3)
            self.lnorm = nn.LayerNorm([oc, math.ceil(n_full_t / 3), 24])

        def forward(self, x):
            outs = [conv(x[:, i : i + 1, :, :]) for i, conv in enumerate(self.convs)]
            x = self.channel_projection(torch.cat(outs, dim=1))
            return self.drp(self.lnorm(self.pool(self.relu(self.bn(x)))))

    class TF_conv2(nn.Module):
        def __init__(self):
            super().__init__()
            oc, k3 = 64, 7
            self.conv = nn.Conv2d(oc, oc, kernel_size=(k3, 24), padding=(3, 0))
            self.bn = nn.BatchNorm2d(oc)
            self.relu = nn.ELU()
            self.pool = nn.AvgPool2d((2, 1), ceil_mode=True)
            self.lnorm = nn.LayerNorm([oc, math.ceil(math.ceil(n_full_t / 3) / 2), 1])
            self.drp = nn.Dropout2d(0.3)

        def forward(self, x):
            return self.drp(self.lnorm(self.pool(self.relu(self.bn(self.conv(x))))))

    class TF_AssembleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = TF_conv1()
            self.pos_embedding = nn.ModuleList([LearnedPositionalEmbedding(64, 100) for _ in range(24)])
            self.att_list = nn.ModuleList([SelfAttention(64, 4) for _ in range(24)])
            self.conv2 = TF_conv2()

        def forward(self, x):
            x = self.conv1(x)
            x1 = torch.zeros_like(x)
            for jj in range(24):
                ebd = self.pos_embedding[jj](x[:, :, :, jj].permute(0, 2, 1))
                x1[:, :, :, jj] = self.att_list[jj](ebd, ebd, ebd).permute(0, 2, 1)
            return self.conv2(x1).squeeze(-1).permute(0, 2, 1)

    class TS_full_conv1(nn.Module):
        def __init__(self):
            super().__init__()
            oc = 64
            self.conv = nn.Conv2d(1, oc, kernel_size=(15, 1), padding=(7, 0))
            self.bn = nn.BatchNorm2d(oc)
            self.relu = nn.ELU()
            self.pool = nn.MaxPool2d((3, 1), ceil_mode=True)
            self.drp = nn.Dropout2d(0.3)
            self.lnorm = nn.LayerNorm([oc, math.ceil(n_full_t / 3), 24])

        def forward(self, x):
            return self.drp(self.lnorm(self.pool(self.relu(self.bn(self.conv(x))))))

    class TS_full_AssembleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = TS_full_conv1()
            self.pos_embedding = nn.ModuleList([LearnedPositionalEmbedding(64, 100) for _ in range(24)])
            self.att_list = nn.ModuleList([SelfAttention(64, 4) for _ in range(24)])
            self.conv2 = TF_conv2()

        def forward(self, x):
            x = self.conv1(x)
            x1 = torch.zeros_like(x)
            for jj in range(24):
                ebd = self.pos_embedding[jj](x[:, :, :, jj].permute(0, 2, 1))
                x1[:, :, :, jj] = self.att_list[jj](ebd, ebd, ebd).permute(0, 2, 1)
            return self.conv2(x1).squeeze(-1).permute(0, 2, 1)

    class TS_Classifier(nn.Module):
        def __init__(self, ts_net, num_classes=26):
            super().__init__()
            self.ts_net = ts_net
            feature_dim = math.ceil(math.ceil(n_full_t / 3) / 2) * 64
            self.fc = nn.Linear(feature_dim, num_classes)

        def forward(self, x):
            return self.fc(torch.flatten(self.ts_net(x), 1))

    class ImprovedFusedNet(nn.Module):
        def __init__(self, num_classes=26):
            super().__init__()
            self.tf_net = TF_AssembleNet()
            self.ts_net = TS_full_AssembleNet()
            self.cross_att_ts_tf = nn.MultiheadAttention(64, 4, batch_first=True, dropout=0.3)
            self.cross_att_tf_ts = nn.MultiheadAttention(64, 4, batch_first=True, dropout=0.3)
            feature_dim = math.ceil(math.ceil(n_full_t / 3) / 2) * 64
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim * 2, 1024),
                nn.LayerNorm(1024),
                nn.ELU(),
                nn.Dropout(0.5),
                nn.Linear(1024, num_classes),
            )

        def forward(self, x_tf, x_ts):
            feat_tf = self.tf_net(x_tf)
            feat_ts = self.ts_net(x_ts)
            tf_att, _ = self.cross_att_tf_ts(query=feat_tf, key=feat_ts, value=feat_ts)
            ts_att, _ = self.cross_att_ts_tf(query=feat_ts, key=feat_tf, value=feat_tf)
            fused = torch.cat((torch.flatten(feat_tf + tf_att, 1), torch.flatten(feat_ts + ts_att, 1)), dim=1)
            return self.classifier(fused)

    class EarlyTS_conv1(nn.Module):
        def __init__(self):
            super().__init__()
            oc = 32
            self.conv = nn.Conv2d(1, oc, kernel_size=(15, 1), padding=(7, 0))
            self.bn = nn.BatchNorm2d(oc)
            self.relu = nn.ELU()
            self.pool = nn.AvgPool2d((3, 1))
            self.drp = nn.Dropout2d(0.3)
            self.lnorm = nn.LayerNorm([oc, 50 // 3, 24])

        def forward(self, x):
            return self.drp(self.lnorm(self.pool(self.relu(self.bn(self.conv(x))))))

    class EarlyTS_conv2(nn.Module):
        def __init__(self):
            super().__init__()
            oc = 32
            self.conv = nn.Conv2d(oc, oc, kernel_size=(7, 24), padding=(3, 0))
            self.bn = nn.BatchNorm2d(oc)
            self.relu = nn.ELU()
            self.pool = nn.AvgPool2d((2, 1))
            self.lnorm = nn.LayerNorm([oc, 50 // 3 // 2, 1])
            self.drp = nn.Dropout2d(0.3)

        def forward(self, x):
            return self.drp(self.lnorm(self.pool(self.relu(self.bn(self.conv(x))))))

    class EarlyTS_AssembleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = EarlyTS_conv1()
            self.pos_embedding = LearnedPositionalEmbedding(32, 50 // 3)
            self.att_list = nn.ModuleList([SelfAttention(32, 4) for _ in range(24)])
            self.conv2 = EarlyTS_conv2()
            self.linear = nn.Linear((50 // 3 // 2) * 32, 26)

        def forward(self, x):
            x = self.conv1(x)
            x0 = x
            x1 = torch.zeros_like(x)
            for jj in range(24):
                ebd = self.pos_embedding(x[:, :, :, jj].permute(0, 2, 1))
                x1[:, :, :, jj] = self.att_list[jj](ebd, ebd, ebd).permute(0, 2, 1)
            return self.linear(torch.flatten(self.conv2(x1 + x0), 1))

    EPOCHS_FUSION = 5
    EPOCHS_EARLY_TS = 30

    fusion_ensemble_logits = []
    early_ts_ensemble_logits = []
    ts_full_accs = []
    fusion_accs = []
    early_accs = []
    member_combined_accs = []

    y_true_cpu = t_y_test[:, 0].cpu()

    for i in range(n_ensemble):
        set_seed(1000 * sub_id + 100 * fold_idx + i)
        loader_train_fusion = DataLoader(
            TensorDataset(t_tf_train, t_ts_full_train, t_y_train), batch_size=batch_size, shuffle=True
        )
        loader_test_fusion = DataLoader(
            TensorDataset(t_tf_test, t_ts_full_test, t_y_test), batch_size=batch_size, shuffle=False
        )
        loader_train_early = DataLoader(
            TensorDataset(t_ts_early_train, t_y_train), batch_size=batch_size, shuffle=True
        )
        loader_test_early = DataLoader(
            TensorDataset(t_ts_early_test, t_y_test), batch_size=batch_size, shuffle=False
        )

        criterion = nn.CrossEntropyLoss()

        # 1. Full TS
        ts_base_net = TS_full_AssembleNet().to(device)
        ts_classifier = TS_Classifier(ts_base_net).to(device)
        opt_ts = torch.optim.AdamW(ts_classifier.parameters(), lr=0.0005)
        ts_classifier.train()
        for _ in range(EPOCHS_EARLY_TS):
            for _, x_ts, y in loader_train_fusion:
                opt_ts.zero_grad()
                loss = criterion(ts_classifier(x_ts), y[:, 0])
                loss.backward()
                opt_ts.step()

        ts_classifier.eval()
        ts_logits = []
        with torch.no_grad():
            for _, x_ts, _ in loader_test_fusion:
                ts_logits.append(ts_classifier(x_ts).cpu())
        ts_logits_t = torch.cat(ts_logits, dim=0)
        ts_acc = (ts_logits_t.argmax(1) == y_true_cpu).float().mean().item()
        ts_full_accs.append(ts_acc)

        # 2. Fusion
        fusion_model = ImprovedFusedNet().to(device)
        fusion_model.ts_net.load_state_dict(ts_base_net.state_dict())
        for p in fusion_model.ts_net.parameters():
            p.requires_grad = False
        opt_fus = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, fusion_model.parameters()), lr=0.0005, weight_decay=1e-4
        )
        sched_fus = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fus, T_max=EPOCHS_FUSION)
        fusion_model.train()
        for _ in range(EPOCHS_FUSION):
            for x_tf, x_ts, y in loader_train_fusion:
                opt_fus.zero_grad()
                loss = criterion(fusion_model(x_tf, x_ts), y[:, 0])
                loss.backward()
                opt_fus.step()
            sched_fus.step()

        fusion_model.eval()
        fus_logits = []
        with torch.no_grad():
            for x_tf, x_ts, _ in loader_test_fusion:
                fus_logits.append(fusion_model(x_tf, x_ts).cpu())
        fus_logits_t = torch.cat(fus_logits, dim=0)
        fus_acc = (fus_logits_t.argmax(1) == y_true_cpu).float().mean().item()
        fusion_accs.append(fus_acc)
        fusion_ensemble_logits.append(fus_logits_t)

        # 3. Early TS
        early_model = EarlyTS_AssembleNet().to(device)
        opt_early = torch.optim.AdamW(early_model.parameters(), lr=0.0005)
        early_model.train()
        for _ in range(EPOCHS_EARLY_TS):
            for x, y in loader_train_early:
                opt_early.zero_grad()
                loss = criterion(early_model(x), y[:, 0])
                loss.backward()
                opt_early.step()

        early_model.eval()
        early_logits = []
        with torch.no_grad():
            for x, _ in loader_test_early:
                early_logits.append(early_model(x).cpu())
        early_logits_t = torch.cat(early_logits, dim=0)
        early_acc = (early_logits_t.argmax(1) == y_true_cpu).float().mean().item()
        early_accs.append(early_acc)
        early_ts_ensemble_logits.append(early_logits_t)

        comb_acc = ((fus_logits_t + early_logits_t).argmax(1) == y_true_cpu).float().mean().item()
        member_combined_accs.append(comb_acc)

    avg_fus = torch.stack(fusion_ensemble_logits).mean(0)
    avg_early = torch.stack(early_ts_ensemble_logits).mean(0)
    ens_fus_acc = (avg_fus.argmax(1) == y_true_cpu).float().mean().item()
    ens_early_acc = (avg_early.argmax(1) == y_true_cpu).float().mean().item()
    ens_comb_acc = ((avg_fus + avg_early).argmax(1) == y_true_cpu).float().mean().item()

    # Top-3 and Top-5 accuracy
    probs = F.softmax(avg_fus + avg_early, dim=-1)
    top3_acc = (probs.topk(3, dim=-1).indices == y_true_cpu.unsqueeze(1)).any(dim=1).float().mean().item()
    top5_acc = (probs.topk(5, dim=-1).indices == y_true_cpu.unsqueeze(1)).any(dim=1).float().mean().item()

    res = {
        "sub_id": sub_id,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "n_ensemble": n_ensemble,
        "ts_full_mean": float(np.mean(ts_full_accs)),
        "fusion_single_mean": float(np.mean(fusion_accs)),
        "early_single_mean": float(np.mean(early_accs)),
        "combined_single_mean": float(np.mean(member_combined_accs)),
        "combined_single_std": float(np.std(member_combined_accs)),
        "fusion_ens_acc": ens_fus_acc,
        "early_ens_acc": ens_early_acc,
        "final_combined_ens_acc": ens_comb_acc,
        "top3_acc": top3_acc,
        "top5_acc": top5_acc,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    os.makedirs("/runs/baseline", exist_ok=True)
    with open(f"/runs/baseline/sub{sub_id}_{split_mode}_f{fold_idx}.json", "w") as f:
        json.dump(res, f, indent=2)
    runs_vol.commit()
    return res


@app.local_entrypoint()
def main(split_mode: str = "notebook", fold_idx: int = 0, n_ensemble: int = 5):
    subjects = [1, 2, 3, 4, 5]
    print(f"Launching baseline reproduction on Modal across subjects {subjects} (split={split_mode}, fold={fold_idx})...", flush=True)
    results = list(
        run_subject_baseline.map(
            subjects,
            kwargs={"split_mode": split_mode, "fold_idx": fold_idx, "n_ensemble": n_ensemble},
        )
    )
    print("\n=== BASELINE REPRODUCTION SUMMARY ===")
    for r in results:
        print(
            f"Sub {r['sub_id']}: TS_full={r['ts_full_mean']*100:.2f}% | "
            f"Fusion_1x={r['fusion_single_mean']*100:.2f}% (5x={r['fusion_ens_acc']*100:.2f}%) | "
            f"Early_1x={r['early_single_mean']*100:.2f}% (5x={r['early_ens_acc']*100:.2f}%) | "
            f"Comb_1x={r['combined_single_mean']*100:.2f}%±{r['combined_single_std']*100:.2f}% | "
            f"FINAL_5x_ENS={r['final_combined_ens_acc']*100:.2f}% (Top3={r['top3_acc']*100:.2f}%, Top5={r['top5_acc']*100:.2f}%) "
            f"[{r['elapsed_sec']}s]"
        )
    mean_5x = sum(r["final_combined_ens_acc"] for r in results) / len(results)
    mean_1x = sum(r["combined_single_mean"] for r in results) / len(results)
    print(f"5-Subject Mean: 1x={mean_1x*100:.2f}% | 5x Ensemble={mean_5x*100:.2f}%")
    out_local = Path(__file__).resolve().parent / f"baseline_results_{split_mode}_f{fold_idx}.json"
    out_local.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved local summary to {out_local}")
