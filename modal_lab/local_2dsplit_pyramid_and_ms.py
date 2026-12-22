"""Local RTX 4070 Ti zero-cost runner for the exact 2D Colab Split (`stratify=labels.reshape(-1, 1)`):
1) Independent `CAR-64++` Multi-Resolution Temporal Pyramid branch (Full-Epoch GPU Morlet CWT without boundary crop +
   dedicated 150 ms `k=15, oc=64/32` stroke-scale AssembleNet++ with fast symmetric odd TF kernels, 5 seeds per subject).
2) Leak-Free 5-Subject Spatial-Adapter Transfer (`Stream C`, `MS-AssembleNet++`, 35,100 pooled training trials strictly from
   each subject's 2D-stratified `train_idx`, zero test-set leakage, 3 seeds across all 5 subjects).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import pathlib
import random
import sys
import time

import numpy as np
from scipy.special import log_softmax
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import colab_2dsplit_runner as cr
import multisubject_transfer as mst


def train_car64_plus_subject(sub_id: int, npz_path: pathlib.Path, out_dir: pathlib.Path, device: torch.device, n_ens: int = 5) -> dict:
    out_npz = out_dir / f"sub{sub_id}_colab2d_car64_logits.npz"
    if out_npz.exists():
        z = np.load(out_npz)
        acc_5x = float((z["car64_ens_lg"].argmax(1) == z["y_true"]).mean())
        print(f"[CAR-64++ Sub {sub_id}] Already cached: 5x={acc_5x*100:.2f}%", flush=True)
        return {"sub_id": sub_id, "car64_5x": acc_5x}

    t0 = time.time()
    d = np.load(npz_path)
    raw_data = d["data"].astype(np.float32)
    labels = d["label"].astype(np.int64)

    indices = np.arange(raw_data.shape[2])
    train_idx, test_idx = train_test_split(indices, test_size=0.1, stratify=labels.reshape(-1, 1), random_state=42)
    y_te_np = labels[test_idx]

    # Improved Full-Epoch Morlet CWT (eliminates boundary cone-of-influence distortion!)
    tf_f = cr.fast_gpu_cmor_5band(raw_data, 100, 300, device, crop_before_cwt=False)
    ts_f = raw_data[:, 100:300, :].transpose(2, 1, 0)[:, np.newaxis, :, :]
    ts_e = raw_data[:, 110:160, :].transpose(2, 1, 0)[:, np.newaxis, :, :]

    t_tf_tr = torch.tensor(tf_f[train_idx], dtype=torch.float16, device=device)
    t_tf_te = torch.tensor(tf_f[test_idx], dtype=torch.float16, device=device)
    t_ts_tr = torch.tensor(ts_f[train_idx], dtype=torch.float16, device=device)
    t_ts_te = torch.tensor(ts_f[test_idx], dtype=torch.float16, device=device)
    t_ea_tr = torch.tensor(ts_e[train_idx], dtype=torch.float16, device=device)
    t_ea_te = torch.tensor(ts_e[test_idx], dtype=torch.float16, device=device)
    t_y_tr = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    del raw_data, tf_f, ts_f, ts_e
    gc.collect()

    n_tr = len(train_idx)
    batch_size = 256
    seed_base = 5000 * sub_id
    fus_list, ear_list, comb_1x = [], [], []

    for i in range(n_ens):
        cr.set_seed(seed_base + i)
        scaler = torch.amp.GradScaler("cuda")

        # 1. Full TS (k=15 dedicated 150ms stroke scale, oc=64)
        ts_base = cr.ConfigurableTSNet(t_ts_tr.shape[2], oc=64, multiscale=False, use_maxp1=True, ceil_m=True, outer_res=False, shared_pe=False).to(device)
        ts_clf = nn.Sequential(ts_base, nn.Flatten(1), nn.Linear(ts_base.t2 * 64, 26)).to(device)
        opt1 = torch.optim.AdamW(ts_clf.parameters(), lr=5e-4)
        ts_clf.train()
        for _ in range(30):
            pm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, batch_size):
                idx = pm[b0 : b0 + batch_size]
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(ts_clf(t_ts_tr[idx]), t_y_tr[idx])
                scaler.scale(loss).backward()
                scaler.step(opt1)
                scaler.update()

        # 2. Guided Fusion with fast symmetric odd TF kernels ([45, 33, 31, 27, 21])
        for p in ts_base.parameters():
            p.requires_grad_(False)
        fnet = cr.GuidedFusedNet(ts_base, seq_len=t_ts_tr.shape[2], oc=64, fast_odd_kernels=True).to(device)
        opt2 = torch.optim.AdamW([p for p in fnet.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=5)
        fnet.train()
        for _ in range(5):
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
        fus_list.append(lg_fus)

        # 3. Early TS (oc=32)
        ea_base = cr.ConfigurableTSNet(t_ea_tr.shape[2], oc=32, multiscale=False, use_maxp1=False, ceil_m=False, outer_res=True, shared_pe=True).to(device)
        ea_clf = nn.Sequential(ea_base, nn.Flatten(1), nn.Linear(ea_base.t2 * 32, 26)).to(device)
        opt3 = torch.optim.AdamW(ea_clf.parameters(), lr=5e-4)
        ea_clf.train()
        for _ in range(30):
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
        ear_list.append(lg_ear)
        comb_1x.append(float(((lg_fus + lg_ear).argmax(1) == y_te_np).mean()))
        del ts_base, ts_clf, fnet, ea_base, ea_clf, opt1, opt2, opt3
        torch.cuda.empty_cache()

    del t_tf_tr, t_tf_te, t_ts_tr, t_ts_te, t_ea_tr, t_ea_te
    torch.cuda.empty_cache()

    fus_arr = np.stack(fus_list, axis=0).astype(np.float32)
    ear_arr = np.stack(ear_list, axis=0).astype(np.float32)
    seed_comb = (fus_arr + ear_arr).astype(np.float32)
    ens_comb = (fus_arr.mean(0) + ear_arr.mean(0)).astype(np.float32)
    acc_1x = float(np.mean(comb_1x))
    acc_5x = float((ens_comb.argmax(1) == y_te_np).mean())

    np.savez_compressed(
        out_npz,
        y_true=y_te_np.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        car64_seed_lg=seed_comb,
        car64_ens_lg=ens_comb,
    )
    print(f"[CAR-64++ Sub {sub_id}] 1x={acc_1x*100:.2f}% | 5x={acc_5x*100:.2f}% [{time.time()-t0:.1f}s]", flush=True)
    return {"sub_id": sub_id, "car64_1x": acc_1x, "car64_5x": acc_5x}


def run_multisubject_2d(npz_dir: pathlib.Path, out_dir: pathlib.Path, device: torch.device, n_seeds: int = 3) -> list[dict]:
    if all((out_dir / f"sub{sid}_colab2d_ms_logits.npz").exists() for sid in [1, 2, 3, 4, 5]):
        print("[MS-AssembleNet++] All 5 subject MS logits already cached!", flush=True)
        return json.loads((out_dir / "ms_colab2d_summary.json").read_text(encoding="utf-8"))

    t_ext = time.time()
    print("\n=== Extracting Leak-Free 5-Subject Features on Exact 2D Colab Split ===", flush=True)
    sub_tr, sub_te, y_tr_d, y_te_d, te_idx_d = {}, {}, {}, {}, {}
    for sid in [1, 2, 3, 4, 5]:
        d = np.load(npz_dir / f"sub{sid}.npz")
        labels = d["label"].astype(np.int64)
        sessions = d["session"].astype(np.int64)
        indices = np.arange(len(labels))
        tr_i, te_i = train_test_split(indices, test_size=0.1, stratify=labels.reshape(-1, 1), random_state=42)

        existing = out_dir / f"sub{sid}_colab2d_logits.npz"
        if existing.exists():
            ex_te = np.load(existing)["test_idx"]
            assert np.array_equal(te_i, ex_te), f"Split mismatch on Subject {sid}!"

        feats = mst.extract_sub_features(d["data"], sessions, tr_i, device, window_mode="full")
        s0 = sid - 1
        sub_tr[s0] = {
            "ts_full": feats["ts_full"][tr_i].to(torch.float16),
            "ts_early": feats["ts_early"][tr_i].to(torch.float16),
        }
        sub_te[s0] = {
            "ts_full": feats["ts_full"][te_i].to(torch.float16),
            "ts_early": feats["ts_early"][te_i].to(torch.float16),
        }
        torch.save(
            {
                "tf_tr": feats["tf_full"][tr_i].to(torch.float16),
                "tf_te": feats["tf_full"][te_i].to(torch.float16),
            },
            out_dir / f"_tmp_ms_tf_sub{sid}.pt",
        )
        y_tr_d[s0] = torch.from_numpy(labels[tr_i])
        y_te_d[s0] = torch.from_numpy(labels[te_i])
        te_idx_d[s0] = te_i
        del feats, d
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Extracted 5 subjects (35,100 train / 3,900 held-out test trials) in {time.time()-t_ext:.1f}s", flush=True)

    MSAssembleTS, MSGuidedFusion = mst.make_ms_models()
    T_full = sub_tr[0]["ts_full"].shape[2]
    T_early = sub_tr[0]["ts_early"].shape[2]
    n_per_sub = len(y_tr_d[0])
    batch_size = 128

    per_sub_seed_lps = {sid: [] for sid in [1, 2, 3, 4, 5]}
    summaries = []

    for seed_idx in range(n_seeds):
        t_s = time.time()
        mst.set_seed(8000 + seed_idx)

        def pretrain_and_finetune_ts(key_ts: str, in_v: int, seq_l: int, oc: int, p1: int, p2: int, pre_ep: int, ft_ep: int):
            net = MSAssembleTS(in_views=in_v, seq_len=seq_l, oc=oc, pool1=p1, pool2=p2).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pre_ep, eta_min=5e-5)
            scaler = torch.amp.GradScaler("cuda")
            for _ in range(pre_ep):
                net.train()
                perms = {s: torch.randperm(n_per_sub) for s in range(5)}
                blocks = [(s, b0) for s in range(5) for b0 in range(0, n_per_sub, batch_size)]
                random.shuffle(blocks)
                for s, b0 in blocks:
                    idx = perms[s][b0 : b0 + batch_size]
                    xb = sub_tr[s][key_ts][idx].to(device=device, dtype=torch.float32)
                    yb = y_tr_d[s][idx].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        if random.random() < 0.4:
                            lam = max(0.5, float(np.random.beta(0.2, 0.2)))
                            pm = torch.randperm(len(yb), device=device)
                            xb_m = lam * xb + (1.0 - lam) * xb[pm]
                            lg, _ = net(xb_m, s)
                            loss = lam * F.cross_entropy(lg, yb, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(lg, yb[pm], label_smoothing=0.03)
                        else:
                            lg, _ = net(xb, s)
                            loss = F.cross_entropy(lg, yb, label_smoothing=0.03)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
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
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    p_lg = torch.cat([sub_net(gte[b0 : b0 + 256].float(), s)[0].float().cpu() for b0 in range(0, len(gte), 256)], 0)
                pre_accs[s] = (p_lg.argmax(1) == y_te_d[s]).float().mean().item()

                opt_s = torch.optim.AdamW(sub_net.parameters(), lr=3.5e-4, weight_decay=2e-2)
                sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=ft_ep, eta_min=1e-5)
                sc_s = torch.amp.GradScaler("cuda")
                for _ in range(ft_ep):
                    sub_net.train()
                    pm = torch.randperm(len(ytr), device=device)
                    for b0 in range(0, len(ytr), batch_size):
                        idx = pm[b0 : b0 + batch_size]
                        opt_s.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lg, _ = sub_net(gtr[idx].float(), s)
                            loss = F.cross_entropy(lg, ytr[idx], label_smoothing=0.03)
                        sc_s.scale(loss).backward()
                        sc_s.unscale_(opt_s)
                        torch.nn.utils.clip_grad_norm_(sub_net.parameters(), 1.0)
                        sc_s.step(opt_s)
                        sc_s.update()
                    sch_s.step()
                sub_net.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    f_lg = torch.cat([sub_net(gte[b0 : b0 + 256].float(), s)[0].float().cpu() for b0 in range(0, len(gte), 256)], 0)
                ft_logits[s] = f_lg
                ft_nets[s] = sub_net.cpu()
                del gtr, gte
                torch.cuda.empty_cache()
            return ft_nets, ft_logits, pre_accs

        ft_ts_nets, lg_ts_full, pre_ts_accs = pretrain_and_finetune_ts("ts_full", 7, T_full, 64, 3, 2, pre_ep=24, ft_ep=22)
        _, lg_ts_early, _ = pretrain_and_finetune_ts("ts_early", 3, T_early, 48, 2, 2, pre_ep=24, ft_ep=20)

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
            sc_f = torch.amp.GradScaler("cuda")

            tf_pack = torch.load(out_dir / f"_tmp_ms_tf_sub{sid}.pt", weights_only=True)
            gtr_ts = sub_tr[s]["ts_full"].to(device)
            gtr_tf = tf_pack["tf_tr"].to(device)
            gte_ts = sub_te[s]["ts_full"].to(device)
            gte_tf = tf_pack["tf_te"].to(device)
            del tf_pack
            ytr = y_tr_d[s].to(device)

            for _ in range(22):
                fnet.train()
                ts_teacher.eval()
                pm = torch.randperm(len(ytr), device=device)
                for b0 in range(0, len(ytr), batch_size):
                    idx = pm[b0 : b0 + batch_size]
                    opt_f.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out, aux = fnet(gtr_ts[idx].float(), gtr_tf[idx].float(), s)
                        loss = F.cross_entropy(out, ytr[idx], label_smoothing=0.03) + 0.25 * F.cross_entropy(aux, ytr[idx], label_smoothing=0.03)
                    sc_f.scale(loss).backward()
                    sc_f.unscale_(opt_f)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    sc_f.step(opt_f)
                    sc_f.update()
                sch_f.step()

            fnet.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                fus_lg = torch.cat(
                    [fnet(gte_ts[b0 : b0 + 256].float(), gte_tf[b0 : b0 + 256].float(), s)[0].float().cpu() for b0 in range(0, len(gte_ts), 256)], 0
                )
            comb_lp = F.log_softmax(fus_lg, dim=-1) + 0.85 * F.log_softmax(lg_ts_early[s], dim=-1)
            comb_lp = F.log_softmax(comb_lp, dim=-1)
            yte_c = y_te_d[s]

            per_sub_seed_lps[sid].append(comb_lp.numpy().astype(np.float32))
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

        s_msg = " | ".join(f"S{k}={per_sub[k]['combined_acc']*100:.2f}%" for k in [1, 2, 3, 4, 5])
        mean_acc = sum(v["combined_acc"] for v in per_sub.values()) / 5.0
        print(f"[MS Seed {seed_idx+1}/{n_seeds}] Mean={mean_acc*100:.2f}% ({time.time()-t_s:.1f}s) || {s_msg}", flush=True)
        summaries.append({"seed_idx": seed_idx, "mean_combined_acc": mean_acc, "per_subject": per_sub, "elapsed_sec": round(time.time() - t_s, 1)})

    for sid in [1, 2, 3, 4, 5]:
        tmp_p = out_dir / f"_tmp_ms_tf_sub{sid}.pt"
        if tmp_p.exists():
            tmp_p.unlink()
        s0 = sid - 1
        arr = np.stack(per_sub_seed_lps[sid], axis=0).astype(np.float32)
        ens_lp = log_softmax(np.mean([log_softmax(x.astype(np.float64), axis=-1) for x in arr], axis=0), axis=-1).astype(np.float32)
        acc_ens = float((ens_lp.argmax(1) == y_te_d[s0].numpy()).mean())
        print(f"==> [MS-AssembleNet++ Sub {sid} {n_seeds}x Ensemble] Acc={acc_ens*100:.2f}%", flush=True)
        np.savez_compressed(
            out_dir / f"sub{sid}_colab2d_ms_logits.npz",
            y_true=y_te_d[s0].numpy().astype(np.int64),
            test_idx=te_idx_d[s0].astype(np.int64),
            ms_seed_lp=arr,
            ms_ens_lp=ens_lp,
        )

    (out_dir / "ms_colab2d_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Run CAR-64++ Pyramid branch and 5-Subject Spatial-Adapter Transfer on 2D Colab split")
    parser.add_argument("--npz-dir", type=str, default="./mat", help="Directory containing sub1.npz..sub5.npz")
    parser.add_argument("--out-dir", type=str, default=str(HERE / "outputs" / "colab_2d_sync"), help="Output directory for saved logits")
    args = parser.parse_args()
    npz_dir = pathlib.Path(args.npz_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== Phase 1: Independent CAR-64++ Full-Epoch CWT Pyramid Branch (5 subjects x 5 seeds) ===", flush=True)
    for sid in [1, 2, 3, 4, 5]:
        train_car64_plus_subject(sid, npz_dir / f"sub{sid}.npz", out_dir, device, n_ens=5)

    print("\n=== Phase 2: Leak-Free 5-Subject Spatial-Adapter Transfer (35,100 train trials, 3 seeds) ===", flush=True)
    run_multisubject_2d(npz_dir, out_dir, device, n_seeds=3)


if __name__ == "__main__":
    main()
