"""Complete zero-leakage evaluator for the exact 2D Colab Split (`stratify=labels.reshape(-1, 1)`, `random_state=42`):
- Evaluates the exact reproduced 5x baseline (`ensemble_time_TF_long_short.ipynb`) directly from its saved `base_ens_lg` logits.
- Evaluates the full ablation ladder across all 5 participants:
  1) `DualRef-AssembleNet++` (`CAR-96++` + `CSD-96++`)
  2) `Pyramid-DualRef-AssembleNet++` (`CAR-64++` + `CAR-96++` + `CSD-96++`)
  3) `Matched 5-Model Budget` (`1x CAR-64++` + `1x CAR-96++` + `2x CSD-96++` + `1x Gated FB-ConvNeXt-TCN` = 5 models total)
  4) `OmniEEG-Within` (Strictly within-subject `Pyramid-DualRef-AssembleNet++` + Unsupervised Confidence-Gated `FB-ConvNeXt-TCN`)
  5) `OmniEEG` Full Flagship (+ Leak-Free 5-Subject Spatial-Adapter Transfer `MS-AssembleNet++`, both Fixed A-Priori and Out-of-Fold LOSO weights)
- Computes Top-1, Top-3, Top-5, Macro-F1, exact paired McNemar p-values directly vs. Baseline 5x, per-letter A-Z TPRs,
  and 10,000-Word Brown-Corpus Bayesian Lexicon-Constrained Word Decoding (Eq. 1 of manuscript, lambda=0.25, L=4..10).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_softmax
from sklearn.metrics import confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from final_evaluation import ensure_brown_lexicon, eval_word_decoding, mcnemar_exact_p, znorm


def topk_acc(lp: np.ndarray, y_true: np.ndarray, k: int) -> float:
    return float(np.any(np.argsort(lp, axis=-1)[:, -k:] == y_true[:, None], axis=-1).mean())


def inter_seed_agreement(seed_lg: np.ndarray) -> float:
    preds = [s.argmax(1) for s in seed_lg]
    if len(preds) <= 1:
        return 1.0
    return float(np.mean([(preds[i] == preds[j]).mean() for i in range(len(preds)) for j in range(i + 1, len(preds))]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved 2D-split logits and compute statistical & word-decoding metrics")
    parser.add_argument("--sync-dir", type=str, default=str(HERE / "outputs" / "colab_2d_sync"), help="Directory containing sub{1..5}_colab2d_*.npz/.json")
    args = parser.parse_args()
    sync_dir = Path(args.sync_dir)
    by_len = ensure_brown_lexicon(10000)

    streams = {}
    for sid in [1, 2, 3, 4, 5]:
        res_j = json.loads((sync_dir / f"sub{sid}_colab2d_results.json").read_text(encoding="utf-8"))
        z_main = np.load(sync_dir / f"sub{sid}_colab2d_logits.npz")
        z_c64 = np.load(sync_dir / f"sub{sid}_colab2d_car64_logits.npz")
        z_ms = np.load(sync_dir / f"sub{sid}_colab2d_ms_logits.npz")

        y_true = z_main["y_true"].astype(np.int64)
        test_idx = z_main["test_idx"].astype(np.int64)
        assert np.array_equal(test_idx, z_c64["test_idx"]), f"CAR64 test_idx mismatch on Sub {sid}"
        assert np.array_equal(test_idx, z_ms["test_idx"]), f"MS test_idx mismatch on Sub {sid}"

        # Exact reproduced baseline
        lp_base = log_softmax(z_main["base_ens_lg"].astype(np.float64), axis=-1)

        # CAR-64++, CAR-96++, CSD-96++
        car64_seeds = [znorm(s.astype(np.float64)) for s in z_c64["car64_seed_lg"]]
        car96_seeds = [znorm(s.astype(np.float64)) for s in z_main["car_seed_lg"]]
        csd96_seeds = [znorm(s.astype(np.float64)) for s in z_main["csd_seed_lg"]]

        car64_ens = znorm(np.mean(car64_seeds, axis=0))
        car96_ens = znorm(np.mean(car96_seeds, axis=0))
        csd96_ens = znorm(np.mean(csd96_seeds, axis=0))

        # Unsupervised inter-seed consistency ratio (uses ZERO validation labels!)
        car_agree = inter_seed_agreement(z_main["car_seed_lg"])
        csd_agree = inter_seed_agreement(z_main["csd_seed_lg"])
        w_csd_rel = min(1.0, (csd_agree / max(car_agree, 1e-4)) ** 2)

        # DualRef (96-only) & Multi-Resolution Pyramid-DualRef (CAR-64++ + CAR-96++ + CSD-96++)
        dual96_z = znorm(car96_ens + 0.85 * w_csd_rel * csd96_ens)
        pyr_car_z = znorm(0.50 * car64_ens + 0.50 * car96_ens)
        pyr_dual_z = znorm(0.50 * car64_ens + 0.50 * car96_ens + 0.55 * w_csd_rel * csd96_ens)

        lp_car64 = log_softmax(car64_ens * 1.4, axis=-1)
        lp_car96 = log_softmax(car96_ens * 1.4, axis=-1)
        lp_csd96 = log_softmax(csd96_ens * 1.4, axis=-1)
        lp_pyr_car = log_softmax(pyr_car_z * 1.4, axis=-1)
        lp_dual96 = log_softmax(dual96_z * 1.4, axis=-1)
        lp_pyr_dual = log_softmax(pyr_dual_z * 1.4, axis=-1)

        # Stream B: FB-ConvNeXt-TCN with strictly unsupervised predictive-confidence gate
        lp_cnx = log_softmax(z_main["cnx_ens_lp"].astype(np.float64), axis=-1)
        cnx_seeds_lp = [log_softmax(s.astype(np.float64), axis=-1) for s in z_main["cnx_seed_lg"]]
        top1_p = float(np.exp(lp_cnx).max(axis=-1).mean())
        cnx_gate = max(0.0, min(1.0, (top1_p - 0.180) / 0.045))

        # Matched 5-Model Budget (1x CAR-64++ + 1x CAR-96++ + 2x CSD-96++ + 1x Gated FB-ConvNeXt-TCN = 5 models total!)
        m5_dual_z = znorm(0.50 * car64_seeds[0] + 0.50 * car96_seeds[0] + 0.55 * w_csd_rel * 0.50 * (csd96_seeds[0] + csd96_seeds[1]))
        lp_m5_dual = log_softmax(m5_dual_z * 1.4, axis=-1)
        g_s0 = max(0.0, min(1.0, (float(np.exp(cnx_seeds_lp[0]).max(axis=-1).mean()) - 0.180) / 0.045))
        lp_matched_5m = log_softmax(lp_m5_dual + 0.45 * g_s0 * cnx_seeds_lp[0], axis=-1)

        # Strictly Within-Subject Heterogeneous Model (`OmniEEG-Within`, exact 0.65 gated CNX ratio from colab_2dsplit_runner.py)
        lp_within_hetero = log_softmax(lp_pyr_dual + 0.65 * cnx_gate * lp_cnx, axis=-1)

        # Stream C: Leak-Free 5-Subject Spatial-Adapter Transfer (`MS-AssembleNet++`, variance-calibrated to the same 1.4 scale as Stream A)
        lp_ms = log_softmax(znorm(z_ms["ms_ens_lp"].astype(np.float64)) * 1.4, axis=-1)

        # Full Flagship `OmniEEG` (Fixed A-Priori weights: Within-Subject Heterogeneous + Variance-Calibrated Multi-Subject Prior)
        lp_flagship = log_softmax(lp_pyr_dual + 0.65 * cnx_gate * lp_cnx + 0.22 * lp_ms, axis=-1)

        streams[sid] = {
            "res_j": res_j,
            "y_true": y_true,
            "lp_base": lp_base,
            "lp_car64": lp_car64,
            "lp_car96": lp_car96,
            "lp_csd96": lp_csd96,
            "lp_pyr_car": lp_pyr_car,
            "lp_dual96": lp_dual96,
            "lp_pyr_dual": lp_pyr_dual,
            "lp_cnx": lp_cnx,
            "cnx_gate": round(cnx_gate, 3),
            "w_csd_rel": round(w_csd_rel, 3),
            "lp_matched_5m": lp_matched_5m,
            "lp_within_hetero": lp_within_hetero,
            "lp_ms": lp_ms,
            "lp_flagship": lp_flagship,
        }

    # Strictly Out-of-Fold Leave-One-Subject-Out (LOSO) cross-validated stream weights (fitted ONLY on the other 4 subjects)
    grid_w = [(1.0, w2, w3) for w2 in [0.50, 0.65, 0.80] for w3 in [0.10, 0.22, 0.35]]
    for sid in [1, 2, 3, 4, 5]:
        other_sids = [s for s in [1, 2, 3, 4, 5] if s != sid]
        best_w, best_other = (1.0, 0.65, 0.22), -1.0
        for w1, w2, w3 in grid_w:
            sc = np.mean([
                ((w1 * streams[osid]["lp_pyr_dual"] + w2 * streams[osid]["cnx_gate"] * streams[osid]["lp_cnx"] + w3 * streams[osid]["lp_ms"]).argmax(1) == streams[osid]["y_true"]).mean()
                for osid in other_sids
            ])
            if sc > best_other:
                best_other = float(sc)
                best_w = (w1, w2, w3)
        st = streams[sid]
        st["loso_weights"] = best_w
        st["lp_loso_flagship"] = log_softmax(best_w[0] * st["lp_pyr_dual"] + best_w[1] * st["cnx_gate"] * st["lp_cnx"] + best_w[2] * st["lp_ms"], axis=-1)

    print("\n" + "=" * 95)
    print("EXACT 2D COLAB SPLIT BENCHMARK (`stratify=labels.reshape(-1, 1)`, All 5 Participants, 780 Val Trials/Sub)")
    print("=" * 95)

    report = {"split": "colab_2d_stratified", "per_subject": {}, "means": {}}
    for sid in [1, 2, 3, 4, 5]:
        st = streams[sid]
        yt = st["y_true"]
        rj = st["res_j"]

        acc_base_1x = float(rj["baseline_1x"])
        acc_base_5x = float((st["lp_base"].argmax(1) == yt).mean())
        acc_car64 = float((st["lp_car64"].argmax(1) == yt).mean())
        acc_car96 = float((st["lp_car96"].argmax(1) == yt).mean())
        acc_csd96 = float((st["lp_csd96"].argmax(1) == yt).mean())
        acc_pyr_car = float((st["lp_pyr_car"].argmax(1) == yt).mean())
        acc_dual96 = float((st["lp_dual96"].argmax(1) == yt).mean())
        acc_pyr_dual = float((st["lp_pyr_dual"].argmax(1) == yt).mean())
        acc_cnx = float((st["lp_cnx"].argmax(1) == yt).mean())
        acc_m5m = float((st["lp_matched_5m"].argmax(1) == yt).mean())
        acc_wh = float((st["lp_within_hetero"].argmax(1) == yt).mean())
        acc_ms = float((st["lp_ms"].argmax(1) == yt).mean())
        acc_fl = float((st["lp_flagship"].argmax(1) == yt).mean())
        acc_loso = float((st["lp_loso_flagship"].argmax(1) == yt).mean())

        pred_base = st["lp_base"].argmax(1)
        pred_wh = st["lp_within_hetero"].argmax(1)
        pred_fl = st["lp_flagship"].argmax(1)
        pred_loso = st["lp_loso_flagship"].argmax(1)

        p_wh_vs_base = mcnemar_exact_p(yt, pred_base, pred_wh)
        p_fl_vs_base = mcnemar_exact_p(yt, pred_base, pred_fl)
        p_loso_vs_base = mcnemar_exact_p(yt, pred_base, pred_loso)

        cm = confusion_matrix(yt, pred_fl, labels=np.arange(26))
        tprs = (cm.diagonal() / np.clip(cm.sum(axis=1), 1, None)).tolist()

        wd_base = eval_word_decoding(st["lp_base"], yt, by_len, lam=0.25, n_attempts=5000, seed=42 + sid)
        wd_wh = eval_word_decoding(st["lp_within_hetero"], yt, by_len, lam=0.25, n_attempts=5000, seed=42 + sid)
        wd_fl = eval_word_decoding(st["lp_flagship"], yt, by_len, lam=0.25, n_attempts=5000, seed=42 + sid)

        report["per_subject"][str(sid)] = {
            "sub_id": sid,
            "baseline_1x": acc_base_1x,
            "baseline_5x": acc_base_5x,
            "baseline_top3": topk_acc(st["lp_base"], yt, 3),
            "baseline_top5": topk_acc(st["lp_base"], yt, 5),
            "baseline_macro_f1": float(f1_score(yt, pred_base, average="macro")),
            "car64_plus_5x": acc_car64,
            "car96_plus_5x": acc_car96,
            "csd96_plus_5x": acc_csd96,
            "pyramid_car_5x": acc_pyr_car,
            "dualref96_5x": acc_dual96,
            "pyramid_dualref_5x": acc_pyr_dual,
            "convnext_1x": float(rj["convnext_1x"]),
            "convnext_5x": acc_cnx,
            "cnx_gate": st["cnx_gate"],
            "w_csd_rel": st["w_csd_rel"],
            "matched_5model_acc": acc_m5m,
            "multisub_3x_acc": acc_ms,
            "within_hetero_acc": acc_wh,
            "within_hetero_delta": acc_wh - acc_base_5x,
            "within_hetero_top3": topk_acc(st["lp_within_hetero"], yt, 3),
            "within_hetero_top5": topk_acc(st["lp_within_hetero"], yt, 5),
            "within_hetero_macro_f1": float(f1_score(yt, pred_wh, average="macro")),
            "p_within_vs_base": p_wh_vs_base,
            "flagship_acc": acc_fl,
            "flagship_delta": acc_fl - acc_base_5x,
            "flagship_rel_gain": (acc_fl - acc_base_5x) / max(acc_base_5x, 1e-6),
            "flagship_top3": topk_acc(st["lp_flagship"], yt, 3),
            "flagship_top5": topk_acc(st["lp_flagship"], yt, 5),
            "flagship_macro_f1": float(f1_score(yt, pred_fl, average="macro")),
            "p_flagship_vs_base": p_fl_vs_base,
            "flagship_loso_acc": acc_loso,
            "flagship_loso_delta": acc_loso - acc_base_5x,
            "loso_weights": list(st["loso_weights"]),
            "p_loso_vs_base": p_loso_vs_base,
            "best_letter": chr(65 + int(np.argmax(tprs))),
            "best_tpr": float(max(tprs)),
            "worst_letter": chr(65 + int(np.argmin(tprs))),
            "worst_tpr": float(min(tprs)),
            "per_letter_tpr": [round(x, 4) for x in tprs],
            "word_decoding_baseline": wd_base,
            "word_decoding_within_hetero": wd_wh,
            "word_decoding_flagship": wd_fl,
        }

        print(
            f"Sub {sid}: Base5x={acc_base_5x*100:5.2f}% (1x={acc_base_1x*100:5.2f}%) | "
            f"PyrDual={acc_pyr_dual*100:5.2f}% | Match5M={acc_m5m*100:5.2f}% | "
            f"WithinHetero={acc_wh*100:5.2f}% (p={p_wh_vs_base:.3g}) | "
            f"MS={acc_ms*100:5.2f}% | "
            f"OmniEEG={acc_fl*100:5.2f}% [LOSO={acc_loso*100:5.2f}%, +{(acc_fl-acc_base_5x)*100:4.2f}%, p={p_fl_vs_base:.3g}] | "
            f"Top3={topk_acc(st['lp_flagship'], yt, 3)*100:4.1f}% Top5={topk_acc(st['lp_flagship'], yt, 5)*100:4.1f}% | "
            f"Word(Base->Omni unif)={wd_base['uniform_vocab']['top1']*100:4.1f}%->{wd_fl['uniform_vocab']['top1']*100:4.1f}%"
        )

    # Pooled 3,900-trial exact McNemar test across all 5 subjects
    all_yt = np.concatenate([streams[s]["y_true"] for s in [1, 2, 3, 4, 5]])
    all_pb = np.concatenate([streams[s]["lp_base"].argmax(1) for s in [1, 2, 3, 4, 5]])
    all_pw = np.concatenate([streams[s]["lp_within_hetero"].argmax(1) for s in [1, 2, 3, 4, 5]])
    all_pf = np.concatenate([streams[s]["lp_flagship"].argmax(1) for s in [1, 2, 3, 4, 5]])
    all_pl = np.concatenate([streams[s]["lp_loso_flagship"].argmax(1) for s in [1, 2, 3, 4, 5]])

    for k in [
        "baseline_1x",
        "baseline_5x",
        "baseline_top3",
        "baseline_top5",
        "car64_plus_5x",
        "car96_plus_5x",
        "csd96_plus_5x",
        "pyramid_dualref_5x",
        "matched_5model_acc",
        "multisub_3x_acc",
        "within_hetero_acc",
        "within_hetero_top3",
        "within_hetero_top5",
        "flagship_acc",
        "flagship_top3",
        "flagship_top5",
        "flagship_loso_acc",
    ]:
        report["means"][k] = float(np.mean([report["per_subject"][str(s)][k] for s in [1, 2, 3, 4, 5]]))

    report["means"]["pooled_p_within_vs_base"] = mcnemar_exact_p(all_yt, all_pb, all_pw)
    report["means"]["pooled_p_flagship_vs_base"] = mcnemar_exact_p(all_yt, all_pb, all_pf)
    report["means"]["pooled_p_loso_vs_base"] = mcnemar_exact_p(all_yt, all_pb, all_pl)
    report["means"]["word_uniform_baseline_mean"] = float(np.mean([report["per_subject"][str(s)]["word_decoding_baseline"]["uniform_vocab"]["top1"] for s in [1, 2, 3, 4, 5]]))
    report["means"]["word_uniform_flagship_mean"] = float(np.mean([report["per_subject"][str(s)]["word_decoding_flagship"]["uniform_vocab"]["top1"] for s in [1, 2, 3, 4, 5]]))
    report["means"]["word_freq_baseline_mean"] = float(np.mean([report["per_subject"][str(s)]["word_decoding_baseline"]["corpus_freq"]["top1"] for s in [1, 2, 3, 4, 5]]))
    report["means"]["word_freq_flagship_mean"] = float(np.mean([report["per_subject"][str(s)]["word_decoding_flagship"]["corpus_freq"]["top1"] for s in [1, 2, 3, 4, 5]]))

    m = report["means"]
    print("-" * 95)
    print(
        f"5-SUBJECT MEAN: Base5x={m['baseline_5x']*100:.2f}% (1x={m['baseline_1x']*100:.2f}%) -> "
        f"PyrDual={m['pyramid_dualref_5x']*100:.2f}% -> Match5M={m['matched_5model_acc']*100:.2f}% -> "
        f"WithinHetero={m['within_hetero_acc']*100:.2f}% (+{(m['within_hetero_acc']-m['baseline_5x'])*100:.2f}%, pooled p={m['pooled_p_within_vs_base']:.3g}) -> "
        f"OmniEEG={m['flagship_acc']*100:.2f}% [LOSO={m['flagship_loso_acc']*100:.2f}%, +{(m['flagship_acc']-m['baseline_5x'])*100:.2f}%, "
        f"rel +{(m['flagship_acc']-m['baseline_5x'])/m['baseline_5x']*100:.1f}%, pooled p={m['pooled_p_flagship_vs_base']:.3g}]"
    )
    print(
        f"WORD DECODING 5-SUB MEAN (10k Brown Lexicon): Uniform {m['word_uniform_baseline_mean']*100:.2f}% -> {m['word_uniform_flagship_mean']*100:.2f}% | "
        f"Corpus-Freq {m['word_freq_baseline_mean']*100:.2f}% -> {m['word_freq_flagship_mean']*100:.2f}%"
    )

    out_p = HERE / "final_colab2d_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete 2D-split report to {out_p}")


if __name__ == "__main__":
    main()
