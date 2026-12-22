"""Evaluate heterogeneous ensembles, confusion matrices, and Brown-corpus lexicon-constrained word decoding."""

from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path

import modal

RUNS_VOL_NAME = "imgwriting-runs"
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME)

word_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=1.26", "scipy>=1.11", "scikit-learn>=1.4", "nltk>=3.8")
    .run_commands("python -c \"import nltk; nltk.download('brown', quiet=True)\"")
)

app = modal.App("imgwriting-word-and-ensemble-eval", image=word_image)


def build_brown_lexicon(top_k: int = 10000):
    """Build exact 10,000-word alphabetic English vocabulary + corpus probabilities from Brown corpus."""
    from nltk.corpus import brown

    counts = collections.Counter()
    for w in brown.words():
        w_up = w.upper()
        if re.fullmatch(r"[A-Z]+", w_up):
            counts[w_up] += 1

    most_common = counts.most_common(top_k)
    total = sum(c for _, c in most_common)
    by_len: dict[int, tuple[list[str], list[list[int]], list[float]]] = {}
    import math

    for word, cnt in most_common:
        L = len(word)
        if 4 <= L <= 10:
            words_l, chars_l, logp_l = by_len.setdefault(L, ([], [], []))
            words_l.append(word)
            chars_l.append([ord(ch) - ord("A") for ch in word])
            logp_l.append(math.log(cnt / total))

    return by_len


def simulate_word_decoding(
    log_probs_np,
    y_true_np,
    by_len: dict,
    lam: float = 0.25,
    n_attempts: int = 5000,
    seed: int = 42,
    freq_weighted_targets: bool = False,
) -> dict:
    """Simulate 4- to 10-letter lexicon-constrained word decoding (Eq. 1 of manuscript).
    log_probs_np: (N_test, 26) log P(C | E) (uniform letter prior -> proportional to P(E | C)).
    """
    import numpy as np

    rng = np.random.default_rng(seed)

    # Index test trials by true letter class 0..25
    trials_by_letter = {c: np.where(y_true_np == c)[0] for c in range(26)}

    all_candidates = []
    all_weights = []
    by_len_arrays = {}
    for L, (words_l, chars_l, logp_l) in by_len.items():
        char_arr = np.array(chars_l, dtype=np.int64)  # (V_L, L)
        prior_arr = np.array(logp_l, dtype=np.float64)  # (V_L,)
        by_len_arrays[L] = (words_l, char_arr, prior_arr)
        for idx_w, w_str in enumerate(words_l):
            all_candidates.append((L, idx_w, w_str))
            all_weights.append(np.exp(prior_arr[idx_w]))

    probs_w = np.array(all_weights, dtype=np.float64)
    probs_w /= probs_w.sum()

    if freq_weighted_targets:
        chosen = rng.choice(len(all_candidates), size=n_attempts, replace=True, p=probs_w)
    else:
        chosen = rng.choice(len(all_candidates), size=n_attempts, replace=True)

    correct_top1 = 0
    correct_top3 = 0
    correct_by_len = collections.defaultdict(lambda: [0, 0])

    for c_idx in chosen:
        L, idx_w, _ = all_candidates[int(c_idx)]
        words_l, char_arr, prior_arr = by_len_arrays[L]
        target_chars = char_arr[idx_w]  # (L,)

        # Sample one test EEG trial per letter in target word
        sampled_trials = [int(rng.choice(trials_by_letter[int(ch)])) for ch in target_chars]
        trial_lp = log_probs_np[sampled_trials]  # (L, 26)

        # Sum emission log-probs for all length-L vocabulary words simultaneously: (V_L,)
        pos_idx = np.arange(L)[:, None]  # (L, 1)
        emit_scores = trial_lp[pos_idx, char_arr.T].sum(axis=0)  # (V_L,)
        scores = lam * prior_arr + emit_scores

        pred_idx = int(np.argmax(scores))
        top3_idx = np.argpartition(scores, -min(3, len(scores)))[-min(3, len(scores)) :]

        is_hit = int(pred_idx == idx_w)
        correct_top1 += is_hit
        if idx_w in top3_idx:
            correct_top3 += 1
        correct_by_len[L][0] += is_hit
        correct_by_len[L][1] += 1

    return {
        "exact_word_acc": correct_top1 / n_attempts,
        "top3_word_acc": correct_top3 / n_attempts,
        "by_length": {
            str(L): round(v[0] / max(1, v[1]), 4) for L, v in sorted(correct_by_len.items())
        },
    }


@app.function(timeout=900, volumes={"/runs": runs_vol})
def evaluate_saved_ensembles(exp_names: list[str], weights: list[float] | None = None, split_mode: str = "notebook", fold_idx: int = 0) -> dict:
    import numpy as np
    from scipy.special import log_softmax
    from sklearn.metrics import confusion_matrix, f1_score

    runs_vol.reload()
    by_len = build_brown_lexicon(top_k=10000)

    if weights is None:
        weights = [1.0 / len(exp_names)] * len(exp_names)
    else:
        s_w = sum(weights)
        weights = [w / s_w for w in weights]

    per_subject = {}
    for sub_id in [1, 2, 3, 4, 5]:
        tag = f"sub{sub_id}_{split_mode}_f{fold_idx}"
        logps = []
        y_true = None
        for ename in exp_names:
            p = f"/runs/explore/{ename}/{tag}_logits.npz"
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing {p}")
            d = np.load(p)
            lp = log_softmax(d["ens_logp"].astype(np.float64), axis=-1)
            logps.append(lp)
            if y_true is None:
                y_true = d["y_true"].astype(np.int64)

        comb_lp = sum(w * lp for w, lp in zip(weights, logps))
        comb_lp = log_softmax(comb_lp, axis=-1)
        preds = comb_lp.argmax(axis=-1)
        acc = float((preds == y_true).mean())
        macro_f1 = float(f1_score(y_true, preds, average="macro"))
        top3 = float(np.any(np.argsort(comb_lp, axis=-1)[:, -3:] == y_true[:, None], axis=-1).mean())
        top5 = float(np.any(np.argsort(comb_lp, axis=-1)[:, -5:] == y_true[:, None], axis=-1).mean())

        cm = confusion_matrix(y_true, preds, labels=np.arange(26))
        per_letter_tpr = (cm.diagonal() / np.clip(cm.sum(axis=1), 1, None)).round(4).tolist()

        # Word decoding (both uniform random 4-10 letter words & corpus-frequency-sampled)
        wd_unif = simulate_word_decoding(comb_lp, y_true, by_len, lam=0.25, n_attempts=5000, seed=42 + sub_id, freq_weighted_targets=False)
        wd_freq = simulate_word_decoding(comb_lp, y_true, by_len, lam=0.25, n_attempts=5000, seed=42 + sub_id, freq_weighted_targets=True)

        per_subject[sub_id] = {
            "sub_id": sub_id,
            "acc": acc,
            "macro_f1": macro_f1,
            "top3_acc": top3,
            "top5_acc": top5,
            "best_letter": chr(ord("A") + int(np.argmax(per_letter_tpr))),
            "best_letter_tpr": float(max(per_letter_tpr)),
            "worst_letter": chr(ord("A") + int(np.argmin(per_letter_tpr))),
            "worst_letter_tpr": float(min(per_letter_tpr)),
            "per_letter_tpr": per_letter_tpr,
            "word_decode_uniform_vocab": wd_unif,
            "word_decode_corpus_freq": wd_freq,
        }

    mean_acc = float(sum(v["acc"] for v in per_subject.values()) / 5.0)
    mean_f1 = float(sum(v["macro_f1"] for v in per_subject.values()) / 5.0)
    mean_word_unif = float(sum(v["word_decode_uniform_vocab"]["exact_word_acc"] for v in per_subject.values()) / 5.0)
    mean_word_freq = float(sum(v["word_decode_corpus_freq"]["exact_word_acc"] for v in per_subject.values()) / 5.0)

    return {
        "exp_names": exp_names,
        "weights": weights,
        "split_mode": split_mode,
        "fold_idx": fold_idx,
        "mean_acc": mean_acc,
        "mean_macro_f1": mean_f1,
        "mean_word_acc_uniform": mean_word_unif,
        "mean_word_acc_freq": mean_word_freq,
        "per_subject": per_subject,
    }


@app.local_entrypoint()
def main(exps: str = "w1_hybrid_omni_eatrain,w1_eegnext_ms_eatrain", split_mode: str = "notebook", fold_idx: int = 0):
    exp_list = [x.strip() for x in exps.split(",") if x.strip()]
    res = evaluate_saved_ensembles.remote(exp_list, None, split_mode, fold_idx)
    print(f"\n=== ENSEMBLE & WORD DECODING ({exp_list}) ===", flush=True)
    print(
        f"5-Sub Mean Acc={res['mean_acc']*100:.2f}% | Macro-F1={res['mean_macro_f1']*100:.2f}% | "
        f"Word Acc (uniform 10k)={res['mean_word_acc_uniform']*100:.2f}% | "
        f"Word Acc (freq 10k)={res['mean_word_acc_freq']*100:.2f}%",
        flush=True,
    )
    for k, v in sorted(res["per_subject"].items(), key=lambda x: int(x[0])):
        print(
            f"  Sub {k}: Acc={v['acc']*100:.2f}% (F1={v['macro_f1']*100:.2f}%, Top3={v['top3_acc']*100:.2f}%, Top5={v['top5_acc']*100:.2f}%) | "
            f"Best='{v['best_letter']}'({v['best_letter_tpr']*100:.1f}%) Worst='{v['worst_letter']}'({v['worst_letter_tpr']*100:.1f}%) | "
            f"WordUnif={v['word_decode_uniform_vocab']['exact_word_acc']*100:.2f}% WordFreq={v['word_decode_corpus_freq']['exact_word_acc']*100:.2f}%",
            flush=True,
        )
    out_p = Path(__file__).resolve().parent / f"ensemble_word_eval_{'_'.join(exp_list)}_{split_mode}_f{fold_idx}.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
