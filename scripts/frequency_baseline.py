"""Do the models reproduce relation-answer frequencies? Comparison with a counting baseline.

The baseline ranks tails by how often they occur with the relation in training, count(., r, t),
as in the CoDEx frequency baseline (Safavi & Koutra, 2020). No learning, and the head is ignored.

A. Correct top-1 predictions (filtered as in the paper, ties counted against t):
   * share for which t is also the baseline's first answer, next to "prior-supported" (PS);
   * how well each signal predicts reference-free head invariance (> 50% of other heads get the
     same answer): AUC of the exact head-independent margin and of the counting margin, with a
     bootstrap CI of the difference;
   * PS averaged over queries and averaged over relations (each relation counts once).
B. All test queries, without using the test answer: only known *training* answers of (h, r) are
   removed, as in deployment. How often is the first answer of (i) the full model and (ii) its
   head-independent part the most frequent remaining tail of r?

  python scripts/frequency_baseline.py --data FB15k-237 --kind tucker \
      --ckpt checkpoints/fb15k237_tucker_s0.pth --stem fb15k237_tucker
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

from xtucker.data import load_kg  # noqa: E402
from xtucker.decomposition import ExactExplainer  # noqa: E402
from xtucker.lp import summarize  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402


def auc(score, y):
    """P(score of a positive > score of a negative), ties count one half."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    return float((rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def margin_and_rank(row, t, drop):
    """Margin of t over the best other candidate and its rank, ties against t; `drop` is filtered."""
    s = row[t]
    keep = np.ones(len(row), bool)
    keep[list(drop)] = False
    keep[t] = False
    c = row[keep]
    return float(s - c.max()), int((c >= s).sum()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--kind", default="tucker")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--stem", required=True)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    kg = load_kg(a.data)
    m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
    ex = ExactExplainer(m, reference="entity_mean")
    E = m.E.weight.detach()
    all_true, known = kg.all_true(), defaultdict(set)
    count = np.zeros((kg.n_rel, kg.n_ent), np.float64)
    for h, r, t in kg.train:
        count[r, t] += 1
        known[(int(h), int(r))].add(int(t))
    T = kg.test
    z = np.load(f"results/sources/{a.stem}_refent_raw.npz")
    inv = np.load(f"results/invariance/{a.stem}_per_query.npy")

    fm, fr, pm, pr = (np.empty(len(T)) for _ in range(4))
    top_model, top_prior, same_mode = (np.zeros(len(T), bool) for _ in range(3))
    with torch.no_grad():
        for s in range(0, len(T), a.batch):
            b = torch.as_tensor(T[s:s + a.batch], device="cuda")
            Wr = torch.einsum("np,pab->nab", m.R.weight[b[:, 1]], ex.G)
            v = torch.einsum("a,nab->nb", ex.p0, Wr) * ex.a1
            L0 = (v @ E.t() + (E @ ex.c1)[None, :]).cpu().numpy()
            L = m.logits(b[:, 0], b[:, 1]).cpu().numpy()
            for j, (h, r, t) in enumerate(T[s:s + a.batch].tolist()):
                i = s + j
                drop = all_true[(h, r)]
                fm[i], fr[i] = margin_and_rank(np.log1p(count[r]), t, drop)
                pm[i], pr[i] = margin_and_rank(L0[j], t, drop)
                tr = list(known[(h, r)])                      # deployment view: no test label used
                c = count[r].copy(); c[tr] = -1
                best = c.max()
                L[j, tr] = -np.inf; L0[j, tr] = -np.inf
                same_mode[i] = best > 0
                top_model[i] = best > 0 and c[L[j].argmax()] == best
                top_prior[i] = best > 0 and c[L0[j].argmax()] == best
    assert np.mean((pr == 1) == (z["agnostic_rank"] == 1)) > 0.999, "prior-supported labels differ from source_analysis"

    top1 = z["ranks"] == 1
    ok = top1 & ~np.isnan(inv)
    ps, fq, y = pr == 1, fr == 1, inv > 0.5
    rel = T[:, 1]
    per_rel = lambda x, w: float(np.mean([x[w & (rel == q)].mean() for q in np.unique(rel[w])]))  # noqa: E731
    cells = {f"{'PS' if p else 'HR'}_{'freq' if f else 'notfreq'}":
             {"n": int((ok & (ps == p) & (fq == f)).sum()),
              "mean_invariance": float(inv[ok & (ps == p) & (fq == f)].mean()) if (ok & (ps == p) & (fq == f)).any() else None}
             for p in (True, False) for f in (True, False)}
    ids = np.where(ok)[0]
    A_p, A_f = auc(pm[ids], y[ids]), auc(fm[ids], y[ids])
    ci = None
    if A_p is not None:
        rng = np.random.default_rng(0)
        d = []
        for _ in range(a.boot):
            q = rng.choice(ids, len(ids))
            if 0 < y[q].sum() < len(q):
                d.append(auc(pm[q], y[q]) - auc(fm[q], y[q]))
        ci = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
    res = {"data": a.data, "kind": a.kind, "n_test_queries": int(len(T)), "n_top1": int(top1.sum()), "n_top1_defined": int(ok.sum()),
           "freq_lp_test": summarize(fr.astype(int)), "model_H@1": float(top1.mean()),
           "top1": {"prior_supported": float(ps[top1].mean()), "freq_top1": float(fq[top1].mean()),
                    "agree_PS_freq": float((ps == fq)[top1].mean()),
                    "agree_PS_invariance": float((ps == y)[ok].mean()), "agree_freq_invariance": float((fq == y)[ok].mean()),
                    "prior_supported_per_relation": per_rel(ps, top1), "freq_top1_per_relation": per_rel(fq, top1),
                    "invariant_per_relation": per_rel(y, ok), "n_relations": int(len(np.unique(rel[top1]))),
                    "auc_invariance_exact_margin": A_p, "auc_invariance_freq_margin": A_f, "auc_diff_exact_minus_freq_ci": ci,
                    "spearman_exact_vs_freq_margin": float(spearmanr(pm[top1], fm[top1])[0]), "cells": cells},
           "all_queries_train_filter": {"model_answer_is_most_frequent": float(top_model.mean()),
                                        "head_independent_answer_is_most_frequent": float(top_prior.mean()),
                                        "n_without_frequent_tail": int((~same_mode).sum())}}
    os.makedirs("results/frequency", exist_ok=True)
    json.dump(res, open(f"results/frequency/{a.stem}.json", "w"), indent=1)
    np.savez_compressed(f"results/frequency/{a.stem}_per_query.npz", freq_margin=fm, freq_rank=fr, prior_margin=pm,
                        model_is_mode=top_model, prior_is_mode=top_prior)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
