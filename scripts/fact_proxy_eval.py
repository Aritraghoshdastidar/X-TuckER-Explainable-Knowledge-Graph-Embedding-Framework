"""Cheap 'post-training necessity' proxy for fact-level explanations (many predictions).

For each prediction (h, r, t) ranked first by the model, and each method's top-k facts X,
a fresh head embedding is re-learned from h's facts minus X with everything else frozen
(MimicTrainer, independent seed and more steps than Kelpie uses internally), and the filtered
rank of t is recorded. A control mimic trained on all of h's facts gives the baseline rank.
CAVEAT: Kelpie's relevance is computed with the same mechanism, so this proxy favours Kelpie;
the final evaluation is full retraining (scripts/necessity_retrain.py).

Use --split valid to select design choices (e.g. the DAR variant); --split test for reporting.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from xtucker import stats  # noqa: E402
from xtucker.data import load_kg  # noqa: E402
from xtucker.decomposition import ExactExplainer  # noqa: E402
from xtucker.facts import FactIndex, MimicTrainer, make_explainers  # noqa: E402
from xtucker.lp import filtered_ranks  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--kind", default="tucker"); ap.add_argument("--ckpt")
ap.add_argument("--split", default="valid"); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--k", type=int, nargs="+", default=[1, 3])
ap.add_argument("--methods", nargs="+", default=["DAR-dot", "DAR-cos", "DAR-tracin_weighted",
                                                  "TracIn", "GradCos", "CRIAGE", "Kelpie", "Random"])
ap.add_argument("--steps", type=int, default=500); ap.add_argument("--kelpie_steps", type=int, default=300)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out")
a = ap.parse_args()
kg = load_kg(a.data)
all_true = kg.all_true()
m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
idx = FactIndex(kg)
ex = ExactExplainer(m)
data = getattr(kg, a.split)
r0 = filtered_ranks(m, kg, data, all_true=all_true)
ok = [i for i in np.where(r0 == 1)[0] if len(idx.candidates(int(data[i, 0]))) >= 2]
rng = np.random.default_rng(a.seed + 12345)
pick = sorted(rng.choice(ok, size=min(a.n, len(ok)), replace=False).tolist())
E = make_explainers(m, kg, idx, a.methods, all_true=all_true, kelpie_steps=a.kelpie_steps, seed=a.seed)
judge = MimicTrainer(m, kg, idx, ex, steps=a.steps, all_true=all_true)
kmax = max(a.k)
rec = []
timing = {n: 0.0 for n in a.methods}
t_start = time.time()
for qi, i in enumerate(pick):
    h, r, t = (int(x) for x in data[i])
    cand = idx.candidates(h)
    expl = {}
    for n, e in E.items():
        t0 = time.time(); expl[n] = e.explain(h, r, t, kmax); timing[n] += time.time() - t0
    sets = [cand] + [np.setdiff1d(cand, expl[n][:k]) for n in a.methods for k in a.k]
    ranks, _ = judge.train_and_rank(h, r, t, sets, seed=a.seed + 777)
    sh, sp, sb = (float(x[0]) for x in ex.sources([h], [r], [t]))
    row = {"h": h, "r": r, "t": t, "control_rank": int(ranks[0]),
           "head_reliance": abs(sh) / (abs(sh) + abs(sp) + abs(sb)), "n_cand": int(len(cand))}
    j = 1
    for n in a.methods:
        for k in a.k:
            row[f"{n}@{k}"] = int(ranks[j]); j += 1
    rec.append(row)
    if (qi + 1) % 20 == 0:
        print(f"{qi+1}/{len(pick)} ({time.time()-t_start:.0f}s)", flush=True)

all_rec = rec
# Only predictions that the control mimic reproduces (rank 1) are informative: otherwise the
# mimic itself, not the removed facts, explains the rank change.
rec = [x for x in all_rec if x["control_rank"] == 1]
print(f"mimic-faithful predictions: {len(rec)}/{len(all_rec)}")
ctrl = np.array([x["control_rank"] for x in rec], float)
hr = np.array([x["head_reliance"] for x in rec])
summary = {"data": a.data, "split": a.split, "n": len(rec), "n_sampled": len(all_rec),
           "control_H@1_all": float(np.mean([x["control_rank"] == 1 for x in all_rec])),
           "sec_per_prediction": {n: timing[n] / len(rec) for n in a.methods}, "methods": {}, "tests": []}
for k in a.k:
    ref = max((n for n in a.methods if n.startswith("DAR")), key=lambda n: np.mean(
        [np.log(x[f"{n}@{k}"]) for x in rec]))
    for n in a.methods:
        R = np.array([x[f"{n}@{k}"] for x in rec], float)
        summary["methods"][f"{n}@{k}"] = {
            "flip_rate": stats.bootstrap_ci((R > 1).astype(float)),
            "mean_log_rank_increase": stats.bootstrap_ci(np.log(R) - np.log(ctrl)),
            "MRR": stats.bootstrap_ci(1 / R),
            "spearman_HR_vs_logrank": float(spearmanr(hr, np.log(R)).statistic)}
        if n != ref:
            Rr = np.array([x[f"{ref}@{k}"] for x in rec], float)
            _, pw = stats.wilcoxon(np.log(Rr), np.log(R))
            n01, n10, pm = stats.mcnemar(Rr > 1, R > 1)
            summary["tests"].append({"k": k, "ref": ref, "method": n, "wilcoxon_logrank_p": pw,
                                     "flips_ref_only": n10, "flips_method_only": n01, "mcnemar_p": pm})
adj = stats.holm([x["wilcoxon_logrank_p"] for x in summary["tests"]])
for x, v in zip(summary["tests"], adj):
    x["wilcoxon_p_holm"] = v
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump({"summary": summary, "records": all_rec}, open(a.out, "w"), indent=1)
print(f"control H@1 (all) {summary['control_H@1_all']:.3f}")
for key, v in summary["methods"].items():
    print(f"{key:<26} flip {v['flip_rate'][0]:.3f} [{v['flip_rate'][1]:.3f},{v['flip_rate'][2]:.3f}]  "
          f"dlogrank {v['mean_log_rank_increase'][0]:.3f}  rho(HR) {v['spearman_HR_vs_logrank']:.2f}")
