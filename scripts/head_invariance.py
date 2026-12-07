"""Reference-free head invariance: would the deployed model give the same answer for other heads?

For every test query (h, r, t) that the model ranks first (filtered), draw n random other heads
h' (uniformly from entities that occur as a head of r in training, the plausible population for
this relation) and record whether the unmodified model's top answer for (h', r, ?) is t. The
filter set is the one of the original query (other true answers of (h, r)) so that the question
is exactly "is t still the model's first choice when only the head changes?".

No reference point and no decomposition are involved; this is a check on the decomposition-based
"prior-supported" label (agreement is reported).

  python scripts/head_invariance.py --data FB15k-237 --kind tucker \
      --ckpt checkpoints/fb15k237_tucker_s0.pth --sources results/sources/fb15k237_tucker_raw.npz \
      --out results/invariance/fb15k237_tucker.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtucker.data import load_kg  # noqa: E402
from xtucker.lp import filtered_ranks  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402
from xtucker.stats import bootstrap_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--kind", default="tucker"); ap.add_argument("--ckpt")
ap.add_argument("--out"); ap.add_argument("--n_heads", type=int, default=100)
ap.add_argument("--sources", default=None, help="source_analysis _raw.npz, for agreement with prior support")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
kg = load_kg(a.data)
m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
all_true = kg.all_true()
ranks = filtered_ranks(m, kg, kg.test, all_true=all_true)
top1 = np.where(ranks == 1)[0]

heads_of = defaultdict(set)
for h, r, _ in kg.train:
    heads_of[int(r)].add(int(h))
heads_of = {r: np.array(sorted(v)) for r, v in heads_of.items()}
rng = np.random.default_rng(a.seed)

inv = np.full(len(kg.test), np.nan)
with torch.no_grad():
    for i in top1:
        h, r, t = (int(x) for x in kg.test[i])
        pool = heads_of[r][heads_of[r] != h]
        if len(pool) == 0:          # no other head for this relation in training: undefined
            continue
        hp = rng.choice(pool, size=min(a.n_heads, len(pool)), replace=False)
        L = m.logits(torch.as_tensor(hp, device="cuda"), torch.full((len(hp),), r, device="cuda"))
        others = [x for x in all_true[(h, r)] if x != t]
        if others:
            L[:, others] = -float("inf")
        # t is the top answer for h' (ties counted against t)
        inv[i] = float(((L >= L[:, t:t + 1]).sum(1) == 1).float().mean())

v_all = inv[top1]
defined = ~np.isnan(v_all)
v = v_all[defined]
res = {"n_undefined_no_other_head": int((~defined).sum()),"data": a.data, "kind": a.kind, "n_top1": int(len(top1)), "n_heads": a.n_heads,
       "mean_invariance": bootstrap_ci(v),
       "median_invariance": float(np.median(v)),
       "frac_invariant_majority": float(np.mean(v > 0.5)),
       "frac_invariant_90": float(np.mean(v >= 0.9)),
       "frac_invariant_any": float(np.mean(v > 0))}
if a.sources and os.path.exists(a.sources):
    z = np.load(a.sources)
    ps = (z["agnostic_rank"] == 1)[top1][defined]
    res["prior_supported_frac"] = float(ps.mean())
    res["invariance_given_prior_supported"] = float(v[ps].mean()) if ps.any() else None
    res["invariance_given_head_reliant"] = float(v[~ps].mean()) if (~ps).any() else None
    res["agreement_prior_supported_vs_majority_invariant"] = float(np.mean(ps == (v > 0.5)))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
np.save(a.out.replace(".json", "_per_query.npy"), inv)
print(json.dumps(res, indent=1))
