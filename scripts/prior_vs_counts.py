"""How close is the isolated prior S_prior + S_bias to the table of training counts n(., r, t)?

For every relation (reciprocals included) the prior gives one score per entity, independent of any
query. It is compared with the counts of the relation directly, with no test facts and no
selection of correct predictions:
  * seen_auc   : AUC of the prior for "t occurs with r in training" over all entities;
  * rho_seen   : Spearman correlation with the counts among the entities seen with r (>= 10 seen);
  * mode_first : the prior's first entity is the most frequent one;
  * top10_seen : share of the prior's first 10 entities that occur with r.
Means over relations, and weighted by the number of test queries per relation.

  python scripts/prior_vs_counts.py --data FB15k-237 --kind tucker \
      --ckpt checkpoints/fb15k237_tucker_s0.pth --stem fb15k237_tucker
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from scripts.frequency_baseline import auc  # noqa: E402
from xtucker.data import load_kg  # noqa: E402
from xtucker.decomposition import ExactExplainer  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--kind", default="tucker")
ap.add_argument("--ckpt", required=True); ap.add_argument("--stem", required=True)
a = ap.parse_args()
kg = load_kg(a.data)
m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
ex = ExactExplainer(m, reference="entity_mean")
E = m.E.weight.detach()
cnt = np.zeros((kg.n_rel, kg.n_ent))
np.add.at(cnt, (kg.train[:, 1], kg.train[:, 2]), 1)
w = np.bincount(kg.test[:, 1], minlength=kg.n_rel).astype(float)
R = {k: np.full(kg.n_rel, np.nan) for k in ("seen_auc", "rho_seen", "mode_first", "top10_seen")}
with torch.no_grad():
    for r in range(kg.n_rel):
        Wr = torch.einsum("p,pab->ab", m.R.weight[r], ex.G)
        s = (((ex.p0 @ Wr) * ex.a1) @ E.t() + E @ ex.c1).cpu().numpy()
        seen = cnt[r] > 0
        if not seen.any():
            continue
        R["seen_auc"][r] = auc(s, seen)
        R["mode_first"][r] = cnt[r][s.argmax()] == cnt[r].max()
        R["top10_seen"][r] = seen[np.argsort(-s)[:10]].mean() / min(1.0, seen.sum() / 10)
        if seen.sum() >= 10 and len(np.unique(cnt[r][seen])) > 1:
            R["rho_seen"][r] = spearmanr(s[seen], cnt[r][seen])[0]
res = {"data": a.data, "kind": a.kind}
for k, v in R.items():
    ok = ~np.isnan(v)
    res[k] = {"n_relations": int(ok.sum()), "mean_over_relations": float(v[ok].mean()),
              "query_weighted": float((v[ok] * w[ok]).sum() / w[ok].sum())}
os.makedirs("results/frequency", exist_ok=True)
json.dump(res, open(f"results/frequency/{a.stem}_prior_vs_counts.json", "w"), indent=1)
print(a.stem, {k: (round(x["mean_over_relations"], 3), round(x["query_weighted"], 3), x["n_relations"]) for k, x in res.items() if isinstance(x, dict)})
