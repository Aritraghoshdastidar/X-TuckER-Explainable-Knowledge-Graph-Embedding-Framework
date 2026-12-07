"""Exact source analysis on a full test set: how much of each prediction is about the head?

For every reciprocal test query (h, r, t):
  logit = S_head (head-specific) + S_prior (relation->tail prior, head-independent)
        + S_bias (tail popularity, query-independent)        [exact, eval mode]
Reports
  * exactness: max/mean |logit - (S_head+S_prior+S_bias)|
  * head reliance HR = |S_head| / (|S_head|+|S_prior|+|S_bias|), overall / rank-1 / per relation category
  * head-agnostic fraction: among rank-1 predictions, how often t is ALSO ranked first by the
    head-independent part alone (S_prior + S_bias) -- i.e. the model would predict t for any head
  * ranking-relevant shares (a constant offset in a source cannot change the ranking):
      centred  -- every source is linear in e_t, so replacing e_t by e_t - mean(E) removes the
                  per-query constant of each source; logit ranking is unchanged
      contrast -- shares of the margin logit(t) - logit(t'), t' = best filtered competitor
  * validation of the interpretation: Spearman(S_bias, train degree of t),
    Spearman(S_prior, #train facts (., r, t)) (tail-relation degree, cf. Shomer et al. 2023)

  python scripts/source_analysis.py --data FB15k-237 --kind tucker --ckpt checkpoints/fb15k237_tucker_s0.pth \
      --out results/sources/fb15k237_tucker.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from xtucker.data import load_kg  # noqa: E402
from xtucker.decomposition import ExactExplainer  # noqa: E402
from xtucker.lp import filtered_ranks  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402
from xtucker.stats import bootstrap_ci  # noqa: E402


def relation_categories(kg):
    """Standard 1-1/1-N/N-1/N-N from training data (Bordes et al. 2013), threshold 1.5,
    from the point of view of predicting the tail of the (possibly reciprocal) relation."""
    hs, ts = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    for h, r, t in kg.train:
        hs[r][h].add(t); ts[r][t].add(h)
    cat = {}
    for r in range(kg.n_rel):
        tph = np.mean([len(v) for v in hs[r].values()]) if hs[r] else 1
        hpt = np.mean([len(v) for v in ts[r].values()]) if ts[r] else 1
        cat[r] = ("1" if hpt < 1.5 else "N") + "-" + ("1" if tph < 1.5 else "N")
    return cat


ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--kind", default="tucker"); ap.add_argument("--ckpt")
ap.add_argument("--out"); ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--reference", default="zero", choices=["zero", "bn_mean", "entity_mean"])
a = ap.parse_args()
kg = load_kg(a.data)
m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
ex = ExactExplainer(m, reference=a.reference)
T = torch.as_tensor(kg.test, device="cuda")
E = m.E.weight.detach()
all_true = kg.all_true()

SH, SP, SB, ERR, AGN = [], [], [], [], []
CH, CP, CB, DH, DP, DB = [], [], [], [], [], []
Ebar = E.mean(0)
with torch.no_grad():
    for s in range(0, len(T), a.batch):
        b = T[s:s + a.batch]
        sh, sp, sb = ex.sources(b[:, 0], b[:, 1], b[:, 2])
        ref = m.logits(b[:, 0], b[:, 1]).gather(1, b[:, 2:3]).squeeze(1)
        ERR.append((sh + sp + sb - ref).abs().cpu())
        # head-agnostic logits for all tails: p0^T W_r (a1 e) + c1 . e  (p0 = BN0 output of the reference head)
        Wr = torch.einsum("np,pab->nab", m.R.weight[b[:, 1]], ex.G)
        v = torch.einsum("a,nab->nb", ex.p0, Wr) * ex.a1                 # (n, d_e)
        L0 = v @ E.t() + (E @ ex.c1)[None, :]                             # (n, n_ent)
        for i, (h, r, t) in enumerate(b.tolist()):
            others = [x for x in all_true[(h, r)] if x != t]
            if others:
                L0[i, others] = -float("inf")
        # pessimistic tie handling: rank = #candidates scoring >= t (t itself included)
        AGN.append((L0 >= L0.gather(1, b[:, 2:3])).sum(1).cpu())
        SH.append(sh.cpu()); SP.append(sp.cpu()); SB.append(sb.cpu())
        # centred sources: each source is <vector, e_t>; subtract <vector, mean(E)>
        mh, mp, mb = ex.sources_for_tail_vectors(b[:, 0], b[:, 1], Ebar)
        CH.append((sh - mh).cpu()); CP.append((sp - mp).cpu()); CB.append((sb - mb).cpu())
        # contrast with the best filtered competitor
        L = m.logits(b[:, 0], b[:, 1]).clone()
        for i, (h, r, t) in enumerate(b.tolist()):
            L[i, list(all_true[(h, r)])] = -float("inf")
        foil = L.argmax(1)
        fh, fp, fb = ex.sources(b[:, 0], b[:, 1], foil)
        DH.append((sh - fh).cpu()); DP.append((sp - fp).cpu()); DB.append((sb - fb).cpu())
SH, SP, SB = (torch.cat(x).numpy().astype(np.float64) for x in (SH, SP, SB))
ERR, AGN = torch.cat(ERR).numpy(), torch.cat(AGN).numpy()
CH, CP, CB, DH, DP, DB = (torch.cat(x).numpy().astype(np.float64) for x in (CH, CP, CB, DH, DP, DB))
ranks = filtered_ranks(m, kg, kg.test, all_true=all_true)
tot = np.abs(SH) + np.abs(SP) + np.abs(SB)
HR = np.abs(SH) / tot
top1 = ranks == 1
cat = relation_categories(kg)
cats = np.array([cat[int(r)] for r in kg.test[:, 1]])

deg = Counter(kg.train[:, 2].tolist())
rt_deg = Counter(map(tuple, kg.train[:, 1:].tolist()))
tail_deg = np.array([deg.get(int(t), 0) for t in kg.test[:, 2]])
rel_tail_deg = np.array([rt_deg.get((int(r), int(t)), 0) for r, t in kg.test[:, 1:]])


def share(mask):
    if mask.sum() == 0:
        return None
    return {"n": int(mask.sum()),
            "head_reliance": bootstrap_ci(HR[mask]),
            "median_head_reliance": float(np.median(HR[mask])),
            "share_head": float(np.mean(np.abs(SH[mask]) / tot[mask])),
            "share_prior": float(np.mean(np.abs(SP[mask]) / tot[mask])),
            "share_bias": float(np.mean(np.abs(SB[mask]) / tot[mask])),
            "frac_head_dominant": float(np.mean((np.abs(SH) >= np.maximum(np.abs(SP), np.abs(SB)))[mask])),
            "mean_S": [float(SH[mask].mean()), float(SP[mask].mean()), float(SB[mask].mean())],
            "centred": shares3(CH, CP, CB, mask),
            "contrast": shares3(DH, DP, DB, mask)}


def shares3(a, b, c, mask):
    t = np.abs(a) + np.abs(b) + np.abs(c)
    t = np.where(t == 0, 1, t)
    return {"share_head": float(np.mean(np.abs(a[mask]) / t[mask])),
            "share_prior": float(np.mean(np.abs(b[mask]) / t[mask])),
            "share_bias": float(np.mean(np.abs(c[mask]) / t[mask])),
            "median_head_reliance": float(np.median((np.abs(a) / t)[mask])),
            "mean": [float(a[mask].mean()), float(b[mask].mean()), float(c[mask].mean())]}


res = {"data": a.data, "kind": a.kind, "reference": a.reference, "n_test_queries": int(len(T)),
       "exactness": {"max_abs_err": float(ERR.max()), "mean_abs_err": float(ERR.mean())},
       "lp_test": {"MRR": float(np.mean(1 / ranks)), "H@1": float(top1.mean())},
       "all": share(np.ones_like(top1)), "rank1": share(top1),
       "by_category_rank1": {c: share(top1 & (cats == c)) for c in ["1-1", "1-N", "N-1", "N-N"]},
       "head_agnostic": {
           "frac_rank1_preds_also_top1_without_head": float(np.mean(AGN[top1] == 1)),
           "frac_all_queries_agnostic_rank1": float(np.mean(AGN == 1)),
           "lp_without_head_H@1": float(np.mean(AGN == 1)),
           "lp_without_head_MRR": float(np.mean(1 / AGN))},
       "validation": {
           "spearman_Sbias_vs_tail_degree": float(spearmanr(SB, tail_deg).statistic),
           "spearman_Sprior_vs_rel_tail_degree": float(spearmanr(SP, rel_tail_deg).statistic),
           "spearman_Sprior+Sbias_vs_rel_tail_degree": float(spearmanr(SP + SB, rel_tail_deg).statistic),
           "spearman_centredSbias_vs_tail_degree": float(spearmanr(CB, tail_deg).statistic),
           "spearman_centredSprior_vs_rel_tail_degree": float(spearmanr(CP, rel_tail_deg).statistic),
           "entity_level_spearman_Sbias_vs_train_degree": float(spearmanr(
               (E @ ex.c1).cpu().numpy(),
               np.bincount(kg.train[:, 2], minlength=E.shape[0])).statistic),
           "entity_level_Sbias_mean_sd": [float((E @ ex.c1).mean()), float((E @ ex.c1).std())]}}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
np.savez_compressed(a.out.replace(".json", "_raw.npz"), S_head=SH, S_prior=SP, S_bias=SB,
                    ranks=ranks, agnostic_rank=AGN, C_head=CH, C_prior=CP, C_bias=CB,
                    D_head=DH, D_prior=DP, D_bias=DB)
print(json.dumps(res, indent=1))
