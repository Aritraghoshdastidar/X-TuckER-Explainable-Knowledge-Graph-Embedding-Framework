"""Necessary-explanation evaluation by full retraining (Kelpie protocol, Rossi et al. 2022).

1. Model M0 (trained with --seed/--epochs on the full training set) is explained.
2. n test predictions that M0 ranks first (filtered) are sampled.
3. Every method returns its top-k training facts featuring the head, k in --k.
4. For each (method, k) the union of explanation facts (both directions) is removed and a
   model is retrained from scratch with the same seed/budget; the filtered rank of each
   explained prediction is recorded. A 'control' retrain on the full data measures the
   noise floor (run-to-run nondeterminism).
Each unit is resumable: its result file is skipped if it exists.

  python scripts/necessity_retrain.py --data FB15k-237 --ckpt checkpoints/fb15k237_tucker_ret.pth \
      --epochs 200 --out results/necessity/fb15k237
  python scripts/necessity_retrain.py ... --summarize
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtucker.data import load_kg  # noqa: E402
from xtucker.decomposition import ExactExplainer  # noqa: E402
from xtucker.facts import FactIndex, make_explainers  # noqa: E402
from xtucker.lp import filtered_ranks, train  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402
from xtucker import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--kind", default="tucker")
ap.add_argument("--ckpt", required=True); ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--k", type=int, nargs="+", default=[1, 3])
ap.add_argument("--methods", nargs="+",
                default=["DAR", "Kelpie", "CRIAGE", "TracIn", "GradCos", "Random"])
ap.add_argument("--dar_variant", default="dot")
ap.add_argument("--kelpie_steps", type=int, default=300)
ap.add_argument("--out", required=True)
ap.add_argument("--summarize", action="store_true")
ap.add_argument("--control_seeds", type=int, nargs="*", default=[1],
                help="extra full-data retrains with other seeds (upper bound on seed noise)")
ap.add_argument("--explain_only", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
kg = load_kg(a.data)
all_true = kg.all_true()
P = lambda *p: os.path.join(a.out, *p)  # noqa: E731
log = open(P("log.txt"), "a")


def say(s):
    s = time.strftime("%H:%M:%S ") + s
    print(s, flush=True); log.write(s + "\n"); log.flush()


def mname(m):
    return f"DAR-{a.dar_variant}" if m == "DAR" else m


# ---------------------------------------------------------------- 1. predictions
if not os.path.exists(P("predictions.json")):
    m0 = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
    idx = FactIndex(kg)
    r0 = filtered_ranks(m0, kg, kg.test, all_true=all_true)
    ok = [i for i in np.where(r0 == 1)[0] if len(idx.candidates(int(kg.test[i, 0]))) >= 2]
    rng = np.random.default_rng(a.seed)
    pick = sorted(rng.choice(ok, size=min(a.n, len(ok)), replace=False).tolist())
    ex = ExactExplainer(m0)
    preds = []
    for i in pick:
        h, r, t = (int(x) for x in kg.test[i])
        sh, sp, sb = (float(x[0]) for x in ex.sources([h], [r], [t]))
        preds.append({"test_row": int(i), "h": h, "r": r, "t": t,
                      "triple": [kg.entities[h], kg.relations[r], kg.entities[t]],
                      "S_head": sh, "S_prior": sp, "S_bias": sb,
                      "head_reliance": sh / (abs(sh) + abs(sp) + abs(sb)),
                      "n_candidates": int(len(idx.candidates(h)))})
    json.dump({"n_rank1_test": int(len(ok)), "predictions": preds}, open(P("predictions.json"), "w"), indent=1)
    say(f"selected {len(preds)} of {len(ok)} rank-1 test predictions")
preds = json.load(open(P("predictions.json")))["predictions"]

# ---------------------------------------------------------------- 2. explanations
kmax = max(a.k)
if not a.summarize:
    m0 = None
    for meth in a.methods:
        f = P(f"expl_{mname(meth)}.json")
        if os.path.exists(f):
            continue
        if m0 is None:
            m0 = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
            idx = FactIndex(kg)
        E = make_explainers(m0, kg, idx, [mname(meth)], all_true=all_true,
                            kelpie_steps=a.kelpie_steps, seed=a.seed)[mname(meth)]
        t0 = time.time(); out = []
        for p in preds:
            rows = E.explain(p["h"], p["r"], p["t"], kmax)
            out.append({"rows": [int(x) for x in rows],
                        "facts": [list(idx.triple(x)) for x in rows]})
        sec = (time.time() - t0) / len(preds)
        json.dump({"method": mname(meth), "sec_per_prediction": sec, "explanations": out},
                  open(f, "w"), indent=1)
        say(f"explained with {mname(meth)}: {sec:.2f}s/prediction")
    if m0 is not None:
        del m0; torch.cuda.empty_cache()

# ---------------------------------------------------------------- 3. retraining
def eval_ranks(model):
    T = np.array([[p["h"], p["r"], p["t"]] for p in preds], dtype=np.int64)
    return filtered_ranks(model, kg, T, all_true=all_true).tolist()


# k-major order so that every method is available at the main k first; Random first because it
# is the noise floor (same number of removed facts, removal unrelated to the prediction).
order = sorted(a.methods, key=lambda m: (m != "Random", a.methods.index(m)))
units = ([("control", 0)] + [(f"control_s{sd}", 0) for sd in a.control_seeds]
         + [(mname(m), k) for k in a.k for m in order])
if not a.summarize and not a.explain_only:
    idx = FactIndex(kg)
    for meth, k in units:
        f = P(f"retrain_{meth}_k{k}.json")
        if os.path.exists(f):
            continue
        seed = a.seed
        if meth.startswith("control"):
            removed, tr = [], kg.train
            if meth != "control":
                seed = int(meth.split("_s")[1])
        else:
            ex_ = json.load(open(P(f"expl_{meth}.json")))["explanations"]
            removed = sorted({r for e in ex_ for r in e["rows"][:k]})
            tr = idx.remove(removed)
        say(f"retrain {meth} k={k}: removing {len(removed)} facts ({len(kg.train)-len(tr)} rows)")
        t0 = time.time()
        model = train(kg, a.kind, train_triples=tr, seed=seed, epochs=a.epochs, log=say)
        ranks = eval_ranks(model)
        json.dump({"method": meth, "k": k, "n_removed_facts": len(removed), "ranks": ranks,
                   "minutes": (time.time() - t0) / 60}, open(f, "w"), indent=1)
        say(f"done {meth} k={k}: H@1={np.mean(np.array(ranks) == 1):.3f} "
            f"MRR={np.mean(1/np.array(ranks)):.3f}")
        del model; torch.cuda.empty_cache()


# ---------------------------------------------------------------- 4. summary
def summarize():
    res = {}
    for meth, k in units:
        f = P(f"retrain_{meth}_k{k}.json")
        if os.path.exists(f):
            res[(meth, k)] = np.array(json.load(open(f))["ranks"], dtype=float)
    if not res:
        return
    # head reliance on centred sources (per-query constants removed; see paper Sect. 3)
    m0 = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
    ex0 = ExactExplainer(m0, reference="entity_mean")   # paper default reference
    with torch.no_grad():
        H = torch.tensor([p["h"] for p in preds]); Rr = torch.tensor([p["r"] for p in preds])
        Tt = torch.tensor([p["t"] for p in preds])
        Em = m0.E.weight.detach()
        cen = ex0.sources_for_tail_vectors(H, Rr, Em[Tt.to(Em.device)] - Em.mean(0))
        cen = np.stack([c.cpu().numpy() for c in cen], 1).astype(float)
        # prior-supported: t still ranked first (filtered) by the head-independent terms alone
        dev = Em.device
        Wr = torch.einsum("np,pab->nab", m0.R.weight[Rr.to(dev)], ex0.G)
        L0 = (torch.einsum("a,nab->nb", ex0.p0, Wr) * ex0.a1) @ Em.t() + (Em @ ex0.c1)[None, :]
        for i, p in enumerate(preds):
            others = [x for x in all_true[(p["h"], p["r"])] if x != p["t"]]
            if others:
                L0[i, others] = -float("inf")
        # ties count against t (pessimistic): a model without head-independent terms has none
        prior_supported = (L0 >= L0.gather(1, Tt.to(dev)[:, None])).sum(1).cpu().numpy() == 1
    hr = np.abs(cen[:, 0]) / np.abs(cen).sum(1)
    del m0, Wr, L0; torch.cuda.empty_cache()
    ctrl = res.get(("control", 0))
    rows, tests = [], []
    ref = mname("DAR")
    for (meth, k), R in res.items():
        rr = 1 / R
        row = {"method": meth, "k": k, "n": len(R),
               "H@1": stats.bootstrap_ci((R == 1).astype(float)),
               "MRR": stats.bootstrap_ci(rr),
               "dH@1_vs_M0": float(np.mean(R == 1) - 1.0),
               "dMRR_vs_M0": float(np.mean(rr) - 1.0)}
        if ctrl is not None:
            row["dH@1_vs_control"] = float(np.mean(R == 1) - np.mean(ctrl == 1))
            row["dMRR_vs_control"] = stats.paired_bootstrap_diff(rr, 1 / ctrl)
        if not meth.startswith("control"):
            from scipy.stats import spearmanr
            row["spearman_headreliance_vs_logrank"] = float(spearmanr(hr, np.log(R)).statistic)
            row["spearman_headreliance_ci"] = stats.bootstrap_ci(
                np.c_[hr, np.log(R)], fn=lambda x: spearmanr(x[:, 0], x[:, 1]).statistic, n_boot=2000)
            fl = R > 1
            row["flip_rate_prior_supported"] = [float(fl[prior_supported].mean()) if prior_supported.any() else None,
                                                int(prior_supported.sum())]
            row["flip_rate_head_reliant"] = [float(fl[~prior_supported].mean()) if (~prior_supported).any() else None,
                                             int((~prior_supported).sum())]
        rows.append(row)
        if not meth.startswith("control") and meth != ref and (ref, k) in res:
            Rd = res[(ref, k)]
            _, p_w = stats.wilcoxon(1 / Rd, rr)
            n01, n10, p_m = stats.mcnemar(Rd > 1, R > 1)
            tests.append({"k": k, "ref": ref, "method": meth,
                          "dMRR(ref-method)": stats.paired_bootstrap_diff(1 / Rd, rr),
                          "wilcoxon_p": p_w, "mcnemar_ref_only_flip": n10,
                          "mcnemar_method_only_flip": n01, "mcnemar_p": p_m})
    for key in ("wilcoxon_p", "mcnemar_p"):
        adj = stats.holm([t[key] for t in tests]) if tests else []
        for t, v in zip(tests, adj):
            t[key + "_holm"] = v
    out = {"data": a.data, "epochs": a.epochs, "seed": a.seed, "table": rows, "tests": tests,
           "per_prediction": {"head_reliance_centred": hr.tolist(),
                              "prior_supported": prior_supported.astype(bool).tolist()}}
    json.dump(out, open(P("summary.json"), "w"), indent=1)
    print(f"{'method':<16}{'k':>3}{'removed':>9}{'H@1':>8}{'MRR':>8}{'dMRR vs ctrl':>14}")
    for row in rows:
        f = P(f"retrain_{row['method']}_k{row['k']}.json")
        nrem = json.load(open(f))["n_removed_facts"]
        d = row.get("dMRR_vs_control", [float('nan')])[0]
        print(f"{row['method']:<16}{row['k']:>3}{nrem:>9}{row['H@1'][0]:>8.3f}{row['MRR'][0]:>8.3f}{d:>14.3f}")
    for t in tests:
        print(t)


summarize()
